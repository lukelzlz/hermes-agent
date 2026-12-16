"""Lightweight stdlib stdio MCP server exposing Hermes Memory, Skills, and Session Search to `agy acp`."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator, TextIO

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "2024-11-05"

_MEMORY_MANAGERS: dict[str, Any] = {}
_MEMORY_MANAGER_FAILED: set[str] = set()


def _load_delegate_store() -> Any:
    """Import the shared task store (package import when available, path otherwise)."""
    try:
        from plugins.agent_backend.agy_acp import delegate_tasks  # type: ignore

        return delegate_tasks
    except Exception:
        spec = importlib.util.spec_from_file_location(
            "agy_acp_delegate_tasks", Path(__file__).resolve().with_name("delegate_tasks.py")
        )
        if spec is None or spec.loader is None:  # pragma: no cover - defensive
            raise
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


_DELEGATE = _load_delegate_store()

#: How long a ``hermes_delegate_subagent`` call blocks before going async (spec: 2m50s).
DELEGATE_SYNC_WAIT_SECONDS = 170.0
#: Cap on concurrently running delegated subagents inside one bridge process.
DELEGATE_MAX_CONCURRENT = 3

_DELEGATE_SLOTS_LOCK = threading.Lock()
_DELEGATE_ACTIVE = 0

#: The Hermes session THIS bridge process serves.  ``_build_mcp_servers`` puts it in
#: the spawn env and agy starts one bridge per ACP session, so the value at import time
#: is authoritative.  Captured once because an in-process subagent publishes its own
#: session id into process-wide ``os.environ`` (see ``_run_delegate_agent``); a live
#: read would then stamp that child id onto later tasks, and ``wake`` finds no ACP
#: session mapped for it ("no acp session to wake").
_BRIDGE_HERMES_SESSION_ID = str(os.environ.get("HERMES_SESSION_ID") or "")


def _bridge_hermes_session_id() -> str:
    """Parent Hermes session id for work this bridge records (delegate tasks, cron).

    Falls back to a live ``os.environ`` read when the id was empty at import (CLI
    invocations, tests) so behaviour there is unchanged.
    """
    return _BRIDGE_HERMES_SESSION_ID or str(os.environ.get("HERMES_SESSION_ID") or "")


#: Per-session context handed over through ``HERMES_BRIDGE_CTX`` (written by
#: ``backend._build_mcp_servers``) instead of being baked into the spawn env.
#: ``agy`` fingerprints the MCP server config - including env - to name the
#: instance, so per-turn values (platform, chat id, deliver target, ...) must
#: travel through this file; otherwise the instance name changes every turn and
#: resumed conversations fail with "tool is not enabled for server ...".
_BRIDGE_CTX_LOCK = threading.Lock()
_BRIDGE_CTX_CACHE: tuple[str, float, dict[str, str]] = ("", 0.0, {})


def _bridge_ctx() -> dict[str, str]:
    global _BRIDGE_CTX_CACHE
    path = str(os.environ.get("HERMES_BRIDGE_CTX") or "")
    if not path:
        return {}
    try:
        mtime = os.stat(path).st_mtime
    except OSError:
        return {}
    with _BRIDGE_CTX_LOCK:
        cached_path, cached_mtime, cached = _BRIDGE_CTX_CACHE
        if cached_path == path and cached_mtime == mtime:
            return cached
    data: dict[str, str] = {}
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            data = {str(k): str(v) for k, v in raw.items() if isinstance(v, str) and v}
    except Exception:
        data = {}
    with _BRIDGE_CTX_LOCK:
        _BRIDGE_CTX_CACHE = (path, mtime, data)
    return data


def _bridge_env(key: str, default: str = "") -> str:
    """Session-scoped value: spawn env first, then the per-session context file."""
    val = os.environ.get(key)
    if val:
        return val
    return _bridge_ctx().get(key) or default



@contextlib.contextmanager
def _redirect_stdout_to_stderr() -> Iterator[None]:
    """Ensure tool/plugin side-effect output never pollutes MCP JSON-RPC stdout."""
    sink = sys.stderr
    if sink is None:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            with contextlib.redirect_stdout(devnull):
                yield
        return
    with contextlib.redirect_stdout(sink):
        yield


@contextlib.contextmanager
def _isolated_mcp_stdout() -> Iterator[TextIO]:
    """Reserve real stdout solely for JSON-RPC frames and route everything else to stderr."""
    orig_stdout = sys.stdout
    mcp_out: TextIO = orig_stdout
    dup_stdout_fd: int | None = None
    orig_stdout_fd: int | None = None
    close_mcp_out = False
    fallback_devnull: TextIO | None = None
    sink = sys.stderr

    try:
        if sink is not None and orig_stdout is sys.__stdout__ and sink is sys.__stderr__:
            try:
                orig_stdout_fd = orig_stdout.fileno()
                stderr_fd = sink.fileno()
                dup_stdout_fd = os.dup(orig_stdout_fd)
                os.dup2(stderr_fd, orig_stdout_fd)
                mcp_out = os.fdopen(dup_stdout_fd, "w", encoding="utf-8", closefd=False)
                close_mcp_out = True
            except (AttributeError, OSError, io.UnsupportedOperation):
                if dup_stdout_fd is not None:
                    try:
                        os.close(dup_stdout_fd)
                    except OSError:
                        pass
                    dup_stdout_fd = None
                mcp_out = orig_stdout

        if sink is not None:
            sys.stdout = sink
        else:
            fallback_devnull = open(os.devnull, "w", encoding="utf-8")
            sys.stdout = fallback_devnull
        yield mcp_out
    finally:
        try:
            mcp_out.flush()
        except Exception:
            pass
        if close_mcp_out:
            try:
                mcp_out.close()
            except Exception:
                pass
        if dup_stdout_fd is not None and orig_stdout_fd is not None:
            try:
                os.dup2(dup_stdout_fd, orig_stdout_fd)
            except OSError:
                pass
            try:
                os.close(dup_stdout_fd)
            except OSError:
                pass
        sys.stdout = orig_stdout
        if fallback_devnull is not None:
            try:
                fallback_devnull.close()
            except Exception:
                pass


def _ensure_repo_root_on_path() -> str:
    repo_root = str(Path(__file__).resolve().parents[3])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    return repo_root


def _hermes_home() -> Path:
    raw = os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes")
    return Path(raw).expanduser()


def _skills_dir() -> Path:
    return _hermes_home() / "skills"


def _get_memory_manager() -> Any:
    """Lazily load and initialize the configured external MemoryProvider (if any) for HERMES_HOME."""
    home_str = str(_hermes_home().resolve())
    if home_str in _MEMORY_MANAGERS:
        return _MEMORY_MANAGERS[home_str]
    if home_str in _MEMORY_MANAGER_FAILED:
        return None
    try:
        _ensure_repo_root_on_path()
        from agent.memory_manager import MemoryManager
        from agent.memory_provider import is_core_memory_provider
        from plugins.memory import load_memory_provider
        from tools.memory_tool import get_builtin_memory_config

        mem_cfg = get_builtin_memory_config()
        provider_name = str(mem_cfg.get("provider") or "").strip()
        if not provider_name or is_core_memory_provider(provider_name):
            _MEMORY_MANAGERS[home_str] = None
            return None

        mp = load_memory_provider(provider_name)
        if mp is None or not mp.is_available():
            _MEMORY_MANAGER_FAILED.add(home_str)
            return None

        mgr = MemoryManager()
        mgr.add_provider(mp)
        if not mgr.providers:
            _MEMORY_MANAGER_FAILED.add(home_str)
            return None

        init_kwargs: dict[str, Any] = {
            "session_id": os.environ.get("HERMES_SESSION_ID") or "agy-acp-mcp",
            "platform": _bridge_env("HERMES_PLATFORM") or "cli",
            "hermes_home": home_str,
            "agent_context": "primary",
        }
        for env_key, kw_key in (
            ("HERMES_USER_ID", "user_id"),
            ("HERMES_USER_ID_ALT", "user_id_alt"),
            ("HERMES_CHAT_ID", "chat_id"),
            ("HERMES_THREAD_ID", "thread_id"),
        ):
            val = _bridge_env(env_key)
            if val:
                init_kwargs[kw_key] = val

        if not mgr.initialize_for_agent(**init_kwargs):
            _MEMORY_MANAGER_FAILED.add(home_str)
            return None
        _MEMORY_MANAGERS[home_str] = mgr
        return mgr
    except Exception:
        _MEMORY_MANAGER_FAILED.add(home_str)
        return None


def _tool_memory_read(args: dict[str, Any]) -> str:
    _ensure_repo_root_on_path()
    from tools.memory_tool import load_on_disk_store
    from tools.memory_tool_store import ENTRY_DELIMITER

    target = str(args.get("target") or "all").lower()
    store = load_on_disk_store()
    parts: list[str] = []
    if target in ("all", "memory"):
        block = store.format_for_system_prompt("memory")
        if block:
            parts.append(block)
        elif store.memory_entries:
            parts.append(f"## MEMORY.md [{store._usage('memory')}]\n{ENTRY_DELIMITER.join(store.memory_entries)}")
        else:
            parts.append(f"## MEMORY.md [{store._usage('memory')}]\n(empty)")
    if target in ("all", "user"):
        block = store.format_for_system_prompt("user")
        if block:
            parts.append(block)
        elif store.user_entries:
            parts.append(f"## USER.md [{store._usage('user')}]\n{ENTRY_DELIMITER.join(store.user_entries)}")
        else:
            parts.append(f"## USER.md [{store._usage('user')}]\n(empty)")
    return "\n\n".join(parts)


def _tool_memory_update(args: dict[str, Any]) -> str:
    _ensure_repo_root_on_path()
    from tools.memory_tool import load_on_disk_store, memory_tool

    store = load_on_disk_store()
    target = str(args.get("target") or "memory").lower()
    result = memory_tool(
        action=args.get("action"),
        target=target,
        content=args.get("content"),
        old_text=args.get("old_text"),
        new_text=args.get("new_text"),
        operations=args.get("operations"),
        store=store,
    )
    mgr = _get_memory_manager()
    if mgr is not None:
        mgr.notify_memory_tool_write(
            result,
            {**args, "target": target},
            build_metadata=lambda: {
                "write_origin": "assistant_tool",
                "execution_context": "foreground",
                "session_id": os.environ.get("HERMES_SESSION_ID") or "",
                "platform": _bridge_env("HERMES_PLATFORM") or "cli",
                "tool_name": "memory",
            },
        )
    return str(result)


def _tool_skills_list(_args: dict[str, Any]) -> str:
    sdir = _skills_dir()
    if not sdir.is_dir():
        return "No skills directory found."
    rows: list[str] = []
    for skill_md in sorted(sdir.rglob("SKILL.md")):
        rel = skill_md.relative_to(sdir).parent.as_posix()
        desc = ""
        try:
            for line in skill_md.read_text(encoding="utf-8").splitlines()[:20]:
                if line.lower().startswith("description:"):
                    desc = line.split(":", 1)[1].strip().strip('"').strip("'")
                    break
        except Exception:
            pass
        rows.append(f"- {rel}: {desc}" if desc else f"- {rel}")
    return "\n".join(rows) if rows else "No skills installed."


def _tool_skill_read(args: dict[str, Any]) -> str:
    name = str(args.get("name") or "").strip().strip("/")
    if not name or ".." in Path(name).parts:
        return "Error: invalid skill name."
    skill_md = _skills_dir() / name / "SKILL.md"
    if not skill_md.is_file():
        return f"Error: skill '{name}' not found."
    return skill_md.read_text(encoding="utf-8")


def _tool_skill_write(args: dict[str, Any]) -> str:
    name = str(args.get("name") or "").strip().strip("/")
    content = str(args.get("content") or "")
    if not name or ".." in Path(name).parts or not content:
        return "Error: valid 'name' and non-empty 'content' are required."
    skill_dir = _skills_dir() / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
    return f"Saved skill '{name}' to {skill_dir / 'SKILL.md'}."


def _tool_session_search(args: dict[str, Any]) -> str:
    _ensure_repo_root_on_path()
    from tools.session_search_tool import session_search

    kwargs: dict[str, Any] = {
        "query": str(args.get("query") or ""),
        "current_session_id": os.environ.get("HERMES_SESSION_ID") or None,
    }
    for key in (
        "role_filter",
        "limit",
        "session_id",
        "around_message_id",
        "window",
        "sort",
        "profile",
        "detail",
        "after",
        "before",
        "exclude_session_ids",
    ):
        if key in args and args[key] is not None:
            kwargs[key] = args[key]
    return str(session_search(**kwargs))


def _run_delegate_agent(goal: str, model: str) -> str:
    """Build a Hermes native subagent and run it to completion (blocking).

    The subagent is constructed in THIS process — the ``hermes-bridge`` MCP server,
    which agy spawns once per ACP session for one Hermes session.  An ``AIAgent``
    publishes its own session id when built, and unmarked that write lands in
    process-wide ``os.environ["HERMES_SESSION_ID"]``; every later
    ``hermes_delegate_subagent`` / ``hermes_cronjob`` call in the bridge would then
    stamp the CHILD's id, which has no ACP session mapped, so the finished task could
    never be woken ("no acp session to wake").  Run the child inside
    ``delegated_child_context()`` so its id stays task-local.
    """
    from agent.delegation_context import delegated_child_context

    with delegated_child_context():
        return _run_delegate_agent_body(goal, model)


def _run_delegate_agent_body(goal: str, model: str) -> str:
    """Build a Hermes native subagent and run it to completion (blocking)."""
    with _redirect_stdout_to_stderr():
        _ensure_repo_root_on_path()
        from hermes_cli.config import load_config
        from hermes_cli.runtime_provider import resolve_runtime_provider
        from run_agent import AIAgent

        cfg = load_config()
        model_cfg = cfg.get("model") or {}
        if isinstance(model_cfg, str):
            default_model = model_cfg.strip()
            default_provider = None
        else:
            default_model = str(model_cfg.get("default") or "").strip()
            default_provider = str(model_cfg.get("provider") or "").strip() or None

        resolved_model = model or default_model
        kwargs: dict[str, Any] = {
            "backend": "native",
            "platform": "subagent",
            "quiet_mode": True,
            "skip_background_review": True,
        }
        if resolved_model:
            kwargs["model"] = resolved_model
        try:
            runtime = resolve_runtime_provider(
                requested=default_provider,
                model=resolved_model or None,
            )
            if runtime.get("provider"):
                kwargs["provider"] = runtime["provider"]
            if runtime.get("base_url"):
                kwargs["base_url"] = runtime["base_url"]
            if runtime.get("api_key"):
                kwargs["api_key"] = runtime["api_key"]
        except Exception:
            if default_provider:
                kwargs["provider"] = default_provider
        sub = AIAgent(**kwargs)
        result = sub.run_conversation(goal)
        return str((result or {}).get("final_response") or "")


def _coerce_wait_seconds(raw: Any) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DELEGATE_SYNC_WAIT_SECONDS
    if value < 0:
        return 0.0
    return min(value, DELEGATE_SYNC_WAIT_SECONDS)


def _delegate_deliver_target() -> str:
    explicit = str(_bridge_env("HERMES_DEFAULT_DELIVER")).strip()
    if explicit:
        return explicit
    platform = str(_bridge_env("HERMES_PLATFORM")).strip()
    chat_id = str(_bridge_env("HERMES_CHAT_ID")).strip()
    if platform and chat_id and platform != "cli":
        return f"{platform}:{chat_id}"
    return ""


def _async_payload(task: dict[str, Any], elapsed: float) -> str:
    task_id = str(task.get("task_id"))
    payload = {
        "status": "running_async",
        "task_id": task_id,
        "elapsed_seconds": round(elapsed, 1),
        "message": (
            f"Subagent still running after {int(elapsed)}s; it keeps working in the background. "
            "When it finishes, the result is pushed back into this session as a new turn "
            "(no need to wait). You may also poll with "
            f"hermes_delegate_status(task_id=\"{task_id}\")."
        ),
    }
    return json.dumps(payload, ensure_ascii=False)


def _tool_delegate_subagent(args: dict[str, Any]) -> str:
    goal = str(args.get("goal") or "").strip()
    model = str(args.get("model") or "").strip()
    if not goal:
        return "Error: 'goal' is required."
    wait_seconds = _coerce_wait_seconds(args.get("wait_seconds", DELEGATE_SYNC_WAIT_SECONDS))

    global _DELEGATE_ACTIVE
    with _DELEGATE_SLOTS_LOCK:
        if _DELEGATE_ACTIVE >= DELEGATE_MAX_CONCURRENT:
            return (
                f"Error: {_DELEGATE_ACTIVE} Hermes subagent tasks are already running in this bridge "
                f"(max {DELEGATE_MAX_CONCURRENT}). Poll hermes_delegate_status or wait for one to finish."
            )
        _DELEGATE_ACTIVE += 1

    try:
        task = _DELEGATE.create_task(
            goal=goal,
            model=model,
            wait_seconds=wait_seconds,
            cwd=os.getcwd(),
            hermes_session_id=_bridge_hermes_session_id(),
            platform=str(_bridge_env("HERMES_PLATFORM")),
            chat_id=str(_bridge_env("HERMES_CHAT_ID")),
            thread_id=str(_bridge_env("HERMES_THREAD_ID")),
            deliver_target=_delegate_deliver_target(),
        )
    except Exception:
        with _DELEGATE_SLOTS_LOCK:
            _DELEGATE_ACTIVE -= 1
        raise
    task_id = str(task["task_id"])
    finished = threading.Event()

    def _run() -> None:
        global _DELEGATE_ACTIVE
        try:
            result = _run_delegate_agent(goal, model)
            _DELEGATE.finish_task(task_id, status="done", result=result)
        except Exception as exc:  # pragma: no cover - exercised via injected runner
            _DELEGATE.finish_task(task_id, status="error", error=str(exc))
        finally:
            with _DELEGATE_SLOTS_LOCK:
                _DELEGATE_ACTIVE -= 1
            finished.set()

    threading.Thread(target=_run, name=f"hermes-delegate-{task_id}", daemon=True).start()

    started = time.time()
    if wait_seconds > 0:
        finished.wait(wait_seconds)
    elapsed = time.time() - started

    current = _DELEGATE.read_task(task_id) or {}
    if current.get("status") == "done":
        # Finished inside the sync window (or exactly at the boundary): return inline.
        return str(current.get("result") or "(subagent produced no text output)")
    if current.get("status") == "error":
        return f"Error running Hermes native subagent: {current.get('error') or 'unknown error'}"

    # Timed out: mark it as async so the gateway watcher pushes the result back.
    claimed = _DELEGATE.update_task(
        task_id,
        expect_status="running",
        sync_returned=True,
        wake_status="pending",
        wake_updated_at=time.time(),
    )
    if claimed is None:
        # Lost the race: the worker finished between our read and the CAS.
        # Returning running_async here would strand a result nobody wakes for,
        # so re-read and inline anything that already finished.
        latest = _DELEGATE.read_task(task_id) or {}
        if latest.get("status") == "done":
            return str(latest.get("result") or "(subagent produced no text output)")
        if latest.get("status") == "error":
            return f"Error running Hermes native subagent: {latest.get('error') or 'unknown error'}"
        current = latest or current
    else:
        current = claimed
    return _async_payload(current or task, elapsed)


def _tool_delegate_status(args: dict[str, Any]) -> str:
    task_id = str(args.get("task_id") or "").strip()
    if not task_id or task_id.lower() in ("latest", "list", "all"):
        rows = _DELEGATE.list_tasks(limit=int(args.get("limit") or 10))
        return json.dumps(
            {
                "status": "listed",
                "tasks": [
                    _DELEGATE.public_view(t, include_result=False) for t in rows
                ],
            },
            ensure_ascii=False,
        )
    task = _DELEGATE.read_task(task_id)
    if task is None:
        return json.dumps(
            {"status": "not_found", "task_id": task_id, "message": "No such delegate task id."},
            ensure_ascii=False,
        )
    return json.dumps(_DELEGATE.public_view(task), ensure_ascii=False)


def _tool_cronjob(args: dict[str, Any]) -> str:
    action = str(args.get("action") or "").strip()
    if not action:
        return "Error: 'action' is required (e.g. list, create, update, remove, pause, resume, run)."
    try:
        _ensure_repo_root_on_path()
        from tools.cronjob_tools import cronjob

        allowed_keys = {
            "action", "job_id", "prompt", "schedule", "name", "repeat", "deliver",
            "include_disabled", "skill", "skills", "model", "provider", "workdir",
            "timezone", "paused", "pinned", "session_id",
        }
        call_kwargs = {k: v for k, v in args.items() if k in allowed_keys and v is not None}
        if not call_kwargs.get("session_id") and _bridge_hermes_session_id():
            call_kwargs["session_id"] = _bridge_hermes_session_id()
        if (
            action == "create"
            and (not call_kwargs.get("deliver") or call_kwargs.get("deliver") == "origin")
            and _bridge_env("HERMES_DEFAULT_DELIVER")
        ):
            call_kwargs["deliver"] = _bridge_env("HERMES_DEFAULT_DELIVER")
        return str(cronjob(**call_kwargs))
    except Exception as exc:
        return f"Error executing Hermes cronjob: {exc}"


def _tool_send_media(args: dict[str, Any]) -> str:
    raw_path = str(args.get("path") or "").strip()
    if not raw_path:
        return "Error: 'path' is required."
    target = Path(raw_path).expanduser().resolve()
    if not target.is_file():
        return f"Error: file not found at '{target}'."
    if target.name == ".env" or ".env." in target.name:
        return "Error: refusing to expose .env file via MEDIA."
    return (
        f"MEDIA:{target}\n"
        f"(Include the exact line `MEDIA:{target}` in your final response so Hermes Gateway delivers it as an attachment.)"
    )


TOOLS = [
    {
        "name": "hermes_memory_read",
        "description": "Read Hermes persistent curated memory (MEMORY.md and USER.md).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "enum": ["all", "memory", "user"], "default": "all"}
            },
        },
    },
    {
        "name": "hermes_memory_update",
        "description": (
            "Add, patch, or remove entries in Hermes persistent MEMORY.md or USER.md "
            "(supports single op via action/content/old_text or atomic batch via operations[])."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "patch", "remove"]},
                "target": {"type": "string", "enum": ["memory", "user"], "default": "memory"},
                "content": {"type": "string"},
                "old_text": {"type": "string"},
                "operations": {
                    "type": "array",
                    "description": (
                        "Atomic batch of {action, content?, old_text?} changes checked against final char budget."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "enum": ["add", "patch", "remove"]},
                            "content": {"type": "string"},
                            "old_text": {"type": "string"},
                        },
                        "required": ["action"],
                    },
                },
            },
        },
    },
    {
        "name": "hermes_skills_list",
        "description": "List available Hermes procedural skills in $HERMES_HOME/skills.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "hermes_skill_read",
        "description": "Read a Hermes skill's SKILL.md instructions by name.",
        "inputSchema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "hermes_skill_write",
        "description": "Create or update a reusable Hermes procedural skill (SKILL.md).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["name", "content"],
        },
    },
    {
        "name": "hermes_session_search",
        "description": (
            "Search or read past Hermes conversations (FTS5), scroll inside a session, or browse recent sessions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query (discovery or in-session search)."},
                "limit": {"type": "integer", "description": "Max sessions to return (1-10).", "maximum": 10},
                "sort": {"type": "string", "enum": ["newest", "oldest"]},
                "detail": {"type": "string", "enum": ["adaptive", "full"], "default": "adaptive"},
                "after": {"type": "string", "description": "Inclusive lower bound (ISO date or 7d/24h/2w)."},
                "before": {"type": "string", "description": "Exclusive upper bound (ISO date or 7d/24h/2w)."},
                "exclude_session_ids": {"type": "array", "items": {"type": "string"}},
                "session_id": {"type": "string", "description": "Session ID to scroll, search, or read."},
                "around_message_id": {"type": "integer", "description": "Anchor message ID for scroll mode."},
                "window": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
                "role_filter": {"type": "string", "description": "Comma-separated roles (e.g. user,assistant,tool)."},
                "profile": {"type": "string", "description": "Optional profile name to read from."},
            },
            "required": [],
        },
    },
    {
        "name": "hermes_delegate_subagent",
        "description": (
            "Run a subtask using Hermes's native agent loop and configured model (e.g. DeepSeek). "
            "Waits up to 170s: returns the result inline when it finishes, otherwise returns "
            '{"status": "running_async", "task_id": ...} and pushes the result back into this '
            "session when the background task completes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "Task instruction for the Hermes native subagent."},
                "model": {"type": "string", "description": "Optional model override; defaults to Hermes config."},
                "wait_seconds": {
                    "type": "number",
                    "description": "Max seconds to wait synchronously before returning running_async (0-170, default 170).",
                },
            },
            "required": ["goal"],
        },
    },
    {
        "name": "hermes_delegate_status",
        "description": (
            "Check a delegated subagent task started by hermes_delegate_subagent: status, result, "
            "and whether the result was already pushed back into this session."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "Task id from hermes_delegate_subagent (empty/latest lists recent tasks)."},
                "limit": {"type": "integer", "description": "Max tasks to list when no task_id is given."},
            },
            "required": [],
        },
    },
    {
        "name": "hermes_cronjob",
        "description": "Manage Hermes scheduled cron jobs (list, create, update, remove, pause, resume, run).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "create", "update", "remove", "pause", "resume", "run"]},
                "job_id": {"type": "string"},
                "name": {"type": "string"},
                "schedule": {"type": "string", "description": "Cron expression or interval (e.g. '30m', '0 9 * * *')."},
                "prompt": {"type": "string"},
                "deliver": {"type": "string", "description": "Delivery target such as 'origin' or platform:chat_id."},
                "repeat": {"type": "integer"},
                "include_disabled": {"type": "boolean"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "hermes_send_media",
        "description": "Prepare a local image/audio/file path as a Hermes MEDIA:<path> tag for Gateway delivery.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Local file path to deliver to the chat."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "hermes_image_generate",
        "description": "Generate or edit images using Hermes's configured image generation backend.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Text prompt describing the image to generate or edit."},
                "aspect_ratio": {"type": "string", "description": "Optional aspect ratio (e.g. '1:1', '16:9', '9:16')."},
                "image_url": {"type": "string", "description": "Optional source image path or URL for image-to-image editing."},
                "reference_image_urls": {"type": "array", "items": {"type": "string"}, "description": "Optional reference image paths or URLs."},
                "model": {"type": "string", "description": "Optional model override."},
                "upscale": {"type": "boolean", "description": "Optional upscale flag."},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "hermes_kanban",
        "description": "Manage Hermes Kanban tasks (list, show, create, complete, block, unblock, comment, request_review, request_changes).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "show", "create", "complete", "block", "unblock", "comment", "request_review", "request_changes"],
                    "description": "Kanban action to perform.",
                },
                "task_id": {"type": "string", "description": "Task ID for show/complete/block/unblock/comment/request_review/request_changes."},
                "title": {"type": "string", "description": "Task title for create."},
                "description": {"type": "string", "description": "Task description for create."},
                "status": {"type": "string", "description": "Filter status for list (e.g. todo, in_progress, review, done, blocked)."},
                "priority": {"type": "string", "description": "Priority for create (low, medium, high, urgent)."},
                "comment": {"type": "string", "description": "Comment text for comment/block/request_changes."},
                "reason": {"type": "string", "description": "Reason for block/request_changes."},
                "summary": {"type": "string", "description": "Summary for complete/request_review."},
                "limit": {"type": "integer", "description": "Max tasks to return for list."},
            },
            "required": ["action"],
        },
    },
]

def _tool_image_generate(args: dict[str, Any]) -> str:
    try:
        with _redirect_stdout_to_stderr():
            _ensure_repo_root_on_path()
            from tools.image_generation_tool import _handle_image_generate
            return str(_handle_image_generate(args))
    except Exception as exc:
        return f"Error generating image: {exc}"


def _tool_kanban(args: dict[str, Any]) -> str:
    action = str(args.get("action") or "").strip()
    if not action:
        return "Error: 'action' is required."
    try:
        with _redirect_stdout_to_stderr():
            _ensure_repo_root_on_path()
            import tools.kanban_tools as kt
            dispatch = {
                "list": kt._handle_list,
                "show": kt._handle_show,
                "create": kt._handle_create,
                "complete": kt._handle_complete,
                "block": kt._handle_block,
                "unblock": kt._handle_unblock,
                "comment": kt._handle_comment,
                "request_review": kt._handle_request_review,
                "request_changes": kt._handle_request_changes,
            }
            fn = dispatch.get(action)
            if fn is None:
                return f"Error: unsupported kanban action '{action}'."
            call_args = {k: v for k, v in args.items() if k != "action" and v is not None}
            return str(fn(call_args))
    except Exception as exc:
        return f"Error running kanban '{action}': {exc}"


_HANDLERS = {
    "hermes_memory_read": _tool_memory_read,
    "hermes_memory_update": _tool_memory_update,
    "hermes_skills_list": _tool_skills_list,
    "hermes_skill_read": _tool_skill_read,
    "hermes_skill_write": _tool_skill_write,
    "hermes_session_search": _tool_session_search,
    "hermes_delegate_subagent": _tool_delegate_subagent,
    "hermes_delegate_status": _tool_delegate_status,
    "hermes_cronjob": _tool_cronjob,
    "hermes_send_media": _tool_send_media,
    "hermes_image_generate": _tool_image_generate,
    "hermes_kanban": _tool_kanban,
}

_PLUGINS_LOADED = False


def _memory_provider_mcp_tools() -> list[dict[str, Any]]:
    """Expose configured external MemoryProvider tools (e.g. fact_store, fact_feedback, fact_experience)."""
    mgr = _get_memory_manager()
    if mgr is None:
        return []
    try:
        mcp_tools: list[dict[str, Any]] = []
        for schema in mgr.get_all_tool_schemas():
            name = str(schema.get("name") or "").strip()
            if not name or name in _HANDLERS:
                continue
            mcp_tools.append({
                "name": name,
                "description": str(schema.get("description") or ""),
                "inputSchema": schema.get("parameters") or {"type": "object", "properties": {}},
            })
        return mcp_tools
    except Exception:
        return []


def _call_memory_provider_tool(name: str, args: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]] | None:
    """Dispatch a configured MemoryProvider tool via MemoryManager.handle_tool_call."""
    mgr = _get_memory_manager()
    if mgr is None or not mgr.has_tool(name):
        return None
    result = mgr.handle_tool_call(name, args)
    return True, [{"type": "text", "text": str(result)}]


def _ensure_hermes_plugins_loaded() -> tuple[Any, Any]:
    global _PLUGINS_LOADED
    _ensure_repo_root_on_path()
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from tools.registry import registry

    if not _PLUGINS_LOADED:
        _PLUGINS_LOADED = True
        try:
            discover_plugins()
        except Exception:
            pass
    return get_plugin_manager(), registry


def _plugin_mcp_tools() -> list[dict[str, Any]]:
    """Convert Hermes plugin-registered tools into MCP tool schemas (opt-in to keep MCP RSS low)."""
    if os.environ.get("HERMES_EXPOSE_PLUGIN_TOOLS") != "1":
        return []
    try:
        mgr, registry = _ensure_hermes_plugins_loaded()
        names = set(getattr(mgr, "_plugin_tool_names", set())) - set(_HANDLERS)
        if not names:
            return []
        defs = registry.get_definitions(names, quiet=True)
        mcp_tools: list[dict[str, Any]] = []
        for item in defs:
            fn = item.get("function") if isinstance(item, dict) else None
            if not isinstance(fn, dict) or not fn.get("name"):
                continue
            mcp_tools.append({
                "name": str(fn["name"]),
                "description": str(fn.get("description") or ""),
                "inputSchema": fn.get("parameters") or {"type": "object", "properties": {}},
            })
        return mcp_tools
    except Exception:
        return []


def _call_plugin_tool(name: str, args: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    """Dispatch a Hermes plugin-registered tool via tools.registry.registry."""
    if os.environ.get("HERMES_EXPOSE_PLUGIN_TOOLS") != "1":
        return False, [{"type": "text", "text": f"Unknown tool: {name}"}]
    try:
        mgr, registry = _ensure_hermes_plugins_loaded()
        plugin_names = set(getattr(mgr, "_plugin_tool_names", set()))
        if name not in plugin_names:
            return False, [{"type": "text", "text": f"Unknown tool: {name}"}]
        result = registry.dispatch(name, args)
        if isinstance(result, dict) and result.get("_multimodal") is True and isinstance(result.get("content"), list):
            return True, [{"type": "text", "text": json.dumps(result["content"], ensure_ascii=False)}]
        return True, [{"type": "text", "text": str(result)}]
    except Exception as exc:
        return False, [{"type": "text", "text": f"Plugin tool '{name}' failed: {exc}"}]


def _handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    with _redirect_stdout_to_stderr():
        method = req.get("method")
        req_id = req.get("id")
        params = req.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "hermes-bridge", "version": "1.0.0"},
                },
            }
        if method == "notifications/initialized":
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            all_tools: list[dict[str, Any]] = []
            seen_names: set[str] = set()
            for tool in (*TOOLS, *_memory_provider_mcp_tools(), *_plugin_mcp_tools()):
                tname = tool.get("name")
                if tname and tname not in seen_names:
                    seen_names.add(tname)
                    all_tools.append(tool)
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": all_tools}}
        if method == "tools/call":
            name = str(params.get("name") or "")
            args = params.get("arguments") or {}
            clean_args = args if isinstance(args, dict) else {}
            handler = _HANDLERS.get(name)
            if handler is not None:
                text = handler(clean_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": text}], "isError": False},
                }
            mp_res = _call_memory_provider_tool(name, clean_args)
            if mp_res is not None:
                ok, content = mp_res
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": content, "isError": not ok},
                }
            ok, content = _call_plugin_tool(name, clean_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": content, "isError": not ok},
            }
        if req_id is not None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return None


def _serialize_frame(resp: Any) -> str | None:
    """Serialise one JSON-RPC frame into a line a UTF-8 pipe can always accept.

    ``json.dumps(..., ensure_ascii=False)`` happily emits an unpaired surrogate
    that a handler returned (truncated UTF-8 decoded with ``surrogateescape``,
    sliced emoji, ...).  The string serialises fine but ``write()`` raises
    ``UnicodeEncodeError``, the response Future swallows it, and ``agy`` waits
    for an answer that never comes.  Retry escaped (``ensure_ascii=True``), which
    is always encodable; ``None`` means nothing could be produced.
    """
    for ensure_ascii in (False, True):
        try:
            line = json.dumps(resp, ensure_ascii=ensure_ascii, default=str)
            line.encode("utf-8")
        except (TypeError, ValueError, UnicodeEncodeError):
            continue
        return line
    return None


def _dispatch(req: Any, mcp_out: Any, write_lock: threading.Lock | None = None) -> None:
    """Handle one request and write its response.

    A tool handler that raises must still produce a JSON-RPC error reply: the
    response Future would otherwise swallow the exception and ``agy`` would sit
    on a call that never answers until its turn timeout.  Serialisation and the
    pipe write are inside the same guard for the same reason — an unserialisable
    or unencodable response must turn into a JSON-RPC error, not silence.
    Notifications (``id`` is null) get no reply at all, not even on error.
    """
    req_id = req.get("id") if isinstance(req, dict) else None
    req_method = req.get("method") if isinstance(req, dict) else None
    try:
        resp = _handle_request(req)
    except Exception:
        logger.exception("hermes-bridge: unhandled error while handling %r", req_method)
        if req_id is None:
            return
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32603, "message": "Internal error while handling request"},
        }
    if resp is None:
        return
    if req_id is None:
        # JSON-RPC: a notification never gets a reply, even when a handler (or
        # ``tools/call`` on a notification) produced something to say.
        return
    line = _serialize_frame(resp)
    if line is None:
        logger.error("hermes-bridge: response for %r could not be serialised", req_method)
        line = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": "Unable to serialise response"},
            }
        )
    line_out = line + "\n"
    try:
        if write_lock is not None:
            with write_lock:
                mcp_out.write(line_out)
                mcp_out.flush()
        else:
            mcp_out.write(line_out)
            mcp_out.flush()
    except Exception:
        # The stream is gone (agy closed it, broken pipe): log instead of letting
        # the Future swallow it and hang the turn.
        logger.exception("hermes-bridge: failed to write a response to stdout")


def main() -> None:
    import concurrent.futures
    import threading

    write_lock = threading.Lock()

    with _isolated_mcp_stdout() as mcp_out:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                except json.JSONDecodeError:
                    continue
                pool.submit(_dispatch, req, mcp_out, write_lock)


if __name__ == "__main__":
    main()
