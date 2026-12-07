"""Lightweight stdlib stdio MCP server exposing Hermes Memory, Skills, and Session Search to `agy acp`."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterator, TextIO

PROTOCOL_VERSION = "2024-11-05"

_MEMORY_MANAGERS: dict[str, Any] = {}
_MEMORY_MANAGER_FAILED: set[str] = set()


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
            "platform": os.environ.get("HERMES_PLATFORM") or "cli",
            "hermes_home": home_str,
            "agent_context": "primary",
        }
        for env_key, kw_key in (
            ("HERMES_USER_ID", "user_id"),
            ("HERMES_USER_ID_ALT", "user_id_alt"),
            ("HERMES_CHAT_ID", "chat_id"),
            ("HERMES_THREAD_ID", "thread_id"),
        ):
            val = os.environ.get(env_key)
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
                "platform": os.environ.get("HERMES_PLATFORM") or "cli",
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


def _tool_delegate_subagent(args: dict[str, Any]) -> str:
    goal = str(args.get("goal") or "").strip()
    model = str(args.get("model") or "").strip()
    if not goal:
        return "Error: 'goal' is required."
    try:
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
    except Exception as exc:
        return f"Error running Hermes native subagent: {exc}"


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
        if not call_kwargs.get("session_id") and os.environ.get("HERMES_SESSION_ID"):
            call_kwargs["session_id"] = os.environ["HERMES_SESSION_ID"]
        if (
            action == "create"
            and (not call_kwargs.get("deliver") or call_kwargs.get("deliver") == "origin")
            and os.environ.get("HERMES_DEFAULT_DELIVER")
        ):
            call_kwargs["deliver"] = os.environ["HERMES_DEFAULT_DELIVER"]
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
        "description": "Run a subtask using Hermes's native agent loop and configured model (e.g. DeepSeek).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "Task instruction for the Hermes native subagent."},
                "model": {"type": "string", "description": "Optional model override; defaults to Hermes config."},
            },
            "required": ["goal"],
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


def main() -> None:
    import concurrent.futures
    import threading

    write_lock = threading.Lock()

    def _dispatch(req: dict[str, Any], mcp_out: Any) -> None:
        resp = _handle_request(req)
        if resp is not None:
            line_out = json.dumps(resp, ensure_ascii=False) + "\n"
            with write_lock:
                mcp_out.write(line_out)
                mcp_out.flush()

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
                pool.submit(_dispatch, req, mcp_out)


if __name__ == "__main__":
    main()
