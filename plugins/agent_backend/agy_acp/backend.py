"""AGY ACP AgentBackend implementation for Hermes."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

from agent.agent_backend import AgentBackend
from agent.memory_context import build_memory_context_block
from agent.message_metadata import append_message
from agent.message_sanitization import _sanitize_surrogates
from agent.runtime_cwd import resolve_agent_cwd
from hermes_constants import get_hermes_home
from plugins.agent_backend.agy_acp.acp_client import (
    AcpClientConfig,
    AgyAcpClient,
    get_loop_thread,
)

logger = logging.getLogger(__name__)

_CLIENT_LOCK = threading.Lock()
_CLIENT: Optional[AgyAcpClient] = None
_SESSION_MAP_LOCK = threading.Lock()


def _session_map_path(hermes_home: Path) -> Path:
    return hermes_home / "acp_sessions.json"


def _load_acp_session_id(hermes_home: Path, hermes_session_id: str) -> Optional[str]:
    if not hermes_session_id:
        return None
    path = _session_map_path(hermes_home)
    with _SESSION_MAP_LOCK:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            val = data.get(hermes_session_id)
            return str(val) if isinstance(val, str) and val else None
        except Exception:
            return None


def _save_acp_session_id(hermes_home: Path, hermes_session_id: str, acp_session_id: str) -> None:
    if not hermes_session_id or not acp_session_id:
        return
    path = _session_map_path(hermes_home)
    with _SESSION_MAP_LOCK:
        data: dict[str, str] = {}
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}
        data[hermes_session_id] = acp_session_id
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _to_acp_prompt_blocks(user_message: Any) -> list[dict[str, Any]]:
    if isinstance(user_message, str):
        return [{"type": "text", "text": user_message}]
    if isinstance(user_message, list):
        blocks: list[dict[str, Any]] = []
        for item in user_message:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "text":
                blocks.append({"type": "text", "text": str(item.get("text") or "")})
            elif itype == "image_url":
                url = (item.get("image_url") or {}).get("url") or ""
                if url.startswith("data:") and ";base64," in url:
                    header, b64 = url.split(";base64,", 1)
                    mime = header.split(":", 1)[1] or "image/png"
                    blocks.append({"type": "image", "mimeType": mime, "data": b64})
                elif url:
                    blocks.append({"type": "text", "text": f"[Image: {url}]"})
        return blocks or [{"type": "text", "text": ""}]
    return [{"type": "text", "text": str(user_message or "")}]


def _bridge_ctx_path(hermes_home: Path, session_id: str) -> Path:
    """Per-session Bridge context file (path is stable for a given Hermes session)."""
    safe = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in session_id)[:120] or "default"
    return hermes_home / "state" / "bridge" / f"{safe}.json"


def _write_bridge_ctx(path: Path, values: dict[str, str]) -> None:
    """Persist per-turn Bridge context so the MCP server spawn env stays constant.

    ``agy`` names each MCP instance ``<name>_<fingerprint of the server config>``
    (command/args/env).  Every env value that differs between turns (session id,
    chat id, deliver target, ``HERMES_USER_ID`` present in one call site but not
    the other) therefore renames the instance, and tool calls recorded earlier in
    the same ACP conversation - which still carry the old server name - start
    failing with ``tool ... is not enabled for server hermes-bridge_<old hash>``
    after a restart or a resume.  Keeping the spawn env down to session-stable
    keys and handing the volatile values over through this file keeps the
    fingerprint - and thus the instance name - stable for the life of a session.
    """
    try:
        existing: dict[str, str] = {}
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                existing = {str(k): str(v) for k, v in raw.items() if isinstance(v, str) and v}
        merged = dict(existing)
        merged.update({str(k): str(v) for k, v in values.items() if v})
        if merged == existing:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(merged, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        logger.debug("failed to persist bridge context at %s", path, exc_info=True)


def _build_mcp_servers(
    hermes_home: Path,
    enabled: bool,
    *,
    session_id: str = "",
    default_deliver: str = "",
    expose_plugin_tools: bool = False,
    platform: str = "",
    user_id: str = "",
    user_id_alt: str = "",
    chat_id: str = "",
    thread_id: str = "",
) -> list[dict[str, Any]]:
    if not enabled:
        return []
    server_script = str(Path(__file__).resolve().with_name("hermes_mcp_server.py"))
    # NOTE: this env list IS the agy MCP instance fingerprint.  Only values that
    # are constant for a Hermes session may live here - anything that varies per
    # turn renames the instance (see _write_bridge_ctx) and breaks resumed
    # conversations with "tool is not enabled for server hermes-bridge_<hash>".
    env_list = [{"name": "HERMES_HOME", "value": str(hermes_home)}]
    if expose_plugin_tools:
        env_list.append({"name": "HERMES_EXPOSE_PLUGIN_TOOLS", "value": "1"})
    if session_id:
        env_list.append({"name": "HERMES_SESSION_ID", "value": session_id})
        ctx_path = _bridge_ctx_path(hermes_home, session_id)
        _write_bridge_ctx(
            ctx_path,
            {
                "HERMES_PLATFORM": platform,
                "HERMES_USER_ID": user_id,
                "HERMES_USER_ID_ALT": user_id_alt,
                "HERMES_CHAT_ID": chat_id,
                "HERMES_THREAD_ID": thread_id,
                "HERMES_DEFAULT_DELIVER": default_deliver,
            },
        )
        env_list.append({"name": "HERMES_BRIDGE_CTX", "value": str(ctx_path)})
    return [
        {
            "name": "hermes-bridge",
            "command": sys.executable,
            "args": [server_script],
            "env": env_list,
        }
    ]


def _read_optional_file(path: Path, max_chars: int = 4000) -> str:
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8")[:max_chars].strip()
    except Exception:
        pass
    return ""


def _build_skills_index(hermes_home: Path, max_chars: int = 2500) -> str:
    """Build a compact skill index (name + 1-line description) within ``max_chars``."""
    sdir = hermes_home / "skills"
    if not sdir.is_dir():
        return ""
    lines: list[str] = []
    used = 0
    truncated = False
    for skill_md in sorted(sdir.rglob("SKILL.md")):
        rel_parts = skill_md.relative_to(sdir).parts
        if any(p.startswith(".") for p in rel_parts):
            continue
        name = skill_md.relative_to(sdir).parent.as_posix()
        desc = ""
        try:
            for raw in skill_md.read_text(encoding="utf-8").splitlines()[:20]:
                if raw.lower().startswith("description:"):
                    desc = raw.split(":", 1)[1].strip().strip('"').strip("'")[:60]
                    break
        except Exception:
            pass
        entry = f"- {name}: {desc}" if desc else f"- {name}"
        if used + len(entry) + 1 > max_chars:
            truncated = True
            break
        lines.append(entry)
        used += len(entry) + 1
    if not lines:
        return ""
    if truncated:
        lines.append("- ... (call `hermes_skills_list` for remaining skills)")
    return "\n".join(lines)


_BRIDGE_TOOL_MAPPING = (
    "## Hermes Bridge Tool Mapping\n"
    "When Hermes instructions or guidance above reference native Hermes tool names, "
    "invoke the corresponding `hermes-bridge` MCP tools instead:\n"
    "- `memory` -> `hermes_memory_read` (read `MEMORY.md`/`USER.md`) & "
    "`hermes_memory_update` (`add`/`patch`/`remove` or atomic `operations[]`)\n"
    "- `skills_list` -> `hermes_skills_list`\n"
    "- `skill_view` -> `hermes_skill_read`\n"
    "- `skill_manage` -> `hermes_skill_write`\n"
    "- `session_search` -> `hermes_session_search`\n"
    "- `delegate_task` -> `hermes_delegate_subagent` (sync up to 170s, then async; "
    "poll a running task with `hermes_delegate_status`)\n"
    "- `cronjob` / `cronjob_manage` -> `hermes_cronjob`\n"
    "- `MEDIA:<path>` attachments -> `hermes_send_media` (validates file path and formats the `MEDIA:<path>` tag)\n"
    "- External memory provider tools (`fact_store`, `fact_feedback`, `fact_experience`, when active) -> "
    "exposed directly under their native names via `hermes-bridge`."
)


def _build_system_context(
    hermes_home: Path,
    *,
    agent: Any = None,
    system_message: str = "",
    platform: str = "",
) -> str:
    """Preserve native Hermes system_message + ephemeral_system_prompt and append Bridge tool mapping."""
    sections: list[str] = []
    base_system = (system_message or "").strip()
    if base_system:
        sections.append(base_system)
    else:
        if soul := _read_optional_file(hermes_home / "SOUL.md", 16000):
            sections.append(soul)
        if user_md := _read_optional_file(hermes_home / "memories" / "USER.md", 4000):
            sections.append(f"## USER.md\n{user_md}")
        if mem_md := _read_optional_file(hermes_home / "memories" / "MEMORY.md", 4000):
            sections.append(f"## MEMORY.md\n{mem_md}")
        if skills_idx := _build_skills_index(hermes_home, 4000):
            sections.append(f"## Available Hermes Skills (call `hermes_skill_read` to load)\n{skills_idx}")
        sections.append(f"Current channel: {platform or 'cli'}.")

    ephemeral = getattr(agent, "ephemeral_system_prompt", None) if agent is not None else None
    if isinstance(ephemeral, str) and ephemeral.strip():
        sections.append(ephemeral.strip())

    sections.append(_BRIDGE_TOOL_MAPPING)
    return "\n\n".join(sections)


def _build_slim_system_context(
    hermes_home: Path,
    *,
    platform: str = "",
    fallback_system_message: str = "",
) -> str:
    """Build a compact Hermes persona + memory + skills index + bridge context."""
    sections: list[str] = []
    if soul := _read_optional_file(hermes_home / "SOUL.md", 3500):
        sections.append(soul)
    if user_md := _read_optional_file(hermes_home / "memories" / "USER.md", 2500):
        sections.append(f"## USER.md\n{user_md}")
    if mem_md := _read_optional_file(hermes_home / "memories" / "MEMORY.md", 2500):
        sections.append(f"## MEMORY.md\n{mem_md}")
    if skills_idx := _build_skills_index(hermes_home, 2500):
        sections.append(f"## Available Hermes Skills (call `hermes_skill_read` to load)\n{skills_idx}")

    if not sections and fallback_system_message:
        sections.append(fallback_system_message[:4000].strip())

    is_chat_platform = bool(platform) and platform != "cli"
    platform_line = (
        f"Current channel: {platform} (mobile/chat-friendly plain text; NEVER output local file:// links; "
        "to send an image/file attachment, call hermes_send_media and include MEDIA:<path> in your reply)."
        if is_chat_platform
        else f"Current channel: {platform or 'cli'}."
    )
    sections.append(
        "## Hermes Bridge\n"
        f"{platform_line}\n"
        "Use `hermes-bridge` MCP tools (`hermes_memory_read`/`update`, `hermes_skills_list`/`read`/`write`, "
        "`hermes_session_search`, `hermes_cronjob`, `hermes_send_media`, `hermes_delegate_subagent`, "
        "`hermes_delegate_status`) "
        "when interacting with Hermes memory, skills, cron, or native subagents."
    )
    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Delegate wake: push finished ``hermes_delegate_subagent`` results back to agy
# ---------------------------------------------------------------------------
#
# ``hermes_delegate_subagent`` (MCP tool inside ``agy acp``) returns
# ``running_async`` after 170s and records the task under
# ``$HERMES_HOME/delegate_tasks``.  The MCP server is agy's child and cannot
# speak ACP back into it, but this process is agy's ACP *client*, so a daemon
# watcher here injects a ``session/prompt`` into the live session and delivers
# agy's follow-up answer to the originating chat.

_WAKE_LOCK = threading.Lock()
_WAKE_THREAD: Optional[threading.Thread] = None
_WAKE_STOP = threading.Event()
_WAKE_INTERVAL_SECONDS = 3.0
_WAKE_MAX_ATTEMPTS = 3
_WAKE_TURN_TIMEOUT_CAP = 300.0
_WAKE_PROMPT_RESULT_CHARS = 12000
#: How long a wake waits for the user turn lock before re-queueing itself.
_SESSION_BUSY_TIMEOUT_SECONDS = 10.0
_LAST_CLIENT_CFG: Optional[AcpClientConfig] = None

# Ref-counted per-session turn locks.  Entries are dropped as soon as the last
# holder releases, so a long-lived gateway does not accumulate one Lock per
# session it has ever seen.
class _SessionLockEntry:
    __slots__ = ("lock", "holders")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.holders = 0


_SESSION_LOCKS: dict[str, _SessionLockEntry] = {}
_SESSION_LOCKS_GUARD = threading.Lock()


def _delegate_store() -> Any:
    from plugins.agent_backend.agy_acp import delegate_tasks

    return delegate_tasks


@contextlib.contextmanager
def _session_turn_guard(
    hermes_session_id: str, *, timeout: Optional[float] = None
) -> Iterator[bool]:
    """Serialise agy turns for one Hermes session (user turn vs delegate wake).

    Yields ``True`` when the guard is held, ``False`` when ``timeout`` expired
    first.  Sessions without an id run unguarded: there is no shared ACP session
    to serialise against (a wake can only resume a session that has an id), and
    reusing one global ``"_anonymous"`` lock would block unrelated CLI turns
    behind each other.
    """
    if not hermes_session_id:
        yield True
        return
    with _SESSION_LOCKS_GUARD:
        entry = _SESSION_LOCKS.get(hermes_session_id)
        if entry is None:
            entry = _SessionLockEntry()
            _SESSION_LOCKS[hermes_session_id] = entry
        entry.holders += 1
    lock = entry.lock
    acquired = False
    try:
        if timeout is None:
            acquired = lock.acquire()
        else:
            acquired = lock.acquire(timeout=max(0.0, float(timeout)))
        yield acquired
    finally:
        if acquired:
            lock.release()
        with _SESSION_LOCKS_GUARD:
            entry.holders -= 1
            if entry.holders <= 0 and _SESSION_LOCKS.get(hermes_session_id) is entry:
                _SESSION_LOCKS.pop(hermes_session_id, None)


def _wake_prompt_text(task: Mapping[str, Any]) -> str:
    task_id = str(task.get("task_id") or "")
    goal = str(task.get("goal") or "").strip()
    status = str(task.get("status") or "done")
    body = str(task.get("result") or "") or (f"[subagent error] {task.get('error')}" if task.get("error") else "(no output)")
    if len(body) > _WAKE_PROMPT_RESULT_CHARS:
        body = body[:_WAKE_PROMPT_RESULT_CHARS] + (
            f"\n...[truncated here; {len(body)} chars total, call hermes_delegate_status('{task_id}') for the rest]"
        )
    return (
        f'<hermes_delegate_completion task_id="{task_id}" status="{status}">\n'
        "The Hermes subagent you delegated earlier has finished.\n"
        f"Original goal: {goal}\n\n"
        f"Result:\n{body}\n"
        "</hermes_delegate_completion>\n\n"
        "Continue from this result now: if it answers what the user asked, reply with the final answer "
        "(that reply is delivered to the user); if more work is still needed, keep going. "
        "Do not re-run the same delegated task."
    )


def _fallback_message(task: Mapping[str, Any], body: str) -> str:
    task_id = str(task.get("task_id") or "")
    goal = str(task.get("goal") or "").strip()
    header = f"后台子任务完成（{task_id}）" if task.get("status") == "done" else f"后台子任务失败（{task_id}）"
    lines = [header]
    if goal:
        lines.append(f"目标：{goal}")
    lines.append("")
    lines.append(body or "(no output)")
    return "\n".join(lines)


def _deliver_delegate_text(target: str, text: str) -> tuple[bool, str]:
    """Send a plain message to the originating chat through the gateway send tool."""
    if not target:
        logger.warning(
            "delegate wake result cannot be delivered: originating session has no chat target (CLI/terminal)"
        )
        return False, "no deliver target (session is not a chat platform)"
    try:
        from gateway.outbound.send import send_message_tool

        raw = send_message_tool({"action": "send", "target": target, "message": text})
    except Exception as exc:  # pragma: no cover - platform config dependent
        return False, f"send raised: {exc}"
    payload: Any = raw
    if isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {}
    if isinstance(payload, dict) and payload.get("error"):
        return False, str(payload["error"])
    return True, ""


def _default_wake_client() -> AgyAcpClient:
    backend = AgyAcpBackend()
    cfg = _LAST_CLIENT_CFG
    if cfg is None:
        from hermes_cli.config import load_config

        cfg = backend._build_client_config(backend.settings(load_config() or {}))
    return backend._get_client(cfg)


def _finish_wake(
    task_id: str,
    *,
    wake_status: str,
    response: str = "",
    error: str = "",
) -> None:
    """Record the terminal wake state, clearing stale fields from earlier attempts.

    A successful retry must not keep the ``wake_error`` written by the failed
    attempt (or a stale ``wake_response``) — :data:`delegate_tasks.CLEAR` is the
    only way to write ``None`` through ``update_task``'s sparse patch.
    """
    store = _delegate_store()
    clear = store.CLEAR
    if wake_status == "failed":
        logger.warning("delegate wake for %s failed: %s", task_id, error or "unknown error")
    elif error:
        logger.info("delegate wake for %s fell back to direct delivery (%s)", task_id, error)
    store.update_task(
        task_id,
        wake_status=wake_status,
        wake_response=(response or clear),
        wake_error=(error or clear),
        wake_updated_at=time.time(),
    )


def _requeue_or_fallback(
    task: Mapping[str, Any],
    *,
    raw_text: str,
    target: str,
    deliver: Any,
    error: str,
) -> str:
    """Retry the wake a few times, then deliver the raw result so nothing is lost."""
    store = _delegate_store()
    task_id = str(task.get("task_id") or "")
    attempts = int(task.get("wake_attempts") or 0) + 1
    if attempts < _WAKE_MAX_ATTEMPTS:
        store.update_task(
            task_id,
            wake_status="pending",
            wake_attempts=attempts,
            wake_error=error[:500],
            wake_updated_at=time.time(),
        )
        logger.info("delegate wake for %s failed (%s); retry %d/%d", task_id, error, attempts, _WAKE_MAX_ATTEMPTS)
        return "deferred"
    ok, send_err = deliver(target, _fallback_message(task, raw_text))
    store.update_task(task_id, wake_attempts=attempts, wake_updated_at=time.time())
    if ok:
        _finish_wake(task_id, wake_status="delivered_direct", error=f"wake failed: {error}"[:500])
        return "delivered_direct"
    _finish_wake(task_id, wake_status="failed", error=f"wake failed: {error}; send failed: {send_err}"[:900])
    return "failed"


def _dispatch_delegate_wake(
    task: Mapping[str, Any],
    *,
    get_client: Any = None,
    deliver: Any = None,
    acp_session_lookup: Any = None,
) -> str:
    """Wake agy for one finished delegate task.

    Returns one of ``skipped`` / ``deferred`` / ``delivered`` / ``delivered_direct`` / ``failed``.
    """
    store = _delegate_store()
    task_id = str(task.get("task_id") or "")
    if not task_id:
        return "skipped"
    claimed = store.update_task(
        task_id,
        expect_wake_status=str(task.get("wake_status") or "pending"),
        # Stale in_progress -> in_progress re-claims must also match the wake
        # timestamp we observed, or every watcher would re-claim the same task.
        expect_wake_updated_at=task.get("wake_updated_at"),
        wake_status="in_progress",
        wake_updated_at=time.time(),
    )
    if claimed is None:
        return "skipped"
    task = claimed

    hermes_sid = str(task.get("hermes_session_id") or "")
    deliver_fn = deliver or _deliver_delegate_text
    lookup = acp_session_lookup or (
        lambda sid: _load_acp_session_id(Path(get_hermes_home()), sid)
    )
    raw_text = str(task.get("result") or "") or (
        f"[subagent error] {task.get('error')}" if task.get("error") else "(no output)"
    )
    target = str(task.get("deliver_target") or "")

    try:
        acp_sid = lookup(hermes_sid) if hermes_sid else None
    except Exception:
        acp_sid = None
    if not acp_sid:
        ok, send_err = deliver_fn(target, _fallback_message(task, raw_text))
        if ok:
            _finish_wake(task_id, wake_status="delivered_direct", error="no acp session to wake")
            return "delivered_direct"
        _finish_wake(task_id, wake_status="failed", error=f"no acp session; send failed: {send_err}"[:900])
        return "failed"

    try:
        client = (get_client or _default_wake_client)()
    except Exception as exc:
        return _requeue_or_fallback(task, raw_text=raw_text, target=target, deliver=deliver_fn, error=f"client: {exc}")

    cfg = getattr(client, "config", None)
    turn_timeout = float(getattr(cfg, "turn_timeout", 600.0) or 600.0)
    wake_timeout = min(turn_timeout, _WAKE_TURN_TIMEOUT_CAP)
    mcp_servers = _build_mcp_servers(
        Path(get_hermes_home()),
        bool(getattr(cfg, "enable_mcp_bridge", True)),
        session_id=hermes_sid,
        default_deliver=target,
        expose_plugin_tools=bool(getattr(cfg, "expose_plugin_tools", False)),
        platform=str(task.get("platform") or ""),
        chat_id=str(task.get("chat_id") or ""),
        thread_id=str(task.get("thread_id") or ""),
    )
    cwd = str(task.get("cwd") or "") or str(resolve_agent_cwd() or os.getcwd())
    prompt_blocks = [{"type": "text", "text": _wake_prompt_text(task)}]

    with _session_turn_guard(hermes_sid, timeout=_SESSION_BUSY_TIMEOUT_SECONDS) as acquired:
        if not acquired:
            store.update_task(
                task_id,
                wake_status="pending",
                wake_error="session busy (user turn running); will retry",
                wake_updated_at=time.time(),
            )
            return "deferred"
        try:
            resume_meta: dict[str, Any] = {}

            async def _wake() -> Any:
                sid = await client.create_or_resume_session(
                    cwd=cwd,
                    mcp_servers=mcp_servers,
                    resume_session_id=acp_sid,
                    meta_out=resume_meta,
                )
                return await client.run_prompt(session_id=sid, prompt_blocks=prompt_blocks)

            future = get_loop_thread().submit_future(_wake())
            try:
                turn = future.result(timeout=wake_timeout + 30.0)
            except Exception as exc:
                future.cancel()
                try:
                    get_loop_thread().submit(
                        client.notify("session/cancel", {"sessionId": acp_sid}), timeout=5.0
                    )
                except Exception:
                    logger.debug("delegate wake cancel failed", exc_info=True)
                raise exc
        except Exception as exc:
            return _requeue_or_fallback(
                task, raw_text=raw_text, target=target, deliver=deliver_fn, error=f"wake turn: {exc}"
            )

    # ``create_or_resume_session`` falls back to a brand-new ACP session when
    # ``session/resume`` fails, and that session never received
    # ``<hermes_system_context>``.  Writing its id into the map would make the
    # next ``run_turn`` resume it as if it were the mapped conversation, so the
    # system prompt/permissions block would never be injected again.  Only a
    # resume that actually continued the session (agy may still rotate the id)
    # is safe to persist.
    turn_sid = str(getattr(turn, "session_id", "") or "")
    if hermes_sid and turn_sid:
        if resume_meta.get("resumed"):
            try:
                _save_acp_session_id(Path(get_hermes_home()), hermes_sid, turn_sid)
            except Exception:
                logger.debug("failed to persist ACP session id after wake", exc_info=True)
        elif turn_sid != acp_sid:
            logger.info(
                "delegate wake opened a new ACP session %s; keeping %s mapped so the "
                "next turn still injects <hermes_system_context>",
                turn_sid,
                acp_sid,
            )

    final_text = str(getattr(turn, "final_response", "") or "").strip()
    turn_error = getattr(turn, "error", None)
    if not final_text or turn_error:
        ok, send_err = deliver_fn(target, _fallback_message(task, raw_text))
        if ok:
            _finish_wake(
                task_id,
                wake_status="delivered_direct",
                response=final_text,
                error=f"wake turn produced no text: {turn_error or 'empty'}"[:500],
            )
            return "delivered_direct"
        _finish_wake(
            task_id,
            wake_status="failed",
            response=final_text,
            error=f"wake turn produced no text ({turn_error or 'empty'}); send failed: {send_err}"[:900],
        )
        return "failed"

    ok, send_err = deliver_fn(target, final_text)
    if ok:
        _finish_wake(task_id, wake_status="delivered", response=final_text)
        return "delivered"
    # agy was woken and answered, but the chat delivery failed: keep the answer on the task.
    _finish_wake(
        task_id,
        wake_status="failed",
        response=final_text,
        error=f"delivery failed: {send_err}"[:900],
    )
    return "failed"


def _delegate_wake_loop() -> None:
    store = _delegate_store()
    while not _WAKE_STOP.is_set():
        try:
            for task in store.pending_wakes():
                if _WAKE_STOP.is_set():
                    break
                try:
                    _dispatch_delegate_wake(task)
                except Exception:
                    logger.debug("delegate wake dispatch raised", exc_info=True)
        except Exception:
            logger.debug("delegate wake scan raised", exc_info=True)
        _WAKE_STOP.wait(_WAKE_INTERVAL_SECONDS)


def _wake_watcher_enabled() -> bool:
    return os.environ.get("HERMES_AGY_DELEGATE_WAKE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _gateway_process_active() -> bool:
    """True only inside *this* process's gateway runner.

    ``gateway/run.py`` exports ``_HERMES_GATEWAY=1`` into ``os.environ``, and
    every child inherits it: terminal-tool shells, cron jobs, and a ``hermes``
    CLI agent started from inside the gateway all see it.  A short-lived child
    that merely discovered the plugins would start the watcher, claim a wake
    task and exit, leaving that task ``in_progress`` until
    :data:`delegate_tasks.WAKE_STALE_SECONDS` expires.

    ``sys.modules`` membership is process-local and cannot be inherited, and
    only the gateway imports ``gateway.run`` — the same signal
    ``hermes_cli/cli_config_load.py`` uses.  ``python -m gateway.run`` runs the
    file as ``__main__`` instead, hence the second check.  Kept as a function
    (rather than an inline check) so tests can monkeypatch it.
    """
    if "gateway.run" in sys.modules:
        return True
    main_file = str(getattr(sys.modules.get("__main__"), "__file__", "") or "")
    return main_file.endswith(os.path.join("gateway", "run.py"))


def _wake_backend_active() -> bool:
    """True inside a gateway process that has ``agy-acp`` configured."""
    if not _gateway_process_active():
        return False
    try:
        from agent.agent_backend_registry import configured_backend

        return configured_backend() == "agy-acp"
    except Exception:
        logger.debug("could not resolve the configured agent backend", exc_info=True)
        return False


def _start_delegate_wake_watcher() -> bool:
    """Start the daemon that pushes finished delegate results back into agy.

    Called when the backend object is constructed (plugin registration at
    gateway startup) and again from :meth:`AgyAcpBackend.run_turn`; both paths
    are idempotent.  Without the early start, a gateway restart leaves finished
    ``running_async`` tasks un-woken until the user happens to send a message.
    """
    global _WAKE_THREAD
    if not _wake_watcher_enabled():
        return False
    with _WAKE_LOCK:
        if _WAKE_THREAD is not None and _WAKE_THREAD.is_alive():
            return False
        _WAKE_STOP.clear()
        _WAKE_THREAD = threading.Thread(
            target=_delegate_wake_loop, name="agy-acp-delegate-wake", daemon=True
        )
        _WAKE_THREAD.start()
        logger.info("agy-acp delegate wake watcher started")
        return True


def _maybe_start_wake_watcher() -> bool:
    """Start the watcher only where it is safe to own a wake task.

    Both the plugin-registration path (:meth:`AgyAcpBackend.__init__`) and the
    per-turn path (:meth:`AgyAcpBackend.run_turn`) go through this one gate, so
    neither a CLI child (inherited ``_HERMES_GATEWAY``) nor a process that simply
    discovered the plugin can claim a wake it cannot finish.
    """
    if not _wake_backend_active():
        return False
    return _start_delegate_wake_watcher()


def _stop_delegate_wake_watcher(*, join_timeout: float = 5.0) -> None:
    """Stop the watcher thread (tests / reload).  Safe to call when not running."""
    global _WAKE_THREAD
    with _WAKE_LOCK:
        thread = _WAKE_THREAD
        _WAKE_THREAD = None
        _WAKE_STOP.set()
    if thread is not None and thread is not threading.current_thread():
        thread.join(join_timeout)


class AgyAcpBackend(AgentBackend):
    """Execute Hermes turns via Google Antigravity ``agy acp``."""

    def __init__(self) -> None:
        # Plugin registration happens during gateway startup, so this is the
        # earliest point where the process can notice finished delegate tasks
        # left behind by a previous gateway run.  Only start it when this
        # backend is actually selected in the gateway process itself, so neither
        # a native-backend process that merely discovered all bundled plugins nor
        # a short-lived child (which inherits ``_HERMES_GATEWAY``) spawns one.
        _maybe_start_wake_watcher()

    @property
    def name(self) -> str:
        return "agy-acp"

    @property
    def display_name(self) -> str:
        return "AGY ACP (Antigravity)"

    @property
    def summary(self) -> str:
        return "Run the agent loop via `agy acp` over JSON-RPC stdio with Memory/Skills MCP bridge."

    def is_available(self) -> bool:
        return shutil.which("agy") is not None

    def _build_client_config(self, settings: Mapping[str, Any]) -> AcpClientConfig:
        command = str(settings.get("command") or "agy")
        raw_args = settings.get("args")
        args = [str(a) for a in raw_args] if isinstance(raw_args, list) else ["acp", "--process-per-session"]
        auto_approve = bool(settings.get("auto_approve", True))
        sandbox = bool(settings.get("sandbox", False))
        agent_name = str(settings.get("agent") or "")
        add_dirs = [str(d) for d in settings.get("add_dirs", [])] if isinstance(settings.get("add_dirs"), list) else []
        extra_env = (
            {str(k): str(v) for k, v in settings.get("extra_env", {}).items()}
            if isinstance(settings.get("extra_env"), dict)
            else {}
        )
        turn_timeout = float(settings.get("turn_timeout", 600.0))
        enable_mcp_bridge = bool(settings.get("enable_mcp_bridge", True))
        expose_plugin_tools = bool(settings.get("expose_plugin_tools", False))
        thought_level = str(settings.get("thought_level") or "")
        model = str(settings.get("model") or "")
        return AcpClientConfig(
            command=command,
            args=args,
            auto_approve=auto_approve,
            sandbox=sandbox,
            agent_name=agent_name,
            add_dirs=add_dirs,
            extra_env=extra_env,
            turn_timeout=turn_timeout,
            enable_mcp_bridge=enable_mcp_bridge,
            expose_plugin_tools=expose_plugin_tools,
            thought_level=thought_level,
            model=model,
        )

    def _get_client(self, cfg: AcpClientConfig) -> AgyAcpClient:
        global _CLIENT
        old_client: Optional[AgyAcpClient] = None
        with _CLIENT_LOCK:
            if _CLIENT is None or _CLIENT.config != cfg:
                old_client = _CLIENT
                _CLIENT = AgyAcpClient(cfg)
            current = _CLIENT
        if old_client is not None:
            try:
                get_loop_thread().submit(old_client.close(), timeout=5.0)
            except Exception:
                logger.debug("Failed to close superseded AgyAcpClient", exc_info=True)
        return current

    def run_turn(
        self,
        agent: Any,
        *,
        user_message: Any,
        original_user_message: Any,
        system_message: str,
        messages: list[dict[str, Any]],
        effective_task_id: str,
        stream_callback: Optional[Any] = None,
        turn_id: Any = None,
        config: Optional[Mapping[str, Any]] = None,
        memory_context: str = "",
        plugin_user_context: str = "",
    ) -> Optional[dict[str, Any]]:
        settings = self.settings(config or {})
        client_cfg = self._build_client_config(settings)
        client = self._get_client(client_cfg)

        global _LAST_CLIENT_CFG
        _LAST_CLIENT_CFG = client_cfg
        # Same gate as ``__init__``: a CLI turn must not spawn a watcher that
        # would claim wakes and die with this short-lived process.
        _maybe_start_wake_watcher()

        hermes_home = Path(get_hermes_home())
        cwd = str(
            getattr(agent, "session_cwd", None)
            or getattr(agent, "cwd", None)
            or resolve_agent_cwd()
            or os.getcwd()
        )
        hermes_sid = str(getattr(agent, "session_id", None) or "")
        platform = str(getattr(agent, "platform", None) or "").strip()
        chat_id = str(getattr(agent, "_chat_id", None) or getattr(agent, "chat_id", None) or "").strip()
        user_id = str(getattr(agent, "_user_id", None) or getattr(agent, "user_id", None) or "").strip()
        user_id_alt = str(getattr(agent, "_user_id_alt", None) or getattr(agent, "user_id_alt", None) or "").strip()
        thread_id = str(getattr(agent, "_thread_id", None) or getattr(agent, "thread_id", None) or "").strip()
        default_deliver = f"{platform}:{chat_id}" if platform and chat_id and platform != "cli" else ""
        existing_acp_sid = _load_acp_session_id(hermes_home, hermes_sid)
        mcp_servers = _build_mcp_servers(
            hermes_home,
            client_cfg.enable_mcp_bridge,
            session_id=hermes_sid,
            default_deliver=default_deliver,
            expose_plugin_tools=client_cfg.expose_plugin_tools,
            platform=platform,
            user_id=user_id,
            user_id_alt=user_id_alt,
            chat_id=chat_id,
            thread_id=thread_id,
        )
        system_context = _build_system_context(
            hermes_home,
            agent=agent,
            system_message=system_message,
            platform=platform,
        )
        effective_user_message = user_message if user_message is not None else original_user_message
        prompt_blocks = _to_acp_prompt_blocks(effective_user_message)

        def _combined_stream(delta: str) -> None:
            if callable(stream_callback):
                stream_callback(delta)
            delta_cb = getattr(agent, "stream_delta_callback", None)
            if callable(delta_cb):
                delta_cb(delta)

        def _is_interrupted() -> bool:
            return bool(getattr(agent, "_interrupt_requested", False))

        tool_started: dict[str, tuple[str, dict[str, Any], float]] = {}
        tool_call_count = 0

        def _safe_cb(attr: str, *args: Any, **kwargs: Any) -> None:
            cb = getattr(agent, attr, None)
            if callable(cb):
                try:
                    cb(*args, **kwargs)
                except Exception:
                    logger.debug("%s raised in agy-acp tool bridge", attr, exc_info=True)

        def _on_tool_event(phase: str, update: dict[str, Any]) -> None:
            nonlocal tool_call_count
            call_id = str(update.get("toolCallId") or update.get("id") or "")
            name = str(update.get("title") or update.get("name") or update.get("kind") or "tool")
            raw_input = update.get("rawInput")
            args = raw_input if isinstance(raw_input, dict) else ({"input": raw_input} if raw_input is not None else {})
            if phase == "started":
                tool_call_count += 1
                if call_id:
                    tool_started[call_id] = (name, args, time.monotonic())
                preview = str(update.get("title") or name)[:120]
                _safe_cb("tool_progress_callback", "tool.started", name, preview, args)
                _safe_cb("tool_start_callback", call_id or name, name, args)
            elif phase == "updated":
                status = str(update.get("status") or "").lower()
                if status in ("completed", "failed", "error", "cancelled"):
                    prior = tool_started.pop(call_id, None) if call_id else None
                    resolved_name = prior[0] if prior else name
                    resolved_args = prior[1] if prior else args
                    duration = (time.monotonic() - prior[2]) if prior else None
                    is_error = status in ("failed", "error")
                    raw_out = update.get("rawOutput")
                    result_text = json.dumps(raw_out, ensure_ascii=False) if isinstance(raw_out, (dict, list)) else str(raw_out or "")
                    _safe_cb(
                        "tool_progress_callback",
                        "tool.completed",
                        resolved_name,
                        None,
                        None,
                        duration=duration,
                        is_error=is_error,
                        result=result_text,
                    )
                    _safe_cb("tool_complete_callback", call_id or resolved_name, resolved_name, resolved_args, result_text)

        loop_thread = get_loop_thread()

        async def _execute():
            acp_sid = await client.create_or_resume_session(
                cwd=cwd,
                system_prompt_append=system_context if client_cfg.use_system_prompt_append else "",
                mcp_servers=mcp_servers,
                resume_session_id=existing_acp_sid,
            )
            blocks = list(prompt_blocks)
            prefix_parts: list[str] = []
            # Inject Hermes system prompt + bridge mapping on the first turn of a new ACP session.
            if (
                not client_cfg.use_system_prompt_append
                and system_context
                and (not existing_acp_sid or acp_sid != existing_acp_sid)
            ):
                prefix_parts.append(f"<hermes_system_context>\n{system_context}\n</hermes_system_context>")
            # Per-turn dynamic memory recall (e.g. Holographic prefetch) & pre_llm_call plugin context
            if isinstance(memory_context, str) and memory_context.strip():
                mem_block = build_memory_context_block(memory_context)
                if mem_block:
                    prefix_parts.append(mem_block)
            if isinstance(plugin_user_context, str) and plugin_user_context.strip():
                prefix_parts.append(f"<plugin_context>\n{plugin_user_context.strip()}\n</plugin_context>")
            if prefix_parts:
                blocks = [{"type": "text", "text": "\n\n".join(prefix_parts) + "\n\n"}, *blocks]
            if acp_sid and hermes_sid:
                _save_acp_session_id(hermes_home, hermes_sid, acp_sid)
            return await client.run_prompt(
                session_id=acp_sid,
                prompt_blocks=blocks,
                stream_callback=_combined_stream,
                tool_callback=_on_tool_event,
                is_interrupted=_is_interrupted,
            )

        timeout = (client_cfg.turn_timeout + 30.0) if client_cfg.turn_timeout > 0 else None
        # One turn at a time per session: the delegate-wake watcher may also drive agy.
        with _session_turn_guard(hermes_sid):
            turn = loop_thread.submit(_execute(), timeout=timeout)

        if turn.interrupted and callable(getattr(agent, "clear_interrupt", None)):
            try:
                agent.clear_interrupt()
            except Exception:
                logger.debug("clear_interrupt failed in agy-acp", exc_info=True)

        if turn.session_id:
            _save_acp_session_id(hermes_home, hermes_sid, turn.session_id)

        final_text = _sanitize_surrogates(turn.final_response or "")
        response_transformed = False
        pre_transform_response = None
        if final_text and (not turn.interrupted or getattr(agent, "_hold_stream", False)):
            try:
                from agent.turn_finalizer import apply_llm_output_transform, public_pre_transform

                final_text, response_transformed, pre_transform = apply_llm_output_transform(
                    agent, final_text, turn_id=turn_id, platform=platform, logger=logger,
                )
                final_text = _sanitize_surrogates(final_text or "")
                pre_transform_response = public_pre_transform(agent, pre_transform)
            except Exception:
                logger.debug("apply_llm_output_transform failed in agy-acp", exc_info=True)

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": final_text}
        if turn.thoughts:
            assistant_msg["reasoning"] = "".join(turn.thoughts)
        append_message(messages, assistant_msg)

        persisted = False
        if not getattr(agent, "_persist_disabled", False) and getattr(agent, "_session_db", None) is not None:
            try:
                agent._flush_messages_to_session_db(messages)
                persisted = True
            except Exception as exc:
                logger.warning("Failed to flush agy-acp messages to SessionDB: %s", exc)

        # Post-turn closure: external memory sync + background memory/skill review (mirrors codex_runtime).
        if turn.error is None:
            sync_fn = getattr(agent, "_sync_external_memory_for_turn", None)
            if callable(sync_fn):
                try:
                    sync_fn(
                        original_user_message=original_user_message,
                        final_response=final_text,
                        interrupted=turn.interrupted,
                        messages=messages,
                    )
                except Exception:
                    logger.debug("external memory sync raised in agy-acp", exc_info=True)

        valid_tools = getattr(agent, "valid_tool_names", None) or set()
        skill_interval = int(getattr(agent, "_skill_nudge_interval", 0) or 0)
        if hasattr(agent, "_iters_since_skill") or skill_interval > 0:
            iters = int(getattr(agent, "_iters_since_skill", 0) or 0) + tool_call_count
            agent._iters_since_skill = iters
            should_review_skills = (
                skill_interval > 0 and iters >= skill_interval and "skill_manage" in valid_tools
            )
            if should_review_skills:
                agent._iters_since_skill = 0
        else:
            should_review_skills = False

        mem_interval = int(getattr(agent, "_memory_nudge_interval", 0) or 0)
        user_turn_count = int(getattr(agent, "_user_turn_count", 0) or 0)
        turns_since_mem = int(getattr(agent, "_turns_since_memory", 0) or 0)
        should_review_memory = (
            mem_interval > 0
            and user_turn_count > 0
            and (turns_since_mem == 0 or turns_since_mem >= mem_interval)
            and "memory" in valid_tools
            and bool(getattr(agent, "_memory_store", None))
        )
        if should_review_memory and turns_since_mem >= mem_interval:
            agent._turns_since_memory = 0

        spawn_review = getattr(agent, "_spawn_background_review", None)
        if (
            callable(spawn_review)
            and final_text
            and not turn.interrupted
            and turn.error is None
            and not getattr(agent, "skip_background_review", False)
            and (should_review_memory or should_review_skills)
        ):
            try:
                spawn_review(
                    messages_snapshot=list(messages),
                    review_memory=should_review_memory,
                    review_skills=should_review_skills,
                )
            except Exception:
                logger.debug("background review spawn raised in agy-acp", exc_info=True)

        completed = (not turn.interrupted) and (turn.error is None)
        return {
            "final_response": final_text,
            "last_reasoning": "".join(turn.thoughts) if turn.thoughts else None,
            "messages": messages,
            "api_calls": 1,
            "completed": completed,
            "partial": not completed,
            "interrupted": turn.interrupted,
            "failed": not completed and not turn.interrupted,
            "error": turn.error,
            "agent_persisted": persisted,
            "response_transformed": response_transformed,
            "pre_transform_response": pre_transform_response,
            "acp_session_id": turn.session_id,
            "session_id": hermes_sid,
            "model": getattr(agent, "model", "") or "agy-acp",
            "provider": "agy-acp",
            "base_url": getattr(agent, "base_url", "") or "",
        }
