"""AGY ACP AgentBackend implementation for Hermes."""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Optional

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
    env_list = [{"name": "HERMES_HOME", "value": str(hermes_home)}]
    if session_id:
        env_list.append({"name": "HERMES_SESSION_ID", "value": session_id})
    if default_deliver:
        env_list.append({"name": "HERMES_DEFAULT_DELIVER", "value": default_deliver})
    if expose_plugin_tools:
        env_list.append({"name": "HERMES_EXPOSE_PLUGIN_TOOLS", "value": "1"})
    for env_key, val in (
        ("HERMES_PLATFORM", platform),
        ("HERMES_USER_ID", user_id),
        ("HERMES_USER_ID_ALT", user_id_alt),
        ("HERMES_CHAT_ID", chat_id),
        ("HERMES_THREAD_ID", thread_id),
    ):
        if val:
            env_list.append({"name": env_key, "value": val})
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
    "- `delegate_task` -> `hermes_delegate_subagent`\n"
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
        "`hermes_session_search`, `hermes_cronjob`, `hermes_send_media`, `hermes_delegate_subagent`) "
        "when interacting with Hermes memory, skills, cron, or native subagents."
    )
    return "\n\n".join(sections)


class AgyAcpBackend(AgentBackend):
    """Execute Hermes turns via Google Antigravity ``agy acp``."""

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
            return await client.run_prompt(
                session_id=acp_sid,
                prompt_blocks=blocks,
                stream_callback=_combined_stream,
                tool_callback=_on_tool_event,
                is_interrupted=_is_interrupted,
            )

        timeout = (client_cfg.turn_timeout + 30.0) if client_cfg.turn_timeout > 0 else None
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
