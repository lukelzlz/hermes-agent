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
) -> list[dict[str, Any]]:
    if not enabled:
        return []
    server_script = str(Path(__file__).resolve().with_name("hermes_mcp_server.py"))
    env_list = [{"name": "HERMES_HOME", "value": str(hermes_home)}]
    if session_id:
        env_list.append({"name": "HERMES_SESSION_ID", "value": session_id})
    if default_deliver:
        env_list.append({"name": "HERMES_DEFAULT_DELIVER", "value": default_deliver})
    return [
        {
            "name": "hermes-bridge",
            "command": sys.executable,
            "args": [server_script],
            "env": env_list,
        }
    ]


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
    ) -> Optional[dict[str, Any]]:
        settings = self.settings(config or {})
        client_cfg = self._build_client_config(settings)
        client = self._get_client(client_cfg)

        hermes_home = Path(get_hermes_home())
        cwd = str(getattr(agent, "cwd", None) or resolve_agent_cwd() or os.getcwd())
        hermes_sid = str(getattr(agent, "session_id", None) or "")
        platform = str(getattr(agent, "platform", None) or "").strip()
        chat_id = str(getattr(agent, "chat_id", None) or "").strip()
        default_deliver = f"{platform}:{chat_id}" if platform and chat_id and platform != "cli" else ""
        existing_acp_sid = _load_acp_session_id(hermes_home, hermes_sid)
        mcp_servers = _build_mcp_servers(
            hermes_home,
            client_cfg.enable_mcp_bridge,
            session_id=hermes_sid,
            default_deliver=default_deliver,
        )
        prompt_blocks = _to_acp_prompt_blocks(original_user_message if original_user_message is not None else user_message)

        def _combined_stream(delta: str) -> None:
            if callable(stream_callback):
                stream_callback(delta)
            delta_cb = getattr(agent, "stream_delta_callback", None)
            if callable(delta_cb):
                delta_cb(delta)

        def _is_interrupted() -> bool:
            return bool(getattr(agent, "_interrupt_requested", False))

        tool_started: dict[str, tuple[str, dict[str, Any], float]] = {}

        def _safe_cb(attr: str, *args: Any, **kwargs: Any) -> None:
            cb = getattr(agent, attr, None)
            if callable(cb):
                try:
                    cb(*args, **kwargs)
                except Exception:
                    logger.debug("%s raised in agy-acp tool bridge", attr, exc_info=True)

        def _on_tool_event(phase: str, update: dict[str, Any]) -> None:
            call_id = str(update.get("toolCallId") or update.get("id") or "")
            name = str(update.get("title") or update.get("name") or update.get("kind") or "tool")
            raw_input = update.get("rawInput")
            args = raw_input if isinstance(raw_input, dict) else ({"input": raw_input} if raw_input is not None else {})
            if phase == "started":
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
                system_prompt_append=system_message if client_cfg.use_system_prompt_append else "",
                mcp_servers=mcp_servers,
                resume_session_id=existing_acp_sid,
            )
            blocks = list(prompt_blocks)
            # Inject Hermes system context into the first turn of a new ACP session rather than
            # _meta.antigravity.systemPrompt.append, which can trigger upstream 429 on large prompts.
            if (
                not client_cfg.use_system_prompt_append
                and system_message
                and (not existing_acp_sid or acp_sid != existing_acp_sid)
            ):
                blocks = [
                    {"type": "text", "text": f"<hermes_system_context>\n{system_message}\n</hermes_system_context>\n\n"},
                    *blocks,
                ]
            return await client.run_prompt(
                session_id=acp_sid,
                prompt_blocks=blocks,
                stream_callback=_combined_stream,
                tool_callback=_on_tool_event,
                is_interrupted=_is_interrupted,
            )

        timeout = (client_cfg.turn_timeout + 30.0) if client_cfg.turn_timeout > 0 else None
        turn = loop_thread.submit(_execute(), timeout=timeout)

        if turn.session_id:
            _save_acp_session_id(hermes_home, hermes_sid, turn.session_id)

        final_text = _sanitize_surrogates(turn.final_response or "")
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
            "acp_session_id": turn.session_id,
            "session_id": hermes_sid,
            "model": getattr(agent, "model", "") or "agy-acp",
            "provider": "agy-acp",
            "base_url": getattr(agent, "base_url", "") or "",
        }
