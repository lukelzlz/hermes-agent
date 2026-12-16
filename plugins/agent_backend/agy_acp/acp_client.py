"""Async JSON-RPC 2.0 stdio client for ``agy acp`` (Agent Client Protocol)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_READER_LIMIT = 16 * 1024 * 1024  # 16 MiB line limit for large tool/diff payloads


@dataclass
class AcpClientConfig:
    command: str = "agy"
    args: list[str] = field(default_factory=lambda: ["acp", "--process-per-session"])
    auto_approve: bool = True
    sandbox: bool = False
    agent_name: str = ""
    add_dirs: list[str] = field(default_factory=list)
    extra_env: dict[str, str] = field(default_factory=dict)
    turn_timeout: float = 600.0
    init_timeout: float = 20.0
    enable_mcp_bridge: bool = True
    expose_plugin_tools: bool = False
    thought_level: str = ""
    model: str = ""
    use_system_prompt_append: bool = False

    def build_argv(self) -> list[str]:
        argv = [self.command, *self.args]
        if self.auto_approve and "--dangerously-skip-permissions" not in argv:
            argv.append("--dangerously-skip-permissions")
        if self.sandbox and "--sandbox" not in argv:
            argv.append("--sandbox")
        if self.agent_name and "--agent" not in argv:
            argv.extend(["--agent", self.agent_name])
        for d in self.add_dirs:
            argv.extend(["--add-dir", d])
        return argv


@dataclass
class AcpTurnResult:
    session_id: str
    final_response: str
    thoughts: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = "end_turn"
    interrupted: bool = False
    error: Optional[str] = None


class _AsyncLoopThread:
    """Dedicated daemon event-loop thread so sync callers can drive async stdio cleanly."""

    def __init__(self) -> None:
        self._ready = threading.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread = threading.Thread(target=self._run, name="agy-acp-loop", daemon=True)
        self._thread.start()
        self._ready.wait()

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        loop.run_forever()

    def submit(self, coro: Any, timeout: Optional[float] = None) -> Any:
        assert self._loop is not None
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout if timeout and timeout > 0 else None)

    def submit_future(self, coro: Any) -> Any:
        """Like :meth:`submit`, but return the concurrent future so callers can time out / cancel."""
        assert self._loop is not None
        return asyncio.run_coroutine_threadsafe(coro, self._loop)


_LOOP_THREAD_LOCK = threading.Lock()
_LOOP_THREAD: Optional[_AsyncLoopThread] = None


def get_loop_thread() -> _AsyncLoopThread:
    global _LOOP_THREAD
    with _LOOP_THREAD_LOCK:
        if _LOOP_THREAD is None:
            _LOOP_THREAD = _AsyncLoopThread()
        return _LOOP_THREAD


def _extract_chunk_text(update: dict[str, Any]) -> str:
    content = update.get("content")
    if isinstance(content, dict):
        return str(content.get("text") or "")
    if isinstance(content, list):
        return "".join(
            str(b.get("text") or "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    if isinstance(update.get("text"), str):
        return update["text"]
    return ""


class AgyAcpClient:
    """Long-lived ``agy acp`` subprocess client supporting multi-session JSON-RPC 2.0."""

    def __init__(self, config: AcpClientConfig) -> None:
        self.config = config
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._reader_task: Optional[asyncio.Task] = None
        self._stderr_task: Optional[asyncio.Task] = None
        self._write_lock = asyncio.Lock()
        self._init_lock = asyncio.Lock()
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._initialized = False
        self._agent_capabilities: dict[str, Any] = {}
        self._turn_handlers: dict[str, dict[str, Any]] = {}

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def ensure_started(self) -> None:
        async with self._init_lock:
            if self.is_alive and self._initialized:
                return
            await self._close_locked()
            argv = self.config.build_argv()
            env = os.environ.copy()
            env.update(self.config.extra_env)
            logger.info("Spawning agy acp subprocess: %s", " ".join(argv))
            self._proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=_READER_LIMIT,
                env=env,
            )
            self._reader_task = asyncio.create_task(self._read_stdout())
            self._stderr_task = asyncio.create_task(self._read_stderr())

            init_resp = await self.request(
                "initialize",
                {
                    "protocolVersion": 1,
                    "clientCapabilities": {
                        "fs": {"readTextFile": False, "writeTextFile": False},
                        "terminal": False,
                    },
                    "clientInfo": {"name": "hermes-agent", "version": "1.0.0"},
                },
                timeout=self.config.init_timeout,
            )
            self._agent_capabilities = init_resp.get("agentCapabilities") or {}
            self._initialized = True

    async def _close_locked(self) -> None:
        self._initialized = False
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(ConnectionError("ACP subprocess closed"))
        self._pending.clear()
        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
        self._reader_task = None
        self._stderr_task = None
        if self._proc is not None:
            if self._proc.returncode is None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.close()
                    self._proc.terminate()
                    await asyncio.wait_for(self._proc.wait(), timeout=3.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            self._proc = None

    async def close(self) -> None:
        async with self._init_lock:
            await self._close_locked()

    async def _write_message(self, payload: dict[str, Any]) -> None:
        if not self.is_alive or self._proc is None or self._proc.stdin is None:
            raise ConnectionError("agy acp process is not running")
        line = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            self._proc.stdin.write(line)
            await self._proc.stdin.drain()

    async def request(
        self, method: str, params: Optional[dict[str, Any]] = None, *, timeout: Optional[float] = None
    ) -> dict[str, Any]:
        self._next_id += 1
        req_id = self._next_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        try:
            await self._write_message(msg)
            return await asyncio.wait_for(fut, timeout=timeout if timeout and timeout > 0 else None)
        finally:
            self._pending.pop(req_id, None)

    async def notify(self, method: str, params: Optional[dict[str, Any]] = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        await self._write_message(msg)

    async def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        try:
            while True:
                raw = await self._proc.stderr.readline()
                if not raw:
                    break
                text = raw.decode("utf-8", errors="replace").rstrip()
                if text:
                    logger.debug("[agy acp stderr] %s", text)
        except asyncio.CancelledError:
            pass

    async def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                raw = await self._proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("Ignoring non-JSON line from agy acp: %s", line[:200])
                    continue
                await self._dispatch_message(msg)
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("agy acp stdout reader crashed")
        finally:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(ConnectionError("agy acp stdout closed"))
            self._pending.clear()

    async def _dispatch_message(self, msg: dict[str, Any]) -> None:
        # 1. Response to our outgoing request
        if "id" in msg and ("result" in msg or "error" in msg) and "method" not in msg:
            fut = self._pending.get(msg["id"])
            if fut is not None and not fut.done():
                if "error" in msg:
                    err = msg["error"]
                    err_msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                    fut.set_exception(RuntimeError(f"ACP error ({msg.get('id')}): {err_msg}"))
                else:
                    fut.set_result(msg.get("result") or {})
            return

        method = msg.get("method")
        params = msg.get("params") or {}

        # 2. Reverse request from agy acp (e.g., session/request_permission)
        if "id" in msg and method:
            req_id = msg["id"]
            if method == "session/request_permission":
                asyncio.create_task(self._handle_permission_request(req_id, params))
            else:
                await self._write_message({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unsupported client method: {method}"},
                })
            return

        # 3. One-way notification (e.g., session/update)
        if method == "session/update":
            self._handle_session_update(params)

    async def _handle_permission_request(self, req_id: Any, params: dict[str, Any]) -> None:
        session_id = str(params.get("sessionId") or "")
        handler = self._turn_handlers.get(session_id) or {}
        perm_cb = handler.get("permission_callback")
        options = params.get("options") or []

        approved = self.config.auto_approve
        if not approved and callable(perm_cb):
            try:
                approved = bool(await asyncio.to_thread(perm_cb, params))
            except Exception:
                logger.exception("permission_callback failed; denying request")
                approved = False

        if approved:
            chosen_id = None
            for opt in options:
                if isinstance(opt, dict) and opt.get("kind") in ("allow_once", "allow_always"):
                    chosen_id = opt.get("optionId")
                    break
            if chosen_id is None and options and isinstance(options[0], dict):
                chosen_id = options[0].get("optionId")
            result = (
                {"outcome": {"outcome": "selected", "optionId": chosen_id}}
                if chosen_id is not None
                else {"outcome": {"outcome": "cancelled"}}
            )
        else:
            result = {"outcome": {"outcome": "cancelled"}}

        await self._write_message({"jsonrpc": "2.0", "id": req_id, "result": result})

    def _handle_session_update(self, params: dict[str, Any]) -> None:
        session_id = str(params.get("sessionId") or "")
        handler = self._turn_handlers.get(session_id)
        if not handler:
            return
        update = params.get("update") or {}
        kind = str(update.get("sessionUpdate") or update.get("type") or "").lower()

        if kind in ("agent_message_chunk", "agentmessagechunk"):
            text = _extract_chunk_text(update)
            if text:
                handler["chunks"].append(text)
                cb = handler.get("stream_callback")
                if callable(cb):
                    try:
                        cb(text)
                    except Exception:
                        logger.debug("stream_callback raised", exc_info=True)
        elif kind in ("agent_thought_chunk", "agentthoughtchunk"):
            text = _extract_chunk_text(update)
            if text:
                handler["thoughts"].append(text)
        elif kind in ("tool_call", "toolcall"):
            handler["tool_calls"].append(update)
            tcb = handler.get("tool_callback")
            if callable(tcb):
                try:
                    tcb("started", update)
                except Exception:
                    logger.debug("tool_callback raised on tool_call", exc_info=True)
        elif kind in ("tool_call_update", "toolcallupdate"):
            handler["tool_calls"].append(update)
            tcb = handler.get("tool_callback")
            if callable(tcb):
                try:
                    tcb("updated", update)
                except Exception:
                    logger.debug("tool_callback raised on tool_call_update", exc_info=True)

    async def create_or_resume_session(
        self,
        *,
        cwd: str,
        system_prompt_append: str = "",
        mcp_servers: Optional[list[dict[str, Any]]] = None,
        resume_session_id: Optional[str] = None,
        meta_out: Optional[dict[str, Any]] = None,
    ) -> str:
        """Return an ACP session id, resuming ``resume_session_id`` when possible.

        A failed resume silently falls back to ``session/new``; callers that
        persist the returned id (delegate wake) need to know which happened, so
        pass ``meta_out`` and read ``meta_out["resumed"]`` afterwards.
        """
        await self.ensure_started()
        sid: Optional[str] = None
        resumed = False
        if resume_session_id:
            try:
                res = await self.request(
                    "session/resume",
                    {
                        "sessionId": resume_session_id,
                        "cwd": cwd,
                        "mcpServers": mcp_servers or [],
                    },
                    timeout=self.config.init_timeout,
                )
                sid = str(res.get("sessionId") or resume_session_id)
                resumed = True
            except Exception as exc:
                logger.info("session/resume failed for %s (%s); creating new session", resume_session_id, exc)

        if meta_out is not None:
            meta_out["resumed"] = resumed
            meta_out["requested_session_id"] = resume_session_id or ""

        if not sid:
            params: dict[str, Any] = {
                "cwd": cwd,
                "mcpServers": mcp_servers or [],
            }
            if system_prompt_append and self.config.use_system_prompt_append:
                params["_meta"] = {
                    "antigravity": {
                        "systemPrompt": {"append": system_prompt_append},
                    }
                }
            res = await self.request("session/new", params, timeout=self.config.init_timeout)
            sid = str(res.get("sessionId") or "")
            if not sid:
                raise RuntimeError(f"agy acp session/new did not return sessionId: {res}")

        await self._apply_session_config(sid)
        return sid

    async def _apply_session_config(self, session_id: str) -> None:
        if self.config.model:
            try:
                await self.request(
                    "session/set_config_option",
                    {"sessionId": session_id, "configId": "model", "value": self.config.model},
                    timeout=self.config.init_timeout,
                )
            except Exception as exc:
                logger.debug("Failed to set ACP model=%s: %s", self.config.model, exc)
        if self.config.thought_level:
            try:
                await self.request(
                    "session/set_config_option",
                    {"sessionId": session_id, "configId": "thought_level", "value": self.config.thought_level},
                    timeout=self.config.init_timeout,
                )
            except Exception as exc:
                logger.debug("Failed to set ACP thought_level=%s: %s", self.config.thought_level, exc)

    async def run_prompt(
        self,
        *,
        session_id: str,
        prompt_blocks: list[dict[str, Any]],
        stream_callback: Optional[Callable[[str], Any]] = None,
        tool_callback: Optional[Callable[[str, dict[str, Any]], Any]] = None,
        permission_callback: Optional[Callable[[dict[str, Any]], bool]] = None,
        is_interrupted: Optional[Callable[[], bool]] = None,
    ) -> AcpTurnResult:
        state: dict[str, Any] = {
            "chunks": [],
            "thoughts": [],
            "tool_calls": [],
            "stream_callback": stream_callback,
            "tool_callback": tool_callback,
            "permission_callback": permission_callback,
        }
        self._turn_handlers[session_id] = state

        async def _watch_interrupt() -> None:
            if not callable(is_interrupted):
                return
            while True:
                await asyncio.sleep(0.2)
                if is_interrupted():
                    try:
                        await self.notify("session/cancel", {"sessionId": session_id})
                    except Exception:
                        pass
                    return

        watcher = asyncio.create_task(_watch_interrupt()) if callable(is_interrupted) else None
        try:
            timeout = self.config.turn_timeout if self.config.turn_timeout > 0 else None
            res = await self.request(
                "session/prompt",
                {"sessionId": session_id, "prompt": prompt_blocks},
                timeout=timeout,
            )
            stop_reason = str(res.get("stopReason") or "end_turn")
            interrupted = stop_reason == "cancelled" or (callable(is_interrupted) and bool(is_interrupted()))
            return AcpTurnResult(
                session_id=session_id,
                final_response="".join(state["chunks"]),
                thoughts=state["thoughts"],
                tool_calls=state["tool_calls"],
                stop_reason=stop_reason,
                interrupted=interrupted,
            )
        except Exception as exc:
            logger.exception("agy acp session/prompt failed")
            return AcpTurnResult(
                session_id=session_id,
                final_response="".join(state["chunks"]) or f"AGY ACP turn failed: {exc}",
                thoughts=state["thoughts"],
                tool_calls=state["tool_calls"],
                stop_reason="error",
                interrupted=callable(is_interrupted) and bool(is_interrupted()),
                error=str(exc),
            )
        finally:
            if watcher is not None and not watcher.done():
                watcher.cancel()
            self._turn_handlers.pop(session_id, None)
