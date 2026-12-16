"""Unit & integration tests for AgentBackend registry, agy-acp plugin, and Hermes MCP bridge."""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _no_wake_watcher_leak(monkeypatch):
    """Stop the delegate-wake watcher around every test.

    A watcher left running by one test scans the task store of the next one
    (``HERMES_HOME`` is monkeypatched per test) and would make unrelated tests
    flaky.  ``gateway.run`` is also removed from ``sys.modules`` so the process
    looks like a non-gateway by default: in a full-suite run it may already be
    imported, and a test that merely builds the backend would then start a
    watcher on the *real* ``HERMES_HOME``.  Tests that need the gateway opt in
    explicitly with ``monkeypatch.setitem``.
    """
    from plugins.agent_backend.agy_acp import backend as agy_backend

    agy_backend._stop_delegate_wake_watcher()
    monkeypatch.delitem(sys.modules, "gateway.run", raising=False)
    try:
        yield
    finally:
        agy_backend._stop_delegate_wake_watcher()


def test_agent_backend_registry_loads_bundled_agy_acp(monkeypatch):
    from agent.agent_backend_registry import configured_backend, get_active_backend

    monkeypatch.setenv("HERMES_AGENT_BACKEND", "agy-acp")
    assert configured_backend() == "agy-acp"
    # Hermes subagents and cron jobs default back to native (e.g. DeepSeek)
    assert configured_backend(SimpleNamespace(platform="subagent")) == "native"
    assert configured_backend(SimpleNamespace(platform="cron")) == "native"
    assert configured_backend(SimpleNamespace(platform="subagent", backend="agy-acp")) == "agy-acp"
    backend = get_active_backend("agy-acp")
    assert backend is not None
    assert backend.name == "agy-acp"


def _mcp_session(env: dict, requests: list[dict]) -> dict:
    """Run one stdio MCP session and index the replies by JSON-RPC id.

    The bridge dispatches from an 8-worker pool, so replies arrive in completion
    order; a test that reads by position is chasing a race.
    """
    proc = subprocess.run(
        [sys.executable, "-m", "plugins.agent_backend.agy_acp.hermes_mcp_server"],
        input="\n".join(json.dumps(r) for r in requests) + "\n",
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
        check=True,
    )
    responses = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    return {resp["id"]: resp for resp in responses}


def test_hermes_mcp_server_memory_and_skills_roundtrip(tmp_path):
    env = os.environ.copy()
    env["HERMES_HOME"] = str(tmp_path)
    # Writes and the reads that must observe them run in *separate* sessions:
    # inside one session the handlers run concurrently, so a read can beat its
    # own write (and always did once the dispatch pool was added).
    writes = _mcp_session(
        env,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "hermes_memory_update", "arguments": {"action": "add", "target": "memory", "content": "Prefer uv over pip"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "hermes_skill_write", "arguments": {"name": "deploy-app", "content": "---\nname: deploy-app\ndescription: Deploy helper\n---\nRun deploy"}},
            },
        ],
    )
    assert set(writes) == {1, 2, 3, 5}, "the notification must not be answered"
    tool_names = {t["name"] for t in writes[2]["result"]["tools"]}
    assert {
        "hermes_memory_read", "hermes_memory_update", "hermes_skills_list",
        "hermes_skill_write", "hermes_session_search", "hermes_delegate_subagent",
        "hermes_delegate_status", "hermes_cronjob", "hermes_send_media",
    } <= tool_names
    assert writes[3]["result"]["isError"] is False
    assert writes[5]["result"]["isError"] is False

    reads = _mcp_session(
        env,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "hermes_memory_read", "arguments": {"target": "memory"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "hermes_skills_list", "arguments": {}},
            },
        ],
    )
    assert "Prefer uv over pip" in reads[4]["result"]["content"][0]["text"]
    assert "deploy-app: Deploy helper" in reads[6]["result"]["content"][0]["text"]

    # Test hermes_send_media & .env guard
    sample = tmp_path / "chart.png"
    sample.write_bytes(b"png")
    env_file = tmp_path / ".env"
    env_file.write_text("SECRET=1", encoding="utf-8")
    media_reqs = [
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "hermes_send_media", "arguments": {"path": str(sample)}}},
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "hermes_send_media", "arguments": {"path": str(env_file)}}},
    ]
    proc2 = subprocess.run(
        [sys.executable, "-m", "plugins.agent_backend.agy_acp.hermes_mcp_server"],
        input="\n".join(json.dumps(r) for r in media_reqs) + "\n",
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
        check=True,
    )
    media_resps = [json.loads(line) for line in proc2.stdout.strip().splitlines() if line.strip()]
    media_by_id = {resp["id"]: resp for resp in media_resps}
    assert f"MEDIA:{sample.resolve()}" in media_by_id[10]["result"]["content"][0]["text"]
    assert "refusing to expose .env" in media_by_id[11]["result"]["content"][0]["text"]


def test_agy_acp_client_with_mock_acp_subprocess(tmp_path):
    mock_server = tmp_path / "mock_acp.py"
    mock_server.write_text(
        """
import json, sys
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    m = req.get("method")
    rid = req.get("id")
    if m == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": 1, "agentCapabilities": {"loadSession": True}}}), flush=True)
    elif m == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": "acp-sess-1"}}), flush=True)
    elif m == "session/prompt":
        sid = req["params"]["sessionId"]
        # Trigger a reverse permission request first
        print(json.dumps({"jsonrpc": "2.0", "id": 99, "method": "session/request_permission", "params": {"sessionId": sid, "options": [{"optionId": "allow-1", "kind": "allow_once"}]}}), flush=True)
        perm_resp = json.loads(sys.stdin.readline())
        assert perm_resp["result"]["outcome"]["optionId"] == "allow-1"
        # Stream two chunks
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Hello "}}}}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "from ACP!"}}}}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}}), flush=True)
""",
        encoding="utf-8",
    )

    from plugins.agent_backend.agy_acp.acp_client import AcpClientConfig, AgyAcpClient, get_loop_thread

    cfg = AcpClientConfig(command=sys.executable, args=[str(mock_server)], auto_approve=True)
    client = AgyAcpClient(cfg)
    chunks: list[str] = []
    tool_events: list[tuple[str, dict]] = []

    async def _run():
        sid = await client.create_or_resume_session(cwd=str(tmp_path), system_prompt_append="You are Hermes.")
        res = await client.run_prompt(
            session_id=sid,
            prompt_blocks=[{"type": "text", "text": "hi"}],
            stream_callback=chunks.append,
            tool_callback=lambda phase, upd: tool_events.append((phase, upd)),
        )
        await client.close()
        return res

    result = get_loop_thread().submit(_run(), timeout=15)
    assert result.session_id == "acp-sess-1"
    assert result.final_response == "Hello from ACP!"
    assert chunks == ["Hello ", "from ACP!"]
    assert result.error is None


def test_turn_without_loop_dispatches_to_agent_backend(monkeypatch):
    from agent.conversation_loop import _turn_without_loop

    called = {}

    class _FakeBackend:
        name = "fake"

        def run_turn(self, agent, **kwargs):
            called["kwargs"] = kwargs
            return {"final_response": "from-backend", "messages": kwargs["messages"], "completed": True}

    monkeypatch.setattr("agent.agent_backend_registry.configured_backend", lambda _a: "fake")
    monkeypatch.setattr("agent.agent_backend_registry.get_active_backend", lambda _n: _FakeBackend())

    agent = SimpleNamespace(api_mode="chat_completions")
    state = SimpleNamespace(
        user_message="hi",
        original_user_message="hi",
        active_system_prompt="sys",
        messages=[{"role": "user", "content": "hi"}],
        effective_task_id="t1",
        turn_id="turn1",
    )
    res = _turn_without_loop(agent, state, "", stream_callback=lambda d: None)
    assert res["final_response"] == "from-backend"
    assert called["kwargs"]["system_message"] == "sys"


def test_backend_forwards_tool_progress_callbacks(monkeypatch, tmp_path):
    from plugins.agent_backend.agy_acp.acp_client import AcpTurnResult
    from plugins.agent_backend.agy_acp.backend import AgyAcpBackend

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    events: list[tuple] = []

    class _FakeClient:
        config = None

        async def create_or_resume_session(self, **_kwargs):
            return "acp-1"

        async def run_prompt(self, *, tool_callback=None, stream_callback=None, **_kwargs):
            tool_callback("started", {"toolCallId": "tc1", "title": "run_command", "rawInput": {"cmd": "ls"}})
            tool_callback("updated", {"toolCallId": "tc1", "status": "completed", "rawOutput": "ok"})
            stream_callback("done")
            return AcpTurnResult(session_id="acp-1", final_response="done")

    backend = AgyAcpBackend()
    monkeypatch.setattr(backend, "_get_client", lambda _cfg: _FakeClient())

    agent = SimpleNamespace(
        session_id="s1",
        cwd=str(tmp_path),
        _persist_disabled=True,
        _session_db=None,
        tool_progress_callback=lambda *a, **kw: events.append(("progress", a, kw)),
        tool_start_callback=lambda *a: events.append(("start", a)),
        tool_complete_callback=lambda *a: events.append(("complete", a)),
    )
    res = backend.run_turn(
        agent,
        user_message="hi",
        original_user_message="hi",
        system_message="sys",
        messages=[{"role": "user", "content": "hi"}],
        effective_task_id="t1",
    )
    assert res["final_response"] == "done"
    assert [e[0] for e in events] == ["progress", "start", "progress", "complete"]
    assert events[0][1][0] == "tool.started"
    assert events[2][1][0] == "tool.completed"


def test_mcp_server_exposes_plugin_registered_tools(monkeypatch):
    from plugins.agent_backend.agy_acp import hermes_mcp_server
    from tools.registry import registry

    monkeypatch.setenv("HERMES_EXPOSE_PLUGIN_TOOLS", "1")

    class _FakeMgr:
        _plugin_tool_names = {"demo_plugin_echo"}

    registry.register(
        name="demo_plugin_echo",
        toolset="plugins",
        schema={"description": "Echo from plugin", "parameters": {"type": "object", "properties": {"msg": {"type": "string"}}}},
        handler=lambda args, **_kw: f"echo:{args.get('msg', '')}",
    )
    monkeypatch.setattr(hermes_mcp_server, "_ensure_hermes_plugins_loaded", lambda: (_FakeMgr(), registry))

    listed = hermes_mcp_server._handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert "demo_plugin_echo" in names

    called = hermes_mcp_server._handle_request({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "demo_plugin_echo", "arguments": {"msg": "hello"}},
    })
    assert called["result"]["isError"] is False
    assert called["result"]["content"][0]["text"] == "echo:hello"


def test_build_mcp_servers_carries_deliver_and_session_env(tmp_path):
    import json

    from plugins.agent_backend.agy_acp.backend import _build_mcp_servers

    servers = _build_mcp_servers(tmp_path, True, session_id="s-99", default_deliver="qqbot:12345")
    env_map = {e["name"]: e["value"] for e in servers[0]["env"]}
    assert env_map["HERMES_SESSION_ID"] == "s-99"
    # Volatile values travel through the per-session context file, never the env:
    # agy fingerprints the env to name the MCP instance, so the env must stay
    # constant for a session or resumed conversations lose their tool bindings.
    assert "HERMES_DEFAULT_DELIVER" not in env_map
    ctx = json.loads(open(env_map["HERMES_BRIDGE_CTX"], encoding="utf-8").read())
    assert ctx["HERMES_DEFAULT_DELIVER"] == "qqbot:12345"


def test_build_mcp_servers_env_is_stable_across_turn_contexts(tmp_path):
    from plugins.agent_backend.agy_acp.backend import _build_mcp_servers

    def _env(**kw):
        servers = _build_mcp_servers(tmp_path, True, session_id="s-77", **kw)
        return [(e["name"], e["value"]) for e in servers[0]["env"]]

    # A chat turn carries platform/user/chat; a delegate-wake turn does not.
    chat = _env(default_deliver="telegram:1", platform="telegram", user_id="1", chat_id="1")
    wake = _env(default_deliver="telegram:1", platform="telegram", chat_id="1")
    empty = _env()
    assert chat == wake == empty


def test_slim_system_context_prefers_soul_and_platform_guidance(tmp_path):
    from plugins.agent_backend.agy_acp.backend import _build_slim_system_context

    (tmp_path / "SOUL.md").write_text("# SOUL\nI am XiaoLin.", encoding="utf-8")
    (tmp_path / "memories").mkdir()
    (tmp_path / "memories" / "MEMORY.md").write_text("Likes concise replies", encoding="utf-8")
    (tmp_path / "skills" / "devops" / "deploy").mkdir(parents=True)
    (tmp_path / "skills" / "devops" / "deploy" / "SKILL.md").write_text("---\ndescription: Deploy services\n---\n", encoding="utf-8")
    (tmp_path / "skills" / ".archive" / "old").mkdir(parents=True)
    (tmp_path / "skills" / ".archive" / "old" / "SKILL.md").write_text("---\ndescription: Ignored\n---\n", encoding="utf-8")

    ctx = _build_slim_system_context(tmp_path, platform="weixin", fallback_system_message="HUGE_FALLBACK")
    assert "I am XiaoLin." in ctx
    assert "Likes concise replies" in ctx
    assert "devops/deploy: Deploy services" in ctx
    assert ".archive" not in ctx
    assert "HUGE_FALLBACK" not in ctx
    assert "NEVER output local file:// links" in ctx


# ---------------------------------------------------------------------------
# hermes_delegate_subagent: 170s sync wait -> running_async + wake-back
# ---------------------------------------------------------------------------


def _delegate_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_SESSION_ID", "s-delegate")
    monkeypatch.setenv("HERMES_DEFAULT_DELIVER", "telegram:42")
    from plugins.agent_backend.agy_acp import hermes_mcp_server

    monkeypatch.setattr(hermes_mcp_server, "_DELEGATE_ACTIVE", 0, raising=False)
    # The bridge freezes its session id at import (the id of the process it was spawned
    # for). Blank it so a test exercises the documented os.environ fallback instead of
    # the id of whatever process imported the module first.
    monkeypatch.setattr(hermes_mcp_server, "_BRIDGE_HERMES_SESSION_ID", "", raising=False)
    return hermes_mcp_server


def test_delegate_task_store_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins.agent_backend.agy_acp import delegate_tasks

    task = delegate_tasks.create_task(goal="do a thing", deliver_target="telegram:42")
    assert delegate_tasks.read_task(task["task_id"])["status"] == "running"
    delegate_tasks.finish_task(task["task_id"], status="done", result="ok!")
    delegate_tasks.update_task(task["task_id"], sync_returned=True, wake_status="pending")

    assert [t["task_id"] for t in delegate_tasks.pending_wakes()] == [task["task_id"]]
    view = delegate_tasks.public_view(delegate_tasks.read_task(task["task_id"]))
    assert view["status"] == "done" and view["result"] == "ok!"
    # path traversal / unknown ids never touch the filesystem
    assert delegate_tasks.read_task("../../etc/passwd") is None
    # wake claim is idempotent
    assert delegate_tasks.update_task(task["task_id"], expect_wake_status="pending", wake_status="in_progress")
    assert delegate_tasks.update_task(task["task_id"], expect_wake_status="pending", wake_status="in_progress") is None


def test_delegate_subagent_times_out_to_running_async(monkeypatch, tmp_path):
    mcp = _delegate_env(monkeypatch, tmp_path)
    release = threading.Event()

    def _slow(goal, model):
        release.wait(10)
        return "late result"

    monkeypatch.setattr(mcp, "_run_delegate_agent", _slow)
    payload = json.loads(mcp._tool_delegate_subagent({"goal": "slow job", "wait_seconds": 0.2}))
    assert payload["status"] == "running_async"
    assert payload["task_id"].startswith("dl-")
    task_id = payload["task_id"]
    assert json.loads(mcp._tool_delegate_status({"task_id": task_id}))["status"] == "running"

    release.set()
    deadline = time.time() + 10
    status = {}
    while time.time() < deadline:
        status = json.loads(mcp._tool_delegate_status({"task_id": task_id}))
        if status["status"] == "done":
            break
        time.sleep(0.05)
    assert status["status"] == "done"
    assert status["result"] == "late result"
    # the result still has to be pushed back into agy
    assert status["wake_status"] == "pending"


def test_delegate_subagent_sync_returns_result(monkeypatch, tmp_path):
    mcp = _delegate_env(monkeypatch, tmp_path)
    monkeypatch.setattr(mcp, "_run_delegate_agent", lambda goal, model: f"done:{goal}")

    out = mcp._tool_delegate_subagent({"goal": "fast job"})
    assert out == "done:fast job"
    listed = json.loads(mcp._tool_delegate_status({}))
    assert listed["status"] == "listed"
    assert listed["tasks"][0]["status"] == "done"
    assert listed["tasks"][0]["wake_status"] == "none"


def test_delegate_subagent_requires_goal(monkeypatch, tmp_path):
    mcp = _delegate_env(monkeypatch, tmp_path)
    assert mcp._tool_delegate_subagent({"goal": "  "}).startswith("Error:")
    assert json.loads(mcp._tool_delegate_status({"task_id": "dl-nope-nope"}))["status"] == "not_found"


# --- session identity: a subagent built in the bridge must not relabel the bridge ---
# Regression for "no acp session to wake": the delegated subagent runs IN the
# hermes-bridge MCP process, so an unmarked child published its own session id into
# process-wide os.environ["HERMES_SESSION_ID"].  Every later delegate task then
# recorded the CHILD id, which has no ACP session mapped, so its wake always fell
# back to direct delivery instead of injecting into agy.


def test_run_delegate_agent_marks_child_context(monkeypatch, tmp_path):
    """The subagent body runs as a delegated child, so its session id stays task-local."""
    mcp = _delegate_env(monkeypatch, tmp_path)
    from agent.delegation_context import is_delegated_child_context
    from gateway.session_context import set_current_session_id

    seen: dict[str, object] = {}

    def _fake_body(goal: str, model: str) -> str:
        seen["child_context"] = is_delegated_child_context()
        # what AIAgent() construction does: publish this child's own session id
        set_current_session_id("20261209_000100_child01")
        seen["env_after_publish"] = os.environ.get("HERMES_SESSION_ID")
        return f"did:{goal}"

    monkeypatch.setattr(mcp, "_run_delegate_agent_body", _fake_body)

    assert mcp._run_delegate_agent("job", "") == "did:job"
    assert seen["child_context"] is True
    # the child id never reached the process env the bridge stamps tasks from
    assert seen["env_after_publish"] == "s-delegate"
    assert os.environ.get("HERMES_SESSION_ID") == "s-delegate"


def test_second_delegate_in_one_bridge_keeps_bridge_session_id(monkeypatch, tmp_path):
    """A delegate created after another subagent ran must still carry the bridge session."""
    mcp = _delegate_env(monkeypatch, tmp_path)
    from gateway.session_context import set_current_session_id

    def _fake_body(goal: str, model: str) -> str:
        set_current_session_id("20261209_000100_child01")
        return "done"

    monkeypatch.setattr(mcp, "_run_delegate_agent_body", _fake_body)

    first = mcp._tool_delegate_subagent({"goal": "first job", "wait_seconds": 5})
    second = mcp._tool_delegate_subagent({"goal": "second job", "wait_seconds": 5})
    assert first == "done" and second == "done"

    recorded = [
        mcp._DELEGATE.read_task(t["task_id"])["hermes_session_id"]
        for t in mcp._DELEGATE.list_tasks(limit=10)
        if t["goal"] in ("first job", "second job")
    ]
    assert recorded == ["s-delegate", "s-delegate"]


def test_bridge_session_id_survives_process_env_pollution(monkeypatch, tmp_path):
    """Even with a polluted env (a bridge started before the fix, a stray writer), the
    captured spawn-time id wins so the wake can still resolve the ACP session."""
    mcp = _delegate_env(monkeypatch, tmp_path)
    monkeypatch.setattr(mcp, "_BRIDGE_HERMES_SESSION_ID", "s-bridge", raising=False)
    monkeypatch.setenv("HERMES_SESSION_ID", "20261209_000100_child01")
    monkeypatch.setattr(mcp, "_run_delegate_agent_body", lambda goal, model: "done")

    mcp._tool_delegate_subagent({"goal": "polluted env job", "wait_seconds": 5})

    task = next(
        t for t in mcp._DELEGATE.list_tasks(limit=10) if t["goal"] == "polluted env job"
    )
    assert task["hermes_session_id"] == "s-bridge"


def test_cronjob_tool_stamps_bridge_session_not_polluted_env(monkeypatch, tmp_path):
    """Sibling path: ``hermes_cronjob`` stamps session_id from the same identity."""
    mcp = _delegate_env(monkeypatch, tmp_path)
    monkeypatch.setattr(mcp, "_BRIDGE_HERMES_SESSION_ID", "s-bridge", raising=False)
    monkeypatch.setenv("HERMES_SESSION_ID", "20261209_000100_child01")

    captured: dict[str, object] = {}

    def _fake_cronjob(**kwargs):
        captured.update(kwargs)
        return "ok"

    monkeypatch.setattr(mcp, "_ensure_repo_root_on_path", lambda: None)
    monkeypatch.setitem(
        sys.modules, "tools.cronjob_tools", SimpleNamespace(cronjob=_fake_cronjob)
    )

    assert mcp._tool_cronjob({"action": "list"}) == "ok"
    assert captured["session_id"] == "s-bridge"


def test_wake_end_to_end_resolves_the_bridge_session(monkeypatch, tmp_path):
    """The whole point of the identity fix: a task stamped with the BRIDGE's session id
    finds its ACP mapping in acp_sessions.json and wakes agy instead of falling back."""
    _delegate_env(monkeypatch, tmp_path)
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp import delegate_tasks
    from plugins.agent_backend.agy_acp.acp_client import AcpTurnResult

    agy_backend._save_acp_session_id(tmp_path, "s-delegate", "acp-live")
    task = delegate_tasks.create_task(
        goal="summarise the logs",
        hermes_session_id="s-delegate",
        platform="telegram",
        chat_id="42",
        deliver_target="telegram:42",
        cwd=str(tmp_path),
    )
    delegate_tasks.finish_task(task["task_id"], status="done", result="the logs say OK")
    delegate_tasks.update_task(task["task_id"], sync_returned=True, wake_status="pending")

    resumed: list[str] = []

    class _FakeClient:
        config = SimpleNamespace(turn_timeout=30.0, enable_mcp_bridge=False, expose_plugin_tools=False)

        async def create_or_resume_session(self, **kw):
            resumed.append(str(kw.get("resume_session_id") or ""))
            return "acp-live"

        async def run_prompt(self, *, session_id, prompt_blocks, **_kw):
            return AcpTurnResult(session_id=session_id, final_response="agy woke")

    claimed = delegate_tasks.read_task(task["task_id"])
    assert claimed is not None
    outcome = agy_backend._dispatch_delegate_wake(
        claimed,
        get_client=lambda: _FakeClient(),
        deliver=lambda target, text: (True, ""),
    )

    assert outcome == "delivered"
    assert resumed == ["acp-live"]
    # a task stamped with a session that has no mapping still falls back, unchanged
    stray = delegate_tasks.create_task(
        goal="stray", hermes_session_id="20261209_000100_child01", deliver_target="telegram:42"
    )
    delegate_tasks.finish_task(stray["task_id"], status="done", result="out")
    delegate_tasks.update_task(stray["task_id"], sync_returned=True, wake_status="pending")
    delivered: list[tuple[str, str]] = []
    stray_task = delegate_tasks.read_task(stray["task_id"])
    assert stray_task is not None
    outcome = agy_backend._dispatch_delegate_wake(
        stray_task,
        get_client=lambda: pytest.fail("unmapped session must not spawn a client"),
        deliver=lambda target, text: (delivered.append((target, text)), (True, ""))[1],
    )
    assert outcome == "delivered_direct"
    assert delivered and delivered[0][0] == "telegram:42"


def _finished_task(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins.agent_backend.agy_acp import delegate_tasks

    task = delegate_tasks.create_task(
        goal="summarise the logs",
        hermes_session_id="s-wake",
        platform="telegram",
        chat_id="42",
        deliver_target="telegram:42",
        cwd=str(tmp_path),
    )
    delegate_tasks.finish_task(task["task_id"], status="done", result="the logs say OK")
    delegate_tasks.update_task(task["task_id"], sync_returned=True, wake_status="pending")
    return delegate_tasks.read_task(task["task_id"])


def test_dispatch_delegate_wake_injects_prompt_and_delivers(monkeypatch, tmp_path):
    task = _finished_task(tmp_path, monkeypatch)
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp import delegate_tasks
    from plugins.agent_backend.agy_acp.acp_client import AcpTurnResult

    prompts: list[str] = []
    delivered: list[tuple[str, str]] = []

    class _FakeClient:
        config = SimpleNamespace(turn_timeout=30.0, enable_mcp_bridge=False, expose_plugin_tools=False)

        async def create_or_resume_session(self, **_kw):
            return "acp-1"

        async def run_prompt(self, *, session_id, prompt_blocks, **_kw):
            prompts.append(prompt_blocks[0]["text"])
            return AcpTurnResult(session_id=session_id, final_response="agy woke: logs OK")

    outcome = agy_backend._dispatch_delegate_wake(
        task,
        get_client=lambda: _FakeClient(),
        deliver=lambda target, text: (delivered.append((target, text)), (True, ""))[1],
        acp_session_lookup=lambda sid: "acp-1",
    )
    assert outcome == "delivered"
    assert task["task_id"] in prompts[0]
    assert "the logs say OK" in prompts[0]
    assert delivered == [("telegram:42", "agy woke: logs OK")]

    stored = delegate_tasks.read_task(task["task_id"])
    assert stored["wake_status"] == "delivered"
    assert stored["wake_response"] == "agy woke: logs OK"
    # already-woken tasks are never dispatched twice
    assert agy_backend._dispatch_delegate_wake(task, get_client=lambda: _FakeClient()) == "skipped"


def test_dispatch_delegate_wake_without_acp_session_delivers_directly(monkeypatch, tmp_path):
    task = _finished_task(tmp_path, monkeypatch)
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp import delegate_tasks

    delivered: list[tuple[str, str]] = []
    outcome = agy_backend._dispatch_delegate_wake(
        task,
        get_client=lambda: pytest.fail("no ACP session -> must not spawn a client"),
        deliver=lambda target, text: (delivered.append((target, text)), (True, ""))[1],
        acp_session_lookup=lambda sid: None,
    )
    assert outcome == "delivered_direct"
    assert delivered and delivered[0][0] == "telegram:42"
    assert "the logs say OK" in delivered[0][1]
    assert delegate_tasks.read_task(task["task_id"])["wake_status"] == "delivered_direct"


def test_dispatch_delegate_wake_retries_then_falls_back(monkeypatch, tmp_path):
    task = _finished_task(tmp_path, monkeypatch)
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp import delegate_tasks

    class _BrokenClient:
        config = SimpleNamespace(turn_timeout=30.0, enable_mcp_bridge=False, expose_plugin_tools=False)

        async def create_or_resume_session(self, **_kw):
            raise RuntimeError("agy is gone")

    delivered: list[tuple[str, str]] = []
    deliver = lambda target, text: (delivered.append((target, text)), (True, ""))[1]

    outcomes = [
        agy_backend._dispatch_delegate_wake(
            delegate_tasks.read_task(task["task_id"]),
            get_client=lambda: _BrokenClient(),
            deliver=deliver,
            acp_session_lookup=lambda sid: "acp-1",
        )
        for _ in range(agy_backend._WAKE_MAX_ATTEMPTS)
    ]
    assert outcomes[:2] == ["deferred", "deferred"]
    assert outcomes[2] == "delivered_direct"
    assert delivered and "the logs say OK" in delivered[-1][1]
    stored = delegate_tasks.read_task(task["task_id"])
    assert stored["wake_status"] == "delivered_direct"
    assert stored["wake_attempts"] == agy_backend._WAKE_MAX_ATTEMPTS


def test_delegate_subagent_timeout_boundary_inlines_late_finish(monkeypatch, tmp_path):
    """If the worker finishes exactly as the sync window closes, the CAS to
    running_async loses; the finished result must be returned inline instead of
    being silently replaced by a running_async payload nobody wakes for."""
    mcp = _delegate_env(monkeypatch, tmp_path)
    release = threading.Event()
    monkeypatch.setattr(
        mcp, "_run_delegate_agent", lambda goal, model: (release.wait(10), "boundary result")[1]
    )

    real_update = mcp._DELEGATE.update_task
    seen_ids: list[str] = []

    def _racing_update(task_id, **kwargs):
        if kwargs.get("expect_status") == "running" and kwargs.get("sync_returned"):
            # The worker lands the result between the `current` read and the
            # update: from here on the CAS must fail.
            seen_ids.append(task_id)
            release.set()
            deadline = time.time() + 10
            while time.time() < deadline:
                task = mcp._DELEGATE.read_task(task_id)
                if task and task.get("status") == "done":
                    break
                time.sleep(0.01)
            assert real_update(task_id, **kwargs) is None
            return None
        return real_update(task_id, **kwargs)

    monkeypatch.setattr(mcp._DELEGATE, "update_task", _racing_update)
    out = mcp._tool_delegate_subagent({"goal": "boundary job", "wait_seconds": 0.1})

    assert out == "boundary result"
    assert seen_ids, "the async CAS was never attempted"
    stored = mcp._DELEGATE.read_task(seen_ids[0])
    assert stored["status"] == "done"
    # no wake was scheduled: the caller already got the result inline
    assert stored["wake_status"] == "none"


def test_update_task_wake_generation_guards_stale_reclaim(monkeypatch, tmp_path):
    """A stale in_progress wake may only be re-claimed once: the claim has to
    present the wake_updated_at it read, even though the status stays
    in_progress."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins.agent_backend.agy_acp import delegate_tasks

    task = delegate_tasks.create_task(goal="stale wake", deliver_target="telegram:42")
    stale_at = time.time() - 3600
    delegate_tasks.finish_task(task["task_id"], status="done", result="late")
    delegate_tasks.update_task(task["task_id"], wake_status="in_progress", wake_updated_at=stale_at)

    # wrong generation -> lost race
    assert (
        delegate_tasks.update_task(
            task["task_id"],
            expect_wake_status="in_progress",
            expect_wake_updated_at=stale_at + 5,
            wake_status="in_progress",
            wake_updated_at=time.time(),
        )
        is None
    )
    # the generation we saw -> claim wins
    claimed = delegate_tasks.update_task(
        task["task_id"],
        expect_wake_status="in_progress",
        expect_wake_updated_at=stale_at,
        wake_status="in_progress",
        wake_updated_at=time.time(),
    )
    assert claimed is not None and claimed["wake_updated_at"] != stale_at
    # a second watcher holding the same snapshot can no longer claim it
    assert (
        delegate_tasks.update_task(
            task["task_id"],
            expect_wake_status="in_progress",
            expect_wake_updated_at=stale_at,
            wake_status="in_progress",
            wake_updated_at=time.time(),
        )
        is None
    )


def test_dispatch_delegate_wake_stale_claim_wakes_once(monkeypatch, tmp_path):
    """Two watchers that both observed the same stale in_progress task must not
    wake agy twice."""
    task = _finished_task(tmp_path, monkeypatch)
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp import delegate_tasks
    from plugins.agent_backend.agy_acp.acp_client import AcpTurnResult

    stale_at = time.time() - 3600
    delegate_tasks.update_task(task["task_id"], wake_status="in_progress", wake_updated_at=stale_at)
    snapshot = delegate_tasks.read_task(task["task_id"])
    assert snapshot is not None and snapshot["wake_status"] == "in_progress"

    gate = threading.Event()
    delivered: list[tuple[str, str]] = []
    outcomes: list[str] = []

    class _SlowClient:
        config = SimpleNamespace(turn_timeout=30.0, enable_mcp_bridge=False, expose_plugin_tools=False)

        async def create_or_resume_session(self, **_kw):
            gate.wait(10)
            return "acp-1"

        async def run_prompt(self, *, session_id, prompt_blocks, **_kw):
            return AcpTurnResult(session_id=session_id, final_response="woke once")

    def _deliver(target, text):
        delivered.append((target, text))
        return True, ""

    def _first_watcher():
        outcomes.append(
            agy_backend._dispatch_delegate_wake(
                snapshot,
                get_client=lambda: _SlowClient(),
                deliver=_deliver,
                acp_session_lookup=lambda sid: "acp-1",
            )
        )

    first = threading.Thread(target=_first_watcher, daemon=True)
    first.start()
    deadline = time.time() + 10
    while time.time() < deadline:
        live = delegate_tasks.read_task(task["task_id"])
        if live and live.get("wake_updated_at") != stale_at:
            break
        time.sleep(0.01)

    second = agy_backend._dispatch_delegate_wake(
        snapshot,
        get_client=lambda: pytest.fail("stale duplicate claim must not wake agy"),
        deliver=_deliver,
        acp_session_lookup=lambda sid: "acp-1",
    )
    assert second == "skipped"

    gate.set()
    first.join(15)
    assert outcomes == ["delivered"]
    assert len(delivered) == 1
    final = delegate_tasks.read_task(task["task_id"])
    assert final is not None and final["wake_status"] == "delivered"


def test_mcp_dispatch_reports_handler_exception_as_jsonrpc_error(monkeypatch, caplog):
    """A handler that raises must still answer the request (-32603), otherwise
    the response Future swallows the error and agy blocks until timeout."""
    from plugins.agent_backend.agy_acp import hermes_mcp_server as mcp

    def _boom(args):
        raise RuntimeError("handler exploded")

    monkeypatch.setitem(mcp._HANDLERS, "hermes_boom", _boom)
    out = io.StringIO()
    with caplog.at_level(logging.ERROR, logger=mcp.__name__):
        mcp._dispatch(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "hermes_boom", "arguments": {}},
            },
            out,
        )

    resp = json.loads(out.getvalue())
    assert resp["jsonrpc"] == "2.0"
    assert resp["id"] == 11
    assert resp["error"]["code"] == -32603
    assert "result" not in resp
    logged = [r for r in caplog.records if r.levelno == logging.ERROR and r.exc_info]
    assert logged, "the handler exception must be logged with a traceback"


def test_mcp_dispatch_still_writes_normal_responses():
    from plugins.agent_backend.agy_acp import hermes_mcp_server as mcp

    out = io.StringIO()
    mcp._dispatch({"jsonrpc": "2.0", "id": 3, "method": "ping"}, out)
    resp = json.loads(out.getvalue())
    assert resp == {"jsonrpc": "2.0", "id": 3, "result": {}}

    # notifications produce no output at all
    out2 = io.StringIO()
    mcp._dispatch({"jsonrpc": "2.0", "method": "notifications/initialized"}, out2)
    assert out2.getvalue() == ""


def test_mcp_dispatch_survives_a_lone_surrogate_in_the_result(monkeypatch):
    """P2: an unpaired surrogate must not swallow the response.

    ``json.dumps(..., ensure_ascii=False)`` happily emits the raw surrogate;
    the following UTF-8 pipe write then raises ``UnicodeEncodeError`` inside the
    pool's Future, where it used to disappear — agy waited for an answer that
    never came.  The frame must stay encodable and still answer the request.
    """
    from plugins.agent_backend.agy_acp import hermes_mcp_server as mcp

    monkeypatch.setitem(mcp._HANDLERS, "hermes_surrogate", lambda args: "cut \ud800 here")
    out = io.StringIO()
    mcp._dispatch(
        {
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {"name": "hermes_surrogate", "arguments": {}},
        },
        out,
    )

    payload = out.getvalue()
    payload.encode("utf-8")  # exactly what the real strict stdout pipe does
    resp = json.loads(payload)
    assert resp["id"] == 21
    assert resp["result"]["isError"] is False
    assert "cut" in resp["result"]["content"][0]["text"]


def test_mcp_dispatch_does_not_answer_notifications(monkeypatch, caplog):
    """A notification (id is null) gets no reply, not even an error packet."""
    from plugins.agent_backend.agy_acp import hermes_mcp_server as mcp

    def _boom(args):
        raise RuntimeError("handler exploded")

    monkeypatch.setitem(mcp._HANDLERS, "hermes_boom_note", _boom)
    monkeypatch.setitem(mcp._HANDLERS, "hermes_ok_note", lambda args: "fine")

    for name in ("hermes_boom_note", "hermes_ok_note"):
        out = io.StringIO()
        with caplog.at_level(logging.ERROR, logger=mcp.__name__):
            mcp._dispatch(
                {
                    "jsonrpc": "2.0",
                    "method": "tools/call",
                    "params": {"name": name, "arguments": {}},
                },
                out,
            )
        assert out.getvalue() == ""


def test_mcp_dispatch_logs_a_broken_pipe_instead_of_raising():
    """A dead stdout must be logged, not raised into the swallowing Future."""
    from plugins.agent_backend.agy_acp import hermes_mcp_server as mcp

    class _BrokenPipe(io.StringIO):
        def write(self, s):
            raise BrokenPipeError("agy closed the pipe")

        def flush(self):
            raise BrokenPipeError("agy closed the pipe")

    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Collect()
    mcp.logger.addHandler(handler)
    try:
        mcp._dispatch({"jsonrpc": "2.0", "id": 5, "method": "ping"}, _BrokenPipe())
    finally:
        mcp.logger.removeHandler(handler)

    assert any(r.levelno == logging.ERROR and "failed to write" in r.getMessage() for r in records)


# ---------------------------------------------------------------------------
# wake delivery: clearing stale fields, session locks, startup watcher
# ---------------------------------------------------------------------------


def test_update_task_clear_sentinel_sets_field_back_to_none(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins.agent_backend.agy_acp import delegate_tasks

    task = delegate_tasks.create_task(goal="clear me")
    task_id = task["task_id"]
    delegate_tasks.update_task(task_id, wake_error="boom", wake_response="old answer")
    assert delegate_tasks.read_task(task_id)["wake_error"] == "boom"

    # sparse patch: plain None still means "leave the field alone"
    delegate_tasks.update_task(task_id, wake_error=None)
    assert delegate_tasks.read_task(task_id)["wake_error"] == "boom"

    # CLEAR is the explicit way to write None back
    delegate_tasks.update_task(task_id, wake_error=delegate_tasks.CLEAR)
    stored = delegate_tasks.read_task(task_id)
    assert stored["wake_error"] is None
    assert stored["wake_response"] == "old answer"


def test_wake_retry_then_success_clears_stale_wake_error(monkeypatch, tmp_path):
    """A failed wake attempt writes wake_error; the successful retry must clear it."""
    task = _finished_task(tmp_path, monkeypatch)
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp import delegate_tasks
    from plugins.agent_backend.agy_acp.acp_client import AcpTurnResult

    class _BrokenClient:
        config = SimpleNamespace(turn_timeout=30.0, enable_mcp_bridge=False, expose_plugin_tools=False)

        async def create_or_resume_session(self, **_kw):
            raise RuntimeError("agy is gone")

    class _GoodClient:
        config = SimpleNamespace(turn_timeout=30.0, enable_mcp_bridge=False, expose_plugin_tools=False)

        async def create_or_resume_session(self, **_kw):
            return "acp-1"

        async def run_prompt(self, *, session_id, prompt_blocks, **_kw):
            return AcpTurnResult(session_id=session_id, final_response="recovered answer")

    delivered: list[tuple[str, str]] = []

    def _deliver(target, text):
        delivered.append((target, text))
        return True, ""

    first = agy_backend._dispatch_delegate_wake(
        delegate_tasks.read_task(task["task_id"]),
        get_client=lambda: _BrokenClient(),
        deliver=_deliver,
        acp_session_lookup=lambda sid: "acp-1",
    )
    assert first == "deferred"
    failed = delegate_tasks.read_task(task["task_id"])
    assert failed["wake_status"] == "pending"
    assert "wake turn" in failed["wake_error"]

    second = agy_backend._dispatch_delegate_wake(
        delegate_tasks.read_task(task["task_id"]),
        get_client=lambda: _GoodClient(),
        deliver=_deliver,
        acp_session_lookup=lambda sid: "acp-1",
    )
    assert second == "delivered"
    stored = delegate_tasks.read_task(task["task_id"])
    assert stored["wake_status"] == "delivered"
    assert stored["wake_response"] == "recovered answer"
    assert stored["wake_error"] is None, "success must not keep the retry's stale error"
    assert delivered == [("telegram:42", "recovered answer")]


def test_session_guard_does_not_block_sessions_without_id():
    """No session id must not funnel every turn through one global lock.

    A ``Barrier`` alone is a false positive here: on timeout it *breaks*, so the
    worker that was blocked on the (old, global) lock enters afterwards, still
    appends ``True`` and the assertion sees ``[True, True]``.  Instead each
    worker announces entry and waits for the other with a short timeout; a
    shared lock makes that wait expire, which both records an exception and
    stretches the wall clock past the block time.
    """
    from plugins.agent_backend.agy_acp import backend as agy_backend

    block_seconds = 2.0
    first_in = threading.Event()
    second_in = threading.Event()
    errors: list[BaseException] = []

    def _worker(own: threading.Event, other: threading.Event) -> None:
        try:
            with agy_backend._session_turn_guard("") as acquired:
                assert acquired is True
                own.set()
                if not other.wait(timeout=block_seconds):
                    raise AssertionError("the other worker never entered the guard")
        except BaseException as exc:  # thread exceptions are otherwise invisible
            errors.append(exc)

    threads = [
        threading.Thread(target=_worker, args=(first_in, second_in), daemon=True),
        threading.Thread(target=_worker, args=(second_in, first_in), daemon=True),
    ]
    started = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join(block_seconds + 5)
    elapsed = time.monotonic() - started

    assert errors == [], f"workers without a session id serialised: {errors!r}"
    assert first_in.is_set() and second_in.is_set()
    assert elapsed < block_seconds, f"turns without a session id took {elapsed:.2f}s"
    assert not agy_backend._SESSION_LOCKS


def test_session_guard_serialises_same_session_and_prunes_entries():
    from plugins.agent_backend.agy_acp import backend as agy_backend

    with agy_backend._session_turn_guard("s-lock") as acquired:
        assert acquired is True
        with agy_backend._session_turn_guard("s-lock", timeout=0.05) as second:
            assert second is False
    assert not agy_backend._SESSION_LOCKS, "lock registry must not leak released sessions"

    with agy_backend._session_turn_guard("s-lock") as acquired:
        assert acquired is True
    assert not agy_backend._SESSION_LOCKS


def test_dispatch_wake_defers_without_blocking_when_session_busy(monkeypatch, tmp_path):
    task = _finished_task(tmp_path, monkeypatch)
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp import delegate_tasks

    prompts: list[str] = []

    class _Client:
        config = SimpleNamespace(turn_timeout=30.0, enable_mcp_bridge=False, expose_plugin_tools=False)

        async def create_or_resume_session(self, **_kw):
            return "acp-1"

        async def run_prompt(self, *, session_id, prompt_blocks, **_kw):
            prompts.append(prompt_blocks[0]["text"])
            raise AssertionError("must not run while the user turn holds the session")

    monkeypatch.setattr(agy_backend, "_SESSION_BUSY_TIMEOUT_SECONDS", 0.05)

    with agy_backend._session_turn_guard("s-wake"):
        outcome = agy_backend._dispatch_delegate_wake(
            task,
            get_client=lambda: _Client(),
            deliver=lambda target, text: (True, ""),
            acp_session_lookup=lambda sid: "acp-1",
        )

    assert outcome == "deferred"
    assert prompts == []
    stored = delegate_tasks.read_task(task["task_id"])
    assert stored["wake_status"] == "pending"
    assert "session busy" in stored["wake_error"]
    assert not agy_backend._SESSION_LOCKS


def test_wake_watcher_starts_at_backend_init_and_picks_up_pending(monkeypatch, tmp_path):
    """A restart must resume pending wakes without waiting for the first user turn."""
    task = _finished_task(tmp_path, monkeypatch)
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp.backend import AgyAcpBackend

    agy_backend._stop_delegate_wake_watcher()
    seen: list[str] = []
    monkeypatch.setattr(
        agy_backend,
        "_dispatch_delegate_wake",
        lambda t: (seen.append(str(t.get("task_id"))), "skipped")[1],
    )
    monkeypatch.setenv("HERMES_AGENT_BACKEND", "agy-acp")
    monkeypatch.setenv("HERMES_AGY_DELEGATE_WAKE", "1")
    monkeypatch.setattr(agy_backend, "_gateway_process_active", lambda: True)
    monkeypatch.setattr(agy_backend, "_WAKE_INTERVAL_SECONDS", 0.05)

    try:
        AgyAcpBackend()
        first_thread = agy_backend._WAKE_THREAD
        assert first_thread is not None and first_thread.is_alive()
        # constructing a second backend must not spawn a duplicate watcher
        AgyAcpBackend()
        assert agy_backend._WAKE_THREAD is first_thread

        deadline = time.time() + 5
        while time.time() < deadline and task["task_id"] not in seen:
            time.sleep(0.02)
        assert task["task_id"] in seen, "the watcher started at init never scanned pending wakes"
    finally:
        agy_backend._stop_delegate_wake_watcher()


def test_wake_watcher_respects_disable_env(monkeypatch, tmp_path):
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp.backend import AgyAcpBackend

    agy_backend._stop_delegate_wake_watcher()
    monkeypatch.setenv("HERMES_AGENT_BACKEND", "agy-acp")
    monkeypatch.setenv("HERMES_AGY_DELEGATE_WAKE", "0")
    monkeypatch.setattr(agy_backend, "_gateway_process_active", lambda: True)
    try:
        AgyAcpBackend()
        assert agy_backend._WAKE_THREAD is None
    finally:
        agy_backend._stop_delegate_wake_watcher()


def test_wake_watcher_ignores_inherited_gateway_env(monkeypatch, tmp_path):
    """P1: ``_HERMES_GATEWAY=1`` is inherited by child processes.

    A CLI agent the gateway spawns sees the variable in ``os.environ``; if that
    alone started the watcher, the child would claim a wake task and die with it.
    Only the in-process ``gateway.run`` marker may count.
    """
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp.backend import AgyAcpBackend

    agy_backend._stop_delegate_wake_watcher()
    monkeypatch.setenv("HERMES_AGENT_BACKEND", "agy-acp")
    monkeypatch.setenv("HERMES_AGY_DELEGATE_WAKE", "1")
    monkeypatch.setenv("_HERMES_GATEWAY", "1")
    # no gateway.run in this process: this is a child, not the gateway
    monkeypatch.delitem(sys.modules, "gateway.run", raising=False)
    try:
        assert agy_backend._gateway_process_active() is False
        assert agy_backend._wake_backend_active() is False
        AgyAcpBackend()
        assert agy_backend._WAKE_THREAD is None
    finally:
        agy_backend._stop_delegate_wake_watcher()


def test_wake_watcher_starts_from_the_in_process_gateway_marker(monkeypatch, tmp_path):
    """The inverse: ``gateway.run`` imported (real gateway) is the signal."""
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp.backend import AgyAcpBackend

    agy_backend._stop_delegate_wake_watcher()
    monkeypatch.setenv("HERMES_AGENT_BACKEND", "agy-acp")
    monkeypatch.setenv("HERMES_AGY_DELEGATE_WAKE", "1")
    monkeypatch.delenv("_HERMES_GATEWAY", raising=False)
    monkeypatch.setitem(sys.modules, "gateway.run", SimpleNamespace(__name__="gateway.run"))
    try:
        AgyAcpBackend()
        assert agy_backend._WAKE_THREAD is not None
        assert agy_backend._WAKE_THREAD.is_alive()
    finally:
        agy_backend._stop_delegate_wake_watcher()


def test_gateway_marker_accepts_module_style_launch(monkeypatch):
    """``python -m gateway.run`` executes that file as ``__main__``."""
    from plugins.agent_backend.agy_acp import backend as agy_backend

    monkeypatch.delitem(sys.modules, "gateway.run", raising=False)
    monkeypatch.setitem(
        sys.modules, "__main__", SimpleNamespace(__file__="/opt/hermes/gateway/run.py")
    )
    assert agy_backend._gateway_process_active() is True

    monkeypatch.setitem(sys.modules, "__main__", SimpleNamespace(__file__="/usr/bin/hermes"))
    assert agy_backend._gateway_process_active() is False


def test_run_turn_starts_the_watcher_through_the_same_gate(monkeypatch):
    """P1: ``run_turn`` must not bypass the gateway predicate any more."""
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp.backend import AgyAcpBackend

    calls: list[str] = []

    class _StopTurn(RuntimeError):
        pass

    def _gate() -> bool:
        calls.append("gate")
        if len(calls) == 1:  # __init__ path: let construction finish
            return False
        raise _StopTurn  # run_turn path: stop before the real ACP call

    monkeypatch.setattr(agy_backend, "_maybe_start_wake_watcher", _gate)
    monkeypatch.setattr(AgyAcpBackend, "_get_client", lambda self, cfg: SimpleNamespace())

    agent = SimpleNamespace(session_id="s-cli", platform="cli")
    with pytest.raises(_StopTurn):
        AgyAcpBackend().run_turn(
            agent,
            user_message="hi",
            original_user_message="hi",
            system_message="sys",
            messages=[],
            effective_task_id="t-1",
        )
    assert calls == ["gate", "gate"], "run_turn must go through the shared watcher gate"


def test_maybe_start_wake_watcher_does_nothing_outside_the_gateway(monkeypatch):
    from plugins.agent_backend.agy_acp import backend as agy_backend

    started: list[bool] = []
    monkeypatch.setattr(agy_backend, "_gateway_process_active", lambda: False)
    monkeypatch.setattr(agy_backend, "_start_delegate_wake_watcher", lambda: started.append(True) or True)

    assert agy_backend._maybe_start_wake_watcher() is False
    assert started == []


def test_cli_wake_without_deliver_target_is_logged_and_visible(monkeypatch, tmp_path, caplog):
    """A non-chat session has nowhere to deliver; the failure must be in the log
    and readable through hermes_delegate_status, not silently dropped."""
    task = _finished_task(tmp_path, monkeypatch)
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp import delegate_tasks

    delegate_tasks.update_task(task["task_id"], deliver_target="", platform="cli", chat_id="")

    with caplog.at_level(logging.WARNING, logger=agy_backend.logger.name):
        ok, err = agy_backend._deliver_delegate_text("", "hello")
        assert ok is False and "no deliver target" in err

        outcome = agy_backend._dispatch_delegate_wake(
            delegate_tasks.read_task(task["task_id"]),
            get_client=lambda: pytest.fail("no ACP session -> must not spawn a client"),
            acp_session_lookup=lambda sid: None,
        )

    assert outcome == "failed"
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("cannot be delivered" in m for m in warnings)
    assert any(task["task_id"] in m for m in warnings)

    stored = delegate_tasks.read_task(task["task_id"])
    assert stored["wake_status"] == "failed"
    view = delegate_tasks.public_view(stored)
    assert "no deliver target" in view["wake_error"]


def test_wake_persists_a_rotated_id_only_after_a_real_resume(monkeypatch, tmp_path):
    """A resumed session may come back under a new id; that id is the conversation."""
    task = _finished_task(tmp_path, monkeypatch)
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp.acp_client import AcpTurnResult

    agy_backend._save_acp_session_id(tmp_path, "s-wake", "acp-old")

    class _Client:
        config = SimpleNamespace(turn_timeout=30.0, enable_mcp_bridge=False, expose_plugin_tools=False)

        async def create_or_resume_session(self, *, meta_out=None, **_kw):
            if meta_out is not None:
                meta_out["resumed"] = True  # session/resume worked, agy rotated the id
            return "acp-new"

        async def run_prompt(self, *, session_id, prompt_blocks, **_kw):
            return AcpTurnResult(session_id=session_id, final_response="fine")

    outcome = agy_backend._dispatch_delegate_wake(
        task,
        get_client=lambda: _Client(),
        deliver=lambda target, text: (True, ""),
        acp_session_lookup=lambda sid: "acp-old",
    )
    assert outcome == "delivered"
    assert agy_backend._load_acp_session_id(tmp_path, "s-wake") == "acp-new"


def test_wake_does_not_map_a_brand_new_session(monkeypatch, tmp_path):
    """P2: ``session/resume`` failing opens a session without the system context.

    Mapping that id would make the next ``run_turn`` resume it as if it were the
    conversation, so ``<hermes_system_context>`` would never be injected again.
    The old id must stay mapped.
    """
    task = _finished_task(tmp_path, monkeypatch)
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp.acp_client import AcpTurnResult

    agy_backend._save_acp_session_id(tmp_path, "s-wake", "acp-old")

    class _Client:
        config = SimpleNamespace(turn_timeout=30.0, enable_mcp_bridge=False, expose_plugin_tools=False)

        async def create_or_resume_session(self, *, meta_out=None, **_kw):
            if meta_out is not None:
                meta_out["resumed"] = False  # resume failed -> session/new
            return "acp-branched"

        async def run_prompt(self, *, session_id, prompt_blocks, **_kw):
            return AcpTurnResult(session_id=session_id, final_response="branched answer")

    outcome = agy_backend._dispatch_delegate_wake(
        task,
        get_client=lambda: _Client(),
        deliver=lambda target, text: (True, ""),
        acp_session_lookup=lambda sid: "acp-old",
    )
    assert outcome == "delivered", "the answer still reaches the user"
    mapped = agy_backend._load_acp_session_id(tmp_path, "s-wake")
    assert mapped == "acp-old", "a session without the system context must not be mapped"


def test_wake_without_resume_confirmation_keeps_the_old_mapping(monkeypatch, tmp_path):
    """A client that does not report ``meta_out`` cannot claim a resume happened."""
    task = _finished_task(tmp_path, monkeypatch)
    from plugins.agent_backend.agy_acp import backend as agy_backend
    from plugins.agent_backend.agy_acp.acp_client import AcpTurnResult

    agy_backend._save_acp_session_id(tmp_path, "s-wake", "acp-old")

    class _Client:
        config = SimpleNamespace(turn_timeout=30.0, enable_mcp_bridge=False, expose_plugin_tools=False)

        async def create_or_resume_session(self, **_kw):
            return "acp-unknown"

        async def run_prompt(self, *, session_id, prompt_blocks, **_kw):
            return AcpTurnResult(session_id=session_id, final_response="fine")

    agy_backend._dispatch_delegate_wake(
        task,
        get_client=lambda: _Client(),
        deliver=lambda target, text: (True, ""),
        acp_session_lookup=lambda sid: "acp-old",
    )
    assert agy_backend._load_acp_session_id(tmp_path, "s-wake") == "acp-old"
