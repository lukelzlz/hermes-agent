"""Unit & integration tests for AgentBackend registry, agy-acp plugin, and Hermes MCP bridge."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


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


def test_hermes_mcp_server_memory_and_skills_roundtrip(tmp_path):
    env = os.environ.copy()
    env["HERMES_HOME"] = str(tmp_path)
    requests = [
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
            "id": 4,
            "method": "tools/call",
            "params": {"name": "hermes_memory_read", "arguments": {"target": "memory"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "hermes_skill_write", "arguments": {"name": "deploy-app", "content": "---\nname: deploy-app\ndescription: Deploy helper\n---\nRun deploy"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "hermes_skills_list", "arguments": {}},
        },
    ]
    payload = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "plugins.agent_backend.agy_acp.hermes_mcp_server"],
        input=payload,
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
        check=True,
    )
    responses = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(responses) == 6
    tool_names = {t["name"] for t in responses[1]["result"]["tools"]}
    assert {
        "hermes_memory_read", "hermes_memory_update", "hermes_skills_list",
        "hermes_skill_write", "hermes_session_search", "hermes_delegate_subagent",
        "hermes_cronjob", "hermes_send_media",
    } <= tool_names
    assert "Prefer uv over pip" in responses[3]["result"]["content"][0]["text"]
    assert "deploy-app: Deploy helper" in responses[5]["result"]["content"][0]["text"]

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
    assert f"MEDIA:{sample.resolve()}" in media_resps[0]["result"]["content"][0]["text"]
    assert "refusing to expose .env" in media_resps[1]["result"]["content"][0]["text"]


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
    from plugins.agent_backend.agy_acp.backend import _build_mcp_servers

    servers = _build_mcp_servers(tmp_path, True, session_id="s-99", default_deliver="qqbot:12345")
    env_map = {e["name"]: e["value"] for e in servers[0]["env"]}
    assert env_map["HERMES_SESSION_ID"] == "s-99"
    assert env_map["HERMES_DEFAULT_DELIVER"] == "qqbot:12345"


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
