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
    # Hermes subagents default back to native (e.g. DeepSeek) so main=agy-acp + subagent=native coexist
    assert configured_backend(SimpleNamespace(platform="subagent")) == "native"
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
    assert {"hermes_memory_read", "hermes_memory_update", "hermes_skills_list", "hermes_skill_write", "hermes_session_search"} <= tool_names
    assert "Prefer uv over pip" in responses[3]["result"]["content"][0]["text"]
    assert "deploy-app: Deploy helper" in responses[5]["result"]["content"][0]["text"]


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

    async def _run():
        sid = await client.create_or_resume_session(cwd=str(tmp_path), system_prompt_append="You are Hermes.")
        res = await client.run_prompt(
            session_id=sid,
            prompt_blocks=[{"type": "text", "text": "hi"}],
            stream_callback=chunks.append,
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
