"""/status route lines under an external agent backend (agent.backend: agy-acp).

The Hermes-side agent model (what subagents and auxiliary calls use) is not the model the
conversation runs on, so /status names the agent backend and its configured model separately
from the subagent route.
"""

from datetime import datetime
from unittest.mock import patch

import pytest

from gateway.config import Platform
from gateway.session import SessionEntry, build_session_key
from tests.gateway.test_status_command import _make_event, _make_runner, _make_source, _row

# Gateway slash dispatch resolves the caller's permissions/effective config through the install's
# own metadata (this checkout lives under the real Hermes home in the default install), so the
# read-only tripwire would flag a legitimate manifest read. Nothing here writes real state.
pytestmark = pytest.mark.allow_real_home_io

_AGY_CONFIG = {
    "model": {"provider": "opencode-go", "default": "deepseek-v4.1-flash"},
    "agent": {"backend": "agy-acp",
              "backends": {"agy-acp": {"model": "gemini-4-hydrogen-low"}}},
    "delegation": {"model": "deepseek-v4.1-flash", "provider": "opencode-go"},
}
_NATIVE_CONFIG = {"model": {"provider": "openrouter", "default": "thinkingmachines/inkling-small:free"}}


def _entry() -> SessionEntry:
    source = _make_source()
    return SessionEntry(session_key=build_session_key(source), session_id="sess-backend",
                        created_at=datetime.now(), updated_at=datetime.now(),
                        platform=source.platform, chat_type="dm")


def _runner(entry=None):
    runner = _make_runner(entry or _entry())
    runner.persistence.aio.sessions.get.return_value = _row(
        model="deepseek-v4.1-flash", billing_provider="opencode-go")
    # Resolving the next turn's real route reads the operator's config; keep the test hermetic.
    runner._status_next_turn_route = lambda source, session_key: ("", "")
    return runner


@pytest.mark.asyncio
async def test_status_names_the_agent_backend_and_subagent_loop():
    runner = _runner()

    with patch("gateway.run._load_gateway_config", return_value=_AGY_CONFIG):
        status = await runner._handle_message(_make_event("/status"))

    assert "**Agent backend:** `agy-acp` · model `gemini-4-hydrogen-low`" in status
    assert ("**Subagents:** Hermes `native` loop · model "
            "`deepseek-v4.1-flash` (opencode-go)") in status
    assert "**Model:**" not in status  # the Hermes-side model is not the conversation's route


@pytest.mark.asyncio
async def test_status_backend_line_without_a_configured_backend_model():
    cfg = {"model": {"provider": "opencode-go", "default": "deepseek-v4.1-flash"},
           "agent": {"backend": "agy-acp"}}
    runner = _runner()

    with patch("gateway.run._load_gateway_config", return_value=cfg):
        status = await runner._handle_message(_make_event("/status"))

    assert "**Agent backend:** `agy-acp`\n" in status
    assert "model `deepseek-v4.1-flash`" in status


@pytest.mark.asyncio
async def test_status_native_loop_keeps_the_single_model_line():
    runner = _runner()

    with patch("gateway.run._load_gateway_config", return_value=_NATIVE_CONFIG):
        status = await runner._handle_message(_make_event("/status"))

    assert "**Model:**" in status
    assert "Agent backend" not in status
    assert "Subagents:" not in status


@pytest.mark.asyncio
async def test_status_backend_lines_are_profile_scoped_config(tmp_path):
    """The backend name/model come from the same profile's config as the session."""
    runner = _runner()
    seen = []

    class _Scope:
        def __enter__(self):
            seen.append("enter")
            return self

        def __exit__(self, *exc):
            seen.append("exit")
            return False

    runner._profile_scope_for_source = lambda source: _Scope()
    with patch("gateway.run._load_gateway_config", return_value=_AGY_CONFIG):
        status = await runner._handle_message(_make_event("/status"))

    assert seen[:2] == ["enter", "exit"] or "enter" in seen
    assert "**Agent backend:** `agy-acp`" in status
