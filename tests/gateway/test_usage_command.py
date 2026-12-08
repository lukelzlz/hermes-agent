"""Tests for gateway /usage command — agent cache lookup and output fields."""

import contextlib
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.run import GatewayRunner


def _make_mock_agent(**overrides):
    """Create a mock AIAgent with realistic session counters."""
    agent = MagicMock()
    defaults = {
        "model": "anthropic/claude-sonnet-4.6",
        "provider": "openrouter",
        "base_url": None,
        "session_total_tokens": 50_000,
        "session_api_calls": 5,
        "session_prompt_tokens": 40_000,
        "session_completion_tokens": 10_000,
        "session_input_tokens": 35_000,
        "session_output_tokens": 10_000,
        "session_cache_read_tokens": 5_000,
        "session_cache_write_tokens": 2_000,
    }
    defaults.update(overrides)
    for k, v in defaults.items():
        setattr(agent, k, v)

    # Rate limit state
    rl = MagicMock()
    rl.has_data = True
    agent.get_rate_limit_state.return_value = rl

    # Context compressor
    ctx = MagicMock()
    ctx.last_prompt_tokens = 30_000
    ctx.context_length = 200_000
    ctx.compression_count = 1
    agent.context_compressor = ctx

    return agent


def _make_runner(session_key, agent=None, cached_agent=None):
    """Build a bare GatewayRunner with just the fields _handle_usage_command needs."""
    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._agent_cache = {}
    runner._agent_cache_lock = threading.Lock()
    runner.session_store = MagicMock()
    runner.session_store.persistence = None

    if agent is not None:
        runner._running_agents[session_key] = agent

    if cached_agent is not None:
        runner._agent_cache[session_key] = (cached_agent, "sig")

    # Wire helper
    runner._session_key_for_source = MagicMock(return_value=session_key)

    return runner


SK = "agent:main:telegram:private:12345"


def _handle(session=None, route=None):
    """A storage interface handle whose session record and most recent route are fixed."""
    handle = MagicMock()
    handle.aio.sessions.get = AsyncMock(return_value=session)
    handle.aio.usage.recent_route = AsyncMock(return_value=route)
    return handle


class TestUsageCachedAgent:
    """The main fix: /usage should find agents in _agent_cache between turns."""

    @pytest.mark.asyncio
    async def test_cached_agent_contributes_rate_limits(self):
        """Quota-only now: the agent supplies its rate-limit state, not its token totals."""
        agent = _make_mock_agent()
        runner = _make_runner(SK, cached_agent=agent)
        event = MagicMock()

        with patch("agent.rate_limit_tracker.format_rate_limit_compact", return_value="RPM: 50/60"):
            result = await runner._handle_usage_command(event)

        assert "⏱️ **Rate Limits:** RPM: 50/60" in result
        # The session model and token breakdown belong to /status and /context.
        assert "claude-sonnet-4.6" not in result
        assert "Input tokens" not in result
        assert "Session Token Usage" not in result

    @pytest.mark.asyncio
    async def test_running_agent_preferred_over_cache(self):
        """When agent is in both dicts, the running one supplies /usage's rate limits."""
        running = _make_mock_agent()
        cached = _make_mock_agent()
        running.get_rate_limit_state.return_value.tag = "running-limit"
        cached.get_rate_limit_state.return_value.tag = "cached-limit"
        runner = _make_runner(SK, agent=running, cached_agent=cached)
        event = MagicMock()

        with patch("agent.rate_limit_tracker.format_rate_limit_compact", side_effect=lambda st: st.tag):
            result = await runner._handle_usage_command(event)

        assert "running-limit" in result
        assert "cached-limit" not in result


class TestUsageAccountSection:
    """Account-limits section appended to /usage output (PR #2486)."""


    @pytest.mark.asyncio
    async def test_usage_command_uses_persisted_provider_when_agent_not_running(self, monkeypatch):
        runner = _make_runner(SK)
        runner.session_store.persistence = _handle(session=SimpleNamespace(
            billing_provider="openai-codex",
            billing_base_url="https://chatgpt.com/backend-api/codex",
        ))
        session_entry = MagicMock()
        session_entry.session_id = "sess-1"
        runner.session_store.get_or_create_session.return_value = session_entry
        runner.session_store.load_transcript.return_value = [
            {"role": "user", "content": "earlier"},
        ]

        calls = []

        async def _fake_to_thread(fn, *args, **kwargs):
            # /usage dispatches BOTH the account fetch (fetch_account_usage, called
            # with the provider positionally) and the Nous credits fetch
            # (nous_credits_lines, markdown-only) through to_thread — record every
            # call rather than last-wins so we can pick out the account fetch.
            calls.append({"args": args, "kwargs": kwargs})
            return fn(*args, **kwargs)

        monkeypatch.setattr("gateway.run.asyncio.to_thread", _fake_to_thread)
        monkeypatch.setattr(
            "gateway.slash_commands_status.fetch_account_usage",
            lambda provider, base_url=None, api_key=None: object(),
        )
        monkeypatch.setattr(
            "gateway.slash_commands_status.render_account_usage_lines",
            lambda snapshot, markdown=False: [
                "📈 **Account limits**",
                "Provider: openai-codex (Pro)",
            ],
        )
        # The credits block routes through the shared nous_credits_lines() helper;
        # stub it so this account-section test stays hermetic (no portal/auth lookup).
        monkeypatch.setattr("agent.account_usage_nous.nous_credits_lines", lambda **_kw: [])

        event = MagicMock()
        result = await runner._handle_usage_command(event)

        account_call = next(c for c in calls if c["args"] == ("openai-codex",))
        assert account_call["kwargs"]["base_url"] == "https://chatgpt.com/backend-api/codex"
        assert "📈 **Account limits**" in result

    @pytest.mark.asyncio
    async def test_usage_command_falls_back_to_configured_provider_without_history(self, monkeypatch):
        """#15167: no agent, no persisted route, empty transcript -> still fetch account limits
        for the configured provider instead of the bare "no data" stub."""
        runner = _make_runner(SK)
        runner.session_store.persistence = _handle()
        session_entry = MagicMock()
        session_entry.session_id = "sess-fresh"
        runner.session_store.get_or_create_session.return_value = session_entry
        runner.session_store.load_transcript.return_value = []

        calls = []

        async def _fake_to_thread(fn, *args, **kwargs):
            calls.append({"fn": fn, "args": args, "kwargs": kwargs})
            return fn(*args, **kwargs)

        monkeypatch.setattr("gateway.run.asyncio.to_thread", _fake_to_thread)
        # The route the session's first turn resolves (a profile on Codex).
        runner._resolve_session_agent_runtime = lambda **kw: ("gpt-5.5", {"provider": "openai-codex"})
        monkeypatch.setattr(
            "gateway.slash_commands_status.fetch_account_usage",
            lambda provider, base_url=None, api_key=None: object(),
        )
        monkeypatch.setattr(
            "gateway.slash_commands_status.render_account_usage_lines",
            lambda snapshot, markdown=False: ["📈 **Account limits**", "Provider: openai-codex (Plus)",
                                              "Weekly: 91% remaining (9% used)"],
        )
        monkeypatch.setattr("agent.account_usage_nous.nous_credits_lines", lambda **_kw: [])

        result = await runner._handle_usage_command(MagicMock())

        assert any(c["args"] == ("openai-codex",) for c in calls)
        assert "📈 **Account limits**" in result and "Weekly: 91% remaining" in result

    @pytest.mark.asyncio
    async def test_usage_command_prefers_recent_persisted_route(self, monkeypatch):
        runner = _make_runner(SK)
        runner.session_store.persistence = _handle(
            session=SimpleNamespace(
                billing_provider="nous",
                billing_base_url="https://inference-api.nousresearch.com/v1/",
            ),
            route=SimpleNamespace(route=SimpleNamespace(
                model="z-ai/glm-5.2",
                billing_provider="nvidia",
                billing_base_url="https://integrate.api.nvidia.com/v1/",
                billing_mode=None,
            ), api_call_count=0),
        )
        session_entry = MagicMock(session_id="sess-1")
        runner.session_store.get_or_create_session.return_value = session_entry

        calls = []

        async def _fake_to_thread(fn, *args, **kwargs):
            calls.append({"args": args, "kwargs": kwargs})
            return fn(*args, **kwargs)

        monkeypatch.setattr("gateway.run.asyncio.to_thread", _fake_to_thread)
        monkeypatch.setattr(
            "gateway.slash_commands_status.fetch_account_usage",
            lambda provider, base_url=None, api_key=None: object(),
        )
        monkeypatch.setattr(
            "gateway.slash_commands_status.render_account_usage_lines",
            lambda snapshot, markdown=False: ["account limits"],
        )
        monkeypatch.setattr("agent.account_usage_nous.nous_credits_lines", lambda **_kw: [])

        await runner._handle_usage_command(MagicMock())

        account_call = next(c for c in calls if c["args"] == ("nvidia",))
        assert account_call["kwargs"]["base_url"] == "https://integrate.api.nvidia.com/v1/"


class TestUsageReset:
    """`/usage reset [--force]` — banked Codex reset redemption via the gateway."""

    def _event(self, args):
        event = MagicMock()
        event.get_command_args.return_value = args
        return event

    @pytest.mark.asyncio
    async def test_reset_dispatches_redeem_for_codex_agent(self, monkeypatch):
        agent = _make_mock_agent(provider="openai-codex",
                                 base_url="https://chatgpt.com/backend-api/codex",
                                 api_key="tok")
        runner = _make_runner(SK, cached_agent=agent)

        seen = {}

        def fake_redeem(*, base_url=None, api_key=None, force=False):
            seen.update(base_url=base_url, api_key=api_key, force=force)
            from agent.account_usage import CodexResetRedeemResult
            return CodexResetRedeemResult(status="reset", message="✅ redeemed", available_count=1)

        monkeypatch.setattr("agent.account_usage.redeem_codex_reset_credit", fake_redeem)

        result = await runner._handle_usage_command(self._event("reset"))

        assert result == "✅ redeemed"
        assert seen["force"] is False
        assert seen["api_key"] == "tok"


class TestUsageIsQuotaOnly:
    """The /usage output no longer repeats session token/model/context figures."""

    @pytest.mark.asyncio
    async def test_usage_omits_session_stats_and_context_breakdown(self):
        agent = _make_mock_agent()
        runner = _make_runner(SK, cached_agent=agent)
        session_entry = MagicMock()
        session_entry.session_id = "sess-bd"
        runner.session_store.get_or_create_session.return_value = session_entry
        runner.session_store.load_transcript.return_value = [
            {"role": "user", "content": "hi"},
        ]
        event = MagicMock()

        with patch("agent.rate_limit_tracker.format_rate_limit_compact", return_value="RPM: 50/60"):
            result = await runner._handle_usage_command(event)

        for absent in ("Session Token Usage", "Input tokens", "Output tokens",
                       "Compressions", "Context breakdown", "claude-sonnet-4.6"):
            assert absent not in result

    @pytest.mark.asyncio
    async def test_an_empty_quota_view_says_so(self, monkeypatch):
        """No agent, no account block, no credits, no provider quotas -> one honest line."""
        from agent.i18n import t

        runner = _make_runner(SK)
        runner._resolve_session_agent_runtime = lambda **kw: (None, {})
        monkeypatch.setattr("agent.quota_report.collect_quota_blocks", lambda: [])
        monkeypatch.setattr("agent.account_usage_nous.nous_usage_lines", lambda **_kw: [])

        result = await runner._handle_usage_command(MagicMock())

        assert result == t("gateway.usage.no_quota")


class TestUsageQuotaSection:
    """agy + opencode-go quota blocks, with block bars, appended to /usage."""

    def _quota_blocks(self, *, windows=True):
        from datetime import UTC, datetime, timedelta

        from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
        from agent.quota_report import QuotaBlock

        now = datetime.now(UTC)
        agy_window = AccountUsageWindow(label="Gemini weekly", used_percent=4.0,
                                        reset_at=now + timedelta(days=6),
                                        duration_seconds=7 * 86400.0)
        oc_window = AccountUsageWindow(label="Monthly", used_percent=28.0,
                                       reset_at=now + timedelta(days=20),
                                       duration_seconds=30 * 86400.0)
        agy = AccountUsageSnapshot(
            provider="agy", source="agy_cli", fetched_at=now,
            windows=(agy_window,),
        ) if windows else None
        oc = AccountUsageSnapshot(
            provider="opencode-go", source="go_usage_api", fetched_at=now,
            windows=(oc_window,),
        ) if windows else None
        return [QuotaBlock("agy", "agy · Antigravity", snapshot=agy),
                QuotaBlock("opencode-go", "opencode go", snapshot=oc)]

    def _armed_runner(self, monkeypatch, provider, blocks):
        from agent import quota_report

        runner = _make_runner(SK, cached_agent=_make_mock_agent(provider=provider))
        runner.session_store.get_or_create_session.return_value = MagicMock(session_id="sess-q")
        runner.session_store.load_transcript.return_value = [{"role": "user", "content": "hi"}]
        monkeypatch.setattr(quota_report, "collect_quota_blocks", lambda: blocks)
        monkeypatch.setattr("agent.rate_limit_tracker.format_rate_limit_compact",
                            lambda state: "RPM: 1/60")
        monkeypatch.setattr("gateway.slash_commands_status.fetch_account_usage",
                            lambda provider, base_url=None, api_key=None: object())
        monkeypatch.setattr("gateway.slash_commands_status.render_account_usage_lines",
                            lambda snapshot, markdown=False: ["generic-account-block"])
        monkeypatch.setattr("agent.account_usage_nous.nous_usage_lines", lambda **_kw: [])
        return runner

    @pytest.mark.asyncio
    async def test_quota_blocks_render_both_providers_with_bars(self, monkeypatch):
        runner = self._armed_runner(monkeypatch, "opencode-go", self._quota_blocks())

        result = await runner._handle_usage_command(MagicMock())

        assert "🔋 **Provider quotas**" in result
        assert "**agy · Antigravity**" in result and "**opencode go**" in result
        assert "███████" in result          # block bar, not the old "x% remaining" prose
        assert "96% left" in result and "72% left" in result
        # Linear forecast: 4% used over 1 of 7 days -> ~72% at reset; 28% over 10 of 30 days
        # -> ~16% at reset.
        assert "~72% left at reset" in result
        assert "~16% left at reset" in result

    @pytest.mark.asyncio
    async def test_a_window_that_will_exhaust_before_reset_says_so(self, monkeypatch):
        from datetime import UTC, datetime, timedelta

        from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
        from agent.quota_report import QuotaBlock

        now = datetime.now(UTC)
        block = QuotaBlock("agy", "agy · Antigravity", snapshot=AccountUsageSnapshot(
            provider="agy", source="agy_cli", fetched_at=now,
            windows=(AccountUsageWindow(label="Gemini weekly", used_percent=60.0,
                                        reset_at=now + timedelta(days=3),
                                        duration_seconds=7 * 86400.0),),
        ))
        runner = self._armed_runner(monkeypatch, "agy", [block])

        result = await runner._handle_usage_command(MagicMock())

        assert "runs out in 2d16h" in result

    @pytest.mark.asyncio
    async def test_opencode_route_drops_the_duplicate_generic_block(self, monkeypatch):
        """The quota block already shows opencode-go's windows, in the bar layout."""
        runner = self._armed_runner(monkeypatch, "opencode-go", self._quota_blocks())

        result = await runner._handle_usage_command(MagicMock())

        assert "generic-account-block" not in result

    @pytest.mark.asyncio
    async def test_a_failed_quota_fetch_keeps_the_generic_block(self, monkeypatch):
        runner = self._armed_runner(monkeypatch, "opencode-go", self._quota_blocks(windows=False))

        result = await runner._handle_usage_command(MagicMock())

        assert "generic-account-block" in result      # nothing else would show the windows
        assert "couldn't read the quota" in result

    @pytest.mark.asyncio
    async def test_other_providers_keep_their_account_block(self, monkeypatch):
        runner = self._armed_runner(monkeypatch, "openai-codex", self._quota_blocks())

        result = await runner._handle_usage_command(MagicMock())

        assert "generic-account-block" in result      # not an opencode route
        assert "🔋 **Provider quotas**" in result


class TestUsageMidTurn:
    """/usage answers while an agent is running (same mechanism as /status)."""

    def _runner(self):
        runner = _make_runner(SK)
        runner._handle_usage_command = AsyncMock(return_value="usage-body")
        runner._async_profile_scope_for_source = lambda source: contextlib.nullcontext()
        return runner

    def test_command_def_dispatches_mid_run(self):
        from hermes_cli.commands import resolve_command

        cmd = resolve_command("usage")

        assert cmd.busy_policy == "dispatch"
        assert cmd.busy_handler == "usage"

    def test_busy_route_selects_the_special_variant(self):
        from hermes_cli.commands import resolve_command

        runner = _make_runner(SK)

        assert runner._busy_slash_route(resolve_command("usage")) == ("special", "_busy_usage_command")

    @pytest.mark.asyncio
    async def test_busy_dispatch_routes_usage_to_the_variant(self):
        """The registry's busy_policy is what gets /usage answered mid-run, not a queue entry."""
        from hermes_cli.commands import resolve_command

        runner = self._runner()
        event = MagicMock()
        event.get_command_args.return_value = ""
        event.source = MagicMock()

        result = await runner._dispatch_busy_slash_command(event, resolve_command("usage"), SK, event.source)

        assert result == "usage-body"

    @pytest.mark.asyncio
    async def test_read_only_usage_runs_through_the_normal_handler(self):
        runner = self._runner()
        event = MagicMock()
        event.get_command_args.return_value = ""

        result = await runner._busy_usage_command(event, SK, MagicMock())

        assert result == "usage-body"
        runner._handle_usage_command.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_reset_is_refused_mid_run(self):
        """`reset` redeems a credit — a mutating subcommand waits for the turn to end."""
        from agent.i18n import t

        runner = self._runner()
        event = MagicMock()
        event.get_command_args.return_value = "reset --force"

        result = await runner._busy_usage_command(event, SK, MagicMock())

        assert result == t("gateway.usage.reset_busy")
        runner._handle_usage_command.assert_not_awaited()