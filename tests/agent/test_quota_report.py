"""``agent/quota_report.py``: agy TSV parsing, block bars and the fail-open quota section."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from agent import quota_report
from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow

AGY_SAMPLE = (
    "Gemini Models\tWeekly Limit Remaining\t96%\t2026-12-14T14:35:35Z\n"
    "Gemini Models\tFive Hour Limit Remaining\t96%\t2026-12-08T04:28:59Z\n"
    "Claude and GPT models\tWeekly Limit Remaining\t100%\t1970-01-01T00:00:00Z\n"
    "Claude and GPT models\tFive Hour Limit Remaining\t100%\t1970-01-01T00:00:00Z\n"
)

# Every test here stubs its own I/O (subprocess.run / the two fetchers), so opt out of the
# suite-wide stub that pins the fetchers to "no data" — otherwise there is nothing to test.
pytestmark = pytest.mark.real_quota_cli


@pytest.fixture(autouse=True)
def _clear_cache():
    quota_report.clear_cache()
    yield
    quota_report.clear_cache()


def _snapshot(provider: str, windows) -> AccountUsageSnapshot:
    return AccountUsageSnapshot(provider=provider, source="test", fetched_at=datetime.now(UTC),
                                windows=tuple(windows))


class TestParseAgyUsage:
    def test_parses_rows_into_remaining_windows(self):
        windows = quota_report.parse_agy_usage(AGY_SAMPLE)

        assert len(windows) == 4
        first = windows[0]
        assert first.used_percent == pytest.approx(4.0)  # 96% remaining -> 4% used
        assert first.reset_at == datetime(2026, 12, 14, 14, 35, 35, tzinfo=UTC)
        assert first.label == "Gemini weekly"
        # Window length feeds /usage's linear forecast.
        assert first.duration_seconds == 7 * 86400.0
        assert windows[1].duration_seconds == 5 * 3600.0

    def test_epoch_reset_stamp_means_no_reset(self):
        windows = quota_report.parse_agy_usage(AGY_SAMPLE)

        assert windows[2].reset_at is None
        assert windows[2].used_percent == pytest.approx(0.0)

    def test_skips_junk_lines_and_malformed_percentages(self):
        text = "\n".join([
            "Checking quota...",
            "no tabs here",
            "Gemini Models\tWeekly Limit Remaining\tn/a\t2026-12-14T14:35:35Z",
            "Gemini Models\tWeekly Limit Remaining\t42%\t2026-12-14T14:35:35Z",
        ])

        windows = quota_report.parse_agy_usage(text)

        assert len(windows) == 1 and windows[0].used_percent == pytest.approx(58.0)

    def test_clamps_out_of_range_percentages(self):
        windows = quota_report.parse_agy_usage("Gemini Models\tWeekly Limit Remaining\t140%\t\n")

        assert windows[0].used_percent == pytest.approx(0.0)


class TestBlockBar:
    @pytest.mark.parametrize("percent,filled", [(100, 10), (96, 9), (72, 7), (50, 5), (4, 1), (1, 1), (0, 0)])
    def test_filled_cells_track_remaining(self, percent, filled):
        bar = quota_report.render_block_bar(percent)

        assert len(bar) == quota_report.BLOCK_BAR_WIDTH
        assert bar.count(quota_report.BAR_FILL) == filled
        assert bar.count(quota_report.BAR_EMPTY) == quota_report.BLOCK_BAR_WIDTH - filled

    def test_almost_full_still_leaves_one_empty_cell(self):
        assert quota_report.render_block_bar(99.6).endswith(quota_report.BAR_EMPTY)


class TestResetHint:
    def test_future_reset_reads_as_countdown(self):
        now = datetime(2026, 12, 8, 4, 0, tzinfo=UTC)

        assert quota_report.reset_hint(now + timedelta(hours=3, minutes=5), now=now) == "resets in 3h05m"

    def test_far_reset_reads_as_a_wall_clock_stamp(self):
        now = datetime(2026, 12, 8, 4, 0, tzinfo=UTC)

        hint = quota_report.reset_hint(now + timedelta(days=6), now=now)

        assert "resets 12-14" in hint

    def test_past_reset_and_no_reset(self):
        now = datetime(2026, 12, 8, 4, 0, tzinfo=UTC)

        assert quota_report.reset_hint(now - timedelta(minutes=1), now=now) == "resetting now"
        assert quota_report.reset_hint(None) == ""


class TestFetchAgyQuota:
    def test_runs_the_cli_from_a_scratch_directory(self, tmp_path, monkeypatch):
        seen = {}

        def fake_run(argv, **kwargs):
            seen["argv"] = argv
            seen["cwd"] = kwargs.get("cwd")
            return SimpleNamespace(stdout=AGY_SAMPLE, returncode=0)

        monkeypatch.setattr(quota_report.shutil, "which", lambda name: "/usr/local/bin/agy")
        monkeypatch.setattr(quota_report.subprocess, "run", fake_run)

        snapshot = quota_report.fetch_agy_quota()

        assert seen["argv"] == ["/usr/local/bin/agy", "-p", "/usage"]
        assert seen["cwd"] != str(tmp_path)
        assert snapshot is not None
        assert snapshot.provider == "agy" and len(snapshot.windows) == 4

    def test_missing_cli_yields_nothing(self, monkeypatch):
        monkeypatch.setattr(quota_report.shutil, "which", lambda name: None)
        monkeypatch.delenv("HERMES_AGY_BIN", raising=False)

        assert quota_report.fetch_agy_quota() is None

    def test_explicit_binary_env_wins(self, monkeypatch):
        seen = {}

        def fake_run(argv, **kwargs):
            seen["argv"] = argv
            return SimpleNamespace(stdout=AGY_SAMPLE, returncode=0)

        monkeypatch.setenv("HERMES_AGY_BIN", "/opt/agy")
        monkeypatch.setattr(quota_report.subprocess, "run", fake_run)

        quota_report.fetch_agy_quota()

        assert seen["argv"][0] == "/opt/agy"

    def test_empty_output_yields_nothing(self, monkeypatch):
        monkeypatch.setattr(quota_report.shutil, "which", lambda name: "/usr/local/bin/agy")
        monkeypatch.setattr(quota_report.subprocess, "run",
                            lambda argv, **kw: SimpleNamespace(stdout="", returncode=1))

        assert quota_report.fetch_agy_quota() is None


class TestCollectQuotaBlocks:
    def test_fetchers_run_in_parallel_and_fail_open(self, monkeypatch):
        monkeypatch.setattr(quota_report, "fetch_agy_quota",
                            lambda **kw: _snapshot("agy", [AccountUsageWindow("Gemini weekly", 4.0)]))

        def boom():
            raise RuntimeError("no credential")

        monkeypatch.setattr(quota_report, "fetch_opencode_quota", boom)

        blocks = quota_report.collect_quota_blocks()

        by_key = {block.key: block for block in blocks}
        assert by_key["agy"].has_windows
        assert by_key["opencode-go"].snapshot is None
        assert by_key["opencode-go"].error == "RuntimeError"

    def test_results_are_cached_for_the_ttl(self, monkeypatch):
        calls = []

        def counted(**kwargs):
            calls.append(1)
            return _snapshot("agy", [AccountUsageWindow("Gemini weekly", 4.0)])

        monkeypatch.setattr(quota_report, "fetch_agy_quota", counted)
        monkeypatch.setattr(quota_report, "fetch_opencode_quota", lambda: None)

        quota_report.collect_quota_blocks()
        quota_report.collect_quota_blocks()

        assert len(calls) == 1


class TestProjectWindow:
    """The linear burn forecast: will the allowance last to the reset?"""

    def test_comfortable_pace_shows_the_expected_remainder(self):
        now = datetime(2026, 12, 8, 4, 0, tzinfo=UTC)
        # 4% used over the first day of a 7-day window -> 28% used by the reset.
        window = AccountUsageWindow("Gemini weekly", 4.0, now + timedelta(days=6),
                                    duration_seconds=7 * 86400.0)

        assert quota_report.project_window(window, now=now) == "on this pace ~72% left at reset"

    def test_fast_pace_predicts_exhaustion_before_the_reset(self):
        now = datetime(2026, 12, 8, 4, 0, tzinfo=UTC)
        # 60% used over 4 of 7 days (15%/day) -> the last 40% lasts 2d16h.
        window = AccountUsageWindow("Gemini weekly", 60.0, now + timedelta(days=3),
                                    duration_seconds=7 * 86400.0)

        assert quota_report.project_window(window, now=now) == "on this pace runs out in 2d16h"

    def test_unknown_window_length_has_no_forecast(self):
        now = datetime(2026, 12, 8, 4, 0, tzinfo=UTC)

        assert quota_report.project_window(AccountUsageWindow("Custom", 40.0, now + timedelta(hours=2)),
                                           now=now) == ""

    def test_just_started_window_is_not_extrapolated(self):
        now = datetime(2026, 12, 8, 4, 0, tzinfo=UTC)
        # Only two minutes into a 5-hour window: noise, not a rate.
        window = AccountUsageWindow("Rolling window", 40.0, now + timedelta(hours=5) - timedelta(minutes=2),
                                    duration_seconds=5 * 3600.0)

        assert quota_report.project_window(window, now=now) == ""

    def test_nothing_used_has_no_forecast(self):
        now = datetime(2026, 12, 8, 4, 0, tzinfo=UTC)
        window = AccountUsageWindow("Monthly", 0.0, now + timedelta(days=15), duration_seconds=30 * 86400.0)

        assert quota_report.project_window(window, now=now) == ""


class TestRenderQuotaLines:
    def test_renders_header_bars_and_reset_hints(self):
        now = datetime.now(UTC)
        blocks = [
            quota_report.QuotaBlock("agy", "agy · Antigravity", snapshot=_snapshot("agy", [
                AccountUsageWindow("Gemini weekly", 4.0, now + timedelta(hours=3)),
                AccountUsageWindow("Claude/GPT weekly", 0.0, None),
            ])),
            quota_report.QuotaBlock("opencode-go", "opencode go", snapshot=_snapshot("opencode-go", [
                AccountUsageWindow("Monthly", 28.0, now + timedelta(days=20)),
            ])),
        ]

        lines = quota_report.render_quota_lines(blocks, markdown=True)

        assert lines[0] == "🔋 **Provider quotas**"
        assert "**agy · Antigravity**" in lines
        assert "**opencode go**" in lines
        joined = "\n".join(lines)
        assert "96% left" in joined and "72% left" in joined
        assert quota_report.BAR_FILL * 9 in joined
        assert "·" in joined  # reset hint separator
        # The provider's own verbatim label is localized to the catalog wording.
        assert "monthly" in joined

    def test_unavailable_block_keeps_its_reason(self):
        blocks = [quota_report.QuotaBlock("opencode-go", "opencode go", error="HTTPStatusError: HTTP 401")]

        lines = quota_report.render_quota_lines(blocks)

        assert any("HTTP 401" in line for line in lines)

    def test_no_blocks_render_nothing(self):
        assert quota_report.render_quota_lines([]) == []
