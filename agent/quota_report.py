"""Extra provider-quota blocks for the gateway ``/usage`` command: agy (Antigravity) + OpenCode Go.

``/usage``'s session block answers "what did this conversation cost"; these blocks answer "how
much quota is left on the logins this host runs on", which is what decides whether the *next*
turn works. Both sources live outside Hermes' own API clients:

* **agy** — the Antigravity CLI prints a TSV table for its own ``/usage`` slash command
  (``agy -p "/usage"``). One row per (model family, window): remaining percent + reset stamp.
* **opencode-go** — the provider profile in ``plugins/model-providers/opencode-zen`` already
  implements ``fetch_account_usage`` against ``https://opencode.ai/zen/go/v1/usage``; this module
  reuses it through :func:`agent.account_usage.fetch_account_usage` so the credential resolution
  and the fail-open behaviour stay in one place.

Everything here is fail-open: a missing CLI, a dead endpoint or a timeout yields a block with a
short reason instead of raising, because ``/usage`` must answer while an agent is mid-turn.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Callable, Optional

from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
from agent.i18n import t
from hermes_time import safe_strftime

logger = logging.getLogger(__name__)

# One `agy -p "/usage"` round trip measured ~3.5 s on a warm host; the bound is for a cold one.
AGY_TIMEOUT_S = 30.0
# Repeated /usage in the same minute must not re-spawn the CLI or re-hit the endpoint.
CACHE_TTL_S = 60.0
BLOCK_BAR_WIDTH = 10
BAR_FILL, BAR_EMPTY = "█", "░"

# Provider slug the generic account block would duplicate (it renders the same windows in the old
# layout, without bars). Only suppressed when this module actually got windows back.
OPENCODE_PROVIDER = "opencode-go"

_EPOCH_CUTOFF = datetime(1971, 1, 1, tzinfo=UTC)  # agy's "no reset" stamp is the Unix epoch

# agy window names → (catalog key, English fallback). Anything unknown is title-cased as-is.
_WINDOW_KEYS: dict[str, tuple[str, str]] = {
    "five hour limit remaining": ("gateway.usage.quota_window_five_hour", "5h"),
    "five hour limit": ("gateway.usage.quota_window_five_hour", "5h"),
    "weekly limit remaining": ("gateway.usage.quota_window_weekly", "weekly"),
    "weekly limit": ("gateway.usage.quota_window_weekly", "weekly"),
    "monthly limit remaining": ("gateway.usage.quota_window_monthly", "monthly"),
    "monthly limit": ("gateway.usage.quota_window_monthly", "monthly"),
    "rolling window": ("gateway.usage.quota_window_rolling", "rolling"),
    "weekly": ("gateway.usage.quota_window_weekly", "weekly"),
    "monthly": ("gateway.usage.quota_window_monthly", "monthly"),
}

# agy's family names are verbose; the bar line has to fit a phone screen.
_FAMILY_SHORT = {"claude and gpt models": "Claude/GPT", "gemini models": "Gemini"}

# Full length of each fixed window, so /usage can project the burn linearly. agy/opencode name
# their windows (never a start stamp), so the label is the only source of the period:
# 5-hour session/rolling, Monday-reset weekly, and the ~monthly plan period. Unknown → None.
_HOUR = 3600.0
_DAY = 24 * _HOUR
_WINDOW_SECONDS: dict[str, float] = {
    "five hour limit remaining": 5 * _HOUR,
    "five hour limit": 5 * _HOUR,
    "weekly limit remaining": 7 * _DAY,
    "weekly limit": 7 * _DAY,
    "monthly limit remaining": 30 * _DAY,
    "monthly limit": 30 * _DAY,
    "rolling window": 5 * _HOUR,
    "weekly": 7 * _DAY,
    "monthly": 30 * _DAY,
}
# The linear projection needs enough of the window to have elapsed to mean anything; a window
# that started minutes ago would extrapolate noise into a scary "runs out in 4m".
_PROJECTION_MIN_ELAPSED_S = 600.0


@dataclass(frozen=True)
class QuotaBlock:
    """One provider's rendered block: a snapshot, or the short reason it could not be fetched."""

    key: str  # provider slug, also matched against the session's billing provider
    label: str  # display name (already localized)
    snapshot: Optional[AccountUsageSnapshot] = None
    error: Optional[str] = None

    @property
    def has_windows(self) -> bool:
        return bool(self.snapshot is not None and self.snapshot.windows)


# ── display helpers ────────────────────────────────────────────────────────────────────────────

def _display_width(text: str) -> int:
    """Rendered cell count: CJK glyphs occupy two columns in Telegram/WeChat text."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def render_block_bar(percent: float, width: int = BLOCK_BAR_WIDTH) -> str:
    """``███████░░░`` for *percent* remaining (0-100).

    Floor rather than round: 96% must not read as a full bar, and any remaining quota keeps at
    least one filled cell while anything short of 100% leaves at least one empty.
    """
    try:
        value = max(0.0, min(100.0, float(percent))) / 100.0
    except (TypeError, ValueError):
        value = 0.0
    filled = int(value * width)
    if value > 0.0 and filled == 0:
        filled = 1
    if value < 1.0 and filled == width:
        filled = width - 1
    return BAR_FILL * filled + BAR_EMPTY * (width - filled)


def reset_hint(reset_at: Optional[datetime], *, now: Optional[datetime] = None) -> str:
    """``3h20m 后重置`` / ``12-14 22:35 重置`` / ``""`` when the provider reports no reset."""
    if reset_at is None:
        return ""
    reference = now or datetime.now(UTC)
    try:
        seconds = (reset_at - reference).total_seconds()
    except TypeError:  # naïve dt from a caller: compare as UTC
        seconds = (reset_at.replace(tzinfo=UTC) - reference).total_seconds()
    if seconds <= 0:
        return t("gateway.usage.quota_reset_now")
    if seconds < 48 * 3600:
        hours, rest = divmod(int(seconds), 3600)
        minutes = rest // 60
        when = f"{hours}h{minutes:02d}m" if hours else f"{minutes}m"
        return t("gateway.usage.quota_reset_in", when=when)
    return t("gateway.usage.quota_reset_at", when=safe_strftime(reset_at.astimezone(), "%m-%d %H:%M"))


# ── agy ────────────────────────────────────────────────────────────────────────────────────────

def _window_label(raw: str) -> str:
    key, fallback = _WINDOW_KEYS.get(" ".join(raw.lower().split()), ("", raw.strip() or "window"))
    return t(key) if key else fallback


def _family_label(raw: str) -> str:
    cleaned = " ".join(raw.split())
    return _FAMILY_SHORT.get(cleaned.lower(), cleaned)


def parse_agy_usage(text: str) -> tuple[AccountUsageWindow, ...]:
    """Parse ``agy -p "/usage"`` output: ``family<TAB>window<TAB>96%<TAB>2026-12-14T14:35:35Z``.

    Header lines, warnings and anything without a percentage are skipped — the CLI's output is
    free text and a renderer must never turn a stray line into a fake quota row.
    """
    windows: list[AccountUsageWindow] = []
    for line in (text or "").splitlines():
        fields = line.split("\t")
        if len(fields) < 3:
            continue
        family, raw_window, raw_pct = fields[0], fields[1], fields[2]
        pct_text = raw_pct.strip().rstrip("%").strip()
        try:
            remaining = float(pct_text)
        except ValueError:
            continue
        remaining = max(0.0, min(100.0, remaining))
        reset_at: Optional[datetime] = None
        if len(fields) > 3 and (stamp := fields[3].strip()):
            try:
                parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                parsed = parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
                reset_at = None if parsed < _EPOCH_CUTOFF else parsed
            except ValueError:
                reset_at = None
        label = f"{_family_label(family)} {_window_label(raw_window)}".strip()
        key = " ".join(raw_window.lower().split())
        windows.append(AccountUsageWindow(label=label, used_percent=100.0 - remaining, reset_at=reset_at,
                                          duration_seconds=_WINDOW_SECONDS.get(key)))
    return tuple(windows)


def fetch_agy_quota(*, timeout: float = AGY_TIMEOUT_S) -> Optional[AccountUsageSnapshot]:
    """Quota snapshot from the Antigravity CLI, or None when the CLI is absent/prints nothing."""
    binary = (os.environ.get("HERMES_AGY_BIN") or "").strip() or shutil.which("agy")
    if not binary:
        return None
    # A scratch cwd: agy creates its project scaffolding in the directory it is started from, and
    # a quota lookup must not leave files in the operator's home or the current checkout.
    with tempfile.TemporaryDirectory(prefix="hermes-agy-usage-") as cwd:
        completed = subprocess.run(  # noqa: S603 - fixed argv, resolved binary, no shell
            [binary, "-p", "/usage"], cwd=cwd, capture_output=True, text=True,
            timeout=timeout, check=False,
        )
    windows = parse_agy_usage(completed.stdout or "")
    if not windows:
        logger.debug("agy /usage returned no quota rows (exit %s)", completed.returncode)
        return None
    return AccountUsageSnapshot(provider="agy", source="agy_cli", fetched_at=datetime.now(UTC),
                                title=t("gateway.usage.quota_provider_agy"), windows=windows)


# ── opencode ──────────────────────────────────────────────────────────────────────────────────

def fetch_opencode_quota() -> Optional[AccountUsageSnapshot]:
    """OpenCode Go subscription windows via the provider profile hook (``/zen/go/v1/usage``)."""
    from agent.account_usage import fetch_account_usage

    return fetch_account_usage(OPENCODE_PROVIDER)


# ── collection ────────────────────────────────────────────────────────────────────────────────

_cache_lock = threading.Lock()
_cache: dict[str, tuple[float, Optional[AccountUsageSnapshot]]] = {}


def _cached(key: str, fetch: Callable[[], Optional[AccountUsageSnapshot]]) -> Optional[AccountUsageSnapshot]:
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None and now - hit[0] < CACHE_TTL_S:
            return hit[1]
    value = fetch()  # outside the lock: a slow CLI must not block the other provider
    with _cache_lock:
        _cache[key] = (now, value)
    return value


def clear_cache() -> None:
    """Drop the TTL cache (tests, and after a credential change)."""
    with _cache_lock:
        _cache.clear()


def _fetch_one(key: str, fetch: Callable[[], Optional[AccountUsageSnapshot]]) -> tuple[Optional[AccountUsageSnapshot], Optional[str]]:
    try:
        return _cached(key, fetch), None
    except Exception as exc:  # health: allow BLE001 -- /usage must render even if a fetcher explodes
        from agent.account_usage import describe_fetch_error

        logger.debug("quota fetch failed for %s", key, exc_info=True)
        return None, describe_fetch_error(exc)


def collect_quota_blocks() -> list[QuotaBlock]:
    """Both blocks, fetched in parallel. Never raises; an unreachable provider keeps its reason."""
    targets = (
        QuotaBlock("agy", t("gateway.usage.quota_provider_agy")),
        QuotaBlock(OPENCODE_PROVIDER, t("gateway.usage.quota_provider_opencode")),
    )
    fetchers = (fetch_agy_quota, fetch_opencode_quota)
    with ThreadPoolExecutor(max_workers=len(targets), thread_name_prefix="usage-quota") as pool:
        results = list(pool.map(lambda pair: _fetch_one(pair[0].key, pair[1]), zip(targets, fetchers)))
    return [
        QuotaBlock(target.key, target.label, snapshot=snapshot, error=error)
        for target, (snapshot, error) in zip(targets, results)
    ]


# ── rendering ─────────────────────────────────────────────────────────────────────────────────

def _display_label(raw: str) -> str:
    """Localize a window label the provider printed verbatim (``Weekly``, ``Rolling window``)."""
    key, _fallback = _WINDOW_KEYS.get(" ".join(raw.lower().split()), ("", ""))
    return t(key) if key else raw


def _short_duration(seconds: float) -> str:
    """``2d3h`` / ``3h05m`` / ``12m`` — the projection's "runs out in" span."""
    total = max(0, int(seconds))
    days, rest = divmod(total, 86400)
    hours, rest = divmod(rest, 3600)
    minutes = rest // 60
    if days:
        return f"{days}d{hours}h"
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m"


def project_window(window: AccountUsageWindow, *, now: Optional[datetime] = None) -> str:
    """One linear forecast for a quota window: ``at reset ~N% left`` or ``runs out in …``.

    Assumes the allowance is consumed at the average rate observed so far in the window:
    ``elapsed = duration - until reset``, ``rate = used / elapsed``, and the rest of the window
    burns at that rate. Empty when the window is unknown (no duration/reset), has not aged past
    the noise floor, or nothing has been used — a hint on every line would be noise, not signal.
    """
    duration = getattr(window, "duration_seconds", None)
    reset_at = window.reset_at
    if not duration or duration <= 0 or reset_at is None or window.used_percent is None:
        return ""
    reference = now or datetime.now(UTC)
    try:
        remaining_s = (reset_at - reference).total_seconds()
    except TypeError:  # naïve dt from a caller: compare as UTC
        remaining_s = (reset_at.replace(tzinfo=UTC) - reference).total_seconds()
    if remaining_s <= 0:
        return ""
    elapsed_s = duration - remaining_s
    if elapsed_s < max(_PROJECTION_MIN_ELAPSED_S, duration * 0.02):
        return ""  # too early in the window to extrapolate
    used = max(0.0, min(100.0, float(window.used_percent)))
    if used <= 0.0:
        return ""
    rate = used / elapsed_s  # percent per second
    projected = used + rate * remaining_s
    if projected < 100.0:
        return t("gateway.usage.quota_projection_ok", pct=f"{100.0 - projected:.0f}")
    return t("gateway.usage.quota_projection_exhaust", when=_short_duration((100.0 - used) / rate))


def _window_line(label: str, window: AccountUsageWindow, label_width: int,
                 *, now: Optional[datetime] = None) -> str:
    label = _display_label(label)
    if window.used_percent is None:
        body = t("gateway.usage.quota_unavailable_window")
    else:
        remaining = max(0.0, min(100.0, 100.0 - float(window.used_percent)))
        body = (f"{render_block_bar(remaining)}  "
                f"{t('gateway.usage.quota_left', pct=f'{remaining:.0f}%')}")
    hint = reset_hint(window.reset_at, now=now)
    projection = project_window(window, now=now)
    tail = "  ·  ".join(part for part in (hint, projection) if part)
    return f"  {_pad(label, label_width)}  {body}{'  ·  ' + tail if tail else ''}"


def render_quota_lines(blocks: list[QuotaBlock], *, markdown: bool = False,
                       now: Optional[datetime] = None) -> list[str]:
    """The quota section: one header, then a labeled block per provider with block bars.

    Layout is plain text (no ANSI): Telegram/WeChat render proportional fonts, so every line
    carries its own labels instead of relying on column alignment across lines.
    """
    if not blocks:
        return []
    bold = "**" if markdown else ""
    lines = [t("gateway.usage.quota_header")]
    for block in blocks:
        lines.append(f"{bold}{block.label}{bold}")
        snapshot = block.snapshot
        if snapshot is None or not snapshot.windows:
            reason = block.error or t("gateway.usage.quota_no_data")
            lines.append("  " + t("gateway.usage.quota_block_unavailable", reason=reason))
            continue
        label_width = max(_display_width(_display_label(w.label)) for w in snapshot.windows)
        lines.extend(_window_line(w.label, w, label_width, now=now) for w in snapshot.windows)
    return lines
