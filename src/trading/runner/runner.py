"""Top-level Runner — wires a Cycle to APScheduler.

The Runner builds the heavyweight dependencies (cache, store, risk manager,
broker, alerts) from a ``RunnerConfig``, then schedules ``Cycle.run_cycle``
on a crontab trigger. Two execution modes:

* ``run_forever()`` — start the scheduler and block on ``asyncio.run``.
  Used by the CLI ``trading paper`` / ``trading live`` commands.
* ``run_once()`` — fire a single cycle synchronously without the scheduler.
  Used by tests, by ``--once`` CLI invocation, and as a way to validate
  the wiring before scheduling.

Construction goes through ``Runner.from_config(cfg)`` so we keep the
constructor dependency-injectable for tests but the production path picks
sane defaults from ``settings``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from trading.core.config import settings
from trading.core.logging import logger
from trading.core.types import AccountSnapshot, AssetClass, Instrument
from trading.data.base import DataSource
from trading.data.cache import ParquetCache
from trading.execution.base import Broker
from trading.execution.simulator import Simulator
from trading.execution.store import OrderStore
from trading.risk.limits import RiskLimits
from trading.risk.manager import RiskManager
from trading.runner.alerts import TelegramAlerts
from trading.runner.config import RunnerConfig
from trading.runner.cycle import Cycle, CycleReport
from trading.runner.state import RunnerStore


def _default_source_factory(instrument: Instrument) -> DataSource:
    """Pick the right adapter per asset class. Mirrors cli._source_for so
    the runner and the CLI fetch from identical sources."""
    cls = instrument.asset_class
    if cls in (AssetClass.EQUITY, AssetClass.ETF):
        from trading.data.yfinance_source import YFinanceSource

        return YFinanceSource()
    if cls == AssetClass.CRYPTO:
        from trading.data.ccxt_source import CcxtSource

        return CcxtSource(exchange_id=instrument.exchange or "binance")
    if cls == AssetClass.FX:
        from trading.data.ibkr_source import IbkrSource

        return IbkrSource()
    raise ValueError(f"no DataSource configured for asset_class={cls.value}")


def _fetch_spy_vix(lookback_days: int = 260) -> tuple[Any, Any]:
    """Pull SPY + ^VIX daily series from yfinance for the advisor.

    Lightweight — only two symbols. Returns (spy_series, vix_series).
    Either may be empty/None if the fetch failed; the caller treats
    failure as "no data, skip this poll."
    """
    try:
        import pandas as pd
        import yfinance as yf
    except Exception:
        return None, None
    try:
        raw = yf.download(
            "SPY ^VIX",
            period=f"{lookback_days}d",
            auto_adjust=True,
            progress=False,
            threads=False,
            group_by="ticker",
        )
        if isinstance(raw.columns, pd.MultiIndex):
            spy = raw["SPY"]["Close"].dropna()
            vix = raw["^VIX"]["Close"].dropna()
        else:
            spy = raw["Close"].dropna()
            vix = None
        if spy.index.tz is None:
            spy.index = spy.index.tz_localize("UTC")
        if vix is not None and vix.index.tz is None:
            vix.index = vix.index.tz_localize("UTC")
        return spy.sort_index(), (vix.sort_index() if vix is not None else None)
    except Exception:
        return None, None


_CRON_DOW_NAMES = {
    "MON": "Mondays",
    "TUE": "Tuesdays",
    "WED": "Wednesdays",
    "THU": "Thursdays",
    "FRI": "Fridays",
    "SAT": "Saturdays",
    "SUN": "Sundays",
}


def _precycle_trigger(cron: str, tz: str, *, lead_minutes: int = 60) -> Any:
    """A cron trigger ``lead_minutes`` before ``cron``, or None.

    DERIVED from the cycle's own schedule rather than hardcoded, so the
    two cannot drift: change CRON in .env and the pre-cycle warning
    follows it. A readiness check that fires an hour before a cycle that
    has since moved is worse than none — it would report "all clear" and
    then the cycle would run unchecked.

    Only handles the fixed ``m h * * DOW`` shape the runner actually uses.
    Anything cleverer (step values, lists in the minute field) returns
    None and the job is simply not scheduled, which is honest.
    """
    # Imported here, not at module scope: apscheduler is only needed when
    # a runner is actually being wired, and the rest of this module is
    # importable without it.
    from apscheduler.triggers.cron import CronTrigger

    parts = cron.split()
    if len(parts) != 5:
        return None
    minute, hour, dom, month, dow = parts
    try:
        m, h = int(minute), int(hour)
    except ValueError:
        return None  # ranges/steps in minute or hour — not our shape

    total = h * 60 + m - lead_minutes
    if total < 0:
        # Crossing midnight backwards would also shift the day-of-week,
        # and getting that subtly wrong is worse than not running.
        logger.bind(component="runner").warning(
            f"pre-cycle check skipped: {cron} minus {lead_minutes}m crosses midnight"
        )
        return None
    return CronTrigger(
        minute=total % 60, hour=total // 60, day=dom, month=month, day_of_week=dow, timezone=tz
    )


#: How far ahead of the cycle the committee debates: 15:00 cycle -> 13:00,
#: leaving 75 minutes before the PM decides at 14:15.
COMMITTEE_LEAD_MINUTES = 120


def _committee_trigger(cron: str, tz: str) -> Any:
    """The committee's scheduled debate, derived from the cycle (ungated).

    Why (2026-09-27). The committee ran Monday and Friday every week while
    the cycle moved to every second Friday — four debates per decision,
    three of them feeding nothing. The operator's intent is one debate
    just before each scheduled cycle, so it is derived from the cycle
    cron like the PM and the broker check, and the caller gates it to
    cycle weeks. ``AGENTS_COMMITTEE_CRON`` still overrides the time (the
    week gate still applies). Manual ``/committee`` and the late-day
    de-risk check are unchanged.
    """
    from apscheduler.triggers.cron import CronTrigger

    override = os.getenv("AGENTS_COMMITTEE_CRON", "").strip()
    if override:
        return CronTrigger.from_crontab(override, timezone="America/New_York")
    try:
        lead = int(os.getenv("AGENTS_COMMITTEE_LEAD_MINUTES", str(COMMITTEE_LEAD_MINUTES)))
    except ValueError:
        lead = COMMITTEE_LEAD_MINUTES
    return _precycle_trigger(cron, tz, lead_minutes=lead) or CronTrigger(
        day_of_week="fri", hour=13, minute=0, timezone="America/New_York"
    )


def _historian_trigger() -> Any:
    """Friday-only distillation, after the nightly grader.

    Keep the cadence in one helper so the schedule has a direct, testable
    representation rather than being buried among the runner's jobs.
    """
    from apscheduler.triggers.cron import CronTrigger

    # Keep the full post-close learning chain on New York wall time.  A UTC
    # literal put the winter grader before the cache refresh, then let the
    # historian distil that incomplete result.
    return CronTrigger(day_of_week="fri", hour=19, minute=0, timezone="America/New_York")


def _nyse_rth_every_15(offset_minute: int) -> Any:
    """Every 15 minutes inside NYSE regular hours, on New York wall time.

    The guards and the sentinel used ``hour="13-20"`` in UTC. That is
    09:05-16:50 New York in summer (two pre-open passes and four after the
    close, whose market orders queue to the next open) and 08:05-15:50 in
    winter (ninety minutes of stale pre-open prints, and the last ten
    minutes of the session missed). Anchoring on New York time makes both
    seasons 09:30-16:00.
    """
    from apscheduler.triggers.combining import OrTrigger
    from apscheduler.triggers.cron import CronTrigger

    tz = "America/New_York"
    minutes = sorted({(offset_minute + 15 * i) % 60 for i in range(4)})
    opening = ",".join(str(m) for m in minutes if m >= 30)
    return OrTrigger(
        [
            CronTrigger(day_of_week="mon-fri", hour=9, minute=opening, timezone=tz),
            CronTrigger(
                day_of_week="mon-fri",
                hour="10-15",
                minute=",".join(str(m) for m in minutes),
                timezone=tz,
            ),
        ]
    )


#: The schedule timezone that keeps the weekly cycle a fixed distance from
#: the NYSE close in both DST seasons.
NYSE_TZ = "America/New_York"


def _cycle_dst_warning(cron: str, tz: str) -> str | None:
    """Warn when a UTC-anchored weekday cycle will drift against the NYSE.

    CRON=5 21 * * FRI (UTC) is 17:05 New York in summer and 16:05 in
    winter: five minutes after the close, before the free daily bar is
    final. The TODO asked someone to remember to edit .env twice a year.
    Anchoring the cron in New York time removes the chore.
    """
    parts = cron.split()
    if len(parts) != 5:
        return None
    try:
        hour = int(parts[1])
    except ValueError:
        return None
    if tz == NYSE_TZ:
        # The opposite migration mistake: SCHEDULE_TZ switched to New York
        # while CRON still holds the old UTC hour (5 21 -> 21:05 New York,
        # i.e. Saturday 01:05 UTC). In-session cycles are legitimate: live
        # ran 0 19 UTC = 15:00 New York, an hour before the close, by choice.
        if not 9 <= hour <= 20:
            return (
                f"cycle cron {cron!r} runs at {hour:02d}:xx New York, outside "
                "09:00-20:59. If CRON still holds a UTC hour, convert it "
                "(e.g. '0 19' UTC -> '0 15' New York)."
            )
        return None
    if tz.upper() in {"UTC", "ETC/UTC", "GMT"} and 12 <= hour <= 23:
        return (
            f"cycle cron {cron!r} is anchored in {tz}; it shifts one hour against the "
            f"NYSE close at every DST change. Set SCHEDULE_TZ={NYSE_TZ} and express "
            "CRON in New York time (e.g. '5 17 * * FRI')."
        )
    return None


def _add_scorecard_backfill_targets(
    symbols: set[str],
    starts: dict[str, datetime],
    targets: list[dict[str, Any]],
    *,
    default_start: datetime,
) -> None:
    """Add cacheable ungraded subjects without letting one bad row block all.

    A scorecard call may name an ETF or an index proxy outside the trading
    universe. It must join both collections: ``starts`` determines the
    requested history, while ``symbols`` controls which requests are made.
    """
    from trading.runtime.portfolio_stats import cache_symbol_for_subject

    for target in targets:
        try:
            symbol = cache_symbol_for_subject(str(target["subject"]))
            if (
                symbol in {"PORTFOLIO", "BOOK", "MARKET"}
                or not symbol.replace("-", "").replace(".", "").isalnum()
            ):
                continue  # aggregate prose such as "portfolio" is not a price series
            earliest = datetime.fromtimestamp(float(target["earliest_ts"]), tz=timezone.utc)
        except (KeyError, TypeError, ValueError, OverflowError):
            logger.bind(component="data").warning("invalid scorecard refresh target skipped")
            continue
        # ``starts`` alone is inert: the fetch loop iterates ``symbols``.
        symbols.add(symbol)
        starts[symbol] = min(starts.get(symbol, default_start), earliest - timedelta(days=3))


#: Three years of daily history for the reference series (see below).
REFERENCE_LOOKBACK_DAYS = 1100
#: Asset-class ETFs the rotation and macro views compare against.
_REFERENCE_MACRO_ETFS = ("QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "HYG", "GLD", "DBC")


def _add_reference_targets(
    symbols: set[str], starts: dict[str, datetime], *, end: datetime
) -> None:
    """Keep SPY, the sector ETFs and the asset-class ETFs at ~3 years deep.

    Why (2026-09-27). No strategy universe contains them, so the daily
    refresh only ever fetched SPY or a sector ETF as a scorecard subject,
    starting 30 days back. The dashboard needs 210 SPY closes for the
    200-day line and ~15 months per sector for the rotation graph; with a
    month of history both panels said "not cached" on the live box. The
    cache fills a missing prefix on request, so the first pass backfills
    three years and every later pass is the usual one-day suffix.
    """
    from trading.runtime.news_watch import SECTOR_ETFS

    start = end - timedelta(days=REFERENCE_LOOKBACK_DAYS)
    for sym in ("SPY", *SECTOR_ETFS, *_REFERENCE_MACRO_ETFS):
        symbols.add(sym)
        starts[sym] = min(starts.get(sym, start), start)


def _add_conviction_targets(
    symbols: set[str], starts: dict[str, datetime], *, end: datetime
) -> None:
    """Keep the watchlist and everything owned at a full year of prices.

    Six of the fifteen watchlist names are outside the S&P 500, so the refresh
    never fetched them and no agent could judge them (2027-01-01). The same goes
    for the agents' own ideas and the Nasdaq 100 members the S&P leaves out.
    """
    from trading.agents.conviction import (
        live_positions,
        load_book,
        named_by_agents,
        nasdaq_symbols,
        watchlist_symbols,
    )

    try:
        wanted = {
            *watchlist_symbols(settings.state_dir),
            *named_by_agents(settings.state_dir),
            *nasdaq_symbols(),
            *load_book(settings.state_dir),
            *(live_positions(settings.state_dir) or {}),
        }
    except Exception:
        logger.bind(component="data").exception("watchlist refresh targets unavailable")
        return
    start = end - timedelta(days=420)
    for sym in wanted:
        symbols.add(sym)
        starts[sym] = min(starts.get(sym, start), start)


def _humanize_cron(expr: str, tz: str = "UTC") -> str:
    """Translate a 5-field cron string into something humans read.

    Only handles the common case "M H * * DOW" — falls back to the raw
    expression for anything more exotic (the operator can read cron;
    the goal is just to avoid surprising the user with `5 21 * * FRI`).
    """
    parts = expr.split()
    if len(parts) != 5:
        return expr
    minute, hour, dom, mon, dow = parts
    try:
        m = int(minute)
        h = int(hour)
    except ValueError:
        return expr
    label = "New York" if tz == "America/New_York" else tz
    time_s = f"{h:02d}:{m:02d} {label}"
    if dom == "*" and mon == "*" and dow == "*":
        return f"daily at {time_s}"
    if dom == "*" and mon == "*" and dow.upper() in _CRON_DOW_NAMES:
        return f"{_CRON_DOW_NAMES[dow.upper()]} {time_s}"
    return expr


def _humanize_strategy(slug: str, params: dict[str, Any]) -> str:
    """Translate a strategy slug + params into a one-line description.

    Falls back to the raw slug for strategies we haven't pretty-printed
    yet; safe to extend without coupling.
    """
    if slug == "top_k_momentum":
        k = params.get("k", 8)
        lookback = params.get("lookback", 126)
        skip = params.get("skip", 21)
        rebal = params.get("rebalance", 63)
        return (
            f"Top-{k} momentum (lookback {lookback}d, skip {skip}d, rebalance every {rebal} bars)"
        )
    if not params:
        return slug
    p = ", ".join(f"{k}={v}" for k, v in params.items())
    return f"{slug} ({p})"


class Runner:
    """Coordinates one Cycle on an APScheduler crontab. Holds no state of
    its own — restart safety comes from the SQLite stores and halt file."""

    def __init__(
        self,
        config: RunnerConfig,
        *,
        cycle: Cycle,
        broker: Broker,
        alerts: TelegramAlerts,
    ) -> None:
        self.config = config
        self.cycle = cycle
        self.broker = broker
        self.alerts = alerts
        self._scheduler: Any = None
        # Health-tracking state. Reset to 0 on a successful cycle.
        # Persisted so a container restart doesn't silently reset the counter
        # below the auto-halt threshold (audit fix #8).
        self._error_counter_path = settings.state_dir / "consecutive_errors.json"
        self._consecutive_errors: int = self._load_error_counter()
        self._last_success_ts: datetime | None = None
        # Cycle cooldown: refuse to start another cycle within this window
        # of the previous one starting (audit fix #11). Prevents overlap
        # if the cron and an off-cycle trigger fire near-simultaneously.
        self._last_cycle_start_ts: datetime | None = None
        # A best-effort, read-only market-watch repair after a late restart.
        # Keep its task so it cannot be garbage-collected while its network
        # collection is in flight and can be cancelled during shutdown.
        self._startup_market_watch_task: asyncio.Task[None] | None = None
        # The cron trigger and a post-restart catch-up can meet just after
        # the scheduled slot.  One async lock keeps that benign race from
        # issuing duplicate yfinance batches or racing the state artifact.
        self._market_watch_lock: asyncio.Lock | None = None
        # The scheduled PM and /pm run share a decision file. Keep the full
        # refresh/context/decision sequence together so an older run cannot
        # overwrite a newer refusal or decision.
        self._agent_pm_lock: asyncio.Lock | None = None
        # Deduplicate the operational warning emitted when a live process
        # starts/restarts after the narrow NYSE-open capture window.  The
        # safety block remains active; only the repeated Telegram noise is
        # suppressed until the reason changes or a trusted baseline arrives.
        self._last_risk_monitor_reject_reason: str | None = None

    # -------------------------------------------------- factory

    @classmethod
    def from_config(
        cls,
        config: RunnerConfig,
        *,
        broker: Broker | None = None,
        alerts: TelegramAlerts | None = None,
        source_factory: Callable[[Instrument], DataSource] | None = None,
    ) -> Runner:
        settings.ensure_dirs()
        state_dir = settings.state_dir

        # Before anything reads a baseline off disk: does this directory
        # belong to the environment we are running as? A paper cycle that
        # wrote into state/live is what halted the first live session at
        # -91.82% (2026-08-07). Raises StateEnvMismatchError — deliberately
        # fatal, deliberately not self-healing.
        from trading.core.state_env import assert_state_dir_env

        assert_state_dir_env(state_dir, settings.trading_env)

        cache = ParquetCache(settings.data_dir)
        order_store = OrderStore(config.order_db_path or (state_dir / "orders.db"))
        runner_store = RunnerStore(config.state_db_path or (state_dir / "runner.db"))
        risk_manager = RiskManager(
            RiskLimits.from_settings(settings),
            halt_state_path=Path(config.halt_state_path or (state_dir / "halt.json")),
        )

        if broker is None:
            broker = Simulator(initial_cash=config.initial_cash)
            broker.connect()
        if alerts is None:
            alerts = TelegramAlerts(
                token=settings.telegram_bot_token,
                chat_id=settings.telegram_chat_id,
                enabled=bool(settings.telegram_bot_token and settings.telegram_chat_id),
            )

        heartbeat_path = Path(config.heartbeat_path or (state_dir / "heartbeat.json"))

        # Optional playbook: load the YAML and build a VIX-based regime
        # provider. The cycle treats playbook == None as the static path.
        playbook = None
        regime_label_fn = None
        if config.playbook_path:
            from trading.runner.playbook import load_playbook

            playbook = load_playbook(config.playbook_path)
            regime_label_fn = _build_regime_label_fn(playbook)

        cycle = Cycle(
            config,
            cache=cache,
            source_factory=source_factory or _default_source_factory,
            broker=broker,
            risk_manager=risk_manager,
            order_store=order_store,
            runner_store=runner_store,
            alerts=alerts,
            heartbeat_path=heartbeat_path,
            playbook=playbook,
            regime_label_fn=regime_label_fn,
        )
        return cls(config, cycle=cycle, broker=broker, alerts=alerts)

    # -------------------------------------------------- single-shot

    def run_once(self) -> CycleReport:
        """Fire one cycle synchronously. The simulator path will need its
        own ``step(ts, bars)`` call from the caller; this method assumes
        the broker is already up-to-date."""
        return self.cycle.run_cycle()

    def _register_core_background_jobs(self) -> None:
        """Register data, safety, and ops work independent of main-chat setup.

        The primary Telegram bot is an operator interface, not a dependency
        of cache maintenance, scorecard grading, position guards, or the
        separate ops channel.  Their own alert calls already degrade to
        no-ops when no chat is configured.
        """
        from apscheduler.triggers.cron import CronTrigger
        from apscheduler.triggers.interval import IntervalTrigger

        from trading.runtime.guards import enabled as guards_enabled
        from trading.runtime.market_watch import (
            SCHEDULE_HOUR,
            SCHEDULE_MINUTE,
            SCHEDULE_TIMEZONE,
        )

        # Position guards: ATR trailing stops + profit ratchet. Same RTH
        # cadence as the sentinel, offset 5 min. This is safety work, not a
        # notification feature, so a missing chat configuration must not
        # disable it.
        if guards_enabled():
            self._scheduler.add_job(
                self._run_guards_async,
                _nyse_rth_every_15(5),
                id="guards",
                replace_existing=True,
                max_instances=1,
            )

        # Broker readiness, ONE HOUR before the cycle. IBKR mandates 2FA
        # for every user and re-prompts after its daily restart and weekly
        # shutdown; IBC retries a missed prompt, but only a human can answer
        # it. This remains useful with an ops-only Telegram channel.
        try:
            pre = self._cadence_gate(
                _precycle_trigger(self.config.schedule_cron, self.config.schedule_tz)
            )
            if pre is None:
                logger.bind(component="runner").warning(
                    "pre-cycle broker check NOT scheduled: cannot derive a lead time from "
                    f"cron {self.config.schedule_cron!r} (crosses midnight, or an "
                    "unsupported shape). A dead gateway will only be discovered AT the cycle."
                )
            else:
                self._scheduler.add_job(
                    self._check_broker_ready_async,
                    pre,
                    id="broker_ready",
                    replace_existing=True,
                    max_instances=1,
                )
                logger.bind(component="runner").info(
                    f"pre-cycle broker check scheduled {self.PRECYCLE_LEAD_MINUTES}min "
                    f"before the cycle: {pre}"
                )
        except Exception:
            logger.bind(component="runner").exception(
                "pre-cycle broker check could not be scheduled — a dead gateway will "
                "only be discovered at the cycle itself"
            )

        # Refresh at 17:40 New York time, leaving the free daily source room
        # to publish final bars after the regular close. Market watch runs
        # later from this refreshed cache.
        self._scheduler.add_job(
            self._refresh_price_cache_async,
            CronTrigger(day_of_week="mon-fri", hour=17, minute=40, timezone="America/New_York"),
            id="price_cache_refresh",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )

        # Broker reconciliation after every weekday close, well before the
        # gateway's nightly restart (23:30 UTC) wipes the session. Read-only:
        # it records fills, broker-side cancels and permIds; it never trades.
        self._scheduler.add_job(
            self._run_broker_reconcile_async,
            CronTrigger(day_of_week="mon-fri", hour=16, minute=30, timezone="America/New_York"),
            id="broker_reconcile",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )

        # IBKR Flex history (daily NAV + deposits/withdrawals), once a day
        # after IBKR's overnight statement refresh. Only with a read-only
        # Flex token configured; see runtime/account_history.py.
        if os.getenv("FLEX_TOKEN") and os.getenv("FLEX_QUERY_ID"):
            self._scheduler.add_job(
                self._run_flex_history_async,
                CronTrigger(day_of_week="tue-sat", hour=7, minute=30, timezone="America/New_York"),
                id="flex_history",
                replace_existing=True,
                max_instances=1,
                coalesce=True,
            )

        # Index constituents are trading inputs, not an alert-only feature.
        self._scheduler.add_job(
            self._refresh_universes_async,
            CronTrigger(day_of_week="sun", hour=3, minute=0, timezone="UTC"),
            id="universe_refresh",
            replace_existing=True,
            max_instances=1,
        )

        # Ops watchdog: a dedicated OPS_TELEGRAM_* channel is sufficient.
        self._scheduler.add_job(
            self._run_ops_watch_async,
            CronTrigger(minute="*/5", timezone="UTC"),
            id="ops_watch",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )

        # Shadow forecasts: after the 17:40 cache refresh, so the newest bar
        # is the session's close. Always registered; the job itself returns
        # at once unless FORECAST_SHADOW_ENABLED is set.
        self._scheduler.add_job(
            self._llm_gated("forecast_shadow"),
            CronTrigger(day_of_week="mon-fri", hour=18, minute=15, timezone="America/New_York"),
            id="forecast_shadow",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )

        # Scorecard grading is local learning-state maintenance and should
        # not stop just because the interactive chat is unavailable.  It
        # starts 65 minutes after the cache refresh, after the two-hour
        # post-close data-settlement window in both DST seasons.
        self._scheduler.add_job(
            self._run_memory_grader_async,
            CronTrigger(hour=18, minute=45, timezone="America/New_York"),
            id="memory_grader",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )

        # The Historian owns persistent learning state, rather than the
        # interactive Telegram chat.  Preserve its existing explicit agent
        # and API-key gate, but do not make a missing primary chat disable a
        # working OPS-only deployment.
        if os.getenv("AGENTS_ENABLED", "false").lower() in ("true", "1", "yes") and (
            os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")
        ):
            self._scheduler.add_job(
                self._llm_gated("historian"),
                _historian_trigger(),
                id="historian",
                replace_existing=True,
                max_instances=1,
                coalesce=True,
            )

        # The free watchers of an on-request desk (2027-01-01). None calls a
        # model or touches an order; each tells the operator when a cycle may
        # be worth running. They need only Yahoo, Google News and Polymarket.
        from trading.runtime import conviction_scan as _scan

        for job_id, run, trigger in (
            ("holdings_news", self._run_holdings_news_async, CronTrigger(minute=20)),
            ("event_odds", self._run_event_odds_async, CronTrigger(minute="10,40")),
            (
                "market_signal",
                self._run_market_signal_async,
                CronTrigger(day_of_week="mon-fri", hour=16, minute=45, timezone="America/New_York"),
            ),
            (
                "conviction_scan",
                self._run_conviction_scan_async,
                CronTrigger(
                    day_of_week="mon-fri",
                    hour=_scan.SCHEDULE_HOUR,
                    minute=_scan.SCHEDULE_MINUTE,
                    timezone=_scan.SCHEDULE_TIMEZONE,
                ),
            ),
            ("operator_requests", self._check_operator_flags, IntervalTrigger(seconds=30)),
        ):
            self._scheduler.add_job(
                run, trigger, id=job_id, replace_existing=True, max_instances=1, coalesce=True
            )

        # Market watch follows the cache by 70 minutes. The local constants
        # also drive restart catch-up, preventing DST drift between paths.
        self._scheduler.add_job(
            self._run_market_watch_async,
            CronTrigger(
                day_of_week="mon-fri",
                hour=SCHEDULE_HOUR,
                minute=SCHEDULE_MINUTE,
                timezone=SCHEDULE_TIMEZONE,
            ),
            id="market_watch",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
        # Crowded-dump watch: PAPER ONLY (runtime/crowd_watch.py). Local cache,
        # no LLM, no orders; after the cache refresh and market watch.
        from trading.runtime import crowd_watch as _cw_mod

        self._scheduler.add_job(
            self._run_crowd_watch_async,
            CronTrigger(
                day_of_week="mon-fri",
                hour=_cw_mod.SCHEDULE_HOUR,
                minute=_cw_mod.SCHEDULE_MINUTE,
                timezone=_cw_mod.SCHEDULE_TIMEZONE,
            ),
            id="crowd_watch",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )

    # -------------------------------------------------- scheduler

    def preflight_unheld(self, *, require_reachable: bool = False) -> bool:
        """Refuse to arm live while positions sit unprotected.

        Only on the live path, and only once at startup — a paper runner
        trading a simulated book has nothing personal to protect, and a
        mid-session check would block a restart during market hours.

        Returns ``False`` only when a strict bootstrap could not verify the
        account's positions.  An actual unheld position still writes the
        existing halt and returns ``True``: the process remains observable
        and no risk path can submit an order while halted.
        """
        from trading.runtime.broker_ready import check_unheld_positions, format_unheld_alert

        result = check_unheld_positions(
            self.cycle.broker,
            state_dir=settings.state_dir,
            require_reachable=require_reachable,
        )
        if require_reachable and not result.get("reachable", False):
            logger.bind(component="preflight").warning(
                "live bootstrap waiting for a verified broker position read: "
                + str(result.get("reason", "unknown failure"))
            )
            return False
        if result["ok"]:
            return True
        # ALERT AND HALT — do not raise.
        #
        # This raised until 2026-08-11, and raising inside a service with
        # `restart: unless-stopped` is what turns "we noticed something"
        # into an outage: the container exits, docker restarts it, the
        # check fails identically, and the operator gets one CRITICAL
        # message per attempt. It happened three times in one afternoon —
        # after the first cycle bought the PM basket, and again the moment
        # the operator deliberately /unhold'ed a position.
        #
        # Worse than the noise: a refusal to start takes down the guards
        # protecting every OTHER position, so one unprotected name
        # disarmed the whole book.
        #
        # Halting achieves what the raise was reaching for — nothing can
        # trade, including guard exits, which route through the same
        # halt-aware command pipeline — while the runner stays up,
        # observable, and able to receive the /hold or /resume that
        # clears it.
        unheld = ", ".join(result["unheld"])
        if self._announce_unheld(set(result["unheld"])):
            try:
                self.alerts.critical(format_unheld_alert(result))
            except Exception:
                logger.bind(component="preflight").exception("unheld alert failed to send")

        from trading.risk.halt_file import set_halted

        set_halted(
            settings.state_dir,
            halted=True,
            reason=f"unprotected positions: {unheld}",
        )
        logger.bind(component="preflight").warning(
            f"starting HALTED — unprotected positions: {unheld}. "
            "/hold them or `trading preflight ack`, then /resume."
        )
        return True

    #: Remembers the last set we alerted about, so a restart with the same
    #: unprotected names is silent. A CHANGED set re-alerts: a new
    #: unprotected position is new information.
    UNHELD_ALERT_FILE = "unheld_alerted.json"

    def _announce_unheld(self, unheld: set[str]) -> bool:
        """True when this exact set has not already been announced.

        Squelching on the symbol set rather than on time: the operator
        should hear immediately about a position that appeared, and never
        twice about one they have already been told about and chosen to
        leave alone.
        """
        import json

        path = settings.state_dir / self.UNHELD_ALERT_FILE
        try:
            seen = set(json.loads(path.read_text()).get("symbols", []))
        except Exception:
            seen = set()
        if seen == unheld:
            return False
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"symbols": sorted(unheld)}))
        except Exception:
            logger.bind(component="preflight").exception("could not record the unheld alert")
        return True

    BROKER_BOOTSTRAP_RETRY_SECONDS: float = 60.0

    def _write_bootstrap_heartbeat(self, detail: str) -> None:
        """Mark the process alive while authenticated broker bootstrap waits.

        Docker's heartbeat healthcheck should distinguish a live process
        waiting for 2FA from a dead process.  The separate liveness artifact
        remains red, and the watchdog reports it; this heartbeat never claims
        that the broker itself is usable.
        """
        import json
        import tempfile

        path = settings.state_dir / "heartbeat.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ts": datetime.now(tz=timezone.utc).isoformat(),
            "source": "broker_bootstrap",
            "status": "broker_unavailable",
            "detail": detail[:240],
        }
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(payload, f)
            os.replace(tmp, path)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    async def _report_live_bootstrap_failure(
        self,
        detail: str,
        *,
        probe: str,
        already_recorded: bool = False,
    ) -> None:
        """Persist and alert a no-orders bootstrap failure, then back off."""
        if not already_recorded:
            try:
                from trading.runtime.broker_liveness import record_broker_liveness_failure

                await asyncio.to_thread(
                    record_broker_liveness_failure,
                    settings.state_dir,
                    detail,
                    probe=probe,
                )
            except Exception:
                logger.bind(component="broker_liveness").exception(
                    "could not record live bootstrap failure"
                )
        try:
            await asyncio.to_thread(self._write_bootstrap_heartbeat, detail)
        except Exception:
            logger.bind(component="runner").exception("could not write bootstrap heartbeat")
        try:
            from trading.runtime.ops_watch import run_ops_watch

            await asyncio.to_thread(
                run_ops_watch,
                settings.state_dir,
                log_dir=settings.log_dir,
            )
        except Exception:
            logger.bind(component="ops_watch").exception("bootstrap ops-watch pass failed")
        logger.bind(component="runner").warning(
            f"live broker bootstrap waiting ({probe}): {detail[:240]}"
        )
        await asyncio.sleep(self.BROKER_BOOTSTRAP_RETRY_SECONDS)

    async def _bootstrap_live_broker(self) -> None:
        """Connect, prove authentication, and verify positions before jobs exist.

        A lost IBKR login must not merely look like a stale account cache.
        Until all three checks succeed, this loop does not construct or start
        APScheduler: no cycle, flag consumer, queued command, guard, or
        recovery path can submit an order.  It deliberately relies on the
        IBKR adapter's non-recovering liveness and strict-position seams, so
        this observer never invokes automatic gateway restarts; deliberate
        bounded connection retries remain visible through the liveness file.
        """
        from trading.runtime.broker_liveness import record_broker_liveness

        while True:
            try:
                await asyncio.to_thread(self.broker.connect)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._report_live_bootstrap_failure(
                    f"{type(exc).__name__}: {exc}", probe="connect"
                )
                continue

            try:
                observation = await asyncio.to_thread(
                    record_broker_liveness, self.broker, settings.state_dir
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._report_live_bootstrap_failure(
                    f"{type(exc).__name__}: {exc}", probe="reqCurrentTime"
                )
                continue
            if not isinstance(observation, dict) or observation.get("ready") is not True:
                detail = (
                    str(observation.get("detail", "authenticated liveness probe unavailable"))
                    if isinstance(observation, dict)
                    else "authenticated liveness probe unsupported"
                )
                probe = (
                    str(observation.get("probe", "reqCurrentTime"))
                    if observation
                    else "reqCurrentTime"
                )
                await self._report_live_bootstrap_failure(
                    detail,
                    probe=probe,
                    already_recorded=isinstance(observation, dict),
                )
                continue

            if self.preflight_unheld(require_reachable=True):
                return
            await self._report_live_bootstrap_failure(
                "position inventory unavailable after an authenticated liveness probe",
                probe="positions",
            )

    async def run_forever(self) -> None:
        """Start APScheduler and block until SIGINT / SIGTERM."""
        if settings.is_live_armed():
            await self._bootstrap_live_broker()

        from apscheduler.schedulers.asyncio import AsyncIOScheduler
        from apscheduler.triggers.cron import CronTrigger
        from apscheduler.triggers.interval import IntervalTrigger

        self._scheduler = AsyncIOScheduler(timezone=self.config.schedule_tz)
        # CYCLE_EVERY_WEEKS gates the cron (runner/cadence.py); weekly is
        # the unchanged default. Manual /cycle runs bypass the schedule.
        trigger = self._cadence_gate(
            CronTrigger.from_crontab(
                self.config.schedule_cron,
                timezone=self.config.schedule_tz,
            )
        )
        # Every scheduled Claude-API job asks first (runtime/llm_gate.py); the
        # scheduler fires the request, the operator's tap fires the job.
        self._scheduler.add_job(
            self._llm_gated("cycle"), trigger, id="cycle", replace_existing=True
        )
        self._scheduler.add_job(
            self._process_llm_approvals,
            IntervalTrigger(seconds=15),
            id="llm_approvals",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
        dst_warning = _cycle_dst_warning(self.config.schedule_cron, self.config.schedule_tz)
        if dst_warning:
            logger.bind(component="runner").warning(dst_warning)
            with contextlib.suppress(Exception):
                self.alerts.warning(f"🕰 {dst_warning}")

        # Off-cycle trigger watcher: polls state/trigger_now.flag every 30s
        # and fires a cycle when the operator (via /mode confirm or
        # `trading mode set X --now`) drops the flag.

        self._scheduler.add_job(
            self._check_trigger_flag,
            IntervalTrigger(seconds=30),
            id="trigger_watcher",
            replace_existing=True,
        )

        # Manual-command watcher. The Telegram bot writes JSON commands
        # (BUY / SELL / FLATTEN / FX_CONVERT / CANCEL_ORDER / ...) into
        # state/commands/pending/. This watcher executes them via the
        # broker on a single thread so they never race the cycle.
        self._scheduler.add_job(
            self._process_pending_commands,
            IntervalTrigger(seconds=5),
            id="command_processor",
            replace_existing=True,
            max_instances=1,
        )

        # Watchdog: hourly liveness + cycle-outcome checks (missed cycle,
        # stuck desk, no trades). Alerts are deduplicated per incident in
        # cycle_watch.json, so hourly is cheap. Does NOT halt.
        self._scheduler.add_job(
            self._watchdog,
            IntervalTrigger(hours=1),
            id="watchdog",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )

        # External dead-man's switch. Silence is the alarm, raised by the
        # external monitor, so this is the one alert that survives the VPS.
        if settings.healthcheck_ping_url:
            from trading.runtime.deadman import PING_INTERVAL_MINUTES

            self._scheduler.add_job(
                self._deadman_ping_async,
                IntervalTrigger(minutes=PING_INTERVAL_MINUTES),
                id="deadman_ping",
                replace_existing=True,
                max_instances=1,
                coalesce=True,
            )

        # Live snapshot refresh: every 60s, pull a fresh broker account
        # snapshot and persist it. Without this the Telegram /balances and
        # /positions commands read stale data — only as fresh as the last
        # successful cycle, which can be many hours ago between Friday
        # rebalances. ib-async's wrapper keeps account/position dicts
        # push-updated server-side, so get_account is a cache read and
        # cheap to repeat at 1Hz. max_instances=1 + coalesce skips ticks
        # while a previous refresh is still in flight (e.g. during a
        # broker reconnect).
        self._scheduler.add_job(
            self._refresh_account_snapshot,
            IntervalTrigger(seconds=60),
            id="snapshot_refresh",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )

        # Free positioning polling is independent of Telegram configuration.
        self._scheduler.add_job(
            self._run_positioning_async,
            CronTrigger(
                day_of_week="mon-fri", hour=15, minute="31,46", timezone="America/New_York"
            ),
            id="positioning_monitor",
            replace_existing=True,
            max_instances=1,
        )

        # Advisory risk monitor: hourly poll of SPY+VIX, push a Telegram
        # alert on new triggers. NEVER auto-applies a mode change — only
        # informs the operator. Disabled if Telegram isn't configured.
        if settings.telegram_bot_token and settings.telegram_chat_id:
            self._scheduler.add_job(
                self._run_advisor_async,
                IntervalTrigger(hours=1),
                id="risk_advisor",
                replace_existing=True,
            )
            # HMM regime advisor: once daily after the cache is refreshed.
            # Slow signal — daily granularity is enough. Complements the
            # hourly SMA/VIX advisor without spamming.
            self._scheduler.add_job(
                self._run_hmm_advisor_async,
                CronTrigger(hour=18, minute=15, timezone="America/New_York"),
                id="hmm_advisor",
                replace_existing=True,
            )
            # Options-structure monitor: twice per US session (post-open,
            # pre-close). Watches SPY's IV level/skew/term slope and
            # put-call OI for stress signatures the spot-only advisors
            # can't see. Advisory only — debounced like the others.
            self._scheduler.add_job(
                self._run_options_monitor_async,
                CronTrigger(
                    day_of_week="mon-fri", hour="11,15", minute=45, timezone="America/New_York"
                ),
                id="options_monitor",
                replace_existing=True,
            )
            # Agent committee: once per scheduled cycle, two hours before it
            # (15:00 cycle -> 13:00 New York), on cycle weeks only — see
            # _committee_trigger. Advisory only; requires AGENTS_ENABLED=true
            # + an LLM API key in .env.
            import os as _os

            if _os.getenv("AGENTS_ENABLED", "false").lower() in ("true", "1", "yes") and (
                _os.getenv("ANTHROPIC_API_KEY") or _os.getenv("OPENAI_API_KEY")
            ):
                self._scheduler.add_job(
                    self._llm_gated("agent_committee"),
                    self._cadence_gate(
                        _committee_trigger(self.config.schedule_cron, self.config.schedule_tz)
                    ),
                    id="agent_committee",
                    replace_existing=True,
                )
                # Economy watch: slow FRED series (CPI, claims, HY OAS...).
                # Weekdays 11:00 UTC — well before the committee.
                self._scheduler.add_job(
                    self._run_econ_watch_async,
                    CronTrigger(day_of_week="mon-fri", hour=11, minute=0, timezone="UTC"),
                    id="econ_watch",
                    replace_existing=True,
                )
                # News watch: feeds the daily scout dashboard. 09:40 New
                # York weekdays — fresh headlines + sector momentum. The on-demand
                # /committee path refreshes this again before it debates.
                # Pure RSS/yfinance; failures degrade, not break.
                self._scheduler.add_job(
                    self._run_news_watch_async,
                    CronTrigger(
                        day_of_week="mon-fri", hour=9, minute=40, timezone="America/New_York"
                    ),
                    id="news_watch",
                    replace_existing=True,
                )
                # On-demand convening via /committee (flag file, 30s poll).
                self._scheduler.add_job(
                    self._check_committee_flag,
                    IntervalTrigger(seconds=30),
                    id="committee_trigger",
                    replace_existing=True,
                    max_instances=1,
                )
                # Agent PM: the committee's trading arm.
                #
                # Ran Mondays 14:30 UTC while it was simulation-only, when
                # nothing depended on WHEN it decided. With the execution
                # bridge (AGENT_PM_SLEEVE_PCT > 0) that stops being true:
                # a Monday decision executed by Friday's cycle is a
                # four-day-old view applied to a tape that has moved, and
                # the bridge's freshness guard would refuse it every single
                # week. A bridge that declines every week is worse than no
                # bridge — it looks like a PM that keeps choosing to hold.
                #
                # So derive the PM run from the cycle's own cron, exactly
                # as the broker-readiness check does, and put it 45 minutes
                # ahead: long enough for the committee round trip, short
                # enough to stay inside the 6h freshness window. Change
                # CRON and both move together.
                #
                # Falls back to the Monday slot when the cron shape cannot
                # be offset (crosses midnight, or is not a simple daily
                # time) — simulation keeps running; the bridge will refuse
                # on freshness and say so, which is the safe direction.
                # Gated with the cycle: on a two-week cadence the PM (and so
                # the simulation) decides on cycle Fridays only, plus every
                # manual /cycle (see _check_trigger_flag).
                _pm_trigger = self._cadence_gate(
                    _precycle_trigger(
                        self.config.schedule_cron,
                        self.config.schedule_tz,
                        lead_minutes=settings.pm_pre_cycle_lead_minutes,
                    )
                    or CronTrigger(day_of_week="mon", hour=14, minute=30, timezone="UTC")
                )
                self._scheduler.add_job(
                    self._llm_gated("agent_pm"),
                    _pm_trigger,
                    id="agent_pm",
                    replace_existing=True,
                )
                self._scheduler.add_job(
                    self._check_agent_pm_flag,
                    IntervalTrigger(seconds=30),
                    id="agent_pm_trigger",
                    replace_existing=True,
                    max_instances=1,
                )
                # Daily PM mark-to-market: weekdays 17:15 New York, after
                # the US close. No LLM — one price fetch so the simulated
                # sleeve has a daily equity curve and SPY benchmark.
                self._scheduler.add_job(
                    self._mark_agent_pm_async,
                    CronTrigger(
                        day_of_week="mon-fri", hour=17, minute=15, timezone="America/New_York"
                    ),
                    id="agent_pm_mark",
                    replace_existing=True,
                )
                # Sentinel: intraday tripwires every 15 min during US RTH,
                # New York wall time in both DST seasons. Mechanical checks
                # are free; the LLM runs only when a wire trips.
                # INFORMATION ONLY — it alerts, it never convenes the committee.
                self._scheduler.add_job(
                    self._run_sentinel_async,
                    _nyse_rth_every_15(0),
                    id="sentinel",
                    replace_existing=True,
                    max_instances=1,
                )
                # Event watch: macro/geopolitical news triage -> Telegram.
                # Every 30 min, 24/7 (wars don't wait for the open). Fetch +
                # keyword screen are free; ONE LLM call only when something
                # cleared the screen. INFORMATION ONLY — never the order path.
                self._scheduler.add_job(
                    self._run_event_watch_async,
                    CronTrigger.from_crontab(
                        _os.getenv("EVENT_WATCH_CRON", "*/30 * * * *"), timezone="UTC"
                    ),
                    id="event_watch",
                    replace_existing=True,
                    max_instances=1,
                    coalesce=True,
                )
                self._scheduler.add_job(
                    self._check_event_watch_flag,
                    IntervalTrigger(seconds=30),
                    id="event_watch_trigger",
                    replace_existing=True,
                    max_instances=1,
                )
                # Late-day de-risk: ONE check ~50 min before the close (default
                # 15:10 ET). If a holding is down >= SENTINEL_DERISK_DROP_PCT on
                # the day by then, convene the committee once. The noisy open is
                # excluded by design; nothing fires after the close. NYSE tz.
                self._scheduler.add_job(
                    self._run_lateday_derisk_async,
                    CronTrigger.from_crontab(
                        _os.getenv("SENTINEL_DERISK_CRON", "10 15 * * MON-FRI"),
                        timezone="America/New_York",
                    ),
                    id="committee_lateday",
                    replace_existing=True,
                    max_instances=1,
                )
            # Daily P&L note: just after the US close, in the same NYSE
            # wall-clock time across DST. One read of
            # runner.db + one Telegram message — negligible load.
            self._scheduler.add_job(
                self._run_daily_summary_async,
                CronTrigger(day_of_week="mon-fri", hour=16, minute=10, timezone="America/New_York"),
                id="daily_summary",
                replace_existing=True,
            )
            # Macro financial-conditions monitor: weekdays 09:30 New York
            # (the open, after Europe has priced overnight macro).
            # Rates/dollar/energy/BTC z-score dial from the 2018-2026
            # lead-lag study (docs/research_macro_leadlag.md). Advisory.
            self._scheduler.add_job(
                self._run_macro_monitor_async,
                CronTrigger(day_of_week="mon-fri", hour=9, minute=30, timezone="America/New_York"),
                id="macro_monitor",
                replace_existing=True,
            )
            # One market-risk note a weekday, after the close and the daily
            # P&L (16:10), from the four monitors' state files. The monitors
            # themselves no longer message (runtime/market_note.py).
            self._scheduler.add_job(
                self._run_market_note_async,
                CronTrigger(day_of_week="mon-fri", hour=16, minute=20, timezone="America/New_York"),
                id="market_note",
                replace_existing=True,
                max_instances=1,
                coalesce=True,
            )
            # Style-rotation advisor: weekly, Sunday 12:00 UTC. Ranks the
            # registered strategies and proposes switching STRATEGY in .env
            # when the leader changes. Only scheduled while the mechanical
            # strategy actually trades (2026-09-26): at STRATEGY_SLEEVE_PCT=0
            # it proposed re-deploying a book that places no orders.
            if float(getattr(settings, "strategy_sleeve_pct", 1.0) or 0.0) > 0:
                self._scheduler.add_job(
                    self._run_style_advisor_async,
                    CronTrigger(day_of_week="sun", hour=12, minute=0, timezone="UTC"),
                    id="style_advisor",
                    replace_existing=True,
                )

        self._register_core_background_jobs()

        self._scheduler.start()
        try:
            # Do not spend the five-minute NYSE-open baseline window waiting
            # for APScheduler's first 60-second interval tick after a
            # restart.  This is read-only broker observation plus local state
            # persistence; no cycle or order path is started here.
            await self._refresh_account_snapshot()
            # Reconcile BEFORE the banner so a clean result is one line of
            # it, not a second message; drift still alerts on its own.
            recon_note: str | None = None
            try:
                recon_note = await asyncio.to_thread(self._reconcile_startup, quiet_ok=True)
            except Exception:
                logger.bind(component="runner").exception("startup reconciliation failed")
            self.alerts.info(self._format_runner_started_message(recon_note=recon_note))
            logger.bind(component="runner").info(
                f"scheduler started — next run: {self._scheduler.get_job('cycle').next_run_time}"
            )
            # Inventory every registered job. Several are conditional on env
            # flags or on parsing the cron, and until now the only way to know
            # whether one had actually armed was to wait and see whether it
            # ever fired. One line at startup answers it instead.
            for _job in sorted(self._scheduler.get_jobs(), key=lambda j: j.id):
                logger.bind(component="runner").info(
                    f"  job {_job.id:<18} next={_job.next_run_time}"
                )

            # APScheduler does not replay missed cron slots on restart.  The
            # market-watch collector is safe to replay (same-day writes replace
            # rather than append), so a restart after its post-close slot should
            # repair the dashboard's missing reading immediately.
            self._start_startup_market_watch_catchup()
            self._start_first_readings()

            # Startup reconciliation ran before the banner (above). Today
            # (May 2026) we shipped a bug where broker.get_account silently
            # returned a zero-position snapshot on IBKR timeout, and three
            # cycles stacked to 3x target. The cycle itself now fails-closed
            # on that path, but a sibling failure mode is: container restarts
            # mid-cycle, local order_store is empty, broker still holds
            # positions, next cycle thinks book is flat and re-buys. We can't
            # *fix* that automatically, but we CAN make the drift loud at
            # startup so the operator intervenes.

            # Park until cancelled.
            stop_event = asyncio.Event()
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                with contextlib.suppress(NotImplementedError):  # Windows / restricted env
                    loop.add_signal_handler(sig, stop_event.set)
            await stop_event.wait()
        finally:
            await self._shutdown()

    # Hard upper bound on cycle duration. If the cycle is still running
    # past this, we abort and notify the operator. Generous enough for
    # a cold data refresh + ~10 IBKR API calls; tight enough that the
    # operator hears about a wedged gateway within minutes, not hours.
    #: Kept as the *work* budget only. The live figure is derived per
    #: cycle by ``trading.runner.timeouts`` so the operator's approval
    #: window is added rather than eaten — see that module for the
    #: 2026-08-20 production failure this prevents.
    CYCLE_TIMEOUT_SECONDS: float = 300.0  # 5 minutes of machine work

    # Minimum gap between consecutive cycle starts (audit fix #11). With
    # both a cron schedule AND an off-cycle trigger watcher polling every
    # 30s, in pathological cases a cron firing could overlap with an
    # operator-triggered cycle. The risk manager re-evaluates the same
    # signal in both, producing duplicate orders. This cooldown refuses
    # the second cycle, logs, and leaves the first to complete.
    CYCLE_COOLDOWN_SECONDS: float = 10.0

    def _load_error_counter(self) -> int:
        """Read the persisted consecutive-error count, default to 0 on any
        failure. Persistence keeps the auto-halt threshold honest across
        container restarts (audit fix #8)."""
        try:
            if self._error_counter_path.exists():
                import json as _json

                return int(_json.loads(self._error_counter_path.read_text()).get("count", 0))
        except Exception:
            logger.bind(component="runner").exception(
                "consecutive_errors.json unreadable; defaulting to 0"
            )
        return 0

    def _save_error_counter(self) -> None:
        """Atomically persist the counter. Best-effort: a failed write
        logs but doesn't crash the runner (the cycle already errored
        once, we don't want to compound)."""
        try:
            import json as _json
            import os as _os
            import tempfile as _tmp

            self._error_counter_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = _tmp.mkstemp(
                dir=self._error_counter_path.parent,
                prefix=f"{self._error_counter_path.name}.",
            )
            with _os.fdopen(fd, "w") as f:
                _json.dump({"count": self._consecutive_errors}, f)
            _os.replace(tmp, self._error_counter_path)
        except Exception:
            logger.bind(component="runner").exception("failed to persist error counter")

    def _reconcile_startup(self, *, quiet_ok: bool = False) -> str | None:
        """At startup, compare the broker's positions to the last persisted
        snapshot. If they differ, alert the operator loudly — they may need
        to manually flatten or sell down before the next cycle.

        Why this matters: the cycle uses broker.get_account() each cycle,
        but if the operator just restarted the container right after a
        partial-fill run, the local snapshot might be stale and the
        broker could be holding positions that were never persisted. We
        don't auto-rebalance because the safe action depends on intent
        — *operator must decide*.
        """
        try:
            broker_positions = self.broker.get_positions()
        except Exception as e:
            logger.bind(component="runner").warning(
                f"startup reconciliation: broker.get_positions failed ({e!r}); skipping drift check"
            )
            return "positions could not be checked at startup"

        snap = None
        with contextlib.suppress(Exception):
            snap = self.cycle.runner_store.latest_snapshot()
        snap_positions = list(snap.positions.values()) if snap else []

        # Build a key -> quantity mapping for both sides.
        broker_map = {p.instrument.key: float(p.quantity) for p in broker_positions}
        snap_map = {p.instrument.key: float(p.quantity) for p in snap_positions}

        drifted: list[str] = []
        all_keys = set(broker_map) | set(snap_map)
        for k in all_keys:
            b = broker_map.get(k, 0.0)
            s = snap_map.get(k, 0.0)
            if abs(b - s) < 1e-6:
                continue
            sym = k.split(":", 1)[1] if ":" in k else k
            drifted.append(f"{sym}: broker={b:g}, snapshot={s:g}")

        if not drifted:
            note = f"{len(broker_positions)} position(s) match the last snapshot"
            if not quiet_ok:
                self.alerts.info(
                    f"✅ startup reconciliation: broker matches last snapshot ({note})"
                )
            return note

        snap_age = "(no prior snapshot)"
        if snap is not None:
            # Both sides in UTC. `datetime.now()` is naive LOCAL time, so
            # stripping the tz off a UTC snapshot compared wall clocks in
            # two zones — on a CEST machine this reported the snapshot as
            # two hours off, in the one alert that asks a human to decide
            # whether the broker and our state have diverged.
            age = (datetime.now(tz=timezone.utc) - snap.ts).total_seconds()
            snap_age = f"(snapshot is {age / 60:.0f} min old)"
        body = "\n".join(f"  • {line}" for line in drifted)
        self.alerts.critical(
            "⚠️ startup reconciliation: BROKER POSITIONS DIFFER FROM SNAPSHOT "
            f"{snap_age}\n{body}\n"
            "→ review with /positions and either /flatten or accept the broker state."
        )
        logger.bind(component="runner").warning(
            f"startup drift: {len(drifted)} symbol(s) — {drifted}"
        )
        return None

    def _format_runner_started_message(self, *, recon_note: str | None = None) -> str:
        """The startup card: who trades, when, and under what gate.

        Rewritten 2026-09-26. The old banner led with "Top-8 momentum
        (lookback 126d, skip 21d, rebalance every 5 bars)" — a book that has
        placed no orders since the PM sleeve went to 100% — and said the
        next cycle twice. What an operator needs at a restart is: is it
        live, whose targets trade, does it wait for me, when is the next
        cycle, and does the broker agree with our records.
        """
        cfg = self.config
        from zoneinfo import ZoneInfo

        next_run = None
        with contextlib.suppress(Exception):
            next_run = self._scheduler.get_job("cycle").next_run_time
        from trading.runner.cadence import cadence_from

        every, _anchor = cadence_from(settings)

        env = str(getattr(settings, "trading_env", "") or "").lower()
        armed = False
        with contextlib.suppress(Exception):
            armed = bool(settings.is_live_armed())
        if env == "live":
            head = "🟢 *Desk online* — LIVE" + (" · armed" if armed else " · NOT armed")
        else:
            head = f"🔵 *Desk online* — {env.upper() or 'PAPER'}"

        pm = float(getattr(settings, "agent_pm_sleeve_pct", 0.0) or 0.0)
        strat = float(getattr(settings, "strategy_sleeve_pct", 1.0 - pm) or 0.0)
        mech = "; ".join(
            _humanize_strategy(slug, (cfg.strategy_params or {}).get(slug, {}))
            for slug in cfg.strategies
        )
        if pm > 0 and strat <= 0:
            book = f"Agent PM · {pm:.0%} of the desk"
        elif pm > 0:
            book = f"Agent PM {pm:.0%} · {mech or 'strategy'} {strat:.0%}"
        else:
            book = mech or "(no strategy)"
        lines = [head, f"*Book* · {book}"]
        from trading.agents.conviction import enabled as conviction_style

        if conviction_style():
            from trading.agents import market_plan

            plan = market_plan.current(settings.state_dir)
            lines.append(
                "*Style* · a few great companies, held through the swings: solid winners, "
                "rebounds and big demand"
            )
            lines.append(
                "*Market* · the reading comes in a few minutes, see `/risk`"
                if plan.phase == "unknown"
                else f"*Market* · {plan.title}. {plan.do.format(fund=market_plan.fund_name())}"
            )
            if warning := market_plan.setting_warning():
                lines.append(f"*Waiting money* · {warning}")
        elif pm > 0:
            lines.append(
                f"*Candidates* · momentum ranking of the {cfg.universe.upper()} "
                "(top 30, informs the PM)"
            )
        if bool(getattr(settings, "require_cycle_approval", False)):
            lines.append("*Approval* · every basket waits for your /approve")
        if next_run is not None:
            local = next_run.astimezone(ZoneInfo(cfg.schedule_tz))
            where = "New York" if cfg.schedule_tz == "America/New_York" else cfg.schedule_tz
            cadence = f", every {every} weeks" if every > 1 else ", weekly"
            lines.append(
                f"*Next cycle* · {local:%a %d %b, %H:%M} {where}{cadence} — or /cycle any time"
            )
        elif every == 0:
            lines.append("*Cycles* · only when you ask: /cycle. Nothing is scheduled")
        if recon_note:
            lines.append(f"*Broker* · {recon_note}")
        halted = False
        with contextlib.suppress(Exception):
            rm = self.cycle.risk_manager
            rm._reload_halt_state()
            halted = bool(rm.is_halted())
        if halted:
            lines.append("⏸ *Halted* — nothing new trades until /resume")
        if cfg.vol_target is not None:
            lines.append(
                f"*Vol target* · {cfg.vol_target:.0%} annualized "
                f"(max leverage {cfg.max_leverage:g}x)"
            )
        return "\n".join(lines)

    def _cadence_gate(self, trigger: Any) -> Any:
        """Wrap a cycle-derived trigger in CYCLE_EVERY_WEEKS (weekly: unchanged)."""
        from trading.runner.cadence import cadence_from, gate

        every, anchor = cadence_from(settings)
        return gate(trigger, every_weeks=every, anchor=anchor, tz=self.config.schedule_tz)

    async def _run_cycle_async(self, *, review_only: bool = False) -> None:
        """Keep a concurrent PM refresh from withdrawing a planning decision.

        October 14: /pm run started while /cycle was loading prices and
        replaced its usable decision with "in progress". Serialize the PM
        lifecycle and planning, including approval, with the same lock.
        """
        lock = getattr(self, "_agent_pm_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._agent_pm_lock = lock
        async with lock:
            await self._run_cycle_serialized(review_only=review_only)

    async def _run_cycle_serialized(self, *, review_only: bool = False) -> None:
        """Run one trading cycle with a hard timeout + Telegram-friendly
        error reporting.

        APScheduler executes coroutine jobs natively; we run the synchronous
        cycle in a worker thread so the event loop stays responsive (the
        trigger watcher, the HMM advisor, etc. continue to fire).

        ``review_only`` follows the same read/sizing path but calls the
        Cycle's non-executable review method. It never submits orders or
        creates an approval window; the flag is used when the bot sees an
        active halt.

        If the cycle exceeds ``CYCLE_TIMEOUT_SECONDS`` — almost always
        because the IBKR gateway has a dead broker session and an API call
        is wedged — we abort with a clear error message and Telegram alert.
        The worker thread continues running in the background; it'll wind
        down on its own when its ib-async call eventually times out
        internally. Crucially the runner is unblocked and ready for the
        next scheduled cycle.
        """
        # Cycle cooldown gate. Audit fix #11: refuse a cycle started within
        # CYCLE_COOLDOWN_SECONDS of the previous one — protects against
        # cron + off-cycle trigger near-simultaneous fires.
        now = datetime.now()
        if self._last_cycle_start_ts is not None:
            gap = (now - self._last_cycle_start_ts).total_seconds()
            if gap < self.CYCLE_COOLDOWN_SECONDS:
                logger.bind(component="runner").warning(
                    f"cycle suppressed by cooldown ({gap:.1f}s < "
                    f"{self.CYCLE_COOLDOWN_SECONDS:.0f}s since last start)"
                )
                return
        self._last_cycle_start_ts = now

        # Re-read the consecutive-error counter from disk. The Telegram bot's
        # /resume writes a fresh zero into consecutive_errors.json — without
        # this reload, the runner's in-memory counter stays at its old high
        # value and the next single failure re-triggers auto-halt.
        disk_count = self._load_error_counter()
        if disk_count != self._consecutive_errors:
            self._consecutive_errors = disk_count

        try:
            from trading.runner.timeouts import from_settings as _cycle_budget

            timeout_s, _ = _cycle_budget(settings)
            cycle_fn = self.cycle.run_review if review_only else self.cycle.run_cycle
            report = await asyncio.wait_for(
                asyncio.to_thread(cycle_fn),
                timeout=timeout_s,
            )
        except asyncio.TimeoutError:
            self._consecutive_errors += 1
            self._save_error_counter()
            # Name the two possibilities honestly. This message blamed the
            # gateway unconditionally, and on 2026-08-20 said so about a
            # gateway that was fine — the cycle had been waiting for an
            # approval the operator was still reading.
            waiting = (settings.state_dir / self.cycle.APPROVAL_PENDING_FILE).exists()
            cause = (
                "an approval was still pending — it outlived the whole cycle budget"
                if waiting
                else "likely a wedged IBKR Gateway"
            )
            msg = (
                f"⏱️ cycle aborted after {timeout_s:.0f}s "
                f"(error #{self._consecutive_errors}/{self.AUTO_HALT_AFTER}) — {cause}."
            )
            logger.bind(component="runner").error(msg)
            self.alerts.critical(msg)
            self._maybe_auto_halt("cycle timeout")
            return
        except Exception as e:
            self._consecutive_errors += 1
            self._save_error_counter()
            msg = (
                f"❌ cycle crashed: {type(e).__name__}: {e} "
                f"(error #{self._consecutive_errors}/{self.AUTO_HALT_AFTER})"
            )
            logger.bind(component="runner").exception("cycle crashed")
            self.alerts.critical(msg)
            self._maybe_auto_halt(f"cycle crash: {type(e).__name__}")
            return

        if report.status == "error":
            self._consecutive_errors += 1
            self._save_error_counter()
            err = (report.error or "unknown error").strip()
            # Not re-sent: the cycle already alerted where the error arose.
            # The counter surfaces through the AUTO-HALT message if it trips.
            logger.bind(component="runner").error(
                f"cycle error ({self._consecutive_errors}/{self.AUTO_HALT_AFTER}): {err}"
            )
            self._maybe_auto_halt(f"cycle error: {err[:100]}")
        elif report.status == "halted":
            # The cycle has already sent the specific HALTED message.
            logger.bind(component="runner").warning("cycle halted by risk manager")
        elif report.status == "halted_review":
            # The cycle itself has emitted the complete review card.  Do not
            # append the old generic warning or call this a recovery: the
            # account is intentionally still halted and no order was sent.
            logger.bind(component="runner").info("halted live-account review completed")
        else:
            # Success — reset the consecutive error counter (and persisted file).
            if self._consecutive_errors > 0:
                self.alerts.info(f"✅ cycle recovered (after {self._consecutive_errors} errors)")
            self._consecutive_errors = 0
            self._save_error_counter()
            self._last_success_ts = datetime.now(tz=timezone.utc)
            with contextlib.suppress(Exception):
                from trading.memory.store import default_store

                default_store().journal(
                    "cycle",
                    {
                        "status": report.status,
                        "orders": report.orders_submitted,
                        "fills": report.fills_received,
                    },
                )

    # Tracked by _run_cycle_async to enable "auto-halt after N consecutive
    # failures" and the heartbeat watchdog. The runner is the only writer.
    AUTO_HALT_AFTER: int = 3
    HEARTBEAT_WATCHDOG_HOURS: float = 25.0  # 1h grace past 24h cron

    def _maybe_auto_halt(self, reason: str) -> None:
        """If we've crossed the consecutive-error threshold, drop a halt
        file ourselves and tell the operator loudly. They have to /resume
        to re-arm; we never auto-recover."""
        if self._consecutive_errors < self.AUTO_HALT_AFTER:
            return
        try:
            # Was a bare four-key overwrite with a NAIVE datetime.now().
            # Two bugs in three lines: it erased the kill-switch baselines
            # (so an auto-halt reset the drawdown peak — after a run of
            # failures, exactly when you want it intact), and it stamped a
            # timezone-less timestamp that nobody could interpret from a
            # UTC-scheduled container. set_halted does both correctly.
            from trading.risk.halt_file import set_halted

            settings.state_dir.mkdir(parents=True, exist_ok=True)
            set_halted(
                settings.state_dir,
                halted=True,
                reason=(
                    f"auto-halt after {self._consecutive_errors} consecutive failures: {reason}"
                ),
            )
        except Exception:
            logger.bind(component="runner").exception("auto-halt write failed")
        self.alerts.critical(
            f"🛑 *AUTO-HALT* — {self._consecutive_errors} cycle failures in a row\n"
            f"Last reason: `{reason[:200]}`\n\n"
            "*Next step:* investigate the failure, then `/resume` to re-arm.\n"
            "`/resume` also resets the failure counter, so a single fresh "
            "failure won't immediately re-halt."
        )

    async def _refresh_account_snapshot(self) -> None:
        """Pull a fresh account snapshot from the broker and persist it.

        Runs on a 60s interval so the Telegram bot's /balances and
        /positions always see near-live data without waiting for the
        next cycle. ib-async keeps the underlying account/position
        dicts push-updated by IBKR, so get_account is a cheap cache
        read. Failures are logged at debug level only — a transient
        broker hiccup shouldn't generate operator noise; the next
        cycle's hard-fail path will alert.

        Also folds in per-currency cash via get_balances() when the
        broker supports it, so /balances can render the CHF/USD/EUR
        split without doing a second live query from the bot process.

        Guards against overwriting a good snapshot with placeholder
        data when the broker is mid-wedge. Wedged sessions can return
        an empty accountSummary list, which our adapter renders as
        equity=0 / cash=0 / base_currency="USD" — strictly worse than
        the previous snapshot (which at least had real numbers from
        the last working call). Snapshot-refresh ALSO touches
        heartbeat.json so /status reflects "broker alive" between
        cycles, not just at end-of-cycle.

        Before reading that cached account state, an IBKR broker also gets a
        bounded, read-only ``reqCurrentTime`` probe. It is recorded in a
        separate artifact because a fresh account subscription and open TCP
        socket do not prove Gateway still has an authenticated IBKR session.
        The probe never reconnects or restarts Gateway; it makes a 2FA/login
        outage visible to the ops watchdog instead of hiding it.
        """
        liveness: dict[str, object] | None = None
        try:
            from trading.runtime.broker_liveness import record_broker_liveness

            observed = await asyncio.to_thread(
                record_broker_liveness,
                self.broker,
                settings.state_dir,
            )
            if isinstance(observed, dict):
                liveness = observed
        except Exception:
            logger.bind(component="broker_liveness").exception("broker API liveness record failed")

        try:
            snap = self.broker.get_account()
        except Exception as e:
            logger.bind(component="runner").debug(
                f"snapshot refresh skipped: {type(e).__name__}: {e!r}"
            )
            return

        # Defensive: drop obviously-empty snapshots. equity == 0 is the
        # giveaway — even a freshly-opened paper account has the funding
        # cash showing as both cash and equity. A zero here means the
        # broker returned no accountSummary rows, almost always because
        # of a wedged subscription state.
        if snap.equity == 0 and snap.cash == 0 and not snap.positions:
            logger.bind(component="runner").debug(
                "snapshot refresh produced empty data — not saving over previous snapshot"
            )
            return

        if hasattr(self.broker, "get_balances"):
            try:
                per_ccy = self.broker.get_balances() or {}  # type: ignore[attr-defined]
            except Exception as e:
                per_ccy = {}
                logger.bind(component="runner").debug(
                    f"get_balances failed during refresh: {type(e).__name__}: {e!r}"
                )
            if per_ccy:
                snap = snap.model_copy(update={"cash_by_currency": per_ccy})

        # The kill switches judge the book the desk actually runs, so the
        # monitor sees the managed view — pinned positions removed, their
        # value out of equity. The SNAPSHOT WE STORE stays the whole
        # account: /positions and the dashboard are reporting reality, and
        # a report that hid the operator's own holdings would be a lie.
        #
        # These two must agree on scope. If the monitor judged the whole
        # account while the cycle sized the managed slice, the baselines
        # would be re-stamped every sixty seconds as the scope flipped
        # back and forth, and neither kill switch would mean anything.
        monitor_fx: dict[str, float] = {}
        try:
            monitor_fx = self.broker.get_fx_rates()
        except Exception as e:
            logger.bind(component="runner").debug(
                f"get_fx_rates failed during refresh: {type(e).__name__}: {e!r}"
            )
        if monitor_fx:
            snap = snap.model_copy(update={"fx_rates": monitor_fx})
        try:
            managed = self.cycle._as_managed_account(snap, fx_rates=monitor_fx, announce=False)
        except ValueError as exc:
            # Persist the honest whole-account snapshot, but never feed a
            # fallback amount into the managed loss switches.
            detail = str(exc)
            logger.bind(component="risk_monitor").error(f"managed valuation unavailable: {detail}")
            if detail != getattr(self, "_last_managed_valuation_error", None):
                self.alerts.warning(
                    f"Managed risk valuation unavailable: {detail}. New cycles cannot execute."
                )
            self._last_managed_valuation_error: str | None = detail
        else:
            self._last_managed_valuation_error = None
            self._monitor_live_account_risk(managed, liveness=liveness)
        self.cycle.runner_store.save_snapshot(snap)

        # Touch heartbeat. A successful snapshot refresh proves the trader
        # is alive AND the broker is talking back — operationally a better
        # liveness signal than "last cycle completed", which between
        # weekly rebalances always reads 6+ days stale.
        # Atomic: the Docker healthcheck and the bot read this file
        # concurrently, and a torn write read as corrupt is a false red.
        # Cycle outcomes are watched separately (runtime/cycle_watch.py);
        # this file only ever meant "broker alive".
        try:
            hb_path = settings.state_dir / "heartbeat.json"
            hb_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = hb_path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(
                    {"ts": datetime.now(tz=timezone.utc).isoformat(), "source": "snapshot_refresh"}
                )
            )
            os.replace(tmp, hb_path)
        except Exception as e:
            logger.bind(component="runner").debug(
                f"heartbeat touch failed: {type(e).__name__}: {e!r}"
            )

    def _monitor_live_account_risk(
        self,
        snapshot: AccountSnapshot,
        *,
        liveness: dict[str, object] | None,
        observed_at: datetime | None = None,
    ) -> None:
        """Continuously enforce live loss/drawdown safety from fresh snapshots.

        A cycle can be weekly and a manual /cycle can arrive hours after a
        loss threshold is crossed.  This observer runs every snapshot tick,
        but is deliberately conservative: it never invents a daily baseline
        after the five-minute verified NYSE-open window, and it skips a
        cached snapshot when the authenticated IBKR probe is red.
        """
        if not settings.is_live_armed():
            return
        if liveness is None:
            logger.bind(component="risk_monitor").warning(
                "skipping live risk observation because authenticated broker liveness is unavailable"
            )
            return
        if liveness is not None and liveness.get("ready") is not True:
            logger.bind(component="risk_monitor").warning(
                "skipping live risk observation while broker liveness is not ready"
            )
            return

        risk_manager = getattr(self.cycle, "risk_manager", None)
        if risk_manager is None:
            logger.bind(component="risk_monitor").error(
                "live snapshot has no risk manager; refusing to claim risk monitoring"
            )
            return

        try:
            from trading.runtime.nyse_session import (
                current_nyse_session,
                is_opening_capture_window,
            )

            observed = observed_at or datetime.now(tz=timezone.utc)
            session = current_nyse_session(observed)
            if session is not None and is_opening_capture_window(observed):
                note = risk_manager.capture_session_open(
                    snapshot,
                    session_date=session.label,
                    captured_at=observed,
                    source="snapshot_refresh",
                )
                if note:
                    self.alerts.critical(f"⚠️ Risk baseline repaired — {note}")

            risk_manager._reload_halt_state()
            was_halted = risk_manager.is_halted()
            decision = risk_manager.evaluate_session_risk(
                snapshot,
                session_label=session.label if session is not None else None,
            )
        except Exception:
            # An observer bug must never be mistaken for a healthy account;
            # the hard execution gate will independently repeat the strict
            # check inside Cycle.  Log loudly for ops without causing a
            # snapshot persistence outage.
            logger.bind(component="risk_monitor").exception("live risk observation failed")
            return

        if decision.action == "halt":
            self._last_risk_monitor_reject_reason = None
            if not was_halted:
                currency = str(snapshot.base_currency or "USD").upper()
                self.alerts.critical(
                    "🚨 *RISK HALT — continuous account monitor*\n"
                    f"{decision.reason}\n"
                    f"Snapshot: {currency} {snapshot.equity:,.2f} equity.\n"
                    "No new exposure can be submitted; verified /close or /flatten "
                    "remains available to reduce risk."
                )
            return

        if decision.action == "reject":
            if decision.reason != getattr(self, "_last_risk_monitor_reject_reason", None):
                self._last_risk_monitor_reject_reason = decision.reason
                self.alerts.warning(
                    "⚠️ *Live execution safety gate*\n"
                    f"{decision.reason}.\n"
                    "A real-account review remains available, but no executable "
                    "cycle may run until the baseline issue above is resolved."
                )
            return

        self._last_risk_monitor_reject_reason = None

    async def _watchdog(self) -> None:
        """Hourly: liveness AND achievement. Alerts only; never halts.

        Two separate questions, because until 2026-09-23 they were one
        and the wrong one won. ``heartbeat.json`` is rewritten by every
        60 s snapshot, so "no successful cycle in 25 h" really measured
        broker liveness while a desk that had not traded for five weeks
        stayed green. Liveness stays here with an honest label; cycle
        outcomes (missed, stuck, not trading) come from ``cycle_watch``,
        which reads the cycles table and alerts once per incident.
        """
        try:
            hb_path = settings.state_dir / "heartbeat.json"
            now = datetime.now(tz=timezone.utc)
            age_s: float | None
            if hb_path.exists():
                age_s = now.timestamp() - hb_path.stat().st_mtime
            elif self._last_success_ts is not None:
                age_s = (now - self._last_success_ts).total_seconds()
            else:
                age_s = None  # bootstrapping — no heartbeat yet
            if age_s is not None and age_s > self.HEARTBEAT_WATCHDOG_HOURS * 3600.0:
                from trading.runtime import cycle_watch as _cw

                # Once per stale episode (keyed on the last good heartbeat),
                # not once per hourly poll for a whole outage weekend.
                last_good = int(now.timestamp() - age_s)
                stale = _cw.CycleWatchFinding(
                    key=f"liveness:{last_good}",
                    level="warning",
                    message=(
                        f"⏰ Watchdog: no successful broker snapshot in {age_s / 3600:.1f}h. "
                        "Check `/health` and the gateway."
                    ),
                )
                for finding in _cw.unalerted(settings.state_dir, [stale]):
                    self.alerts.warning(finding.message)
        except Exception:
            logger.bind(component="runner").exception("watchdog liveness poll failed")

        try:
            from trading.runner.cadence import cadence_from
            from trading.runtime import cycle_watch

            every, anchor = cadence_from(settings)
            cycles = self.cycle.runner_store.recent_cycles(limit=200)
            findings = cycle_watch.evaluate(
                cycles,
                cron=self.config.schedule_cron,
                tz=self.config.schedule_tz,
                now=datetime.now(tz=timezone.utc),
                every_weeks=every,
                anchor=anchor,
            )
            findings = [f for f in findings if not self._missed_cycle_was_gated(f.key)]
            for finding in cycle_watch.unalerted(settings.state_dir, findings):
                if finding.level == "critical":
                    self.alerts.critical(finding.message)
                else:
                    self.alerts.warning(finding.message)
        except Exception:
            logger.bind(component="runner").exception("cycle outcome watch failed")

    _RECONCILE_STATE_FILE = "broker_reconcile.json"

    def _run_broker_reconcile(self) -> None:
        from trading.core.exec_lock import ExecutionBusyError, execution_lock
        from trading.runtime.broker_reconcile import reconcile_with_broker

        # The execution lock keeps the ledger WRITES from interleaving with a
        # cycle or manual command that is mid-submission. The broker reads
        # happen before it is taken, so a manual /close is never kept waiting
        # behind a slow gateway. Busy means skip: the next weekday pass
        # catches up, and the cycle reconciles itself.
        try:
            report = reconcile_with_broker(
                self.cycle.order_store,
                self.broker,
                now=datetime.now(tz=timezone.utc),
                apply_lock=lambda: execution_lock(
                    settings.state_dir, holder="broker_reconcile", timeout=5.0
                ),
            )
        except ExecutionBusyError:
            logger.bind(component="broker_reconcile").info("skipped: execution lock busy")
            return

        # Say something when the ledger changed, or when the set of
        # unresolvable rows changed. The same five stale rows are not news
        # every weekday.
        attention = sorted(report.unseen_open + report.filled_without_executions)
        path = settings.state_dir / self._RECONCILE_STATE_FILE
        try:
            previous = json.loads(path.read_text()).get("attention", [])
        except (OSError, ValueError, AttributeError):
            previous = None
        if report.changed or attention != previous:
            if report.needs_attention:
                self.alerts.warning(report.summary())
            elif report.changed:
                self.alerts.info(report.summary())
        try:
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"attention": attention}))
            os.replace(tmp, path)
        except OSError:
            # The pass itself succeeded; losing the debounce only means one
            # repeated message tomorrow.
            logger.bind(component="broker_reconcile").exception("could not save debounce state")

    async def _run_broker_reconcile_async(self) -> None:
        try:
            await asyncio.to_thread(self._run_broker_reconcile)
        except Exception as e:
            logger.bind(component="broker_reconcile").exception("broker reconciliation failed")
            self.alerts.warning(
                f"🧾 Broker reconciliation failed: `{type(e).__name__}: {e}`. "
                "Fills already read from the broker are kept; no status was inferred."
            )

    def _run_flex_history(self) -> dict[str, object]:
        from trading.runtime.account_history import (
            DEFAULT_SEND_URL,
            fetch_flex,
            merge_and_save,
            parse_flex,
        )

        xml = fetch_flex(
            os.environ["FLEX_TOKEN"],
            os.environ["FLEX_QUERY_ID"],
            send_url=os.getenv("FLEX_SEND_URL") or DEFAULT_SEND_URL,
        )
        from trading.dashboard.live import fetch_usdchf

        parsed = parse_flex(xml, usdchf=fetch_usdchf(settings.data_dir))
        return merge_and_save(settings.state_dir, [parsed], source="web_service")

    async def _run_flex_history_async(self) -> None:
        """Daily Flex import. A new deposit is announced once, when it lands."""
        try:
            summary = await asyncio.to_thread(self._run_flex_history)
        except Exception as e:
            logger.bind(component="account_history").warning(f"flex fetch failed: {e}")
            self.alerts.warning(f"📒 IBKR history fetch failed: `{type(e).__name__}: {e}`")
            return
        if summary.get("new_flows"):
            self.alerts.info(
                f"📒 IBKR lists {summary['new_flows']} new deposit/withdrawal record(s); "
                "the dashboard now counts them as capital, not performance."
            )

    async def _deadman_ping_async(self) -> None:
        """Tell the external dead-man monitor this process is alive."""
        from trading.runtime.deadman import ping

        await asyncio.to_thread(ping, settings.healthcheck_ping_url)

    async def _run_hmm_advisor_async(self) -> None:
        """Daily: refit a 3-state Gaussian HMM on the last ~5 years of
        SPY log-returns and push a Telegram alert when the labeled
        regime (bear/neutral/bull) changes. Advisory only — never writes
        ``mode.json``. Best-effort: any failure is logged and swallowed.
        """
        try:
            spy, _vix = await asyncio.to_thread(_fetch_spy_vix, 1300)
            if spy is None or len(spy) < 300:
                logger.bind(component="hmm_advisor").info(
                    "HMM advisor skipped — not enough SPY history yet"
                )
                return
            import numpy as np

            log_ret = np.log(spy).diff().dropna()
            log_ret.name = "SPY"
            from trading.runtime.hmm_advisor import poll_and_alert

            await poll_and_alert(spy_returns=log_ret)
        except Exception:
            logger.bind(component="hmm_advisor").exception("HMM advisor failed")

    async def _run_advisor_async(self) -> None:
        """Hourly: poll SPY+VIX, push Telegram alert on new risk events.

        Never modifies mode.json. Pure advisory. Failure is logged and
        swallowed — a flaky network mustn't break the runner.
        """
        try:
            spy, vix = await asyncio.to_thread(_fetch_spy_vix)
            if spy is None or spy.empty:
                return
            from trading.runtime.advisor import poll_and_alert

            await poll_and_alert(spy=spy, vix=vix)
        except Exception:
            logger.bind(component="advisor").exception("advisor poll failed")

    async def _run_options_monitor_async(self) -> None:
        """Twice-daily: poll SPY's option-chain structure (ATM IV, put
        skew, term slope, put/call OI) and alert on new stress triggers.
        Advisory only; any failure is logged and swallowed."""
        try:
            from trading.runtime.options_monitor import poll_and_alert

            await poll_and_alert()
        except Exception:
            logger.bind(component="options_monitor").exception("options monitor poll failed")

    async def _run_market_watch_async(self) -> None:
        """Daily macro instrument panel refresh. Failures are swallowed.

        A startup catch-up can race the regular cron job by a few seconds;
        skip the duplicate rather than launching a second network batch.
        """
        lock = getattr(self, "_market_watch_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._market_watch_lock = lock
        if lock.locked():
            logger.bind(component="market_watch").info("market watch already in flight; skipping")
            return
        async with lock:
            try:
                from trading.runtime.market_watch import collect

                await asyncio.to_thread(collect, settings.state_dir, settings.data_dir)
            except Exception:
                logger.bind(component="market_watch").exception("market watch failed")

    async def _run_crowd_watch_async(self) -> None:
        """Paper-track crowded-dump rebounds. Info only; never the order path."""
        try:
            from trading.runtime import crowd_watch

            result = await asyncio.to_thread(crowd_watch.run, settings.state_dir, settings.data_dir)
            card = result.get("scorecard") or {}
            for ev in result.get("graded") or []:
                self.alerts.info(crowd_watch.format_graded(ev, card))
            if result.get("new"):
                self.alerts.info(crowd_watch.format_new(result["new"]))
        except Exception:
            logger.bind(component="crowd_watch").exception("crowd watch failed")

    async def _run_holdings_news_async(self, *, force: bool = False) -> None:
        """Free news on what we own, plus big stories on the watchlist."""
        try:
            from trading.agents.conviction import live_positions, watchlist_symbols
            from trading.data.fundamentals_source import ensure_fundamentals
            from trading.runtime import holdings_news

            if not force and not holdings_news.enabled():
                return
            state = settings.state_dir
            own, watch = live_positions(state) or {}, watchlist_symbols(state)

            def _pass() -> dict[str, Any]:
                # The cache also holds each company's name, which is what a
                # headline uses. A name it cannot find falls back to the ticker.
                known = ensure_fundamentals(
                    Path(settings.data_dir) / "fundamentals.parquet", [*own, *watch], budget_s=60
                )
                names = {s: known[s].name for s in [*own, *watch] if s in known}
                return holdings_news.run_holdings_news(
                    state, holdings=own, watchlist=watch, names=names, force=force
                )

            result = await asyncio.to_thread(_pass)
            if result["send"]:
                self.alerts.info(holdings_news.format_news(result))
        except Exception:
            logger.bind(component="holdings_news").exception("holdings news failed")

    async def _run_event_odds_async(self) -> None:
        """Free: betting odds on wars, tariffs and the Fed that moved fast."""
        try:
            from trading.agents.conviction import live_positions
            from trading.runtime import event_odds

            found = await asyncio.to_thread(event_odds.run, settings.state_dir)
            if found["send"]:
                own = sorted(live_positions(settings.state_dir) or {})
                self.alerts.warning(event_odds.format_alert(found["send"], own))
        except Exception:
            logger.bind(component="event_odds").exception("event odds failed")

    async def _run_market_signal_async(self) -> None:
        """Free: risk ahead, all clear, panic. After the close, on a change."""
        try:
            from trading.runtime import market_signal

            state = await asyncio.to_thread(market_signal.run, settings.state_dir)
            for kind in state["alerts"]:
                self.alerts.warning(market_signal.format_alert(kind, state))
        except Exception:
            logger.bind(component="market_signal").exception("market signal failed")

    async def _run_conviction_scan_async(self) -> None:
        """Free: companies that became ready to buy, and plans that are due."""
        try:
            from trading.agents import conviction, market_plan
            from trading.runtime import conviction_scan

            if not conviction.enabled():
                return
            found = await asyncio.to_thread(
                conviction_scan.run, settings.state_dir, Path(settings.data_dir)
            )
            plan = market_plan.current(settings.state_dir)
            for text in (
                conviction_scan.format_found(found, plan),
                conviction_scan.monthly_report(settings.state_dir),
            ):
                if text:
                    self.alerts.info(text)
        except Exception:
            logger.bind(component="conviction_scan").exception("conviction scan failed")

    async def _check_operator_flags(self) -> None:
        """``/news now`` and ``/check SYM``: the bot drops a file, we do the work.

        The bot must stay free to take a /halt, and a company check is two long
        model calls, so neither runs in its process.
        """
        from trading.runtime.holdings_news import FLAG_FILENAME

        flag = settings.state_dir / FLAG_FILENAME
        if flag.exists():
            with contextlib.suppress(OSError):
                flag.unlink()
            await self._run_holdings_news_async(force=True)
        for request in sorted(settings.state_dir.glob("company_check_*.flag")):
            symbol = request.stem.removeprefix("company_check_").upper()
            with contextlib.suppress(OSError):
                request.unlink()
            try:
                from trading.agents.company_check import check_on_request

                self.alerts.info(
                    await asyncio.to_thread(
                        check_on_request, symbol, settings.state_dir, Path(settings.data_dir)
                    )
                )
            except Exception as exc:
                logger.bind(component="company_check").exception(f"/check {symbol} failed")
                self.alerts.warning(f"The check on {symbol} failed: {type(exc).__name__}.")

    def _start_first_readings(self) -> None:
        """After a deploy, do not leave /risk and /board empty until tonight.

        Both read public data only. Without a usable market reading the desk buys
        nothing, and one written by an older version, or before a long stop of
        the machine, is not usable. The market signal also says at once when the
        risk alarm is already on.
        """
        from trading.agents import conviction, market_plan

        async def _catch_up() -> None:
            if market_plan.current(settings.state_dir).phase == "unknown":
                await self._run_market_signal_async()
            if conviction.enabled() and conviction.load_board(settings.state_dir) is None:
                await self._run_conviction_scan_async()

        self._first_readings_task = asyncio.create_task(_catch_up(), name="first-readings")

    def _start_startup_market_watch_catchup(self) -> None:
        """Start a missed post-close collection without delaying trading."""
        from trading.runtime.market_watch import needs_startup_catchup

        if not needs_startup_catchup(settings.state_dir):
            return
        logger.bind(component="market_watch").info(
            "runner started after market-watch slot; collecting catch-up reading"
        )
        self._startup_market_watch_task = asyncio.create_task(
            self._run_market_watch_async(), name="market-watch-startup-catchup"
        )

    async def _run_news_watch_async(self) -> None:
        """Collect headlines + sector momentum for the scout. Advisory."""
        try:
            from trading.runtime.news_watch import collect

            await asyncio.to_thread(collect, settings.state_dir)
        except Exception:
            logger.bind(component="news_watch").exception("news watch failed")

    async def _run_econ_watch_async(self) -> None:
        """Collect FRED macro series for the Economy tab + agent context."""
        try:
            from trading.runtime.econ_watch import collect

            await asyncio.to_thread(collect, settings.state_dir)
        except Exception:
            logger.bind(component="econ_watch").exception("econ watch failed")

    async def _check_committee_flag(self) -> None:
        """Operator asked for a fresh debate via /committee: the bot drops
        state/committee_now.flag; we consume it and convene immediately."""
        flag = settings.state_dir / "committee_now.flag"
        if not flag.exists():
            return
        with contextlib.suppress(Exception):
            flag.unlink()
        logger.bind(component="agents").info("on-demand committee triggered")
        # On-demand runs deserve fresh gossip too — cheap, so just refresh.
        await self._run_news_watch_async()
        await self._run_committee_async()

    async def _check_agent_pm_flag(self) -> None:
        """Operator asked the PM to rebalance now via /pm run."""
        flag = settings.state_dir / "agent_pm_now.flag"
        if not flag.exists():
            return
        with contextlib.suppress(Exception):
            flag.unlink()
        logger.bind(component="agent_pm").info("on-demand agent PM triggered")
        await self._run_agent_pm_async(notify_busy=True)

    #: Ceiling on the optional positioning refresh that precedes a decision.
    POSITIONING_REFRESH_TIMEOUT_S: float = 90.0

    async def _run_positioning_async(self) -> None:
        from trading.runtime.positioning_monitor import refresh_positioning

        # Bounded (2026-11-10 review). This runs inline before every
        # committee and PM decision, the PM holds the lock the cycle also
        # needs, and the fetchers underneath (CFTC, Yahoo option chains) are
        # free feeds with no SLA. Unbounded, one hung option-chain request
        # would have parked the PM — and every cycle queued behind it — on
        # research that is advisory by its own description. On timeout the
        # worker thread is abandoned to finish on its own; the decision
        # proceeds on whatever positioning.json already holds.
        try:
            report = await asyncio.wait_for(
                asyncio.to_thread(refresh_positioning, settings.state_dir),
                timeout=self.POSITIONING_REFRESH_TIMEOUT_S,
            )
            if report["errors"] or not report["coverage"]["cot"]:
                logger.bind(component="positioning").warning(
                    "positioning coverage={} errors={}", report["coverage"], report["errors"]
                )
        except asyncio.TimeoutError:
            logger.bind(component="positioning").warning(
                f"positioning refresh exceeded {self.POSITIONING_REFRESH_TIMEOUT_S:.0f}s; "
                "continuing with the last saved observations"
            )
        except Exception:
            logger.bind(component="positioning").exception("positioning refresh failed")

    async def _run_committee_async(self) -> None:
        """Daily agent committee: gather context, run the debate, send
        the digest. Advisory only — writes to memory and Telegram, never
        to the order path. Failures are logged and swallowed."""
        try:
            from trading.agents.committee import (
                active_agents,
                format_digest_compact,
                run_committee,
            )
            from trading.agents.context import build_context
            from trading.memory.scorecard import for_prompt
            from trading.memory.store import default_store

            await self._run_positioning_async()
            await asyncio.to_thread(self._ensure_conviction_board)
            mem = default_store()
            ctx = await asyncio.to_thread(build_context, settings.state_dir, settings.data_dir)
            record = await asyncio.to_thread(for_prompt, mem, Path(settings.data_dir))
            digest = await asyncio.to_thread(
                run_committee, ctx, mem, calibration=record, agents=active_agents()
            )
            # Persist the full debate for /detail; send only the summary.
            import json as _json

            (settings.state_dir / "last_committee.json").write_text(
                _json.dumps(digest, default=str, indent=1)
            )
            self.alerts.info(format_digest_compact(digest))
        except Exception:
            logger.bind(component="agents").exception("committee run failed")

    @staticmethod
    def _ensure_conviction_board() -> None:
        """Give the debate companies to talk about when the last board is old.

        The evening scan normally built it. After a deploy or a long stop
        there is none, and the agents would be arguing about nothing.
        """
        from trading.agents import conviction

        if not conviction.enabled():
            return
        board = conviction.load_board(settings.state_dir)
        if board is not None and not board.get("unavailable"):
            return
        from trading.runtime.conviction_scan import build_board

        build_board(settings.state_dir, Path(settings.data_dir))

    #: A decision this recent makes a queued scheduled PM run redundant.
    SCHEDULED_PM_REUSE_MINUTES: float = 30.0

    async def _run_scheduled_agent_pm_async(self) -> None:
        """The scheduled PM waits for a busy desk instead of vanishing.

        Why (2026-11-10 review). Since October the cycle holds the PM lock
        for its whole run, approval window included, and November made a
        busy skip silent for scheduled callers. Together: a manual /cycle
        sitting on its approval card when the pre-cycle PM slot came round
        cancelled the fortnight's scheduled decision without a word, and
        the scheduled cycle then found nothing fresh to trade. A scheduled
        decision is not a duplicate request — queue it behind whatever
        holds the lock, and skip only if that work already left a fresh
        decision.
        """
        lock = getattr(self, "_agent_pm_lock", None)
        if lock is not None and lock.locked():
            logger.bind(component="agent_pm").info(
                "scheduled PM waiting for the active PM run or cycle to finish"
            )
            async with lock:
                pass
            age = self._pm_decision_age_h()
            if age is not None and age * 60.0 <= self.SCHEDULED_PM_REUSE_MINUTES:
                logger.bind(component="agent_pm").info(
                    f"scheduled PM reuses the decision made {age * 60.0:.0f} min ago"
                )
                return
        await self._run_agent_pm_async()

    async def _run_agent_pm_async(self, *, notify_busy: bool = False) -> None:
        """Serialize scheduled and on-demand PM decisions over one fresh ladder."""
        lock = getattr(self, "_agent_pm_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._agent_pm_lock = lock
        if lock.locked():
            logger.bind(component="agent_pm").info("PM already running; duplicate request skipped")
            if notify_busy:
                self.alerts.info(
                    "🧠 A PM decision or cycle is already in progress. "
                    "This PM request was not started; retry after it finishes."
                )
            return
        async with lock:
            await self._run_agent_pm_with_candidates()

    async def _run_agent_pm_with_candidates(self) -> None:
        """Weekly agent PM — committee-driven SIMULATED sleeve. Reads a
        week of journaled rulings + calibration, makes one LLM call, and
        rebalances a virtual portfolio under state/agent_pm/. Never
        touches IBKR or the order path.

        Refresh the mechanical ladder before gathering context. The weekly
        cycle publishes its own snapshot *after* this job, which otherwise
        left the PM reading last week's stale ladder every Friday.
        """
        from trading.agents.pm_signal import record_pm_refusal

        # Withdraw the prior decision before any network work. A failed or
        # interrupted refresh must not leave an earlier decision eligible.
        try:
            record_pm_refusal(settings.state_dir, "candidate refresh and PM decision in progress")
        except Exception:
            logger.bind(component="agent_pm").exception("could not withdraw the prior PM decision")
            self.alerts.critical(
                "Agent PM could not update its decision file; PM run stopped. "
                "The previous decision may still be eligible — check state storage before cycling."
            )
            return

        mem = None
        # Set once ``run_agent_pm`` has written a usable decision. Everything
        # after that point is presentation: the book read, the account lookup
        # and the Telegram digest. Without this flag the catch-all below
        # replaced a perfectly good weekly decision with a refusal whenever
        # the digest raised — a formatting bug would have cost a trading week.
        decision_written = False
        try:
            from trading.agents.context import build_context
            from trading.agents.pm import format_pm_digest, run_agent_pm
            from trading.memory.store import default_store

            prep = await asyncio.to_thread(self.cycle.refresh_candidate_snapshot_for_pm)
            if not prep.ok or prep.snapshot is None:
                reason = f"candidate preparation failed: {prep.reason}"
                record_pm_refusal(settings.state_dir, reason)
                self.alerts.warning(
                    f"🧠 Agent PM skipped: {reason}.\n"
                    "Its previous decision was withdrawn. Retry `/pm run` after the data recovers."
                )
                return

            await self._run_positioning_async()
            mem = default_store()
            ctx = await asyncio.to_thread(
                build_context,
                settings.state_dir,
                settings.data_dir,
                include_candidate_ladder=False,
            )
            # Use the exact verified payload from this refresh. A parallel
            # cycle can replace the shared snapshot file while context loads;
            # neither that replacement nor an env-default fallback is this
            # PM's prepared input.
            ctx["candidate_ladder"] = prep.snapshot
            result = await asyncio.to_thread(run_agent_pm, ctx, mem, settings.state_dir)
            decision_written = bool(result.get("ok"))
            if not decision_written:
                record_pm_refusal(settings.state_dir, str(result.get("reason") or "PM run failed"))
            # Pass the freshly-written book so the digest is self-contained:
            # one message showing what changed AND the resulting holdings
            # with units. Previously the book arrived separately, in share
            # counts, next to a digest quoting target weights.
            book = None
            with contextlib.suppress(Exception):
                import json as _json

                book = _json.loads((settings.state_dir / "agent_pm" / "portfolio.json").read_text())
            # Hand the digest the live account so its weights arrive with
            # an approximate CHF size attached. Without this the card is
            # still true, it just says less — which is why the lookup is
            # allowed to fail quietly.
            account: dict[str, Any] | None = None
            try:
                from trading.runner.managed_account import desk_equity
                from trading.runner.state import RunnerStore

                snap = RunnerStore(settings.state_dir / "runner.db").latest_snapshot()
                if snap is not None and float(getattr(snap, "equity", 0.0) or 0.0) > 0:
                    desk = desk_equity(snap, settings.state_dir)
                    account = {
                        "equity": desk if desk is not None else float(snap.equity),
                        "desk": desk is not None,
                        "currency": str(getattr(snap, "base_currency", "") or "USD"),
                        "sleeve_pct": float(settings.agent_pm_sleeve_pct or 0.0),
                    }
            except Exception:
                logger.bind(component="agent_pm").warning(
                    "no account snapshot for the PM digest translation"
                )
            self.alerts.info(format_pm_digest(result, book, account=account))
        except Exception as e:
            logger.bind(component="agent_pm").exception("agent PM run failed")
            if not decision_written:
                with contextlib.suppress(Exception):
                    record_pm_refusal(settings.state_dir, f"PM run failed: {type(e).__name__}: {e}")
            self.alerts.warning(
                f"🧠 Agent PM run failed: {type(e).__name__}: {e}"
                + (
                    "\n_The decision itself was written and stays eligible._"
                    if decision_written
                    else ""
                )
            )
        finally:
            if mem is not None:
                with contextlib.suppress(Exception):
                    mem.close()

    async def _mark_agent_pm_async(self) -> None:
        """Daily equity mark for the simulated PM sleeve. Silent on success."""
        try:
            from trading.agents.pm import mark_to_market

            res = await asyncio.to_thread(mark_to_market, settings.state_dir)
            if not res.get("ok") and res.get("reason") != "no PM book yet":
                logger.bind(component="agent_pm").warning(f"mark failed: {res.get('reason')}")
        except Exception:
            logger.bind(component="agent_pm").exception("agent PM mark failed")

    async def _run_ops_watch_async(self) -> None:
        """Five-minute infra health check — silence means healthy."""
        try:
            from trading.runtime.ops_watch import run_ops_watch

            # log_dir passed explicitly: it opts the error-log scan in.
            # run_ops_watch does not reach for settings itself, so its
            # answer depends only on what it is handed.
            await asyncio.to_thread(
                lambda: run_ops_watch(settings.state_dir, log_dir=settings.log_dir)
            )
        except Exception:
            logger.bind(component="ops_watch").exception("ops watch failed")

    async def _run_guards_async(self) -> None:
        """Trailing-stop / ratchet pass. Exits go through the command
        pipeline exactly like an operator /close — halt + risk respected."""
        try:
            from trading.runner.holds import load_holds
            from trading.runner.state import RunnerStore
            from trading.runtime import commands as cmds
            from trading.runtime.guards import alert_only_names, check_guards, last_prices

            def _pass() -> dict:
                snap = RunnerStore(settings.state_dir / "runner.db").latest_snapshot()
                if not snap or not snap.positions:
                    return {"exits": [], "alerts": []}

                def _mark(p: Any) -> float | None:
                    """The broker's own valuation per share.

                    ``avg_price + unrealized_pnl / quantity``. This is an
                    INDEPENDENT price source from the yfinance quote the
                    guards trail against, which is the whole point: a
                    trailing stop turns one number into a full-position
                    market sell, and that number comes from a free feed
                    that sometimes serves an unadjusted price across a
                    split. Two sources agreeing is cheap; being wrong is
                    not recoverable.
                    """
                    qty = float(p.quantity)
                    if abs(qty) < 1e-9:
                        return None
                    try:
                        return float(p.avg_price) + float(p.unrealized_pnl) / qty
                    except Exception:
                        return None

                positions = [
                    {
                        "symbol": p.instrument.symbol,
                        "qty": float(p.quantity),
                        "avg_price": float(p.avg_price),
                        "mark": _mark(p),
                    }
                    for p in snap.positions.values()
                ]
                px = last_prices([p["symbol"] for p in positions])
                return check_guards(
                    settings.state_dir,
                    settings.data_dir,
                    positions=positions,
                    prices=px,
                    equity=float(snap.equity),
                    holds=set(load_holds(settings.state_dir)),
                    alert_only=alert_only_names(settings.state_dir),
                )

            result = await asyncio.to_thread(_pass)
            for exit_req in result["exits"]:
                cmd = cmds.Command.new(
                    cmds.CommandType.CLOSE,
                    args={"symbol": exit_req["symbol"]},
                    requested_by=f"guard:{exit_req['reason']}",
                )
                cmds.submit(cmd, settings.state_dir)
            # One roll-up replaces the per-name bubbles when several fire
            # together. Six separate messages arrive at the moment the
            # operator is least able to add them up by hand; the roll-up
            # leads with the numbers that decide the next move.
            rollup = result.get("rollup")
            exit_msgs = set(result.get("exit_alerts") or [])
            for msg in result["alerts"]:
                if rollup and msg in exit_msgs:
                    continue
                self.alerts.info(msg)
            if rollup:
                self.alerts.info(rollup)
        except Exception:
            logger.bind(component="guards").exception("guards run failed")

    async def _run_sentinel_async(self, *, llm_approved: bool = False) -> None:
        """Intraday risk watch — INFORMATION ONLY. Sends a caution alert when a
        tripwire fires; it never convenes the committee (that path is the
        twice-weekly schedule, the late-day de-risk check, and /committee) and
        never touches the order path."""
        try:
            from trading.runtime import llm_gate
            from trading.runtime.sentinel import format_sentinel_alert, run_sentinel

            result = await asyncio.to_thread(
                run_sentinel,
                settings.state_dir,
                llm_allowed=llm_approved or not llm_gate.required(),
            )
            if result.get("needs_approval"):
                self._request_llm_approval(
                    "sentinel",
                    detail="*Tripped:* " + "; ".join(result.get("triggers") or []),
                )
                return
            if result.get("quiet"):
                return
            if str(result.get("severity", "")).strip().lower() == "false_alarm":
                # The model looked and judged it noise: a phone buzz saying
                # "false alarm" is the noise (2026-09-26). Kept in the log.
                logger.bind(component="sentinel").info(
                    f"sentinel false alarm not sent: {result.get('triggers')}"
                )
                return
            from trading.bot.keyboards import sentinel_keyboard

            # Read-only buttons only: "look closer" and "argue about it".
            # Trimming from a tap is deliberately not offered — see
            # bot/keyboards.py on what gets a button and what stays typed.
            self.alerts.info(format_sentinel_alert(result), buttons=sentinel_keyboard())
        except Exception:
            logger.bind(component="sentinel").exception("sentinel run failed")

    async def _run_event_watch_async(
        self, *, force: bool = False, llm_approved: bool = False
    ) -> None:
        """Macro/geopolitical news triage — INFORMATION ONLY. One Telegram
        message per run at most; severity-5 events get the read-only
        sentinel buttons (Debate it / Positions)."""
        try:
            from trading.runtime import llm_gate
            from trading.runtime.event_watch import format_event_alert, run_event_watch

            # A typed /events now (force) is the operator asking: no gate.
            result = await asyncio.to_thread(
                run_event_watch,
                settings.state_dir,
                force=force,
                llm_allowed=force or llm_approved or not llm_gate.required(),
            )
            if result.get("needs_approval"):
                from trading.runtime.event_watch import format_awaiting

                self._request_llm_approval("event_watch", detail=format_awaiting(result))
            events = result.get("send") or []
            if result.get("quiet") or not events:
                if force:
                    self.alerts.info(
                        "🌍 Event scan done — nothing at alert level "
                        f"({result.get('fresh', 0)} new headlines, "
                        f"{result.get('candidates', 0)} screened in)."
                    )
                return
            from trading.bot.keyboards import events_keyboard

            major = any(e.get("review_suggested") for e in events)
            self.alerts.info(
                format_event_alert(events, digest=bool(result.get("digest")), compact=True),
                buttons=events_keyboard(major),
            )
        except Exception:
            logger.bind(component="event_watch").exception("event watch run failed")

    async def _check_event_watch_flag(self) -> None:
        """``/events now`` drops state/event_watch_now.flag."""
        flag = settings.state_dir / "event_watch_now.flag"
        if not flag.exists():
            return
        with contextlib.suppress(Exception):
            flag.unlink()
        await self._run_event_watch_async(force=True)

    # ------------------------------------------------ Claude API approval gate
    def _llm_job_runners(self) -> dict[str, Callable[[], Awaitable[None]]]:
        """What an approved request actually runs, per gated job id."""
        return {
            "cycle": self._run_approved_cycle_async,
            "agent_committee": self._run_committee_async,
            "agent_pm": self._run_scheduled_agent_pm_async,
            "historian": self._run_historian_async,
            "forecast_shadow": self._run_forecast_shadow_async,
            "sentinel": lambda: self._run_sentinel_async(llm_approved=True),
            "event_watch": lambda: self._run_event_watch_async(force=True, llm_approved=True),
            "committee_lateday": self._run_committee_async,
        }

    async def _run_approved_cycle_async(self) -> None:
        """An approved scheduled cycle behaves like a typed /cycle: the
        approval may land hours after the PM's pre-cycle slot, so a stale
        PM decision is refreshed first rather than refused on freshness."""
        await self._refresh_pm_before_manual_cycle()
        await self._run_cycle_async()

    def _llm_gated(self, job: str) -> Callable[[], Awaitable[None]]:
        """Scheduler entry point for a gated job: ask, don't run."""

        async def fire() -> None:
            from trading.runtime import llm_gate

            if not llm_gate.required() or not self._llm_job_needs_gate(job):
                await self._llm_job_runners()[job]()
                return
            self._request_llm_approval(job)

        fire.__name__ = f"llm_gated_{job}"
        return fire

    @staticmethod
    def _missed_cycle_was_gated(key: str) -> bool:
        """A scheduled cycle waiting on (or skipped at) the approval gate is
        not an outage — don't page "missed cycle" for the operator's choice."""
        if not key.startswith("missed:"):
            return False
        try:
            from trading.runtime import llm_gate

            fire = datetime.fromisoformat(key.split(":", 1)[1])
            return llm_gate.requested_since(
                settings.state_dir, "cycle", fire - timedelta(minutes=5)
            )
        except Exception:
            return False

    @staticmethod
    def _llm_job_needs_gate(job: str) -> bool:
        # Shadow forecasts are free (model fit only) unless the LLM lens is on.
        if job == "forecast_shadow":
            return bool(getattr(settings, "forecast_shadow_enabled", False)) and bool(
                getattr(settings, "forecast_shadow_llm", False)
            )
        return True

    def _request_llm_approval(self, job: str, *, detail: str = "") -> None:
        from trading.bot.keyboards import llm_gate_keyboard
        from trading.runtime import llm_gate

        try:
            req, is_new = llm_gate.request(settings.state_dir, job, detail=detail)
        except Exception:
            logger.bind(component="llm_gate").exception(f"could not queue approval for {job}")
            return
        logger.bind(component="llm_gate").info(
            f"{job}: approval {'requested' if is_new else 'already waiting'} ({req.id})"
        )
        if is_new:
            self.alerts.info(llm_gate.format_request(req), buttons=llm_gate_keyboard(req.id))

    async def _process_llm_approvals(self) -> None:
        """Start approved runs; expire unanswered ones (silently — the card
        already said it would be skipped)."""
        from trading.runtime import llm_gate

        try:
            for req in llm_gate.expire_stale(settings.state_dir):
                logger.bind(component="llm_gate").info(f"{req.job}: expired unanswered ({req.id})")
            claimed = llm_gate.claim_approved(settings.state_dir)
        except Exception:
            logger.bind(component="llm_gate").exception("approval queue unreadable")
            return
        tasks: set[asyncio.Task[None]] = getattr(self, "_llm_tasks", set())
        self._llm_tasks = tasks
        for req in claimed:
            task = asyncio.create_task(self._run_llm_request(req))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

    async def _run_llm_request(self, req: Any) -> None:
        from trading.runtime import llm_gate

        runner = self._llm_job_runners().get(req.job)
        if runner is None:
            llm_gate.finish(settings.state_dir, req, ok=False, note="unknown job")
            return
        logger.bind(component="llm_gate").info(f"{req.job}: approved, running ({req.id})")
        try:
            await runner()
        except Exception as e:
            logger.bind(component="llm_gate").exception(f"{req.job} failed after approval")
            llm_gate.finish(settings.state_dir, req, ok=False, note=f"{type(e).__name__}: {e}")
            return
        llm_gate.finish(settings.state_dir, req, ok=True)

    async def _run_lateday_derisk_async(self) -> None:
        """Late-day de-risk gate (~50 min before the close). If a holding has
        cratered on the day (>= DERISK_DROP_PCT), convene the committee once —
        the noisy open is excluded, and nothing fires after the close.
        Advisory only; never the order path."""
        try:
            from trading.runtime.sentinel import format_derisk_alert, run_late_day_derisk

            result = await asyncio.to_thread(run_late_day_derisk, settings.state_dir)
            if result.get("quiet"):
                return
            self.alerts.info(format_derisk_alert(result))
            if result.get("convene"):
                from trading.runtime import llm_gate

                if llm_gate.required():
                    self._request_llm_approval(
                        "committee_lateday",
                        detail="Down on the day: " + ", ".join(result.get("drops") or []),
                    )
                else:
                    await self._run_committee_async()
        except Exception:
            logger.bind(component="sentinel").exception("late-day de-risk run failed")

    async def _run_historian_async(self) -> None:
        """Friday lesson distillation after grading — see agents/historian.py."""
        try:
            from trading.agents.context import build_context
            from trading.agents.historian import format_historian_digest, run_historian
            from trading.memory.store import default_store, lesson_condition_fingerprint

            context = await asyncio.to_thread(build_context, settings.state_dir, settings.data_dir)
            conditions = lesson_condition_fingerprint(context)
            digest = await asyncio.to_thread(run_historian, default_store(), conditions=conditions)
            self.alerts.info(format_historian_digest(digest))
        except Exception:
            logger.bind(component="historian").exception("historian run failed")

    #: Ceiling on one shadow-forecast run (model fit, headlines, LLM batches).
    FORECAST_SHADOW_TIMEOUT_S: float = 900.0
    #: How long that run lingers for its own batch before leaving it to the
    #: next run. Inside the deadline above, with room for the fit and news.
    FORECAST_SHADOW_BATCH_WAIT_S: float = 480.0

    async def _run_forecast_shadow_async(self) -> None:
        """Daily shadow forecasts and their grading. Research only.

        Off unless FORECAST_SHADOW_ENABLED. Runs as a SEPARATE PROCESS, not a
        worker thread: fitting the model takes a few hundred MB on a box
        with two GB, a thread would keep that inside the trading process,
        and a thread that hangs cannot be killed — a child process can, and
        is, at the deadline. Takes no trading lock. Every failure ends
        here: this job must never be why a cycle, a guard or the PM did not
        run.
        """
        if not bool(getattr(settings, "forecast_shadow_enabled", False)):
            return
        import sys

        cmd = [
            sys.executable,
            "-m",
            "trading.cli",
            "forecasts",
            "run",
            "--universe",
            os.getenv("UNIVERSE", "sp500"),
        ]
        if bool(getattr(settings, "forecast_shadow_llm", False)):
            cmd += ["--llm", "--wait", str(int(self.FORECAST_SHADOW_BATCH_WAIT_S))]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE
            )
            try:
                _, err = await asyncio.wait_for(
                    proc.communicate(), timeout=self.FORECAST_SHADOW_TIMEOUT_S
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                logger.bind(component="forecasts").warning(
                    f"shadow forecast run exceeded {self.FORECAST_SHADOW_TIMEOUT_S:.0f}s; killed"
                )
                return
            if proc.returncode != 0:
                tail = (err or b"").decode(errors="replace").strip()[-300:]
                logger.bind(component="forecasts").warning(
                    f"shadow forecast run exited {proc.returncode}: {tail}"
                )
                return
            from trading.forecasts import store

            status = store.read_status(settings.state_dir)
            logger.bind(component="forecasts").info(
                f"shadow forecasts {status.get('asof')}: baseline {status.get('baseline_written')}, "
                f"llm {status.get('llm_written')}/{status.get('llm_asked')}, "
                f"grading {status.get('grading')}, errors {len(status.get('errors') or [])}"
            )
        except Exception:
            logger.bind(component="forecasts").exception("shadow forecast job failed")

    async def _run_memory_grader_async(self) -> None:
        """Nightly: grade due predictions using cached closes, and journal
        a daily heartbeat into permanent memory. Failures are swallowed —
        memory must never break trading."""
        try:
            from trading.memory.grading import grade_due_predictions
            from trading.memory.store import default_store

            mem = default_store()
            # The loop lives in memory/grading.py so it can be tested
            # without a Runner. It was untestable here, and that is where
            # it was broken for as long as it existed.
            counts = grade_due_predictions(mem, settings.data_dir)
            graded, skipped = counts["graded"], counts["skipped"]
            unpriced = list(counts.get("unpriced_subjects", []))
            awaiting_next_daily_bar = list(counts.get("awaiting_next_daily_bar_subjects", []))
            awaiting_next_daily_bar_ids = list(
                counts.get("awaiting_next_daily_bar_prediction_ids", [])
            )
            cache_behind = list(counts.get("cache_behind_subjects", []))
            grading_failed = list(counts.get("failed_subjects", []))
            shadow_legs = self._grade_shadow(mem)
            # Closed round-trips into the episodes table. Until 2026-08-06
            # nothing ever called add_episode, so lessons were promoted by
            # the historian voting on its own book rather than by contact
            # with realised P&L.
            episodes_written = 0
            try:
                from trading.memory.episodes import record_closed_episodes

                episodes_written = record_closed_episodes(
                    mem, settings.state_dir, settings.data_dir
                )
            except Exception:
                logger.bind(component="memory").exception("episode recording failed")
            snap = self.cycle.runner_store.latest_snapshot()
            mem.journal(
                "daily",
                {
                    "equity": getattr(snap, "equity", None) if snap else None,
                    "positions": len(getattr(snap, "positions", {}) or {}) if snap else 0,
                    "graded_today": graded,
                    "ungraded_today": skipped,
                    "unpriced_subjects": unpriced,
                    "awaiting_next_daily_bar_subjects": awaiting_next_daily_bar,
                    "awaiting_next_daily_bar_prediction_ids": awaiting_next_daily_bar_ids,
                    "cache_behind_subjects": cache_behind,
                    "grading_failed_subjects": grading_failed,
                    "shadow_legs_graded": shadow_legs,
                    "episodes_recorded": episodes_written,
                },
            )
        except Exception:
            logger.bind(component="memory").exception("memory grader failed")

    #: How far ahead of the cycle to check the broker. Long enough to open
    #: an app, approve a login and let the gateway finish handshaking;
    #: short enough that the answer is still true when the cycle runs.
    PRECYCLE_LEAD_MINUTES = 60

    async def _check_broker_ready_async(self) -> None:
        """Ask the broker for the account an hour before the cycle needs it.

        Alerts only on failure, and once on recovery after a failure — a
        green message every single week is a message that stops being
        read, which defeats the purpose.
        """
        try:
            from trading.runtime.broker_ready import (
                check_broker_ready,
                format_not_ready_alert,
                format_ready_note,
            )

            result = await asyncio.to_thread(check_broker_ready, self.cycle.broker)
            flag = settings.state_dir / "broker_ready_failed.flag"
            if not result["ready"]:
                flag.parent.mkdir(parents=True, exist_ok=True)
                flag.write_text(result.get("detail", ""))
                self.alerts.critical(
                    format_not_ready_alert(result, minutes_to_cycle=self.PRECYCLE_LEAD_MINUTES)
                )
                return

            # Funding check. A reachable broker is necessary but not
            # sufficient: a CHF-based account with no USD cash will have
            # every US equity order rejected by the margin limit, and the
            # cycle then completes having bought nothing — which reads, in
            # a position report, exactly like a strategy that found no
            # opportunities. Checked here because an hour is enough time
            # to convert; at cycle time it would only be an explanation.
            try:
                from trading.runner.holds import load_holds
                from trading.runtime.broker_ready import (
                    check_trade_currency_funding,
                    format_funding_alert,
                )

                try:
                    pins = load_holds(settings.state_dir)
                except Exception:
                    pins = set()  # sized on the whole account: over-, never under-warns
                funding = await asyncio.to_thread(
                    check_trade_currency_funding,
                    self.cycle.broker,
                    gross_exposure_pct=settings.max_gross_exposure,
                    held_symbols=pins,
                    fit_to_cash=bool(getattr(settings, "fit_orders_to_cash", False)),
                )
                if not funding["ok"]:
                    msg = format_funding_alert(funding, minutes_to_cycle=self.PRECYCLE_LEAD_MINUTES)
                    halted = False
                    with contextlib.suppress(Exception):
                        rm = self.cycle.risk_manager
                        rm._reload_halt_state()
                        halted = bool(rm.is_halted())
                    if halted:
                        msg += "\n\n_The desk is halted: this cycle trades nothing until /resume._"
                    # With fit-to-cash a short wallet shrinks the basket; it no
                    # longer empties it. That is worth knowing, not an emergency.
                    if funding.get("fit_to_cash"):
                        self.alerts.warning(msg)
                    else:
                        self.alerts.critical(msg)
                elif funding.get("reason", "ok") != "ok":
                    logger.bind(component="broker_ready").info(f"funding check {funding['reason']}")
            except Exception:
                logger.bind(component="broker_ready").exception("funding check failed")
            if flag.exists():
                flag.unlink(missing_ok=True)
                self.alerts.info(
                    format_ready_note(result, minutes_to_cycle=self.PRECYCLE_LEAD_MINUTES)
                )
            logger.bind(component="broker_ready").info(
                f"pre-cycle broker check ok (equity {result.get('equity')})"
            )
        except Exception:
            logger.bind(component="broker_ready").exception("pre-cycle broker check failed")

    async def _refresh_universes_async(self) -> None:
        """Weekly index-constituent refresh. Reports the delta, not just
        that it ran — a refresh that fetched an identical list every week
        because the source changed shape would otherwise look healthy."""
        try:
            import asyncio as _asyncio

            from trading.core.universes import available_universes, clear_cache, load_universe

            before = {}
            for name in ("sp500", "nasdaq100", "russell1000"):
                with contextlib.suppress(Exception):
                    before[name] = {i.symbol for i in load_universe(name)}

            # Import, do not subprocess. The first cut shelled out to
            # /app/scripts/refresh_universes.py — a path that does not
            # exist in the image, because the Dockerfile copies src/ and
            # config/ but not scripts/. It would have raised
            # FileNotFoundError every Sunday, been swallowed by the
            # except below, and left the universe frozen while looking
            # scheduled. Importing also avoids a second pandas in RAM.
            from trading.data.universe_refresh import refresh

            result = await _asyncio.to_thread(refresh)
            if not result["ok"]:
                logger.bind(component="data").warning(
                    f"universe refresh failed: {result['reason']}"
                )
                self.alerts.warning(f"⚠️ Index membership refresh failed: {result['reason']}")
                return
            clear_cache()

            lines = []
            for name, old in before.items():
                if name not in available_universes():
                    continue
                new = {i.symbol for i in load_universe(name)}
                added, removed = new - old, old - new
                if added or removed:
                    lines.append(
                        f"{name}: +{len(added)} / -{len(removed)}"
                        + (f" (in: {', '.join(sorted(added)[:6])})" if added else "")
                        + (f" (out: {', '.join(sorted(removed)[:6])})" if removed else "")
                    )
            logger.bind(component="data").info(
                "universe refresh: " + ("; ".join(lines) if lines else "no membership changes")
            )
            # Membership changes are logged, not sent (2026-09-26): a weekly
            # list of index additions is not something the operator acts on;
            # the candidate ladder simply picks them up.
        except Exception:
            logger.bind(component="data").exception("universe refresh failed")

    async def _refresh_price_cache_async(self) -> None:
        """Top up the parquet cache for the configured universe.

        Read-through: only the missing suffix is fetched, so a normal day
        is one small request per symbol. Bounded concurrency keeps a 1-vCPU
        box usable; failures are per-symbol and never abort the pass.

        Reports staleness rather than assuming success — a refresh that
        quietly fetched nothing is the state this job exists to end.
        """
        try:
            import asyncio as _asyncio
            from datetime import timedelta as _td

            import pandas as _pd

            from trading.core.universes import load_universe

            universe = os.getenv("UNIVERSE", "sp500")
            symbols = {i.symbol.upper() for i in load_universe(universe)}
            cache = ParquetCache(settings.data_dir)
            end = datetime.now(tz=timezone.utc)
            default_start = end - _td(days=30)
            starts = {symbol: default_start for symbol in symbols}
            _add_reference_targets(symbols, starts, end=end)
            _add_conviction_targets(symbols, starts, end=end)
            # Deliberately include subjects blocking the scorecard. The
            # configured universe can be all stocks while a committee made
            # calls on SPY, QQQ or a sector ETF; refreshing only the former
            # leaves those calls ungradable forever.
            try:
                from trading.memory.store import default_store

                _add_scorecard_backfill_targets(
                    symbols,
                    starts,
                    default_store().scorecard_backfill_targets(asof=end),
                    default_start=default_start,
                )
            except Exception:
                logger.bind(component="data").exception("scorecard refresh targets unavailable")
            sem = _asyncio.Semaphore(4)

            def _one(sym: str) -> str | None:
                from trading.data.yfinance_source import YFinanceSource

                ins = Instrument(symbol=sym, asset_class=AssetClass.EQUITY)
                frame = cache.get_bars(YFinanceSource(), ins, starts[sym], end, "1D")
                if frame.empty:
                    return None
                valid = frame["close"].dropna()
                return str(valid.index.max().date()) if len(valid) else None

            async def _guarded(sym: str) -> tuple[str, str | None]:
                async with sem:
                    try:
                        return sym, await _asyncio.to_thread(_one, sym)
                    except Exception:
                        return sym, None

            tails = dict(await _asyncio.gather(*(_guarded(s) for s in sorted(symbols))))
            newest = max((last for last in tails.values() if last is not None), default=None)
            stale = sorted(
                sym
                for sym, last in tails.items()
                if last is None
                or last != newest
                or (end.date() - _pd.Timestamp(last).date()).days > 4
            )
            fresh = len(tails) - len(stale)

            from trading.runtime.portfolio_stats import _read_close

            bench = _read_close(settings.data_dir, "SPY")
            last = str(bench.index.max())[:10] if bench is not None and len(bench) else "unknown"
            age = None
            if bench is not None and len(bench):
                age = (_pd.Timestamp.now(tz="UTC").normalize() - bench.index.max().normalize()).days
            logger.bind(component="data").info(
                f"price cache refresh: {fresh}/{len(tails)} current, "
                f"{len(stale)} stale/missing, latest {newest}, last SPY bar {last}; "
                f"stale/missing symbols: {', '.join(stale) or 'none'}"
            )
            previous = getattr(self, "_last_price_refresh_stale", None)
            if stale and tuple(stale) != previous:
                self.alerts.warning(
                    f"⚠️ Price refresh: {fresh}/{len(tails)} current through {newest}; "
                    f"{len(stale)} stale/missing: {', '.join(stale[:15])}. "
                    "Unusable series are excluded from candidate preparation; "
                    "a broad coverage failure blocks planning."
                )
            self._last_price_refresh_stale = tuple(stale)
            if age is not None and age > 4:
                self.alerts.info(
                    f"⚠️ price cache still stale after refresh — newest bar {last} "
                    f"({age}d old). Ladders and grading are reading old data."
                )
        except Exception:
            logger.bind(component="data").exception("price cache refresh failed")

    def _grade_shadow(self, mem: Any) -> int:
        """Fill matured forward-return legs on the counterfactual ledger.

        Each leg carries the benchmark over the identical window. A shadow
        return without its benchmark is not a result — in a rising market
        every passed name looks like a missed opportunity — so a row whose
        benchmark cannot be computed is left ungraded rather than graded
        against nothing, and picked up on a later pass.
        """
        from trading.runtime.portfolio_stats import (
            _read_close,
            completed_session_close,
            coverage_status,
        )

        bench_symbol = "SPY"
        bench = _read_close(settings.data_dir, bench_symbol)
        if bench is None or len(bench) < 5:
            logger.bind(component="memory").warning(
                f"shadow grading skipped: no cached closes for {bench_symbol}"
            )
            return 0

        def forward_return(series: Any, ts0: datetime, leg_days: int) -> float | None:
            """Return over ``leg_days`` calendar days from the decision date.

            The tz-naive/aware mix that silently disabled prediction
            grading disabled this too, and here it failed even quieter:
            the comparison raised, the local ``except`` turned it into
            ``None``, and ``None`` is indistinguishable from "not matured
            yet". So the counterfactual ledger looked patiently unfilled
            rather than broken, for every leg, since it was built.
            """
            try:
                due = ts0 + timedelta(days=leg_days)
                base = completed_session_close(series, ts0)
                end = completed_session_close(series, due)
                if not base or end is None:
                    return None
                # A midnight-labelled daily bar can otherwise appear before
                # its session has actually finished.  Require the next bar
                # after the end session before permanently scoring a leg.
                if coverage_status(series, due, asof=datetime.now(tz=timezone.utc)) != "covered":
                    return None
                return end / base - 1.0
            except Exception:
                logger.bind(component="memory").exception("shadow forward return failed")
                return None

        filled = 0
        closes: dict[str, Any] = {}
        for leg_days, _col, _bcol in mem.SHADOW_LEGS:
            for row in mem.ungraded_shadow(leg_days):
                sym = row["symbol"]
                if sym not in closes:
                    closes[sym] = _read_close(settings.data_dir, sym)
                series = closes[sym]
                if series is None or len(series) < 5:
                    continue
                ts0 = datetime.fromtimestamp(row["ts"], tz=timezone.utc)
                ret = forward_return(series, ts0, leg_days)
                bret = forward_return(bench, ts0, leg_days)
                if ret is None or bret is None:
                    continue
                mem.grade_shadow_leg(row["id"], leg_days, ret=ret, bench=bret)
                filled += 1
        if filled:
            logger.bind(component="memory").info(f"shadow ledger: filled {filled} leg(s)")
        return filled

    async def _run_daily_summary_async(self) -> None:
        """Daily after the US close: one-glance equity P&L note.

        Reads the day's first and last snapshot from runner.db (the
        60s refresh keeps those current) — no broker call, no market
        data, so the cost is one SQL read and one Telegram message.
        Silent when there isn't enough data to say something true.
        """
        try:
            now = datetime.now(tz=timezone.utc)
            day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            bounds = await asyncio.to_thread(self.cycle.runner_store.day_equity_bounds, day_start)
            if bounds is None:
                return
            first, last = bounds
            if first <= 0:
                return
            pct = last / first - 1.0
            snap = self.cycle.runner_store.latest_snapshot()
            ccy = getattr(snap, "base_currency", None) or "USD" if snap else "USD"
            arrow, verb = ("📈", "up") if pct >= 0 else ("📉", "down")
            # Name the book explicitly. This figure is the real IBKR
            # account in its base currency; the simulated PM sleeve posts
            # USD equity into the same chat, and unlabelled the two read
            # as one number that moved.
            env_label = "live" if settings.trading_env == "live" else "paper"
            lines = [
                f"{arrow} Trading account ({env_label}) {verb} {pct:+.2%} today",
                f"Total equity: {ccy} {last:,.0f}",
            ]
            # Portfolio beta vs SPY — cache reads only; skip silently if
            # the book is flat or the cache lacks the names.
            try:
                if snap and snap.positions:
                    from trading.runtime.portfolio_stats import _read_close, portfolio_beta

                    values: dict[str, float] = {}
                    for pos in snap.positions.values():
                        s = _read_close(settings.data_dir, pos.instrument.symbol)
                        if s is not None and len(s):
                            values[pos.instrument.symbol] = float(pos.quantity) * float(s.iloc[-1])
                    result = portfolio_beta(values, settings.data_dir)
                    if result is not None:
                        beta, used = result
                        lines.append(f"Portfolio beta vs SPY: {beta:.2f} ({used} names, 12m)")
            except Exception:
                logger.bind(component="daily_summary").debug("beta computation skipped")
            self.alerts.info("\n".join(lines))
        except Exception:
            logger.bind(component="daily_summary").exception("daily summary failed")

    async def _run_market_note_async(self) -> None:
        """Weekday market-risk note: one message instead of four advisors."""
        try:
            from trading.runtime.market_note import compose_and_remember, instant_alerts

            if instant_alerts():
                return  # the monitors are messaging individually
            temperature = None
            with contextlib.suppress(Exception):
                from trading.dashboard.cockpit import market_block

                mw_path = settings.state_dir / "market_watch.json"
                mw = json.loads(mw_path.read_text()) if mw_path.exists() else None
                temperature = await asyncio.to_thread(market_block, settings.data_dir, mw)
            text = await asyncio.to_thread(
                compose_and_remember, settings.state_dir, temperature=temperature
            )
            self.alerts.info(text)
        except Exception:
            logger.bind(component="market_note").exception("market note failed")

    async def _run_macro_monitor_async(self) -> None:
        """Daily: rates/dollar/energy/BTC financial-conditions dial.
        Advisory only; failures logged and swallowed."""
        try:
            from trading.runtime.macro_monitor import poll_and_alert

            await poll_and_alert()
        except Exception:
            logger.bind(component="macro_monitor").exception("macro monitor poll failed")

    async def _run_style_advisor_async(self) -> None:
        """Weekly: rank registered strategies on trailing 3/6/9-month
        performance from the local price cache and propose a switch when
        the leader changes. Advisory only — never applies anything."""
        try:
            from trading.core.universes import load_universe
            from trading.runtime.style_advisor import poll_and_alert

            instruments = load_universe(self.config.universe)
            prices = await asyncio.to_thread(
                self.cycle._load_prices, instruments, datetime.now(tz=timezone.utc)
            )
            if prices.empty:
                logger.bind(component="style_advisor").info("price cache empty; skipping")
                return
            current = self.config.strategies[0] if self.config.strategies else None
            await poll_and_alert(prices=prices, current_strategy=current)
        except Exception:
            logger.bind(component="style_advisor").exception("style advisor poll failed")

    async def _process_pending_commands(self) -> None:
        """Every 5s: pick up Telegram-queued commands, execute them.

        Runs in a worker thread so a slow broker call doesn't block the
        event loop. APScheduler's ``max_instances=1`` guarantees a single
        instance at a time, so we never have two parallel command
        processors competing for the broker.

        Threads the risk manager through so order-submitting commands
        are halt-gated; otherwise a /halt followed by /buy would still
        submit (audit May 2026).
        """
        try:
            from trading.runtime.command_processor import process_pending

            await asyncio.to_thread(
                process_pending,
                self.broker,
                settings.state_dir,
                self.alerts,
                risk_manager=self.cycle.risk_manager,
            )
        except Exception:
            logger.bind(component="command_processor").exception("command processing failed")

        # /refresh drops a flag rather than fetching inline — a full
        # universe pass takes ~2 minutes and this job holds
        # max_instances=1, so doing it here would block /halt and
        # /flatten behind a data refresh. Hand it to the scheduler as a
        # one-off instead.
        try:
            from trading.runtime.command_processor import REFRESH_FLAG

            flag = settings.state_dir / REFRESH_FLAG
            if flag.exists():
                flag.unlink(missing_ok=True)
                if self._scheduler is not None:
                    from apscheduler.triggers.date import DateTrigger

                    self._scheduler.add_job(
                        self._refresh_price_cache_async,
                        DateTrigger(run_date=datetime.now(tz=timezone.utc)),
                        id="price_cache_refresh_now",
                        replace_existing=True,
                        max_instances=1,
                    )
                    logger.bind(component="runner").info(
                        "operator requested a price-cache refresh; scheduled now"
                    )
        except Exception:
            logger.bind(component="runner").exception("could not schedule requested refresh")

    async def _check_trigger_flag(self) -> None:
        """Off-cycle trigger watcher.

        When the bot writes ``state/trigger_now.flag`` (typically after
        a mode-change confirmation), we fire one cycle immediately,
        outside the cron schedule. The flag is consumed (deleted) before
        we run so a slow cycle doesn't get re-triggered.
        """
        from trading.core.config import settings

        flag_path = settings.state_dir / "trigger_now.flag"
        if not flag_path.exists():
            return
        try:
            payload = flag_path.read_text()
            flag_path.unlink()  # consume first — re-entry safe
            logger.bind(component="runner").info(f"off-cycle trigger fired: {payload[:120]}")
            # New structured triggers are fail-closed: only an explicit
            # ``mode=execute`` may reach the order-capable cycle.  A review
            # producer can never become executable because another process
            # happened to read the file while it was being written.  We keep
            # a narrow compatibility path for the old *bare, aware ISO
            # timestamp* flags produced before modes existed.
            review_only = True
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    mode = str(parsed.get("mode", "")).strip().lower()
                    if mode == "execute":
                        review_only = False
                    elif mode != "review":
                        logger.bind(component="runner").warning(
                            f"missing or unknown off-cycle mode {mode!r}; using review-only"
                        )
                else:
                    logger.bind(component="runner").warning(
                        "non-object off-cycle trigger payload; using review-only"
                    )
            except json.JSONDecodeError:
                legacy = payload.strip()
                try:
                    legacy_ts = datetime.fromisoformat(legacy.replace("Z", "+00:00"))
                    if legacy_ts.tzinfo is None or legacy_ts.utcoffset() is None:
                        raise ValueError("legacy timestamp is naive")
                except ValueError:
                    logger.bind(component="runner").warning(
                        "malformed off-cycle trigger; using review-only"
                    )
                else:
                    review_only = False
            if not review_only:
                await self._refresh_pm_before_manual_cycle()
            await self._run_cycle_async(review_only=review_only)
        except Exception:
            logger.bind(component="runner").exception("off-cycle trigger failed")

    @staticmethod
    def _agents_configured() -> bool:
        return os.getenv("AGENTS_ENABLED", "false").lower() in ("true", "1", "yes") and bool(
            os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")
        )

    @staticmethod
    def _pm_decision_age_h() -> float | None:
        """Hours since the last successful PM decision, or None if there is none."""
        from trading.agents.pm_signal import pm_decision_path

        try:
            raw = json.loads(pm_decision_path(settings.state_dir).read_text())
            if not isinstance(raw, dict) or not raw.get("ok"):
                return None
            ts = datetime.fromisoformat(str(raw["ts"]))
        except Exception:
            return None
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return (datetime.now(tz=timezone.utc) - ts).total_seconds() / 3600.0

    #: A debate younger than this is still about the same market.
    DEBATE_FRESH_HOURS: float = 72.0

    @staticmethod
    def _committee_age_h() -> float:
        """Hours since the last debate; infinite when there is none on file."""
        try:
            raw = json.loads((settings.state_dir / "last_committee.json").read_text())
            stamp = datetime.fromisoformat(str(raw["ts"]))
        except (OSError, ValueError, KeyError, TypeError):
            return float("inf")
        return (datetime.now(tz=timezone.utc) - stamp).total_seconds() / 3600.0

    async def _refresh_pm_before_manual_cycle(self) -> None:
        """A manual /cycle is a PM decision point, like a scheduled one.

        Why (2026-09-26). With the schedule at every second Friday, most
        cycles the operator runs are manual, on days the PM has not
        decided. The bridge refuses a PM decision older than
        AGENT_PM_SIGNAL_MAX_AGE_H (6h), so a Tuesday /cycle would have
        traded nothing from the PM and said "decision 96h old" — and the
        simulation, which rebalances only when the PM decides, would never
        have seen the operator's recycles at all.

        So: a PM decision still inside the freshness window is reused
        (the scheduled Friday one, or a /pm the operator just ran);
        otherwise the PM decides now and the cycle trades that. A PM run
        already in flight is waited for, not duplicated. A failed PM run
        does not block the cycle — the bridge then refuses the PM sleeve
        and the approval card says why.
        """
        if not self._agents_configured():
            return
        from trading.agents.pm_signal import default_max_age_h

        lock = getattr(self, "_agent_pm_lock", None)
        if lock is not None and lock.locked():
            async with lock:
                return
        age = self._pm_decision_age_h()
        if age is not None and age <= default_max_age_h():
            logger.bind(component="agent_pm").info(
                f"manual cycle reuses the PM decision from {age:.1f}h ago"
            )
            return
        stale = "none on file" if age is None else f"the last one is {age:.0f}h old"
        logger.bind(component="agent_pm").info(f"manual cycle refreshes PM first ({stale})")
        from trading.runner.cadence import on_request

        # With no schedule there is no Friday debate to lean on. Without a
        # fresh one the agents would also stop making calls, and nobody could
        # tell any more which of them is worth listening to.
        if on_request(settings) and self._committee_age_h() > self.DEBATE_FRESH_HOURS:
            await self._run_committee_async()
        try:
            await self._run_agent_pm_async()
        except Exception:
            logger.bind(component="agent_pm").exception("PM refresh before manual cycle failed")

    async def _shutdown(self) -> None:
        if self._scheduler is not None:
            self._scheduler.shutdown(wait=False)
        if self._startup_market_watch_task is not None:
            self._startup_market_watch_task.cancel()
        self.alerts.info("👋 Runner stopped — no further cycles until restart.")
        logger.bind(component="runner").info("scheduler stopped")
        try:
            self.broker.disconnect()
        except Exception:
            logger.bind(component="runner").exception("broker disconnect failed")


def _build_regime_label_fn(playbook: Any) -> Callable[[datetime], str]:
    """Build a callable that returns the current regime label.

    For ``classifier: vix``, we fit a VixRegime classifier once at runner
    construction time, cache it, and re-use across cycles. The VIX history
    is fetched lazily and re-fetched at most once per UTC day — yfinance
    is rate-limited and we don't want a heavy call every 5-minute cycle.
    """
    if playbook.classifier == "vix":
        return _vix_regime_label_fn()
    raise ValueError(
        f"playbook.classifier={playbook.classifier!r} not wired yet; only 'vix' is supported"
    )


def _vix_regime_label_fn() -> Callable[[datetime], str]:
    """Closure around a lazily-fit VixRegime + a once-per-day refresh."""
    from trading.regime.vix import DEFAULT_VIX_LABELS, VixRegime, fetch_vix_levels

    state: dict[str, Any] = {"classifier": None, "last_refresh": None, "levels": None}

    def _label(ts: datetime) -> str:
        # Refresh at most once per UTC day.
        today = ts.date()
        if state["last_refresh"] != today or state["classifier"] is None:
            levels = fetch_vix_levels(end=ts)
            classifier = VixRegime().fit(levels)
            state["classifier"] = classifier
            state["levels"] = levels
            state["last_refresh"] = today

        # Predict on the latest VIX observation; fall back to "mid_vol" if
        # the levels series happens to be empty (network blip, weekend).
        levels = state["levels"]
        if levels is None or len(levels) == 0:
            return DEFAULT_VIX_LABELS[1]
        labels = state["classifier"].predict(levels.iloc[-1:])
        label_id = int(labels.iloc[-1])
        return DEFAULT_VIX_LABELS.get(label_id, f"state_{label_id}")

    return _label
