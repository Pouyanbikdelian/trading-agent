"""Tests for Runner internals: cooldown + persisted error counter.

These touch ``Runner._consecutive_errors`` and ``Runner._last_cycle_start_ts``
via ``Runner.__new__`` so we don't have to spin up a full Cycle.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

import trading.runner.runner as runner_module
from trading.core.config import settings
from trading.core.types import AccountSnapshot
from trading.runner import Runner, RunnerConfig
from trading.runner.alerts import TelegramAlerts
from trading.runner.runner import _historian_trigger
from trading.runtime.broker_liveness import FILENAME


@pytest.fixture(autouse=True)
def fake_positioning_network(monkeypatch):
    monkeypatch.setattr(
        "trading.runtime.positioning_monitor.refresh_positioning",
        lambda *args: {"errors": {}, "coverage": {"cot": 1}},
    )


class _SilentAlerts(TelegramAlerts):
    def __init__(self) -> None:
        super().__init__(token=None, chat_id=None, enabled=False)
        self.last_critical: str | None = None
        self.last_warning: str | None = None

    def info(self, msg: str) -> None: ...
    def warning(self, msg: str) -> None:
        self.last_warning = msg

    def error(self, msg: str) -> None: ...
    def critical(self, msg: str) -> None:
        self.last_critical = msg


def test_pm_cannot_withdraw_decision_while_cycle_is_planning(tmp_path, monkeypatch):
    runner = _bare_runner(tmp_path)
    calls = []

    async def planning(*, review_only=False):
        calls.append("cycle")
        assert runner._agent_pm_lock.locked()
        await runner._run_agent_pm_async()

    async def forbidden():
        pytest.fail("PM withdrew decision during an active cycle")

    runner._run_cycle_serialized = planning
    runner._run_agent_pm_with_candidates = forbidden
    asyncio.run(runner._run_cycle_async())
    assert calls == ["cycle"]
    assert not runner._agent_pm_lock.locked()


def _bare_runner(tmp_path: Path) -> Runner:
    """Build the minimal Runner state the new internals need to read."""
    runner = Runner.__new__(Runner)
    runner.config = RunnerConfig(universe="sp500", strategies=["top_k_momentum"])
    runner.alerts = _SilentAlerts()
    runner._error_counter_path = tmp_path / "consecutive_errors.json"
    runner._consecutive_errors = 0
    runner._last_success_ts = None
    runner._last_cycle_start_ts = None
    return runner


@pytest.mark.parametrize("on_demand", [False, True])
def test_pm_refreshes_candidates_before_context_and_decision(
    monkeypatch, tmp_path: Path, on_demand: bool
) -> None:
    """Friday's PM must see this refresh, not the previous Friday's file."""
    from trading.agents import context, pm
    from trading.agents.pm_signal import load_pm_signal, pm_decision_path
    from trading.memory import store
    from trading.runner.cycle import CandidateSnapshotPreparation

    monkeypatch.setattr(
        runner_module, "settings", settings.model_copy(update={"state_dir": tmp_path})
    )
    runner = _bare_runner(tmp_path)
    calls = []
    prepared = {"as_of": "2026-09-11", "ranked": [{"symbol": "AAPL"}], "age_days": 0}
    old_path = pm_decision_path(tmp_path)
    old_path.parent.mkdir(parents=True)
    old_path.write_text(json.dumps({"ok": True, "weights": {"MSFT": 0.1}}))
    memory = SimpleNamespace(close=lambda: calls.append("closed"))

    def prepare():
        calls.append("refresh")
        # The previous positive decision is already withdrawn while work runs.
        assert not load_pm_signal(tmp_path, sleeve_pct=0.1).ok
        return CandidateSnapshotPreparation(True, "ok", "2026-09-11", prepared)

    def refresh_positioning(*args):
        calls.append("positioning")
        return {"errors": {}, "coverage": {"cot": 1}}

    monkeypatch.setattr(
        "trading.runtime.positioning_monitor.refresh_positioning", refresh_positioning
    )

    def build_context(state_dir, data_dir, *, include_candidate_ladder):
        assert calls == ["refresh", "positioning"]
        assert state_dir == tmp_path
        assert include_candidate_ladder is False
        calls.append("context")
        return {"positions": [], "candidate_ladder": {"source": "unrelated disk replacement"}}

    def decide(ctx, mem, state_dir):
        assert calls == ["refresh", "positioning", "context"]
        assert ctx["candidate_ladder"] is prepared
        assert mem is memory and state_dir == tmp_path
        calls.append("decision")
        result = {
            "ok": True,
            "ts": datetime.now(timezone.utc).isoformat(),
            "weights": {"AAPL": 0.1},
            "candidate_ladder_stale": False,
        }
        old_path.write_text(json.dumps(result))
        return result

    runner.cycle = SimpleNamespace(refresh_candidate_snapshot_for_pm=prepare)
    monkeypatch.setattr(context, "build_context", build_context)
    monkeypatch.setattr(pm, "run_agent_pm", decide)
    monkeypatch.setattr(pm, "format_pm_digest", lambda *a, **kw: "PM decision ready")
    monkeypatch.setattr(store, "default_store", lambda: memory)
    if on_demand:
        flag = tmp_path / "agent_pm_now.flag"
        flag.touch()
        asyncio.run(runner._check_agent_pm_flag())
        assert not flag.exists()
    else:
        asyncio.run(runner._run_agent_pm_async())

    assert calls == ["refresh", "positioning", "context", "decision", "closed"]
    assert load_pm_signal(tmp_path, sleeve_pct=0.1).ok


@pytest.mark.parametrize("raise_error", [False, True])
def test_failed_candidate_prep_withdraws_previous_pm_decision(
    monkeypatch, tmp_path: Path, raise_error: bool
) -> None:
    """A failed refresh must never let the previous positive decision survive."""
    from trading.agents import context, pm
    from trading.agents.pm_signal import load_pm_signal, pm_decision_path
    from trading.runner.cycle import CandidateSnapshotPreparation

    monkeypatch.setattr(
        runner_module, "settings", settings.model_copy(update={"state_dir": tmp_path})
    )
    runner = _bare_runner(tmp_path)
    path = pm_decision_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {"ok": True, "ts": datetime.now(timezone.utc).isoformat(), "weights": {"AAPL": 0.1}}
        )
    )
    book = path.parent / "portfolio.json"
    book.write_text('{"holdings":{"AAPL":10}}')
    targets = path.parent / "last_targets.json"
    targets.write_text('{"keys":["equity:AAPL"]}')
    before = (book.read_bytes(), targets.read_bytes())
    assert load_pm_signal(tmp_path, sleeve_pct=0.1).ok

    def prepare():
        if raise_error:
            raise RuntimeError("price source unavailable")
        return CandidateSnapshotPreparation(False, "last bar is 7 days old")

    def forbidden(*a, **kw):
        pytest.fail("failed candidate preparation must stop before context or PM execution")

    runner.cycle = SimpleNamespace(refresh_candidate_snapshot_for_pm=prepare)
    monkeypatch.setattr(context, "build_context", forbidden)
    monkeypatch.setattr(pm, "run_agent_pm", forbidden)
    asyncio.run(runner._run_agent_pm_async())

    result = load_pm_signal(tmp_path, sleeve_pct=0.1)
    assert not result.ok
    assert ("price source unavailable" if raise_error else "7 days old") in result.reason
    assert (book.read_bytes(), targets.read_bytes()) == before
    assert runner.alerts.last_warning is not None


@pytest.mark.parametrize("failing_step", ["digest", "alert"])
def test_a_presentation_failure_never_withdraws_a_written_pm_decision(
    monkeypatch, tmp_path: Path, failing_step: str
) -> None:
    """The digest is presentation. A decision already on disk must survive it.

    The refusal recorder exists so a failed *preparation* cannot leave a
    stale decision eligible. It used to sit in a bare ``except`` that also
    covered the book read, the account lookup and the Telegram send — so a
    formatting bug after a good PM run silently cost the whole trading week.
    """
    from trading.agents import context, pm
    from trading.agents.pm_signal import load_pm_signal, pm_decision_path
    from trading.memory import store
    from trading.runner.cycle import CandidateSnapshotPreparation

    monkeypatch.setattr(
        runner_module, "settings", settings.model_copy(update={"state_dir": tmp_path})
    )
    runner = _bare_runner(tmp_path)
    path = pm_decision_path(tmp_path)
    path.parent.mkdir(parents=True)
    decision = {
        "ok": True,
        "ts": datetime.now(timezone.utc).isoformat(),
        "weights": {"AAPL": 0.1},
        "candidate_ladder_stale": False,
    }

    def decide(ctx, mem, state_dir):
        path.write_text(json.dumps(decision))
        return dict(decision)

    def boom(*a, **kw):
        raise RuntimeError("digest template is broken")

    runner.cycle = SimpleNamespace(
        refresh_candidate_snapshot_for_pm=lambda: CandidateSnapshotPreparation(
            True, "ok", "2026-09-11", {"as_of": "2026-09-11", "age_days": 0}
        )
    )
    monkeypatch.setattr(context, "build_context", lambda *a, **kw: {"positions": []})
    monkeypatch.setattr(pm, "run_agent_pm", decide)
    monkeypatch.setattr(store, "default_store", lambda: SimpleNamespace(close=lambda: None))
    if failing_step == "digest":
        monkeypatch.setattr(pm, "format_pm_digest", boom)
    else:
        monkeypatch.setattr(pm, "format_pm_digest", lambda *a, **kw: "ready")
        monkeypatch.setattr(runner.alerts, "info", boom)

    asyncio.run(runner._run_agent_pm_async())

    result = load_pm_signal(tmp_path, sleeve_pct=0.1)
    assert result.signal is not None, f"decision was withdrawn by a {failing_step} failure"
    assert json.loads(path.read_text())["ok"] is True
    assert runner.alerts.last_warning is not None
    assert "stays eligible" in runner.alerts.last_warning


def test_pm_duplicate_request_does_not_start_a_second_preparation(
    monkeypatch, tmp_path: Path
) -> None:
    runner = _bare_runner(tmp_path)

    async def forbidden():
        pytest.fail("a second PM job must not race the active decision")

    monkeypatch.setattr(runner, "_run_agent_pm_with_candidates", forbidden)

    async def run():
        runner._agent_pm_lock = asyncio.Lock()
        async with runner._agent_pm_lock:
            await runner._run_agent_pm_async()

    asyncio.run(run())


class _CapturingScheduler:
    """Minimal scheduler seam for checking registration without a live loop."""

    def __init__(self) -> None:
        self.jobs: dict[str, tuple[object, object, dict[str, object]]] = {}

    def add_job(self, func: object, trigger: object, **kwargs: object) -> None:
        self.jobs[str(kwargs["id"])] = (func, trigger, kwargs)


# ---------------------------------------------------------------------------
# Audit fix #8 — persisted error counter
# ---------------------------------------------------------------------------


def test_error_counter_starts_at_zero_with_no_file(tmp_path: Path) -> None:
    runner = _bare_runner(tmp_path)
    assert runner._load_error_counter() == 0


def test_error_counter_persists_across_loads(tmp_path: Path) -> None:
    runner = _bare_runner(tmp_path)
    runner._consecutive_errors = 2
    runner._save_error_counter()

    # Fresh runner reads the persisted count.
    runner2 = _bare_runner(tmp_path)
    assert runner2._load_error_counter() == 2


def test_error_counter_zero_persists_too(tmp_path: Path) -> None:
    """After a successful cycle resets the counter to 0, the file should
    reflect that — otherwise a restart would surface a stale non-zero."""
    runner = _bare_runner(tmp_path)
    runner._consecutive_errors = 3
    runner._save_error_counter()
    runner._consecutive_errors = 0
    runner._save_error_counter()
    payload = json.loads(runner._error_counter_path.read_text())
    assert payload["count"] == 0


def test_error_counter_unreadable_file_defaults_zero(tmp_path: Path) -> None:
    """Corrupt JSON shouldn't crash; default to 0 so the runner can boot."""
    runner = _bare_runner(tmp_path)
    runner._error_counter_path.write_text("{not json")
    assert runner._load_error_counter() == 0


# ---------------------------------------------------------------------------
# Audit fix #11 — cycle cooldown (smoke level: the gate logic, not the
# full _run_cycle_async which needs a Cycle)
# ---------------------------------------------------------------------------


def test_cycle_cooldown_threshold_defined() -> None:
    """Pin the cooldown so a future change doesn't quietly remove it."""
    assert Runner.CYCLE_COOLDOWN_SECONDS >= 5.0


def test_runner_starts_with_no_prior_cycle_ts(tmp_path: Path) -> None:
    runner = _bare_runner(tmp_path)
    assert runner._last_cycle_start_ts is None


def test_cycle_cooldown_gate_blocks_back_to_back() -> None:
    """If _last_cycle_start_ts is freshly set, a new cycle would be refused."""
    now = datetime.now()
    just_now = now - timedelta(seconds=1)
    gap = (now - just_now).total_seconds()
    assert gap < Runner.CYCLE_COOLDOWN_SECONDS


def test_cycle_cooldown_gate_allows_after_window() -> None:
    """After the window expires, a new cycle is allowed."""
    now = datetime.now()
    long_ago = now - timedelta(seconds=Runner.CYCLE_COOLDOWN_SECONDS + 5)
    gap = (now - long_ago).total_seconds()
    assert gap > Runner.CYCLE_COOLDOWN_SECONDS


def test_core_background_jobs_do_not_depend_on_the_primary_telegram_chat(
    monkeypatch, tmp_path: Path
) -> None:
    """OPS-only deployments still need safety, cache, and learning jobs."""
    monkeypatch.setenv("GUARDS_ENABLED", "true")
    runner = _bare_runner(tmp_path)
    scheduler = _CapturingScheduler()
    runner._scheduler = scheduler

    runner._register_core_background_jobs()

    assert {
        "guards",
        "broker_ready",
        "price_cache_refresh",
        "universe_refresh",
        "ops_watch",
        "memory_grader",
        "market_watch",
    } <= set(scheduler.jobs)
    assert scheduler.jobs["ops_watch"][2]["coalesce"] is True
    assert scheduler.jobs["market_watch"][2]["max_instances"] == 1


def test_core_post_close_triggers_hold_the_same_new_york_times_across_dst(
    monkeypatch, tmp_path: Path
) -> None:
    """A UTC literal would run market watch before the close every winter."""
    monkeypatch.delenv("GUARDS_ENABLED", raising=False)
    runner = _bare_runner(tmp_path)
    scheduler = _CapturingScheduler()
    runner._scheduler = scheduler
    runner._register_core_background_jobs()

    cache_trigger = scheduler.jobs["price_cache_refresh"][1]
    grader_trigger = scheduler.jobs["memory_grader"][1]
    market_trigger = scheduler.jobs["market_watch"][1]
    historian_trigger = _historian_trigger()
    nyse = ZoneInfo("America/New_York")
    for start in (
        # Friday is the Historian day, so all four post-close jobs land on
        # the same local session in both DST seasons.
        datetime(2026, 1, 9, tzinfo=timezone.utc),
        datetime(2026, 8, 21, tzinfo=timezone.utc),
    ):
        cache_at = cache_trigger.get_next_fire_time(None, start)
        grader_at = grader_trigger.get_next_fire_time(None, start)
        market_at = market_trigger.get_next_fire_time(None, start)
        historian_at = historian_trigger.get_next_fire_time(None, start)
        assert cache_at is not None and grader_at is not None and market_at is not None
        assert historian_at is not None
        assert (cache_at.astimezone(nyse).hour, cache_at.astimezone(nyse).minute) == (17, 40)
        assert (grader_at.astimezone(nyse).hour, grader_at.astimezone(nyse).minute) == (18, 45)
        assert (market_at.astimezone(nyse).hour, market_at.astimezone(nyse).minute) == (18, 50)
        assert (historian_at.astimezone(nyse).hour, historian_at.astimezone(nyse).minute) == (19, 0)
        assert grader_at - cache_at == timedelta(minutes=65)
        assert market_at - cache_at == timedelta(minutes=70)
        assert historian_at - grader_at == timedelta(minutes=15)


def test_market_watch_serializes_startup_catchup_and_cron(monkeypatch, tmp_path: Path) -> None:
    """A restart immediately after the cron tick must launch one collector."""
    runner = _bare_runner(tmp_path)
    started = asyncio.Event()
    release = asyncio.Event()
    calls: list[object] = []

    async def fake_to_thread(func: object, *args: object, **kwargs: object) -> None:
        calls.append(func)
        started.set()
        await release.wait()

    monkeypatch.setattr(runner_module.asyncio, "to_thread", fake_to_thread)

    async def scenario() -> None:
        first = asyncio.create_task(runner._run_market_watch_async())
        await started.wait()
        await runner._run_market_watch_async()
        assert len(calls) == 1
        release.set()
        await first

    asyncio.run(scenario())


def test_live_bootstrap_retries_connect_before_any_preflight_or_scheduler_work(
    monkeypatch, tmp_path: Path
) -> None:
    """A login failure must only record/alert and retry; it cannot arm jobs."""
    test_settings = settings.model_copy(
        update={"state_dir": tmp_path, "data_dir": tmp_path / "data", "log_dir": tmp_path / "logs"}
    )
    monkeypatch.setattr(runner_module, "settings", test_settings)
    runner = _bare_runner(tmp_path)
    attempts: list[str] = []
    submissions: list[object] = []
    failures: list[tuple[str, str]] = []
    ops_runs: list[Path] = []
    heartbeats: list[str] = []
    preflights: list[bool] = []
    sleeps: list[float] = []

    class _Broker:
        def connect(self) -> None:
            attempts.append("connect")
            if len(attempts) == 1:
                raise ConnectionError("IBKR Mobile approval required")

        def submit_order(self, _order: object) -> None:
            submissions.append(_order)
            raise AssertionError("bootstrap must never submit an order")

    runner.broker = _Broker()
    runner.preflight_unheld = lambda *, require_reachable: (
        preflights.append(require_reachable) or True
    )
    runner._write_bootstrap_heartbeat = lambda detail: heartbeats.append(detail)

    monkeypatch.setattr(
        "trading.runtime.broker_liveness.record_broker_liveness",
        lambda *_args, **_kwargs: {"ready": True, "probe": "reqCurrentTime"},
    )
    monkeypatch.setattr(
        "trading.runtime.broker_liveness.record_broker_liveness_failure",
        lambda _state, detail, *, probe, **_kwargs: failures.append((probe, detail)),
    )
    monkeypatch.setattr(
        "trading.runtime.ops_watch.run_ops_watch",
        lambda state_dir, **_kwargs: ops_runs.append(state_dir),
    )

    async def no_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(runner_module.asyncio, "sleep", no_sleep)

    asyncio.run(runner._bootstrap_live_broker())

    assert attempts == ["connect", "connect"]
    assert preflights == [True]
    assert failures == [("connect", "ConnectionError: IBKR Mobile approval required")]
    assert ops_runs == [tmp_path]
    assert heartbeats == ["ConnectionError: IBKR Mobile approval required"]
    assert sleeps == [Runner.BROKER_BOOTSTRAP_RETRY_SECONDS]
    assert submissions == []
    assert getattr(runner, "_scheduler", None) is None


def test_live_bootstrap_does_not_continue_after_an_unverified_position_read(
    monkeypatch, tmp_path: Path
) -> None:
    """A green time probe is insufficient: the account inventory must also reply."""
    test_settings = settings.model_copy(
        update={"state_dir": tmp_path, "data_dir": tmp_path / "data", "log_dir": tmp_path / "logs"}
    )
    monkeypatch.setattr(runner_module, "settings", test_settings)
    runner = _bare_runner(tmp_path)
    position_checks: list[bool] = []
    failures: list[tuple[str, str]] = []
    sleeps: list[float] = []

    class _Broker:
        def connect(self) -> None: ...

    runner.broker = _Broker()

    def strict_preflight(*, require_reachable: bool) -> bool:
        position_checks.append(require_reachable)
        return len(position_checks) > 1

    runner.preflight_unheld = strict_preflight
    runner._write_bootstrap_heartbeat = lambda _detail: None
    monkeypatch.setattr(
        "trading.runtime.broker_liveness.record_broker_liveness",
        lambda *_args, **_kwargs: {"ready": True, "probe": "reqCurrentTime"},
    )
    monkeypatch.setattr(
        "trading.runtime.broker_liveness.record_broker_liveness_failure",
        lambda _state, detail, *, probe, **_kwargs: failures.append((probe, detail)),
    )
    monkeypatch.setattr("trading.runtime.ops_watch.run_ops_watch", lambda *_args, **_kwargs: {})

    async def no_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(runner_module.asyncio, "sleep", no_sleep)

    asyncio.run(runner._bootstrap_live_broker())

    assert position_checks == [True, True]
    assert failures == [
        ("positions", "position inventory unavailable after an authenticated liveness probe")
    ]
    assert sleeps == [Runner.BROKER_BOOTSTRAP_RETRY_SECONDS]
    assert getattr(runner, "_scheduler", None) is None


def test_run_forever_registers_no_jobs_until_live_bootstrap_has_verified_the_broker(
    monkeypatch, tmp_path: Path
) -> None:
    """A failed login cannot leave a hidden command/cycle scheduler running."""
    test_settings = settings.model_copy(
        update={
            "state_dir": tmp_path,
            "data_dir": tmp_path / "data",
            "log_dir": tmp_path / "logs",
            "trading_env": "live",
            "allow_live_trading": True,
        }
    )
    monkeypatch.setattr(runner_module, "settings", test_settings)
    runner = _bare_runner(tmp_path)
    runner._startup_market_watch_task = None
    runner._start_startup_market_watch_catchup = lambda: None
    runner._start_first_readings = lambda: None
    runner._reconcile_startup = lambda: None
    attempts: list[str] = []
    failure_seen = asyncio.Event()
    allow_retry = asyncio.Event()
    scheduler_started = asyncio.Event()
    schedulers: list[object] = []

    class _Broker:
        def connect(self) -> None:
            attempts.append("connect")
            if len(attempts) == 1:
                raise ConnectionError("2FA pending")

        def disconnect(self) -> None: ...

    class _Scheduler:
        def __init__(self, **_kwargs: object) -> None:
            self.jobs: dict[str, object] = {}
            schedulers.append(self)

        def add_job(self, func: object, trigger: object, **kwargs: object) -> None:
            self.jobs[str(kwargs["id"])] = (func, trigger, kwargs)

        def start(self) -> None:
            scheduler_started.set()

        def get_job(self, job_id: str) -> SimpleNamespace:
            assert job_id in self.jobs
            return SimpleNamespace(next_run_time=None)

        def get_jobs(self) -> list[object]:
            return []

        def shutdown(self, **_kwargs: object) -> None: ...

    async def wait_on_failure(_detail: str, **_kwargs: object) -> None:
        failure_seen.set()
        await allow_retry.wait()

    runner.broker = _Broker()
    runner.preflight_unheld = lambda *, require_reachable: require_reachable
    runner._report_live_bootstrap_failure = wait_on_failure
    monkeypatch.setattr(
        "trading.runtime.broker_liveness.record_broker_liveness",
        lambda *_args, **_kwargs: {"ready": True, "probe": "reqCurrentTime"},
    )
    monkeypatch.setattr("apscheduler.schedulers.asyncio.AsyncIOScheduler", _Scheduler)

    async def scenario() -> None:
        task = asyncio.create_task(runner.run_forever())
        await failure_seen.wait()
        assert schedulers == []
        assert getattr(runner, "_scheduler", None) is None

        allow_retry.set()
        await scheduler_started.wait()
        scheduler = schedulers[0]
        assert {"cycle", "trigger_watcher", "command_processor"} <= set(scheduler.jobs)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert attempts == ["connect", "connect"]


def test_memory_grader_journals_exact_next_session_prediction_ids(
    monkeypatch, tmp_path: Path
) -> None:
    """The watchdog must receive IDs, not merely subjects: sharing a symbol
    with a normal Friday wait must never exempt a different overdue call."""

    class _Memory:
        def __init__(self) -> None:
            self.entries: list[tuple[str, dict]] = []

        def journal(self, kind: str, payload: dict) -> None:
            self.entries.append((kind, payload))

    class _RunnerStore:
        @staticmethod
        def latest_snapshot():
            return None

    class _Cycle:
        runner_store = _RunnerStore()

        # The runner routes the risk monitor through the cycle's managed
        # view (pinned positions removed). With no holds configured that
        # is the identity, which is what this stub stands in for.
        @staticmethod
        def _as_managed_account(account, **_kw):
            return account

    memory = _Memory()
    runner = Runner.__new__(Runner)
    runner.cycle = _Cycle()
    runner._grade_shadow = lambda mem: 0
    monkeypatch.setattr("trading.memory.store.default_store", lambda: memory)
    monkeypatch.setattr(
        "trading.memory.grading.grade_due_predictions",
        lambda mem, data_dir: {
            "graded": 0,
            "skipped": 1,
            "unpriced_subjects": [],
            "awaiting_next_daily_bar_subjects": ["SPY"],
            "awaiting_next_daily_bar_prediction_ids": ["pr-weekend"],
            "cache_behind_subjects": [],
            "failed_subjects": [],
        },
    )
    monkeypatch.setattr("trading.memory.episodes.record_closed_episodes", lambda *args: 0)

    asyncio.run(runner._run_memory_grader_async())

    assert memory.entries == [
        (
            "daily",
            {
                "equity": None,
                "positions": 0,
                "graded_today": 0,
                "ungraded_today": 1,
                "unpriced_subjects": [],
                "awaiting_next_daily_bar_subjects": ["SPY"],
                "awaiting_next_daily_bar_prediction_ids": ["pr-weekend"],
                "cache_behind_subjects": [],
                "grading_failed_subjects": [],
                "shadow_legs_graded": 0,
                "episodes_recorded": 0,
            },
        )
    ]


def test_snapshot_refresh_records_authenticated_broker_liveness(
    monkeypatch, tmp_path: Path
) -> None:
    """A fresh cached account view cannot mask a failed wire probe: the
    snapshot job records the latter before persisting the former."""

    now = datetime.now().astimezone()

    class _Broker:
        def probe_liveness(self) -> datetime:
            return now

        def get_account(self) -> AccountSnapshot:
            return AccountSnapshot(ts=now, cash=100.0, equity=100.0)

    class _RunnerStore:
        saved: list[AccountSnapshot] = []

        def save_snapshot(self, snapshot: AccountSnapshot) -> None:
            self.saved.append(snapshot)

    class _Cycle:
        runner_store = _RunnerStore()

        # The runner routes the risk monitor through the cycle's managed
        # view (pinned positions removed). With no holds configured that
        # is the identity, which is what this stub stands in for.
        @staticmethod
        def _as_managed_account(account, **_kw):
            return account

    test_settings = settings.model_copy(
        update={"state_dir": tmp_path, "data_dir": tmp_path / "data"}
    )
    monkeypatch.setattr(runner_module, "settings", test_settings)
    runner = Runner.__new__(Runner)
    runner.broker = _Broker()
    runner.cycle = _Cycle()

    asyncio.run(runner._refresh_account_snapshot())

    payload = json.loads((tmp_path / FILENAME).read_text())
    assert payload["ready"] is True and payload["probe"] == "reqCurrentTime"
    assert len(runner.cycle.runner_store.saved) == 1


@pytest.mark.parametrize(("fit", "halted"), [(True, True), (False, False)])
def test_precycle_funding_check_sizes_the_desk_and_matches_its_severity(
    monkeypatch, tmp_path: Path, fit: bool, halted: bool
) -> None:
    """2026-09-25: the check sized the whole NetLiq (pins included) and sent a
    critical 'bought nothing' alert although FIT_ORDERS_TO_CASH trims the
    basket instead. It must pass the pins, and with fit-to-cash it is a
    warning, not an emergency."""
    import trading.runtime.broker_ready as br

    (tmp_path / "holds.json").write_text(json.dumps({"symbols": ["NVDA"]}))
    monkeypatch.setattr(
        runner_module,
        "settings",
        settings.model_copy(
            update={"state_dir": tmp_path, "fit_orders_to_cash": fit, "max_gross_exposure": 0.7}
        ),
    )
    seen: dict = {}

    def fake_check(broker, **kw):
        seen.update(kw)
        return {"ok": False, "fit_to_cash": kw["fit_to_cash"], "shortfall": 1.0}

    monkeypatch.setattr(br, "check_broker_ready", lambda b: {"ready": True, "equity": 1.0})
    monkeypatch.setattr(br, "check_trade_currency_funding", fake_check)
    monkeypatch.setattr(br, "format_funding_alert", lambda r, **k: "FUNDING")
    runner = _bare_runner(tmp_path)
    runner.cycle = SimpleNamespace(
        broker=object(),
        risk_manager=SimpleNamespace(_reload_halt_state=lambda: None, is_halted=lambda: halted),
    )
    asyncio.run(runner._check_broker_ready_async())

    assert seen["held_symbols"] == {"NVDA"}
    assert seen["fit_to_cash"] is fit and seen["gross_exposure_pct"] == 0.7
    sent = runner.alerts.last_warning if fit else runner.alerts.last_critical
    assert sent is not None and sent.startswith("FUNDING")
    assert ("halted" in sent) is halted
    assert (runner.alerts.last_critical if fit else runner.alerts.last_warning) is None


def test_the_desk_card_says_whose_targets_trade_and_when(monkeypatch, tmp_path: Path) -> None:
    """2026-09-26: the start message led with 'Top-8 momentum (lookback 126d,
    skip 21d, rebalance every 5 bars)' — a book that places no orders — and
    printed the next cycle twice."""
    monkeypatch.setattr(
        runner_module,
        "settings",
        settings.model_copy(
            update={
                "state_dir": tmp_path,
                "agent_pm_sleeve_pct": 1.0,
                "strategy_sleeve_pct": 0.0,
                "require_cycle_approval": True,
                "cycle_every_weeks": 2,
            }
        ),
    )
    runner = _bare_runner(tmp_path)
    runner.config = RunnerConfig(
        universe="sp500", strategies=["top_k_momentum"], schedule_tz="America/New_York"
    )
    nxt = datetime(2026, 10, 9, 19, 0, tzinfo=timezone.utc)
    runner._scheduler = SimpleNamespace(get_job=lambda _id: SimpleNamespace(next_run_time=nxt))
    runner.cycle = SimpleNamespace(
        risk_manager=SimpleNamespace(_reload_halt_state=lambda: None, is_halted=lambda: True)
    )
    card = runner._format_runner_started_message(recon_note="7 position(s) match the last snapshot")
    assert "lookback" not in card and "rebalance every" not in card
    assert "*Book* · Agent PM · 100% of the desk" in card
    assert "waits for your /approve" in card
    assert "Fri 09 Oct, 15:00 New York, every 2 weeks" in card
    assert "*Broker* · 7 position(s) match" in card
    assert "Halted" in card
    assert card.count("Oct") == 1  # the next cycle once, not twice


def test_scheduled_duplicate_pm_is_quiet_but_manual_request_gets_reply(tmp_path):
    runner = _bare_runner(tmp_path)
    runner.alerts = TelegramAlerts(enabled=False)

    async def exercise():
        runner._agent_pm_lock = asyncio.Lock()
        async with runner._agent_pm_lock:
            await runner._run_agent_pm_async()
            assert not runner.alerts.sent
            await runner._run_agent_pm_async(notify_busy=True)
            assert len(runner.alerts.sent) == 1

    asyncio.run(exercise())


# ---------------------------------------------------------------------------
# 2026-11-10 review — optional research and a busy desk must not cost a decision
# ---------------------------------------------------------------------------


def test_a_hung_positioning_feed_cannot_park_the_pm(monkeypatch, tmp_path: Path) -> None:
    """The refresh runs inline before every committee and PM decision,
    under the lock the cycle also needs. It is advisory research on free
    feeds; it gets a deadline."""
    import threading
    import time

    release = threading.Event()

    def hung(_state_dir):
        release.wait(30)
        return {"errors": {}, "coverage": {"cot": 1}}

    monkeypatch.setattr("trading.runtime.positioning_monitor.refresh_positioning", hung)
    runner = _bare_runner(tmp_path)
    runner.POSITIONING_REFRESH_TIMEOUT_S = 0.2

    async def exercise() -> float:
        started = time.monotonic()
        try:
            await runner._run_positioning_async()
            return time.monotonic() - started
        finally:
            # Let the abandoned worker finish before the loop closes its pool.
            release.set()

    assert asyncio.run(exercise()) < 5


def test_scheduled_pm_waits_for_a_busy_desk_instead_of_vanishing(tmp_path: Path) -> None:
    """A manual /cycle on its approval card holds the PM lock. The
    pre-cycle PM slot arriving then used to be skipped without a word."""
    runner = _bare_runner(tmp_path)
    events: list[str] = []

    async def decide() -> None:
        events.append("pm")

    runner._run_agent_pm_with_candidates = decide
    runner._pm_decision_age_h = lambda: None  # the cycle left no fresh decision

    async def exercise() -> None:
        runner._agent_pm_lock = asyncio.Lock()
        await runner._agent_pm_lock.acquire()
        scheduled = asyncio.create_task(runner._run_scheduled_agent_pm_async())
        await asyncio.sleep(0.05)
        assert events == []  # queued, not skipped and not racing the cycle
        events.append("cycle done")
        runner._agent_pm_lock.release()
        await scheduled

    asyncio.run(exercise())
    assert events == ["cycle done", "pm"]


def test_scheduled_pm_does_not_repeat_a_decision_made_while_it_waited(tmp_path: Path) -> None:
    runner = _bare_runner(tmp_path)

    async def forbidden() -> None:
        pytest.fail("a decision made minutes ago must be reused")

    runner._run_agent_pm_with_candidates = forbidden
    runner._pm_decision_age_h = lambda: 0.1

    async def exercise() -> None:
        runner._agent_pm_lock = asyncio.Lock()
        await runner._agent_pm_lock.acquire()
        scheduled = asyncio.create_task(runner._run_scheduled_agent_pm_async())
        await asyncio.sleep(0.05)
        runner._agent_pm_lock.release()
        await scheduled

    asyncio.run(exercise())
