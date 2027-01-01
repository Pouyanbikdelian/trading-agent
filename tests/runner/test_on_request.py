"""A desk that runs when the owner asks, and the free watchers around it."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

import trading.runner.runner as runner_module
from trading.core.config import settings
from trading.runner import Runner, RunnerConfig
from trading.runner.alerts import TelegramAlerts
from trading.runner.cadence import Never, cadence_from, describe, gate, in_cycle_week, on_request

NOW = datetime(2026, 12, 31, 20, tzinfo=timezone.utc)


class Phone(TelegramAlerts):
    """Collects what the owner would have read."""

    def __init__(self) -> None:
        super().__init__(token=None, chat_id=None, enabled=False)
        self.read: list[str] = []

    def info(self, msg: str) -> None:
        self.read.append(msg)

    warning = error = critical = info


@pytest.fixture
def runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Runner:
    changed = settings.model_copy(
        update={"state_dir": tmp_path, "data_dir": tmp_path / "data", "cycle_every_weeks": 0}
    )
    monkeypatch.setattr(runner_module, "settings", changed)
    monkeypatch.setattr("trading.core.config.settings", changed)
    r = Runner.__new__(Runner)
    r.config = RunnerConfig(
        universe="sp500",
        strategies=["top_k_momentum"],
        schedule_cron="0 15 * * FRI",
        schedule_tz="America/New_York",
    )
    r.alerts = Phone()
    return r


class TestNoSchedule:
    def test_zero_weeks_means_never(self) -> None:
        cron = CronTrigger.from_crontab("0 15 * * FRI", timezone="America/New_York")
        idle = gate(cron, every_weeks=0, anchor=None, tz="America/New_York")
        assert isinstance(idle, Never) and idle.get_next_fire_time(None, NOW) is None
        assert not in_cycle_week(NOW, every_weeks=0, anchor=None)
        assert cadence_from(SimpleNamespace(cycle_every_weeks=0))[0] == 0
        assert on_request(SimpleNamespace(cycle_every_weeks=0))
        assert not on_request(SimpleNamespace(cycle_every_weeks=2))
        assert not on_request(SimpleNamespace())
        assert "only" in describe(0, None, "UTC")

    def test_an_idle_job_is_registered_and_never_runs(self) -> None:
        """A missing trigger would have run it at once (APScheduler's rule)."""
        ran: list[int] = []

        async def main() -> Any:
            scheduler = AsyncIOScheduler(timezone="UTC")
            scheduler.add_job(lambda: ran.append(1), Never(), id="cycle")
            scheduler.start()
            await asyncio.sleep(0.05)
            job = scheduler.get_job("cycle")
            scheduler.shutdown(wait=False)
            return job

        job = asyncio.run(main())
        assert job is not None and job.next_run_time is None and ran == []

    def test_the_runner_gates_every_cycle_job_with_it(self, runner: Runner) -> None:
        cron = CronTrigger.from_crontab("0 15 * * FRI", timezone="America/New_York")
        assert isinstance(runner._cadence_gate(cron), Never)

    def test_the_watchdog_does_not_miss_cycles_nobody_planned(self) -> None:
        from trading.runtime.cycle_watch import check_missed_cycle

        args = {"cron": "0 15 * * FRI", "tz": "America/New_York", "now": NOW}
        assert check_missed_cycle([], **args, every_weeks=1) is not None
        assert check_missed_cycle([], **args, every_weeks=0) is None


class TestCycleOnRequest:
    def order(self, runner: Runner, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        calls: list[str] = []

        async def committee() -> None:
            calls.append("debate")

        async def pm(**_: Any) -> None:
            calls.append("pm")

        monkeypatch.setattr(runner, "_agents_configured", lambda: True, raising=False)
        monkeypatch.setattr(runner, "_pm_decision_age_h", lambda: 300.0, raising=False)
        runner._run_committee_async = committee  # type: ignore[method-assign]
        runner._run_agent_pm_async = pm  # type: ignore[method-assign]
        asyncio.run(runner._refresh_pm_before_manual_cycle())
        return calls

    def debate(self, state: Path, hours: float) -> None:
        stamp = datetime.now(tz=timezone.utc) - timedelta(hours=hours)
        (state / "last_committee.json").write_text(json.dumps({"ts": stamp.isoformat()}))

    def test_an_old_debate_is_held_again_first(
        self, runner: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.debate(tmp_path, 200)
        assert self.order(runner, monkeypatch) == ["debate", "pm"]

    def test_a_fresh_debate_is_used(
        self, runner: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.debate(tmp_path, 10)
        assert self.order(runner, monkeypatch) == ["pm"]

    def test_a_scheduled_desk_keeps_its_own_debates(
        self, runner: Runner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        weekly = runner_module.settings.model_copy(update={"cycle_every_weeks": 2})
        monkeypatch.setattr(runner_module, "settings", weekly)
        assert self.order(runner, monkeypatch) == ["pm"]


class TestWatchers:
    def test_they_are_registered(self, runner: Runner) -> None:
        jobs: dict[str, Any] = {}
        runner._scheduler = SimpleNamespace(  # type: ignore[assignment]
            add_job=lambda func, trigger, **kw: jobs.__setitem__(kw["id"], trigger)
        )
        runner._register_core_background_jobs()
        for name in (
            "holdings_news",
            "event_odds",
            "market_signal",
            "conviction_scan",
            "operator_requests",
        ):
            assert jobs[name].get_next_fire_time(None, NOW) is not None

    def test_risk_ahead_reaches_the_phone(
        self, runner: Runner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        state = {
            "risk": True,
            "since": "2026-11-23",
            "as_of": "2026-12-31",
            "phase": "nervous",
            "sp": 7234.0,
            "average": 7383.0,
            "clear_above": 7457.0,
            "vix": 20.0,
            "realised": 21.0,
            "alerts": ["risk"],
        }
        monkeypatch.setattr("trading.runtime.market_signal.run", lambda s: state)
        asyncio.run(runner._run_market_signal_async())
        assert len(runner.alerts.read) == 1 and "Risk ahead" in runner.alerts.read[0]

    def test_a_broken_watcher_does_not_take_the_runner_down(
        self, runner: Runner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(*_: Any, **__: Any) -> None:
            raise ConnectionError

        monkeypatch.setattr("trading.runtime.market_signal.run", broken)
        monkeypatch.setattr("trading.runtime.event_odds.run", broken)
        monkeypatch.setattr("trading.runtime.holdings_news.run_holdings_news", broken)
        monkeypatch.setattr("trading.data.fundamentals_source.ensure_fundamentals", broken)
        for job in (
            runner._run_market_signal_async,
            runner._run_event_odds_async,
            runner._run_holdings_news_async,
        ):
            asyncio.run(job())
        assert runner.alerts.read == []

    def test_phone_requests_are_picked_up_once(
        self, runner: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        done: list[str] = []

        async def news(*, force: bool = False) -> None:
            done.append(f"news force={force}")

        def check(symbol: str, state: Path, data: Path) -> str:
            if symbol == "BAD":
                raise ValueError
            done.append(symbol)
            return f"checked {symbol}"

        runner._run_holdings_news_async = news  # type: ignore[method-assign]
        monkeypatch.setattr("trading.agents.company_check.check_on_request", check)
        for name in ("holdings_news_now", "company_check_NVDA", "company_check_BAD"):
            (tmp_path / f"{name}.flag").write_text("x")
        asyncio.run(runner._check_operator_flags())
        asyncio.run(runner._check_operator_flags())
        assert done == ["news force=True", "NVDA"]
        assert runner.alerts.read == ["The check on BAD failed: ValueError.", "checked NVDA"]

    def test_the_first_reading_does_not_wait_for_tonight(
        self, runner: Runner, tmp_path: Path
    ) -> None:
        ran: list[str] = []

        async def signal() -> None:
            ran.append("signal")

        async def main() -> None:
            runner._start_first_readings()
            await runner._first_readings_task

        runner._run_market_signal_async = signal  # type: ignore[method-assign]
        asyncio.run(main())
        # Written by the version before the three kinds of market: of no use.
        old = {"risk": False, "as_of": datetime.now(tz=timezone.utc).date().isoformat()}
        (tmp_path / "market_signal.json").write_text(json.dumps(old))
        asyncio.run(main())
        assert ran == ["signal", "signal"]
        (tmp_path / "market_signal.json").write_text(json.dumps({**old, "phase": "calm"}))
        asyncio.run(main())
        assert ran == ["signal", "signal"]

    def test_silence_is_reported(self, tmp_path: Path) -> None:
        from trading.runtime.ops_watch import check_watchers

        long_ago = NOW - timedelta(days=3)
        # Just restarted: nothing written yet is normal. Three days later it is not.
        assert check_watchers(tmp_path, now=NOW, started=NOW) == []
        assert len(check_watchers(tmp_path, now=NOW, started=long_ago)) == 3
        (tmp_path / "event_odds.json").write_text(
            json.dumps({"checked_at": (NOW - timedelta(hours=9)).isoformat()})
        )
        (tmp_path / "market_signal.json").write_text(
            json.dumps({"checked_at": (NOW - timedelta(hours=70)).isoformat()})
        )
        (tmp_path / "holdings_news.json").write_text(
            json.dumps({"last_scan": {"t": NOW.isoformat(), "fetched": 0, "failed": ["NVDA"]}})
        )
        assert check_watchers(tmp_path, now=NOW, started=long_ago) == [
            "holdings news: every feed failed in the last scan",
            "event odds: last worked 9h ago (limit 6h)",
        ]


def test_the_start_message_says_nothing_is_scheduled(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner._scheduler = SimpleNamespace(  # type: ignore[assignment]
        get_job=lambda _id: SimpleNamespace(next_run_time=None)
    )
    assert "only when you ask: /cycle" in runner._format_runner_started_message(recon_note="")


def test_the_start_message_names_the_market_and_the_plan(
    runner: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    changed = runner_module.settings.model_copy(
        update={"desk_style": "conviction", "idle_fund": "QQQ", "max_fund_pct": 0.0}
    )
    monkeypatch.setattr(runner_module, "settings", changed)
    monkeypatch.setattr("trading.core.config.settings", changed)
    runner._scheduler = SimpleNamespace(  # type: ignore[assignment]
        get_job=lambda _id: SimpleNamespace(next_run_time=None)
    )
    assert "the reading comes in a few minutes" in runner._format_runner_started_message(
        recon_note=""
    )
    today = datetime.now(tz=timezone.utc).date().isoformat()
    reading = {"risk": False, "phase": "calm", "as_of": today}
    (tmp_path / "market_signal.json").write_text(json.dumps(reading))
    text = runner._format_runner_started_message(recon_note="")
    assert "🟢 Normal" in text and "Nasdaq 100 fund (QQQ)" in text
    assert "MAX_FUND_PCT is not set" in text  # half switched on, and it says so
