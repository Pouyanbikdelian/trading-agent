"""The fair agent scorecard (memory/scorecard.py)."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading.memory import MemoryStore
from trading.memory.scorecard import agent_scorecard, for_prompt, format_scorecard

ASOF = datetime(2026, 12, 31, 22, tzinfo=timezone.utc)
DAYS = pd.bdate_range(end="2026-12-31", periods=300, tz="UTC")


@pytest.fixture
def desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # SPY rises for 250 sessions and then falls: today's market is "falling".
    spy = pd.Series(np.r_[np.linspace(100, 150, 250), np.linspace(149, 110, 50)], index=DAYS)
    monkeypatch.setattr(
        "trading.runtime.portfolio_stats._read_close", lambda d, s: spy if s == "SPY" else None
    )
    mem = MemoryStore(tmp_path / "memory")

    def call(
        agent: str, subject: str, direction: str, realized: float, *, days_ago: float, horizon=7
    ) -> None:
        made = ASOF - timedelta(days=days_ago)
        mem.conn.execute(
            """INSERT INTO predictions
               (id, ts, due_ts, agent, subject, direction, confidence, statement, horizon_days,
                graded_ts, outcome, realized_move, brier)
               VALUES (?, ?, ?, ?, ?, ?, 0.6, 's', ?, ?, 'hit', ?, 0.2)""",
            (
                uuid.uuid4().hex,
                made.timestamp(),
                (made + timedelta(days=horizon)).timestamp(),
                agent,
                subject,
                direction,
                horizon,
                ASOF.timestamp(),
                realized,
            ),
        )

    yield mem, tmp_path, call, spy
    mem.close()


def row(mem: MemoryStore, path: Path, agent: str) -> dict:
    card = agent_scorecard(mem, path, asof=ASOF)
    return next(r for r in card["agents"] if r["agent"] == agent)


def test_a_stock_call_is_judged_against_spy(desk) -> None:
    mem, path, call, _ = desk
    # SPY lost about 4% over these weeks. A stock that lost 1% beat it.
    call("street", "NVDA", "up", -0.01, days_ago=20)
    call("scout", "NVDA", "down", -0.01, days_ago=20)
    assert row(mem, path, "street")["right_vs_spy"] == 1.0
    assert row(mem, path, "scout")["right_vs_spy"] == 0.0


def test_flat_and_market_calls_do_not_count_as_stock_calls(desk) -> None:
    mem, path, call, _ = desk
    call("quant", "NVDA", "flat", 0.03, days_ago=20)
    call("quant", "SPY", "down", -0.04, days_ago=20)
    r = row(mem, path, "quant")
    assert r["stock_calls"] == 0 and r["right_vs_spy"] is None
    assert r["no_view"] == 1 and r["market_right"] == 1.0
    assert r["influence"] == 1.0


def test_repeating_a_call_all_week_is_one_call(desk) -> None:
    mem, path, call, _ = desk
    for days_ago in (20, 19, 18):
        call("street", "NVDA", "up", 0.05, days_ago=days_ago)
    call("street", "GOOG", "up", 0.05, days_ago=18)
    r = row(mem, path, "street")
    assert r["stock_calls"] == 2 and r["repeats_ignored"] == 2


def test_recent_calls_in_a_market_like_today_count_most(desk) -> None:
    mem, path, call, _ = desk
    # Wrong long ago in the rising market, right lately in the falling one.
    for i in range(10):
        call("creative", f"OLD{i}", "up", -0.20, days_ago=200 + i)
        call("creative", f"NEW{i}", "up", 0.20, days_ago=10 + i)
    r = row(mem, path, "creative")
    assert r["right_vs_spy"] == 0.5
    assert r["recent_right"] > 0.8
    assert r["influence"] > 1.3


def test_a_short_streak_is_not_proof(desk) -> None:
    mem, path, call, _ = desk
    for i in range(6):
        call("creative", f"S{i}", "up", 0.10, days_ago=12 + i)
    r = row(mem, path, "creative")
    assert r["right_vs_spy"] == 1.0
    assert r["verdict"] == "too few calls"
    assert 1.0 < r["influence"] <= 1.5


def test_the_verdict_needs_numbers(desk) -> None:
    mem, path, call, _ = desk
    for i in range(30):
        call("good", f"G{i}", "up", 0.10, days_ago=12)
        call("bad", f"B{i}", "up", -0.30, days_ago=12)
        call("coin", f"C{i}", "up", 0.10 if i % 2 else -0.30, days_ago=12)
    verdicts = {r["agent"]: r["verdict"] for r in agent_scorecard(mem, path, asof=ASOF)["agents"]}
    assert verdicts == {"good": "helps", "bad": "hurts", "coin": "no edge shown"}


def test_the_prompt_never_goes_without_a_record(desk, monkeypatch: pytest.MonkeyPatch) -> None:
    mem, path, call, _ = desk
    call("street", "NVDA", "up", 0.05, days_ago=20)
    assert "influence" in for_prompt(mem, path)[0]
    monkeypatch.setattr("trading.runtime.portfolio_stats._read_close", lambda d, s: None)
    assert "brier" in for_prompt(mem, path)[0]


def test_the_message_marks_agents_that_are_off(desk) -> None:
    mem, path, call, _ = desk
    call("street", "NVDA", "up", 0.05, days_ago=20)
    call("quant", "NVDA", "up", 0.05, days_ago=20)
    call("quant", "SPY", "flat", 0.0, days_ago=20)
    text = "\n".join(
        format_scorecard(agent_scorecard(mem, path, asof=ASOF), active=("street", "scout"))
    )
    street, quant = (
        next(x for x in text.splitlines() if f"`{a}" in x) for a in ("street", "quant")
    )
    assert "· off" in quant and "· off" not in street
    assert "1 'flat' calls" in text


def test_no_spy_prices_says_so(desk, monkeypatch: pytest.MonkeyPatch) -> None:
    mem, path, _, _ = desk
    monkeypatch.setattr("trading.runtime.portfolio_stats._read_close", lambda d, s: None)
    card = agent_scorecard(mem, path, asof=ASOF)
    assert not card["ok"] and "no SPY prices" in format_scorecard(card)[0]
