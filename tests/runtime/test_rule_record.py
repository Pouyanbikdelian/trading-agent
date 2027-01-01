"""The desk's own score on its buying rules (runtime/rule_record.py)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading.agents.conviction import build_conviction_board
from trading.memory.store import MemoryStore
from trading.runtime import rule_record as rr
from trading.selection.screens import Fundamentals

NOW = datetime.now(tz=timezone.utc)


@pytest.fixture
def mem(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory")
    yield store
    store.close()


def some(prefix: str, n: int) -> list[dict]:
    return [{"symbol": f"{prefix}{i}", "last": 10.0, "rebound_power": 2.0} for i in range(n)]


def grade(mem: MemoryStore, days: int, picked: float, skipped: float, sp: float = 0.05) -> None:
    for row in mem.conn.execute("SELECT id, disposition FROM shadow").fetchall():
        ret = picked if row["disposition"] == "taken" else skipped
        mem.grade_shadow_leg(row["id"], days, ret=ret, bench=sp)


def write(mem: MemoryStore, picked: int, passed: int, rule: str = rr.REBOUND) -> None:
    rr.record(mem, rule, picked=some("A", picked), passed=some("B", passed), market="calm", now=NOW)


def test_a_company_counts_once_a_quarter(mem: MemoryStore) -> None:
    def on(day: datetime, rule: str = rr.REBOUND) -> int:
        return rr.record(
            mem, rule, picked=some("A", 2), passed=some("B", 1), market="calm", now=day
        )

    first = NOW - timedelta(days=100)
    assert on(first) == 3
    assert on(first + timedelta(days=30)) == 0
    assert on(NOW) == 3
    # The other rule keeps a record of its own.
    assert on(NOW, rr.SOLID) == 3


def test_it_waits_for_results_and_for_enough_of_them(mem: MemoryStore) -> None:
    write(mem, 3, 3)
    assert "6 companies written down" in rr.format_report(mem)
    grade(mem, 21, 0.10, 0.02)
    text = rr.format_report(mem)
    assert "Picked: 3 companies, +10.0% after three weeks (S&P +5.0%)" in text
    assert "Too early to say" in text
    # Nothing yet about the giants, and it says so.
    assert "*Solid winners*\n_0 companies written down" in text
    assert rr.results(mem, rr.REBOUND, least_days=63) is None


def test_it_says_when_a_rule_has_stopped_working(mem: MemoryStore) -> None:
    write(mem, 25, 25)
    grade(mem, 21, 0.01, 0.09)
    grade(mem, 126, 0.12, 0.04)
    good = rr.format_report(mem)  # the longest period counts
    assert "after four months" in good and "did better by 8 points" in good and "works" in good
    grade(mem, 252, 0.01, 0.09)
    assert "may have stopped working" in rr.format_report(mem)


DAYS = pd.bdate_range(end="2026-12-31", periods=260, tz="UTC")
SPX = pd.Series(np.where(np.arange(260) % 2 == 0, 101.0, 100.0), index=DAYS)


def fallen(power: float, low: float) -> pd.Series:
    line = np.interp(range(260), (0, 100, 250, 259), (200, 200, 200 - (200 - low) * 0.6, low))
    return pd.Series(line * (1 + power * (SPX / 100 - 1)), index=DAYS)


def running(power: float) -> pd.Series:
    line = np.interp(range(260), (0, 130, 259), (100, 100, 155))
    return pd.Series(line * (1 + power * (SPX / 100 - 1)), index=DAYS)


def company(symbol: str, worth: float, growth: float = 0.1) -> Fundamentals:
    return Fundamentals(
        symbol=symbol,
        gross_margin=0.7,
        profit_margin=0.3,
        fcf_margin=0.3,
        roe=0.4,
        revenue_growth=growth,
        debt_to_equity=0.2,
        market_cap=worth,
        worst_margin=0.2,
    )


def test_each_rule_is_compared_with_what_it_passes_over() -> None:
    closes = {
        "FAST": fallen(3.0, 100),
        "SLOW": fallen(0.5, 100),  # lacks nothing but rebound power
        "GIANT": fallen(0.5, 170),
        "NEXT": fallen(0.5, 170),  # the same dip, one size smaller
        "SMALL": fallen(0.5, 170),
        "HOT": running(3.0),
        "TAME": running(0.5),
    }
    worth = {"FAST": 1e11, "SLOW": 1e11, "GIANT": 9e11, "NEXT": 3e11, "SMALL": 5e10}
    funds = {s: company(s, w) for s, w in worth.items()}
    funds |= {s: company(s, 1e11, growth=0.4) for s in ("HOT", "TAME")}
    board = build_conviction_board(closes, bench=SPX, fundamentals=funds, watchlist=[])
    found = {
        rule: tuple([r["symbol"] for r in side] for side in sides)
        for rule, sides in rr.cases(board, closes, SPX, funds).items()
    }
    assert found == {
        rr.REBOUND: (["FAST"], ["SLOW"]),
        rr.MOMENTUM: (["HOT"], ["TAME"]),
        rr.SOLID: (["GIANT"], ["NEXT"]),
    }
