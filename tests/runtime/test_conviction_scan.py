"""The evening look for great companies that just got cheap."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from trading.agents.conviction import load_board, save_book
from trading.agents.market_plan import PLANS
from trading.data.fundamentals_source import write_fundamentals_cache
from trading.memory.store import MemoryStore
from trading.runtime import conviction_scan as scan
from trading.runtime.rule_record import REBOUND
from trading.selection.screens import Fundamentals

NOW = datetime(2026, 12, 31, 23, tzinfo=timezone.utc)
DAYS = pd.bdate_range(end="2026-12-31", periods=260, tz="UTC")
STRONG = {
    "gross_margin": 0.7,
    "profit_margin": 0.3,
    "fcf_margin": 0.3,
    "roe": 0.4,
    "revenue_growth": 0.1,
    "debt_to_equity": 0.2,
    "market_cap": 2e11,
    "worst_margin": 0.2,
}


#: The S&P: up 1% one day, back the next.
SPX = pd.Series(np.where(np.arange(260) % 2 == 0, 505.0, 500.0), index=DAYS)


def series(*points: tuple[int, float], power: float = 2.5) -> pd.Series:
    x, y = zip(*points, strict=True)
    line = np.interp(range(260), x, y)
    return pd.Series(line * (1 + power * (SPX / 500 - 1)), index=DAYS)


def beaten_down(price: float, power: float = 2.5) -> pd.Series:
    """Falling for months, with extreme selling at the end."""
    return series((0, 35), (150, 35), (250, 28), (259, price), power=power)


@pytest.fixture
def market(monkeypatch: pytest.MonkeyPatch) -> dict[str, pd.Series]:
    prices = {
        "SPY": SPX,
        "GEN": beaten_down(22),
        "DULL": series((0, 35), (259, 36)),
        "MINE": series((0, 100), (259, 110)),
    }
    monkeypatch.setattr(
        "trading.runtime.portfolio_stats._read_close", lambda d, s: prices.get(s.upper())
    )
    monkeypatch.setattr(
        "trading.core.universes.load_universe",
        lambda name: [type("I", (), {"symbol": s})() for s in ("GEN", "DULL")],
    )
    monkeypatch.setattr("trading.agents.conviction.watchlist_symbols", lambda s: ["MINE"])
    monkeypatch.setattr("trading.agents.conviction.nasdaq_symbols", lambda: [])
    monkeypatch.setattr("trading.agents.conviction.live_positions", lambda s: {"OWN": 50.0})
    monkeypatch.setattr(
        "trading.data.fundamentals_source.ensure_fundamentals",
        lambda path, symbols, **kw: {
            s: Fundamentals(symbol=s, name=f"{s} Digital", **STRONG) for s in symbols
        },
    )
    return prices


def look(state: Path, **kw: Any) -> str:
    return scan.format_found(scan.run(state, state, now=NOW, **kw))


def test_a_company_that_became_ready_is_announced_once(market, tmp_path: Path) -> None:
    text = look(tmp_path)
    assert "`GEN` GEN Digital" in text and "39% below its high" in text
    assert "GEN Digital · rebound · 39%" in text and "rebound power 2." in text
    assert "extreme selling" in text and "sales +10%" in text and "/check SYM" in text
    assert "DULL" not in text and "MINE" not in text
    assert look(tmp_path) == ""
    board = load_board(tmp_path, now=NOW)
    assert board is not None and board["screens"]["fallen"][0]["symbol"] == "GEN"


def test_it_is_told_again_when_half_the_price_is_gone(market, tmp_path: Path) -> None:
    look(tmp_path)
    market["GEN"] = beaten_down(16)
    assert "55% below its high" in look(tmp_path)
    assert look(tmp_path) == ""


def test_the_message_says_what_the_market_allows(market, tmp_path: Path) -> None:
    found = scan.run(tmp_path, tmp_path, now=NOW)
    text = scan.format_found(found, PLANS["nervous"])
    assert "Market: 🟠 Nervous" in text and "Up to 8 stocks at any time" in text


def test_every_case_goes_into_the_rules_own_record(market, tmp_path: Path) -> None:
    """Also the slow movers the rule skips, or nothing could be compared."""
    market["DULL"] = beaten_down(22, power=0.5)
    write_fundamentals_cache(
        tmp_path / "fundamentals.parquet",
        {s: Fundamentals(symbol=s, **STRONG) for s in ("GEN", "DULL")},
    )
    look(tmp_path)
    look(tmp_path)
    mem = MemoryStore(tmp_path / "memory")
    rows = mem.conn.execute("SELECT symbol, disposition FROM shadow WHERE origin = ?", (REBOUND,))
    assert {tuple(r) for r in rows} == {("GEN", "taken"), ("DULL", "passed")}
    mem.close()
    assert scan.monthly_report(tmp_path, now=NOW) == ""  # nothing graded yet


def test_a_giant_on_a_small_dip_is_announced_as_a_solid_winner(
    market, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worth = {"GEN": 2e11, "DULL": 2e12}
    monkeypatch.setattr(
        "trading.data.fundamentals_source.ensure_fundamentals",
        lambda path, symbols, **kw: {
            s: Fundamentals(symbol=s, **{**STRONG, "market_cap": worth.get(s, 2e11)})
            for s in symbols
        },
    )
    monkeypatch.setattr("trading.agents.conviction.LARGEST", ("DULL",))
    market["DULL"] = series((0, 35), (200, 40), (259, 35), power=0.5)
    text = look(tmp_path)
    assert "`DULL` · solid winner · 1" in text and "on a dip, no signal needed" in text
    board = load_board(tmp_path, now=NOW)
    assert board is not None and [r["symbol"] for r in board["screens"]["solid"]] == ["DULL"]


def test_the_size_of_every_index_member_is_looked_up_bit_by_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A giant nobody has accounts for would never be seen as one."""
    asked: list[list[str]] = []
    monkeypatch.setattr(
        "trading.data.fundamentals_source.ensure_fundamentals",
        lambda path, symbols, **kw: asked.append(list(symbols)) or {},
    )
    write_fundamentals_cache(
        tmp_path / "fundamentals.parquet", {"KNOWN": Fundamentals(symbol="KNOWN", **STRONG)}
    )
    scan._learn_sizes(tmp_path, ["KNOWN", *(f"N{i}" for i in range(99)), "META"])
    assert asked[0][0] == "META" and len(asked[0]) == scan.LEARN_PER_DAY
    assert "KNOWN" not in asked[0]


def test_a_plan_that_has_run_its_course_is_announced(market, tmp_path: Path) -> None:
    opened = (NOW - timedelta(days=90)).isoformat()
    market["OWN"] = series((0, 60), (259, 101))
    save_book(tmp_path, {"OWN": {"opened_at": opened, "entry_price": 50.0, "target_price": 100.0}})
    text = look(tmp_path)
    assert "A plan has run its course" in text
    assert "`OWN`: back at the old high (100.00), +102% since you bought" in text
    assert look(tmp_path) == ""


def test_no_spy_means_no_board_and_no_message(market, tmp_path: Path) -> None:
    del market["SPY"]
    assert look(tmp_path) == ""
    assert load_board(tmp_path, now=NOW) is None


def test_the_board_says_who_is_ready_and_what_the_others_need(market, tmp_path: Path) -> None:
    assert "No board yet" in scan.format_board(None)
    look(tmp_path)
    text = scan.format_board(load_board(tmp_path, now=NOW))
    assert "`GEN`" in text and "Ready, after a hard fall" in text
    assert "`MINE`" in text and "a lower price, from 8" in text


def test_big_demand_near_the_high_waits_for_a_normal_market(
    market, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is shown before it may be bought, so that he knows the desk has seen it."""
    monkeypatch.setattr(
        "trading.data.fundamentals_source.ensure_fundamentals",
        lambda path, symbols, **kw: {
            s: Fundamentals(symbol=s, **{**STRONG, "revenue_growth": 0.4}) for s in symbols
        },
    )
    del market["GEN"]
    market["DULL"] = series((0, 100), (130, 100), (259, 155))
    assert look(tmp_path) == ""
    text = scan.format_board(load_board(tmp_path, now=NOW))
    assert "bought only in a normal market" in text and "`DULL` +5" in text

    monkeypatch.setattr("trading.agents.market_plan.current", lambda s: PLANS["calm"])
    text = look(tmp_path)
    assert "`DULL` · big demand" in text and "in six months" in text
    assert look(tmp_path) == ""
    # Weeks later it has crashed. That is another reason to buy, so it is told again.
    market["DULL"] = beaten_down(22)
    assert "`DULL` · rebound" in look(tmp_path)


def test_a_board_from_an_earlier_rule_is_rebuilt(market, tmp_path: Path) -> None:
    look(tmp_path)
    path = tmp_path / "conviction_board.json"
    path.write_text(path.read_text().replace('"fallen": [', '"sudden_drop": ['))
    assert load_board(tmp_path, now=NOW) is None
