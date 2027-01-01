"""The evening look for great companies that just got cheap."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from trading.agents.conviction import load_board, save_book
from trading.runtime import conviction_scan as scan
from trading.selection.screens import Fundamentals

NOW = datetime(2026, 12, 31, 23, tzinfo=timezone.utc)
DAYS = pd.bdate_range(end="2026-12-31", periods=260, tz="UTC")
STRONG = {
    "gross_margin": 0.7,
    "profit_margin": 0.3,
    "fcf_margin": 0.3,
    "roe": 0.4,
    "revenue_growth": 0.2,
    "debt_to_equity": 0.2,
    "market_cap": 2e11,
}


def series(*points: tuple[int, float]) -> pd.Series:
    x, y = zip(*points, strict=True)
    return pd.Series(np.interp(range(260), x, y), index=DAYS)


@pytest.fixture
def market(monkeypatch: pytest.MonkeyPatch) -> dict[str, pd.Series]:
    prices = {
        "SPY": series((0, 500), (259, 500)),
        "GEN": series((0, 35), (253, 35), (254, 22), (259, 22.5)),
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
    monkeypatch.setattr("trading.agents.conviction.live_positions", lambda s: {"OWN": 50.0})
    monkeypatch.setattr(
        "trading.data.fundamentals_source.ensure_fundamentals",
        lambda path, symbols: {
            s: Fundamentals(symbol=s, name=f"{s} Digital", **STRONG) for s in symbols
        },
    )
    return prices


def look(state: Path, **kw: Any) -> str:
    return scan.format_found(scan.run(state, state, now=NOW, **kw))


def test_a_great_company_that_just_fell_is_announced_once(market, tmp_path: Path) -> None:
    text = look(tmp_path)
    assert "`GEN` GEN Digital" in text and "-37% vs the S&P" in text
    assert "36% below its high" in text and "genuinely low" in text and "/check SYM" in text
    assert "DULL" not in text
    assert look(tmp_path) == ""
    board = load_board(tmp_path, now=NOW)
    assert board is not None and board["screens"]["sudden_drop"][0]["symbol"] == "GEN"


def test_a_fall_that_is_not_low_enough_gets_one_line(market, tmp_path: Path) -> None:
    """Twenty names a day in a sell-off would bury the two that matter."""
    market["GEN"] = series((0, 35), (253, 35), (254, 24), (259, 25))
    text = look(tmp_path)
    assert "not low enough or small (half size at most): GEN -29%" in text
    assert "quality tests" not in text


def test_a_watchlist_name_is_told_when_cheap_and_again_when_low(market, tmp_path: Path) -> None:
    look(tmp_path)
    market["MINE"] = series((0, 100), (200, 110), (259, 80))
    text = look(tmp_path)
    assert "`MINE`" in text and "genuinely low from 71.50" in text and "GEN" not in text
    assert look(tmp_path) == ""
    market["MINE"] = series((0, 100), (200, 110), (259, 70))
    assert "genuinely low" in look(tmp_path)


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


def test_the_board_command_shows_everything(market, tmp_path: Path) -> None:
    assert "No board yet" in scan.format_board(None)
    look(tmp_path)
    text = scan.format_board(load_board(tmp_path, now=NOW))
    assert "`GEN`" in text and "after a sudden drop" in text
    assert "MINE 0% (from 72)" in text
