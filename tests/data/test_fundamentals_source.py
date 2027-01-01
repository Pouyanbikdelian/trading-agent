"""Fundamentals source tests — Parquet round-trip + fetch with a fake yf."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from trading.data.fundamentals_source import (
    ensure_fundamentals,
    fetch_fundamentals_yf,
    read_fundamentals_cache,
    write_fundamentals_cache,
)
from trading.selection import Fundamentals


class _FakeTicker:
    def __init__(self, info: dict[str, Any]) -> None:
        self.info = info


class _FakeYf:
    def __init__(self, infos: dict[str, dict[str, Any]]) -> None:
        self._infos = infos

    def Ticker(self, symbol: str) -> _FakeTicker:
        return _FakeTicker(self._infos.get(symbol, {}))


def test_fetch_maps_yfinance_keys() -> None:
    fake = _FakeYf(
        {
            "AAPL": {
                "sector": "Technology",
                "industry": "Consumer Electronics",
                "marketCap": 3_500_000_000_000,
                "returnOnEquity": 0.40,
                "debtToEquity": 137.0,  # yfinance returns % (137 = 137%)
                "profitMargins": 0.25,
                "freeCashflow": 90_000_000_000,
            },
        }
    )
    out = fetch_fundamentals_yf(["AAPL"], downloader=fake, pause_seconds=0.0)
    assert "AAPL" in out
    aapl = out["AAPL"]
    assert aapl.sector == "Technology"
    assert aapl.market_cap == 3_500_000_000_000
    assert aapl.roe == 0.40
    # 137% → 1.37 after the normalization.
    assert aapl.debt_to_equity == pytest.approx(1.37, rel=1e-9)
    assert aapl.free_cash_flow_positive is True


def test_fetch_handles_missing_info_gracefully() -> None:
    fake = _FakeYf({"GHOST": {}})
    out = fetch_fundamentals_yf(["GHOST"], downloader=fake, pause_seconds=0.0)
    assert "GHOST" in out
    g = out["GHOST"]
    assert g.sector is None
    assert g.roe is None


def test_fetch_swallows_per_symbol_errors() -> None:
    """A yfinance exception on one symbol shouldn't kill the whole batch."""

    class _FailingYf:
        def Ticker(self, symbol: str) -> Any:
            if symbol == "BROKEN":
                raise RuntimeError("yfinance is sad today")
            return _FakeTicker({"sector": "Technology"})

    out = fetch_fundamentals_yf(
        ["AAPL", "BROKEN"],
        downloader=_FailingYf(),
        pause_seconds=0.0,
    )
    assert "AAPL" in out
    assert "BROKEN" not in out


def test_write_read_round_trip(tmp_path: Path) -> None:
    funds = {
        "AAPL": Fundamentals(
            symbol="AAPL",
            sector="Technology",
            roe=0.40,
            debt_to_equity=1.5,
            free_cash_flow_positive=True,
        ),
        "MSFT": Fundamentals(
            symbol="MSFT", sector="Technology", roe=0.30, free_cash_flow_positive=True
        ),
    }
    path = tmp_path / "fundamentals.parquet"
    write_fundamentals_cache(path, funds)
    assert path.exists()
    out = read_fundamentals_cache(path)
    assert set(out) == {"AAPL", "MSFT"}
    assert out["AAPL"].roe == pytest.approx(0.40)


def test_read_missing_file_returns_empty(tmp_path: Path) -> None:
    out = read_fundamentals_cache(tmp_path / "does-not-exist.parquet")
    assert out == {}


def test_write_empty_dict_skips(tmp_path: Path) -> None:
    path = tmp_path / "fundamentals.parquet"
    write_fundamentals_cache(path, {})
    assert not path.exists()


class TestYearlyAccounts:
    """One good year does not make a solid winner (2027-01-01: Micron)."""

    class Giant(_FakeTicker):
        asked = 0

        def get_income_stmt(self, freq: str) -> pd.DataFrame:
            type(self).asked += 1
            years = pd.to_datetime(["2026-08-31", "2025-08-31", "2024-08-31", "2023-08-31"])
            rows = {"NetIncome": [50, 8, 1, -6], "TotalRevenue": [100, 40, 25, 16]}
            return pd.DataFrame(rows, index=years).T.astype(object)

    class Yahoo(_FakeYf):
        def Ticker(self, symbol: str) -> _FakeTicker:
            return TestYearlyAccounts.Giant(self._infos[symbol])

    def test_the_worst_of_four_years_is_kept_for_giants_only(self) -> None:
        self.Giant.asked = 0
        yahoo = self.Yahoo({"MU": {"marketCap": 7e11}, "TER": {"marketCap": 3e10}})
        out = fetch_fundamentals_yf(["MU", "TER"], downloader=yahoo, pause_seconds=0.0)
        assert out["MU"].worst_margin == pytest.approx(-6 / 16)
        assert out["TER"].worst_margin is None and self.Giant.asked == 1

    def test_they_are_asked_for_at_once_and_then_once_a_day(self, tmp_path: Path) -> None:
        """A row from the day before this rule existed must not hide NVDA for a month."""
        today = date(2027, 1, 4)
        yahoo = self.Yahoo({"MU": {"marketCap": 7e11}})

        def known(asked: date | None, on: date) -> bool:
            path = tmp_path / "f.parquet"
            row = {"market_cap": 7e11, "as_of": today.isoformat()}
            row["yearly_as_of"] = asked.isoformat() if asked else None
            write_fundamentals_cache(path, {"MU": Fundamentals(symbol="MU", **row)})
            out = ensure_fundamentals(path, ["MU"], downloader=yahoo, today=on)
            return out["MU"].worst_margin is not None

        assert known(asked=None, on=today)
        assert not known(asked=today, on=today)
        assert known(asked=today, on=today + timedelta(days=1))

    def test_no_statement_is_no_answer(self) -> None:
        yahoo = _FakeYf({"MU": {"marketCap": 7e11}})  # a ticker without that method
        out = fetch_fundamentals_yf(["MU"], downloader=yahoo, pause_seconds=0.0)
        assert out["MU"].market_cap == 7e11 and out["MU"].worst_margin is None
