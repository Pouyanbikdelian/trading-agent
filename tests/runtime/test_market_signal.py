"""Risk ahead, all clear, panic (runtime/market_signal.py)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading.runtime import market_signal as ms

NOW = datetime(2026, 12, 31, 22, tzinfo=timezone.utc)


def prices(sp: np.ndarray, vix: np.ndarray | float) -> pd.DataFrame:
    days = pd.bdate_range(end="2026-12-31", periods=len(sp))
    return pd.DataFrame({"sp": sp, "vix": np.broadcast_to(vix, len(sp)).astype(float)}, index=days)


CALM = np.linspace(100, 160, 300)
FALL = np.r_[CALM, np.linspace(159, 120, 40)]


def last(sp: np.ndarray, vix: np.ndarray | float) -> pd.Series:
    return ms.signal_path(prices(sp, vix)).iloc[-1]


def test_a_calm_rising_market_has_no_alarm() -> None:
    assert not last(CALM, 15.0)["risk"]


def test_below_the_average_alone_is_not_enough() -> None:
    """The famous rule failed the test: 16% against the usual 14%."""
    row = last(np.r_[CALM, np.linspace(159, 133, 60)], 24.0)
    assert row["sp"] < row["average"] and not row["risk"]


def test_a_vix_below_the_actual_swings_starts_it() -> None:
    shaky = FALL * np.r_[np.ones(300), 1 + 0.03 * np.tile([1, -1], 20)]
    row = last(shaky, 20.0)
    assert row["realised"] > 20 and row["risk"]


def test_stress_with_a_falling_average_starts_it() -> None:
    long_fall = np.r_[CALM, np.linspace(159, 105, 160)]
    assert last(long_fall, 30.0)["risk"]
    assert not last(long_fall, 24.0)["risk"]


def test_it_holds_until_one_percent_above_the_average() -> None:
    down = np.r_[CALM, np.linspace(159, 105, 160)]
    path = ms.signal_path(prices(np.r_[down, np.linspace(106, 140, 30)], 30.0))
    on = path[path["risk"]]
    assert (on["sp"] <= on["average"] * ms.CLEAR_MARGIN).all()
    assert not path["risk"].iloc[-1]
    # Calm volatility alone does not end it while the price is still low.
    still = ms.signal_path(prices(down, np.r_[np.full(440, 30.0), np.full(20, 15.0)]))
    assert still["risk"].iloc[-1]


def test_panic_counts_once_per_half_year() -> None:
    vix = np.full(300, 15.0)
    vix[[200, 203, 290]] = 45.0
    path = ms.signal_path(prices(CALM, vix))
    assert list(np.flatnonzero(path["panic"])) == [200]


def test_the_kind_of_market_follows_the_alarm_and_the_fall() -> None:
    assert last(CALM, 15.0)["phase"] == "calm"
    nervous = last(np.r_[CALM, np.linspace(159, 131, 160)], 30.0)
    assert nervous["risk"] and nervous["phase"] == "nervous" and nervous["off_high"] > -0.2
    assert last(np.r_[CALM, np.linspace(159, 105, 160)], 30.0)["phase"] == "panic"
    # Above the average again it is a recovery, however far the old high still is.
    long_way = np.r_[CALM, np.linspace(159, 90, 100), np.full(150, 90.0), np.linspace(90, 110, 20)]
    row = last(long_way, 20.0)
    assert row["off_high"] < -0.2 and not row["risk"] and row["phase"] == "calm"


class TestRun:
    def run(self, state: Path, sp: np.ndarray, vix: float = 30.0) -> dict:
        return ms.run(state, fetch=lambda: prices(sp, vix), now=NOW)

    def test_it_speaks_on_a_change_only(self, tmp_path: Path) -> None:
        down = np.r_[CALM, np.linspace(159, 131, 160)]
        assert self.run(tmp_path, CALM, 15.0)["alerts"] == []
        assert self.run(tmp_path, down)["alerts"] == ["risk"]
        assert self.run(tmp_path, down)["alerts"] == []
        assert self.run(tmp_path, np.r_[down, np.linspace(132, 160, 30)])["alerts"] == ["clear"]

    def test_an_alarm_already_on_at_the_first_look_is_told(self, tmp_path: Path) -> None:
        down = np.r_[CALM, np.linspace(159, 131, 160)]
        state = self.run(tmp_path, down)
        assert state["alerts"] == ["risk"]
        text = ms.format_alert("risk", state)
        assert "41%" in text and "not a sell signal" in text and "/cycle" in text
        assert "The plan now:" in text and "waits in cash" in text
        assert f"above {state['clear_above']:,.0f}" in text

    def test_panic_is_told_once_a_day(self, tmp_path: Path) -> None:
        vix = np.full(300, 15.0)
        vix[-1] = 45.0
        feed = prices(CALM, vix)
        first = ms.run(tmp_path, fetch=lambda: feed, now=NOW)
        again = ms.run(tmp_path, fetch=lambda: feed, now=NOW)
        assert first["alerts"] == ["panic"] and again["alerts"] == []

    def test_a_beaten_down_market_is_told_once_per_sell_off(self, tmp_path: Path) -> None:
        down = np.r_[CALM, np.linspace(159, 131, 160)]
        crash = np.r_[down, np.linspace(130, 110, 10)]
        bounce = np.r_[crash, np.linspace(111, 129, 10)]
        assert self.run(tmp_path, down)["alerts"] == ["risk"]
        state = self.run(tmp_path, crash)
        assert state["alerts"] == ["beaten"] and state["phase"] == "panic"
        text = ms.format_alert("beaten", state)
        assert "31% below its high" in text and "Up to 8 stocks" in text and "/cycle" in text
        assert self.run(tmp_path, bounce)["phase"] == "nervous"
        assert self.run(tmp_path, np.r_[bounce, np.linspace(128, 105, 10)])["alerts"] == []

    def test_both_at_once_is_one_message(self, tmp_path: Path) -> None:
        assert self.run(tmp_path, np.r_[CALM, np.linspace(159, 105, 160)])["alerts"] == ["beaten"]

    def test_too_little_data_is_an_error_not_a_calm_market(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="only 100 days"):
            self.run(tmp_path, CALM[:100])
        assert ms.load(tmp_path) is None
        assert "No market reading yet" in ms.format_state(None)[0]


def test_the_state_names_the_level_that_would_change_it(tmp_path: Path) -> None:
    down = np.r_[CALM, np.linspace(159, 131, 160)]
    on = ms.run(tmp_path, fetch=lambda: prices(down, 30.0), now=NOW)
    assert "Risk alarm ON" in ms.format_state(on)[0]
    assert f"{on['clear_above']:,.0f}" in "\n".join(ms.format_state(on))
    off = ms.run(tmp_path, fetch=lambda: prices(CALM, 15.0), now=NOW)
    assert "No risk alarm" in ms.format_state(off)[0]
