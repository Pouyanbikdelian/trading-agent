"""Which market, and what the desk does in it (agents/market_plan.py)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from trading.agents import market_plan as mp
from trading.agents.conviction import MAX_NAMES

NOW = datetime(2027, 1, 4, 15, tzinfo=timezone.utc)
READING: dict[str, Any] = {
    "as_of": "2026-12-31",
    "phase": "nervous",
    "sp": 7234.0,
    "average": 7383.0,
    "clear_above": 7457.0,
    "high": 7800.0,
    "off_high": -0.07,
    "vix": 18.0,
}


@pytest.fixture(autouse=True)
def fund(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mp, "fund_symbol", lambda: "QQQ")


def settings(monkeypatch: pytest.MonkeyPatch, **changes: Any) -> None:
    from trading.core import config

    monkeypatch.setattr(config, "settings", config.settings.model_copy(update=changes))


def test_an_old_or_missing_reading_is_unknown_not_normal() -> None:
    assert mp.plan_for(READING, NOW).phase == "nervous"
    assert mp.plan_for(READING, NOW + timedelta(days=5)).phase == "unknown"
    assert mp.plan_for(None, NOW).phase == "unknown"
    # A reading written before the three kinds of market existed.
    old = {k: v for k, v in READING.items() if k != "phase"}
    assert mp.plan_for(old, NOW).phase == "unknown"


def test_eight_at_most_in_any_market_and_none_without_a_reading() -> None:
    most = {p: mp.PLANS[p].most_names for p in mp.PLANS}
    assert most == {"calm": MAX_NAMES, "nervous": MAX_NAMES, "panic": MAX_NAMES, "unknown": 0}


def test_so_many_of_each_kind_and_more_rebounds_in_a_panic() -> None:
    usual = {"solid": 3, "rebound": 3, "demand": 2}
    assert mp.PLANS["calm"].most_per_kind == mp.PLANS["nervous"].most_per_kind == usual
    assert mp.PLANS["panic"].most_per_kind == {**usual, "rebound": MAX_NAMES}
    assert "3 solid winners, 3 rebounds and 2 with big demand" in mp.PLANS["calm"].do


def test_the_waiting_money() -> None:
    assert mp.fund_weight(mp.PLANS["calm"], invested=0.3, prior=0.0) == 0.7
    assert mp.fund_weight(mp.PLANS["calm"], invested=0.97, prior=0.5) == 0.0  # not worth a trade
    assert mp.fund_weight(mp.PLANS["nervous"], invested=0.3, prior=0.7) == 0.0
    assert mp.fund_weight(mp.PLANS["panic"], invested=0.3, prior=0.7) == 0.0
    assert mp.fund_weight(mp.PLANS["unknown"], invested=0.3, prior=0.5) == 0.5
    assert mp.fund_weight(mp.PLANS["unknown"], invested=0.8, prior=0.5) == pytest.approx(0.2)


def test_the_card_says_where_we_are_and_what_would_change_it() -> None:
    text = "\n".join(mp.format_plan(READING, NOW))
    assert "Market: 🟠 Nervous" in text
    assert "S&P 500 7% below its high, 2% under its 200-day average" in text
    assert "Normal again when the S&P closes above 7,457, panic below 6,240" in text


def test_a_half_switched_on_fund_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    settings(monkeypatch, max_position_pct=0.12, max_fund_pct=0.0)
    calm = {**READING, "phase": "calm"}
    assert "cuts the fund to 12%" in "\n".join(mp.format_plan(calm, NOW))
    settings(monkeypatch, max_position_pct=0.12, max_fund_pct=0.7)
    assert mp.setting_warning() is None
    assert "⚠️" not in "\n".join(mp.format_plan(calm, NOW))
