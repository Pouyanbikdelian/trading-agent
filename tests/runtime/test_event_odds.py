"""Betting odds on market-wide events (runtime/event_odds.py)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from trading.runtime import event_odds as eo

NOW = datetime(2026, 12, 31, 12, tzinfo=timezone.utc)


def market(question: str, yes: float, change: float, **extra: Any) -> dict[str, Any]:
    """One row the way Polymarket sends it: lists as JSON strings."""
    return {
        "question": question,
        "outcomes": '["Yes", "No"]',
        "outcomePrices": json.dumps([str(yes), str(round(1 - yes, 3))]),
        "oneDayPriceChange": change,
        "volume24hr": 900_000,
        "liquidity": "120000",
        "endDate": "2027-01-15T00:00:00Z",
        **extra,
    }


CEASEFIRE = market("Will the US x Iran ceasefire hold through January 2?", 0.07, -0.85)


@pytest.fixture(autouse=True)
def _daytime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("trading.runtime.event_watch._in_quiet_hours", lambda now: False)


def look(state: Path, *rows: dict[str, Any], now: datetime = NOW) -> list[dict[str, Any]]:
    return eo.run(state, fetch=lambda: list(rows), now=now)["send"]


@pytest.mark.parametrize(
    "row",
    [
        market("Bitcoin above $100k on January 2?", 0.5, 0.4),
        market("Iran vs. Qatar: who wins the match?", 0.5, 0.4),
        market("Will Trump say 'tariff' during the speech?", 0.5, 0.4),
        market("Will the US strike Iran by January 15?", 0.5, 0.4, volume24hr=900),
        market("Will the US strike Iran by January 15?", 0.5, 0.4, liquidity="10"),
        market("Will the US strike Iran in 2027?", 0.5, 0.4, endDate="2027-12-31T00:00:00Z"),
        market("Which party controls the Fed?", 0.5, 0.4, outcomes='["A", "B"]'),
        {"question": "Will the US strike Iran?"},
    ],
)
def test_noise_is_left_out(row: dict[str, Any]) -> None:
    assert eo.read_markets([row], NOW) == []


@pytest.mark.parametrize(
    ("question", "change", "reads"),
    [
        ("Will the US x Iran ceasefire hold through January 2?", -0.85, "worse"),
        ("Will the US x Iran ceasefire hold through January 2?", 0.5, "calmer"),
        ("Will the US strike Iran by January 15?", 0.3, "worse"),
        ("Will the US strike Iran by January 15?", -0.3, "calmer"),
        ("Will Powell leave the Fed by January 15?", 0.3, "unclear"),
    ],
)
def test_it_reads_the_direction(question: str, change: float, reads: str) -> None:
    assert eo.direction({"question": question, "change": change}) == reads


def test_the_night_the_ceasefire_odds_collapsed(tmp_path: Path) -> None:
    send = look(tmp_path, CEASEFIRE, market("Will Hormuz close by January 15?", 0.12, 0.02))
    assert [s["reads"] for s in send] == ["worse"]
    text = eo.format_alert(send, ["NVDA"])
    assert "*7% yes*, was 92% a day ago" in text
    assert "You hold: NVDA." in text and "not a reason to sell" in text


def test_six_deadlines_are_one_story(tmp_path: Path) -> None:
    rows = [
        market(f"Will the US strike Iran by January {d}?", 0.5, 0.3 + d / 1000)
        for d in (5, 10, 15, 20, 25, 31)
    ]
    send = look(tmp_path, *rows)
    assert len(send) == 1 and len(send[0]["markets"]) == 3


def test_it_repeats_only_when_the_story_moves_on(tmp_path: Path) -> None:
    def strike(yes: float) -> dict[str, Any]:
        return market("Will the US strike Iran by January 15?", yes, 0.3)

    assert look(tmp_path, strike(0.40))
    later = NOW + timedelta(hours=1)
    assert not look(tmp_path, strike(0.45), now=later)
    assert look(tmp_path, strike(0.65), now=later)
    assert not look(tmp_path, strike(0.66), now=later + timedelta(hours=1))
    assert look(tmp_path, strike(0.66), now=later + timedelta(hours=60))


def test_an_attack_that_has_become_likely_is_told_without_a_jump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner's case: everybody can see it coming, and the odds crept up."""

    def strike(yes: float, change: float = 0.02) -> dict[str, Any]:
        return market("Will the US strike Iran by January 15?", yes, change)

    assert not look(tmp_path, strike(0.66))
    later = NOW + timedelta(hours=1)
    monkeypatch.setattr("trading.runtime.event_watch._in_quiet_hours", lambda now: True)
    assert not look(tmp_path, strike(0.72), now=later)  # waits for the morning
    monkeypatch.setattr("trading.runtime.event_watch._in_quiet_hours", lambda now: False)
    send = look(tmp_path, strike(0.72), now=later)
    assert [s["reads"] for s in send] == ["likely"]
    text = eo.format_alert(send, [])
    assert "A conflict is now likely" in text and "*72% yes*" in text
    assert not look(tmp_path, strike(0.80), now=later + timedelta(days=5))
    # It passed, and came back.
    assert not look(tmp_path, strike(0.40), now=later + timedelta(days=6))
    assert look(tmp_path, strike(0.75), now=later + timedelta(days=7))


def test_a_ceasefire_about_to_fail_is_danger_and_a_rate_decision_is_not() -> None:
    def level(question: str, yes: float) -> float | None:
        return eo.danger({"question": question, "yes": yes})

    assert level("Will the US x Iran ceasefire hold through January 2?", 0.07) == pytest.approx(
        0.93
    )
    assert level("Will the US strike Iran by January 15?", 0.8) == 0.8
    assert level("Will the Fed hike rates in January?", 0.92) is None


def test_at_night_only_a_big_move_wakes_you(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("trading.runtime.event_watch._in_quiet_hours", lambda now: True)
    assert not look(tmp_path, market("Will the US strike Iran by January 15?", 0.5, 0.3))
    assert look(tmp_path, CEASEFIRE)


def test_a_dead_feed_is_not_a_calm_world(tmp_path: Path) -> None:
    def down() -> list[dict[str, Any]]:
        raise ConnectionError("blocked")

    assert eo.run(tmp_path, fetch=down, now=NOW)["error"] == "ConnectionError"
    assert "can't be reached" in eo.format_state(tmp_path, now=NOW)[0]
    look(tmp_path, CEASEFIRE)
    eo.run(tmp_path, fetch=down, now=NOW + timedelta(hours=5))
    text = "\n".join(eo.format_state(tmp_path, now=NOW + timedelta(hours=5)))
    assert "ceasefire" in text and "Last read 5h ago" in text
