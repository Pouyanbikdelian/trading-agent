"""/news, /risk, /board and /check: free answers from disk, work left to the runner."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from trading.bot import telegram
from trading.bot.telegram import _dispatch
from trading.core.config import settings


@pytest.fixture(autouse=True)
def _state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    changed = settings.model_copy(
        update={"state_dir": tmp_path, "data_dir": tmp_path, "desk_style": "conviction"}
    )
    monkeypatch.setattr(telegram, "settings", changed)
    monkeypatch.setattr("trading.core.config.settings", changed)


def say(text: str) -> str:
    return asyncio.run(_dispatch(text)) or ""


def test_news_reads_or_asks_for_a_scan(tmp_path: Path) -> None:
    assert "has not run" in say("/news")
    assert "Reading the feeds" in say("/news now")
    assert (tmp_path / "holdings_news_now.flag").exists()


def test_check_leaves_a_request_for_the_runner(tmp_path: Path) -> None:
    assert "`NVDA`" in say("/check $nvda")
    assert (tmp_path / "company_check_NVDA.flag").exists()


@pytest.mark.parametrize("text", ["/check", "/check ../../etc", "/check NVDA;rm"])
def test_check_takes_a_ticker_and_nothing_else(text: str, tmp_path: Path) -> None:
    assert "/check SYMBOL" in say(text)
    assert list(tmp_path.glob("company_check_*")) == []


def test_risk_and_board_say_when_there_is_nothing_yet() -> None:
    risk = say("/risk")
    assert "No market reading yet" in risk and "No event odds yet" in risk
    assert "No board yet" in say("/board")


def test_risk_shows_the_alarm(tmp_path: Path) -> None:
    state = {
        "risk": True,
        "since": "2026-11-23",
        "as_of": "2026-12-31",
        "sp": 7234.0,
        "sp_since": 0.001,
        "average": 7383.0,
        "clear_above": 7457.0,
        "vix": 20.0,
        "realised": 21.0,
    }
    (tmp_path / "market_signal.json").write_text(json.dumps(state))
    text = say("/risk")
    assert "Risk alarm ON" in text and "7,457" in text


def test_memory_shows_the_fair_scorecard(monkeypatch: pytest.MonkeyPatch) -> None:
    card = {
        "ok": True,
        "market_state": "falling",
        "agents": [
            {
                "agent": "street",
                "stock_calls": 12,
                "right_vs_spy": 0.58,
                "average_gain_vs_spy": 0.01,
                "influence": 1.1,
                "verdict": "too few calls",
                "no_view": 1,
                "market_calls": 2,
            }
        ],
    }
    monkeypatch.setattr("trading.memory.scorecard.agent_scorecard", lambda mem, data: card)
    text = say("/memory")
    assert "stock calls against SPY" in text and "58% right of 12" in text


def test_edge_knows_the_year_long_window() -> None:
    assert "126|252" in say("/edge 7")
    assert "usage" not in say("/edge 252")


def test_the_tactical_sleeve_is_off() -> None:
    assert "off" in say("/sleeve")


def test_cycle_says_what_will_happen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(telegram, "_auto_rebaseline_for_cycle", lambda: "")
    monkeypatch.setattr(telegram, "_execution_halt_state", lambda: (False, ""))
    text = say("/cycle")
    assert "up to 10 companies" in text and "until you approve" in text


def test_help_no_longer_promises_a_friday_cycle() -> None:
    assert "Friday" not in telegram.HELP_TEXT
