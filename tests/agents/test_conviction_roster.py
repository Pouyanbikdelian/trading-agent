"""Who speaks on the conviction desk, and what they are asked."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from trading.agents.committee import (
    CHARTERS,
    CONVICTION_CHARTERS,
    CONVICTION_ROSTER,
    active_agents,
    run_committee,
)
from trading.core.config import settings
from trading.memory import MemoryStore


@pytest.fixture
def style(monkeypatch: pytest.MonkeyPatch):
    def use(**changes: Any) -> None:
        monkeypatch.setattr("trading.core.config.settings", settings.model_copy(update=changes))

    return use


def test_the_roster_follows_the_style(style) -> None:
    style(desk_style="classic")
    assert active_agents() == tuple(CHARTERS)
    style(desk_style="conviction")
    assert active_agents() == CONVICTION_ROSTER == ("street", "scout", "creative")


def test_the_owner_can_bring_any_voice_back(style) -> None:
    style(desk_style="conviction", agents_active="Quant, scout, nobody")
    assert active_agents() == ("quant", "scout")
    style(desk_style="conviction", agents_active="nobody")
    assert active_agents() == CONVICTION_ROSTER


def test_only_the_roster_is_asked_and_it_gets_the_desks_questions(tmp_path: Path) -> None:
    asked: list[str] = []

    def llm(system: str, prompt: str) -> dict[str, Any]:
        asked.append(system)
        return {
            "stance": "bullish",
            "take": "t",
            "prediction": {
                "subject": "GEN",
                "direction": "up",
                "horizon_days": 10,
                "confidence": 0.6,
                "statement": "s",
                "sources": [],
            },
        }

    mem = MemoryStore(tmp_path / "memory")
    ladder = {"source": "conviction_board", "ranked": [{"symbol": "GEN", "rank": 1}]}
    run_committee({"candidate_ladder": ladder}, mem, llm=llm, agents=CONVICTION_ROSTER)
    mem.close()
    spoke = [name for name, charter in CONVICTION_CHARTERS.items() if charter in asked]
    assert spoke == list(CONVICTION_ROSTER)
    assert not any(CHARTERS[name] in asked for name in CHARTERS)
