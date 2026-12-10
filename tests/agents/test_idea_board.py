r"""The idea board must surface more than momentum, and say why.

2026-12-10: two months of the same momentum names while the regime read bear.
These tests build synthetic universes where the right answer is known.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading.agents.idea_board import (
    REVIEW_SLOTS,
    build_idea_board,
    idea_symbols,
    market_state,
    required_from_board,
    screen_pullback_support,
)
from trading.agents.pm_reasoning import _candidate_review_plan

N = 400


def _universe(seed: int = 0) -> tuple[pd.DataFrame, dict[str, str]]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=N, tz="UTC")
    cols, sectors = {}, {}
    for sec_i, sec in enumerate(["Tech", "Health", "Energy", "Utilities", "Financials"]):
        for j in range(8):
            sym = f"{sec[:3].upper()}{j}"
            drift = 0.0003 + 0.0001 * sec_i
            rets = rng.normal(drift, 0.012, N)
            cols[sym] = 100 * np.exp(np.cumsum(rets))
            sectors[sym] = sec
    return pd.DataFrame(cols, index=idx), sectors


def _add_pullback_name(px: pd.DataFrame, sectors: dict[str, str]) -> None:
    """Strong 18-month uptrend, ~20% pullback onto its 200d, turning up."""
    n = len(px)
    up = np.linspace(0, np.log(2.6), n - 60)
    down = up[-1] + np.linspace(0, np.log(0.80), 55)
    turn = down[-1] + np.linspace(0, 0.02, 5)
    path = 50 * np.exp(np.concatenate([up, down, turn]))
    px["NVPB"] = path
    sectors["NVPB"] = "Tech"


class TestPullbackToSupport:
    def test_a_trend_pulled_back_to_support_is_found(self) -> None:
        px, sectors = _universe()
        _add_pullback_name(px, sectors)
        sma200 = px["NVPB"].iloc[-200:].mean()
        # sanity: the synthetic name really sits near its 200d
        assert abs(px["NVPB"].iloc[-1] / sma200 - 1) < 0.04
        rows = screen_pullback_support(px, sectors, 8)
        assert "NVPB" in [r["symbol"] for r in rows]
        row = next(r for r in rows if r["symbol"] == "NVPB")
        assert 0.10 <= row["off_52w_high"] <= 0.35
        assert row["support"] in {"200d", "50d"}

    def test_a_collapsing_name_is_not_called_a_pullback(self) -> None:
        px, sectors = _universe()
        px["DEAD"] = 100 * np.exp(np.linspace(0, np.log(0.3), len(px)))
        sectors["DEAD"] = "Tech"
        assert "DEAD" not in [r["symbol"] for r in screen_pullback_support(px, sectors, 50)]


class TestBoard:
    def test_every_screen_is_present_with_its_source(self) -> None:
        px, sectors = _universe()
        _add_pullback_name(px, sectors)
        board = build_idea_board(
            px, sector_map=sectors, momentum_ranked=list(px.columns[:10]), regime="bull/calm"
        )
        assert board is not None
        assert set(board["screens"]) == set(REVIEW_SLOTS["neutral"])
        for source, rows in board["screens"].items():
            assert all(r["source"] == source for r in rows)
        assert "momentum_factor_1m" in board["market_statistics"]
        assert board["sector_strength"]

    def test_too_little_history_returns_none(self) -> None:
        px, sectors = _universe()
        assert build_idea_board(px.iloc[-100:], sector_map=sectors, momentum_ranked=[]) is None

    def test_bear_regime_forces_risk_off(self) -> None:
        assert market_state({"breadth_above_200d": 0.9}, "bear") == "risk_off"

    def test_weak_breadth_is_risk_off_without_a_regime(self) -> None:
        assert market_state({"breadth_above_200d": 0.3}, None) == "risk_off"


class TestRequiredReview:
    def _board(self, state: str) -> dict:
        screens = {
            "momentum_slow": [{"symbol": f"M{i}"} for i in range(8)],
            "momentum_fast_rel": [{"symbol": f"F{i}"} for i in range(8)],
            "pullback_support": [{"symbol": f"P{i}"} for i in range(8)],
            "sector_rotation": [{"symbol": f"R{i}"} for i in range(8)],
            "defensive_lowvol": [{"symbol": f"D{i}"} for i in range(8)],
        }
        return {"market_state": state, "review_slots": REVIEW_SLOTS[state], "screens": screens}

    def test_risk_off_cuts_mandatory_momentum_and_adds_other_screens(self) -> None:
        board = self._board("risk_off")
        allowed = idea_symbols(board)
        req, by = required_from_board(
            board, allowed=allowed, mechanical=[f"M{i}" for i in range(8)]
        )
        assert len(by["momentum_slow"]) == 3
        assert len(by["pullback_support"]) == 4
        assert len(by["defensive_lowvol"]) == 4
        assert len(req) == sum(REVIEW_SLOTS["risk_off"].values())

    def test_held_and_excluded_names_never_become_required(self) -> None:
        board = self._board("neutral")
        allowed = idea_symbols(board) - {"P0", "P1"}
        req, by = required_from_board(board, allowed=allowed, mechanical=[])
        assert "P0" not in req and "P1" not in req
        assert len(by["pullback_support"]) == 4  # the next eligible names fill in

    def test_a_name_in_two_screens_is_counted_once(self) -> None:
        board = self._board("neutral")
        board["screens"]["pullback_support"].insert(0, {"symbol": "F0"})
        req, _ = required_from_board(board, allowed=idea_symbols(board), mechanical=[])
        assert req.count("F0") == 1


def test_pm_review_plan_uses_the_board_when_present() -> None:
    board = TestRequiredReview()._board("risk_off")
    ctx = {
        "candidate_ladder": {
            "ranked": [{"symbol": f"M{i}"} for i in range(8)],
            "selected_mechanical": [f"M{i}" for i in range(8)],
            "idea_board": board,
        }
    }
    stocks = tuple(sorted(idea_symbols(board)))
    plan = _candidate_review_plan(ctx, stocks=stocks, held=frozenset(), excluded=frozenset())
    assert plan["market_state"] == "risk_off"
    assert len(plan["mechanical_to_review"]) == 3
    assert plan["mechanical_deprioritized"] == [f"M{i}" for i in range(3, 8)]
    assert any(s.startswith("P") for s in plan["required_symbols"])
    assert any(s.startswith("D") for s in plan["required_symbols"])


def test_pm_review_plan_without_a_board_is_unchanged() -> None:
    ctx = {
        "candidate_ladder": {
            "ranked": [{"symbol": s} for s in ("A", "B", "C", "D", "E")],
            "selected_mechanical": ["A", "B"],
        }
    }
    plan = _candidate_review_plan(
        ctx, stocks=("A", "B", "C", "D", "E"), held=frozenset(), excluded=frozenset()
    )
    assert plan["required_symbols"] == ["A", "B", "C", "D", "E"]
    assert "review_by_source" not in plan


@pytest.mark.parametrize("state", list(REVIEW_SLOTS))
def test_slot_tables_cover_every_source(state: str) -> None:
    from trading.agents.idea_board import SOURCES

    assert set(REVIEW_SLOTS[state]) == set(SOURCES)


def test_a_252_bar_frame_like_the_live_runner_builds_a_board() -> None:
    """The live runner loads exactly 252 bars; the first version needed 260."""
    px, sectors = _universe()
    _add_pullback_name(px, sectors)
    px = px.iloc[-252:]
    board = build_idea_board(px, sector_map=sectors, momentum_ranked=["TEC0"], regime="bear")
    assert board is not None
    assert board["market_state"] == "risk_off"
    assert "NVPB" in [r["symbol"] for r in board["screens"]["pullback_support"]]


def test_a_missing_board_is_loud_on_the_pm_card() -> None:
    from trading.agents.pm import _format_idea_sources

    ctx = {
        "candidate_ladder": {
            "ranked": [{"symbol": "A"}],
            "selected_mechanical": ["A"],
            "idea_board_unavailable": "only 100 bars, need 230",
        }
    }
    plan = _candidate_review_plan(ctx, stocks=("A",), held=frozenset(), excluded=frozenset())
    lines = _format_idea_sources({"candidate_review_plan": plan, "weights": {}})
    assert lines and "idea board missing" in lines[0] and "100 bars" in lines[0]
