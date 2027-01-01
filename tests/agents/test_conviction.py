"""The conviction desk's measurements and rules (agents/conviction.py)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading.agents import conviction as cv
from trading.core.types import (
    AccountSnapshot,
    AssetClass,
    Fill,
    Instrument,
    Order,
    Position,
    Side,
)
from trading.execution import OrderStore
from trading.runner.state import RunnerStore
from trading.selection.screens import Fundamentals

NOW = datetime(2026, 12, 31, 21, tzinfo=timezone.utc)
DAYS = pd.bdate_range(end="2026-12-31", periods=260, tz="UTC")


def path(*points: tuple[int, float]) -> pd.Series:
    """A price series through (day, price) points, straight lines between."""
    x, y = zip(*points, strict=True)
    return pd.Series(np.interp(range(260), x, y), index=DAYS)


FLAT = path((0, 100), (259, 100))
#: Halved a while ago, then another 12% in one day, five sessions ago.
DROPPED = path((0, 200), (100, 200), (200, 130), (253, 130), (254, 114), (259, 116))
SLID = path((0, 200), (100, 200), (259, 130))  # genuinely low, but no sudden drop
EASED = path((0, 200), (100, 200), (259, 140))  # 30% off and no sudden drop
#: Fell 12% in a day and stands 30% below its high: not low enough for full size.
DIPPED = path((0, 200), (100, 200), (200, 160), (253, 160), (254, 140), (259, 140))
NEAR_HIGH = path((0, 100), (259, 150))


def great(symbol: str, **changes: float) -> Fundamentals:
    facts = {
        "gross_margin": 0.7,
        "profit_margin": 0.3,
        "fcf_margin": 0.3,
        "roe": 0.4,
        "revenue_growth": 0.2,
        "debt_to_equity": 0.2,
        "market_cap": 2e11,
    }
    return Fundamentals(symbol=symbol, name=f"{symbol} Inc", sector="Tech", **{**facts, **changes})


def weak(symbol: str) -> Fundamentals:
    return great(symbol, gross_margin=0.1, profit_margin=0.01, roe=0.02, fcf_margin=0.0)


def board(**closes: pd.Series) -> dict:
    return cv.build_conviction_board(
        closes,
        bench=FLAT,
        fundamentals={s: (weak(s) if s.startswith("W") else great(s)) for s in closes},
        watchlist=["MINE", "HIGH"],
    )


class TestPriceSetup:
    def test_a_sudden_drop_is_measured_against_spy(self) -> None:
        facts = cv.price_facts(DROPPED, FLAT)
        assert facts is not None
        assert facts["sudden_drop"]["sessions_ago"] == 5
        assert facts["sudden_drop"]["size_vs_spy"] == pytest.approx(114 / 130 - 1, abs=0.01)
        assert facts["off_52w_high"] == pytest.approx(116 / 200 - 1, abs=0.001)
        assert cv.setup_of(facts) == "sudden_drop"

    def test_the_whole_market_falling_is_not_a_sudden_drop(self) -> None:
        crash = path((0, 200), (253, 130), (254, 114), (259, 116))
        facts = cv.price_facts(crash, crash)
        assert facts is not None and "sudden_drop" not in facts

    def test_cheap_without_a_drop_is_the_weaker_setup(self) -> None:
        facts = cv.price_facts(SLID, FLAT)
        assert facts is not None and cv.setup_of(facts) == "on_sale"

    def test_a_third_off_without_a_drop_only_matters_for_the_watchlist(self) -> None:
        facts = cv.price_facts(EASED, FLAT)
        assert facts is not None and cv.setup_of(facts) == "getting_cheap"
        b = board(MINE=EASED, GOOD=EASED)
        assert [r["symbol"] for r in b["screens"]["watchlist"]] == ["MINE"]
        assert b["screens"]["sudden_drop"] == b["screens"]["on_sale"] == []

    def test_near_the_high_is_no_setup(self) -> None:
        facts = cv.price_facts(NEAR_HIGH, FLAT)
        assert facts is not None and cv.setup_of(facts) is None

    def test_market_state(self) -> None:
        assert cv.market_state(NEAR_HIGH) == "rising"
        assert cv.market_state(SLID) == "falling"
        assert cv.market_state(NEAR_HIGH.iloc[-50:]) == "unknown"


class TestBoard:
    def test_watchlist_names_are_on_it_whatever_their_price(self) -> None:
        b = board(MINE=DROPPED, HIGH=NEAR_HIGH)
        assert [r["symbol"] for r in b["watchlist_status"]] == ["MINE", "HIGH"]
        assert [r["symbol"] for r in b["screens"]["watchlist"]] == ["MINE"]

    def test_quality_is_required_outside_the_watchlist(self) -> None:
        b = board(GOOD=DROPPED, WEAK=DROPPED, GOODSLID=SLID)
        assert [r["symbol"] for r in b["screens"]["sudden_drop"]] == ["GOOD"]
        assert [r["symbol"] for r in b["screens"]["on_sale"]] == ["GOODSLID"]

    def test_full_size_needs_a_low_price_and_a_large_company(self) -> None:
        small = {"SMALL": great("SMALL", market_cap=9e9)}
        b = cv.build_conviction_board(
            {"LOW": DROPPED, "DIP": DIPPED, "SMALL": DROPPED},
            bench=FLAT,
            fundamentals={"LOW": great("LOW"), "DIP": great("DIP"), **small},
            watchlist=[],
        )
        rows = b["screens"]["sudden_drop"]
        assert [(r["symbol"], r["full_size"]) for r in rows] == [
            ("LOW", True),
            ("SMALL", False),
            ("DIP", False),
        ]
        # A small company needs the sudden drop to be looked at at all.
        slid = cv.build_conviction_board(
            {"SMALL": SLID}, bench=FLAT, fundamentals=small, watchlist=[]
        )
        assert slid["screens"]["on_sale"] == []

    def test_a_name_without_accounts_is_skipped_out_loud(self) -> None:
        b = cv.build_conviction_board({"X": DROPPED}, bench=FLAT, fundamentals={}, watchlist=[])
        assert not b["screens"]["sudden_drop"]
        assert "X" in b["warnings"][0]

    def test_old_prices_are_not_low_prices(self) -> None:
        b = board(MINE=DROPPED.iloc[:-10])
        assert not b["watchlist_status"]
        assert "MINE" in b["warnings"][0]

    def test_owned_names_are_measured_even_when_dear(self) -> None:
        b = cv.build_conviction_board(
            {"OWN": NEAR_HIGH},
            bench=FLAT,
            fundamentals={"OWN": great("OWN")},
            watchlist=[],
            holdings=["OWN"],
        )
        assert cv.board_rows(b)["OWN"]["last"] == 150

    def test_a_failed_board_blocks_and_says_why(self, tmp_path: Path) -> None:
        b = cv.assemble_board(
            tmp_path,
            closes={},
            load=lambda s: None,
            fundamentals_path=tmp_path / "f.parquet",
            refresh=False,
        )
        assert "no SPY prices" in b["unavailable"]
        assert cv.shortlist(b, hands_off=set(), excluded=set(), holdings=set(), limit=10) == []


class TestShortlist:
    def picks(self, **kw: object) -> dict[str, str]:
        args = {"hands_off": set(), "excluded": set(), "holdings": set(), "limit": 10, **kw}
        b = board(MINE=DROPPED, GOOD=DROPPED, GOODSLID=SLID)
        return {p["symbol"]: p["role"] for p in cv.shortlist(b, **args)}  # type: ignore[arg-type]

    def test_holdings_then_watchlist_then_screens(self) -> None:
        assert list(self.picks(holdings={"OLD"})) == ["OLD", "MINE", "GOOD", "GOODSLID"]

    def test_the_owners_shares_get_advice_only(self) -> None:
        assert self.picks(hands_off={"MINE"})["MINE"] == "advice"

    def test_banned_names_are_not_even_checked(self) -> None:
        assert "GOOD" not in self.picks(excluded={"GOOD"})

    def test_the_limit_holds(self) -> None:
        assert len(self.picks(limit=2)) == 2


PASS = {"passes": True, "tier": "proven", "why": "fine", "thesis": "intact"}
FAIL = {"passes": False, "why": "not best in class", "thesis": "intact"}
PLAN = {
    "opened_at": (NOW - timedelta(days=40)).isoformat(),
    "entry_price": 100.0,
    "target_price": 150.0,
}


def rules(proposed: dict[str, float], **kw: object) -> tuple[dict[str, float], dict[str, str]]:
    args = {
        "prior_weights": {"OLD": 0.08},
        "book": {"OLD": PLAN},
        "checks": {"NEW": PASS, "BAD": FAIL, "OLD": PASS},
        "prices": {"OLD": 90.0},
        "now": NOW,
        **kw,
    }
    weights, notes = cv.enforce(proposed, **args)  # type: ignore[arg-type]
    return weights, {n["symbol"]: n["action"] for n in notes}


class TestRules:
    def test_no_check_no_purchase(self) -> None:
        weights, notes = rules({"NEW": 0.08, "BAD": 0.08, "NOCHECK": 0.08, "OLD": 0.08})
        assert weights == {"OLD": 0.08, "NEW": 0.08}
        assert notes == {"BAD": "not bought", "NOCHECK": "not bought"}

    def test_a_holding_that_only_fell_is_kept(self) -> None:
        weights, notes = rules({})
        assert weights == {"OLD": 0.08} and notes == {"OLD": "kept"}

    @pytest.mark.parametrize(
        "changes",
        [
            {"prices": {"OLD": 151.0}},
            {"now": NOW + timedelta(days=330)},
            {"checks": {"OLD": {**FAIL, "thesis": "broken"}}},
        ],
    )
    def test_target_a_year_or_a_broken_business_allow_a_sale(self, changes: dict) -> None:
        weights, notes = rules({}, **changes)
        assert weights == {} and notes == {"OLD": "sale allowed"}

    def test_a_weaker_story_alone_does_not(self) -> None:
        weights, _ = rules({}, checks={"OLD": {**FAIL, "thesis": "weaker"}})
        assert weights == {"OLD": 0.08}

    def test_adding_to_a_holding_needs_a_passed_check(self) -> None:
        weights, notes = rules({"OLD": 0.10}, checks={"OLD": FAIL})
        assert weights == {"OLD": 0.08} and notes == {"OLD": "not added to"}
        assert rules({"OLD": 0.10})[0] == {"OLD": 0.10}

    def test_a_purchase_the_owner_rejected_is_not_a_holding(self) -> None:
        weights, _ = rules({}, live_symbols=set())
        assert weights == {}

    def test_the_owners_own_shares_never_get_a_target(self) -> None:
        weights, _ = rules({"NEW": 0.08}, blocked=frozenset({"NEW"}))
        assert "NEW" not in weights

    def test_a_loss_making_leader_is_capped_lower(self) -> None:
        weights, notes = rules({"NEW": 0.10}, checks={"NEW": {**PASS, "tier": "pre_profit"}})
        assert weights["NEW"] == cv.MAX_WEIGHT_HALF and notes["NEW"] == "capped"

    def test_a_price_that_is_not_low_yet_gets_half_the_size(self) -> None:
        weights, notes = rules({"NEW": 0.10}, half_size=frozenset({"NEW"}))
        assert weights["NEW"] == cv.MAX_WEIGHT_HALF and notes["NEW"] == "capped"
        # A holding above that size is kept, only not topped up at a higher price.
        weights, notes = rules({"OLD": 0.10}, half_size=frozenset({"OLD"}))
        assert weights["OLD"] == 0.08 and notes["OLD"] == "capped"

    def test_eight_names_is_the_most(self) -> None:
        names = {f"N{i}": 0.05 for i in range(10)}
        weights, _ = rules(names, checks=dict.fromkeys(names, PASS), book={}, prior_weights={})
        assert len(weights) == cv.MAX_NAMES


class TestBook:
    def test_a_plan_is_written_at_purchase_and_dropped_at_sale(self, tmp_path: Path) -> None:
        book = cv.update_book(
            {"OLD": PLAN},
            {"NEW": 0.08},
            checks={"NEW": {**PASS, "thesis_breakers": ["loses its biggest client"]}},
            rows={"NEW": {"high_52w": 200.0, "setup": "sudden_drop"}},
            prices={"NEW": 116.0},
            now=NOW,
        )
        cv.save_book(tmp_path, book)
        saved = cv.load_book(tmp_path)
        assert list(saved) == ["NEW"]
        assert saved["NEW"]["target_price"] == 200.0
        assert saved["NEW"]["review_by"] == "2027-12-31"

    def test_a_split_moves_the_plan_with_it(self) -> None:
        book = {"OLD": {**PLAN, "avg_cost": 100.0}}
        after = cv.sync_book(book, {"OLD": 10.0})["OLD"]
        assert after["target_price"] == 15.0 and after["entry_price"] == 10.0
        # Buying more at a lower price is not a split.
        assert cv.sync_book(book, {"OLD": 85.0})["OLD"]["target_price"] == 150.0

    def test_an_unreadable_book_is_empty_not_a_crash(self, tmp_path: Path) -> None:
        cv.book_path(tmp_path).parent.mkdir(parents=True)
        cv.book_path(tmp_path).write_text("{broken")
        assert cv.load_book(tmp_path) == {}


class TestSavedBoard:
    def test_an_old_board_is_marked(self, tmp_path: Path) -> None:
        cv.save_board(tmp_path, board(MINE=DROPPED))
        fresh = cv.load_board(tmp_path, now=NOW)
        assert fresh is not None and "unavailable" not in fresh
        old = cv.load_board(tmp_path, now=NOW + timedelta(days=9))
        assert old is not None and "days old" in old["unavailable"]

    def test_the_ladder_speaks_the_agents_language(self) -> None:
        b = board(MINE=DROPPED, GOOD=DROPPED)
        ladder = cv.ladder_from_board(
            b, ["MINE", "GOOD", "GONE"], base={"quote_currencies": {}, "shadow_sector_map": {}}
        )
        assert ladder["source"] == "conviction_board"
        assert [(r["rank"], r["symbol"]) for r in ladder["ranked"]] == [(1, "MINE"), (2, "GOOD")]
        assert 0 <= ladder["ranked"][0]["pctile_52w"] <= 1
        assert ladder["quote_currencies"]["GOOD"] == "USD"
        json.dumps(ladder)


def test_the_watchlist_includes_names_added_from_telegram(tmp_path: Path) -> None:
    (tmp_path / "operator_watchlist.json").write_text("{broken")
    fallback = cv.watchlist_symbols(tmp_path)
    assert "NVDA" in fallback and "GOOG" in fallback


class TestWhoseShares:
    """A target on a stock the owner bought himself would resize his position."""

    def account(self, state: Path, **held: tuple[float, float]) -> None:
        positions = {}
        for symbol, (quantity, cost) in held.items():
            instrument = Instrument(symbol=symbol, asset_class=AssetClass.EQUITY)
            positions[instrument.key] = Position(
                instrument=instrument, quantity=quantity, avg_price=cost
            )
        RunnerStore(state / "runner.db").save_snapshot(
            AccountSnapshot(ts=NOW, cash=1.0, equity=1.0, positions=positions)
        )

    def trade(self, state: Path, order_id: str, symbol: str, side: Side, quantity: float) -> None:
        store = OrderStore(state / "orders.db")
        store.save_order(
            Order(
                client_order_id=order_id,
                instrument=Instrument(symbol=symbol, asset_class=AssetClass.EQUITY),
                side=side,
                quantity=quantity,
                created_at=NOW,
            )
        )
        store.save_fill(
            Fill(order_id=order_id, ts=NOW, quantity=quantity, price=10.0, exec_id=order_id),
            client_order_id=order_id,
        )
        store.close()

    def test_the_share_count_decides(self, tmp_path: Path) -> None:
        # NVDA as it really went: the desk's 40 were sold, then he bought 135.
        self.trade(tmp_path, "20260930-1", "NVDA", Side.BUY, 40)
        self.trade(tmp_path, "manual-close", "NVDA", Side.SELL, 40)
        self.trade(tmp_path, "20261023-1", "GEN", Side.BUY, 200)
        self.trade(tmp_path, "20261023-2", "MIXED", Side.BUY, 10)
        self.trade(tmp_path, "manual-1", "TYPED", Side.BUY, 5)
        self.account(tmp_path, NVDA=(135, 153.0), GEN=(200, 22.0), MIXED=(25, 9.0), TYPED=(5, 10.0))
        assert cv.own_shares(tmp_path) == {"NVDA", "MIXED", "TYPED"}

    def test_a_split_does_not_turn_the_desks_shares_into_his(self, tmp_path: Path) -> None:
        self.trade(tmp_path, "20261023-1", "GEN", Side.BUY, 20)
        cv.save_book(tmp_path, {"GEN": {**PLAN, "avg_cost": 100.0}})
        self.account(tmp_path, GEN=(200, 10.0))
        assert cv.own_shares(tmp_path) == set()

    def test_when_in_doubt_they_are_his(self, tmp_path: Path) -> None:
        assert cv.own_shares(tmp_path) is None  # no snapshot at all
        self.account(tmp_path, NVDA=(135, 153.0))
        assert cv.own_shares(tmp_path) == {"NVDA"}  # no ledger
        (tmp_path / "orders.db").write_text("not a database")
        assert cv.own_shares(tmp_path) == {"NVDA"}
