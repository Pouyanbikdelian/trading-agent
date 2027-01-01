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


#: The S&P: up 1% one day, back the next, flat over the year.
SPX = pd.Series(np.where(np.arange(260) % 2 == 0, 101.0, 100.0), index=DAYS)


def path(*points: tuple[int, float], power: float = 3.0) -> pd.Series:
    """Straight lines between (day, price) points, and ``power`` times the S&P's daily moves."""
    x, y = zip(*points, strict=True)
    return pd.Series(np.interp(range(260), x, y) * (1 + power * (SPX / 100 - 1)), index=DAYS)


#: Halved in eight months, with a selling climax at the end.
CRASH = ((0, 200), (100, 200), (250, 140), (259, 100))
CRASHED = path(*CRASH)
#: Down by more than half, and back on its way up for four months.
RECOVERING = path((0, 200), (60, 200), (180, 90), (259, 130))
#: The same turn, but the high is only four months old.
TOO_SOON = path((0, 100), (170, 200), (200, 100), (259, 145))
#: As far down as the others, moving half as much as the S&P.
SLOW = path(*CRASH, power=0.5)
#: A steady slide: no climax, no turn.
SLIDING = path((0, 200), (100, 200), (259, 130))
NEAR_HIGH = path((0, 100), (259, 150))
#: A small dip of a slow mover.
DIP = path((0, 100), (230, 150), (259, 130), power=0.5)
#: Up by half in six months and standing at its high.
RUNNING = path((0, 100), (130, 100), (259, 155))


def great(symbol: str, **changes: float) -> Fundamentals:
    facts = {
        "gross_margin": 0.7,
        "profit_margin": 0.3,
        "fcf_margin": 0.3,
        "roe": 0.4,
        "revenue_growth": 0.1,
        "debt_to_equity": 0.2,
        "market_cap": 2e11,
        "worst_margin": 0.2,
    }
    return Fundamentals(symbol=symbol, name=f"{symbol} Inc", sector="Tech", **{**facts, **changes})


def weak(symbol: str) -> Fundamentals:
    return great(symbol, gross_margin=0.1, profit_margin=0.01, roe=0.02, fcf_margin=0.0)


def board(**closes: pd.Series) -> dict:
    return cv.build_conviction_board(
        closes,
        bench=SPX,
        fundamentals={s: (weak(s) if s.startswith("W") else great(s)) for s in closes},
        watchlist=["MINE", "HIGH"],
    )


def facts(series: pd.Series) -> dict:
    out = cv.price_facts(series, SPX)
    assert out is not None
    return out


class TestPriceSetup:
    def test_rebound_power_is_the_move_on_days_the_market_rises(self) -> None:
        level = path((0, 100), (259, 100), power=2.0)
        assert cv.rebound_power(level, SPX) == pytest.approx(2.0, abs=0.01)
        # A short history is no answer.
        assert cv.rebound_power(level.iloc[-40:], SPX.iloc[-40:]) is None

    def test_extreme_selling_after_a_fall_is_ready_before_the_rebound(self) -> None:
        f = facts(CRASHED)
        assert f["rsi_low_2w"] <= cv.OVERSOLD and not f["rising"]
        assert f["off_52w_high"] == pytest.approx(100 / 206 - 1, abs=0.001)
        assert cv.setup_of(f) == "oversold" and cv.waiting_for(f) == []

    def test_a_price_that_has_turned_up_is_ready_too(self) -> None:
        assert cv.setup_of(facts(RECOVERING)) == "rising"

    def test_a_slow_mover_is_not_bought_however_far_it_fell(self) -> None:
        f = facts(SLOW)
        assert f["off_52w_high"] < -0.45 and cv.setup_of(f) is None
        assert any("more rebound power" in w for w in cv.waiting_for(f))

    def test_a_slide_without_climax_or_turn_waits(self) -> None:
        assert cv.waiting_for(facts(SLIDING)) == ["extreme selling or a price that is rising again"]

    def test_an_unproven_company_needs_a_long_fall_and_the_turn(self) -> None:
        """Young stocks bought within six months of the high: 36% made money."""
        assert cv.setup_of(facts(RECOVERING), kind="demand") == "rising"
        assert cv.setup_of(facts(TOO_SOON)) == "rising"
        assert cv.waiting_for(facts(TOO_SOON), kind="demand") == [
            "a longer fall (4 months, needs 6)"
        ]
        assert "a price that is rising again" in cv.waiting_for(facts(CRASHED), kind="demand")

    def test_a_solid_winner_needs_a_dip_and_no_signal(self) -> None:
        """The owner: "a good buy even if the stock temporarily goes down"."""
        assert cv.setup_of(facts(DIP), kind="solid") == "dip"
        assert cv.setup_of(facts(SLIDING), kind="solid") == "dip"
        assert cv.setup_of(facts(DIP)) is None
        high = facts(NEAR_HIGH)["high_52w"]
        assert cv.waiting_for(facts(NEAR_HIGH), kind="solid") == [
            f"a lower price, from {high * 0.9:,.2f}"
        ]

    def test_near_the_high_it_names_the_price_it_waits_for(self) -> None:
        f = facts(NEAR_HIGH)
        assert cv.setup_of(f) is None
        assert f"{f['high_52w'] * 0.75:,.2f}" in cv.waiting_for(f)[0]

    def test_support_and_resistance_are_where_it_turned(self) -> None:
        waves = path((0, 100), (60, 160), (120, 90), (180, 150), (259, 120), power=0.0)
        f = facts(waves)
        assert f["support"] == 90 and f["resistance"] == 150

    def test_a_sudden_drop_keeps_its_date_for_the_company_check(self) -> None:
        f = facts(path((0, 200), (253, 130), (254, 105), (259, 104), power=0.0))
        assert f["sudden_drop"]["sessions_ago"] == 5

    def test_sizes_follow_the_fall_and_the_market(self) -> None:
        down, half = {"off_52w_high": -0.3}, {"off_52w_high": -0.55}
        assert cv.size_for(down, "calm") == cv.size_for(down, "nervous") == cv.WEIGHT
        assert cv.size_for(down, "panic") == cv.PANIC_WEIGHT
        assert cv.size_for(half, "calm") == cv.size_for(half, "panic") == cv.MAX_WEIGHT

    def test_market_state(self) -> None:
        assert cv.market_state(NEAR_HIGH) == "rising"
        assert cv.market_state(SLIDING) == "falling"
        assert cv.market_state(NEAR_HIGH.iloc[-50:]) == "unknown"

    def test_big_demand_may_be_bought_near_the_high(self) -> None:
        """The owner: "one of a kind with momentum, real big demand"."""
        f, demand = facts(RUNNING), {"kind": "demand", "growth": 0.4}
        assert cv.setup_of(f, **demand) == "momentum"
        # Not for its price alone, and not while the market is nervous.
        assert cv.waiting_for(f, kind="demand", growth=0.1)[0].startswith("a lower price")
        assert cv.waiting_for(f, **demand, calm=False) == ["a normal market"]
        assert cv.waiting_for(facts(NEAR_HIGH), **demand) == [
            "a stronger rise (+19% in six months, needs +30%)"
        ]
        slow = facts(path((0, 100), (130, 100), (259, 155), power=0.5))
        assert cv.waiting_for(slow, **demand) == ["more rebound power (0.7, needs 1.5)"]

    def test_between_the_two_it_names_both_prices(self) -> None:
        f = facts(path((0, 100), (230, 200), (259, 165)))
        need = cv.waiting_for(f, kind="demand", growth=0.4)[0]
        assert f"from {f['high_52w'] * 0.9:,.2f}, or a lower price" in need


@pytest.mark.parametrize(
    ("company", "off", "kind"),
    [
        (great("X", market_cap=3e12, revenue_growth=0.6), -0.02, "solid"),
        # Micron and AMD are as big, but lost money or nearly did in one of the last four years.
        (great("X", market_cap=8e11, worst_margin=-0.37), -0.44, "rebound"),
        (great("X", market_cap=8e11, worst_margin=None), -0.44, "rebound"),
        (great("X", market_cap=4e11), -0.02, "rebound"),
        # The same company is bought for its demand near the high and as a rebound after a fall.
        (great("X", revenue_growth=0.3), -0.02, "demand"),
        (great("X", revenue_growth=0.3), -0.30, "rebound"),
        (great("X", market_cap=9e9), -0.30, "demand"),
        (weak("X"), -0.30, "demand"),
        (None, -0.30, "demand"),
    ],
)
def test_the_three_kinds(company: Fundamentals | None, off: float, kind: str) -> None:
    assert cv.kind_of(company, off) == kind


class TestBoard:
    def test_watchlist_names_are_on_it_whatever_their_price(self) -> None:
        b = board(MINE=CRASHED, HIGH=NEAR_HIGH)
        assert [r["symbol"] for r in b["watchlist_status"]] == ["MINE", "HIGH"]
        assert [r["symbol"] for r in b["screens"]["watchlist"]] == ["MINE"]
        assert "a lower price" in b["watchlist_status"][1]["waiting_for"][0]

    def screens(self, closes: dict, names: dict, **kw: list[str]) -> dict[str, list[str]]:
        b = cv.build_conviction_board(closes, bench=SPX, fundamentals=names, watchlist=[], **kw)
        return {k: [r["symbol"] for r in rows] for k, rows in b["screens"].items() if rows}

    def test_others_must_be_proven_and_large(self) -> None:
        names = {"GOOD": great("GOOD"), "WEAK": weak("WEAK"), "TINY": great("TINY", market_cap=9e9)}
        assert self.screens(dict.fromkeys(names, CRASHED), names) == {"fallen": ["GOOD"]}

    def test_or_their_sales_show_big_demand(self) -> None:
        """It can be any theme. What counts is that customers are really buying."""
        boom, fine = great("BOOM", market_cap=9e9, revenue_growth=0.6), weak("FINE")
        closes = dict.fromkeys(("BOOM", "FINE"), RECOVERING)
        assert self.screens(closes, {"BOOM": boom, "FINE": fine}) == {"fallen": ["BOOM"]}

    def test_momentum_is_bought_in_a_normal_market_and_shown_in_any(self) -> None:
        names = {"HOT": great("HOT", revenue_growth=0.4), "SLOW": great("SLOW")}
        closes = dict.fromkeys(names, RUNNING)
        assert self.screens(closes, names) == {"momentum": ["HOT"]}
        nervous = cv.build_conviction_board(
            closes, bench=SPX, fundamentals=names, watchlist=[], calm=False
        )
        assert not any(nervous["screens"].values())
        assert [r["symbol"] for r in nervous["when_normal"]] == ["HOT"]

    def test_giants_have_a_screen_of_their_own(self) -> None:
        names = {"BIG": great("BIG", market_cap=9e11), "GOOGL": great("GOOGL", market_cap=3e12)}
        # A second class of shares is not a second company.
        assert self.screens(dict.fromkeys(names, DIP), names) == {"solid": ["BIG"]}

    def test_a_giant_it_can_not_judge_is_named(self) -> None:
        unsure = great("BIG", market_cap=9e11, worst_margin=None)
        b = cv.build_conviction_board(
            {"BIG": DIP}, bench=SPX, fundamentals={"BIG": unsure}, watchlist=[]
        )
        assert not b["screens"]["solid"]
        assert b["warnings"] == ["no yearly accounts for BIG, so not counted as solid winners"]

    def test_the_agents_can_bring_a_company_in(self) -> None:
        names = {"NEWONE": great("NEWONE")}
        found = self.screens({"NEWONE": CRASHED}, names, named=["NEWONE"])
        assert found == {"agents": ["NEWONE"]}

    def test_the_strongest_rebounder_comes_first(self) -> None:
        b = board(SOME=path(*CRASH, power=2.5), MOST=path(*CRASH, power=4.0), SLOW=SLOW)
        assert [r["symbol"] for r in b["screens"]["fallen"]] == ["MOST", "SOME"]

    def test_an_unproven_watchlist_name_waits_for_the_turn(self) -> None:
        young = {"MINE": weak("MINE"), "HIGH": weak("HIGH")}
        b = cv.build_conviction_board(
            {"MINE": RECOVERING, "HIGH": CRASHED},
            bench=SPX,
            fundamentals=young,
            watchlist=["MINE", "HIGH"],
        )
        assert [r["symbol"] for r in b["screens"]["watchlist"]] == ["MINE"]

    def test_a_name_without_accounts_is_skipped_out_loud(self) -> None:
        b = cv.build_conviction_board({"X": CRASHED}, bench=SPX, fundamentals={}, watchlist=[])
        assert not b["screens"]["fallen"]
        assert "X" in b["warnings"][0]

    def test_old_prices_are_not_low_prices(self) -> None:
        b = board(MINE=CRASHED.iloc[:-10])
        assert not b["watchlist_status"]
        assert "MINE" in b["warnings"][0]

    def test_owned_names_are_measured_even_when_dear(self) -> None:
        b = cv.build_conviction_board(
            {"OWN": NEAR_HIGH},
            bench=SPX,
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
        b = board(MINE=CRASHED, GOOD=CRASHED, GOODTOO=path(*CRASH, power=2.5))
        return {p["symbol"]: p["role"] for p in cv.shortlist(b, **args)}  # type: ignore[arg-type]

    def test_holdings_then_watchlist_then_the_rest(self) -> None:
        assert list(self.picks(holdings={"OLD"})) == ["OLD", "MINE", "GOOD", "GOODTOO"]

    def test_no_model_calls_for_names_that_may_not_be_bought(self) -> None:
        full = self.picks(holdings={"OLD"}, hands_off={"MINE"}, places=lambda kind: 0)
        assert full == {"OLD": "holding", "MINE": "advice"}
        rebounds = self.picks(places=lambda kind: 0 if kind == "rebound" else 3)
        assert rebounds == {}

    def test_the_owners_shares_get_advice_only(self) -> None:
        picks = self.picks(hands_off={"MINE"})
        # They come last, so that they never cost a candidate its check.
        assert picks["MINE"] == "advice" and list(picks)[-1] == "MINE"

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
        weights, notes = rules({"NEW": 0.10, "BAD": 0.10, "NOCHECK": 0.10, "OLD": 0.08})
        assert weights == {"OLD": 0.08, "NEW": 0.10}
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

    def test_a_holding_keeps_its_exact_size(self) -> None:
        """A top-up would bring back what the owner had scaled down."""
        weights, notes = rules({"OLD": 0.20})
        assert weights == {"OLD": 0.08} and notes == {"OLD": "not added to"}
        weights, notes = rules({"OLD": 0.07})
        assert weights == {"OLD": 0.08} and notes == {}

    def test_a_limit_on_everything_stops_purchases_and_sells_nothing(self) -> None:
        args = {"prior_weights": {"OLD": 0.65}, "limit": 0.70}
        weights, notes = rules({"OLD": 0.65, "NEW": 0.10}, **args)
        assert weights == {"OLD": 0.65} and notes == {"NEW": "not bought"}
        weights, _ = rules({"OLD": 0.65}, **{**args, "prior_weights": {"OLD": 0.90}})
        assert weights == {"OLD": 0.90}

    def test_a_purchase_the_owner_rejected_is_not_a_holding(self) -> None:
        weights, _ = rules({}, live_symbols=set())
        assert weights == {}

    def test_the_owners_own_shares_never_get_a_target(self) -> None:
        weights, _ = rules({"NEW": 0.08}, blocked=frozenset({"NEW"}))
        assert "NEW" not in weights

    def test_a_purchase_gets_its_full_size_whatever_the_model_says(self) -> None:
        """The owner: "let the bot propose, and I scale down"."""
        weights, notes = rules({"NEW": 0.03}, rows={"NEW": {"off_52w_high": -0.6}})
        assert weights["NEW"] == 0.20 and "NEW" not in notes

    def test_a_holding_is_never_cut_down_to_its_size(self) -> None:
        weights, _ = rules({"OLD": 0.18}, prior_weights={"OLD": 0.18})
        assert weights["OLD"] == 0.18

    def test_around_eight_stocks_at_most_his_own_included(self) -> None:
        names = {f"N{i}": 0.1 for i in range(9)}
        args = {
            "checks": dict.fromkeys([*names, "OLD"], PASS),
            "rows": {n: {"rebound_power": i} for i, n in enumerate(names)},
            "own": ["HIS1", "HIS2", "HIS3"],
        }
        weights, notes = rules({**names, "OLD": 0.08}, **args)
        # His three, the one held, and the four that rebound hardest.
        assert sorted(weights) == ["N5", "N6", "N7", "N8", "OLD"]
        assert notes["N4"] == "not bought"
        # It stops purchases and never forces a sale.
        assert rules({**names, "OLD": 0.08}, **{**args, "most_names": 0})[0] == {"OLD": 0.08}

    def test_three_of_a_kind_his_own_included(self) -> None:
        solid, demand = [f"S{i}" for i in range(3)], ["D0"]
        args = {
            "book": {},
            "checks": dict.fromkeys([*solid, *demand], PASS),
            "rows": {
                **{n: {"kind": "solid", "rebound_power": 1.0} for n in [*solid, "NVDA"]},
                "D0": {"kind": "demand", "rebound_power": 3.0},
            },
            "own": ["NVDA"],
            "most_per_kind": {"solid": 3},
        }
        weights, notes = rules(dict.fromkeys([*solid, *demand], 0.1), **args)
        assert sorted(weights) == ["D0", "S0", "S1"] and notes["S2"] == "not bought"

    def test_momentum_comes_after_what_fell(self) -> None:
        args = {
            "book": {},
            "checks": dict.fromkeys(("HOT", "FELL"), PASS),
            "rows": {
                "HOT": {"kind": "demand", "setup": "momentum", "rebound_power": 3.0},
                "FELL": {"kind": "rebound", "setup": "oversold", "rebound_power": 1.6},
            },
            "most_names": 1,
        }
        assert list(rules({"HOT": 0.1, "FELL": 0.1}, **args)[0]) == ["FELL"]

    def test_a_holding_stays_what_it_was_bought_as(self) -> None:
        """Halfway back to its high a fast grower looks like big demand."""
        args = {
            "book": {"OLD": {**PLAN, "kind": "rebound"}},
            "prior_weights": {"OLD": 0.08},
            "checks": dict.fromkeys(("OLD", "HOT"), PASS),
            "rows": {"OLD": {"kind": "demand"}, "HOT": {"kind": "demand", "setup": "momentum"}},
            "most_per_kind": {"demand": 1},
        }
        assert set(rules({"OLD": 0.08, "HOT": 0.1}, **args)[0]) == {"OLD", "HOT"}

    def test_full_size_or_nothing_in_a_crowded_group(self) -> None:
        names = {f"CHIP{i}": 0.2 for i in range(4)}
        weights, notes = rules(
            names,
            checks=dict.fromkeys(names, PASS),
            rows={n: {"off_52w_high": -0.6} for n in names},
            book={},
            groups_of=lambda s: {"chips": 0.5, "Technology": 0.45},
        )
        # The third would fit at a quarter of its size.
        assert weights == {"CHIP0": 0.2, "CHIP1": 0.2} and notes["CHIP2"] == "not bought"

    def test_the_last_purchase_takes_what_is_left(self) -> None:
        names = {f"N{i}": 0.125 for i in range(8)}
        args = {"checks": dict.fromkeys(names, PASS), "phase": "panic"}
        weights, _ = rules({**names, "OLD": 0.04}, prior_weights={"OLD": 0.04}, **args)
        assert len(weights) == cv.MAX_NAMES and sum(weights.values()) <= 1.0


class TestRealWeights:
    """The simulated book says what was proposed, the account what he accepted."""

    def account(self, tmp_path: Path, **changes: object) -> Path:
        from trading.core.types import AccountSnapshot, AssetClass, Instrument, Position
        from trading.runner.state import RunnerStore

        gen = Instrument(symbol="GEN", asset_class=AssetClass.EQUITY)
        position = Position(instrument=gen, quantity=100, avg_price=40.0, unrealized_pnl=0.0)
        facts = {
            "ts": NOW,
            "cash": 90_000.0,
            "equity": 100_000.0,
            "base_currency": "CHF",
            "fx_rates": {"USD": 0.9},
            "positions": {gen.key: position},
            **changes,
        }
        RunnerStore(tmp_path / "runner.db").save_snapshot(AccountSnapshot(**facts))  # type: ignore[arg-type]
        return tmp_path

    @pytest.fixture(autouse=True)
    def sleeve(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from trading.core import config

        changes = {"agent_pm_sleeve_pct": 0.75, "pm_sleeve_capital_usd": 0.0}
        monkeypatch.setattr(config, "settings", config.settings.model_copy(update=changes))

    def test_a_position_as_a_share_of_the_desks_money(self, tmp_path: Path) -> None:
        # 100 shares at $50 are CHF 4,500, and the desk runs 75% of CHF 100,000.
        found = cv.real_weights(self.account(tmp_path), {"GEN": 50.0})
        assert found == {"GEN": pytest.approx(0.06)}

    def test_the_dollar_limit_makes_the_desk_smaller(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from trading.core import config

        smaller = config.settings.model_copy(update={"pm_sleeve_capital_usd": 50_000.0})
        monkeypatch.setattr(config, "settings", smaller)
        found = cv.real_weights(self.account(tmp_path), {"GEN": 50.0})
        assert found == {"GEN": pytest.approx(0.10)}

    def test_without_an_exchange_rate_or_an_account_it_is_unknown(self, tmp_path: Path) -> None:
        assert cv.real_weights(tmp_path, {}) is None
        assert cv.real_weights(self.account(tmp_path, fx_rates={}), {"GEN": 50.0}) is None


class TestNamedByTheAgents:
    """An agent can bring in a company nobody has on a list. Nothing more."""

    def test_companies_they_argued_for_lately(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from trading.memory.store import MemoryStore

        roster = ("street", "scout", "creative")
        monkeypatch.setattr("trading.agents.committee.active_agents", lambda: roster)
        assert cv.named_by_agents(tmp_path) == []  # no memory yet
        mem = MemoryStore(tmp_path / "memory")
        calls = (
            ("scout", "ZS", "up"),
            ("scout", "zs", "up"),
            ("street", "META", "down"),
            ("creative", "SPY", "up"),
            ("creative", "the AI trade", "up"),
            ("quant", "MOMO", "up"),
        )
        for agent, subject, direction in calls:
            mem.add_prediction(
                agent=agent,
                subject=subject,
                direction=direction,
                horizon_days=63,
                confidence=0.7,
                statement="",
            )
        mem.close()
        assert cv.named_by_agents(tmp_path) == ["ZS"]
        assert cv.named_by_agents(tmp_path, now=NOW + timedelta(days=90)) == []


class TestBook:
    def test_what_was_bought_near_its_high_has_no_target(self) -> None:
        """10% up it would be back at the old high and gone."""
        row = {"kind": "demand", "setup": "momentum", "high_52w": 200.0}
        plan = cv.update_book(
            {}, {"HOT": 0.1}, checks={}, rows={"HOT": row}, prices={"HOT": 190.0}, now=NOW
        )["HOT"]
        assert plan["target_price"] is None
        assert cv.exit_reason(plan, None, 400.0, NOW + timedelta(days=300)) is None
        assert cv.exit_reason(plan, None, 400.0, NOW + timedelta(days=366)) == "held for a year"

    def test_a_solid_winner_has_no_target_and_two_years(self) -> None:
        row = {"kind": "solid", "high_52w": 200.0}
        plan = cv.update_book(
            {}, {"BIG": 0.1}, checks={}, rows={"BIG": row}, prices={"BIG": 180.0}, now=NOW
        )["BIG"]
        assert plan["target_price"] is None
        assert cv.exit_reason(plan, None, 400.0, NOW + timedelta(days=700)) is None
        assert cv.exit_reason(plan, None, 90.0, NOW + timedelta(days=731)) == "held for two years"

    def test_a_plan_is_written_at_purchase_and_dropped_at_sale(self, tmp_path: Path) -> None:
        book = cv.update_book(
            {"OLD": PLAN},
            {"NEW": 0.08},
            checks={"NEW": {**PASS, "thesis_breakers": ["loses its biggest client"]}},
            rows={"NEW": {"high_52w": 200.0, "setup": "oversold", "rebound_power": 2.2}},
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
        cv.save_board(tmp_path, board(MINE=CRASHED))
        fresh = cv.load_board(tmp_path, now=NOW)
        assert fresh is not None and "unavailable" not in fresh
        old = cv.load_board(tmp_path, now=NOW + timedelta(days=9))
        assert old is not None and "days old" in old["unavailable"]

    def test_the_ladder_speaks_the_agents_language(self) -> None:
        b = board(MINE=CRASHED, GOOD=CRASHED)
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
