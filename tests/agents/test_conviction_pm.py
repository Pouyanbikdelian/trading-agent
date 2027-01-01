"""A whole conviction decision through ``run_agent_pm``, with fake models."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from trading.agents import company_check
from trading.agents.conviction import load_book, save_book, unavailable_board
from trading.agents.conviction_pm import CONVICTION_CHARTER
from trading.agents.pm import PM_CHARTER, format_pm_digest, run_agent_pm
from trading.agents.pm_signal import load_pm_signal, save_targets
from trading.memory import MemoryStore
from trading.selection.screens import Fundamentals

#: What the broker holds. MINE was never bought by the desk; OLD (see ``own``) was.
ACCOUNT: dict[str, float] = {}
PRICES = {"GOOD": 100.0, "BAD": 50.0, "OLD": 80.0, "MINE": 300.0, "SPY": 500.0, "QQQ": 600.0}


def market(state: Path, phase: str, **changes: Any) -> None:
    """Save a market reading, as runtime/market_signal.py does after the close."""
    reading = {
        "as_of": datetime.now(tz=timezone.utc).date().isoformat(),
        "phase": phase,
        "risk": phase != "calm",
        "since": "2026-11-23",
        "sp": 7234.0,
        "average": 7383.0,
        "clear_above": 7457.0,
        "high": 7800.0,
        "off_high": -0.07,
        "vix": 18.0,
        "realised": 15.0,
        **changes,
    }
    (state / "market_signal.json").write_text(json.dumps(reading))


def row(symbol: str, source: str, **extra: Any) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "source": source,
        "name": f"{symbol} Inc",
        "sector": "Technology",
        "setup": "oversold",
        "waiting_for": [],
        "kind": "rebound",
        "rebound_power": 2.1,
        "quality_share": 1.0,
        "quality_failed": [],
        "last": PRICES[symbol],
        "high_52w": PRICES[symbol] * 1.6,
        "off_52w_high": -0.375,
        "above_52w_low": 0.05,
        "drop_vs_spy": -0.12,
        "drop_date": datetime.now(tz=timezone.utc).date().isoformat(),
        "drop_sessions_ago": 3,
        "since_drop": 0.02,
        **extra,
    }


def board(**changes: Any) -> dict[str, Any]:
    mine, good, bad = row("MINE", "watchlist"), row("GOOD", "watchlist"), row("BAD", "fallen")
    return {
        "desk_style": "conviction",
        "as_of": datetime.now(tz=timezone.utc).date().isoformat(),
        "sources": ["watchlist", "fallen"],
        "review_slots": {"watchlist": 5, "fallen": 6},
        "market_state": "falling",
        "watchlist_status": [mine, good],
        "holdings_status": [row("OLD", "holding", setup=None)],
        "screens": {"watchlist": [mine, good], "fallen": [bad]},
        "warnings": [],
        "note": "",
        **changes,
    }


def analyst(symbol: str) -> dict[str, Any]:
    return {
        "best_in_class": "follower" if symbol == "BAD" else "leader",
        "leads_in": "its field",
        "rivals": ["Ajax"],
        "backbone": "Customers stay.",
        "dependence": "one large client",
        "deals": [],
        "why_cheap": {"type": "temporary", "cause": "a scare", "evidence": ["news1"]},
        "case": "Back to normal.",
        "thesis_breakers": ["the client leaves"],
        "conviction": 4,
        "summary": f"{symbol} leads and had a scare.",
    }


SKEPTIC = {"damage": "none", "strongest_argument": "Priced for growth.", "conviction": 4}


class Models:
    """One callable that plays analyst, skeptic and PM, and remembers the PM's input."""

    def __init__(self, weights: dict[str, float]) -> None:
        self.weights = weights
        self.pm_system = ""
        self.pm_payload: dict[str, Any] = {}
        self.checked: list[str] = []

    def __call__(self, system: str, prompt: str) -> dict[str, Any]:
        payload = json.loads(prompt)
        if system == company_check.ANALYST:
            self.checked.append(payload["symbol"])
            return analyst(payload["symbol"])
        if system == company_check.SKEPTIC:
            return SKEPTIC
        if not self.pm_system:
            self.pm_system, self.pm_payload = system, payload
        return {"target_weights": self.weights, "rationale": "Best names, low price.", "watch": "x"}


@pytest.fixture
def desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        company_check,
        "gather_evidence",
        lambda s, r, f: {
            "symbol": s,
            "evidence": {"news1": {"kind": "headline", "title": "A scare"}},
        },
    )
    monkeypatch.setattr(
        "trading.data.fundamentals_source.read_fundamentals_cache",
        lambda path: {s: Fundamentals(symbol=s, profit_margin=0.3) for s in PRICES},
    )
    ACCOUNT.clear()
    ACCOUNT["MINE"] = 250.0
    monkeypatch.setattr("trading.agents.conviction.live_positions", lambda s: dict(ACCOUNT))
    monkeypatch.setattr("trading.agents.conviction.own_shares", lambda s: {"MINE"})
    market(tmp_path, "nervous")
    mem = MemoryStore(tmp_path / "memory")

    def run(models: Models, snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
        ladder = {
            "source": "runner_snapshot",
            "ranked": [{"symbol": "MOMO", "rank": 1, "score": 9.0}],
            "selected_mechanical": ["MOMO"],
            "quote_currencies": {s: "USD" for s in PRICES},
            "conviction_board": snapshot or board(),
        }
        context = {
            "account": {"equity": 50_000, "base_currency": "USD"},
            "positions": [],
            "candidate_ladder": ladder,
        }
        return run_agent_pm(context, mem, tmp_path, llm=models, prices=PRICES)

    yield run, tmp_path, mem
    mem.close()


def own(state: Path, **changes: Any) -> None:
    """Give the desk OLD at 8% with a plan, in the account and in the simulated book."""
    ACCOUNT["OLD"] = 100.0
    (state / "agent_pm").mkdir(parents=True, exist_ok=True)
    (state / "agent_pm" / "portfolio.json").write_text(
        json.dumps({"cash": 92_000.0, "holdings": {"OLD": 100.0}, "history": []})
    )
    opened = datetime.now(tz=timezone.utc) - timedelta(days=60)
    plan = {"opened_at": opened.isoformat(), "entry_price": 100.0, "target_price": 150.0}
    save_book(state, {"OLD": {**plan, **changes}})


def test_it_buys_what_passed_and_nothing_else(desk) -> None:
    run, state, _ = desk
    models = Models({"GOOD": 0.10, "BAD": 0.10, "MINE": 0.10, "MOMO": 0.10, "SPY": 0.20})
    result = run(models)
    assert result["ok"], result
    assert result["weights"] == {"GOOD": 0.10}
    assert sorted(models.checked) == ["BAD", "GOOD", "MINE"]
    assert models.pm_system == CONVICTION_CHARTER
    plan = load_book(state)["GOOD"]
    assert plan["target_price"] == pytest.approx(160.0)
    assert plan["thesis_breakers"] == ["the client leaves"]


def test_the_size_is_the_rules_and_not_the_models(desk) -> None:
    """No "half size": the bot proposes the full one and the owner scales it down."""
    run, _, _ = desk
    assert run(Models({"GOOD": 0.03}))["weights"] == {"GOOD": 0.10}


def test_a_heavily_beaten_down_company_gets_twice_the_size(desk) -> None:
    run, _, _ = desk
    good = row("GOOD", "watchlist", off_52w_high=-0.55)
    snapshot = board(watchlist_status=[good], screens={"watchlist": [good], "fallen": []})
    models = Models({"GOOD": 0.20})
    assert run(models, snapshot)["weights"] == {"GOOD": 0.20}
    assert models.pm_payload["today_context"]["candidate_ladder"]["ranked"][0]["size"] == 0.20


class TestWaitingMoney:
    @pytest.fixture(autouse=True)
    def fund(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("trading.agents.market_plan.fund_symbol", lambda: "QQQ")

    def hold_the_fund(self, state: Path, weight: float) -> None:
        ACCOUNT["QQQ"] = 580.0
        (state / "agent_pm").mkdir(parents=True, exist_ok=True)
        shares = 100_000 * weight / PRICES["QQQ"]
        book = {"cash": 100_000 * (1 - weight), "holdings": {"QQQ": shares}, "history": []}
        (state / "agent_pm" / "portfolio.json").write_text(json.dumps(book))

    def test_in_a_normal_market_it_goes_into_the_fund(self, desk) -> None:
        run, state, _ = desk
        market(state, "calm")
        result = run(Models({"GOOD": 0.10}))
        assert result["weights"] == {"GOOD": 0.10, "QQQ": 0.90}
        # The fund is the rule's: no plan, no review asked of the model, no pick scored.
        assert set(load_book(state)) == {"GOOD"}
        assert not any("QQQ" in issue for issue in result["reasoning_review"]["issues"])
        digest = format_pm_digest(result)
        assert "Market: 🟢 Normal" in digest and "Nasdaq 100 fund (QQQ)" in digest

    def test_when_the_alarm_starts_the_fund_is_sold(
        self, desk, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An empty target is a decision here, and the bridge must carry it out."""
        # As on the live desk, where every basket waits for the owner's approval.
        monkeypatch.setattr("trading.agents.pm_audit.reasoning_review_blocks", lambda: False)
        run, state, _ = desk
        self.hold_the_fund(state, 0.8)
        result = run(Models({}))
        assert result["weights"] == {} and result["all_cash"]
        save_targets(state, {"etf:QQQ"})
        signal = load_pm_signal(state, sleeve_pct=0.75)
        assert signal.ok, signal.reason
        assert signal.signal is not None and signal.signal.target_weights == {}
        assert signal.exiting == {"etf:QQQ"}

    def test_without_a_fresh_reading_nothing_about_it_changes(self, desk) -> None:
        run, state, _ = desk
        self.hold_the_fund(state, 0.6)
        market(state, "calm", as_of="2026-01-05")
        models = Models({"GOOD": 0.10})
        result = run(models)
        assert result["weights"] == {"QQQ": pytest.approx(0.6)}
        assert "GOOD" not in models.checked  # nothing may be bought, so no model call for it

    def test_a_failed_board_leaves_the_fund_alone(self, desk) -> None:
        run, state, _ = desk
        self.hold_the_fund(state, 0.6)
        result = run(Models({}), unavailable_board("no SPY prices"))
        assert result["weights"] == {"QQQ": pytest.approx(0.6)} and not result["all_cash"]

    def test_his_own_shares_of_the_fund_are_not_the_desks(
        self, desk, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run, state, _ = desk
        market(state, "calm")
        monkeypatch.setattr("trading.agents.conviction.own_shares", lambda s: {"MINE", "QQQ"})
        result = run(Models({"GOOD": 0.10}))
        assert result["weights"] == {"GOOD": 0.10}
        assert "your own holding" in format_pm_digest(result)

    def test_a_cap_on_everything_comes_out_of_the_fund_first(self, desk) -> None:
        run, state, _ = desk
        market(state, "calm")
        alert = {"last_alert_ts": datetime.now(tz=timezone.utc).isoformat(), "triggers": ["vix"]}
        (state / "sentinel.json").write_text(json.dumps(alert))
        result = run(Models({"GOOD": 0.10}))
        assert result["weights"] == {"GOOD": 0.10, "QQQ": pytest.approx(0.60)}
        # It keeps the fund from growing and never sells it.
        self.hold_the_fund(state, 0.9)
        result = run(Models({}))
        assert result["weights"] == {"QQQ": pytest.approx(0.9)} and result["kept"] == ["QQQ"]

    def test_an_unknown_fund_is_refused_out_loud(
        self, desk, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run, state, _ = desk
        market(state, "calm")
        monkeypatch.setattr("trading.agents.market_plan.fund_symbol", lambda: "XYZ")
        result = run(Models({"GOOD": 0.10}))
        assert result["weights"] == {"GOOD": 0.10}
        assert "IDLE_FUND=XYZ is not one of the funds" in format_pm_digest(result)


def test_it_works_with_what_the_account_really_holds(desk, monkeypatch: pytest.MonkeyPatch) -> None:
    """He approved half of it. The other half is not proposed again."""
    run, state, _ = desk
    own(state)
    monkeypatch.setattr("trading.agents.conviction.real_weights", lambda s, p: {"OLD": 0.04})
    models = Models({"OLD": 0.08, "GOOD": 0.10})
    result = run(models)
    assert models.pm_payload["sim_portfolio"]["current_weights"] == {"OLD": 0.04}
    assert result["weights"] == {"OLD": 0.04, "GOOD": 0.10} and result["kept"] == ["OLD"]


def test_his_own_stocks_take_places(desk, monkeypatch: pytest.MonkeyPatch) -> None:
    """ "Around 8 max at any time": the account, not only what the desk bought."""
    run, _, _ = desk
    his = {f"HIS{i}" for i in range(7)} | {"MINE"}
    ACCOUNT.update(dict.fromkeys(his, 10.0))
    monkeypatch.setattr("trading.agents.conviction.own_shares", lambda s: his)
    models = Models({"GOOD": 0.10})
    result = run(models)
    assert result["weights"] == {} and "GOOD" not in models.checked
    assert "*Stocks with this plan:* 8 of 8 at most" in format_pm_digest(result)


def test_a_solid_winner_gets_two_years_and_no_target(desk) -> None:
    run, state, _ = desk
    big = row("GOOD", "solid", kind="solid", setup="dip", off_52w_high=-0.12, rebound_power=1.1)
    snapshot = board(screens={"solid": [big]}, sources=["solid"], review_slots={"solid": 3})
    snapshot["watchlist_status"] = []
    result = run(Models({"GOOD": 0.10}), snapshot)
    assert result["weights"] == {"GOOD": 0.10}
    plan = load_book(state)["GOOD"]
    assert plan["target_price"] is None and plan["review_by"] > str(
        (datetime.now(tz=timezone.utc) + timedelta(days=700)).date()
    )
    assert "solid winner" in format_pm_digest(result)


def test_proposals_he_turned_down_take_no_place(desk) -> None:
    run, state, _ = desk
    plan = {"opened_at": datetime.now(tz=timezone.utc).isoformat(), "target_price": 150.0}
    save_book(state, {name: plan for name in ("NO1", "NO2", "NO3")})
    assert run(Models({"GOOD": 0.10}))["weights"] == {"GOOD": 0.10}


def test_with_the_fund_off_waiting_money_stays_in_cash(desk) -> None:
    run, state, _ = desk
    market(state, "calm")
    result = run(Models({"GOOD": 0.10}))
    assert result["weights"] == {"GOOD": 0.10}
    assert "The fund is off" in format_pm_digest(result)


def test_the_pm_reads_the_board_not_the_momentum_ranking(desk) -> None:
    run, _, _ = desk
    models = Models({})
    run(models)
    p = models.pm_payload
    ladder = p["today_context"]["candidate_ladder"]
    assert [r["symbol"] for r in ladder["ranked"]] == ["GOOD", "BAD"]
    assert "MOMO" not in json.dumps(p["candidate_review_plan"])
    assert p["allowed_universe_stocks"] == ["BAD", "GOOD"]
    assert p["market_plan"]["market"] == "nervous"
    # MINE is the owner's own, and it is a rebound as well: one of eight, one of three.
    places = p["market_plan"]["places"]
    assert places["the_owners"] == ["MINE"] and places["free"] == 7
    assert places["free_by_kind"] == {"solid": 3, "rebound": 2, "demand": 2}
    assert p["allowed_universe_etfs_max_25pct"] == []
    assert p["company_checks"]["GOOD"]["passes"] is True
    assert "not best in class" in p["company_checks"]["BAD"]["why"]
    assert p["company_checks"]["MINE"]["role"] == "advice"
    assert p["evidence_catalog"]["check:GOOD"]["kind"] == "opinion"
    assert "ladder:GOOD" in p["evidence_catalog"]


def test_a_holding_that_fell_is_not_sold(desk) -> None:
    run, state, _ = desk
    own(state)
    result = run(Models({"GOOD": 0.10}))
    assert result["weights"]["OLD"] == pytest.approx(0.08, abs=0.002)
    assert result["weights"]["GOOD"] == 0.10
    assert [n["action"] for n in result["conviction"]["notes"]] == ["kept"]


def test_a_holding_at_its_target_may_be_sold(desk) -> None:
    run, state, _ = desk
    own(state, target_price=75.0)
    result = run(Models({}))
    assert "OLD" not in result["weights"]
    assert load_book(state) == {}


def test_a_failed_board_buys_nothing_and_sells_nothing(desk) -> None:
    run, state, _ = desk
    own(state)
    models = Models({"GOOD": 0.10})
    result = run(models, unavailable_board("no SPY prices"))
    assert set(result["weights"]) == {"OLD"}
    digest = format_pm_digest(result)
    assert "No new buys possible" in digest and "no SPY prices" in digest


def test_what_the_desk_owned_before_it_kept_plans_gets_one(desk) -> None:
    """The first conviction run must not sell the old book for looking dull."""
    run, state, _ = desk
    own(state)
    save_book(state, {})
    result = run(Models({"GOOD": 0.10}))
    assert result["weights"]["OLD"] == pytest.approx(0.08, abs=0.002)
    plan = load_book(state)["OLD"]
    assert plan["entry_price"] == 100.0 and plan["target_price"] == pytest.approx(128.0)


def test_without_an_account_snapshot_nothing_is_bought(
    desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Else a target could resize shares the owner bought himself."""
    run, _, _ = desk
    monkeypatch.setattr("trading.agents.conviction.live_positions", lambda s: None)
    result = run(Models({"GOOD": 0.10, "MINE": 0.10}))
    assert result["weights"] == {}
    assert "can't tell your own shares" in format_pm_digest(result)


def test_the_digest_shows_every_check_with_its_doubt(desk) -> None:
    run, _, _ = desk
    digest = format_pm_digest(run(Models({"GOOD": 0.10})))
    assert "Passed the company check" in digest and "Failed the company check" in digest
    assert "Your own shares (advice only)" in digest
    assert "Priced for growth" in digest
    assert "`GOOD` sell at 160.00 or on 20" in digest


def test_checks_and_picks_land_on_the_scoreboard(desk) -> None:
    run, _, mem = desk
    run(Models({"GOOD": 0.10}))
    rows = mem._conn.execute("SELECT symbol, origin, disposition FROM shadow").fetchall()
    got = {(r[0], r[1]): r[2] for r in rows}
    assert got[("GOOD", "company_check")] == "taken"
    assert got[("BAD", "company_check")] == "passed"
    assert got[("GOOD", "conviction_pm")] == "taken"
    assert not any(origin == "pm_selection" for _, origin in got)


def test_without_a_board_the_classic_desk_is_untouched(tmp_path: Path) -> None:
    mem = MemoryStore(tmp_path / "memory")
    seen: list[str] = []

    def llm(system: str, prompt: str) -> dict[str, Any]:
        seen.append(system)
        return {"target_weights": {"SPY": 0.2}, "rationale": "r", "watch": "w"}

    result = run_agent_pm({}, mem, tmp_path, llm=llm, prices=PRICES)
    mem.close()
    assert seen[0] == PM_CHARTER and result["weights"] == {"SPY": 0.2}
    assert result["conviction"] is None


def test_a_full_answer_passes_the_reasoning_contract_first_time(desk) -> None:
    """The charter must not ask for anything the contract then rejects."""
    run, state, _ = desk
    own(state)
    held = 0.08

    def review(symbol: str, decision: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "decision": decision,
            "reason": "company check and price",
            "evidence": [f"check:{symbol}"],
            "claim_ids": ["c1"],
        }

    def size(symbol: str, weight: float) -> dict[str, Any]:
        words = ("invalidation", "downside_basis", "overlap", "why_not_smaller", "why_not_larger")
        return {
            "symbol": symbol,
            "target_weight": weight,
            "downside_fraction": 0.25,
            "portfolio_loss_fraction": weight * 0.25,
            **dict.fromkeys(words, "stated"),
        }

    class Complete(Models):
        pm_calls = 0

        def __call__(self, system: str, prompt: str) -> dict[str, Any]:
            out = super().__call__(system, prompt)
            if system != CONVICTION_CHARTER:
                return out
            self.pm_calls += 1
            now = datetime.fromisoformat(self.pm_payload["decision_at"])
            return {
                **out,
                "candidate_reviews": [
                    review("GOOD", "allocate"),
                    review("OLD", "allocate"),
                    review("BAD", "pass"),
                ],
                "claims": [
                    {
                        "id": "c1",
                        "statement": "GOOD leads its field and had a scare",
                        "assessment": "uncertain",
                        "evidence_ids": ["check:GOOD"],
                        "verification_needed": "next quarterly report",
                    },
                    {
                        "id": "c2",
                        "statement": "GOOD is at least a quarter below its high",
                        "assessment": "measured",
                        "evidence_ids": ["ladder:GOOD"],
                        "numeric_check": {
                            "evidence_id": "ladder:GOOD",
                            "field": "off_52w_high",
                            "operator": "le",
                            "value": -0.25,
                        },
                    },
                ],
                "sizing_reviews": [size("GOOD", 0.10), size("OLD", held)],
                "cash_reason": "Nothing else passed.",
                "cash_plan": {
                    "safety_floor": 0.0,
                    "discretionary_weight": 1 - 0.10 - held,
                    "review_at": (now + timedelta(days=6)).isoformat(),
                    "trigger": "a new drop",
                    "best_alternative": "no eligible candidates",
                    "reason": "no other company passed",
                },
            }

    models = Complete({"GOOD": 0.10, "OLD": held})
    result = run(models)
    assert result["reasoning_review"]["issues"] == []
    assert models.pm_calls == 1 and not result["requires_operator_review"]
    # And the bridge to the risk manager accepts it, with the desk's names only.
    signal = load_pm_signal(state, sleeve_pct=1.0)
    assert signal.ok and signal.signal is not None, signal.reason
    assert {k.split(":")[-1] for k in signal.signal.target_weights} == {"GOOD", "OLD"}


def test_the_charter_keeps_the_desks_standing_rules() -> None:
    for heading in ("SENTINEL RULE", "OPERATOR EXCLUSIONS", "OPERATOR HOLDS", "WHOSE BOOK"):
        assert heading in CONVICTION_CHARTER
    assert "ANTI-INERTIA" not in CONVICTION_CHARTER and "anti-inertia" not in CONVICTION_CHARTER
    assert CONVICTION_CHARTER.count("Respond ONLY with JSON") == 1
