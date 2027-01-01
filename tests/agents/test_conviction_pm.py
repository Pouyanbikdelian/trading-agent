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
from trading.agents.pm_signal import load_pm_signal
from trading.memory import MemoryStore
from trading.selection.screens import Fundamentals

#: What the broker holds. MINE was never bought by the desk; OLD (see ``own``) was.
ACCOUNT: dict[str, float] = {}
PRICES = {"GOOD": 100.0, "BAD": 50.0, "OLD": 80.0, "MINE": 300.0, "SPY": 500.0}


def row(symbol: str, source: str, **extra: Any) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "source": source,
        "name": f"{symbol} Inc",
        "sector": "Technology",
        "setup": "sudden_drop",
        "full_size": True,
        "quality_share": 1.0,
        "quality_failed": [],
        "last": PRICES[symbol],
        "high_52w": PRICES[symbol] * 1.6,
        "off_52w_high": -0.375,
        "above_52w_low": 0.05,
        "buy_zone_below": PRICES[symbol] * 1.2,
        "drop_vs_spy": -0.12,
        "drop_date": datetime.now(tz=timezone.utc).date().isoformat(),
        "drop_sessions_ago": 3,
        "since_drop": 0.02,
        **extra,
    }


def board(**changes: Any) -> dict[str, Any]:
    mine, good, bad = row("MINE", "watchlist"), row("GOOD", "watchlist"), row("BAD", "sudden_drop")
    return {
        "desk_style": "conviction",
        "as_of": datetime.now(tz=timezone.utc).date().isoformat(),
        "sources": ["watchlist", "sudden_drop", "on_sale"],
        "review_slots": {"watchlist": 5, "sudden_drop": 4, "on_sale": 2},
        "market_state": "falling",
        "watchlist_status": [mine, good],
        "holdings_status": [row("OLD", "holding", setup=None)],
        "screens": {"watchlist": [mine, good], "sudden_drop": [bad], "on_sale": []},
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


def test_a_price_that_is_not_low_enough_gets_half_the_size(desk) -> None:
    run, _, _ = desk
    good = row("GOOD", "watchlist", full_size=False, off_52w_high=-0.28)
    snapshot = board(watchlist_status=[good], screens={"watchlist": [good]})
    result = run(Models({"GOOD": 0.10}), snapshot)
    assert result["weights"] == {"GOOD": 0.05}
    assert "10% cut to 5%" in format_pm_digest(result)


def test_the_pm_reads_the_board_not_the_momentum_ranking(desk) -> None:
    run, _, _ = desk
    models = Models({})
    run(models)
    p = models.pm_payload
    ladder = p["today_context"]["candidate_ladder"]
    assert [r["symbol"] for r in ladder["ranked"]] == ["GOOD", "BAD"]
    assert "MOMO" not in json.dumps(p["candidate_review_plan"])
    assert p["allowed_universe_stocks_max_10pct"] == ["BAD", "GOOD"]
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
