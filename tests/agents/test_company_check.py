"""The company check's verdict is code, and it fails closed."""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from trading.agents import company_check as cc
from trading.selection.screens import Fundamentals

NOW = datetime(2026, 12, 31, 21, tzinfo=timezone.utc)
ROW = {"last": 100.0, "off_52w_high": -0.4, "drop_date": "2026-12-20", "symbol": "ACME"}
FUND = Fundamentals(symbol="ACME", name="Acme Inc", profit_margin=0.3)
EVIDENCE: dict[str, Any] = {
    "symbol": "ACME",
    "evidence": {
        "filing1": {"kind": "SEC filing", "text": "Supply agreement with Globex to 2030"},
        "news1": {"kind": "headline", "title": "Acme falls on a one-off charge"},
    },
}
ANALYST: dict[str, Any] = {
    "best_in_class": "leader",
    "leads_in": "anvils, against Ajax",
    "rivals": ["Ajax"],
    "backbone": "Every smith uses them.",
    "dependence": "Globex, 20% of sales",
    "deals": [
        {
            "with": "Globex",
            "what": "supply to 2030",
            "status": "signed",
            "matters": "high",
            "evidence": ["filing1"],
        },
        {
            "with": "Initech",
            "what": "pilot",
            "status": "signed",
            "matters": "medium",
            "evidence": ["news1"],
        },
        {"with": "Hooli", "what": "talks", "status": "rumour", "matters": "low", "evidence": ["x"]},
    ],
    "why_cheap": {"type": "temporary", "cause": "a one-off charge", "evidence": ["news1"]},
    "case": "Back to normal next year.",
    "thesis_breakers": ["Globex leaves"],
    "conviction": 4,
    "summary": "The anvil leader after a one-off charge.",
}
SKEPTIC: dict[str, Any] = {
    "damage": "repairable",
    "strongest_argument": "One customer matters a lot.",
    "conviction": 4,
    "veto": False,
}


def judge(a: dict[str, Any] | None = None, s: dict[str, Any] | None = None) -> dict[str, Any]:
    return cc.verdict(EVIDENCE, {**ANALYST, **(a or {})}, {**SKEPTIC, **(s or {})}, FUND)


def test_a_leader_with_a_passing_problem_passes() -> None:
    out = judge()
    assert out["passes"] and out["thesis"] == "intact" and out["tier"] == "proven"


@pytest.mark.parametrize(
    ("analyst", "skeptic", "reason"),
    [
        ({"best_in_class": "follower"}, {}, "not best in class"),
        ({"why_cheap": {"type": "structural", "evidence": ["news1"]}}, {}, "looks structural"),
        ({"why_cheap": {"type": "temporary", "evidence": []}}, {}, "no source"),
        ({"why_cheap": "no idea"}, {}, "looks unclear"),
        ({}, {"damage": "permanent"}, "looks permanent"),
        ({}, {"damage": "unknown"}, "looks unknown"),
        ({}, {"veto": True, "veto_reason": "accounts"}, "vetoed: accounts"),
        ({"conviction": 3}, {"conviction": 3}, "conviction too low"),
        ({"conviction": 5}, {"conviction": 2}, "conviction too low"),
        ({"conviction": "high"}, {}, "conviction too low"),
    ],
)
def test_every_condition_has_to_hold(analyst: dict, skeptic: dict, reason: str) -> None:
    out = judge(analyst, skeptic)
    assert not out["passes"] and reason in out["why"]


def test_big_demand_has_to_be_shown() -> None:
    def check(row: dict[str, Any], demand: dict[str, Any], **told: Any) -> dict[str, Any]:
        return cc.verdict(EVIDENCE, {**ANALYST, "demand": demand, **told}, SKEPTIC, FUND, row)

    young = {"kind": "demand", "setup": "rising"}
    booming = {"level": "booming", "proof": "orders doubled", "evidence": ["news1"]}
    assert check(young, booming)["passes"]
    assert "no proof of big demand" in check(young, {**booming, "evidence": ["x"]})["why"]
    assert "no proof of big demand" in check(young, {"level": "steady"})["why"]
    # A strong company doesn't need it, but nobody buys one that customers are leaving.
    assert check({"kind": "rebound"}, {"level": "steady"})["passes"]
    assert "fading" in check({"kind": "rebound"}, {"level": "fading"})["why"]
    # Near its high there is no fall to explain, and a broken business still fails.
    hot = {"kind": "demand", "setup": "momentum"}
    assert check(hot, booming, why_cheap={"type": "not_cheap"})["passes"]
    assert "not cheap" in check(young, booming, why_cheap={"type": "not_cheap"})["why"]
    assert "structural" in check(hot, booming, why_cheap={"type": "structural"})["why"]


def test_only_a_filing_makes_a_deal_signed_and_unsourced_deals_go() -> None:
    deals = {d["with"]: d["status"] for d in judge()["deals"]}
    assert deals == {"Globex": "signed", "Initech": "announced"}


def test_selling_needs_both_to_see_a_broken_business() -> None:
    structural = {"why_cheap": {"type": "structural", "evidence": ["news1"]}}
    assert judge(structural, {"damage": "permanent"})["thesis"] == "broken"
    assert judge(structural)["thesis"] == "weaker"
    assert judge({}, {"damage": "permanent"})["thesis"] == "weaker"


def test_a_loss_maker_is_marked() -> None:
    losing = Fundamentals(symbol="Q", profit_margin=-2.0)
    assert cc.verdict(EVIDENCE, ANALYST, SKEPTIC, losing)["tier"] == "pre_profit"


class TestRun:
    def run(self, state: Path, llm: cc.LlmFn, **kw: Any) -> dict[str, Any]:
        args = {"rows": {"ACME": ROW}, "now": NOW, **kw}
        out = cc.run_checks(
            state,
            [{"symbol": "ACME", "role": "candidate"}],
            fundamentals={"ACME": FUND},
            llm=llm,
            gather=lambda s, r, f: copy.deepcopy(EVIDENCE),
            **args,
        )
        return out["ACME"]

    @staticmethod
    def model(calls: list[str]) -> cc.LlmFn:
        def llm(system: str, prompt: str) -> dict[str, Any]:
            calls.append(prompt)
            return SKEPTIC if "You are the skeptic" in system else ANALYST

        return llm

    def test_the_skeptic_sees_the_case_and_the_result_is_reused(self, tmp_path: Path) -> None:
        calls: list[str] = []
        first = self.run(tmp_path, self.model(calls))
        assert first["passes"] and first["role"] == "candidate" and len(calls) == 2
        assert "anvils, against Ajax" in calls[1]
        again = self.run(tmp_path, self.model(calls), now=NOW + timedelta(days=10))
        assert again["reused"] and len(calls) == 2

    @pytest.mark.parametrize(
        "changes",
        [
            {"now": NOW + timedelta(days=15)},
            {"rows": {"ACME": {**ROW, "drop_date": "2026-12-30"}}},
            {"rows": {"ACME": {**ROW, "last": 80.0}}},
        ],
    )
    def test_time_a_new_drop_or_a_big_move_ask_again(self, tmp_path: Path, changes: dict) -> None:
        calls: list[str] = []
        self.run(tmp_path, self.model(calls))
        self.run(tmp_path, self.model(calls), **changes)
        assert len(calls) == 4

    def test_a_failed_call_is_a_fail_and_is_not_remembered(self, tmp_path: Path) -> None:
        def broken(system: str, prompt: str) -> dict[str, Any]:
            raise TimeoutError

        out = self.run(tmp_path, broken)
        assert not out["passes"] and "did not finish" in out["why"]
        assert cc.load_check(tmp_path, "ACME") is None


def test_the_phone_lines_carry_the_doubt() -> None:
    text = "\n".join(cc.format_check("ACME", judge(), ROW))
    assert "40% below its high" in text and "Globex" in text and "Doubt: One customer" in text


def test_check_command_tells_the_whole_story(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    import pandas as pd

    days = pd.bdate_range(end=pd.Timestamp.now(tz="UTC").normalize(), periods=260)
    swing = np.where(np.arange(260) % 2 == 0, 0.01, 0.0)  # the S&P: up 1%, back, up 1%
    fall = np.r_[np.full(250, 100.0), np.full(10, 60.0)]
    closes = {"ACME": fall * (1 + 2 * swing), "SPY": 500 * (1 + swing)}

    class Cache:
        def __init__(self, path: Path) -> None: ...

        def get_bars(self, source: Any, instrument: Any, *_: Any) -> pd.DataFrame:
            close = closes.get(instrument.symbol)
            return pd.DataFrame() if close is None else pd.DataFrame({"close": close}, index=days)

    monkeypatch.setattr("trading.data.cache.ParquetCache", Cache)
    monkeypatch.setattr(
        "trading.data.fundamentals_source.ensure_fundamentals",
        lambda path, symbols: {
            "ACME": FUND.model_copy(
                update={
                    "gross_margin": 0.7,
                    "profit_margin": 0.3,
                    "fcf_margin": 0.3,
                    "roe": 0.4,
                    "revenue_growth": 0.2,
                    "market_cap": 2e11,
                }
            )
        },
    )
    monkeypatch.setattr(cc, "gather_evidence", lambda s, r, f: copy.deepcopy(EVIDENCE))
    monkeypatch.setattr(
        cc, "_default_llm", lambda system, prompt: SKEPTIC if system == cc.SKEPTIC else ANALYST
    )
    text = cc.check_on_request("ACME", tmp_path, tmp_path)
    assert "Company check: Acme Inc" in text and "41% below its high" in text
    assert "*Backbone:*" in text and "*Rivals:* Ajax" in text and "Globex leaves" in text
    assert "Rebound power 1.7" in text and text.endswith("Ready")
    closes["ACME"] = fall * (1 + 0.5 * swing)
    slow = cc.check_on_request("ACME", tmp_path, tmp_path)
    assert "Not ready yet, it needs more rebound power (0.2, needs 1.5)" in slow
    saved = cc.load_check(tmp_path, "ACME")
    assert saved is not None and saved["passes"] and saved["drop_date"]
    assert "No prices" in cc.check_on_request("NOPE", tmp_path, tmp_path)
