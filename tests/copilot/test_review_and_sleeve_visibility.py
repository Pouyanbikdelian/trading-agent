"""2026-12-02: "why IEF and TLT?" got "no decision mentions either", while the
bot's own review card listed both. The copilot must see review-only cards,
the regime sleeve (and its rules), and the PM's latest reasoning."""

from __future__ import annotations

import json
from pathlib import Path

from trading.copilot import facts
from trading.copilot.engine import answer


def _seed(state_dir: Path) -> None:
    (state_dir / "cycle_halted_review.json").write_text(
        json.dumps(
            {
                "id": "f3539957abcd",
                "kind": "halted_review",
                "halted": False,
                "halt_reason": "risk baseline pinned-position identity changed",
                "plan": {
                    "orders": [
                        {"symbol": "IEF", "side": "BUY", "quantity": 8},
                        {"symbol": "TLT", "side": "BUY", "quantity": 9},
                        {"symbol": "MRNA", "side": "BUY", "quantity": 6},
                    ]
                },
            }
        )
    )
    (state_dir / "regime_sleeve.json").write_text(
        json.dumps(
            {
                "regime": "bull/stressed",
                "legs": {"gtaa5": 0.39, "donchian": 0.35, "min_variance": 0.26},
                "weights": {"IEF": 0.13, "TLT": 0.05, "SPY": 0.15},
                "sleeve_pct": 0.25,
                "effective_pct": 0.25,
                "asof": "2026-12-02",
            }
        )
    )
    pm = state_dir / "agent_pm"
    pm.mkdir()
    (pm / "last_run.json").write_text(
        json.dumps(
            {
                "ts": "2026-12-02T15:17:50+00:00",
                "weights": {"MRNA": 0.02},
                "rationale": "Healthcare rebound after a long drawdown.",
            }
        )
    )


def test_facts_expose_review_sleeve_and_pm(tmp_path: Path) -> None:
    _seed(tmp_path)
    rev = facts.latest_cycle_review(tmp_path)
    assert rev["available"] and "NEVER approvable" in rev["note"]
    sleeve = facts.regime_sleeve_now(tmp_path)
    assert sleeve["weights_pct_of_account"]["IEF"] == 3.25
    assert "bonds" in sleeve["rules"]["legs"]["min_variance"]
    assert facts.pm_decision_now(tmp_path)["rationale"].startswith("Healthcare")
    assert {"IEF", "TLT", "MRNA", "SPY"} <= facts.plan_symbols(tmp_path)


def test_why_ief_reaches_the_model_with_the_sleeve(tmp_path: Path) -> None:
    _seed(tmp_path)
    captured: dict[str, object] = {}

    def fake_llm(_system: str, prompt: str) -> str:
        captured.update(json.loads(prompt))
        return "IEF is in the regime sleeve's min-variance leg."

    out = answer("why IEF and TLT", state_dir=tmp_path, data_dir=tmp_path / "data", llm=fake_llm)
    # Not the canned "no recorded decision mentions IEF" short-circuit.
    assert "min-variance" in out
    assert captured["symbol"] == "IEF"
    assert captured["NOW_regime_sleeve"]["regime"] == "bull/stressed"
    assert captured["NOW_latest_review_only_card"]["available"] is True
