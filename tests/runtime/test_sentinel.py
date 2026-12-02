"""Sentinel — hermetic tests: injected moves, injected LLM, tmp state.

Two behaviours under test:
* run_sentinel — informational tripwire alerts, debounced, NEVER convenes.
* run_late_day_derisk — the one price-driven committee trigger: a holding
  down >= threshold, once per day, mechanical (no LLM).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from trading.runtime.sentinel import (
    check_triggers,
    format_derisk_alert,
    format_sentinel_alert,
    run_late_day_derisk,
    run_sentinel,
)


def _seed_book(tmp_path: Path, holdings: dict[str, float]) -> None:
    pm = tmp_path / "agent_pm"
    pm.mkdir(parents=True, exist_ok=True)
    (pm / "portfolio.json").write_text(json.dumps({"holdings": holdings, "cash": 0}))


def _info(_s: str, _p: str) -> dict[str, Any]:
    return {
        "severity": "alarm",
        "assessment": "correlated selling with a vol spike",
        "suggested_action": "consider /mode defense",
    }


def test_quiet_market_no_triggers_no_llm(tmp_path: Path) -> None:
    _seed_book(tmp_path, {"SMH": 10})

    def boom(s: str, p: str) -> dict[str, Any]:
        raise AssertionError("LLM must not be called on a quiet market")

    moves = {"SPY": -0.3, "^VIX": 2.0, "SMH": -1.0}
    assert check_triggers(tmp_path, moves=moves) == []
    assert run_sentinel(tmp_path, llm=boom, moves=moves) == {"quiet": True}


def test_sentinel_alerts_but_never_convenes(tmp_path: Path) -> None:
    _seed_book(tmp_path, {"SMH": 10, "MU": 5})
    moves = {"SPY": -2.1, "^VIX": 28.0, "SMH": -6.2, "MU": -3.0}
    trig = check_triggers(tmp_path, moves=moves)
    assert any("SPY" in t for t in trig)
    assert any("SMH" in t for t in trig)
    assert not any("MU" in t for t in trig)  # -3% is below the wire

    res = run_sentinel(tmp_path, llm=_info, moves=moves)
    assert res["quiet"] is False and res["severity"] == "alarm"
    # information only: no committee decision leaves this path, ever
    assert "convene_committee" not in res and "convene" not in res
    text = format_sentinel_alert(res)
    assert "🚨" in text and "SPY" in text
    assert "Convening" not in text and "Info only" in text


def test_debounce_suppresses_repeat_alerts(tmp_path: Path) -> None:
    _seed_book(tmp_path, {"SMH": 10})
    moves = {"SPY": -2.5, "^VIX": 25.0, "SMH": -7.0}

    t0 = datetime.now(tz=timezone.utc)
    first = run_sentinel(tmp_path, llm=_info, moves=moves, now=t0)
    assert first["quiet"] is False
    again = run_sentinel(tmp_path, llm=_info, moves=moves, now=t0 + timedelta(minutes=30))
    assert again.get("debounced") is True
    later = run_sentinel(tmp_path, llm=_info, moves=moves, now=t0 + timedelta(hours=3))
    assert later["quiet"] is False  # debounce window expired


def test_new_or_worse_name_bypasses_debounce(tmp_path: Path) -> None:
    _seed_book(tmp_path, {"SMH": 10, "CIEN": 5})
    t0 = datetime.now(tz=timezone.utc)
    m1 = {"SPY": -0.2, "^VIX": 5.0, "SMH": -6.0, "CIEN": -1.0}
    first = run_sentinel(tmp_path, llm=_info, moves=m1, now=t0)
    assert first["quiet"] is False

    # 20 min later CIEN newly breaches its wire — inside the debounce, re-pings
    m2 = {"SPY": -0.2, "^VIX": 5.0, "SMH": -6.0, "CIEN": -6.5}
    nxt = run_sentinel(tmp_path, llm=_info, moves=m2, now=t0 + timedelta(minutes=20))
    assert nxt["quiet"] is False
    assert any("CIEN" in t for t in nxt["triggers"])


def test_llm_failure_still_alerts(tmp_path: Path) -> None:
    _seed_book(tmp_path, {"SMH": 10})

    def boom(s: str, p: str) -> dict[str, Any]:
        raise RuntimeError("LLM API 500")

    res = run_sentinel(tmp_path, llm=boom, moves={"SPY": -3.0, "^VIX": 30.0, "SMH": -8.0})
    assert res["quiet"] is False
    assert res["severity"] == "caution"  # blind alert beats silence


# --- late-day de-risk: the only automatic, price-driven committee trigger ---


def test_lateday_derisk_convenes_on_big_drop(tmp_path: Path) -> None:
    _seed_book(tmp_path, {"MU": 5, "SNDK": 5})
    res = run_late_day_derisk(tmp_path, moves={"MU": -12.4, "SNDK": -3.0})
    assert res["quiet"] is False and res["convene"] is True
    assert "MU" in res["symbols"] and "SNDK" not in res["symbols"]
    assert "MU" in format_derisk_alert(res)


def test_lateday_derisk_quiet_below_threshold(tmp_path: Path) -> None:
    _seed_book(tmp_path, {"MU": 5})
    # down 8% is a Sentinel info alert, but below the 10% committee bar
    assert run_late_day_derisk(tmp_path, moves={"MU": -8.0}) == {"quiet": True}


def test_lateday_derisk_runs_once_per_day(tmp_path: Path) -> None:
    _seed_book(tmp_path, {"MU": 5})
    t0 = datetime(2026, 7, 7, 19, 10, tzinfo=timezone.utc)  # ~15:10 ET
    first = run_late_day_derisk(tmp_path, moves={"MU": -14.0}, now=t0)
    assert first["convene"] is True
    second = run_late_day_derisk(tmp_path, moves={"MU": -16.0}, now=t0 + timedelta(minutes=5))
    assert second["quiet"] is True and second.get("already_convened") is True


def test_long_verdict_is_clipped_at_a_word_boundary(tmp_path: Path) -> None:
    """Regression, 2026-07-29 transcript: the suggested action arrived as
    '…and consider trimmin' — a raw [:200] slice through a word, with the
    orphaned italic marker that followed it risking the whole message.

    The suggestion is the most useful line in a risk alert; it must
    survive intact or end cleanly."""
    action = (
        "Watch INTC into the close for volume confirmation of the move; if no "
        "stock-specific catalyst such as earnings, a guidance cut or export news "
        "emerges by the end of the day, treat the move as correlated tech selling "
        "and consider trimming the position into any late strength."
    )
    assessment = "INTC is down 5% against a broad tape. " * 30

    def verbose(_s: str, _p: str) -> dict[str, Any]:
        return {"severity": "caution", "assessment": assessment, "suggested_action": action}

    _seed_book(tmp_path, {"INTC": 10})
    res = run_sentinel(tmp_path, llm=verbose, moves={"SPY": -2.1, "INTC": -6.0})

    # The full suggestion now fits where the old 200-char cap severed it.
    assert res["suggested_action"] == action
    assert "trimmin…" not in res["suggested_action"]
    # The assessment is long enough to clip, but never mid-word.
    assert res["assessment"].endswith(("…", "."))
    for word in res["assessment"].rstrip("…").split():
        assert word in assessment.split()
    # And the rendered alert carries balanced Markdown.
    alert = format_sentinel_alert(res)
    assert alert.count("*") % 2 == 0 and alert.count("_") % 2 == 0


def test_the_sentinel_prompt_keeps_the_systemic_inputs_and_valid_json() -> None:
    """A raw [:8000] slice with positions first cut vol_surface and
    macro_dial — the inputs the charter weighs first — and broke the JSON."""
    import json as _json

    from trading.runtime.sentinel import _sentinel_prompt

    out = _json.loads(
        _sentinel_prompt(
            {
                "triggers": ["SPY -2.1%"],
                "positions": [{"symbol": f"S{i}", "note": "x" * 400} for i in range(200)],
                "vol_surface": {"skew": 1.4},
                "macro_dial": {"composite": -1.2},
            },
            budget=20_000,
        )
    )
    assert out["vol_surface"] == {"skew": 1.4} and out["macro_dial"] == {"composite": -1.2}
    assert 0 < len(out["positions"]) < 200
    assert out["_prompt_omissions"][0].startswith("positions: kept")


def test_gated_sentinel_asks_instead_of_calling_the_llm(tmp_path: Path) -> None:
    _seed_book(tmp_path, {"SMH": 10})
    moves = {"SPY": -2.1, "^VIX": 28.0, "SMH": -6.2}

    def boom(s: str, p: str) -> dict[str, Any]:
        raise AssertionError("no LLM before approval")

    now = datetime(2026, 12, 2, 15, 0, tzinfo=timezone.utc)
    r = run_sentinel(tmp_path, llm=boom, moves=moves, now=now, llm_allowed=False)
    assert r["needs_approval"] is True and r["triggers"]
    # Fifteen minutes later, same wires: no second ask.
    r2 = run_sentinel(
        tmp_path, llm=boom, moves=moves, now=now + timedelta(minutes=15), llm_allowed=False
    )
    assert r2["quiet"] is True and r2.get("awaiting_approval") is True
    # Approved run judges as before.
    r3 = run_sentinel(
        tmp_path, llm=_info, moves=moves, now=now + timedelta(minutes=16), llm_allowed=True
    )
    assert r3["quiet"] is False and r3["severity"] == "alarm"
