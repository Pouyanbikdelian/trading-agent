"""Approval gate for scheduled Claude API runs (runtime/llm_gate.py)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from trading.runtime import llm_gate

T0 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)


def test_one_open_request_per_job(tmp_path: Path) -> None:
    a, new_a = llm_gate.request(tmp_path, "agent_committee", now=T0)
    b, new_b = llm_gate.request(tmp_path, "agent_committee", now=T0 + timedelta(minutes=30))
    assert new_a and not new_b and a.id == b.id
    c, new_c = llm_gate.request(tmp_path, "agent_pm", now=T0)
    assert new_c and c.id != a.id


def test_approve_then_claim_exactly_once(tmp_path: Path) -> None:
    req, _ = llm_gate.request(tmp_path, "cycle", now=T0)
    outcome, _ = llm_gate.decide(tmp_path, req.id, approve=True, now=T0)
    assert outcome == "approved"
    assert [r.id for r in llm_gate.claim_approved(tmp_path)] == [req.id]
    assert llm_gate.claim_approved(tmp_path) == []
    # A second tap on the same card changes nothing.
    assert llm_gate.decide(tmp_path, req.id, approve=True, now=T0)[0] == "running"


def test_skip_and_unknown_and_expired(tmp_path: Path) -> None:
    req, _ = llm_gate.request(tmp_path, "historian", now=T0, ttl_min=30)
    assert llm_gate.decide(tmp_path, req.id, approve=False, now=T0)[0] == "skipped"
    assert llm_gate.claim_approved(tmp_path) == []
    assert llm_gate.decide(tmp_path, "nope", approve=True)[0] == "missing"
    late, _ = llm_gate.request(tmp_path, "agent_pm", now=T0, ttl_min=30)
    assert llm_gate.decide(tmp_path, late.id, approve=True, now=T0 + timedelta(hours=1))[0] == (
        "expired"
    )
    assert llm_gate.claim_approved(tmp_path) == []


def test_expiry_frees_the_job_for_a_new_request(tmp_path: Path) -> None:
    a, _ = llm_gate.request(tmp_path, "event_watch", now=T0, ttl_min=30)
    expired = llm_gate.expire_stale(tmp_path, now=T0 + timedelta(minutes=31))
    assert [r.id for r in expired] == [a.id]
    b, new = llm_gate.request(tmp_path, "event_watch", now=T0 + timedelta(minutes=32))
    assert new and b.id != a.id


def test_gate_is_on_by_default_and_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_APPROVAL_REQUIRED", raising=False)
    assert llm_gate.required() is True
    monkeypatch.setenv("LLM_APPROVAL_REQUIRED", "false")
    assert llm_gate.required() is False


def test_card_says_nothing_was_spent(tmp_path: Path) -> None:
    req, _ = llm_gate.request(tmp_path, "agent_committee", detail="x", now=T0)
    text = llm_gate.format_request(req)
    assert "nothing is spent" in text and "Opus" in text


def test_keyboard_is_bound_to_the_request() -> None:
    from trading.bot import keyboards

    kb = keyboards.llm_gate_keyboard("abc123def0")
    run, skip = kb["inline_keyboard"][0]
    assert keyboards.decode(run["callback_data"]) == (keyboards.ACT_LLM_RUN, "abc123def0")
    assert keyboards.decode(skip["callback_data"]) == (keyboards.ACT_LLM_SKIP, "abc123def0")


# ------------------------------------------------------------ runner wiring
class _Alerts:
    def __init__(self) -> None:
        self.sent: list[tuple[str, Any]] = []

    def info(self, msg: str, *, buttons: Any = None) -> None:
        self.sent.append((msg, buttons))


def _runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from trading.runner import runner as mod

    monkeypatch.setattr(mod, "settings", mod.settings.model_copy(update={"state_dir": tmp_path}))
    r = mod.Runner.__new__(mod.Runner)
    r.alerts = _Alerts()
    return r


def test_scheduled_job_asks_and_does_not_run(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LLM_APPROVAL_REQUIRED", raising=False)
    r = _runner(tmp_path, monkeypatch)
    ran: list[str] = []

    async def committee() -> None:
        ran.append("committee")

    r._run_committee_async = committee
    asyncio.run(r._llm_gated("agent_committee")())
    assert ran == []
    assert len(r.alerts.sent) == 1 and r.alerts.sent[0][1] is not None
    # Fires again while still waiting: no second ping.
    asyncio.run(r._llm_gated("agent_committee")())
    assert len(r.alerts.sent) == 1

    (req,) = llm_gate.open_requests(tmp_path)
    llm_gate.decide(tmp_path, req.id, approve=True)

    async def poll() -> None:
        await r._process_llm_approvals()
        await asyncio.gather(*list(r._llm_tasks))

    asyncio.run(poll())
    assert ran == ["committee"]
    assert llm_gate.get(tmp_path, req.id).status == "done"


def test_gate_off_runs_directly(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LLM_APPROVAL_REQUIRED", "false")
    r = _runner(tmp_path, monkeypatch)
    ran: list[str] = []

    async def historian() -> None:
        ran.append("historian")

    r._run_historian_async = historian
    asyncio.run(r._llm_gated("historian")())
    assert ran == ["historian"] and r.alerts.sent == []


def test_every_gated_job_has_a_runner_and_a_label(tmp_path: Path, monkeypatch) -> None:
    r = _runner(tmp_path, monkeypatch)
    assert set(r._llm_job_runners()) == set(llm_gate.JOB_LABELS)


def test_free_shadow_forecasts_are_not_gated(monkeypatch) -> None:
    from trading.runner import runner as mod

    base = mod.settings
    upd = {"forecast_shadow_enabled": True, "forecast_shadow_llm": False}
    monkeypatch.setattr(mod, "settings", base.model_copy(update=upd))
    assert mod.Runner._llm_job_needs_gate("forecast_shadow") is False
    upd["forecast_shadow_llm"] = True
    monkeypatch.setattr(mod, "settings", base.model_copy(update=upd))
    assert mod.Runner._llm_job_needs_gate("forecast_shadow") is True


def test_gated_cycle_is_not_reported_as_missed(tmp_path: Path, monkeypatch) -> None:
    from trading.runner import runner as mod

    monkeypatch.setattr(mod, "settings", mod.settings.model_copy(update={"state_dir": tmp_path}))
    fire = T0
    key = f"missed:{fire.isoformat()}"
    assert mod.Runner._missed_cycle_was_gated(key) is False
    llm_gate.request(tmp_path, "cycle", now=fire + timedelta(seconds=2))
    assert mod.Runner._missed_cycle_was_gated(key) is True
    assert mod.Runner._missed_cycle_was_gated("stuck:x") is False
