r"""Operator approval before any scheduled Claude API spend.

Why
---
Yan, 2026-12-02: "before any costly analysis by the Claude API I want to
confirm or approve on Telegram. No cycle or anything until I approve. This
way I also avoid unnecessary runs." The agent layer had grown to eight
scheduled LLM jobs (cycle, committee, PM, curator, shadow forecasts,
sentinel judge, event triage, late-day de-risk debate). Each one now asks
first and spends nothing until the operator taps **Run**.

What is gated, and what is not
------------------------------
* Gated: every *scheduled* job that can call the API. Registration in the
  runner wraps them, so the scheduler fires a request, never the job.
* Not gated: anything the operator started — a typed ``/cycle``,
  ``/committee``, ``/pm run``, ``/events now``, a copilot question. Typing
  the command is the approval.
* Not gated, ever: mechanical protection (guards, kill switches, broker
  reconciliation). Waiting on a phone tap must never delay a stop.
* Sentinel and event watch do their free mechanical screens first and ask
  only when the LLM stage would actually run — a quiet half hour costs
  neither money nor a ping.

Lifecycle of one request (``state/llm_approvals/<id>.json``)
-------------------------------------------------------------
``pending`` → ``approved`` (bot, on the tap) → ``running`` (runner claims
it) → ``done`` / ``failed``; or ``pending`` → ``skipped`` (tap) /
``expired`` (no answer within the TTL). One open request per job: a job
that fires again while its last request is still waiting does not ping
again. Buttons carry the request id, so a tap on an old message in the
chat history can never start a different, newer run.

``LLM_APPROVAL_REQUIRED=false`` restores the old unattended behaviour.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from trading.core.file_lock import file_lock

DIRNAME = "llm_approvals"
DEFAULT_TTL_MIN = 180.0
KEEP_DAYS = 14

OPEN = ("pending", "approved", "running")

#: Job id -> what the operator sees on the approval card.
JOB_LABELS: dict[str, str] = {
    "cycle": "Scheduled trading cycle (refreshes the PM decision first if it is stale)",
    "agent_committee": "Scheduled committee debate (Opus)",
    "agent_pm": "Scheduled Agent PM decision, with its company checks (Opus)",
    "historian": "Weekly Learning Curator pass (Opus)",
    "forecast_shadow": "Daily shadow forecasts (Sonnet, batch)",
    "sentinel": "Sentinel severity judgment on a tripped wire (Opus)",
    "event_watch": "Event-watch headline triage (Sonnet)",
    "committee_lateday": "Late-day de-risk committee debate (Opus)",
}


def required() -> bool:
    """On unless explicitly switched off."""
    return os.getenv("LLM_APPROVAL_REQUIRED", "true").strip().lower() not in (
        "false",
        "0",
        "no",
        "off",
    )


def ttl_minutes() -> float:
    try:
        return max(5.0, float(os.getenv("LLM_APPROVAL_TTL_MIN", "") or DEFAULT_TTL_MIN))
    except ValueError:
        return DEFAULT_TTL_MIN


@dataclass(frozen=True)
class Request:
    id: str
    job: str
    label: str
    detail: str
    created_at: str
    expires_at: str
    status: str = "pending"
    decided_at: str | None = None
    finished_at: str | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Request:
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields})


def _whole_lines(text: str, limit: int = 6_000) -> str:
    """Cut between lines: half a link breaks the formatting of the whole card."""
    return text if len(text) <= limit else text[:limit].rsplit("\n", 1)[0]


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _dir(state_dir: Path | str) -> Path:
    d = Path(state_dir) / DIRNAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def _lock_target(state_dir: Path | str) -> Path:
    return _dir(state_dir) / "_queue"


def _write(state_dir: Path | str, req: Request) -> None:
    d = _dir(state_dir)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(req.to_dict(), fh, indent=1)
        os.replace(tmp, d / f"{req.id}.json")
    except Exception:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def _load_all(state_dir: Path | str) -> list[Request]:
    out: list[Request] = []
    for p in sorted(_dir(state_dir).glob("*.json")):
        try:
            out.append(Request.from_dict(json.loads(p.read_text())))
        except Exception:
            continue
    return out


def get(state_dir: Path | str, req_id: str) -> Request | None:
    p = _dir(state_dir) / f"{req_id}.json"
    try:
        return Request.from_dict(json.loads(p.read_text()))
    except Exception:
        return None


def _expired(req: Request, now: datetime) -> bool:
    try:
        return datetime.fromisoformat(req.expires_at) <= now
    except ValueError:
        return True


def request(
    state_dir: Path | str,
    job: str,
    *,
    detail: str = "",
    now: datetime | None = None,
    ttl_min: float | None = None,
) -> tuple[Request, bool]:
    """Open an approval request for ``job``. Returns ``(request, is_new)``.

    While an unexpired request for the same job is still open, that one is
    returned with ``is_new=False`` — the caller must not ping again.
    """
    now = now or _now()
    with file_lock(_lock_target(state_dir)):
        for r in _load_all(state_dir):
            if (
                r.job == job
                and r.status in OPEN
                and not (r.status == "pending" and _expired(r, now))
            ):
                return r, False
        req = Request(
            id=uuid.uuid4().hex[:10],
            job=job,
            label=JOB_LABELS.get(job, job),
            detail=_whole_lines(detail),
            created_at=now.isoformat(),
            expires_at=(now + timedelta(minutes=ttl_min or ttl_minutes())).isoformat(),
        )
        _write(state_dir, req)
        return req, True


def decide(
    state_dir: Path | str, req_id: str, *, approve: bool, now: datetime | None = None
) -> tuple[str, Request | None]:
    """The operator's tap. Returns ``(outcome, request)``.

    Outcomes: ``approved``, ``skipped``, ``missing``, ``expired``, or the
    request's current status when it was already decided.
    """
    now = now or _now()
    with file_lock(_lock_target(state_dir)):
        req = get(state_dir, req_id)
        if req is None:
            return "missing", None
        if req.status != "pending":
            return req.status, req
        if _expired(req, now):
            req = _replace(req, status="expired", decided_at=now.isoformat())
            _write(state_dir, req)
            return "expired", req
        req = _replace(req, status="approved" if approve else "skipped", decided_at=now.isoformat())
        _write(state_dir, req)
        return req.status, req


def claim_approved(state_dir: Path | str, *, now: datetime | None = None) -> list[Request]:
    """Approved requests, flipped to ``running`` so each runs exactly once."""
    now = now or _now()
    claimed: list[Request] = []
    with file_lock(_lock_target(state_dir)):
        for r in _load_all(state_dir):
            if r.status == "approved":
                r = _replace(r, status="running")
                _write(state_dir, r)
                claimed.append(r)
    return claimed


def expire_stale(state_dir: Path | str, *, now: datetime | None = None) -> list[Request]:
    """Pending requests past their TTL become ``expired``; returned once."""
    now = now or _now()
    out: list[Request] = []
    with file_lock(_lock_target(state_dir)):
        for r in _load_all(state_dir):
            if r.status == "pending" and _expired(r, now):
                r = _replace(r, status="expired", decided_at=now.isoformat())
                _write(state_dir, r)
                out.append(r)
        _prune(state_dir, now)
    return out


def finish(
    state_dir: Path | str, req: Request, *, ok: bool, note: str = "", now: datetime | None = None
) -> None:
    now = now or _now()
    with file_lock(_lock_target(state_dir)):
        cur = get(state_dir, req.id) or req
        _write(
            state_dir,
            _replace(
                cur,
                status="done" if ok else "failed",
                finished_at=now.isoformat(),
                note=note[:300],
            ),
        )


def open_requests(state_dir: Path | str) -> list[Request]:
    return [r for r in _load_all(state_dir) if r.status in OPEN]


def requested_since(state_dir: Path | str, job: str, since: datetime) -> bool:
    """Did the scheduler fire ``job`` (as an approval request) at/after ``since``?

    The cycle watchdog uses this: a scheduled cycle the operator skipped or
    has not answered yet is a decision, not a "missed cycle" outage.
    """
    for r in _load_all(state_dir):
        try:
            if r.job == job and datetime.fromisoformat(r.created_at) >= since:
                return True
        except ValueError:
            continue
    return False


def _prune(state_dir: Path | str, now: datetime) -> None:
    cutoff = now - timedelta(days=KEEP_DAYS)
    for p in _dir(state_dir).glob("*.json"):
        try:
            r = Request.from_dict(json.loads(p.read_text()))
            if r.status not in OPEN and datetime.fromisoformat(r.created_at) < cutoff:
                p.unlink()
        except Exception:
            continue


def _replace(req: Request, **changes: Any) -> Request:
    return Request.from_dict({**req.to_dict(), **changes})


def format_request(req: Request) -> str:
    """The Telegram card. Says plainly that nothing has been spent."""
    try:
        mins = datetime.fromisoformat(req.expires_at) - datetime.fromisoformat(req.created_at)
        expires = f"{mins.total_seconds() / 3600:.1f}h"
    except ValueError:
        expires = "a few hours"
    lines = [
        "🔐 *Claude API run waiting for you*",
        f"*{req.label}*",
    ]
    if req.detail:
        lines.append(req.detail)
    lines.append(
        f"_Nothing has run and nothing is spent until you tap Run. "
        f"Skipped automatically after {expires}._"
    )
    return "\n".join(lines)
