"""The bridge: turn the Agent PM's decision into a tradeable ``Signal``.

The PM has run a simulated USD book for months and has never been able to
touch the broker. Not because its output is the wrong shape — it already
emits ``target_weights`` (``pm.py:719``), which is exactly what
``core.types.Signal`` carries — but because nobody wrote the twenty lines
that connect them. ``_clamp_weights`` even says so: caps apply "in sim
today and through the bridge later".

This is that bridge. It reads the PM's own durable decision record and
returns a ``Signal`` the existing pipeline can consume, so the PM reaches
the market the same way every strategy does:

    Signal -> combiner -> RISK MANAGER -> Order

That ordering is the point. The PM is an LLM; it can hallucinate a ticker,
fat-finger a weight, or be talked into something by its own reasoning. It
gets no special path. The hard-blocking risk manager still sizes every
order, applies exposure and per-name caps, and can refuse the lot.

Three deliberate choices
------------------------

**Reads ``last_run.json``, not ``portfolio.json``.** The former is the
DECISION ("here is what I want to hold"); the latter is the simulated
book's bookkeeping ("here is what I pretended to buy, at what marks").
Executing the decision is right; executing the sim book would import its
accounting fictions — stale marks, simulated cash, assumed fills.

**Freshness is enforced, not assumed.** The PM currently runs Monday
14:30 UTC and the cycle Friday 21:05 — four days apart. A decision made
against Monday's tape, executed on Friday's, is not the decision the PM
made. Rather than silently accept that, this refuses anything older than
``AGENT_PM_SIGNAL_MAX_AGE_H`` and says why. The intended fix is to move
the PM run to shortly before the cycle.

**Dropped names are reported, never swallowed.** The PM may hold up to 3
ETFs, but the cycle builds its instrument map from the configured equity
universe (``cycle.py:388``), so an ETF target would vanish with no log
line and the weight would quietly become cash. Every dropped symbol comes
back in ``dropped`` for the caller to surface.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from trading.agents.pm import UNIVERSE as PM_ETF_SHELF
from trading.core.clock import UtcClock
from trading.core.logging import logger
from trading.core.types import AssetClass, Instrument, Signal

#: Producer name, for attribution in the journal and the order ledger.
STRATEGY_NAME = "agent_pm"


def _setting(name: str, env: str, fallback: float) -> float:
    """Read a tunable from Settings, falling back to the environment.

    Resolved at CALL time rather than import time. A module-level
    ``os.getenv`` freezes the value when the module is first imported,
    which silently ignores a changed ``.env`` in any process that imported
    early — and "I changed the sleeve and nothing happened" is exactly the
    class of confusion this codebase keeps paying for.
    """
    try:
        from trading.core.config import settings

        return float(getattr(settings, name))
    except Exception:
        return float(os.getenv(env, str(fallback)))


def default_max_age_h() -> float:
    """How stale a PM decision may be and still be executed. Six hours
    assumes the PM runs shortly before the cycle; it is far below the
    four-day gap the old Monday schedule produced, so a mis-scheduled PM
    fails loudly instead of trading last week's view."""
    return _setting("agent_pm_signal_max_age_h", "AGENT_PM_SIGNAL_MAX_AGE_H", 6.0)


def default_sleeve_pct() -> float:
    """Fraction of TOTAL ACCOUNT EQUITY the PM may direct. Its own weights
    sum to at most MAX_GROSS (1.0) of its simulated book; scaling by this
    maps them onto a real sleeve. 0.0 disables the bridge."""
    return _setting("agent_pm_sleeve_pct", "AGENT_PM_SLEEVE_PCT", 0.0)


@dataclass(frozen=True)
class PMSignalResult:
    """Outcome of one bridge attempt. Never an exception — this runs on a
    scheduler, and a raising signal source is a signal source that stops
    running."""

    signal: Signal | None
    reason: str
    decided_at: datetime | None = None
    age_hours: float | None = None
    dropped: list[str] = field(default_factory=list)
    gross: float = 0.0
    #: The sleeve fraction this result was built with. The caller needs it
    #: to scale the strategy side down by the same amount, so the two
    #: books sum to one account rather than to 1 + sleeve.
    sleeve_pct: float = 0.0
    #: Instrument keys the PM held last cycle and does NOT want now. The
    #: caller must give these an explicit 0.0 target, or the PM can buy
    #: but never sell. Empty whenever no signal was produced — a refused
    #: cycle means "we don't know what it wants", not "sell everything".
    exiting: set[str] = field(default_factory=set)
    #: Set when these targets trade with an unacknowledged reasoning review.
    #: It must reach the approval card: the operator's /approve is then the
    #: only human check on that decision, and they need to know it.
    review_warning: str = ""
    #: Instrument keys the decision leaves as they are (conviction style). The
    #: caller takes the size from the account, not from the target weight.
    kept: set[str] = field(default_factory=set)

    @property
    def ok(self) -> bool:
        return self.signal is not None


def pm_decision_path(state_dir: Path | str) -> Path:
    return Path(state_dir) / "agent_pm" / "last_run.json"


def record_pm_refusal(
    state_dir: Path | str,
    reason: str,
    *,
    now: datetime | None = None,
) -> Path:
    """Persist a non-tradeable PM result when its input could not be prepared.

    The execution bridge reads the *latest* PM decision.  If preparing the
    authoritative candidate ladder fails, simply skipping the PM would leave
    a previously valid decision eligible for the next cycle.  Replacing it
    with an explicit failure makes that state fail closed instead.

    This deliberately writes only the decision record: the simulated PM book
    is historical research state and must not be changed merely because a new
    decision was not possible.
    """
    path = pm_decision_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ok": False,
        "ts": (now or UtcClock().now()).isoformat(),
        "reason": reason,
        "source": "runner_pm_preparation",
    }
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, indent=1)
        os.replace(tmp, path)
    except Exception:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    return path


def previous_targets_path(state_dir: Path | str) -> Path:
    return Path(state_dir) / "agent_pm" / "last_targets.json"


def load_previous_targets(state_dir: Path | str) -> set[str]:
    """Instrument keys the PM directed on its last TRADEABLE cycle.

    Without this the PM cannot sell. A target weight of zero is how a
    book says "get out", but a name the PM has dropped is ABSENT from its
    weights, not zero — and an absent key gets no delta, so no order, so
    the position stays.

    The mechanical strategy hides this for S&P names: its weight vector
    spans the whole universe, so anything it did not pick carries an
    explicit 0.0. The PM's ETF shelf sits outside that universe, and
    those are precisely the instruments it uses to express a hedge. Its
    first live decision was GLD 0.15 + XLV 0.12. Left alone, the PM's
    book would ratchet — add, never remove — while the stranded position
    kept counting toward equity and gross and quietly ate the sleeve.
    """
    path = previous_targets_path(state_dir)
    if not path.exists():
        return set()
    try:
        payload = json.loads(path.read_text())
        return {str(k) for k in payload.get("keys", [])}
    except Exception:
        logger.bind(component="pm_signal").warning(
            f"{path} unreadable — the PM will not be able to exit last cycle's names"
        )
        return set()


def save_targets(state_dir: Path | str, keys: set[str]) -> Path:
    """Record what the PM directed, so the next cycle can zero the rest.

    Only ever called for a signal that actually reached the market. A
    refused cycle must NOT overwrite this: if staleness wiped the record,
    the next good cycle would have nothing left to exit and the stranded
    positions would become permanent.
    """
    path = previous_targets_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
    with os.fdopen(fd, "w") as f:
        json.dump(
            {
                "keys": sorted(keys),
                "saved_at": datetime.now(tz=timezone.utc).isoformat(),
            },
            f,
            indent=2,
        )
    os.replace(tmp, path)
    return path


def _instrument_for(symbol: str) -> Instrument:
    """ETF shelf names are ``etf:XLK``; everything else ``equity:AAPL``.

    The distinction is not cosmetic — it is the parquet cache partition
    and the key the cycle matches on, so getting it wrong makes the name
    unpriceable rather than merely mislabelled.
    """
    cls = AssetClass.ETF if symbol in PM_ETF_SHELF else AssetClass.EQUITY
    return Instrument(symbol=symbol, asset_class=cls)


def load_pm_signal(
    state_dir: Path | str,
    *,
    now: datetime | None = None,
    max_age_h: float | None = None,
    sleeve_pct: float | None = None,
    tradeable_keys: set[str] | None = None,
) -> PMSignalResult:
    """Read the PM's latest decision and express it as a ``Signal``.

    ``sleeve_pct`` scales PM weights onto a slice of real equity, so PM
    and momentum stay separately attributable and the PM's exposure is
    bounded before the risk manager ever sees it. ``tradeable_keys``, when
    given, is the set of ``Instrument.key`` the cycle can actually price;
    anything outside it is dropped and reported rather than silently lost.
    """
    now = now or datetime.now(tz=timezone.utc)
    max_age_h = default_max_age_h() if max_age_h is None else max_age_h
    sleeve_pct = default_sleeve_pct() if sleeve_pct is None else sleeve_pct

    if (
        not math.isfinite(sleeve_pct)
        or sleeve_pct > 1
        or not math.isfinite(max_age_h)
        or max_age_h <= 0
    ):
        return PMSignalResult(None, "invalid PM bridge limits; refusing the PM sleeve")

    if sleeve_pct <= 0:
        return PMSignalResult(None, "PM bridge disabled (AGENT_PM_SLEEVE_PCT=0)")

    path = pm_decision_path(state_dir)
    try:
        raw: dict[str, Any] = json.loads(path.read_text())
    except FileNotFoundError:
        return PMSignalResult(None, f"no PM decision yet at {path}")
    except Exception as e:
        logger.bind(component="pm_signal").warning(f"unreadable PM decision: {e!r}")
        return PMSignalResult(None, f"unreadable PM decision: {type(e).__name__}")

    if not isinstance(raw, dict):
        return PMSignalResult(None, "PM decision must be a JSON object")

    if not raw.get("ok"):
        return PMSignalResult(None, f"last PM run failed: {raw.get('reason', 'unknown')}")

    # A PM decision made from stale ranks is a research artifact, not a
    # tradeable signal.  The mechanical strategy has its own cache/risk
    # safeguards; this gate prevents the discretionary sleeve from turning
    # yesterday's agent narrative into a fresh live entry.
    if raw.get("candidate_ladder_stale") is True:
        return PMSignalResult(
            None, "PM candidate snapshot is stale — not trading discretionary entries"
        )

    try:
        decided_at = datetime.fromisoformat(str(raw["ts"]))
    except Exception:
        return PMSignalResult(None, f"PM decision has an unparseable ts: {raw.get('ts')!r}")
    if decided_at.tzinfo is None:
        decided_at = decided_at.replace(tzinfo=timezone.utc)

    age_h = (now - decided_at).total_seconds() / 3600.0
    if age_h > max_age_h:
        # Loud, because the likely cause is a scheduling gap rather than a
        # one-off — and a bridge that quietly does nothing every week is
        # indistinguishable from a PM that keeps choosing to hold.
        logger.bind(component="pm_signal").warning(
            f"PM decision is {age_h:.1f}h old (limit {max_age_h:.0f}h) — not trading it. "
            "Schedule the PM run shortly before the cycle."
        )
        return PMSignalResult(
            None,
            f"PM decision {age_h:.1f}h old, limit {max_age_h:.0f}h",
            decided_at=decided_at,
            age_hours=age_h,
        )

    from trading.agents.pm_audit import (
        _integrity_block_reason,
        _review_block_reason,
        _review_warning,
        reasoning_review_blocks,
    )

    # Integrity always withholds. An open reasoning review withholds only
    # where it is the last human check — see ``reasoning_review_blocks``.
    review_block = (
        _review_block_reason(Path(state_dir), raw)
        if reasoning_review_blocks()
        else _integrity_block_reason(Path(state_dir), raw)
    )
    if review_block:
        return PMSignalResult(None, review_block, decided_at=decided_at, age_hours=age_h)
    review_warning = _review_warning(Path(state_dir), raw)
    cash_plan = (raw.get("reasoning_review") or {}).get("cash_plan") or {}
    try:
        cash_weight = float(raw.get("cash_weight") or 0)
    except (TypeError, ValueError):
        # /pm reads this file too, outside the cycle's catch-all.
        return PMSignalResult(None, "PM decision has an invalid cash weight; request /pm run")
    if raw.get("reasoning_contract_version") and cash_weight > 0.5:
        try:
            due = datetime.fromisoformat(str(cash_plan.get("review_at")))
            if due.tzinfo is None or now >= due:
                return PMSignalResult(
                    None, "PM cash thesis is due for reassessment; request /pm run"
                )
        except (ValueError, TypeError):
            # Incomplete metadata already requires exact-decision review.
            # Missing metadata cannot be misrepresented as a fresh deadline.
            pass

    weights = raw.get("weights") or {}
    all_cash = raw.get("all_cash") is True and weights == {}
    if not isinstance(weights, dict) or not (weights or all_cash):
        return PMSignalResult(
            None, "PM decision carries no weights", decided_at=decided_at, age_hours=age_h
        )

    from trading.agents.exceptions import approved_exception_limits, exception_block_reason

    # A ticker approval is not a blanket approval of every future thesis.
    # Legacy decisions without a referenced review must be regenerated.
    review_ids = raw.get("off_ladder_exception_ids")
    proposal_ids = {str(value) for value in review_ids} if isinstance(review_ids, list) else set()
    approved_limits = approved_exception_limits(state_dir, now=now, proposal_ids=proposal_ids)
    off_ladder_targets = {
        str(symbol).upper().strip() for symbol in raw.get("off_ladder_targets", [])
    }
    approval_blocked = sorted(off_ladder_targets - set(approved_limits))

    keyed: dict[str, float] = {}
    dropped: list[str] = []
    for sym, w in weights.items():
        normalized = str(sym).upper().strip()
        if normalized in approval_blocked:
            dropped.append(f"{normalized} (off-ladder approval required)")
            continue
        try:
            if isinstance(w, bool):
                return PMSignalResult(
                    None, f"PM decision has invalid numeric weight for {normalized}"
                )
            w = float(w)
        except (TypeError, ValueError):
            dropped.append(str(sym))
            continue
        if not math.isfinite(w):
            # Do not silently drop this name: doing so could manufacture
            # an exit from corrupted state instead of the PM's decision.
            return PMSignalResult(None, f"PM decision has invalid numeric weight for {normalized}")
        if w <= 0:
            continue
        if normalized in approved_limits:
            # Preserve the reviewed risk budget even if the PM revises its
            # rationale between approval and the live cycle.
            w = min(w, approved_limits[normalized])
        ins = _instrument_for(normalized)
        if tradeable_keys is not None and ins.key not in tradeable_keys:
            dropped.append(ins.symbol)
            continue
        keyed[ins.key] = w * sleeve_pct

    if dropped:
        logger.bind(component="pm_signal").warning(
            f"PM targets not tradeable in this universe, weight goes to cash: {sorted(dropped)}"
        )
    if not keyed and not all_cash:
        return PMSignalResult(
            None,
            (
                exception_block_reason(
                    state_dir, set(approval_blocked), now=now, proposal_ids=proposal_ids
                )
                if approval_blocked
                else "no PM target survived instrument mapping"
            ),
            decided_at=decided_at,
            age_hours=age_h,
            dropped=sorted(dropped),
        )

    # Everything the PM directed last cycle and no longer wants. These
    # need an explicit zero downstream; absent is not the same as flat.
    # Computed only on the tradeable path — see PMSignalResult.exiting.
    exiting = load_previous_targets(state_dir) - set(keyed)
    if exiting:
        logger.bind(component="pm_signal").info(
            f"PM exiting {len(exiting)} name(s) held last cycle: {sorted(exiting)}"
        )

    kept = {_instrument_for(str(s).upper()).key for s in raw.get("kept") or []} & set(keyed)
    gross = sum(keyed.values())
    signal = Signal(
        ts=decided_at,
        strategy=STRATEGY_NAME,
        target_weights=keyed,
        metadata={
            "decided_at": decided_at.isoformat(timespec="seconds"),
            "age_hours": f"{age_h:.2f}",
            "sleeve_pct": f"{sleeve_pct:.4f}",
            "gross_of_account": f"{gross:.4f}",
            "n_targets": str(len(keyed)),
            "dropped": ",".join(sorted(dropped)),
            # Carried so an order can be read back against the reasoning
            # that produced it, months later.
            "pm_equity": str(raw.get("equity", "")),
        },
    )
    logger.bind(component="pm_signal").info(
        f"PM signal: {len(keyed)} name(s), gross {gross:.2%} of account, decision {age_h:.1f}h old"
    )
    return PMSignalResult(
        signal,
        "ok",
        decided_at=decided_at,
        age_hours=age_h,
        dropped=sorted(dropped),
        gross=gross,
        sleeve_pct=sleeve_pct,
        exiting=exiting,
        review_warning=review_warning,
        kept=kept,
    )


def format_bridge_note(result: PMSignalResult) -> str:
    """One line for Telegram. Silence on the happy path is wrong here —
    the operator needs to know whether the PM actually reached the market
    this cycle, because 'held everything' and 'the bridge refused' look
    identical in a position report."""
    if result.signal is None:
        return f"🧠 Agent PM → market: *not traded* — {result.reason}"
    note = (
        f"🧠 Agent PM → market: {len(result.signal.target_weights)} name(s), "
        f"{result.gross:.1%} of account"
    )
    if result.dropped:
        note += f" · dropped {', '.join(result.dropped)}"
    if result.review_warning:
        note += "\n" + result.review_warning
    return note


def stale_by(result: PMSignalResult, *, max_age_h: float | None = None) -> timedelta | None:
    """How far past the freshness limit the decision is, or None."""
    max_age_h = default_max_age_h() if max_age_h is None else max_age_h
    if result.age_hours is None or result.age_hours <= max_age_h:
        return None
    return timedelta(hours=result.age_hours - max_age_h)
