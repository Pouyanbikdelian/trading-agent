"""Inline keyboards, and the callback data behind them.

A tap is worth more than a typed command when the operator is on a phone:
it cannot be misspelled, it cannot be sent with the wrong argument, and it
carries the context of the message it is attached to. That last property
is also the danger.

The stale-button problem
------------------------
A Telegram inline keyboard lives forever in the chat history. Scroll back
three weeks, tap ``✅ Approve``, and without a binding token that tap
approves *whatever cycle happens to be pending right now* — a basket the
operator has never seen. So every action that touches state carries the id
of the thing it was created for, and the handler refuses when the id no
longer matches. A stale tap is answered with an explanation, never with an
order.

What deliberately has no button
-------------------------------
Nothing that submits or cancels an order: no ``/buy``, ``/sell``,
``/close``, ``/flatten``, and no ``/halt`` (which force-flattens on the
next cycle). Those stay typed. A mis-tap while the phone is in a pocket
should not be able to move money, and the friction of typing is the point.
Cycle approval is the exception that proves the rule: it is a decision the
operator is *already being asked to make*, it is bound to one specific
basket, and it still runs through the risk manager.

Wire format
-----------
Telegram caps ``callback_data`` at 64 bytes, so the encoding is terse:
``1|action|token``. Version first, so a bot restarted mid-deploy can
recognise and reject buttons minted by an older format rather than
misreading them.
"""

from __future__ import annotations

from typing import Any

CB_VERSION = "1"
_SEP = "|"
MAX_CALLBACK_BYTES = 64

# --- actions. Keep short: they share 64 bytes with the token.
ACT_APPROVE = "a"
ACT_APPROVE_SCALED = "as"
ACT_CONFIRM_REVISED = "ar"
ACT_REJECT = "rj"
ACT_MODE_CONFIRM = "mc"
ACT_MODE_CANCEL = "mx"
ACT_DESK_APPROVE = "da"
ACT_DESK_CANCEL = "dx"
ACT_CMD_CONFIRM = "cc"  # confirm a staged operator command (token = its id)
ACT_CMD_CANCEL = "cx"
ACT_RUN = "run"  # a read-only command, named in the token
ACT_LLM_RUN = "lr"  # approve one queued Claude API run (token = request id)
ACT_LLM_SKIP = "lx"  # skip it

# Read-only commands a button may run. An allowlist rather than "any
# command": it means a malformed or hostile callback cannot reach a
# handler that trades, even if the dispatch table changes later.
SAFE_COMMANDS = frozenset(
    {
        "/positions",
        "/status",
        "/health",
        "/orders",
        "/pending",
        "/proposal",
        "/candidates",
        "/regime",
        "/holds",
        "/detail",
        # Convenes the committee: advisory, one LLM round, no order path.
        # The sentinel's "Debate it" button sent it and was refused, so the
        # button answered "can't be run from a button" (fixed 2026-09-26).
        "/committee",
        # Expands a compact macro/geopolitics alert into full cards. Read-only.
        "/events detail",
        "/sleeve",
    }
)


def encode(action: str, token: str = "") -> str:
    """Build callback data, raising if it will not fit Telegram's cap.

    Raising here (rather than truncating) is deliberate: a silently
    truncated token would produce a button that always looks stale.
    """
    data = f"{CB_VERSION}{_SEP}{action}{_SEP}{token}"
    if len(data.encode("utf-8")) > MAX_CALLBACK_BYTES:
        raise ValueError(f"callback data too long ({len(data)}B): {data!r}")
    return data


def decode(data: str) -> tuple[str, str] | None:
    """Parse callback data into ``(action, token)``.

    Returns None for anything unparseable or from another version — the
    caller then tells the operator to use the current message instead of
    guessing at intent.
    """
    if not data:
        return None
    parts = data.split(_SEP)
    if len(parts) != 3 or parts[0] != CB_VERSION:
        return None
    action, token = parts[1], parts[2]
    if not action:
        return None
    return action, token


def _button(text: str, action: str, token: str = "") -> dict[str, str]:
    return {"text": text, "callback_data": encode(action, token)}


def _markup(rows: list[list[dict[str, str]]]) -> dict[str, Any]:
    return {"inline_keyboard": rows}


def approval_keyboard(cycle_id: str) -> dict[str, Any]:
    """Buttons for the per-cycle approval prompt.

    ``cycle_id`` is truncated to the 8 chars the prompt already displays,
    which is what bounds the callback data. Collisions across 8 hex chars
    are not a practical concern for one operator's weekly cycles, and the
    handler re-checks against the currently-pending id anyway.
    """
    cid = str(cycle_id)[:8]
    return _markup(
        [
            [
                _button("✅ Approve", ACT_APPROVE, cid),
                _button("📉 80%", ACT_APPROVE_SCALED, f"{cid}:80"),
            ],
            [
                _button("❌ Reject", ACT_REJECT, cid),
                _button("📋 Explain plan", ACT_RUN, "/proposal"),
            ],
            [
                _button("🏆 Alternatives", ACT_RUN, "/candidates"),
                _button("📊 Positions", ACT_RUN, "/positions"),
            ],
        ]
    )


def revised_approval_keyboard(cycle_id: str, preview_id: str) -> dict[str, Any]:
    """Final confirmation for one runner-built revised approval plan.

    Both ids are carried because a cycle can have an initial basket and a
    revised preview in the same chat. A confirmation must bind to both, or
    an old tap could approve a later revision that the operator never saw.
    """
    token = f"{str(cycle_id)[:8]}:{str(preview_id)[:12]}"
    return _markup(
        [
            [
                _button("✅ Confirm revised plan", ACT_CONFIRM_REVISED, token),
                _button("❌ Reject", ACT_REJECT, str(cycle_id)[:8]),
            ],
            [_button("📊 Positions", ACT_RUN, "/positions")],
        ]
    )


def events_keyboard(major: bool = False) -> dict[str, Any]:
    """Buttons under a compact event alert: expand it; debate it if major."""
    row = [_button("📖 Details", ACT_RUN, "/events detail")]
    if major:
        row.append(_button("🧠 Debate it", ACT_RUN, "/committee"))
    return _markup([row])


def llm_gate_keyboard(request_id: str) -> dict[str, Any]:
    """Run/Skip for one queued Claude API run (runtime/llm_gate.py).

    Bound to the request id, so an old card in the chat history can only
    ever approve the run it was minted for — never whatever is queued now.
    """
    return _markup(
        [
            [
                _button("▶️ Run", ACT_LLM_RUN, request_id),
                _button("⏭ Skip", ACT_LLM_SKIP, request_id),
            ]
        ]
    )


def sentinel_keyboard() -> dict[str, Any]:
    """Buttons for a sentinel alert.

    No trim or close button by design — see the module docstring. The
    useful actions here are "look closer" and "argue about it", both of
    which are free of the order path. ``/committee`` costs one LLM call.
    """
    return _markup(
        [
            [
                _button("🧠 Debate it", ACT_RUN, "/committee"),
                _button("📊 Positions", ACT_RUN, "/positions"),
            ]
        ]
    )


def mode_keyboard(mode: str) -> dict[str, Any]:
    """Confirm/cancel for a staged mode change, bound to that mode.

    The binding matters: staging ``defense``, changing your mind, staging
    ``bear``, then tapping the older message's ``Confirm`` must not apply
    ``defense``.
    """
    return _markup(
        [
            [
                _button("✅ Confirm", ACT_MODE_CONFIRM, str(mode)[:16]),
                _button("✖️ Cancel", ACT_MODE_CANCEL, str(mode)[:16]),
            ]
        ]
    )


def command_confirm_keyboard(token: str) -> dict[str, Any]:
    """Confirm/cancel one staged operator command (bot.confirmations).

    Bound to the staged command's token, so an older message's button
    cannot confirm whatever was staged after it.
    """
    return _markup(
        [
            [
                _button("✅ Confirm", ACT_CMD_CONFIRM, token),
                _button("✖️ Cancel", ACT_CMD_CANCEL, token),
            ]
        ]
    )


def desk_change_keyboard(proposal_id: str) -> dict[str, Any]:
    """Approve/cancel exactly one desk-state proposal.

    Unlike a cycle decision, this only changes the operator watchlist or
    permanent-memory metadata.  It is still bound to the full proposal id:
    an old Telegram button must never approve a later request.
    """
    return _markup(
        [
            [
                _button("✅ Approve", ACT_DESK_APPROVE, proposal_id),
                _button("✖️ Cancel", ACT_DESK_CANCEL, proposal_id),
            ]
        ]
    )


def read_only_keyboard(*commands: str) -> dict[str, Any] | None:
    """A row of buttons for read-only commands, or None if none are valid."""
    row = [_button(c, ACT_RUN, c) for c in commands if c in SAFE_COMMANDS]
    return _markup([row]) if row else None
