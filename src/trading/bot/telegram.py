r"""Long-polling Telegram command bot.

Runs as a separate process from the trading runner. Receives commands
from the operator's phone, mutates the on-disk state (halt.json), and
responds with status snapshots pulled from the same SQLite stores the
runner writes to.

Why long polling and not webhooks
---------------------------------
Webhooks require a publicly reachable HTTPS endpoint with a valid TLS
cert. That's needless complexity for a single-operator bot — long
polling works through any NAT, no inbound ports, no TLS. The trade-off
is a single open HTTP connection 24/7, which is trivial.

Authorization
-------------
Only the chat ID configured in ``settings.telegram_chat_id`` is
accepted. Every other message is silently ignored. Bots can be added
to groups; the authorization check prevents anyone else in such a
group (or a typo'd chat) from issuing commands.

Commands
--------
``/start``       — greeting + help
``/help``        — command list
``/status``      — env, halted, heartbeat age, last cycle outcome
``/positions``   — current positions and weights
``/report``      — generate a fresh weekly report and send the summary
``/halt``        — set halt.json. Optional reason after the slash.
``/resume``      — clear halt.json
``/heartbeat``   — runner heartbeat age in seconds
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import shlex
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pandas as pd

from trading.bot import registry
from trading.core.config import PROJECT_ROOT, settings
from trading.core.logging import logger

if TYPE_CHECKING:
    from trading.bot.desk import ChangeResult, DeskChangeStore

BOT_API_BASE = "https://api.telegram.org"
POLL_TIMEOUT = 25  # seconds — long-poll
# Rewritten 2026-09-26 for the desk as it now runs: the Agent PM's targets
# trade, every basket waits for /approve, and the cycle runs every second
# Friday or on demand. Grouped by what the operator is trying to do, one
# line per job; momentum-era commands (/k) are gone and near-duplicates
# (/ask, /thesis, /heartbeat) still work but are not advertised.
HELP_TEXT = (
    "*Trading desk — commands*\n\n"
    "*At a glance*\n"
    "/status — desk, halt, next cycle, PM decision\n"
    "/health — broker login, heartbeat, command queue\n"
    "/positions · /balances — holdings and cash\n"
    "/orders · /pending — recent and working orders\n"
    "/report — written summary of the book and the news\n\n"
    "*Cycle* (whenever you ask)\n"
    "/cycle — run one now; the PM decides first if needed\n"
    "/proposal — the basket waiting for you\n"
    "/approve — send it · `/approve 80` scales it to 80%\n"
    "/approve only SYM … · /approve all except SYM … — partial\n"
    "/approve flat — flatten instead · /reject — skip this cycle\n"
    "/candidates — the candidate ladder next to the plan\n"
    "/pick 1 3 5 — swap in ladder ranks, equal-weighted\n"
    "/review — the latest review-only card (while halted)\n\n"
    "*Agents*\n"
    "/committee — convene a debate now · /detail — the full transcript\n"
    "/pm — the PM's targets · /pm run — decide again (no order)\n"
    "/sleeve — the regime-switch ETF sleeve: regime and allocation\n"
    "/runs — Claude API runs waiting for your Run/Skip tap\n"
    "/why SYM — why we bought, sold or held it\n"
    "/mandates — your standing instructions (type one to add it)\n"
    "/lessons · /lesson — what the desk has learned\n"
    "/memory — which agents beat the S&P · /edge — do picks beat the names passed on?\n"
    "/rule — are the buying rules still working?\n"
    "/exceptions — off-ladder ideas waiting for your call\n"
    "/watchlist — the companies every agent looks at first\n\n"
    "*Find a great company*\n"
    "/board — what is ready to buy, and what your other stocks still need\n"
    "/check SYM — Claude checks one company: leader, partners, deals, why it's cheap\n\n"
    "*Market* (free)\n"
    "/news — what's new on your holdings · `/news now` scans\n"
    "/risk — which market this is, what the desk does in it, and odds on big events\n"
    "/events — macro & geopolitical headlines, 24h · `detail` expands · `now` scans\n"
    "/regime — regime and SPY/VIX readings\n"
    "/signal — the candidate ladder right now\n"
    "/correlation — how your holdings move together\n\n"
    "*Trade by hand* (queued, runs within ~5 s)\n"
    "/buy SYM QTY \\[LIMIT] — e.g. `/buy AAPL 10 180`\n"
    "/sell SYM \\[QTY|all] \\[LIMIT] · /close SYM · /flatten\n"
    "/hold · /unhold · /holds — positions the desk must never touch\n"
    "/exclude · /unexclude · /exclusions — names never to buy\n"
    "/fx 5000 CHF to USD — convert · /fx-rate USD CHF — rate\n\n"
    "*Safety*\n"
    "/halt \\[reason] — stop new exposure; exits still work\n"
    "/resume — clear the halt (asks to confirm)\n"
    "/mode bull|neutral|defense|bear|flatten — preview a posture\n"
    "/confirm · /cancel — confirm or drop a staged command\n"
    "/baseline — the kill-switch reference\n"
    "/refresh · /reconnect — refresh data · bounce the broker link\n"
    "/gateway stop|start|status — release your IBKR session to trade by hand "
    "in TWS or mobile; stop also halts\n\n"
    "*Money in / out* (keeps returns honest)\n"
    "/deposit · /withdraw AMOUNT \\[CCY] \\[DATE] — record a transfer\n"
    "/flows — recorded deposits and withdrawals\n"
)


# ---------------------------------------------------------------------------
# Low-level Bot API helpers
# ---------------------------------------------------------------------------


def _split_for_telegram(text: str, limit: int = 3800, max_chunks: int = 4) -> list[str]:
    """Split a long reply into <=limit chunks on line boundaries.

    Telegram hard-caps messages at 4096 chars; long committee transcripts
    were being cut mid-sentence. Multiple messages beat truncation."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    current = ""
    for line in text.split("\n"):
        if len(current) + len(line) + 1 > limit and current:
            chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    if len(chunks) > max_chunks:
        chunks = chunks[:max_chunks]
        chunks[-1] += "\n…(truncated)"
    return chunks


class ButtonReply(str):
    """A reply that carries an inline keyboard.

    str subclass for the same reason as PlainReply: every existing caller
    and test that treats a reply as text keeps working, and only the send
    path needs to know about the extra attribute.
    """

    markup: dict[str, Any]
    plain: bool

    def __new__(cls, text: str, markup: dict[str, Any], *, plain: bool = False) -> ButtonReply:
        obj = super().__new__(cls, text)
        obj.markup = markup
        obj.plain = plain
        return obj


class PlainReply(str):
    """A reply that must be sent WITHOUT Telegram markdown parsing.

    LLM-generated copilot answers are not markdown-safe: legacy Telegram
    markdown silently eats underscore pairs, so an answer quoting an
    evidence key like ``NOW_agent_pm_simulated_book`` rendered as
    ``NOWagentpmsimulatedbook`` (operator report, 2026-07-16). str
    subclass so every existing dispatch/test path is unaffected.
    """


async def _send(
    client: httpx.AsyncClient,
    token: str,
    chat_id: str,
    text: str,
    *,
    plain: bool = False,
    reply_markup: dict[str, Any] | None = None,
) -> None:
    """POST sendMessage. Never raises — bot loop must keep running.

    Markdown parse failures (400 with "can't parse entities") have caused us
    to drop critical alerts (e.g. broker rejection messages with unbalanced
    backticks). On any 400 we retry once as plain text so the operator
    *always* sees the message; aesthetics lose to deliverability.
    ``plain=True`` skips markdown entirely (see PlainReply).

    ``reply_markup`` attaches an inline keyboard. It survives the plain-text
    retry: losing the buttons would leave the operator staring at an
    approval prompt with no way to answer it except typing.
    """
    url = f"{BOT_API_BASE}/bot{token}/sendMessage"
    base: dict[str, Any] = {
        "chat_id": chat_id,
        "text": text,
        "disable_web_page_preview": True,
    }
    if reply_markup is not None:
        base["reply_markup"] = reply_markup
    try:
        if plain:
            r = await client.post(url, json=base, timeout=10.0)
            if r.status_code >= 400:
                logger.warning(f"telegram send failed: {r.status_code} {r.text[:200]}")
            return
        r = await client.post(url, json={**base, "parse_mode": "Markdown"}, timeout=10.0)
        if r.status_code == 400:
            logger.warning(
                f"telegram markdown parse failed, retrying as plain text: {r.text[:200]}"
            )
            r = await client.post(url, json=base, timeout=10.0)
        if r.status_code >= 400:
            logger.warning(f"telegram send failed: {r.status_code} {r.text[:200]}")
    except Exception as e:
        logger.warning(f"telegram send error: {e}")


async def _answer_callback(
    client: httpx.AsyncClient, token: str, callback_id: str, text: str = ""
) -> None:
    """Acknowledge a button tap so Telegram stops showing the spinner.

    Unanswered callbacks leave the button spinning for ~30s, which reads
    as "the bot is dead". Answered first, acted on second — the ack is
    cosmetic and must never be blocked by the work."""
    try:
        await client.post(
            f"{BOT_API_BASE}/bot{token}/answerCallbackQuery",
            json={"callback_query_id": callback_id, "text": text[:200]},
            timeout=10.0,
        )
    except Exception as e:
        logger.warning(f"telegram answerCallbackQuery error: {e}")


async def _strip_keyboard(
    client: httpx.AsyncClient, token: str, chat_id: str, message_id: int
) -> None:
    """Remove the inline keyboard from a message that has been acted on.

    Idempotency by removal: once the buttons are gone the same prompt
    cannot be tapped twice, which matters when the two taps would be
    ``Approve`` and then ``Approve`` again on a re-run cycle."""
    try:
        await client.post(
            f"{BOT_API_BASE}/bot{token}/editMessageReplyMarkup",
            json={"chat_id": chat_id, "message_id": message_id, "reply_markup": {}},
            timeout=10.0,
        )
    except Exception as e:
        logger.warning(f"telegram editMessageReplyMarkup error: {e}")


async def _get_updates(client: httpx.AsyncClient, token: str, offset: int) -> list[dict[str, Any]]:
    """Long-poll for the next batch of updates."""
    try:
        r = await client.get(
            f"{BOT_API_BASE}/bot{token}/getUpdates",
            params={"offset": offset, "timeout": POLL_TIMEOUT},
            timeout=POLL_TIMEOUT + 5,
        )
        if r.status_code >= 400:
            logger.warning(f"telegram getUpdates failed: {r.status_code}")
            return []
        data = r.json()
        return data.get("result", []) if data.get("ok") else []
    except httpx.TimeoutException:
        return []  # normal — no new messages
    except Exception as e:
        logger.warning(f"telegram getUpdates error: {e}")
        await asyncio.sleep(2)
        return []


# ---------------------------------------------------------------------------
# Command handlers — each returns the reply text
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with open(fd, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _write_cycle_trigger(path: Path, *, reason: str, mode: str) -> None:
    """Atomically request a specifically-scoped off-cycle action.

    ``trigger_now.flag`` is shared between the Telegram process and the
    runner. A direct ``write_text`` can expose a partially-written JSON
    document to the runner; treating that parse failure as a legacy execute
    request would turn a review request into an order-capable cycle. Keep
    every new producer on the atomic JSON path and make the mode explicit.
    """
    _atomic_write_json(
        path,
        {
            "reason": reason,
            "ts": datetime.now(tz=timezone.utc).isoformat(),
            "mode": mode,
        },
    )


def _cmd_halt(args: list[str]) -> str:
    """Stop trading. Does NOT liquidate — see risk/halt_file.py.

    This used to reply "Next cycle will force-flatten positions" while
    writing a flag that nothing read. An operator who halted in an
    emergency would have walked away believing the book was being
    closed. The reply now states what is actually true, including
    whether anything is still watching the positions.
    """
    from trading.risk.halt_file import describe_exposure, set_halted

    reason = " ".join(args) if args else "telegram"
    # set_halted read-modify-writes under the cross-process file lock, so
    # the kill-switch baselines survive (audit fix #9 kept, plus the
    # baseline-erasure bug found 2026-08-07).
    set_halted(settings.state_dir, halted=True, reason=reason)
    logger.bind(reason=reason).warning("telegram halt")
    return f"🛑 *HALTED* — reason: `{reason}`\nNo new orders will be submitted.\n{describe_exposure(settings.state_dir)}"


def _cmd_hold(args: list[str]) -> str:
    """``/hold NVDA`` — pin a symbol: the cycle will neither sell nor add
    to it until ``/unhold``. Manual /buy /sell /close /flatten still work."""
    from trading.runner.holds import load_holds, save_holds

    if not args:
        return registry.usage_for("/hold") + " — freeze a position out of the rebalance cycle"
    sym = args[0].upper()
    holds = load_holds(settings.state_dir)
    if sym in holds:
        return f"`{sym}` is already held. `/holds` to list."
    holds.add(sym)
    save_holds(settings.state_dir, holds)
    logger.bind(symbol=sym).info("telegram hold added")
    msg = (
        f"\U0001f4cc `{sym}` pinned — the cycle will not touch it (no sells, no adds).\n"
        f"_Manual `/sell {sym} ...` and `/flatten` still work. "
        f"`/unhold {sym}` to release._"
    )
    # Ghost pins were one of the six defects found in the July 2026 audit.
    # The SLOT half was fixed then — apply_runtime_overrides now ignores a
    # pin with no position, so the basket is no longer one name short.
    # This message still said it "reserves a basket slot" until 2026-08-10,
    # describing behaviour that had been gone for a month.
    #
    # What remains true is the part operators actually trip over: a hold
    # freezes a symbol in BOTH directions. Pinning something you do not
    # own does not protect anything — it stops the cycle ever buying it.
    if not _holds_position(sym):
        msg += (
            f"\n\n⚠️ `{sym}` isn't in the current book, so there's nothing to "
            "protect. A hold blocks BUYS as well as sells, so this stops the "
            f"cycle ever opening `{sym}` until you `/unhold {sym}`."
        )
    return msg


def _normalize_excluded_symbol(raw: str) -> str:
    from trading.runner.exclusions import normalize_symbol

    return normalize_symbol(raw)


def _cmd_exclude(args: list[str]) -> str:
    """``/exclude PM [reason]`` — ban a name from ever being bought again.

    The counterpart to ``/hold``, and deliberately asymmetric to it. A
    hold freezes a symbol in both directions to protect a conviction
    position. An exclusion only blocks the buy side: you must always be
    able to get out of a name you have banned.

    Enforced in code (``runner/exclusions.py``), not by asking a model
    nicely. The 2026-08-19 audit found the operator's "don't buy PM" had
    been stored as a 14-day free-text mandate that expired silently and
    that no filter ever consulted.
    """
    from trading.runner.exclusions import add_exclusion, load_exclusions

    if not args:
        return registry.usage_for("/exclude") + " — never buy this symbol again"
    try:
        sym = _normalize_excluded_symbol(args[0])
    except ValueError:
        return f"`{args[0]}` doesn't look like a ticker."
    reason = " ".join(args[1:]).strip()

    if sym in load_exclusions(settings.state_dir):
        return f"`{sym}` is already excluded. `/exclusions` to list, `/unexclude {sym}` to allow."
    try:
        add_exclusion(settings.state_dir, sym, reason=reason)
    except Exception as e:
        logger.bind(component="bot").exception("could not write exclusion")
        return f"❌ could not record the exclusion: `{type(e).__name__}: {e}`"

    logger.bind(symbol=sym, reason=reason).warning("telegram exclusion added")
    lines = [
        f"🚫 `{sym}` excluded — nothing automatic will ever buy it again.",
        "",
        "Blocked: the agent PM's target weights, every cycle buy, and the "
        "candidate scoreboard (`/pick` won't offer it).",
        f"Still allowed: selling, `/close {sym}`, `/flatten`, and an explicit "
        f"manual `/buy {sym} ...` — you can overrule yourself, the system can't.",
    ]
    if reason:
        lines.append(f"Reason on file: _{reason}_")
    if _holds_position(sym):
        lines.append(
            f"\n⚠️ you currently hold `{sym}`. This does *not* sell it — excluding "
            f"a name never liquidates a position. `/close {sym}` if you want out now."
        )
    lines.append(f"_`/unexclude {sym}` to allow it again. Exclusions never expire._")
    return "\n".join(lines)


def _cmd_unexclude(args: list[str]) -> str:
    """``/unexclude PM`` — lift a standing ban."""
    from trading.runner.exclusions import remove_exclusion

    if not args:
        return registry.usage_for("/unexclude") + " — allow a previously excluded symbol"
    try:
        sym = _normalize_excluded_symbol(args[0])
    except ValueError:
        return f"`{args[0]}` doesn't look like a ticker."
    try:
        removed = remove_exclusion(settings.state_dir, sym)
    except Exception as e:
        logger.bind(component="bot").exception("could not remove exclusion")
        return f"❌ could not update the exclusion list: `{type(e).__name__}: {e}`"
    if not removed:
        return f"`{sym}` was not excluded. `/exclusions` to list."
    logger.bind(symbol=sym).warning("telegram exclusion removed")
    return (
        f"✅ `{sym}` is no longer excluded — the PM and the cycle may buy it again "
        "from the next cycle onwards."
    )


def _cmd_exclusions() -> str:
    """``/exclusions`` — the standing never-buy list, with reasons."""
    from trading.runner.exclusions import load_exclusion_details

    try:
        entries = load_exclusion_details(settings.state_dir)
    except Exception:
        # Loud, because enforcement fails OPEN on a corrupt file: a broken
        # list means nothing is being blocked right now, and silence would
        # read as "no bans configured".
        logger.bind(component="bot").exception("exclusions file unreadable")
        return (
            "⚠️ `exclusions.json` could not be read, so *nothing is currently being "
            "blocked*. Re-issue `/exclude SYM` for each name you want banned."
        )
    if not entries:
        return (
            "no standing exclusions. `/exclude PM tobacco` bans a name from every "
            "automatic buy — the PM, the cycle and the `/pick` scoreboard."
        )
    lines = ["🚫 *Never buy* (automatic paths only; selling always works)"]
    for symbol in sorted(entries):
        meta = entries[symbol] or {}
        reason = str(meta.get("reason") or "").strip()
        added = str(meta.get("added_at") or "")[:10]
        detail = f" — _{reason}_" if reason else ""
        stamp = f" · since {added}" if added else ""
        lines.append(f"  `{symbol}`{detail}{stamp}")
    lines += ["", "_`/unexclude SYM` to lift one. Exclusions never expire._"]
    return "\n".join(lines)


def _holds_position(symbol: str) -> bool:
    """True if the latest snapshot shows a non-zero position in ``symbol``.

    Best-effort: an unreadable snapshot returns True so we stay quiet
    rather than warn wrongly."""
    try:
        from trading.runner.state import RunnerStore

        snap = RunnerStore(settings.state_dir / "runner.db").latest_snapshot()
        if snap is None or not snap.positions:
            return False
        return any(
            p.instrument.symbol.upper() == symbol.upper() and p.quantity
            for p in snap.positions.values()
        )
    except Exception:
        return True


def _cmd_unhold(args: list[str]) -> str:
    from trading.runner.holds import load_holds, save_holds

    if not args:
        return registry.usage_for("/unhold")
    sym = args[0].upper()
    holds = load_holds(settings.state_dir)
    if sym not in holds:
        return f"`{sym}` is not held. `/holds` to list."
    holds.discard(sym)
    save_holds(settings.state_dir, holds)
    logger.bind(symbol=sym).info("telegram hold removed")
    return f"\U0001f513 `{sym}` released — the next cycle manages it normally again."


def _cmd_holds() -> str:
    from trading.runner.holds import load_holds

    holds = load_holds(settings.state_dir)
    if not holds:
        return "_no pinned positions — `/hold <sym>` to pin one._"
    return "\U0001f4cc *Pinned positions / no-trade rules* (not proof of ownership):\n" + "\n".join(
        f"  • `{s}`" for s in sorted(holds)
    )


def _cmd_correlation() -> str:
    """``/correlation`` — pairwise 12m correlation of current holdings."""
    from trading.runner.state import RunnerStore
    from trading.runtime.portfolio_stats import format_correlation, holdings_correlation

    try:
        store = RunnerStore(settings.state_dir / "runner.db")
        snap = store.latest_snapshot()
    except Exception as e:
        return f"could not read snapshot: `{e}`"
    if snap is None or not snap.positions:
        return "_portfolio is flat — nothing to correlate._"
    syms = sorted({p.instrument.symbol for p in snap.positions.values()})
    if len(syms) < 2:
        return f"_only one holding (`{syms[0]}`) — correlation needs at least two._"
    corr = holdings_correlation(syms, settings.data_dir)
    if corr is None:
        return "_not enough cached price history for these names — run a data fetch first._"
    return format_correlation(corr)


def _desk_store() -> DeskChangeStore:
    """The only object the bot uses to change watchlists or lessons."""
    from trading.bot.desk import DeskChangeStore

    path = Path(getattr(settings, "watchlist_path", PROJECT_ROOT / "config" / "watchlist.yaml"))
    return DeskChangeStore(settings.state_dir, path)


def _desk_reply(result: ChangeResult) -> str:
    """Wrap a staged change in a proposal-bound inline keyboard."""
    if result.proposal is None:
        return result.message
    from trading.bot import keyboards
    from trading.bot.desk import describe_proposal

    # Operator text is arbitrary, so proposal messages bypass Telegram's
    # fragile legacy Markdown parser.  The buttons survive that plain send.
    return ButtonReply(
        describe_proposal(result.proposal),
        keyboards.desk_change_keyboard(result.proposal.id),
        plain=True,
    )


def _cmd_watchlist(args: list[str]) -> str:
    """Show or stage a watchlist addition/removal.

    This does not touch current holdings, target weights, or broker state. On
    a conviction desk it does decide which companies are looked at first.
    """
    try:
        store = _desk_store()
        if not args:
            symbols = store.watchlist.items()
            if not symbols:
                return PlainReply("Operator watchlist is empty. Use /watchlist add NVDA.")
            return PlainReply(
                "Your watchlist. The agents look here first; nothing is bought without your "
                "approval:\n"
                + "\n".join(f"{i}. {symbol}" for i, symbol in enumerate(symbols, start=1))
            )
        action = args[0].lower()
        if action in {"add", "remove", "drop"}:
            symbols = [token for arg in args[1:] for token in arg.replace(",", " ").split()]
            if not symbols:
                return f"usage: `/watchlist {action} SYMBOL [SYMBOL ...]`"
            if action == "add":
                result = (
                    store.propose_watchlist_add(symbols[0])
                    if len(symbols) == 1
                    else store.propose_watchlist_add_many(symbols)
                )
            else:
                result = (
                    store.propose_watchlist_remove(symbols[0])
                    if len(symbols) == 1
                    else store.propose_watchlist_remove_many(symbols)
                )
            return _desk_reply(result)
        if action == "undo" and len(args) == 1:
            return _desk_reply(store.propose_undo_last_watchlist_change())
        return (
            "usage: `/watchlist` · `/watchlist add SYMBOL [SYMBOL ...]` · "
            "`/watchlist remove SYMBOL [SYMBOL ...]` · `/watchlist undo`"
        )
    except Exception as e:
        return f"could not read the operator watchlist: `{e}`"


def _cmd_lesson_detail(lesson_id: str) -> str:
    """Show one canonical lesson rather than asking an LLM to paraphrase it."""
    from trading.memory.store import MemoryStore, is_operator_lesson_tags

    mem = MemoryStore(settings.state_dir / "memory")
    try:
        row = next((r for r in mem.lessons() if r["id"] == lesson_id), None)
        if row is None:
            return f"No lesson `{lesson_id}`. Use /lessons to list the book."
        author = "operator" if is_operator_lesson_tags(row["tags"]) else "historian"
        lines = [
            f"Lesson {row['id']} — {row['status']} ({author})",
            str(row["statement"]),
            f"Evidence: {row['support']} support / {row['contradict']} contradict",
        ]
        evidence = mem.lesson_evidence(lesson_id, limit=6)
        if evidence:
            lines.append("Recent evidence:")
            lines.extend(
                f"- {e['id']} {e['relation']} ({e['kind']}): {e['reason']}".rstrip(": ")
                for e in evidence
            )
        if author == "operator" and row["status"] != "retired":
            lines.append(
                f"Edit: /lesson edit {lesson_id} <replacement> · archive: /lesson archive {lesson_id}"
            )
        elif row["status"] == "retired":
            lines.append(
                f"Restore: /lesson restore {lesson_id} <why this belongs back under review>"
            )
        elif row["status"] == "challenged":
            lines.append(
                f"If the Learning Curator has recommended archival: /lesson archive {lesson_id}"
            )
        return PlainReply("\n".join(lines))
    except Exception as e:
        return f"could not read lesson `{lesson_id}`: `{e}`"
    finally:
        mem.close()


def _cmd_lesson(args: list[str]) -> str:
    """Stage lesson management changes; direct writes are forbidden."""
    if not args:
        return (
            "usage: `/lesson <what the desk should remember>`\n"
            "`/lesson show ID` · `/lesson edit ID <replacement>` · `/lesson archive ID` · "
            "`/lesson restore ID <reason>`"
        )
    action = args[0].lower()
    if action in {"show", "view"}:
        return (
            _cmd_lesson_detail(args[1]) if len(args) == 2 else "usage: `/lesson show <lesson-id>`"
        )
    try:
        store = _desk_store()
        if action in {"edit", "replace"}:
            if len(args) < 3:
                return "usage: `/lesson edit <lesson-id> <replacement>`"
            return _desk_reply(store.propose_lesson_supersede(args[1], " ".join(args[2:])))
        if action in {"archive", "retire"}:
            if len(args) != 2:
                return "usage: `/lesson archive <lesson-id>`"
            return _desk_reply(store.propose_lesson_archive(args[1]))
        if action == "restore":
            if len(args) < 3:
                return "usage: `/lesson restore <lesson-id> <why it belongs back under review>`"
            return _desk_reply(store.propose_lesson_restore(args[1], " ".join(args[2:])))
        return _desk_reply(store.propose_lesson_create(" ".join(args)))
    except Exception as e:
        return f"could not stage the lesson change: `{e}`"


def _cmd_lessons(args: list[str]) -> str:
    """Review lesson memory, or stage a status change for approval."""
    from trading.core.text import clip
    from trading.memory.store import MemoryStore, is_operator_lesson_tags

    if args and args[0].lower() in ("harden", "soften"):
        if len(args) != 2:
            return f"usage: `/lessons {args[0].lower()} <lesson-id>`"
        want = "established" if args[0].lower() == "harden" else "candidate"
        try:
            return _desk_reply(_desk_store().propose_lesson_status(args[1], want))
        except Exception as e:
            return f"could not stage lesson status change: `{e}`"

    mem = MemoryStore(settings.state_dir / "memory")
    try:
        est = mem.lessons(status="established")
        cand = mem.lessons(status="candidate")
        challenged = mem.lessons(status="challenged")
        archived = mem.lessons(status="retired")
        if not est and not cand and not challenged and not archived:
            return PlainReply("No lessons yet. Use /lesson <statement> to propose the first one.")

        def _rows(rows: list[Any], limit: int) -> list[str]:
            out = []
            for r in rows[:limit]:
                who = "operator" if is_operator_lesson_tags(r["tags"]) else "historian"
                score = (
                    f" ({r['support']}/{r['contradict']})"
                    if r["support"] or r["contradict"]
                    else ""
                )
                out.append(f"- {r['id']} [{r['status']}; {who}{score}] {clip(r['statement'], 220)}")
            return out

        lines = ["Lessons — use /lesson show ID for full text"]
        if est:
            lines.append(f"\nEstablished ({len(est)}):")
            lines.extend(_rows(est, 8))
        if cand:
            lines.append(f"\nCandidates ({len(cand)}):")
            lines.extend(_rows(cand, 8))
        if challenged:
            lines.append(f"\nChallenged ({len(challenged)}):")
            lines.extend(_rows(challenged, 8))
        if archived:
            lines.append(f"\nArchived ({len(archived)}):")
            lines.extend(_rows(archived, 5))
        lines.append(
            "\n/lesson <text> proposes an addition · /lessons harden|soften ID proposes a status change · "
            "/lesson restore ID <reason> stages a reversible archive restore"
        )
        return PlainReply("\n".join(lines))
    except Exception as e:
        return f"could not open memory: `{e}`"
    finally:
        mem.close()


def _cmd_memory() -> str:
    """``/memory`` — permanent-memory vitals: counts, calibration, trust."""
    from trading.core.text import clip
    from trading.memory.store import default_store

    try:
        mem = default_store()
        s = mem.stats()
    except Exception as e:
        return f"could not open memory: `{e}`"
    lines = [
        "\U0001f9e0 *Permanent memory*",
        f"  journal `{s['journal']}` | episodes `{s['episodes']}` | "
        f"lessons `{s['lessons']}` | dossiers `{s['dossiers']}`",
        f"  predictions `{s['predictions']}` | sources tracked `{s['sources']}`",
    ]
    from trading.agents.committee import active_agents
    from trading.memory.scorecard import agent_scorecard, format_scorecard

    try:
        card = agent_scorecard(mem, settings.data_dir)
    except Exception as e:
        logger.exception("agent scorecard failed")
        card = {"ok": False, "reason": f"{type(e).__name__}", "agents": []}
    lines += ["", *format_scorecard(card, active=active_agents())]
    trust = mem.trust_table(min_graded=2)
    if trust:
        lines.append("")
        lines.append("*Source trust* (top by evidence):")
        for r in trust[:6]:
            lines.append(f"  `{r['source']:<16}` {r['trust']:.2f} ({r['graded']} graded)")
    est = mem.lessons(status="established")
    if est:
        lines.append("")
        top = str(est[0]["statement"])
        lines.append(f"*Top lesson* `{est[0]['id']}`: {clip(top, 220)}")
        if len(top) > 220:
            lines.append(f"_Full text: `/lesson show {est[0]['id']}`_")
    return "\n".join(lines)


# Below this many graded names on a side, a spread is an anecdote and
# gets shown with a warning rather than as a result.
_EDGE_MIN_N = 20
_EDGE_USAGE = "usage: `/edge [why] [5|21|63|126|252]` — the forward window in days"


def _cmd_edge(args: list[str]) -> str:
    """``/edge [5|21|63]`` — did our picks beat the names we passed on?
    ``/edge why [5|21|63]`` — where that answer comes from.

    The one report the desk had no way to produce before the shadow
    ledger existed. Everything is quoted net of SPY over the identical
    window, because absolute forward returns on a list of passed names
    look wonderful in any rising market.
    """
    from trading.memory.store import default_store

    args = list(args)
    want_why = bool(args) and args[0].lower() in ("why", "detail", "breakdown")
    if want_why:
        args = args[1:]

    leg = 21
    if args:
        try:
            leg = int(args[0])
        except ValueError:
            return _EDGE_USAGE
    if leg not in (5, 21, 63, 126, 252):
        return _EDGE_USAGE

    if want_why:
        return _cmd_edge_why(leg)

    try:
        mem = default_store()
        report = mem.edge_report(leg_days=leg)
    except Exception as e:
        return f"could not read the shadow ledger: `{e}`"

    if not report:
        return (
            f"📊 *Selection edge, {leg}d* — nothing graded yet.\n"
            f"_The ledger records every ranked candidate each cycle and needs "
            f"{leg} days to mature. Check back._"
        )

    lines = [f"📊 *Selection edge, {leg}d forward, net of SPY*", ""]
    thin = False
    for r in report:
        taken, passed, spread = r.get("taken_excess"), r.get("passed_excess"), r.get("spread")
        # Distinct names, not rows. The ladder re-ranks the same universe
        # daily, so rows pile up while the real sample barely grows — and
        # each row's forward window overlaps its neighbour's almost
        # entirely. Quoting rows would make forty observations read as
        # twelve hundred.
        s_t, s_p = r.get("n_taken_symbols", 0), r.get("n_passed_symbols", 0)
        head = f"*{r['origin']}*  picks {s_t} names · passes {s_p} names"
        if spread is None:
            lines.append(f"{head}\n  _no counterfactual on this origin yet_")
            continue
        mark = "✅" if spread > 0 else "❌"
        if min(s_t, s_p) < _EDGE_MIN_N:
            mark, thin = "⚠️", True
        lines.append(
            f"{head}\n  picks {taken:+.2%} · passes {passed:+.2%} · spread {spread:+.2%} {mark}"
        )
    lines.append("")
    if thin:
        lines.append("⚠️ _= fewer than 20 distinct names on a side. Not yet a result._")
    obs = sum(r.get("n_taken", 0) + r.get("n_passed", 0) for r in report)
    names = sum(r.get("n_taken_symbols", 0) + r.get("n_passed_symbols", 0) for r in report)
    if obs > names:
        lines.append(
            f"_Counts are distinct names. {obs} observations underlie them — "
            "the same names are re-ranked daily, so rows overstate the sample._"
        )
    lines.append(
        "_Positive spread means the ranking step added something. "
        "Negative means the names we rejected did better._"
    )
    lines.append("_`/edge why` for the breakdown._")
    return "\n".join(lines)


def _cmd_edge_why(leg: int) -> str:
    """``/edge why`` — the three slices behind the headline number.

    All three are SQL over columns recorded at decision time. Nothing
    here asks a model to explain a result: a fluent invented cause is
    worse than an admitted gap, because it gets remembered and repeated.
    """
    from trading.memory.store import default_store

    try:
        mem = default_store()
        by_rank = mem.edge_by_rank(leg_days=leg)
        by_vol = mem.edge_by_condition("vol_bucket", leg_days=leg)
        by_entry = mem.edge_by_entry(leg_days=leg)
    except Exception as e:
        return f"could not read the shadow ledger: `{e}`"

    if not (by_rank or by_vol or by_entry):
        return (
            f"📊 *Why, {leg}d* — nothing graded yet.\n"
            f"_Needs {leg} days of matured rows. `/edge` for the headline._"
        )

    # Distinct names throughout — see the note in _cmd_edge on why row
    # counts flatter the sample here.
    def thin(n_symbols: int) -> str:
        return " ⚠️" if n_symbols < _EDGE_MIN_N else ""

    lines = [f"🔍 *Why — {leg}d forward, net of SPY*", ""]

    if by_rank:
        lines.append("*1. Does the score rank anything?*")
        for r in by_rank:
            s = r.get("n_symbols", 0)
            lines.append(f"  rank `{r['rank_bucket']:<6}` {r['excess']:+.2%}  {s} names{thin(s)}")
        spread = _rank_discrimination(by_rank)
        if spread is not None:
            verdict = (
                "top of the ladder beats the bottom — the score works, the cut may be misplaced"
                if spread > 0.005
                else "flat across the ladder — the score is not discriminating"
            )
            lines.append(f"  _{verdict}_")
        lines.append("")

    if by_vol:
        lines.append("*2. When does the edge exist?*")
        for r in by_vol:
            sp = r.get("spread")
            s_t, s_p = r.get("n_taken_symbols", 0), r.get("n_passed_symbols", 0)
            if sp is None:
                lines.append(f"  `{r['condition']:<9}` no counterfactual yet")
                continue
            lines.append(
                f"  `{r['condition']:<9}` spread {sp:+.2%}  {s_t}/{s_p} names{thin(min(s_t, s_p))}"
            )
        lines.append("")

    if by_entry:
        lines.append("*3. Does buying near the highs work?*")
        for r in by_entry:
            s = r.get("n_symbols", 0)
            lines.append(f"  `{r['entry_bucket']:<9}` {r['excess']:+.2%}  {s} names{thin(s)}")
        lines.append("")

    lines.append("⚠️ _= fewer than 20 distinct names. Read it as a hint, not a result._")
    return "\n".join(lines)


def _rank_discrimination(by_rank: list[dict[str, Any]]) -> float | None:
    """Best bucket minus worst, or None when there isn't enough to compare.

    The single number that says whether the ranking is doing any work.
    """
    vals = [r["excess"] for r in by_rank if r.get("excess") is not None and r["n"] > 0]
    return (max(vals) - min(vals)) if len(vals) >= 2 else None


def _cmd_detail() -> str:
    """``/detail`` — full transcript of the latest committee debate."""
    import json as _json

    from trading.agents.committee import format_digest

    path = settings.state_dir / "last_committee.json"
    if not path.exists():
        return (
            "_no committee run recorded yet — it convenes Mon & Fri ~1pm ET "
            "plus a late-day de-risk check; or run /committee now._"
        )
    try:
        digest = _json.loads(path.read_text())
    except Exception as e:
        return f"could not read last committee run: `{e}`"
    # Long transcripts are split into multiple messages by the send loop.
    return format_digest(digest)


def _cmd_committee() -> str:
    """``/committee`` — convene the agent committee now (fresh debate)."""
    flag = settings.state_dir / "committee_now.flag"
    try:
        flag.write_text(datetime.now(tz=timezone.utc).isoformat())
    except Exception as e:
        return f"could not request committee: `{e}`"
    return (
        "\U0001f3db Committee convening — fresh debate underway.\n"
        "_Summary lands here in ~2 minutes; `/detail` for the full transcript._"
    )


def _cmd_news(args: list[str]) -> str:
    """``/news``: what was found in two days; ``/news now`` scans again. Free."""
    from trading.runtime.holdings_news import FLAG_FILENAME, format_recent

    if args and args[0].lower() == "now":
        (settings.state_dir / FLAG_FILENAME).write_text(datetime.now(tz=timezone.utc).isoformat())
        return "📰 Reading the feeds for your holdings. The message lands here in a minute."
    return format_recent(settings.state_dir)


def _cmd_risk() -> str:
    """``/risk``: which market this is, what the desk does in it, and why."""
    from trading.agents.conviction import load_board
    from trading.agents.market_plan import format_plan
    from trading.runtime import event_odds, market_signal

    reading = market_signal.load(settings.state_dir)
    lines = format_plan(reading)
    board = load_board(settings.state_dir) or {}
    stocks = [
        f"{r['symbol']} {r['off_52w_high']:.0%}" + (" ready" if r.get("setup") else "")
        for r in board.get("watchlist_status") or []
    ]
    if stocks:
        lines += ["", f"*Your stocks, below their high:* {', '.join(stocks)}"]
    lines += ["", *market_signal.format_state(reading)]
    return "\n".join([*lines, "", *event_odds.format_state(settings.state_dir)])


def _cmd_rule() -> str:
    """``/rule``: what became of the companies the rule picked and skipped."""
    from trading.memory.store import default_store
    from trading.runtime.rule_record import format_report

    return format_report(default_store())


def _cmd_board() -> str:
    """``/board``: today's conviction board, from disk."""
    from trading.agents.conviction import load_board
    from trading.runtime.conviction_scan import format_board

    return format_board(load_board(settings.state_dir))


def _cmd_check(args: list[str]) -> str:
    """``/check SYM``: ask the runner for a company check (two Claude calls)."""
    symbol = args[0].strip().lstrip("$").upper() if args else ""
    if not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,9}", symbol):
        return registry.usage_for("/check")
    (settings.state_dir / f"company_check_{symbol}.flag").write_text(
        datetime.now(tz=timezone.utc).isoformat()
    )
    return (
        f"🔎 Checking `{symbol}`: is it best in class, who are its partners, which deals are "
        "real, and why is it cheap. Two Claude calls, a few minutes."
    )


def _cmd_events(args: list[str]) -> str:
    """``/events`` — recent macro/geopolitical alerts; ``/events now`` scans."""
    if args and args[0].lower() == "now":
        try:
            (settings.state_dir / "event_watch_now.flag").write_text(
                datetime.now(tz=timezone.utc).isoformat()
            )
        except Exception as e:
            return f"could not request a scan: `{e}`"
        return "🌍 Scanning macro & geopolitical news now — result in ~1 minute."
    from trading.runtime.event_watch import format_recent

    detail = bool(args) and args[0].lower() in ("detail", "details", "more")
    return format_recent(settings.state_dir, detail=detail)


def _cmd_pm(args: list[str]) -> str:
    """``/pm`` — the PM's current targets; ``/pm run`` decides again (no order)."""
    import json as _json

    if args and args[0].lower() == "shadow":
        from trading.reporting.pm_shadow import _format_shadow_status

        try:
            report = _json.loads(
                (settings.state_dir / "agent_pm" / "shadow_status.json").read_text()
            )
        except (OSError, ValueError):
            return "No PM shadow grading status yet. It is recorded by the next PM run or the offline grader."
        return _format_shadow_status(report)

    if args and args[0].lower() == "accept":
        from trading.agents.pm_audit import _accept_review

        if len(args) < 3:
            return "Use /pm accept <exact decision ID from /pm review> <review reason>. This acknowledges reasoning, not orders."
        return _accept_review(settings.state_dir, args[1], " ".join(args[2:]))

    if args and args[0].lower() == "review":
        from trading.agents.pm_reasoning import _format_candidate_review

        try:
            last = _json.loads((settings.state_dir / "agent_pm" / "last_run.json").read_text())
        except (OSError, ValueError):
            return "No saved PM decision to review."
        return _format_candidate_review(last)

    if args and args[0].lower() == "run":
        flag = settings.state_dir / "agent_pm_now.flag"
        try:
            flag.write_text(datetime.now(tz=timezone.utc).isoformat())
        except Exception as e:
            return f"could not request PM run: `{e}`"
        return (
            "🧠 Agent PM deciding — its targets land here in a few minutes.\n"
            "_No order is sent. The next cycle (or `/cycle`) turns them into a basket "
            "for your approval._"
        )

    from trading.agents.pm import (
        _marks_age_note,
        format_account_translation,
        format_target_book,
        performance,
    )
    from trading.core.text import clip as _clip

    pm_dir = settings.state_dir / "agent_pm"
    try:
        book = _json.loads((pm_dir / "portfolio.json").read_text())
    except Exception:
        return "_no Agent PM book yet — it decides before each cycle, or `/pm run` to decide now._"
    perf = performance(settings.state_dir)
    # No paper equity figure. The sim book is seeded at $1m and the
    # account holds CHF 84k; the two landed in the same chat and every
    # number on this card read as a position size somebody could act on.
    # The percentage return is still meaningful — it is the PM's own
    # scorecard — so that stays, in the unit it is actually measured in.
    from trading.agents.pm_signal import load_pm_signal

    sleeve = float(getattr(settings, "agent_pm_sleeve_pct", 0.0) or 0.0)
    decision = load_pm_signal(settings.state_dir, sleeve_pct=sleeve)
    if decision.ok:
        lines = [
            "🧠 *Agent PM — target allocation* (fresh decision; subject to cycle checks and /approve)"
        ]
    else:
        lines = [
            "🧠 *Agent PM — historical portfolio; execution unavailable*",
            f"Latest decision is unavailable: {decision.reason}",
            "The weights below describe the retained simulation, not executable targets.",
        ]
    since = float(perf.get("return_pct", 0.0) or 0.0)
    if "spy_return_pct" in perf:
        alpha = since - perf["spy_return_pct"]
        lines.append(
            f"{since:+.2f}% since inception · SPY {perf['spy_return_pct']:+.2f}% same window "
            f"(alpha {alpha:+.2f}pp) · max DD {perf['max_drawdown_pct']:.1f}%"
        )
    else:
        lines.append(f"{since:+.2f}% since inception")
    lines.append("_frictionless: no fills, fees, slippage or dividends_")

    weights = (
        {
            key.split(":")[-1]: weight / sleeve
            for key, weight in decision.signal.target_weights.items()
        }
        if decision.ok and decision.signal is not None
        else _pm_target_weights(book)
    )
    lines.append("")
    label = "Target weights" if decision.ok else "Historical weights"
    age_note = (
        f" · decision {decision.age_hours:.1f}h old"
        if decision.ok and decision.age_hours is not None
        else _marks_age_note(book)
    )
    lines.append(f"*{label}*{age_note}")
    lines.extend(format_target_book(weights))

    eq, ccy, is_desk = _live_equity_for_pm()
    translation = format_account_translation(
        weights,
        equity=eq,
        currency=ccy,
        sleeve_pct=float(getattr(settings, "agent_pm_sleeve_pct", 0.0) or 0.0),
        desk=is_desk,
    )
    if translation and decision.ok:
        lines.append("")
        lines.extend(translation)

    try:
        last = _json.loads((pm_dir / "last_run.json").read_text())
        from trading.agents.pm_reasoning import _format_reasoning_details

        lines.append("")
        if last.get("rationale"):
            lines.append(f"_Last rationale: {_clip(last['rationale'], 400)}_")
        lines.extend(_format_reasoning_details(last))
    except Exception:
        pass
    lines += [
        "",
        "_Weights only. `/cycle` is what turns them into CHF sizes — sleeve, dollar cap, "
        "FX, risk limits and your holds all apply there; while halted it produces a "
        "non-executable review._",
    ]
    return "\n".join(lines)


def _pm_target_weights(book: dict[str, Any]) -> dict[str, float]:
    """The sim book's holdings expressed as weights.

    The book still stores share counts and marks — that is how it scores
    itself — but those are units of a $1m paper portfolio and must not
    reach the operator. Converting here keeps the storage honest and the
    display honest, without migrating any state.
    """
    holdings = book.get("holdings") or {}
    marks = book.get("marks") or {}
    values = {
        symbol: float(qty) * float(marks[symbol])
        for symbol, qty in holdings.items()
        if symbol in marks
    }
    equity = float(book.get("cash", 0.0) or 0.0) + sum(values.values())
    if equity <= 0:
        return {}
    return {symbol: value / equity for symbol, value in values.items() if value > 0}


def _live_equity_for_pm() -> tuple[float, str, bool]:
    """Desk equity (pinned holdings removed) and currency, or ``(0.0, "", False)``.

    The third value says whether the pinned holdings could be taken out;
    if not, whole-account equity is returned and labelled as such.

    Returning zero rather than a guess matters: ``format_account_translation``
    prints nothing without it, and a translation nobody can compute is
    exactly the kind of confident-looking number this card was cleaned up
    to remove.
    """
    snap = _latest_account_snapshot()
    if snap is None:
        return 0.0, "", False
    from trading.runner.managed_account import desk_equity

    desk = desk_equity(snap, settings.state_dir)
    return (
        desk if desk is not None else float(getattr(snap, "equity", 0.0) or 0.0),
        str(getattr(snap, "base_currency", "") or ""),
        desk is not None,
    )


def _halt_state() -> tuple[bool, str]:
    """(halted, reason) from halt.json; (False, "") when absent/unreadable."""
    halt_path = settings.state_dir / "halt.json"
    if not halt_path.exists():
        return False, ""
    try:
        payload = json.loads(halt_path.read_text())
        return bool(payload.get("halted", False)), str(payload.get("reason", ""))
    except Exception:
        return False, ""


def _execution_halt_state() -> tuple[bool, str]:
    """Read the execution state fail-closed for a new `/cycle` request.

    The ordinary status helper is intentionally forgiving for display.  A
    malformed state file must not receive an execution-shaped acknowledgement,
    however: the runner will fail closed, so the bot requests a review too.
    """
    halt_path = settings.state_dir / "halt.json"
    if not halt_path.exists():
        return False, ""
    try:
        payload = json.loads(halt_path.read_text())
        return bool(payload.get("halted", False)), str(payload.get("reason", ""))
    except Exception:
        return True, "halt state unreadable — review only until repaired"


def _latest_account_snapshot():
    """The runner's newest broker snapshot, or None if unavailable."""
    try:
        from trading.runner.state import RunnerStore

        return RunnerStore(settings.state_dir / "runner.db").latest_snapshot()
    except Exception:
        logger.bind(component="bot").exception("could not read the latest account snapshot")
        return None


def _cmd_baseline(args: list[str]) -> str:
    """``/baseline`` — show the kill-switch reference points.

    ``/baseline reset`` re-stamps them to the account as it stands now.

    This exists because ``equity_high_watermark`` only ratchets upward.
    With a tight ``MAX_DRAWDOWN_PCT`` that turns the drawdown switch into
    a one-way trapdoor: below the threshold, every check halts, ``/resume``
    re-halts within the minute, and the documented escape — a new equity
    high — is unreachable while the book may only be reduced. Accepting a
    drawdown has to be something an operator can *say*, once, on purpose.
    """
    from trading.risk.halt_file import (
        BaselineResetError,
        read_halt_state,
        reset_equity_baseline,
    )

    state = read_halt_state(settings.state_dir)
    snap = _latest_account_snapshot()
    equity = float(getattr(snap, "equity", 0.0) or 0.0) if snap is not None else 0.0
    ccy = str(getattr(snap, "base_currency", "") or "").upper() if snap is not None else ""

    # Since 2026-08-22 the baselines may describe the DESK's book rather
    # than the whole account: `/hold` takes a position out of the equity
    # the kill switches measure. The stored snapshot is still the whole
    # account, so comparing the two directly would report a spectacular
    # gain on an account that did not move. Rebuild the same view the
    # risk manager sees before quoting any percentage.
    desk_equity = equity
    desk_snapshot = snap
    pinned: list[str] = []
    if snap is not None:
        try:
            from trading.runner.holds import load_holds
            from trading.runner.managed_account import managed_view

            view = managed_view(
                snap,
                load_holds(settings.state_dir, strict=True),
                fx_rates=getattr(snap, "fx_rates", None) or {},
            )
            desk_snapshot = view.account
            if view.changed:
                desk_equity = float(view.account.equity)
                pinned = sorted(view.excluded)
        except Exception as exc:
            logger.bind(component="bot").warning(f"baseline valuation refused: {exc}")
            return (
                "❌ baseline valuation unavailable; nothing was reset. "
                "Check pinned holdings and their FX rates before retrying."
            )

    def _describe() -> list[str]:
        scope = str(getattr(state, "baseline_scope", "") or "account")
        lines = [
            "📐 *Kill-switch baselines*",
            (
                "measuring: _the desk's book — pinned positions excluded_"
                if scope == "managed"
                else "measuring: _the whole account_"
            ),
            f"high-water mark: `{state.equity_high_watermark:,.2f}`",
            f"daily open: `{state.daily_equity_open:,.2f}`",
        ]
        if state.daily_baseline_session:
            lines.append(
                f"daily open captured: `{state.daily_baseline_session}` "
                f"({state.daily_baseline_source}, {state.daily_baseline_currency})"
            )
        else:
            lines.append("daily open captured: _no verified NYSE-open capture yet_")
        if equity > 0:
            if pinned:
                lines.append(f"account equity: `{equity:,.2f} {ccy}`")
                lines.append(
                    f"desk equity: `{desk_equity:,.2f} {ccy}` _(excl. {', '.join(pinned)})_"
                )
            else:
                lines.append(f"live equity: `{equity:,.2f} {ccy}`")
            # Every percentage below is against desk_equity, which equals
            # `equity` whenever nothing is pinned.
            same_book = (
                desk_snapshot is not None
                and (state.baseline_scope or "account") == desk_snapshot.scope
                and (
                    state.baseline_book_identity == desk_snapshot.risk_book_identity
                    or (state.baseline_book_identity is None and desk_snapshot.scope == "account")
                )
            )
            if not same_book:
                lines.append("⚠️ Baseline book identity is unknown or changed; returns unavailable.")
            if same_book and state.equity_high_watermark > 0:
                dd = (desk_equity - state.equity_high_watermark) / state.equity_high_watermark
                lines.append(f"drawdown vs peak: `{dd:+.2%}`")
            if same_book and state.daily_equity_open > 0:
                day = (desk_equity - state.daily_equity_open) / state.daily_equity_open
                lines.append(f"day P&L vs stored open: `{day:+.2%}`")
        else:
            lines.append("live equity: _no recent snapshot_")
        return lines

    if not args:
        return "\n".join(
            [
                *_describe(),
                "",
                "_`/baseline reset` re-stamps both to live equity. It does NOT clear a "
                "halt — you still `/resume` afterwards._",
            ]
        )

    if args[0].lower() != "reset":
        return registry.usage_for("/baseline") + " — show or re-stamp the kill-switch baselines"

    if snap is None or equity <= 0 or not ccy:
        return (
            "❌ no usable account snapshot, so nothing was reset.\n"
            "_The runner writes one every 60s; check `/health` and the gateway first._"
        )

    # A reset may repair changed book identity; it is not proof of a loss.
    reason = " ".join(args[1:]).strip() or "operator requested baseline reset"
    try:
        before, after = reset_equity_baseline(
            settings.state_dir,
            # The DESK's equity, not the account's. `desk_equity` equals
            # `equity` whenever nothing is pinned, and on 2026-09-14 passing
            # `equity` here stamped the whole account (83,773) as the daily
            # open of a book worth 45,578 — a permanent -45.6% against a
            # -0.6% limit, and a lockout this very command exists to end.
            equity=desk_equity,
            currency=ccy,
            observed_at=snap.ts,
            reason=reason,
            actor="telegram",
            scope=desk_snapshot.scope if desk_snapshot is not None else "account",
            snapshot=desk_snapshot,
        )
    except BaselineResetError as e:
        return f"❌ baseline reset refused — {e}"
    except Exception as e:
        logger.bind(component="bot").exception("baseline reset failed")
        return f"❌ baseline reset failed: `{type(e).__name__}: {e}`"

    lines = [
        "📐 *BASELINE RESET*",
        f"reason: `{reason}`",
        f"high-water mark: `{before.equity_high_watermark:,.2f}` → `{desk_equity:,.2f} {ccy}`",
        f"daily open: `{before.daily_equity_open:,.2f}` → `{desk_equity:,.2f} {ccy}`",
        "",
        "Recorded in `state/baseline_resets.jsonl`.",
    ]
    if after.halted:
        lines.append(
            f"⚠️ *still halted* (`{after.reason}`) — this only moves the reference "
            "points. `/resume` to trade again; the next `/cycle` is then a normal "
            "cycle with buys, not a reduce-only one."
        )
    else:
        lines.append("_Not halted. Both switches now measure from here._")
    if after.daily_baseline_session is None:
        lines.append(
            "_Note: the NYSE is closed today, so only the high-water mark could be "
            "anchored. Cycles stay reduce-only until the next session opens._"
        )
    return "\n".join(lines)


def _cmd_resume() -> str:
    """Stage a resume while halted; the operator confirms it.

    Resuming re-arms a desk that a kill switch or a human stopped for a
    reason. One word used to do it; now it shows the halt reason and
    needs `/confirm TOKEN` (or the button). Not halted → the old reply.
    """
    # Fail-closed read: an unreadable halt.json is treated as a halt by
    # the risk manager, so it must not be cleared by an unconfirmed word.
    halted, reason = _execution_halt_state()
    if not halted:
        return _resume_now()
    from trading.bot import confirmations
    from trading.bot.keyboards import command_confirm_keyboard

    staged = confirmations.stage(
        settings.state_dir,
        "resume",
        {"halt_fingerprint": _halt_fingerprint()},
        f"resume trading (halt: {reason or 'no reason recorded'})",
    )
    return ButtonReply(
        "⚠️ *Resume trading?*\n"
        f"halt reason: `{reason or 'n/a'}`\n"
        "Resuming re-arms buys on the next cycle; loss references are kept.\n"
        f"Tap Confirm or reply `/confirm {staged.token}` within 5 min.",
        command_confirm_keyboard(staged.token),
    )


def _cmd_flow(args: list[str], sign: int) -> str:
    """``/deposit`` / ``/withdraw``: state a capital flow once, by hand.

    Returns on the dashboard used to treat only >25% daily jumps as
    deposits, so a ~3% top-up read as profit (runtime/capital_flows.py).
    """
    from datetime import date as _date

    from trading.runtime.capital_flows import record_flow

    word = "deposit" if sign > 0 else "withdraw"
    usage = (
        f"usage: `/{word} AMOUNT [CCY] [YYYY-MM-DD] [note]` — e.g. `/{word} 3000 CHF 2026-08-20`"
    )
    if not args:
        return usage
    try:
        amount = float(args[0].replace(",", "").replace("'", ""))
    except ValueError:
        return f"❌ `{args[0]}` is not an amount. " + usage
    if amount <= 0:
        return "❌ give a positive amount; the command says the direction. " + usage
    rest = list(args[1:])
    snap = _latest_snapshot_or_none()
    ccy = str(getattr(snap, "base_currency", "") or "CHF").upper()
    if rest and len(rest[0]) == 3 and rest[0].isalpha():
        ccy = rest.pop(0).upper()
    day = datetime.now(tz=timezone.utc).date()
    if rest:
        try:
            day = _date.fromisoformat(rest[0])
            rest.pop(0)
        except ValueError:
            pass
    try:
        flow = record_flow(
            settings.state_dir,
            amount=sign * amount,
            currency=ccy,
            day=day,
            note=" ".join(rest),
            recorded_by="telegram",
        )
    except ValueError as e:
        return f"❌ {e}"
    return (
        f"✅ recorded {'deposit' if sign > 0 else 'withdrawal'} of "
        f"{amount:,.2f} {flow.currency} on {flow.day.isoformat()}.\n"
        "The dashboard now treats it as capital, not performance. "
        "A mistake is fixed with an opposite entry; `/flows` lists them."
    )


def _cmd_flows() -> str:
    from trading.runtime.capital_flows import load_flows

    try:
        flows = load_flows(settings.state_dir)
    except Exception as e:
        return f"❌ capital_flows.json unreadable: {e}"
    if not flows:
        return (
            "no deposits or withdrawals recorded. If you ever added or removed money, "
            "`/deposit AMOUNT CCY YYYY-MM-DD` — otherwise returns count it as profit or loss."
        )
    totals: dict[str, float] = {}
    lines = ["💶 *Capital flows*"]
    for f in flows:
        totals[f.currency] = totals.get(f.currency, 0.0) + f.amount
        lines.append(
            f"`{f.day.isoformat()}` {'+' if f.amount > 0 else '−'}{abs(f.amount):,.2f} {f.currency}"
            + (f" — {f.note}" if f.note else "")
        )
    lines.append("net: " + ", ".join(f"{v:+,.2f} {k}" for k, v in totals.items()))
    return "\n".join(lines)


def _halt_fingerprint() -> str:
    """Identity of the halt the operator was shown (content hash).

    A staged /resume confirms lifting THAT halt. If a kill switch fires a
    new halt before the tap, the confirmation must not clear it unseen.
    """
    import hashlib

    try:
        raw = (settings.state_dir / "halt.json").read_bytes()
    except OSError:
        raw = b""
    return hashlib.sha256(raw).hexdigest()[:16]


def _resume_now() -> str:
    # Report the state rather than acting on a no-op. "✅ RESUMED" when
    # nothing was halted reads as confirmation that a halt was lifted,
    # which is exactly the wrong thing to believe on a phone.
    halted, _reason = _halt_state()
    counter_path = settings.state_dir / "consecutive_errors.json"
    if not halted:
        stale = 0
        try:
            if counter_path.exists():
                stale = int(json.loads(counter_path.read_text()).get("count", 0))
        except Exception:
            pass
        if not stale:
            return "not halted — nothing to resume. `/status` for the current state."
        # A live failure counter is still worth clearing even unhalted:
        # it is what would trip the next auto-halt.

    from trading.risk.halt_file import set_halted

    # Preserves daily_equity_open / equity_high_watermark / last_day. The
    # old four-key overwrite reset both kill switches on every resume,
    # so a drawdown spanning a halt could never trip the drawdown cap.
    set_halted(settings.state_dir, halted=False)
    # A halted review contains a point-in-time account plan, never a deferred
    # order. Once execution is re-armed it must not be displayed as current;
    # the operator needs a brand-new cycle/review with fresh prices.
    try:
        (settings.state_dir / _HALTED_REVIEW_FILE).unlink(missing_ok=True)
    except Exception:
        logger.bind(component="bot").exception("could not clear stale halted review")

    # Reset the consecutive-error counter. Without this, an operator who
    # auto-halted at N failures and /resume'd would re-halt on the first
    # subsequent failure (counter still at N, next failure → N+1 ≥
    # threshold → auto-halt). The runner reloads this file at cycle
    # start so the zero takes effect on the next cycle.
    counter_was = None
    try:
        if counter_path.exists():
            existing = json.loads(counter_path.read_text())
            counter_was = int(existing.get("count", 0))
        _atomic_write_json(counter_path, {"count": 0})
    except Exception:
        logger.bind(component="bot").exception("could not reset consecutive_errors")

    logger.info("telegram resume")
    msg = "✅ *RESUMED* — halt cleared." if halted else "✅ Was not halted; state re-armed."
    if counter_was and counter_was > 0:
        msg += f"\n   Failure counter reset (was {counter_was})."
    return msg


def _cmd_status() -> str:
    halt_path = settings.state_dir / "halt.json"
    halted = False
    halt_reason = ""
    if halt_path.exists():
        try:
            payload = json.loads(halt_path.read_text())
            halted = bool(payload.get("halted", False))
            halt_reason = str(payload.get("reason", ""))
        except Exception:
            pass

    hb_age = _heartbeat_age()
    hb_line = "unknown" if hb_age is None else _human_age(hb_age)
    halt_line = f"🛑 *HALTED* — `{halt_reason}`" if halted else "🟢 running"
    env = str(getattr(settings, "trading_env", "") or "").upper()
    try:
        armed = bool(settings.is_live_armed())
    except Exception:
        armed = False
    head = f"*Desk* · {env}" + (" · armed" if env == "LIVE" and armed else "")
    lines = [head, halt_line]
    pm = float(getattr(settings, "agent_pm_sleeve_pct", 0.0) or 0.0)
    if pm > 0:
        lines.append(f"*Book* · Agent PM · {pm:.0%} of the desk")
    nxt = _next_cycle_line()
    if nxt:
        lines.append(f"*Next cycle* · {nxt} — or /cycle")
    pm_age = _pm_decision_age_h()
    if pm_age is not None:
        lines.append(f"*PM decision* · {_human_age(pm_age * 3600)}")
    lines.append(f"*Heartbeat* · {hb_line}")

    pending = _read_cycle_pending()
    if pending is not None:
        short_id = str(pending.get("id", ""))[:8]
        n = int(pending.get("n_orders", 0))
        pct = float(pending.get("deploy_pct", 0.0))
        lines.append(
            f"\n⏸ *Cycle `{short_id}` awaiting approval* — {n} orders, {pct:.0f}% of equity"
        )
        if str(pending.get("phase") or "initial") == "custom_preview":
            preview_id = str(pending.get("preview_id") or "")
            lines.append(f"Reply: `/approve confirm {preview_id}` · `/reject`")
        else:
            lines.append(
                "Reply: `/approve` · `/approve 80` · `/approve only SYM` · "
                "`/approve all except SYM` · `/approve flat` · `/reject`"
            )
    elif (review := _read_cycle_review()) is not None:
        review_id = str(review.get("id") or "")[:8]
        lines.append(
            f"\n🧪 *Review `{review_id}` is non-executable* — `/review` or `/proposal` repeats it."
        )
    elif getattr(settings, "require_cycle_approval", False):
        lines.append("*Approval* · every basket waits for your /approve")

    # The three things an operator almost always checks straight after
    # /status. All read-only.
    from trading.bot.keyboards import read_only_keyboard

    markup = read_only_keyboard("/positions", "/orders", "/health")
    text = "\n".join(lines)
    return ButtonReply(text, markup) if markup else text


def _human_age(seconds: float) -> str:
    s = max(0.0, float(seconds))
    if s < 90:
        return f"{s:.0f}s ago"
    if s < 5400:
        return f"{s / 60:.0f} min ago"
    if s < 172800:
        return f"{s / 3600:.1f} h ago"
    return f"{s / 86400:.1f} days ago"


def _next_cycle_line() -> str | None:
    """The next scheduled cycle, from the same CRON + cadence the runner uses."""
    import os as _os

    cron = _os.getenv("CRON", "")
    tz = _os.getenv("SCHEDULE_TZ", "America/New_York")
    if not cron:
        return None
    try:
        from zoneinfo import ZoneInfo

        from apscheduler.triggers.cron import CronTrigger

        from trading.runner.cadence import cadence_from, gate

        every, anchor = cadence_from(settings)
        if every == 0:
            return "only when you ask (/cycle)"
        trig = gate(
            CronTrigger.from_crontab(cron, timezone=tz), every_weeks=every, anchor=anchor, tz=tz
        )
        nxt = trig.get_next_fire_time(None, datetime.now(tz=timezone.utc))
    except Exception:
        return None
    if nxt is None:
        return None
    where = "New York" if tz == "America/New_York" else tz
    cadence = f", every {every} weeks" if every > 1 else ""
    return f"{nxt.astimezone(ZoneInfo(tz)):%a %d %b, %H:%M} {where}{cadence}"


def _pm_decision_age_h() -> float | None:
    """Hours since the Agent PM's last successful decision."""
    try:
        raw = json.loads((settings.state_dir / "agent_pm" / "last_run.json").read_text())
        if not raw.get("ok"):
            return None
        ts = datetime.fromisoformat(str(raw["ts"]))
    except Exception:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return (datetime.now(tz=timezone.utc) - ts).total_seconds() / 3600.0


def _heartbeat_age() -> float | None:
    hb_path = settings.state_dir / "heartbeat.json"
    if not hb_path.exists():
        return None
    age = datetime.now(tz=timezone.utc).timestamp() - hb_path.stat().st_mtime
    return float(age)


def _cmd_heartbeat() -> str:
    age = _heartbeat_age()
    if age is None:
        return "_no heartbeat file yet — runner hasn't completed a cycle._"
    return f"heartbeat updated `{age:.0f}s` ago"


# How old a snapshot can be before we prepend a "snapshot is stale" warning
# to /positions and /balances. The runner writes a fresh snapshot at the end
# of every successful cycle; on a normal weekly-rebalance cadence the
# snapshot will be at most a week old between scheduled cycles. We use a
# tighter threshold here (30 min) because the operator usually only checks
# /positions to verify a recent action just took effect — anything older
# than that probably means a cycle failed and the file is fossilised.
_SNAPSHOT_STALE_AFTER_MINUTES = 30


def _snapshot_age_warning(snap_ts: datetime) -> str | None:
    """Return a warning prefix when the snapshot is older than the threshold.

    Saved as a separate helper so /positions and /balances stay in sync —
    they were both lying about state in the May 2026 incident (broker was
    flat post-/flatten, snapshot still showed the over-bought basket).
    """
    now = datetime.now(tz=timezone.utc)
    ts = snap_ts if snap_ts.tzinfo else snap_ts.replace(tzinfo=timezone.utc)
    age_min = (now - ts).total_seconds() / 60.0
    if age_min < _SNAPSHOT_STALE_AFTER_MINUTES:
        return None
    if age_min < 60:
        age_s = f"{age_min:.0f} min"
    elif age_min < 60 * 48:
        age_s = f"{age_min / 60:.1f} h"
    else:
        age_s = f"{age_min / 60 / 24:.1f} d"
    return (
        f"⚠️ snapshot is {age_s} old — broker state may have changed.\n"
        "   The runner refreshes the snapshot every 60s; if this warning "
        "is firing, the trader's snapshot job is failing (broker down, "
        "halt, etc.). Check `/health` or trader logs.\n\n"
    )


def _cmd_positions() -> str:
    """``/positions`` — monospace table of holdings as of the last cycle.

    Note: this reads the *snapshot* the runner writes at end-of-cycle,
    not a live broker query (the bot has no broker connection). If the
    last cycle crashed mid-flight the data here is from the prior good
    cycle; the snapshot timestamp at the top tells you how old it is.
    A stale-snapshot warning is prepended when the snapshot is older than
    the threshold so the operator isn't misled.
    """
    try:
        from trading.runner.state import RunnerStore

        store = RunnerStore(settings.state_dir / "runner.db")
        snap = store.latest_snapshot()
    except Exception as e:
        return f"could not read positions: {e}"
    if snap is None:
        return "no snapshot yet — runner hasn't completed a cycle."

    prefix = _snapshot_age_warning(snap.ts) or ""

    ccy = getattr(snap, "base_currency", None) or "USD"
    if not snap.positions:
        return (
            prefix
            + f"📊 Portfolio (snapshot {snap.ts:%Y-%m-%d %H:%M UTC})\n"
            + f"  Equity: {ccy} {snap.equity:,.2f}    Cash: {ccy} {snap.cash:,.2f}\n"
            + "  No open positions."
        )

    rows: list[tuple[str, float, float, float, float, float]] = []
    for _key, pos in sorted(snap.positions.items()):
        mv = pos.quantity * pos.avg_price + pos.unrealized_pnl
        weight = mv / snap.equity if snap.equity > 0 else 0.0
        rows.append(
            (pos.instrument.symbol, pos.quantity, pos.avg_price, mv, weight, pos.unrealized_pnl)
        )

    header = (
        f"{'Symbol':<7} {'Qty':>10} {'Avg cost':>11} {'Mkt value':>12} {'Weight':>7} {'P&L':>11}"
    )
    sep = "-" * len(header)
    body = [
        f"{sym:<7} {qty:>10.2f} {avg:>11,.2f} {mv:>12,.0f} {w:>6.1%} {pnl:>+11,.0f}"
        for sym, qty, avg, mv, w, pnl in rows
    ]

    n = len(rows)
    long_count = sum(1 for _, qty, *_ in rows if qty > 0)
    short_count = n - long_count

    summary = (
        f"📊 Portfolio (snapshot {snap.ts:%Y-%m-%d %H:%M UTC})\n"
        f"  Equity: {ccy} {snap.equity:,.2f}    Cash: {ccy} {snap.cash:,.2f}\n"
        f"  Positions: {n} ({long_count} long, {short_count} short)"
    )
    table = "```\n" + "\n".join([header, sep, *body]) + "\n```"
    return prefix + summary + "\n" + table


def _cmd_position_inventory() -> str:
    """Return only the current real-account symbols, not prices or PM context.

    The normal ``/positions`` table is useful when reviewing sizing and P&L.
    A plain question like "what stocks do we own?" asks a different thing:
    the small, authoritative inventory.  It is deliberately assembled from
    the runner snapshot rather than delegated to the copilot, which must not
    infer current holdings from a historical PM decision or partial evidence.
    """
    try:
        from trading.runner.state import RunnerStore

        snap = RunnerStore(settings.state_dir / "runner.db").latest_snapshot()
    except Exception as e:
        return f"could not read live positions: {e}"
    if snap is None:
        return "No live-strategy snapshot yet — the runner has not recorded positions."

    prefix = _snapshot_age_warning(snap.ts) or ""
    symbols = sorted(
        {
            position.instrument.symbol.upper()
            for position in snap.positions.values()
            if abs(float(position.quantity)) > 0
        }
    )
    stamp = snap.ts.strftime("%Y-%m-%d %H:%M UTC")
    if not symbols:
        return prefix + f"📊 *Live strategy positions* (snapshot {stamp})\nNo open positions."
    names = ", ".join(f"`{symbol}`" for symbol in symbols)
    return prefix + f"📊 *Live strategy positions* (snapshot {stamp})\n{len(symbols)} open: {names}"


# ---------------------------------------------------------------------------
# Mode change — preview / confirm / cancel
# ---------------------------------------------------------------------------


def _mode_paths() -> tuple[Path, Path, Path]:
    """(mode.json, pending_mode.json, trigger_now flag) — atomic single source."""
    sd = settings.state_dir
    return sd / "mode.json", sd / "pending_mode.json", sd / "trigger_now.flag"


def _cmd_mode(args: list[str]) -> str:
    """Preview a mode change. Operator must /confirm to apply."""
    from trading.runtime.mode import (
        Mode,
        PendingModeChange,
        read_mode,
        write_pending,
    )

    if not args:
        # No arg → just show current mode
        cur = read_mode(_mode_paths()[0])
        return (
            f"*Current mode:* `{cur.mode.value}`\n"
            f"set by `{cur.set_by}` at `{cur.set_at or 'default'}`\n"
            f"reason: _{cur.reason or 'n/a'}_\n\n"
            "Send `/mode bull|neutral|defense|bear|flatten` to preview a change."
        )

    try:
        target = Mode.parse(args[0])
    except ValueError as e:
        return f"❌ {e}"

    cur = read_mode(_mode_paths()[0])
    if cur.mode == target:
        return f"already in `{target.value}` mode — nothing to do."

    # Best-effort impact preview from the latest snapshot.
    preview_lines = _build_mode_preview(cur.mode, target)

    # Stage the change. /confirm reads it back.
    pending = PendingModeChange(
        new_mode=target,
        requested_at=datetime.now(tz=timezone.utc).isoformat(),
        requested_by="telegram",
        reason=" ".join(args[1:]) if len(args) > 1 else "",
    )
    _, pending_path, _ = _mode_paths()
    write_pending(pending_path, pending)

    from trading.bot.keyboards import mode_keyboard

    return ButtonReply(
        f"📋 *Mode change preview — `{target.value.upper()}`*\n"
        f"current: `{cur.mode.value}` → proposed: `{target.value}`\n\n"
        f"{preview_lines}\n\n"
        "Tap to decide, or reply /confirm · /cancel within 10 min.",
        mode_keyboard(target.value),
    )


def _cmd_confirm(args: list[str] | None = None) -> str:
    """Confirm a staged command (``/confirm TOKEN``) or a staged mode change.

    A token always means the command slot. Without one: the only thing
    staged is confirmed; if a command AND a mode change are both waiting,
    the operator must say which rather than have the bot guess.
    """
    from trading.bot import confirmations

    args = args or []
    if args:
        return _confirm_staged_command(args[0])
    # A bare /confirm means the mode preview, never a staged order: those
    # must be confirmed by token or by their own button, so /confirm typed
    # for one thing can never execute another.
    from trading.runtime.mode import read_pending as _read_mode_pending

    staged_cmd = confirmations.peek(settings.state_dir)
    if staged_cmd is not None and _read_mode_pending(_mode_paths()[1]) is None:
        return (
            f"`{staged_cmd.summary}` needs its token: reply `/confirm {staged_cmd.token}` "
            "or tap its Confirm button."
        )
    return _confirm_mode_change()


def _confirm_staged_command(token: str) -> str:
    from trading.bot import confirmations

    result = confirmations.take(settings.state_dir, token)
    if isinstance(result, str):
        return result
    if result.kind == "resume":
        if result.payload.get("halt_fingerprint") != _halt_fingerprint():
            return (
                "⚠️ the halt changed after that /resume was staged — nothing was "
                "resumed. Check `/status`, then `/resume` again."
            )
        return _resume_now()
    queued = _queue_command(result.kind, result.payload)
    if queued is not None:
        return queued
    return f"✅ confirmed — `{result.summary}` queued; the runner reports the outcome."


def _confirm_mode_change() -> str:
    """Apply the staged mode change + fire an off-cycle rebalance."""
    from trading.runtime.mode import (
        clear_pending,
        read_pending,
        write_mode,
    )

    mode_path, pending_path, trigger_path = _mode_paths()
    pending = read_pending(pending_path)
    if pending is None:
        from trading.runtime.mode import read_mode

        cur = read_mode(mode_path)
        return (
            f"nothing staged to confirm — mode is still `{cur.mode.value}`.\n"
            "Preview a change first: `/mode bull|neutral|defense|bear|flatten`."
        )
    if pending.is_expired():
        clear_pending(pending_path)
        return "⏱️ pending mode change expired. Re-send `/mode <name>`."

    state = write_mode(mode_path, pending.new_mode, set_by="telegram", reason=pending.reason)
    clear_pending(pending_path)

    # Drop the trigger-now flag — the runner picks this up and runs a
    # cycle immediately instead of waiting for the cron. This is an
    # execution-capable request, so it must be an atomic, explicit mode.
    _write_cycle_trigger(
        trigger_path,
        reason=f"mode change to {state.mode.value}",
        mode="execute",
    )
    logger.bind(mode=state.mode.value).info("telegram confirmed mode change")
    return (
        f"✅ Mode set to *{state.mode.value.upper()}*.\n"
        f"🔄 Off-cycle rebalance queued — runner will pick it up within ~30s."
    )


def _cmd_cancel() -> str:
    from trading.bot import confirmations
    from trading.runtime.mode import clear_pending, read_pending

    dropped = confirmations.discard(settings.state_dir)
    _, pending_path, _ = _mode_paths()
    pending = read_pending(pending_path)
    if dropped is not None:
        lines = [f"❌ `{dropped.summary}` cancelled — nothing was sent."]
        if pending is not None:
            clear_pending(pending_path)
            lines.append(f"❌ pending `{pending.new_mode.value}` change cancelled.")
        return "\n".join(lines)
    if pending is None:
        return (
            "nothing to cancel — no mode change is staged.\n"
            "_(`/cancel` discards a `/mode` preview. To stop a working order "
            "use `/cancel_order`; to stop a pending cycle use `/reject`.)_"
        )
    clear_pending(pending_path)
    return f"❌ pending `{pending.new_mode.value}` change cancelled."


def _build_mode_preview(current_mode: object, target_mode: object) -> str:
    """Estimate trades + cost for the staged mode change.

    Falls back to a generic preview if we can't read a current snapshot
    (e.g. the runner hasn't completed its first cycle yet).
    """
    try:
        from trading.runner.state import RunnerStore
        from trading.selection.mode_overlay import ModePolicy, apply_mode

        store = RunnerStore(settings.state_dir / "runner.db")
        snap = store.latest_snapshot()
    except Exception:
        snap = None

    if snap is None or not snap.positions or snap.equity <= 0:
        return (
            "_No snapshot yet — can't compute trade list. Trades will be "
            "computed by the runner on the next cycle._"
        )

    # Current weights from the snapshot
    cur_weights = {}
    for _key, pos in snap.positions.items():
        mv = pos.quantity * pos.avg_price + pos.unrealized_pnl
        cur_weights[pos.instrument.symbol] = mv / snap.equity if snap.equity > 0 else 0.0
    cur_w = pd.Series(cur_weights, dtype=float)  # type: ignore[name-defined]

    # Estimate target by applying the mode to the *current* weights as a proxy
    # (the real recompute happens in the runner — this preview is just illustrative)
    cur_frame = cur_w.to_frame().T
    prices_proxy = cur_frame.copy() * 0 + 1.0  # placeholder; mode overlay reads columns only
    # Inject defensive ETF columns so the overlay can place them
    for tkr in ModePolicy().defensive_sleeve:
        prices_proxy[tkr] = 1.0
    target_frame = apply_mode(cur_frame, prices_proxy, target_mode, policy=ModePolicy())  # type: ignore[arg-type]
    target_w = target_frame.iloc[-1]

    from trading.selection.mode_overlay import estimate_mode_impact

    impact = estimate_mode_impact(cur_w, target_w, equity=snap.equity)

    sells = impact["sells"][:5]
    buys = impact["buys"][:5]
    lines = []
    if sells:
        lines.append("*Sells (top 5):*")
        for r in sells:
            lines.append(
                f"  `{r['symbol']:<6}` Δw `{r['weight_delta']:+.2%}` ≈ `${r['dollar_delta']:+,.0f}`"
            )
    if buys:
        lines.append("*Buys (top 5):*")
        for r in buys:
            lines.append(
                f"  `{r['symbol']:<6}` Δw `{r['weight_delta']:+.2%}` ≈ `${r['dollar_delta']:+,.0f}`"
            )
    lines.append("")
    lines.append(
        f"_Turnover:_ `{impact['turnover_pct']:.1%}` (`${impact['turnover_dollar']:,.0f}`)"
    )
    lines.append(f"_Est. cost:_ `${impact['trading_cost_dollar']:,.2f}` (~10 bps)")
    lines.append(f"_Net gross change:_ `{impact['net_gross_delta']:+.2%}`")
    return "\n".join(lines)


def _cmd_report() -> str:
    """Generate a fresh weekly report and return its executive summary."""
    try:
        import contextlib

        from trading.reporting import (
            fetch_news_for_symbols,
            gather_weekly_report,
            summarise,
        )

        report = gather_weekly_report(fetch_vix=True)
        if report.positions:
            with contextlib.suppress(Exception):
                # News fetch is best-effort; never let a network blip
                # kill the report.
                report.news_by_symbol = fetch_news_for_symbols(
                    list(report.positions.keys()), max_per_symbol=3
                )
        return summarise(report)
    except Exception as e:
        return f"report generation failed: `{e}`"


# ---------------------------------------------------------------------------
# Manual trading commands — queue work, return acknowledgement, runner
# executes asynchronously and pushes a result alert.
# ---------------------------------------------------------------------------


def _queue_command(cmd_type: str, args: dict[str, Any]) -> str | None:
    r"""Submit a command to the runner via the file queue.

    Returns ``None`` on success — the bot stays silent until the runner
    posts the actual outcome (✅ submitted / ❌ rejected). Operators
    flagged the previous "📋 Queued ID — runner will execute within ~5s"
    message as spam because the real result lands ~5s later and the
    queue ack added no useful information.

    Returns an error string only when the request itself is malformed
    (unknown command type) so the bot can tell the user immediately.
    """
    from trading.runtime.commands import Command, CommandType, submit

    try:
        cmd = Command.new(CommandType(cmd_type), args=args, requested_by="telegram")
    except ValueError:
        return f"❌ unknown command `{cmd_type}`"
    submit(cmd, settings.state_dir)
    return None  # silent — wait for runner's result message


def _looks_like_number(s: str) -> bool:
    """True if ``s`` parses as a positive number (or 'all')."""
    if s.lower() == "all":
        return True
    try:
        return float(s) > 0
    except ValueError:
        return False


def _looks_like_ticker(s: str) -> bool:
    r"""True if ``s`` looks like a stock ticker: 1-5 alphanumeric chars,
    optionally with `.`, `-` (BRK.A, RDS-A). Not bulletproof — just to
    catch typos like ``/buy 10 appl`` early with a clear message."""
    if not s or len(s) > 8:
        return False
    cleaned = s.replace(".", "").replace("-", "")
    return cleaned.isalnum() and cleaned[0].isalpha()


def _parse_order_args(args: list[str], action: str) -> tuple[str, str, str | None] | str:
    r"""Parse buy/sell args supporting either order:

      /buy AAPL 10           — SYMBOL first
      /buy 10 AAPL           — QTY first (more natural English)
      /buy AAPL 10 195.50    — with limit price
      /buy 10 AAPL 195.50    — with limit price (qty-first)
      /sell AAPL all
      /sell all AAPL

    Returns (symbol, qty, limit_or_None) on success, or an error string.
    """
    if not args:
        return (
            f"usage: `/{action} SYMBOL QTY [LIMIT_PRICE]` — "
            f"e.g. `/{action} AAPL 10` or `/{action} 10 AAPL`"
        )

    # Strategy: identify which arg is the ticker (alpha-leading) and
    # which is the quantity (numeric or "all"). Then any third arg is
    # the limit price.
    if len(args) == 1:
        # Only one arg — must be a symbol (for sell-all)
        if not _looks_like_ticker(args[0]):
            return f"❌ `{args[0]}` doesn't look like a ticker (1-5 letters)"
        if action == "sell":
            return (args[0].upper(), "all", None)
        return f"usage: `/{action} SYMBOL QTY` — e.g. `/{action} AAPL 10`"

    a, b = args[0], args[1]
    if _looks_like_ticker(a) and _looks_like_number(b):
        symbol, qty = a, b
    elif _looks_like_number(a) and _looks_like_ticker(b):
        symbol, qty = b, a
    else:
        return (
            f"❌ couldn't parse `{a}` `{b}` as (symbol, qty). "
            f"Expected one to be a ticker (e.g. AAPL) and the other a "
            f"number (e.g. 10) — got `{a}`, `{b}`."
        )

    limit = args[2] if len(args) >= 3 else None
    if limit is not None and not _looks_like_number(limit):
        return f"❌ limit price `{limit}` is not a number"
    return symbol.upper(), qty, limit


def _cmd_buy(args: list[str]) -> str:
    r"""``/buy AAPL 10`` or ``/buy 10 AAPL`` — accepts either arg order."""
    parsed = _parse_order_args(args, "buy")
    if isinstance(parsed, str):
        return parsed
    symbol, qty, limit = parsed
    payload: dict[str, Any] = {"symbol": symbol, "qty": qty}
    if limit is not None:
        payload["limit"] = limit
    return _gate_manual_order("buy", payload, symbol=symbol, qty=qty, limit=limit)


def _cmd_sell(args: list[str]) -> str:
    r"""``/sell AAPL 5`` or ``/sell 5 AAPL`` or ``/sell AAPL all`` — defaults to closing the full position."""
    parsed = _parse_order_args(args, "sell")
    if isinstance(parsed, str):
        return parsed
    symbol, qty, limit = parsed
    payload: dict[str, Any] = {"symbol": symbol, "qty": qty}
    if limit is not None:
        payload["limit"] = limit
    return _gate_manual_order("sell", payload, symbol=symbol, qty=qty, limit=limit)


def _cmd_close(args: list[str]) -> str:
    r"""``/close SYM`` — flatten a specific position (alias for ``/sell SYM all``)."""
    if len(args) < 1:
        return registry.usage_for("/close")
    symbol = args[0].upper()
    return _gate_manual_order("close", {"symbol": symbol}, symbol=symbol, qty="all", limit=None)


def _cmd_flatten() -> str:
    r"""``/flatten`` — close every open position at market, after a confirm.

    Always staged: it sells everything, pinned holdings included.
    """
    from trading.bot import confirmations
    from trading.bot.keyboards import command_confirm_keyboard

    snap = _latest_snapshot_or_none()
    detail = ""
    if snap is not None and snap.positions:
        values = [_position_value_base(p, snap) for p in snap.positions.values()]
        base = str(getattr(snap, "base_currency", "") or "USD").upper()
        total = (
            f"~{sum(abs(v) for v in values if v is not None):,.0f} {base}"
            if all(v is not None for v in values)
            else "value unknown (missing FX rate)"
        )
        detail = (
            f"{len(snap.positions)} position(s), {total} at the last snapshot, "
            "pinned holdings included.\n"
        )
    staged = confirmations.stage(settings.state_dir, "flatten", {}, "flatten every position")
    return ButtonReply(
        "🚨 *Flatten everything at market?*\n"
        f"{detail}"
        f"Tap Confirm or reply `/confirm {staged.token}` within 5 min.",
        command_confirm_keyboard(staged.token),
    )


def _latest_snapshot_or_none() -> Any:
    try:
        from trading.runner.state import RunnerStore

        return RunnerStore(settings.state_dir / "runner.db").latest_snapshot()
    except Exception:
        return None


def _to_base(amount: float, currency: str, snap: Any) -> float | None:
    """Convert ``amount`` in ``currency`` to the snapshot's base currency.

    ``fx_rates`` maps a currency to base-currency units per one unit of it
    (the convention the managed view and the risk manager use). A missing
    rate returns None — an order that cannot be sized is treated as large,
    never as small.
    """
    ccy = (currency or "USD").upper()
    base = str(getattr(snap, "base_currency", "") or "USD").upper() if snap is not None else "USD"
    if ccy == base:
        return amount
    rates = (getattr(snap, "fx_rates", None) or {}) if snap is not None else {}
    rate = rates.get(ccy)
    try:
        return amount * float(rate) if rate else None
    except (TypeError, ValueError):
        return None


def _position_mark(position: Any) -> float | None:
    """Per-share mark in the instrument's own currency, from the snapshot."""
    try:
        qty = float(position.quantity)
        if qty == 0:
            return None
        mark = float(position.avg_price) + float(position.unrealized_pnl or 0.0) / qty
        return mark if mark > 0 else None
    except Exception:
        return None


def _position_value_base(position: Any, snap: Any) -> float | None:
    mark = _position_mark(position)
    if mark is None:
        return None
    currency = getattr(position.instrument, "currency", "USD") or "USD"
    return _to_base(float(position.quantity) * mark, currency, snap)


def _last_close(symbol: str) -> float | None:
    try:
        from trading.core.types import AssetClass, Instrument
        from trading.data.cache import ParquetCache

        df = ParquetCache(settings.data_dir).read(
            Instrument(symbol=symbol, asset_class=AssetClass.EQUITY), "1D"
        )
        if df is None or df.empty:
            return None
        value = float(df["close"].dropna().iloc[-1])
        return value if value > 0 else None
    except Exception:
        return None


def _estimate_manual_notional(
    symbol: str, qty: str, limit: str | None
) -> tuple[float | None, float | None, str, float | None]:
    """(notional in base currency, account equity, how, shares held).

    Best effort by design; every unknown returns None, which the gate
    treats as "too large to wave through". Equities default to USD, the
    currency the command processor submits them in.
    """
    snap = _latest_snapshot_or_none()
    equity = float(snap.equity) if snap is not None and snap.equity else None
    position = None
    if snap is not None:
        for pos in snap.positions.values():
            if pos.instrument.symbol.upper() == symbol.upper():
                position = pos
                break
    held = float(position.quantity) if position is not None else None
    currency = (getattr(position.instrument, "currency", "USD") if position else "USD") or "USD"
    if str(qty).lower() == "all":
        if position is None:
            return None, equity, "no position in the last snapshot", held
        value = _position_value_base(position, snap)
        how = "position value" if value is not None else "no mark or FX rate"
        return (abs(value) if value is not None else None), equity, how, held
    try:
        shares = float(qty)
    except ValueError:
        return None, equity, "unparseable quantity", held
    price: float | None = None
    how = ""
    if limit is not None:
        price, how = float(limit), "limit price"
    elif position is not None:
        price = _position_mark(position)
        how = "snapshot mark" if price is not None else ""
    if price is None:
        price = _last_close(symbol)
        how = "last cached close" if price is not None else ""
    if price is None:
        return None, equity, "no price available", held
    notional = _to_base(shares * price, currency, snap)
    if notional is None:
        return None, equity, f"no {currency} FX rate", held
    return notional, equity, how, held


def _is_reduce_only(kind: str, qty: str, held: float | None) -> bool:
    """A sell that can only shrink an existing long: never refused."""
    if kind == "close":
        return held is not None and held > 0
    if kind != "sell" or held is None or held <= 0:
        return False
    if str(qty).lower() == "all":
        return True
    try:
        return float(qty) <= held + 1e-9
    except ValueError:
        return False


def _gate_manual_order(
    kind: str, payload: dict[str, Any], *, symbol: str, qty: str, limit: str | None
) -> str | None:
    """Queue small manual orders directly; stage large or unsized ones.

    The ceiling applies only to orders that can ADD exposure. An exit of a
    position larger than the ceiling is exactly the order a halted operator
    needs; it is confirmed, never refused.
    """
    from trading.bot import confirmations
    from trading.bot.keyboards import command_confirm_keyboard

    confirm_pct = float(getattr(settings, "manual_order_confirm_pct", 0.05))
    max_pct = float(getattr(settings, "manual_order_max_pct", 0.50))
    notional, equity, how, held = _estimate_manual_notional(symbol, qty, limit)
    decision, share = confirmations.needs_confirmation(
        notional, equity, confirm_pct=confirm_pct, max_pct=max_pct
    )
    if decision == "refuse" and _is_reduce_only(kind, qty, held):
        decision = "confirm"
    if decision == "direct":
        return _queue_command(kind, payload)
    if decision == "refuse":
        return (
            f"❌ refused: `/{kind} {symbol} {qty}` is ~{share:.0%} of account equity, "
            f"above the {max_pct:.0%} manual-order ceiling (`MANUAL_ORDER_MAX_PCT`). "
            "Nothing was sent. Split it, or raise the ceiling deliberately in .env."
        )
    size = (
        f"~{notional:,.0f} ({share:.1%} of equity, from {how})"
        if notional is not None and share is not None
        else f"size unknown ({how}) — treated as large"
    )
    summary = f"{kind} {symbol} {qty}" + (f" limit {limit}" if limit else "")
    staged = confirmations.stage(settings.state_dir, kind, payload, summary)
    return ButtonReply(
        f"⚠️ *Confirm `{summary}`?*\n"
        f"{size}\n"
        f"Tap Confirm or reply `/confirm {staged.token}` within 5 min.",
        command_confirm_keyboard(staged.token),
    )


def _in_flight_order_ids() -> list[str] | None:
    """Client order ids currently PENDING/SUBMITTED, or None if unreadable."""
    try:
        from datetime import timedelta

        from trading.core.types import OrderStatus
        from trading.execution.store import OrderStore

        store = OrderStore(settings.state_dir / "orders.db")
        recent = store.load_orders(since=datetime.now(tz=timezone.utc) - timedelta(days=2))
    except Exception:
        return None
    live = {OrderStatus.PENDING, OrderStatus.SUBMITTED}
    return [o.client_order_id for (o, st, _bid) in recent if st in live]


def _cmd_cancel_order(args: list[str]) -> str:
    r"""``/cancel_order CLIENT_ORDER_ID`` — cancel a specific pending order.

    Checks the id against the local store before queueing. A typo'd id
    used to be accepted and silently do nothing; the operator, watching
    from a phone, would believe an order had been pulled when it was
    still working.
    """
    if not args:
        return f"{registry.usage_for('/cancel_order')}\n`/pending` lists what's in flight."

    wanted = args[0]
    ids = _in_flight_order_ids()
    if ids is None:
        # Store unreadable — queue it anyway rather than block a cancel,
        # but say the check did not happen. _queue_command returns None on
        # success (the runner posts the real outcome), so an error string
        # from it wins; otherwise we speak up about the skipped check.
        err = _queue_command("cancel_order", {"client_order_id": wanted})
        return err or "_couldn't verify against the local order store — queued anyway._"
    if not ids:
        return "no orders in flight — nothing to cancel. `/orders` for recent history."

    # Accept a unique prefix: /pending prints ids truncated to 14 chars.
    matches = [i for i in ids if i == wanted] or [i for i in ids if i.startswith(wanted)]
    if not matches:
        listed = "\n".join(f"  `{i[:14]}`" for i in ids[:8])
        return f"no in-flight order matching `{wanted}`. Currently working:\n{listed}"
    if len(matches) > 1:
        listed = "\n".join(f"  `{i[:14]}`" for i in matches[:8])
        return f"`{wanted}` matches {len(matches)} orders — be more specific:\n{listed}"
    return _queue_command("cancel_order", {"client_order_id": matches[0]})


def _cmd_orders(args: list[str] | None = None) -> str | None:
    r"""``/orders [resolve]`` — recent orders from the local store.

    Previously this iterated ``load_orders`` results as if each row were
    a flat ``Order``, but the store actually returns
    ``(Order, OrderStatus, broker_id)`` tuples — every call was throwing
    AttributeError. Now: properly unpacked, status shown, and pending
    orders surface at the top so the operator sees in-flight work first.
    """
    if args and str(args[0]).lower() in ("resolve", "--resolve"):
        # Irreversible and evidence-dependent, so it goes to the runner
        # where the broker lives rather than being decided in the bot.
        if len(args) > 1:
            if len(args) != 3 or args[2].lower() != "confirm-unknown":
                return (
                    "To retire one checked orphan older than 7 days, use "
                    "`/orders resolve FULL_ORDER_ID confirm-unknown`. "
                    "This records an unknown outcome; it does not cancel a broker order."
                )
            return _queue_command(
                "resolve_orders",
                {
                    "client_order_id": args[1],
                    "acknowledge_unknown": True,
                },
            )
        return _queue_command("resolve_orders", {})

    now = datetime.now(tz=timezone.utc)
    try:
        from trading.execution.store import OrderStore

        store = OrderStore(settings.state_dir / "orders.db")
        from datetime import timedelta

        recent = store.load_orders(since=now - timedelta(days=7))
        # A non-terminal row is operationally live no matter how old it is,
        # so it is never age-filtered. On 2026-09-11 the cycle warned about
        # five orders open for 18-29 days and this command — the one that
        # warning tells the operator to run — replied "no orders in the last
        # 7 days". Both were true; together they hid the problem.
        still_open = store.open_orders()
    except Exception as e:
        return f"could not read orders: {e}"

    open_ids = {o.client_order_id for o, _st, _bid in still_open}
    other = [(o, st, bid) for (o, st, bid) in recent if o.client_order_id not in open_ids]

    if not still_open and not other:
        return "no orders in the last 7 days, and nothing still open."

    def _age(o: Any) -> str:
        days = (now - o.created_at).days
        return f", {days}d old" if days >= 1 else ""

    lines: list[str] = []
    if still_open:
        lines.append(f"⏳ *In flight: {len(still_open)} order(s)*")
        for o, st, _bid in still_open[-15:]:
            lines.append(
                f"  `{o.client_order_id}` "
                f"{o.side.value} {o.quantity:g} {o.instrument.symbol} "
                f"({o.order_type.value}) — {st.value}{_age(o)}"
            )
        from trading.runtime.command_processor import RESOLVE_MIN_AGE_DAYS

        eligible = [
            o
            for o, _st, _bid in still_open
            if (now - o.created_at).total_seconds() > RESOLVE_MIN_AGE_DAYS * 86400
        ]
        if eligible:
            lines.append(
                f"_{len(eligible)} row(s) are older than {RESOLVE_MIN_AGE_DAYS:g} days. "
                "Check IBKR directly; `/orders resolve` can retire them as outcome unknown "
                "if the broker no longer recognises them._"
            )
        younger = [
            o
            for o, _st, _bid in still_open
            if 7 <= (now - o.created_at).days < RESOLVE_MIN_AGE_DAYS
        ]
        if younger:
            lines.append(
                f"_{len(younger)} old row(s) are still inside the {RESOLVE_MIN_AGE_DAYS:g}-day "
                "reconciliation window. Check the IBKR statement; automatic retirement "
                "via bulk `/orders resolve` is not yet eligible. After checking its "
                "statement, an exact `/orders resolve FULL_ORDER_ID confirm-unknown` "
                "can explicitly retire an unknown orphan._"
            )
        lines.append("")
    lines.append(f"*Recent (last 7d, {len(other)} order(s)):*")
    for o, st, _bid in other[-15:]:
        lines.append(
            f"  `{o.client_order_id[:14]:<14}` "
            f"{o.side.value} {o.quantity:g} {o.instrument.symbol} — {st.value}"
        )
    return "\n".join(lines)


def _cmd_pending_orders() -> str:
    r"""``/pending`` — only orders currently in flight.

    Audit fix #7. The operator submits a basket or manual /buy, then
    needs visibility into "did it actually fill yet?" Live broker queries
    happen via the cycle (slow); this is the bot-side view of what's
    SUBMITTED but not yet terminal.
    """
    try:
        from trading.execution.store import OrderStore

        store = OrderStore(settings.state_dir / "orders.db")

        # No age window. "In flight" is a status, not a recency: the old
        # two-day filter made an order that had been stuck for weeks — the
        # only kind worth chasing — the one thing this command could not
        # show.
        in_flight = store.open_orders()
    except Exception as e:
        return f"could not read orders: {e}"
    if not in_flight:
        return "✅ no orders currently in flight (per local store)."

    lines = [f"⏳ *{len(in_flight)} order(s) in flight* (per local store):"]
    now = datetime.now(tz=timezone.utc)
    for o, st, bid in in_flight:
        age_s = (now - o.created_at).total_seconds()
        if age_s >= 86400:
            # Weeks-old rows read as "41760m ago" before this, which is
            # technically an age and practically unreadable.
            age_str = f"{age_s / 86400:.0f}d"
        elif age_s >= 3600:
            age_str = f"{age_s / 3600:.0f}h"
        elif age_s >= 60:
            age_str = f"{age_s / 60:.0f}m"
        else:
            age_str = f"{age_s:.0f}s"
        bid_str = f" broker={bid}" if bid else ""
        lines.append(
            f"  `{o.client_order_id[:14]:<14}` {st.value} {age_str} ago — "
            f"{o.side.value} {o.quantity:g} {o.instrument.symbol}"
            f" ({o.order_type.value}){bid_str}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# FX commands
# ---------------------------------------------------------------------------


def _cmd_balances() -> str:
    r"""``/balances`` — show per-currency cash from the last account snapshot.

    Reads the snapshot the runner writes at end-of-cycle, so the data
    can be hours old if cycles have been failing. A stale-snapshot
    warning is prepended when the snapshot is past the freshness
    threshold — without that, the operator can't tell a fresh balance
    from a fossilised one.
    """
    try:
        from trading.runner.state import RunnerStore

        store = RunnerStore(settings.state_dir / "runner.db")
        snap = store.latest_snapshot()
    except Exception as e:
        return f"could not read snapshot: `{e}`"
    if snap is None:
        return (
            "_no account snapshot yet — runner hasn't completed a cycle._\n"
            "Try `/cycle` to force one, or wait for Friday."
        )
    prefix = _snapshot_age_warning(snap.ts) or ""
    ccy = getattr(snap, "base_currency", None) or "USD"
    lines = [f"*Account balances* (as of {snap.ts.strftime('%Y-%m-%d %H:%M UTC')}):"]
    lines.append(f"  total cash: `{ccy} {snap.cash:,.2f}`")
    lines.append(f"  total equity: `{ccy} {snap.equity:,.2f}`")

    per_ccy = getattr(snap, "cash_by_currency", None) or {}
    if per_ccy:
        lines.append("")
        lines.append("*Cash by currency:*")
        for code, amt in sorted(per_ccy.items()):
            if abs(amt) < 1.0:
                continue
            lines.append(f"  `{code:<5} {amt:>14,.2f}`")
    return prefix + "\n".join(lines)


def _cmd_fx_rate(args: list[str]) -> str:
    r"""``/fx-rate USD CHF`` — show reference rate from yfinance (delayed).

    Argument parsing: either two args (``USD CHF``) or one pair (``USDCHF``).
    """
    if not args:
        return registry.usage_for("/fx-rate")
    if len(args) == 1 and len(args[0]) >= 6:
        base, quote = args[0][:3].upper(), args[0][3:6].upper()
    else:
        base, quote = args[0].upper(), args[1].upper() if len(args) >= 2 else "USD"
    try:
        import yfinance as yf

        symbol = f"{base}{quote}=X"
        data = yf.download(symbol, period="2d", auto_adjust=True, progress=False)
        if data.empty:
            return f"❌ no FX quote for `{symbol}`"
        close = data["Close"]
        # yfinance can return either a Series or 1-col DataFrame here.
        last = close.iloc[-1]
        if hasattr(last, "iloc"):
            last = last.iloc[0]
        rate = float(last)
        return (
            f"*FX reference rate* `{base}/{quote}`: `{rate:.4f}`\n"
            f"_source: yfinance (delayed up to ~15 min). The trade fill "
            f"will use IBKR's live IDEALPRO rate at the time of execution._"
        )
    except Exception as e:
        return f"❌ FX rate lookup failed: `{e}`"


_KNOWN_CCYS = {"USD", "CHF", "EUR", "GBP", "JPY", "CAD", "AUD", "NZD"}


def _cmd_fx(args: list[str]) -> str:
    r"""Convert currency at market — flexible parsing.

    All of these work:
      /fx 5000 CHF                 — 5000 CHF → USD  (default destination)
      /fx 5000 CHF to USD          — explicit destination (English)
      /fx 5000 CHF USD             — explicit destination (terse)
      /fx CHF 5000                 — old form, still supported
      /fx CHF 5000 USD             — old form with destination
      /fx 5000 USD to CHF          — works either direction

    ``/convert`` is registered as an alias for the same handler.
    """
    if not args:
        return (
            "*Usage:*\n"
            "  `/fx 5000 CHF` — convert 5000 CHF to USD\n"
            "  `/fx 5000 CHF to USD` — explicit destination\n"
            "  `/fx 5000 USD to CHF` — either direction\n\n"
            "_Same command also responds to `/convert`._"
        )

    # Drop English filler words so natural phrasing works.
    tokens = [t for t in args if t.lower() not in ("to", "→", "->", "into", "for")]

    amount: float | None = None
    ccys: list[str] = []
    for t in tokens:
        if _looks_like_number(t) and t.lower() != "all":
            if amount is None:
                amount = float(t)
            else:
                return f"❌ unexpected second number: `{t}`"
        else:
            ccys.append(t.upper())

    if amount is None or amount <= 0:
        return "❌ missing or invalid amount. Try `/fx 5000 CHF to USD`"
    if not ccys:
        return "❌ missing currency. Try `/fx 5000 CHF` or `/fx 5000 CHF to USD`"

    bad = [c for c in ccys if c not in _KNOWN_CCYS]
    if bad:
        return (
            f"❌ unsupported currency: `{', '.join(bad)}`. "
            f"Supported: {', '.join(sorted(_KNOWN_CCYS))}"
        )

    from_ccy = ccys[0]
    # Default destination: the OTHER major between USD and CHF (matches user's CHF base account)
    to_ccy = ccys[1] if len(ccys) >= 2 else ("USD" if from_ccy != "USD" else "CHF")
    if from_ccy == to_ccy:
        return f"❌ source and destination are the same (`{from_ccy}`)"

    return _queue_command(
        "fx_convert",
        {"from_ccy": from_ccy, "to_ccy": to_ccy, "amount": amount},
    )


# ---------------------------------------------------------------------------
# Reliability / health commands
# ---------------------------------------------------------------------------


def _cmd_health() -> str:
    r"""``/health`` — broker, scheduler, and heartbeat state at a glance."""
    sd = settings.state_dir
    hb_age = _heartbeat_age()
    hb_line = "unknown (no cycle yet)" if hb_age is None else f"{hb_age:.0f}s ago"
    # A fresh heartbeat can come from cached account data while Gateway has
    # lost its authenticated IBKR session. Surface the separate wire probe
    # here rather than leaving the operator to infer it from an ops alert.
    from trading.runtime.broker_liveness import FILENAME
    from trading.runtime.ops_watch import check_broker_liveness

    liveness_path = sd / FILENAME
    liveness_issues = check_broker_liveness(sd)
    if liveness_issues:
        broker_line = f"🔴 {liveness_issues[0]}"
    elif liveness_path.exists():
        broker_line = "🟢 authenticated API probe fresh"
    else:
        broker_line = "⚪ unknown (no authenticated API probe recorded)"
    halt_path = sd / "halt.json"
    halt_state = "🟢 not halted"
    if halt_path.exists():
        try:
            payload = json.loads(halt_path.read_text())
            if payload.get("halted"):
                halt_state = f"🛑 HALTED — `{payload.get('reason', '')}`"
        except Exception:
            halt_state = "⚠️ halt.json unparseable"
    pending_path = sd / "commands" / "pending"
    n_pending = len(list(pending_path.glob("*.json"))) if pending_path.exists() else 0
    running_path = sd / "commands" / "running"
    n_running = len(list(running_path.glob("*.json"))) if running_path.exists() else 0
    return (
        "*Health*\n"
        f"env: `{settings.trading_env}`  live armed: `{settings.is_live_armed()}`\n"
        f"halt: {halt_state}\n"
        f"heartbeat: {hb_line}\n"
        f"broker API: {broker_line}\n"
        f"command queue: `{n_pending}` pending, `{n_running}` running\n"
    )


def _auto_rebaseline_for_cycle() -> str | None:
    """Re-stamp the kill-switch baselines before a ``/cycle`` when, and only
    when, nothing but the pinned book changed and there is no loss to hide.

    The identity gate (``RiskManager._baseline_book_reason``) blocks every
    cycle after a ``/hold`` change, a pinned buy/sell, or a scope switch,
    because a capital transfer between the account and the desk must not
    read as a return. That is right when the desk holds positions: a
    transfer in could mask a real loss. It is pure friction when the desk
    is flat — cash cannot have lost money to the market, so there is
    nothing a reset could erase. 2026-12-10: a flat desk spent a full PM
    run producing a non-executable review for exactly this reason.

    So: auto-reset iff the identity or scope differs AND the managed book
    holds zero positions. Anything else stays a manual ``/baseline reset``.
    Never clears a halt; always audited in ``baseline_resets.jsonl`` with
    ``actor=auto_cycle``. Returns a one-line note for the reply, or None.
    """
    from trading.risk.halt_file import (
        BaselineResetError,
        read_halt_state,
        reset_equity_baseline,
    )

    try:
        state = read_halt_state(settings.state_dir)
    except Exception:
        return None
    if state.equity_high_watermark <= 0 and state.daily_equity_open <= 0:
        return None
    snap = _latest_account_snapshot()
    if snap is None:
        return None
    ccy = str(getattr(snap, "base_currency", "") or "").upper()
    if not ccy or float(getattr(snap, "equity", 0.0) or 0.0) <= 0:
        return None
    try:
        from trading.runner.holds import load_holds
        from trading.runner.managed_account import managed_view

        view = managed_view(
            snap,
            load_holds(settings.state_dir, strict=True),
            fx_rates=getattr(snap, "fx_rates", None) or {},
        )
        desk = view.account
    except Exception as exc:
        logger.bind(component="bot").warning(f"auto-rebaseline: valuation refused: {exc}")
        return None

    stored_scope = str(state.baseline_scope or "account")
    identity = state.baseline_book_identity
    if stored_scope == desk.scope and (
        identity == desk.risk_book_identity or (identity is None and desk.scope == "account")
    ):
        return None  # baseline already describes this book

    open_positions = [
        k
        for k, p in (desk.positions or {}).items()
        if abs(float(getattr(p, "quantity", 0) or 0)) > 0
    ]
    if open_positions:
        return (
            "⚠️ Pinned book changed while the desk holds "
            f"{len(open_positions)} position(s), so the baseline was NOT auto-reset "
            "(a transfer could hide a real loss). Check `/baseline`, then "
            "`/baseline reset` if it's only the pin change."
        )

    try:
        before, _after = reset_equity_baseline(
            settings.state_dir,
            equity=float(desk.equity),
            currency=ccy,
            observed_at=snap.ts,
            reason="auto: pinned-book identity changed, desk flat (0 positions)",
            actor="auto_cycle",
            scope=desk.scope,
            snapshot=desk,
        )
    except BaselineResetError as e:
        return f"⚠️ auto baseline reset refused — {e}. Use `/baseline` to check."
    except Exception as e:
        logger.bind(component="bot").exception("auto baseline reset failed")
        return f"⚠️ auto baseline reset failed: `{type(e).__name__}`. Use `/baseline reset`."
    return (
        "📐 Baseline auto-reset (desk flat, only the pinned book changed): "
        f"`{before.daily_equity_open:,.2f}` → `{float(desk.equity):,.2f} {ccy}`."
    )


def _cmd_cycle_now() -> str:
    r"""``/cycle`` — execute normally, or review-only when risk is halted."""
    note = _auto_rebaseline_for_cycle()
    reply = _cycle_now_reply()
    return f"{note}\n\n{reply}" if note else reply


def _cycle_now_reply() -> str:
    sd = settings.state_dir
    trigger_path = sd / "trigger_now.flag"
    sd.mkdir(parents=True, exist_ok=True)
    halted, reason = _execution_halt_state()
    # Always request the execute-capable path. The runner is the process
    # that can see the live book, so it decides what a halt means here: a
    # reduce-only basket you can approve, or a read-only card when nothing
    # in the plan lowers exposure. Deciding that in the bot would mean
    # guessing from a state file.
    _write_cycle_trigger(trigger_path, reason="telegram /cycle", mode="execute")
    if halted:
        return (
            "🛑 *HALTED* — building the live CHF basket in ~4 minutes.\n"
            f"Reason: `{reason}`\n"
            "_Anything that would add exposure is stripped out. If what remains can only "
            "lower risk, you get a reduce-only basket to `/approve` or `/reject`; otherwise "
            "it lands as a read-only review._"
        )
    from trading.agents.conviction import enabled as conviction_style

    if conviction_style():
        return (
            "🔄 Cycle requested. If the last decision is too old, the agents debate, then Claude "
            f"checks up to {settings.company_check_max} companies (the desk's holdings and your "
            "watchlist first; a check from the last two weeks is reused), and then the PM "
            "decides. Nothing trades until you approve the basket. Give it 10 to 20 minutes."
        )
    return (
        "🔄 Cycle requested. The runner refreshes the PM if its decision is too old. "
        "If an executable basket passes the checks, it comes to you for approval; "
        "otherwise you receive the blocker or no-order result — usually within 5–10 minutes."
    )


def _cmd_review() -> str:
    """Request or repeat a deliberately non-executable account review."""
    sd = settings.state_dir
    review = _read_cycle_review()
    if review is not None:
        return _format_cycle_review(review)
    trigger_path = sd / "trigger_now.flag"
    sd.mkdir(parents=True, exist_ok=True)
    _write_cycle_trigger(trigger_path, reason="telegram /review", mode="review")
    return (
        "🧪 Preparing a live-account review only. "
        "_It cannot create approval or submit orders, even if the account is not halted._"
    )


def _cmd_refresh() -> str:
    r"""``/refresh`` — queue a data-refresh command for the runner."""
    return _queue_command("refresh_data", {})


def _cmd_reconnect() -> str:
    r"""``/reconnect`` — bounce the broker connection."""
    return _queue_command("reconnect_broker", {})


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def _cmd_gateway(args: list[str]) -> str:
    r"""``/gateway stop|start|status`` — release or retake the IBKR session.

    IBC runs with ``ExistingSessionDetectedAction=primary``, so the
    container holds the account's ONE session and the operator cannot log
    into TWS or the mobile app while it is up. Stopping it is the only way
    to trade by hand — and doing that previously required an SSH client on
    the phone.

    ``status`` answers locally (the bot has no docker socket, only the
    runner does) by asking the runner's last known container state via the
    command pipeline like everything else.
    """
    action = (args[0].lower() if args else "").strip()
    if action not in ("stop", "start", "status", "state"):
        return (
            "usage: `/gateway stop` · `/gateway start` · `/gateway status`\n\n"
            "stop — halts trading and frees your IBKR session, so you can "
            "log into TWS or the mobile app and trade by hand.\n"
            "start — brings it back (~90s, approve the 2FA push). Trading "
            "stays HALTED until you send /resume."
        )
    if action == "status":
        return _cmd_health()
    # Acted on HERE, not queued. The runner executes queued commands, and
    # the runner cannot start without the gateway (cli.py connects the
    # broker before the scheduler). Queueing made /gateway start
    # unreachable in the one situation it exists for: 2026-08-11, gateway
    # down, runner crash-looping, two /gateway stop commands stuck in the
    # queue waiting for a process that could never come back.
    from trading.runtime.docker_ctl import GATEWAY_CONTAINER, container_state, docker_action

    if action == "state":
        return f"gateway: {container_state()}"
    try:
        if action == "stop":
            # Halt FIRST: the desk must not spend the manual session
            # firing orders at a socket that is about to disappear.
            from trading.risk.halt_file import set_halted

            set_halted(settings.state_dir, halted=True, reason="gateway stopped for manual trading")
            result = docker_action(GATEWAY_CONTAINER, "stop")
            return (
                f"🔌 {result}\n"
                "Trading is HALTED and your IBKR session is free — log into TWS or "
                "mobile now.\n"
            )
        result = docker_action(GATEWAY_CONTAINER, "start")
        return (
            f"🔌 {result}\n"
            "Logging in (~90s, approve the 2FA push). Still HALTED — "
            "send /health to watch, then /resume."
        )
    except Exception as e:
        return (
            f"⚠️ could not {action} the gateway: {type(e).__name__}: {e}\n"
            "On the VPS: docker compose up -d ib-gateway"
        )


def _cmd_signal(args: list[str]) -> str:
    r"""``/signal [N]`` — top-N candidates the strategy would consider RIGHT NOW.

    Out-of-cycle peek. Loads prices from the cache, runs the
    strategy's ``top_candidates`` on the latest bar, and returns the
    ranked list. Doesn't trigger a cycle, doesn't submit anything —
    pure read-only "what does the strategy see today".
    """
    import os

    n = 15
    if args:
        try:
            n = max(1, min(50, int(args[0])))
        except ValueError:
            return "usage: `/signal [N]` — top N candidates (default 15, max 50)"

    universe = os.getenv("UNIVERSE", "sp500")
    strategy_name = os.getenv("STRATEGY", "top_k_momentum")

    # Load universe symbols (try generated.yaml first for sp500 / nasdaq100,
    # then the curated universes.yaml).
    syms: list[str] = []
    import yaml

    for path in (
        settings.data_dir.parent / "config" / "universes.generated.yaml",
        settings.data_dir.parent / "config" / "universes.yaml",
        Path("/app/config/universes.generated.yaml"),
        Path("/app/config/universes.yaml"),
    ):
        try:
            doc = yaml.safe_load(path.read_text())
            unis = doc.get("universes", doc)
            if universe in unis:
                syms = list(unis[universe].get("symbols", []))
                break
        except Exception:
            continue
    if not syms:
        return (
            f"_universe `{universe}` not found in config/universes\\*.yaml._\n"
            "Set `UNIVERSE=` in .env to one that exists."
        )

    # Load cached prices.
    try:
        from trading.core.types import AssetClass, Instrument
        from trading.data.cache import ParquetCache

        cache = ParquetCache(settings.data_dir)
        series: dict[str, pd.Series] = {}
        for sym in syms:
            ins = Instrument(symbol=sym, asset_class=AssetClass.EQUITY)
            try:
                df = cache.read(ins, "1D")
                if not df.empty and "close" in df.columns:
                    series[sym] = df["close"].dropna()
            except Exception:
                continue
        if not series:
            return (
                f"_no cached prices for `{universe}`. Backfill first:_\n"
                f"`docker compose exec trader trading data fetch {universe} "
                "--from 2022-01-01 --freq 1d`"
            )
        prices = pd.concat(series, axis=1).ffill().dropna(how="all")
    except Exception as e:
        return f"_failed to load prices: {e}_"

    # Construct strategy with defaults + rebalance override if env is set.
    try:
        from trading.strategies.base import get_strategy

        cls = get_strategy(strategy_name)
        kwargs: dict[str, Any] = {}
        # Honor REBALANCE if set, matching how the runner does it.
        rebal = os.getenv("REBALANCE")
        if rebal:
            with contextlib.suppress(ValueError):
                kwargs["rebalance"] = int(rebal)
        strat = cls(cls.Params(**kwargs))
        cands = strat.top_candidates(prices, top_n=n)
    except Exception as e:
        return f"_strategy `{strategy_name}` couldn't rank: {e}_"

    if not cands:
        return (
            f"_strategy `{strategy_name}` returned no candidates._\n"
            f"Universe: `{universe}` ({len(syms)} names, "
            f"{prices.shape[0]} bars)\n"
            "Likely cause: insufficient history. Backfill with the command above."
        )

    last_bar = prices.index[-1]
    lines = [
        f"📊 *Top {len(cands)} candidates* — `{strategy_name}` on `{universe}`",
        f"_(latest bar: {last_bar.strftime('%Y-%m-%d')}, {prices.shape[0]} bars loaded)_",
        "",
    ]
    for i, (sym, score) in enumerate(cands, start=1):
        lines.append(f"  `{i:>2}` `{sym:<6}` `{score:+.2%}`")
    lines.append("")
    lines.append(
        "_This is informational only — to actually trade, run `/cycle`. "
        "These ranks match the candidate list you'd see in the approval prompt._"
    )
    return "\n".join(lines)


def _cmd_regime() -> str:
    r"""``/regime`` — current market regime snapshot.

    Reads two state files written by the runner's background advisors:
    ``state/hmm_advisor.json`` (daily HMM classification of SPY) and
    ``state/advisor.json`` (hourly SPY+VIX risk triggers). These are
    only refreshed at their schedule cadence (daily / hourly), so the
    snapshot can be up to ~24h old for the HMM. The age is shown.
    """
    lines = ["*Market regime snapshot*"]

    hmm_path = settings.state_dir / "hmm_advisor.json"
    if hmm_path.exists():
        try:
            hmm = json.loads(hmm_path.read_text())
            label = str(hmm.get("label", "?"))
            emoji = {"BEAR": "🛑", "NEUTRAL": "🟡", "BULL": "🟢"}.get(label, "ℹ️")
            as_of_iso = hmm.get("as_of", "")
            age = ""
            if as_of_iso:
                try:
                    as_of = datetime.fromisoformat(as_of_iso)
                    if as_of.tzinfo is None:
                        as_of = as_of.replace(tzinfo=timezone.utc)
                    age_h = (datetime.now(tz=timezone.utc) - as_of).total_seconds() / 3600.0
                    age = f" _({age_h:.1f}h ago)_"
                except Exception:
                    pass
            lines.append(
                f"{emoji} HMM: `{label}`{age}\n"
                f"  P(bear)=`{hmm.get('p_bear', 0):.0%}` · "
                f"P(neutral)=`{hmm.get('p_neutral', 0):.0%}` · "
                f"P(bull)=`{hmm.get('p_bull', 0):.0%}`"
            )
        except Exception as e:
            lines.append(f"_HMM state file unreadable: {e}_")
    else:
        lines.append(
            "_HMM regime not classified yet — runs weekdays at 18:15 New York. "
            "Returns blank if the runner hasn't completed a daily fit._"
        )

    adv_path = settings.state_dir / "advisor.json"
    if adv_path.exists():
        try:
            adv = json.loads(adv_path.read_text())
            active = list(adv.get("active", []))
            severities = dict(adv.get("severities", {}))
            if active:
                lines.append("\n*Active risk triggers* (SPY/VIX advisor):")
                for name in sorted(active, key=lambda n: -severities.get(n, 0)):
                    lines.append(f"  • `{name}` (severity `{severities.get(name, '?')}`)")
            else:
                lines.append("\n_No active SPY/VIX risk triggers._")
        except Exception:
            pass

    lines.append(
        "\n_Both advisors are informational — they don't auto-change "
        "your mode. Use `/mode bull|neutral|defense|bear|flatten` to act._"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Cycle approval — operator gates each cycle's basket before submission
# ---------------------------------------------------------------------------


_APPROVAL_PENDING_FILE = "cycle_approval_pending.json"
_APPROVAL_DECISION_FILE = "cycle_approval_decision.json"
_HALTED_REVIEW_FILE = "cycle_halted_review.json"
_APPROVAL_SYMBOL_RE = re.compile(r"[A-Z][A-Z0-9.-]{0,7}")


def _read_cycle_pending() -> dict[str, Any] | None:
    path = settings.state_dir / _APPROVAL_PENDING_FILE
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _read_cycle_review() -> dict[str, Any] | None:
    """Read the runner-authored, display-only review artifact.

    It deliberately uses a different file from approval state.  Keeping that
    distinction at the reader boundary means `/approve` cannot accidentally
    turn a review card into a deferred order.
    """
    path = settings.state_dir / _HALTED_REVIEW_FILE
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
    except Exception:
        return None
    if not isinstance(payload, dict) or payload.get("kind") != "halted_review":
        return None
    # A card written while halted becomes stale the moment `/resume` clears
    # execution. Hiding it is safer than presenting an old CHF plan as a
    # current proposal; a new `/cycle` will create fresh state if needed.
    if payload.get("halted") and not _execution_halt_state()[0]:
        return None
    # Same for a card built before the PM's latest decision: `/pm run` then
    # `/review` replayed the old basket, which read as "the PM ignored my
    # change" (2026-09-27). A new `/review` builds it from the new targets.
    if _review_predates_pm_decision(payload):
        return None
    return payload


def _review_predates_pm_decision(review: dict[str, Any]) -> bool:
    from trading.agents.pm_signal import pm_decision_path

    try:
        built = datetime.fromisoformat(str(review.get("built_at")))
        raw = json.loads(pm_decision_path(settings.state_dir).read_text())
        if not isinstance(raw, dict) or not raw.get("ok"):
            return False
        decided = datetime.fromisoformat(str(raw["ts"]))
    except Exception:
        return False
    if built.tzinfo is None:
        built = built.replace(tzinfo=timezone.utc)
    if decided.tzinfo is None:
        decided = decided.replace(tzinfo=timezone.utc)
    return decided > built


def _format_cycle_review(review: dict[str, Any]) -> str:
    """Render the exact runner-authored review without rebuilding orders."""
    from trading.runner.approval_view import format_trade_review

    account = review.get("account") if isinstance(review.get("account"), dict) else {}
    ccy = str(account.get("base_currency") or "USD").upper()
    equity = float(account.get("equity") or 0.0)
    positions = int(account.get("position_count") or 0)
    reason = str(review.get("halt_reason") or "execution is unavailable")
    title = (
        "🛑 *HALTED — LIVE-ACCOUNT REVIEW ONLY*"
        if review.get("halted", False)
        else "🧪 *LIVE-ACCOUNT REVIEW ONLY*"
    )
    lines = [
        title,
        f"Review `{str(review.get('id') or '')[:8]}` · reason: `{reason}`",
        f"Built: `{review.get('built_at') or 'unknown'!s}`",
        f"Managed snapshot (protected holdings excluded): {ccy} {equity:,.0f} equity · {positions} current position(s).",
    ]
    plan = review.get("plan") if isinstance(review.get("plan"), dict) else {}
    rows = plan.get("orders") if isinstance(plan.get("orders"), list) else []
    if rows and all("notional_base" in row for row in rows if isinstance(row, dict)):
        lines += ["", format_trade_review(review, heading=title)]
    elif rows:
        lines += ["", "*Hypothetical reduce-only changes*"]
        for row in rows:
            if not isinstance(row, dict):
                continue
            lines.append(
                f"  `{str(row.get('symbol') or '?').upper()}` "
                f"{str(row.get('side') or '').lower()} {float(row.get('quantity') or 0):g}"
            )
    else:
        adjustments = review.get("risk_adjustments")
        detail = str(adjustments[0]) if isinstance(adjustments, list) and adjustments else ""
        lines += ["", "*No hypothetical position changes passed the current sizing gates.*"]
        if detail:
            lines.append(f"Risk result: {detail}")
        refusal = (review.get("pm") or {}).get("refusal_reason")
        if refusal:
            lines.append("PM targets were withheld: " + str(refusal))
    held = review.get("held_symbols")
    if isinstance(held, list) and held:
        lines.append(
            "No-trade rules preserved (not a holdings list): `" + ", ".join(map(str, held)) + "`."
        )
    lines += ["", "*0 orders submitted. This review cannot be approved, queued or executed.*"]
    if review.get("halted", False):
        lines.append(
            "After `/resume`, run a brand-new `/cycle` for fresh quotes, a fresh account and a normal approval."
        )
    else:
        lines.append("Run a brand-new `/cycle` when you want a normal approval.")
    return "\n".join(lines)


def _write_cycle_decision(action: str, **extra: Any) -> bool:
    """Write the operator's decision for the currently-pending cycle.

    Returns True if a pending cycle was found, False otherwise. The
    cycle on the trader side is polling for this file every ~2s.
    """
    pending = _read_cycle_pending()
    if pending is None:
        return False
    payload = {
        "id": pending.get("id"),
        "action": action,
        "decided_at": datetime.now(tz=timezone.utc).isoformat(),
        **extra,
    }
    _atomic_write_json(settings.state_dir / _APPROVAL_DECISION_FILE, payload)
    return True


def _no_pending_cycle_reply(cmd: str) -> str:
    """Why there is nothing to approve, and what to do instead.

    An approval command arriving out of order is the commonest 'wrong
    order' case: the operator saw a basket, got distracted, and replied
    after the window closed. Saying only "no cycle awaiting approval"
    leaves them guessing whether they missed it, whether it executed, or
    whether the runner is even alive — so report the state we can see.
    """
    lines = [f"nothing awaiting approval, so `{cmd}` has no cycle to act on."]
    if _read_cycle_review() is not None:
        lines.append(
            "The latest cycle is a halted review only — use `/review` or `/proposal` to read it. "
            "It cannot be approved; `/resume` then a brand-new `/cycle` is required for execution."
        )

    age = _heartbeat_age()
    if age is None:
        lines.append("The runner hasn't completed a cycle yet — check `/health`.")
    elif age > 3600:
        lines.append(f"Last cycle finished {age / 3600:.0f}h ago. `/health` for the full picture.")
    else:
        lines.append(f"Last cycle finished {age / 60:.0f} min ago — `/orders` shows what it did.")

    if not getattr(settings, "require_cycle_approval", False):
        lines.append(
            "_Approval isn't enabled (REQUIRE\\_CYCLE\\_APPROVAL=false), "
            "so cycles submit without asking._"
        )
    lines.append("Run `/cycle` to start one now.")
    return "\n".join(lines)


def _cmd_proposal() -> str:
    """Show the runner-authored plan again without involving an LLM.

    A decision card often scrolls out of view while the operator compares it
    with a committee message.  This reads the same atomic pending payload the
    approval gate will validate; it never reconstructs an order or asks the
    broker for a new quote.
    """
    pending = _read_cycle_pending()
    if pending is None:
        review = _read_cycle_review()
        if review is not None:
            return _format_cycle_review(review)
        return _no_pending_cycle_reply("/proposal")
    from trading.runner.approval_view import format_trade_review

    phase = str(pending.get("phase") or "initial").lower()
    if phase == "custom_preview":
        preview_id = str(pending.get("preview_id") or "")
        return (
            format_trade_review(pending, final_confirmation=True)
            + f"\nConfirm with `/approve confirm {preview_id}` or `/reject`."
        )
    return format_trade_review(pending, include_controls=True)


def _cmd_candidates() -> str:
    """Show optional replacement picks for the currently pending plan."""
    pending = _read_cycle_pending()
    if pending is None:
        return _no_pending_cycle_reply("/candidates")
    if str(pending.get("phase") or "initial").lower() != "initial":
        return "_A revised plan is awaiting final confirmation; its candidate ladder is no longer actionable._"
    from trading.runner.approval_view import format_candidates

    return format_candidates(pending)


def _looks_like_active_plan_question(text: str) -> bool:
    """Route plain-English plan questions to the deterministic decision card.

    This is intentionally narrow: no request that could be a broader market
    question is intercepted. With a plan awaiting approval, however,
    “what is this cycle proposing?” should never be delegated to an LLM
    which might miss the active state or paraphrase a quantity incorrectly.
    """
    low = " ".join(text.lower().split())
    has_plan_word = any(word in low for word in ("cycle", "proposal", "plan", "trade"))
    asks_action = any(
        phrase in low
        for phrase in (
            "what is",
            "what's",
            "what are",
            "what will",
            "what is it",
            "what does",
            "buying",
            "selling",
            "to be traded",
            "don't understand",
            "do not understand",
        )
    )
    return has_plan_word and asks_action


def _looks_like_holds_question(text: str) -> bool:
    """True for a request to list the live cycle-protected tickers.

    ``/holds`` reads the runner-owned ``holds.json`` directly, but ordinary
    chat previously went to the copilot.  That let the model confuse the PM's
    research portfolio with the operator's hard no-trade pins.  A question
    such as "what are we having on hold?" is an inventory request, not a
    reasoning task, so answer it from the same authoritative state as the
    command.

    Keep this intentionally narrow.  Questions about *whether* to hold a
    symbol, or why the system held a position, remain questions for the
    copilot rather than being mistaken for a request to list pins.
    """
    low = " ".join(text.lower().split())
    asks_inventory = bool(re.search(r"\b(?:what|which|show|list|display)\b", low))
    refers_to_pins = any(
        phrase in low
        for phrase in (
            "on hold",
            "on-hold",
            "pinned",
            "pins",
            "no sell",
            "no-sell",
            "cycle protected",
            "cycle-protected",
        )
    )
    return asks_inventory and refers_to_pins


def _confirms_existing_holds(text: str) -> bool:
    """True when plain chat is correcting the bot about pins already saved.

    This handles the natural follow-up to a bad inventory reply — "but I
    have them already on hold" — and a pasted ticker list such as "these
    should be on hold: AMAT, CEG" when every named ticker is already pinned.
    It is deliberately read-only: an unpinned name still needs the explicit
    ``/hold`` command, rather than a conversational clarification silently
    changing the live cycle's no-trade rules.
    """
    low = " ".join(text.lower().split())
    refers_to_pins = any(
        phrase in low for phrase in ("on hold", "on-hold", "pinned", "no sell", "no-sell")
    )
    if not refers_to_pins:
        return False
    if "already" in low:
        return True

    # Explicit uppercase symbols are the least ambiguous form in a chat
    # correction.  Do not infer tickers from ordinary prose or treat an
    # unpinned symbol as confirmation.
    mentioned = {
        token.upper() for token in re.findall(r"\b[A-Z]{1,5}\b", text) if _looks_like_ticker(token)
    }
    if not mentioned:
        return False
    try:
        from trading.runner.holds import load_holds

        return mentioned.issubset(load_holds(settings.state_dir))
    except Exception:
        return False


def _cmd_approve(args: list[str]) -> str:
    r"""Approve the currently-pending cycle or request a filtered preview.

    No arg → submit basket as-is.
    Integer 0-100 → scale order quantities to N% of original.
    ``flat`` → close every position instead of submitting the basket.
    ``only SYM …`` → preserve only those planned changes.
    ``all except SYM …`` → freeze those planned changes.

    The two custom forms only stage a revision. The runner builds it through
    the risk manager and sends a fresh, exact preview which needs one final
    confirmation. This bot process never constructs or filters orders.
    """
    pending = _read_cycle_pending()
    if pending is None:
        return _no_pending_cycle_reply("/approve")

    halted, reason = _execution_halt_state()
    # One exception to the halt block, and only one: a window the RUNNER
    # published as reduce-only. That flag is written by the process that
    # verified every order against the live book, and the same check is
    # repeated against a fresh snapshot before anything is submitted. A
    # basket that can only shrink the account is exactly what an operator
    # needs during a loss halt.
    defensive = bool(pending.get("defensive_reduce_only"))
    if halted and not defensive:
        return (
            "🛑 execution is currently halted, so this approval was not written.\n"
            f"Reason: `{reason}`\n"
            "_A halted review cannot be approved or deferred. After the risk state is clear, `/resume` "
            "then run a brand-new `/cycle` for fresh quotes and approval._"
        )

    short_id = str(pending.get("id", ""))[:8]
    phase = str(pending.get("phase") or "initial").lower()
    if phase == "custom_preview":
        preview_id = str(pending.get("preview_id") or "")
        preview_fingerprint = str(pending.get("preview_fingerprint") or "")
        if len(args) == 2 and args[0].lower() == "confirm":
            if not preview_id or not preview_fingerprint or args[1] != preview_id:
                return (
                    "that confirmation does not match the current revised plan. "
                    f"Use `/approve confirm {preview_id}` from the newest preview."
                )
            if not _write_cycle_decision(
                "custom_confirm",
                preview_id=preview_id,
                preview_fingerprint=preview_fingerprint,
            ):
                return "_revised plan expired before confirmation could land._"
            return f"✅ Confirmed revised cycle `{short_id}`. Orders submitting…"
        return (
            f"a revised plan is awaiting final confirmation. Use `/approve confirm {preview_id}` "
            "or `/reject`; the original basket cannot be approved at this stage."
        )
    if phase != "initial":
        return "_the approval state is invalid; no order decision was written._"

    if not args:
        if not _write_cycle_decision("approve"):
            return "_pending cycle expired before approval could land._"
        return f"✅ Approved cycle `{short_id}` as-is. Orders submitting…"

    first = args[0].lower()
    mode: str | None = None
    symbol_args: list[str] = []
    if first == "only":
        mode, symbol_args = "only", args[1:]
    elif first == "except":
        mode, symbol_args = "except", args[1:]
    elif first == "all" and len(args) >= 2 and args[1].lower() == "except":
        mode, symbol_args = "except", args[2:]
    if mode is not None:
        selectable = pending.get("selectable_symbols")
        if not isinstance(selectable, list) or not selectable:
            return "_this cycle does not expose a filterable planned-symbol list; use `/approve` or `/reject`._"
        tokens = [
            token.upper() for arg in symbol_args for token in arg.replace(",", " ").split() if token
        ]
        if not tokens:
            example = (
                "/approve only NVDA MSFT" if mode == "only" else "/approve all except NVDA AMD"
            )
            return f"usage: `{example}`"
        invalid_shape = [symbol for symbol in tokens if not _APPROVAL_SYMBOL_RE.fullmatch(symbol)]
        if invalid_shape:
            return f"_invalid ticker `{invalid_shape[0]}`._ Use listed planned ticker symbols only."
        if len(set(tokens)) != len(tokens):
            return "_each ticker can be named only once._"
        allowed = {str(symbol).upper() for symbol in selectable}
        unknown = [symbol for symbol in tokens if symbol not in allowed]
        if unknown:
            return (
                f"`{unknown[0]}` is not a planned change in cycle `{short_id}`. "
                f"Choose from: `{', '.join(sorted(allowed))}`."
            )
        if not _write_cycle_decision(
            "custom_request",
            mode=mode,
            symbols=tokens,
            plan_fingerprint=str(pending.get("plan_fingerprint") or ""),
        ):
            return "_pending cycle expired before the revision request could land._"
        description = (
            f"only `{', '.join(tokens)}`" if mode == "only" else f"all except `{', '.join(tokens)}`"
        )
        return (
            f"🧮 Revising cycle `{short_id}`: approve {description}. "
            "The runner is risk-checking it and will send the exact plan for final confirmation."
        )

    if first in ("flat", "flatten"):
        if not _write_cycle_decision("flatten"):
            return "_pending cycle expired._"
        return f"⏸ Cycle `{short_id}` → flatten instead of new basket."

    try:
        pct = float(first)
    except ValueError:
        return (
            f"_unrecognized argument `{args[0]}`._\n"
            "Use: `/approve` · `/approve 80` · `/approve only NVDA MSFT` · "
            "`/approve all except NVDA` · `/approve flat`"
        )
    if not 0.0 <= pct <= 100.0:
        return "scale must be between 0 and 100 (% of basket size)."
    factor = pct / 100.0
    if not _write_cycle_decision("scale", scale_factor=factor):
        return "_pending cycle expired._"
    return f"✅ Approved cycle `{short_id}` at {pct:.0f}% — rescaling orders."


def _cmd_reject() -> str:
    r"""``/reject`` — refuse the currently-pending cycle; no orders go out."""
    pending = _read_cycle_pending()
    if pending is None:
        return _no_pending_cycle_reply("/reject")
    short_id = str(pending.get("id", ""))[:8]
    if not _write_cycle_decision("reject"):
        return "_pending cycle expired._"
    return f"❌ Rejected cycle `{short_id}` — no orders will be submitted."


def _cmd_pick(args: list[str]) -> str:
    r"""``/pick 1 3 5 8 11`` — replace the pending basket with a chosen
    subset of the top-N candidate list.

    Picks are 1-based ranks into the ``candidates`` array surfaced by the
    approval prompt. Selected names are equal-weighted at the per-position
    cap, then run back through the risk manager — so all the normal
    limits (gross, sector, no-margin) still apply.
    """
    pending = _read_cycle_pending()
    if pending is None:
        return _no_pending_cycle_reply("/pick")
    if str(pending.get("phase") or "initial") == "custom_preview":
        preview_id = str(pending.get("preview_id") or "")
        return (
            "a revised plan is awaiting final confirmation. "
            f"Use `/approve confirm {preview_id}` or `/reject`; `/pick` cannot replace it."
        )

    if not pending.get("can_pick", False):
        return (
            "_this cycle doesn't expose a candidate scoreboard._\n"
            "Use `/approve`, `/approve N`, `/approve flat`, or `/reject` instead."
        )

    if not args:
        return "usage: `/pick 1 3 5 8 11` — ranks from the candidate list in the approval prompt."

    candidates = pending.get("candidates") or []
    if not isinstance(candidates, list) or not candidates:
        return "_no candidates attached to this cycle — try `/approve` instead._"

    # Accept space- or comma-separated digits; deduplicate while
    # preserving order.
    raw_tokens: list[str] = []
    for a in args:
        raw_tokens.extend(t for t in a.replace(",", " ").split() if t)
    seen: set[int] = set()
    picked_ranks: list[int] = []
    for t in raw_tokens:
        try:
            r = int(t)
        except ValueError:
            return f"_unrecognized rank `{t}`._ Pass integers like `/pick 1 3 5`."
        if r < 1 or r > len(candidates):
            return f"_rank `{r}` out of range._ Pick from 1..{len(candidates)}."
        if r not in seen:
            seen.add(r)
            picked_ranks.append(r)

    picked_symbols = [str(candidates[r - 1].get("symbol", "")) for r in picked_ranks]
    picked_symbols = [s for s in picked_symbols if s]
    if not picked_symbols:
        return "_no valid symbols selected._"

    short_id = str(pending.get("id", ""))[:8]
    if not _write_cycle_decision("pick", picked_symbols=picked_symbols):
        return "_pending cycle expired._"
    return (
        f"✅ /pick on `{short_id}` → {len(picked_symbols)} names: "
        f"`{', '.join(picked_symbols)}`\nRebuilding basket…\n"
        "_This replaces the Agent PM's weights with equal-weighted ladder picks "
        "for this cycle only; you will see the revised basket before anything is sent._"
    )


async def _cmd_copilot(
    question: str, symbol: str | None = None, *, replied_to: str | None = None
) -> str:
    """Read-only Investment Committee Copilot (docs/COPILOT.md).

    Runs in a worker thread: the engine does SQLite + one HTTP call and
    must not block the poll loop. It has no order path by construction —
    it explains decisions, it cannot make them."""
    import asyncio as _asyncio

    from trading.copilot import answer as _copilot_answer

    try:
        text = await _asyncio.to_thread(
            _copilot_answer,
            question,
            state_dir=settings.state_dir,
            data_dir=settings.data_dir,
            symbol=symbol,
            replied_to=replied_to,
        )
        # LLM output is not markdown-safe — send verbatim (PlainReply).
        return PlainReply(text)
    except Exception as e:  # never let the copilot take the bot down
        logger.exception("copilot failed")
        return f"copilot error: {type(e).__name__}: {e}"


_LIST_REFERENCE_RE = r"(?:watch\s*list|(?:our|my|the)\s+list)"
_EXPLICIT_TICKER_RE = re.compile(r"(?<![A-Za-z0-9])\$?([A-Z][A-Z0-9.-]{1,7})(?![A-Za-z0-9])")


def _request_tickers(text: str) -> list[str]:
    """Explicit operator tickers, in message order, never LLM-guessed."""
    matches: list[str] = []
    for m in _EXPLICIT_TICKER_RE.finditer(text):
        symbol = m.group(1).upper()
        if symbol in {"THE", "AND", "THIS", "THAT", "LIST"} or symbol in matches:
            continue
        matches.append(symbol)
    return matches


def _looks_like_position_inventory_question(text: str) -> bool:
    """Route live-account inventory questions to the runner snapshot.

    This is intentionally about *what is owned*, not questions about price,
    performance, rationale, or what to buy.  Those remain copilot questions.
    """
    low = " ".join(text.lower().replace("-", " ").split())
    asks_inventory = bool(
        re.search(r"\b(?:what|which|show|list|display|tell me|give me)\b", low)
        or re.search(r"\b(?:all|current)\s+tickers?\b", low)
    )
    describes_inventory = any(
        phrase in low
        for phrase in (
            "positions",
            "holdings",
            "stocks do we own",
            "what do we own",
            "live strategy",
            "trading account",
            "real strategy",
        )
    )
    return asks_inventory and describes_inventory


def _maybe_handle_desk_request(text: str) -> str | None:
    """Recognise common natural-language watchlist/lesson requests.

    This happens before mandate capture and the LLM.  The parser only stages
    deterministic, fully-described changes; an ambiguous ticker or action
    stays ordinary copilot chat rather than becoming an accidental write.
    """
    compact = " ".join(text.split())
    low = compact.lower()

    if low in {"approve", "approve it"}:
        store = _desk_store()
        pending = store.pending()
        return _desk_reply(store.approve(pending.id)) if pending is not None else None
    if low in {"cancel", "cancel it"}:
        pending = _desk_store().pending()
        return _desk_reply(_desk_store().cancel()) if pending is not None else None

    has_list = re.search(_LIST_REFERENCE_RE, low) is not None
    if has_list and (
        re.search(r"\b(show|inside|contents|what(?:'s| is))\b", low)
        or re.search(r"\blist\s+(?:the\s+)?watch\s*list\b", low)
    ):
        return _cmd_watchlist([])

    add_request = has_list and re.search(r"\b(add|include|put)\b", low)
    remove_request = has_list and re.search(r"\b(remove|drop|delete)\b", low)
    tickers = _request_tickers(compact)
    if add_request and tickers:
        store = _desk_store()
        result = (
            store.propose_watchlist_add(tickers[0])
            if len(tickers) == 1
            else store.propose_watchlist_add_many(tickers)
        )
        return _desk_reply(result)
    if remove_request and tickers:
        store = _desk_store()
        result = (
            store.propose_watchlist_remove(tickers[0])
            if len(tickers) == 1
            else store.propose_watchlist_remove_many(tickers)
        )
        return _desk_reply(result)
    if has_list and re.search(r"\bundo\b", low):
        return _desk_reply(_desk_store().propose_undo_last_watchlist_change())

    show_lesson = re.search(r"\b(show|list|inside|contents|what)\b", low) and re.search(
        r"\blessons?(?:\s+memory)?\b", low
    )
    if show_lesson:
        return _cmd_lessons([])
    detail = re.search(r"\b(?:show|view)\s+lesson\s+(ls-[A-Za-z0-9-]+)\b", compact, re.I)
    if detail:
        return _cmd_lesson_detail(detail.group(1))
    edit = re.search(
        r"\b(?:edit|replace|rewrite|change)\s+(?:the\s+)?lesson\s+"
        r"(ls-[A-Za-z0-9-]+)\s*(?:to|:)\s*(.+)$",
        compact,
        re.I,
    )
    if edit:
        return _desk_reply(_desk_store().propose_lesson_supersede(edit.group(1), edit.group(2)))
    restore = re.search(
        r"\brestore\s+(?:the\s+)?(?:archived\s+)?lesson\s+"
        r"(ls-[A-Za-z0-9-]+)\s*(?:because|:)?\s+(.+)$",
        compact,
        re.I,
    )
    if restore:
        return _desk_reply(_desk_store().propose_lesson_restore(restore.group(1), restore.group(2)))
    archive = re.search(
        r"\b(?:archive|retire)\s+(?:the\s+)?lesson\s+(ls-[A-Za-z0-9-]+)\b", compact, re.I
    )
    if archive:
        return _desk_reply(_desk_store().propose_lesson_archive(archive.group(1)))
    create = re.search(
        r"\b(?:add|create|remember|teach)\b.*?\blesson\s*[:\-]\s*(.+)$", compact, re.I
    )
    if create:
        return _desk_reply(_desk_store().propose_lesson_create(create.group(1)))
    return None


async def _dispatch(text: str, *, replied_to: str | None = None) -> str | None:
    """Parse a command and return a reply, or None to stay silent.

    ``replied_to`` is the text of the message the operator replied to —
    an alert, usually. It lets "why this alert?" mean something.
    """
    if not text:
        return None
    if not text.startswith("/"):
        # Plain chat goes to the read-only copilot — the bot IS the
        # assistant now, no /ask prefix needed. Guard rails: very short
        # fragments ("ok", "👍") get a hint instead of an LLM call, and
        # the copilot's own 15s rate limit bounds a chatty evening.
        stripped = text.strip()
        if _looks_like_holds_question(stripped) or _confirms_existing_holds(stripped):
            return _cmd_holds()
        if _looks_like_position_inventory_question(stripped):
            return _cmd_position_inventory()
        try:
            desk_reply = _maybe_handle_desk_request(stripped)
        except Exception as e:
            # Desk state is deliberately fail-closed.  A malformed proposal
            # ledger or a transient SQLite lock must not take down the
            # long-poll loop, fall through to mandate capture, or make the
            # LLM infer an action.  Nothing reaches trading from this path.
            logger.exception("desk copilot request failed")
            return PlainReply(f"Could not process the desk request: {e}. No change was applied.")
        if desk_reply is not None:
            return desk_reply
        if _read_cycle_pending() is not None and _looks_like_active_plan_question(stripped):
            return _cmd_proposal()
        if len(stripped) < 8 or not any(c.isalpha() for c in stripped):
            return "Ask me a full question — e.g. `why did we buy MU?` — or /help for commands."
        # A forward-looking instruction ("high conviction on GS, look at
        # it next round") is stored for the next run rather than answered.
        # Captured BEFORE the copilot so it costs no LLM call.
        mandate_reply = _maybe_capture_mandate(stripped)
        if mandate_reply is not None:
            return mandate_reply
        return await _cmd_copilot(stripped, replied_to=replied_to)
    try:
        parts = shlex.split(text)
    except ValueError:
        # An unbalanced quote used to raise out of the poll loop and kill
        # the bot: `/halt it's bad data` never halted, the process
        # restarted, and the already-saved offset dropped the message. The
        # emergency brake is the command most likely to be typed in a
        # hurry with an apostrophe in it. Whitespace splitting loses only
        # quoting, which no command needs to be understood.
        parts = text.split()
    cmd = parts[0].lower().split("@")[0]  # strip "@botname" suffix
    args = parts[1:]

    if cmd in ("/start", "/help"):
        return HELP_TEXT
    if cmd == "/status":
        return _cmd_status()
    if cmd == "/positions":
        return _cmd_positions()
    if cmd == "/halt":
        return _cmd_halt(args)
    if cmd == "/hold":
        return _cmd_hold(args)
    if cmd == "/unhold":
        return _cmd_unhold(args)
    if cmd == "/exclude":
        return _cmd_exclude(args)
    if cmd == "/unexclude":
        return _cmd_unexclude(args)
    if cmd == "/exclusions":
        return _cmd_exclusions()
    if cmd == "/holds":
        return _cmd_holds()
    if cmd in ("/correlation", "/corr"):
        return _cmd_correlation()
    if cmd == "/memory":
        return _cmd_memory()
    if cmd in ("/watchlist", "/watch"):
        return _cmd_watchlist(args)
    if cmd == "/lesson":
        return _cmd_lesson(args)
    if cmd == "/lessons":
        return _cmd_lessons(args)
    if cmd == "/edge":
        return _cmd_edge(args)
    if cmd == "/rule":
        return _cmd_rule()
    if cmd == "/exceptions":
        return _cmd_exceptions(args)
    if cmd == "/detail":
        return _cmd_detail()
    if cmd == "/news":
        return _cmd_news(args)
    if cmd == "/risk":
        return _cmd_risk()
    if cmd == "/board":
        return _cmd_board()
    if cmd == "/check":
        return _cmd_check(args)
    if cmd == "/events":
        return _cmd_events(args)
    if cmd == "/runs":
        return _cmd_llm_runs()
    if cmd == "/sleeve":
        from trading.agents.conviction import enabled as conviction_style
        from trading.portfolio.regime_sleeve import format_note, read_state

        if conviction_style():
            return "The regime ETF sleeve is off: this desk buys companies (`DESK_STYLE`)."
        return format_note(read_state(settings.state_dir))
    if cmd == "/committee":
        # With a symbol argument: copilot history view (read-only).
        # Bare: original behavior — convene the committee.
        if args:
            return await _cmd_copilot(
                f"Show the committee's decision history and votes for {args[0].upper()}: "
                "what was decided, when, with what dissent, and did it execute?",
                symbol=args[0].upper(),
            )
        return _cmd_committee()
    if cmd == "/ask":
        if not args:
            return registry.usage_for("/ask")
        return await _cmd_copilot(" ".join(args))
    if cmd == "/why":
        if not args:
            return registry.usage_for("/why")
        return await _cmd_copilot(
            f"Why did we buy, sell, or hold {args[0].upper()}? What was the thesis, "
            "the votes and dissent, did the trade execute, and what happened after?",
            symbol=args[0].upper(),
        )
    if cmd == "/thesis":
        if not args:
            return registry.usage_for("/thesis")
        return await _cmd_copilot(
            f"What was the committee's most recent thesis for {args[0].upper()}, what were "
            "its invalidation conditions, and is it still valid given current data?",
            symbol=args[0].upper(),
        )
    if cmd == "/pm":
        return _cmd_pm(args)
    if cmd == "/resume":
        return _cmd_resume()
    if cmd == "/baseline":
        return _cmd_baseline(args)
    if cmd == "/deposit":
        return _cmd_flow(args, +1)
    if cmd == "/withdraw":
        return _cmd_flow(args, -1)
    if cmd == "/flows":
        return _cmd_flows()
    # --- cycle approval (only meaningful when REQUIRE_CYCLE_APPROVAL=true) ---
    if cmd == "/approve":
        return _cmd_approve(args)
    if cmd == "/reject":
        return _cmd_reject()
    if cmd in ("/proposal", "/plan"):
        return _cmd_proposal()
    if cmd == "/review":
        return _cmd_review()
    if cmd == "/candidates":
        # During an approval window, candidates means alternatives to the
        # exact plan in front of the operator. Outside one it retains the
        # useful historical alias for the live strategy ladder.
        return _cmd_candidates() if _read_cycle_pending() is not None else _cmd_signal(args)
    if cmd == "/pick":
        return _cmd_pick(args)
    if cmd in ("/regime", "/state"):
        return _cmd_regime()
    if cmd in ("/signal", "/signals"):
        return _cmd_signal(args)
    if cmd == "/report":
        return _cmd_report()
    if cmd == "/mode":
        return _cmd_mode(args)
    if cmd == "/confirm":
        return _cmd_confirm(args)
    if cmd == "/cancel":
        return _cmd_cancel()
    # --- manual orders ---
    if cmd == "/buy":
        return _cmd_buy(args)
    if cmd == "/sell":
        return _cmd_sell(args)
    if cmd == "/close":
        return _cmd_close(args)
    if cmd == "/flatten":
        return _cmd_flatten()
    if cmd == "/orders":
        return _cmd_orders(args)
    if cmd in ("/pending", "/pending_orders", "/pending-orders"):
        return _cmd_pending_orders()
    if cmd == "/cancel_order":
        return _cmd_cancel_order(args)
    # --- FX ---
    if cmd == "/balances":
        return _cmd_balances()
    if cmd in ("/fx-rate", "/fx_rate", "/fxrate"):
        return _cmd_fx_rate(args)
    if cmd in ("/fx", "/convert"):
        return _cmd_fx(args)
    # --- Reliability ---
    if cmd in ("/health", "/heartbeat"):
        return _cmd_health()
    if cmd in ("/cycle", "/cycle_now"):
        return _cmd_cycle_now()
    if cmd == "/refresh":
        return _cmd_refresh()
    if cmd == "/reconnect":
        return _cmd_reconnect()
    if cmd == "/gateway":
        return _cmd_gateway(args)
    if cmd in ("/forget", "/newtopic"):
        return _cmd_forget()
    if cmd in ("/mandates", "/notes"):
        return _cmd_mandates(args)
    if cmd == "/soften":
        return _cmd_restrength(args, "soft")
    if cmd == "/harden":
        return _cmd_restrength(args, "strong")
    return await _cmd_unknown(cmd, text)


_STRENGTH_ICON = {"strong": "🔴", "medium": "🟠", "soft": "🟡"}


def _cmd_exceptions(args: list[str]) -> str:
    """Review the approval-gated off-ladder exception ledger.

    Approving a proposal never submits an order.  It only makes the exact,
    time-bounded risk budget eligible for the PM bridge; any later target
    still needs freshness checks, normal risk sizing and the usual cycle
    approval controls.
    """
    from trading.agents.exceptions import (
        exception_block_reason,
        list_exceptions,
        set_exception_status,
    )
    from trading.agents.pm_signal import pm_decision_path
    from trading.core.text import clip

    if args and args[0].lower() in {"approve", "reject"}:
        if len(args) != 2:
            return registry.usage_for("/exceptions")
        wanted = "approved" if args[0].lower() == "approve" else "rejected"
        row = set_exception_status(settings.state_dir, args[1], wanted)
        if row is None:
            return "_No eligible pending exception with that id (it may have expired). Use `/exceptions` to review the ledger._"
        if wanted == "approved":
            return (
                f"✅ Exception `{row['id']}` for `{row['symbol']}` approved through "
                f"{str(row['expires_at'])[:10]} at max {float(row['max_weight']):.1%}.\n"
                "_No order was placed. Any PM target still goes through freshness, risk and cycle approval._"
            )
        return f"🗂 Exception `{row['id']}` for `{row['symbol']}` rejected; no order was placed."

    rows = list_exceptions(settings.state_dir)
    if args:
        row = next((row for row in rows if row.get("id") == args[0]), None)
        if row is None or len(args) != 1:
            return "_No exception with that id. Use `/exceptions` to list the research ledger._"
        return "\n".join(
            [
                f"🧪 *Exception review* · `{row['id']}` · `{row['symbol']}`",
                f"Status: {row['status']} · expires {str(row['expires_at'])[:10]}",
                f"Maximum PM weight: {float(row['max_weight']):.1%} · horizon {row['horizon_days']} days",
                "Thesis: " + clip(str(row.get("thesis", "")), 1500),
                "Sources: " + clip(", ".join(str(s) for s in row.get("source_ids", [])), 500),
                "Invalidation: " + clip(str(row.get("invalidation", "")), 800),
                "Sector impact: " + clip(str(row.get("sector_impact", "")), 300),
                "Correlation impact: " + clip(str(row.get("correlation_impact", "")), 300),
                f"Review, then `/exceptions approve {row['id']}` or `/exceptions reject {row['id']}`.",
                "_Approval makes the bounded target eligible; it does not submit an order._",
            ]
        )
    lines = ["🧪 *Off-ladder exceptions* — research ledger", ""]
    try:
        decision = json.loads(pm_decision_path(settings.state_dir).read_text())
        symbols = {str(s).upper().strip() for s in decision.get("off_ladder_targets", [])}
        proposal_ids = {str(value) for value in decision.get("off_ladder_exception_ids", [])}
        reason = exception_block_reason(settings.state_dir, symbols, proposal_ids=proposal_ids)
        if reason:
            lines.extend(["Latest PM targets blocked: " + reason, ""])
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    if not rows:
        lines.append(
            "No proposals recorded. A complete evidence-backed proposal is required first."
        )
    for row in rows[:10]:
        lines.append(
            f"`{row.get('id', '?')}` · *{str(row.get('status', '?')).upper()}* · "
            f"`{row.get('symbol', '?')}` ≤{float(row.get('max_weight') or 0):.1%} "
            f"· expires {str(row.get('expires_at', '?'))[:10]}"
        )
        lines.append(f"  {clip(str(row.get('thesis', '')), 180)}")
    lines.extend(
        [
            "",
            "_Use `/exceptions ID` to review sources, invalidation and risk budget before approving._",
        ]
    )
    return "\n".join(lines)


def _maybe_capture_mandate(text: str) -> str | None:
    """Store a forward-looking instruction, or return None to pass through.

    The reply always states the strength that was read and how to change
    it. Tone parsing is deterministic but not infallible, and the moment
    to catch a misreading is now — while the operator is still looking at
    the screen — not after a run has acted on it.
    """
    from trading.copilot.mandates import MandateStore, mandate_spans

    # The span is the instruction clause, not the whole bubble. A message
    # can be one thought wrapped in three others; storing the wrapper made
    # the echo unreadable and the stored mandate vague. Every instruction
    # clause is stored as its own mandate (2026-09-26): "I want GS. Never
    # buy PM." used to keep only the first and drop the prohibition.
    spans = mandate_spans(text)
    if not spans:
        return None
    from trading.copilot.thread import extract_symbols

    try:
        from trading.copilot.engine import _known_symbols

        known = _known_symbols(settings.state_dir)
    except Exception:
        known = set()
    try:
        # Universe membership, not just held names: the point of a mandate
        # is often a name we do NOT hold yet.
        from trading.agents.pm import UNIVERSE, _stock_universe

        known = set(known) | set(UNIVERSE) | set(_stock_universe())
    except Exception:
        logger.bind(component="bot").warning("mandate: universe unavailable for symbol match")

    blocks = [_capture_one_mandate(span, known, MandateStore, extract_symbols) for span in spans]
    return "\n\n".join(blocks)


def _capture_one_mandate(span: str, known: set[str], store_cls: Any, extract_symbols: Any) -> str:
    """Store one instruction clause and return its echo."""
    try:
        symbols = extract_symbols(span, known)
        # ``known`` is an anti-hallucination filter for ordinary copilot
        # chat. A mandate is different: its text is the operator's durable
        # instruction, so dropping an explicit uppercase ticker just
        # because a generated universe is temporarily unavailable loses
        # context on the one instruction that should survive an outage.
        # These are advisory labels only; the PM's own whitelist and the
        # risk manager still decide whether a symbol can enter a basket.
        explicit: set[str] = set()
        for token in span.split():
            cleaned = token.strip(".,;:!?()[]{}\"'")
            if token == token.upper() and len(cleaned) >= 2 and _looks_like_ticker(cleaned):
                explicit.add(cleaned.upper())
        symbols = sorted(set(symbols) | explicit)
        m = store_cls(settings.state_dir).add(span, symbols=symbols)
    except Exception as e:
        logger.exception("mandate capture failed")
        return f"couldn't save that instruction: `{type(e).__name__}: {e}`"

    syms = f"\nnames: {', '.join(f'`{s}`' for s in m.symbols)}" if m.symbols else ""
    negative = getattr(m, "polarity", "positive") == "negative"
    if negative:
        nudge = {
            "strong": "The desk will stay away from it and say so if anything argues otherwise.",
            "medium": "The desk will avoid it unless it can state a concrete reason.",
            "soft": "The desk will treat it as a preference against, not a ban.",
        }[m.strength]
    else:
        nudge = {
            "strong": "The desk will act on it unless there's a concrete reason not to.",
            "medium": "The desk will weigh it seriously and tell you if it declines.",
            "soft": "The desk will consider it and may drop it.",
        }[m.strength]
    kind = "a *prohibition*" if negative else "an instruction"
    lines = [
        f"\U0001f4cc Noted for the next run as {kind} \u2014 read as "
        f"{_STRENGTH_ICON[m.strength]} *{m.strength}*.",
        f"_{m.text}_{syms}",
        "",
        nudge,
    ]
    # The gap this closes: a mandate is context for an LLM, and an LLM can
    # weigh it against its own conviction. `/exclude` is a filter in code.
    # "Don't buy PM" spent weeks as the former and was never honoured, so
    # a prohibition naming a symbol now offers the latter in the same
    # breath, while the operator is still looking at the screen.
    if negative and m.symbols:
        try:
            from trading.runner.exclusions import load_exclusions

            already = load_exclusions(settings.state_dir)
        except Exception:
            already = set()
        pending = [sym for sym in m.symbols if sym.upper() not in already]
        if pending:
            extra = f"  (also: {', '.join(pending[1:])})" if len(pending) > 1 else ""
            lines += [
                "",
                "\u26a0\ufe0f this is guidance the agents *can* weigh against a thesis. "
                "To make it bind in code \u2014 never bought again by the PM, the cycle "
                "or `/pick` \u2014 use:",
                f"`/exclude {pending[0]}`{extra}",
            ]
    lines += [
        f"_Wrong reading? `/harden {m.id}` or `/soften {m.id}`. "
        f"`/mandates` to review, `/mandates drop {m.id}` to remove._",
        "_Risk caps still apply \u2014 a mandate can't lift a position or cluster limit._",
    ]
    return "\n".join(lines)


def _format_mandate(m: Any) -> str:
    icon = _STRENGTH_ICON.get(m.strength, "•")
    syms = f" [{', '.join(m.symbols)}]" if m.symbols else ""
    # Polarity is shown because "strong" alone is ambiguous between "do
    # this hard" and "never do this", and the two used to render the same.
    kind = " \U0001f6ab" if getattr(m, "polarity", "positive") == "negative" else ""
    return f"{icon} `{m.id}` *{m.strength}*{kind}{syms}\n   _{m.text}_"


def _cmd_mandates(args: list[str]) -> str:
    """``/mandates`` — list standing instructions; ``/mandates clear`` wipes;
    ``/mandates drop M123`` cancels one."""
    from trading.copilot.mandates import MandateStore

    store = MandateStore(settings.state_dir)
    if args and args[0].lower() in ("clear", "reset"):
        n = store.clear()
        return f"🧹 cleared {n} standing instruction(s)."
    if args and args[0].lower() in ("drop", "cancel", "remove"):
        if len(args) < 2:
            return "usage: `/mandates drop M123` — id from `/mandates`"
        return (
            f"❌ dropped `{args[1]}`."
            if store.cancel(args[1])
            else f"no active mandate `{args[1]}`."
        )
    active = store.active()
    # Lapsed mandates used to be deleted on the next write, so an
    # instruction the operator still believed was in force left no trace
    # anywhere he could look. They are retained now, and shown here.
    try:
        lapsed = store.expired()[:5]
    except Exception:
        lapsed = []
    if not active and not lapsed:
        return (
            "_no standing instructions._\n"
            "Just tell me one — e.g. `high conviction on GS, look at it next round`."
        )
    lines: list[str] = []
    if active:
        lines.append("📌 *Standing instructions for the next run*")
        lines.extend(_format_mandate(m) for m in active)
    else:
        lines.append("_no active standing instructions._")
    if lapsed:
        lines += ["", "⌛ *Lapsed* (no longer shown to the agents)"]
        lines.extend(f"  `{m.id}` _{m.text}_" for m in lapsed)
        lines.append(
            "_Re-state one to renew it. For a permanent ban use `/exclude SYM`, "
            "which never expires._"
        )
    lines.append("\n_`/soften ID` · `/harden ID` · `/mandates drop ID`_")
    return "\n".join(lines)


def _cmd_restrength(args: list[str], strength: str) -> str:
    """Re-grade a mandate whose tone the parser read wrongly.

    The echo-back on capture exists so a misread is visible; this is how
    it gets corrected, without retyping the instruction."""
    from trading.copilot.mandates import MandateStore

    if not args:
        return f"usage: `/{'soften' if strength == 'soft' else 'harden'} M123`"
    m = MandateStore(settings.state_dir).set_strength(args[0], strength)
    if m is None:
        return f"no active mandate `{args[0]}`. `/mandates` to list."
    return f"✅ `{m.id}` is now *{strength}*.\n   _{m.text}_"


def _cmd_forget() -> str:
    """``/forget`` — drop the conversation thread and start clean.

    The thread expires on its own after 45 minutes, but an operator who
    has just changed subject shouldn't have to wait or work around a
    carried-over symbol. Journaled exchanges are untouched — this clears
    what the copilot *carries forward*, not what it recorded."""
    from trading.copilot.thread import Thread

    Thread(settings.state_dir).clear()
    return "🧹 conversation reset — next question starts fresh.\n_(journaled exchanges are kept)_"


async def _cmd_unknown(cmd: str, text: str) -> str:
    """Handle a leading-slash token that matched no command.

    Two outcomes, both better than the old "unknown command — try /help":

    * a near miss (``/postions``) gets the command it almost spelled,
      matched locally with no LLM call;
    * anything else is treated as a question. ``/whats up with INTC`` is
      an operator talking, not a malformed command, and the copilot can
      answer it. Being wrong here is cheap — the copilot is read-only and
      has no order path.
    """
    from trading.bot.registry import suggest

    # Trailing words point at a sentence ("/hows the book") rather than a
    # mistyped command ("/postions"), so demand a stronger match before
    # offering one.
    has_trailing_words = len(text.strip().split()) > 1
    hits = suggest(cmd, strict=has_trailing_words)
    if hits:
        options = " or ".join(f"`{h}`" for h in hits)
        return f"no command `{cmd}` — did you mean {options}?"

    # Not close to anything: read it as a sentence. Strip the slash so the
    # copilot sees plain prose.
    question = text.strip().lstrip("/").strip()
    if len(question) < 8 or not any(c.isalpha() for c in question):
        return f"no command `{cmd}` — `/help` for the list, or just ask me a question."
    return await _cmd_copilot(question)


def _decide_llm_run(request_id: str, *, approve: bool) -> str:
    """Run/Skip on a queued Claude API run (runtime/llm_gate.py).

    The bot only records the decision; the runner polls for approved
    requests and starts the job, so the paid work happens in the process
    that owns the scheduler and the broker connection.
    """
    from trading.runtime import llm_gate

    outcome, req = llm_gate.decide(settings.state_dir, request_id, approve=approve)
    label = req.label if req is not None else "that run"
    if outcome == "approved":
        return f"▶️ Approved — starting *{label}* within ~15s."
    if outcome == "skipped":
        return f"⏭ Skipped — *{label}* will not run. Nothing was spent."
    if outcome == "expired":
        return f"⌛ Too late — *{label}* already expired unanswered. Nothing ran."
    if outcome == "missing":
        return "that request no longer exists — see `/runs` for what is waiting."
    return f"*{label}* was already {outcome}."


def _cmd_llm_runs() -> str:
    """Open approval requests, newest first, each with its own buttons."""
    from trading.runtime import llm_gate

    if not llm_gate.required():
        return "Approval gate is OFF (`LLM_APPROVAL_REQUIRED=false`): scheduled runs start on their own."
    reqs = llm_gate.open_requests(settings.state_dir)
    if not reqs:
        return "🔐 No Claude API runs waiting. Scheduled runs will ask here before they spend."
    lines = ["🔐 *Waiting / in flight*"]
    for r in sorted(reqs, key=lambda r: r.created_at, reverse=True):
        lines.append(f"• `{r.id}` {r.label} — {r.status}")
    lines.append("_Use the Run/Skip buttons on each request card._")
    return "\n".join(lines)


async def _handle_callback(data: str) -> str:
    """Turn a button tap into the same work the typed command would do.

    Every state-changing action re-validates its binding token against
    what is pending *now*. The button in the chat history is a request to
    act on one specific cycle or mode; if that thing is gone, the tap is
    refused with an explanation rather than silently redirected onto
    whatever is current. This is the whole reason callback data carries a
    token at all — see ``bot.keyboards``.
    """
    from trading.bot import keyboards

    parsed = keyboards.decode(data)
    if parsed is None:
        return "that button is from an older version of the bot — use `/help` for current commands."
    action, tokentail = parsed

    if action == keyboards.ACT_RUN:
        # Read-only commands only, checked against the allowlist rather
        # than trusting the callback payload.
        if tokentail not in keyboards.SAFE_COMMANDS:
            logger.warning(f"callback requested non-allowlisted command: {tokentail!r}")
            return f"`{tokentail}` can't be run from a button."
        reply = await _dispatch(tokentail)
        return reply if reply is not None else "done."

    if action in (keyboards.ACT_LLM_RUN, keyboards.ACT_LLM_SKIP):
        return _decide_llm_run(tokentail, approve=action == keyboards.ACT_LLM_RUN)

    if action == keyboards.ACT_CMD_CONFIRM:
        return _confirm_staged_command(tokentail)
    if action == keyboards.ACT_CMD_CANCEL:
        from trading.bot import confirmations

        dropped = confirmations.discard_if_token(settings.state_dir, tokentail)
        if dropped is None:
            return "that request is no longer waiting — nothing to cancel."
        return f"❌ `{dropped.summary}` cancelled — nothing was sent."

    if action in (keyboards.ACT_DESK_APPROVE, keyboards.ACT_DESK_CANCEL):
        # The proposal id is the binding token.  A button from an old chat
        # message cannot affect whichever request happens to be newest.
        store = _desk_store()
        result = (
            store.approve(tokentail)
            if action == keyboards.ACT_DESK_APPROVE
            else store.cancel(tokentail)
        )
        return _desk_reply(result)

    if action in (
        keyboards.ACT_APPROVE,
        keyboards.ACT_APPROVE_SCALED,
        keyboards.ACT_CONFIRM_REVISED,
        keyboards.ACT_REJECT,
    ):
        cid, _, detail = tokentail.partition(":")
        pending = _read_cycle_pending()
        if pending is None:
            return _no_pending_cycle_reply("that button")
        current = str(pending.get("id", ""))[:8]
        if cid and current and cid != current:
            # The dangerous case: an old approval prompt still sitting in
            # the chat history. Approving it would submit a basket the
            # operator never looked at.
            return (
                f"that button belongs to cycle `{cid}`, but the pending cycle is "
                f"`{current}`. Scroll to the newest prompt — it shows the basket "
                "you'd actually be approving."
            )
        if action == keyboards.ACT_REJECT:
            return _cmd_reject()
        if action == keyboards.ACT_CONFIRM_REVISED:
            if str(pending.get("phase") or "") != "custom_preview":
                return "that revised-plan button is no longer current. Use the newest approval message."
            if detail != str(pending.get("preview_id") or ""):
                return "that button belongs to a different revised plan. Use the newest preview."
            return _cmd_approve(["confirm", detail])
        return _cmd_approve([detail] if detail else [])

    if action in (keyboards.ACT_MODE_CONFIRM, keyboards.ACT_MODE_CANCEL):
        from trading.runtime.mode import read_pending

        _, pending_path, _ = _mode_paths()
        staged = read_pending(pending_path)
        if staged is None:
            return "nothing staged any more — that preview was already applied or cancelled."
        staged_mode = getattr(staged.new_mode, "value", str(staged.new_mode))
        if tokentail and tokentail != staged_mode:
            return (
                f"that button was for `{tokentail}`, but `{staged_mode}` is staged now. "
                "Use the newest preview."
            )
        # Mode-only handlers: this button must never reach a staged order.
        if action == keyboards.ACT_MODE_CONFIRM:
            return _confirm_mode_change()
        from trading.runtime.mode import clear_pending

        clear_pending(pending_path)
        return f"❌ pending `{staged_mode}` change cancelled."

    return "unrecognised button."


_OFFSET_FILE = "telegram_offset.json"


def _load_offset() -> int:
    """Last confirmed Telegram update offset, persisted across restarts.

    Starting from 0 after a crash re-delivers every update Telegram
    hasn't had confirmed — including an order command executed seconds
    before the crash (external review, 2026-07-15). The command TTL
    bounds the damage; persisting the offset removes it. Missing or
    corrupt file degrades to 0 — the old behavior."""
    import json as _json

    path = settings.state_dir / _OFFSET_FILE
    try:
        return int(_json.loads(path.read_text()).get("offset", 0))
    except Exception:
        return 0


def _save_offset(offset: int) -> None:
    """Atomic write; failure is logged, never fatal to the poll loop."""
    import json as _json
    import os as _os
    import tempfile as _tempfile

    path = settings.state_dir / _OFFSET_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = _tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
        with _os.fdopen(fd, "w") as f:
            _json.dump({"offset": offset}, f)
        _os.replace(tmp, path)
    except Exception:
        logger.exception("failed to persist telegram offset")


async def _send_reply(client: httpx.AsyncClient, token: str, chat_id: str, reply: str) -> None:
    """Send a dispatch result, honouring PlainReply and ButtonReply.

    A long reply is chunked; the keyboard rides on the LAST chunk so the
    buttons sit directly above the compose box where the operator's thumb
    already is, rather than scrolled off above three screens of text.
    """
    plain = isinstance(reply, PlainReply) or bool(getattr(reply, "plain", False))
    markup = getattr(reply, "markup", None) if isinstance(reply, ButtonReply) else None
    chunks = _split_for_telegram(reply)
    for i, chunk in enumerate(chunks):
        last = i == len(chunks) - 1
        await _send(
            client,
            token,
            chat_id,
            chunk,
            plain=plain,
            reply_markup=markup if last else None,
        )


async def _process_callback(
    client: httpx.AsyncClient, token: str, chat_id: str, cb: dict[str, Any]
) -> None:
    """Authorize, acknowledge, disarm, then act — in that order.

    Disarming (stripping the keyboard) happens *before* the action runs.
    The alternative — act, then strip — leaves a live Approve button for
    the duration of the work, and the runner takes seconds to pick up a
    decision. Two impatient taps in that window is exactly the double
    submission this ordering prevents.
    """
    cb_id = str(cb.get("id", ""))
    cb_chat = str((cb.get("message") or {}).get("chat", {}).get("id"))
    if cb_chat != str(chat_id):
        logger.warning(f"telegram unauthorized callback from chat {cb_chat}")
        await _answer_callback(client, token, cb_id, "not authorized")
        return

    await _answer_callback(client, token, cb_id)
    message_id = (cb.get("message") or {}).get("message_id")
    if message_id is not None:
        await _strip_keyboard(client, token, chat_id, int(message_id))

    try:
        reply = await _handle_callback(str(cb.get("data", "")))
    except Exception as e:
        # One bad button must not take the poll loop down with it.
        logger.exception("callback handler failed")
        reply = f"button failed: {type(e).__name__}: {e}"

    await _send_reply(client, token, chat_id, reply)


async def run_bot() -> None:
    """Run the long-poll loop. Blocks until cancelled.

    Authorization: only messages from ``settings.telegram_chat_id`` are
    processed. Everything else is silently ignored.
    """
    token = settings.telegram_bot_token
    chat_id = settings.telegram_chat_id
    if not token or not chat_id:
        raise RuntimeError("TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must both be set in .env")

    logger.info("telegram bot starting (long-poll)")
    offset = _load_offset()
    async with httpx.AsyncClient() as client:
        # No "Bot online" greeting (2026-09-26): the runner's desk card
        # already announces every restart, and a third message per deploy
        # is noise. A dead bot shows as unanswered commands and in /health.
        while True:
            updates = await _get_updates(client, token, offset)
            for upd in updates:
                # Persist BEFORE dispatching: crash mid-command must not
                # replay it on restart. Losing one un-dispatched command
                # (operator re-sends) beats re-executing one.
                offset = max(offset, upd["update_id"] + 1)
                _save_offset(offset)

                cb = upd.get("callback_query")
                if cb:
                    await _process_callback(client, token, chat_id, cb)
                    continue

                await _handle_message_update(client, token, chat_id, upd)


_EDIT_IGNORED_REPLY = (
    "✏️ Edited messages are never executed. Send the command again as a new message."
)


async def _handle_message_update(
    client: httpx.AsyncClient, token: str, chat_id: str, upd: dict[str, Any]
) -> None:
    """Dispatch one message update. Never raises.

    Two failure modes lived in the poll loop until 2026-09-23:

    * **Edits re-executed.** ``edited_message`` was treated as a fresh
      command, so correcting a typo in last week's `/flatten` or `/buy`
      sent it again — with the 15-minute command TTL counted from the new
      queue time. An edit is a correction of history, not an instruction.
    * **Any handler exception killed the bot.** Nothing caught errors
      from ``_dispatch``; the offset had already been saved, so the
      message that crashed the loop was silently lost after the restart.
      The operator now gets the error text instead of silence.
    """
    edited = upd.get("edited_message")
    msg = upd.get("message") or edited
    if not msg:
        return
    # Authorization: ignore anything not from the configured chat.
    msg_chat = str(msg.get("chat", {}).get("id"))
    if msg_chat != str(chat_id):
        logger.warning(f"telegram unauthorized chat {msg_chat}")
        return
    text = msg.get("text", "") or ""
    if upd.get("message") is None and edited is not None:
        logger.bind(component="bot").info("ignored an edited message")
        if text.strip().startswith("/"):
            await _send_reply(client, token, chat_id, _EDIT_IGNORED_REPLY)
        return
    # Telegram hands us the full original when the operator
    # replies to a message. That is how "why this alert?"
    # becomes answerable — otherwise "this" has no referent.
    replied_to = (msg.get("reply_to_message") or {}).get("text")
    try:
        reply = await _dispatch(text, replied_to=replied_to)
    except Exception as e:
        logger.bind(component="bot").exception("command dispatch failed")
        reply = f"❌ command failed: `{type(e).__name__}: {e}`"
    if reply is not None:
        try:
            await _send_reply(client, token, chat_id, reply)
        except Exception:
            logger.bind(component="bot").exception("could not send reply")
