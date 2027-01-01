"""The copilot's "NOW" side — current portfolio/order/risk facts.

Everything reads the source SQLite files in ``mode=ro`` (same contract
as the dashboard: this module can never create, migrate, or mutate a
store the runner owns) and NOTHING imports the broker. Each fact
carries its own timestamp so the engine can cite data ages honestly.
"""

from __future__ import annotations

import contextlib
import json
import os as _os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _ro(path: Path) -> sqlite3.Connection | None:
    if not path.exists():
        return None
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error:
        return None


def positions_now(state_dir: Path, symbol: str | None = None) -> dict[str, Any]:
    """Latest account snapshot: equity, cash, positions (optionally one)."""
    conn = _ro(Path(state_dir) / "runner.db")
    if conn is None:
        return {"available": False}
    try:
        row = conn.execute(
            "SELECT ts, cash, equity, positions_json FROM account_snapshots "
            "ORDER BY ts DESC LIMIT 1"
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return {"available": False}
    positions = []
    for p in json.loads(row["positions_json"]).values():
        sym = str(p.get("instrument", {}).get("symbol", "?")).upper()
        if symbol and sym != symbol.upper():
            continue
        positions.append(
            {
                "symbol": sym,
                "qty": p.get("quantity"),
                "avg_price": p.get("avg_price"),
                "unrealized_pnl": p.get("unrealized_pnl"),
                "realized_pnl": p.get("realized_pnl"),
            }
        )
    out: dict[str, Any] = {
        "available": True,
        "note": "the REAL momentum trading account, separate from the PM's simulated book",
        "as_of": datetime.fromtimestamp(row["ts"], tz=timezone.utc).isoformat(),
        "equity": row["equity"],
        "cash": row["cash"],
        "positions": positions,
    }
    # Precomputed so the LLM never derives its own percentages (it
    # invented a "70% deployed" from raw numbers, 2026-07-16).
    if row["equity"]:
        out["deployed_pct"] = round((1 - row["cash"] / row["equity"]) * 100, 1)
    return out


def orders_and_fills(
    state_dir: Path, symbol: str | None = None, *, limit: int = 10
) -> dict[str, Any]:
    """Recent orders (with status) and their fills, newest first."""
    conn = _ro(Path(state_dir) / "orders.db")
    if conn is None:
        return {"available": False}
    try:
        rows = conn.execute(
            "SELECT o.client_order_id, o.instrument_json, o.side, o.quantity, o.status, "
            "o.created_at, f.ts AS fill_ts, f.quantity AS fill_qty, f.price AS fill_price, "
            "f.commission FROM orders o LEFT JOIN fills f ON f.order_id = o.client_order_id "
            "ORDER BY o.created_at DESC LIMIT ?",
            (limit * 6,),
        ).fetchall()
    finally:
        conn.close()
    out = []
    now_ts = datetime.now(tz=timezone.utc).timestamp()
    for r in rows:
        sym = str(json.loads(r["instrument_json"]).get("symbol", "?")).upper()
        if symbol and sym != symbol.upper():
            continue
        rec = {
            "order_id": r["client_order_id"],
            "symbol": sym,
            "side": r["side"],
            "qty": r["quantity"],
            "status": r["status"],
            "created": datetime.fromtimestamp(r["created_at"], tz=timezone.utc).isoformat(),
            "fill": (
                {
                    "ts": datetime.fromtimestamp(r["fill_ts"], tz=timezone.utc).isoformat(),
                    "qty": r["fill_qty"],
                    "price": r["fill_price"],
                    "commission": r["commission"],
                }
                if r["fill_ts"] is not None
                else None
            ),
        }
        # KNOWN BOOKKEEPING GAP (2026-07-16): fills are only promoted to
        # FILLED if they arrive within the submitting cycle — orders that
        # fill at the NEXT session's open stay 'submitted' in this table
        # forever. Flag it so the copilot never presents a stale status
        # as a working order.
        if r["status"] == "submitted" and r["fill_ts"] is None and now_ts - r["created_at"] > 86400:
            rec["status_note"] = (
                "STALE — recorded 'submitted' >1 day ago; almost certainly filled at the "
                "next open or expired (DAY order). Trust the position snapshot, not this status."
            )
        out.append(rec)
        if len(out) >= limit:
            break
    return {"available": True, "orders": out}


def pm_book(state_dir: Path, data_dir: Path | None = None) -> dict[str, Any]:
    """The agent PM's SIMULATED book — a separate virtual portfolio,
    never to be conflated with the real/paper momentum account.

    Raw holdings are fractional SHARE quantities (``w * equity / px``),
    which read like weights (``JPM: 0.1``) — the LLM presented them as
    portfolio weights (operator report, 2026-07-16). So when ``data_dir``
    is given each holding is marked at the last cached close and carries
    an explicit ``weight_pct``; the book carries ``deployed_pct``. The
    model is charter-bound to use these precomputed fields, never its
    own arithmetic.
    """
    path = Path(state_dir) / "agent_pm" / "portfolio.json"
    if not path.exists():
        return {"available": False}
    try:
        book = json.loads(path.read_text())
    except Exception:
        return {"available": False}
    hist = book.get("history", [])
    cash = book.get("cash")
    out: dict[str, Any] = {
        "available": True,
        "note": (
            "SIMULATED virtual book (paper-money experiment), not the trading "
            "account. Holdings are fractional SHARE quantities, NOT weights."
        ),
        "cash": cash,
        "last_marked_equity": hist[-1].get("equity") if hist else None,
        "last_mark_ts": hist[-1].get("t") if hist else None,
        "start_equity": book.get("start_equity"),
    }
    holdings: dict[str, float] = book.get("holdings", {}) or {}
    marked: dict[str, Any] = {}
    values: dict[str, float] = {}
    if data_dir is not None:
        for sym, qty in holdings.items():
            mkt = last_close(data_dir, sym)
            if mkt.get("available"):
                values[sym] = float(qty) * float(mkt["close"])
                marked[sym] = {
                    "shares": qty,
                    "last_close": mkt["close"],
                    "value": round(values[sym], 2),
                    "price_as_of": mkt["as_of"],
                }
    if values and cash is not None and len(values) == len(holdings):
        equity_now = float(cash) + sum(values.values())
        for sym, v in values.items():
            marked[sym]["weight_pct"] = round(v / equity_now * 100, 1)
        out["holdings"] = marked
        out["marked_equity_now"] = round(equity_now, 2)
        out["deployed_pct"] = round((1 - float(cash) / equity_now) * 100, 1)
    else:
        # No/partial prices: fall back to raw shares, loudly labeled.
        out["holdings_share_quantities_NOT_weights"] = holdings
    return out


def lessons_now(state_dir: Path, limit: int = 24) -> dict[str, Any]:
    """The lesson book: what the desk believes it has learned.

    The copilot could read positions, orders, the PM book, risk and the
    tape, but nothing about lessons — so when Yan asked it to write one on
    2026-08-05 it answered that it was read-only and could not execute
    trades, which was true and beside the point. It could not discuss
    lessons because it had never been handed any.

    Established, candidate and challenged lessons are returned separately and labelled:
    conflating "the desk has evidence for this" with "someone suggested
    this last week" is the whole distinction the lifecycle exists to make.
    """
    out: dict[str, Any] = {
        "established": [],
        "candidates": [],
        "challenged": [],
        "note": (
            "established = supported by >=3 net measured outcomes, or set by the "
            "operator in a hard tone; candidate = proposed, not yet earned; "
            "challenged = withheld after contradictory measured outcomes"
        ),
    }
    try:
        from trading.memory.store import MemoryStore, is_operator_lesson_tags

        mem = MemoryStore(Path(state_dir) / "memory")
    except Exception:
        return out
    try:
        for status, key in (
            ("established", "established"),
            ("candidate", "candidates"),
            ("challenged", "challenged"),
        ):
            for row in mem.lessons(status=status)[:limit]:
                out[key].append(
                    {
                        "id": row["id"],
                        "statement": row["statement"],
                        "support_vs_contradict": f"{row['support']}/{row['contradict']}",
                        "tags": row["tags"],
                        "author": "operator"
                        if is_operator_lesson_tags(row["tags"])
                        else "historian",
                    }
                )
    except Exception:
        pass
    return out


def risk_now(state_dir: Path) -> dict[str, Any]:
    """Halt state + the last cycle's outcome."""
    out: dict[str, Any] = {}
    halt_path = Path(state_dir) / "halt.json"
    try:
        halt = json.loads(halt_path.read_text()) if halt_path.exists() else {}
        out["halted"] = bool(halt.get("halted"))
        out["halt_reason"] = halt.get("reason", "")
    except Exception:
        out["halted"] = None
    conn = _ro(Path(state_dir) / "runner.db")
    if conn is not None:
        try:
            row = conn.execute(
                "SELECT ts, status, orders_submitted, fills_received FROM cycles "
                "ORDER BY ts DESC LIMIT 1"
            ).fetchone()
            if row is not None:
                out["last_cycle"] = {
                    "ts": datetime.fromtimestamp(row["ts"], tz=timezone.utc).isoformat(),
                    "status": row["status"],
                    "orders_submitted": row["orders_submitted"],
                    "fills_received": row["fills_received"],
                }
        finally:
            conn.close()
    return out


def active_cycle_plan(state_dir: Path) -> dict[str, Any]:
    """The exact runner-owned proposal currently awaiting approval.

    The plan is an atomic state file shared with the Telegram bot.  It is
    neither a historical decision nor a simulated PM holding: it is the
    specific order set that will submit only if the operator approves it.
    Reading it here fixes the particularly bad failure mode where the bot
    showed a proposal and then the copilot claimed it could not see one.
    """
    path = Path(state_dir) / "cycle_approval_pending.json"
    if not path.exists():
        return {"active": False}
    try:
        pending = json.loads(path.read_text())
    except Exception:
        return {
            "active": True,
            "readable": False,
            "note": "pending plan exists but could not be read",
        }
    if not isinstance(pending, dict):
        return {"active": True, "readable": False, "note": "pending plan has an invalid shape"}
    plan = pending.get("plan")
    if not isinstance(plan, dict) or not isinstance(plan.get("orders"), list):
        return {
            "active": True,
            "readable": False,
            "cycle_id": str(pending.get("id") or "")[:8],
            "note": "an older runner published this pending plan without readable order details",
        }
    candidates = pending.get("candidates")
    return {
        "active": True,
        "readable": True,
        "cycle_id": str(pending.get("id") or "")[:8],
        "phase": str(pending.get("phase") or "initial"),
        "note": (
            "LIVE pending proposal from the runner. No order has been submitted yet; "
            "answer questions about these exact rows before discussing historical PM decisions."
        ),
        "plan": plan,
        "filterable_symbols": pending.get("selectable_symbols", []),
        "candidate_alternatives": candidates[:5] if isinstance(candidates, list) else [],
    }


def latest_cycle_review(state_dir: Path) -> dict[str, Any]:
    """The newest REVIEW-ONLY cycle card (a plan that could not be approved).

    2026-12-02: the bot showed a blocked live-account review listing IEF and
    TLT, and the copilot answered that no decision mentioned either — it only
    read ``cycle_approval_pending.json``, and a blocked review is written
    elsewhere on purpose so it can never be approved. Reading it here, labelled
    as non-executable, closes that blind spot without weakening the split.
    """
    path = Path(state_dir) / "cycle_halted_review.json"
    if not path.exists():
        return {"available": False, "note": "no review-only cycle card on disk"}
    try:
        payload = json.loads(path.read_text())
    except Exception:
        return {"available": False, "note": "review card unreadable"}
    if not isinstance(payload, dict):
        return {"available": False, "note": "review card has an invalid shape"}
    return {
        "available": True,
        "note": (
            "REVIEW-ONLY card: shown to the operator, NEVER approvable or executable. "
            "Use it to explain what the desk would have done and why it was blocked."
        ),
        "review_id": str(payload.get("id") or "")[:12],
        "built_at": payload.get("built_at"),
        "blocked_because": payload.get("halt_reason"),
        "halted": payload.get("halted"),
        "account": payload.get("account"),
        "plan": payload.get("plan"),
        "notes": payload.get("notes"),
    }


#: How each regime-sleeve leg picks its ETFs — so the copilot can say WHY a
#: name is in the sleeve instead of "it doesn't appear anywhere".
REGIME_SLEEVE_RULES = {
    "what_it_is": (
        "Mechanical regime-switch ETF sleeve (strategies/regime_switch.py), a fixed share "
        "of the account (REGIME_SLEEVE_PCT). No LLM picks these names: the regime decides "
        "which legs run, each leg's rule decides the ETFs."
    ),
    "regime": (
        "SPY vs its 200-day average (bull/bear); in a bull, SPY 21-day volatility vs its "
        "1-year median (calm/stressed, shown as 'volatile')."
    ),
    "legs": {
        "qqq_trend": "QQQ while its 50-day EMA is above its 200-day EMA, else cash.",
        "risk_parity": "Core-6 (SPY EFA IEF TLT GLD DBC) weighted so each adds equal risk.",
        "gtaa5": "SPY EFA IEF DBC GLD, 20% each, only while above its 10-month average.",
        "donchian": (
            "11 ETFs; a name turns on at a 100-day high and off at a 50-day low, "
            "inverse-volatility weighted."
        ),
        "min_variance": (
            "Core-6 weights minimising portfolio variance on 1 year of returns (cap 50%) "
            "— this is why bonds (IEF, TLT) appear: they are the low-volatility assets."
        ),
    },
    "legs_per_regime": {
        "bull/calm": "QQQ trend 28% + risk parity 72%",
        "bull/stressed": "GTAA-5 39% + Donchian 35% + min-variance 26%",
        "bear": "GTAA-5 100%",
    },
}


def regime_sleeve_now(state_dir: Path) -> dict[str, Any]:
    """The regime sleeve's last allocation plus the rules that produced it."""
    try:
        from trading.portfolio.regime_sleeve import read_state

        state = read_state(Path(state_dir)) or {}
    except Exception as e:
        state = {"unavailable": f"{type(e).__name__}: {e}"}
    weights = state.get("weights") or {}
    eff = float(state.get("effective_pct", state.get("sleeve_pct", 0.0)) or 0.0)
    return {
        "available": bool(state) and "unavailable" not in state,
        "regime": state.get("regime"),
        "legs_used": state.get("legs"),
        "sleeve_pct_of_account": state.get("sleeve_pct"),
        "effective_pct_of_account": state.get("effective_pct"),
        "weights_within_sleeve": weights,
        "weights_pct_of_account": {s: round(float(w) * eff * 100, 2) for s, w in weights.items()},
        "prices_as_of": state.get("asof"),
        "computed_for_cycle": state.get("cycle_ts"),
        "rules": REGIME_SLEEVE_RULES,
    }


def pm_decision_now(state_dir: Path) -> dict[str, Any]:
    """The Agent PM's latest decision: targets and its own reasoning.

    Distinct from ``pm_book`` (the simulated holdings): this is WHY the PM
    wants what the live cycle is proposing for its sleeve.
    """
    path = Path(state_dir) / "agent_pm" / "last_run.json"
    if not path.exists():
        return {"available": False}
    try:
        run = json.loads(path.read_text())
    except Exception:
        return {"available": False, "note": "last PM decision unreadable"}
    if not isinstance(run, dict):
        return {"available": False}
    forecasts = (run.get("target_forecasts") or {}).get("targets")
    return {
        "available": True,
        "note": "The Agent PM's most recent decision (Opus). Its weights feed the live PM sleeve.",
        "decided_at": run.get("ts"),
        "target_weights": run.get("weights"),
        "dropped": run.get("dropped"),
        "rationale": str(run.get("rationale") or "")[:4000],
        "execution_summary": run.get("execution_summary"),
        "allocation_facts": run.get("allocation_facts"),
        "forecasts_for_targets": forecasts,
        "requires_operator_review": run.get("requires_operator_review"),
    }


def baselines_and_holds(state_dir: Path) -> dict[str, Any]:
    """Kill-switch baselines (desk vs account scope) and the operator's holds."""
    out: dict[str, Any] = {}
    try:
        raw = json.loads((Path(state_dir) / "halt.json").read_text())
        out["kill_switch"] = {
            k: raw.get(k)
            for k in (
                "halted",
                "reason",
                "equity_high_watermark",
                "daily_equity_open",
                "daily_baseline_session",
                "daily_baseline_source",
                "daily_baseline_currency",
                "baseline_scope",
            )
        }
    except Exception:
        out["kill_switch"] = {"available": False}
    try:
        from trading.runner.holds import load_holds

        out["holds"] = sorted(load_holds(Path(state_dir)))
        out["holds_meaning"] = (
            "Held/pinned symbols: the desk will not trade them (a hold on a name "
            "not owned blocks buying it)."
        )
    except Exception:
        out["holds"] = None
    return out


def plan_symbols(state_dir: Path) -> set[str]:
    """Every symbol the desk is currently proposing or allocating."""
    syms: set[str] = set()
    for fn in (active_cycle_plan, latest_cycle_review):
        with contextlib.suppress(Exception):
            plan = fn(state_dir).get("plan") or {}
            for o in plan.get("orders") or []:
                if isinstance(o, dict) and o.get("symbol"):
                    syms.add(str(o["symbol"]).upper())
    with contextlib.suppress(Exception):
        syms |= {str(s).upper() for s in regime_sleeve_now(state_dir)["weights_within_sleeve"]}
    with contextlib.suppress(Exception):
        syms |= {str(s).upper() for s in (pm_decision_now(state_dir).get("target_weights") or {})}
    return syms


def last_close(data_dir: Path, symbol: str) -> dict[str, Any]:
    """Most recent cached close for a symbol — cache only, no network.
    The copilot answers from what the system knows, at the age it knows it."""
    try:
        from trading.runtime.portfolio_stats import _read_close

        s = _read_close(Path(data_dir), symbol.upper())
        if s is None or s.empty:
            return {"available": False, "symbol": symbol.upper()}
        return {
            "available": True,
            "symbol": symbol.upper(),
            "close": round(float(s.iloc[-1]), 4),
            "as_of": str(s.index[-1])[:10],
            "change_5d_pct": (
                round((float(s.iloc[-1]) / float(s.iloc[-6]) - 1) * 100, 2) if len(s) > 6 else None
            ),
        }
    except Exception:
        return {"available": False, "symbol": symbol.upper()}


def config_now(state_dir: Path) -> dict[str, Any]:
    """Every setting that governs what the system will actually do.

    The copilot could cite positions, orders, lessons and halt state — and
    had NO source at all for configuration. Asked "what's our guard %" or
    "how big is the PM sleeve", it answered from the model's general
    knowledge, which is a polite way of saying it made something up. That
    is the complaint that produced this function (operator, 2026-08-10).

    Everything here is READ FROM THE LIVE OBJECTS — Settings, the guards'
    own env helpers, the mode file — never from a hand-maintained copy.
    That is deliberate and it is the lesson of the 2026-08-07 audit: this
    project's most dangerous defects were all documentation describing
    wiring that did not exist. A config summary maintained by hand would
    become exactly that, and the copilot would state it with confidence.
    """
    # get_settings() rather than the module-level `settings` singleton.
    # The singleton is bound at first import, so anything importing early
    # would report a stale snapshot — the exact defect fixed in pm_signal
    # on 2026-08-07 ("I changed the sleeve and nothing happened"). A
    # config reporter that reports the config as it was at import time
    # would be worse than useless: confidently wrong.
    from trading.agents import conviction, market_plan
    from trading.agents.committee import active_agents
    from trading.core.config import get_settings
    from trading.runtime.guards import PRICE_SANITY_PCT, _env_f
    from trading.runtime.guards import enabled as guards_enabled
    from trading.runtime.market_signal import load as load_market

    s = get_settings()

    out: dict[str, Any] = {}

    out["environment"] = {
        "trading_env": s.trading_env,
        "live_armed": s.is_live_armed(),
        "_armed_means": (
            "both TRADING_ENV=live AND ALLOW_LIVE_TRADING=true. Note that "
            "docker-compose `environment:` overrides .env — trust "
            "`trading status`, not the file."
        ),
        "state_dir": str(s.state_dir),
        "broker": f"IBKR {s.ibkr_host}:{s.ibkr_port}",
        "_port_meaning": "4001 = LIVE gateway, 4002 = paper",
    }

    out["who_trades"] = {
        "agent_pm_sleeve_pct": s.agent_pm_sleeve_pct,
        "strategy_sleeve_pct": s.strategy_sleeve_pct,
        "_meaning": (
            "INDEPENDENT fractions of total account equity, one per book. "
            "strategy_sleeve_pct=0.0 means the mechanical momentum strategy "
            "still computes signals (for the benchmark and shadow ledger) "
            "but every weight is multiplied by zero, so it CANNOT place an "
            "order. At that setting the Agent PM is the only book trading."
        ),
        "pm_sleeve_capital_usd": s.pm_sleeve_capital_usd,
        "_capital_cap_meaning": (
            "Hard DOLLAR ceiling on the PM sleeve, on top of the fraction. "
            "A fraction alone grows with the account; this does not. "
            "Converted to base currency at the cycle's FX rate. 0 disables."
        ),
        "agent_pm_signal_max_age_h": s.agent_pm_signal_max_age_h,
        "_freshness_meaning": (
            "A PM decision older than this is REFUSED, not traded. So "
            "`/pm run` must precede `/cycle` within this window."
        ),
    }

    reading = load_market(Path(s.state_dir))
    plan = market_plan.plan_for(reading)
    out["how_stocks_are_picked"] = {
        "desk_style": s.desk_style,
        "_styles": (
            "conviction = around eight great companies at most, of three kinds: solid winners, "
            "rebounds and big demand, held through the swings; waiting money in a Nasdaq 100 fund "
            "or in cash, depending on the market. classic = the momentum ranking."
        ),
        "committee_voices": list(active_agents()),
        "company_checks_per_run": s.company_check_max,
        "_conviction_rules_in_code": {
            "solid_winner": (
                f"worth ${conviction.GIANT / 1e9:.0f}bn or more, passes the quality tests, "
                f"earned {conviction.LASTING:.0%} of sales or more in each of the last four years, "
                f"{-conviction.SOLID_DIP:.0%} or more below its 52-week high. No signal needed"
            ),
            "rebound": (
                f"passes the quality tests, {-conviction.FALLEN:.0%} or more below the high, "
                f"rebound power {conviction.POWER} or more (on days the S&P rises, the stock "
                f"rises that many times as much), and RSI at {conviction.OVERSOLD:.0f} or less "
                "within two weeks or a price that is rising again"
            ),
            "big_demand": (
                f"sales grow {conviction.DEMAND:.0%} or more, same rebound power, and either "
                f"within {-conviction.NEAR_HIGH:.0%} of its high after rising "
                f"{conviction.MOMENTUM:.0%} in six months (bought in a normal market only), or, "
                f"for a company that fails the quality tests, the same fall, "
                f"{conviction.LONG_FALL_MONTHS:.0f} months past the high and rising again. A "
                "watchlist name may use the second way without the sales"
            ),
            "which_first": "the one with the most rebound power, stocks near their high last",
            "where_names_come_from": (
                "S&P 500, Nasdaq 100, the operator's watchlist, and companies the agents named"
            ),
            "a_new_name_needs": "a passed company check (two model calls: analyst, then skeptic)",
            "size": (
                f"{conviction.WEIGHT:.0%} of the desk's money, {conviction.PANIC_WEIGHT:.1%} in a "
                f"panic, {conviction.MAX_WEIGHT:.0%} when it is {-conviction.HEAVY:.0%} or more "
                "below its high. The operator scales proposals down himself (/approve 50)"
            ),
            "most_stocks": (
                f"{conviction.MAX_NAMES} at any time, the operator's own included: at most "
                + ", ".join(
                    f"{n} {conviction.KINDS[k]}" for k, n in conviction.MOST_PER_KIND.items()
                )
                + ". In a panic rebounds may take every free place. Never a goal: it buys only "
                "what is really good"
            ),
            "a_holding_is_sold_only_when": (
                "the price is back at its old high (no such target for what was bought near the "
                "high), a year has passed, or two for a solid winner, or a company check says the "
                "business is damaged. The position guards are separate and can still sell unless "
                "GUARD_CONVICTION=alert"
            ),
            "the_operators_own_shares": "checked and reported, never traded by the desk",
        },
        "the_market_now": {
            "market": plan.title,
            "what_the_desk_does": plan.do.format(fund=market_plan.fund_name()),
            "where_we_are": market_plan.where_we_are(reading),
            "fund_for_waiting_money": market_plan.fund_symbol() or "off (IDLE_FUND is not set)",
            "fund_limit": s.max_fund_pct,
        },
        "_where_it_is_explained": "docs/CONVICTION_DESK.md",
    }

    out["risk_limits"] = {
        "max_gross_exposure": s.max_gross_exposure,
        "max_position_pct": s.max_position_pct,
        "max_daily_loss_pct": s.max_daily_loss_pct,
        "max_drawdown_pct": s.max_drawdown_pct,
        "max_margin_borrowing_pct": s.max_margin_borrowing_pct,
        "_all_are": "fractions of TOTAL account equity, not of the sleeve",
        "_kill_switches_HALT_they_do_not_sell": (
            "max_daily_loss_pct and max_drawdown_pct stop trading. They "
            "never liquidate. Nothing in this system reduces exposure "
            "automatically except the position guards."
        ),
        "_where_limits_live": (
            ".env is the single source for these numbers. config/risk.yaml "
            "was never loaded and was removed on 2026-09-23."
        ),
    }

    ratchet_floor = _env_f("GUARD_TRAIL_FLOOR", None)
    ratchet_tighten = _env_f("GUARD_TRAIL_TIGHTEN", None)
    ratchet_on = (
        ratchet_floor is not None
        and ratchet_tighten is not None
        and 0.0 < ratchet_floor < 1.0
        and ratchet_tighten > 0.0
    )
    out["position_guards"] = {
        "enabled": guards_enabled(),
        "_what_they_are": (
            "ATR-style TRAILING STOPS. The only mechanism in the system "
            "that exits a position on its own. They apply to EVERY position "
            "in the account regardless of who opened it — including "
            "personal holdings. `/hold SYMBOL` is the only exemption."
        ),
        "atr_mult": _env_f("GUARD_ATR_MULT", 3.0),
        "trail_min_pct": _env_f("GUARD_TRAIL_MIN_PCT", 8.0),
        "trail_max_pct": _env_f("GUARD_TRAIL_MAX_PCT", 20.0),
        "_stop_formula": (
            "stop_distance = max(trail_min, min(trail_max, atr_mult x the "
            "symbol's mean absolute daily move)). Measured DOWN FROM THE "
            "HIGH-WATER MARK since entry, not from today's open, and the "
            "stop only ever rises. Most S&P names land on the floor."
        ),
        "conviction_holdings": _os.getenv("GUARD_CONVICTION", "sell"),
        "_conviction_holdings_means": (
            "'sell' = the trailing stop sells them like anything else; 'alert' = it only warns"
        ),
        "take_profit_pct": _env_f("GUARD_TP_PCT", None),
        "profit_ratchet_on": ratchet_on,
        "ratchet_floor": ratchet_floor,
        "ratchet_tighten": ratchet_tighten,
        "_ratchet_meaning": (
            "When on, the stop TIGHTENS as a position gains: "
            "effective = base x max(floor, 1 - tighten x gain). At "
            "floor=0.4/tighten=1.2 a +50% winner sits on 0.4x its base "
            "stop. When off, the trail stays at its full width."
        ),
        "price_sanity_pct": _env_f("GUARD_PRICE_SANITY_PCT", PRICE_SANITY_PCT),
        "_price_sanity_meaning": (
            "Guards refuse to exit when the yfinance quote disagrees with "
            "the broker's own mark by more than this — a split or bad tick "
            "otherwise reads as a crash."
        ),
        "cooldown_hours_per_symbol": 24.0,
        "_after_a_guard_exit": (
            "NOTHING is re-deployed automatically. The cash sits until the "
            "next scheduled cycle. There is no post-stop-out policy."
        ),
    }

    out["execution"] = {
        "order_type": "MARKET",
        "time_in_force": "DAY",
        "_no_algos": (
            "Every order the risk manager builds is a plain market order. "
            "No VWAP, TWAP, limit, mid-price or IBKR Adaptive algo. Only "
            "manual /buy and /sell accept an optional limit price."
        ),
        "long_only": True,
        "_long_only_meaning": (
            "Negative target weights clamp to 0 and sells clamp to the "
            "position net of working orders. The system cannot go short."
        ),
    }

    out["schedule"] = {
        "cycle_cron": _os.getenv("CRON", "(compose default)"),
        "cycle_cron_timezone": _os.getenv("SCHEDULE_TZ", "UTC"),
        "cycle_every_weeks": _os.getenv("CYCLE_EVERY_WEEKS", "1"),
        "_cycle_every_weeks_zero_means": (
            "no scheduled cycle, PM run or committee debate; each happens only when the "
            "operator types the command"
        ),
        "cycle_anchor_date": _os.getenv("CYCLE_ANCHOR_DATE", "(default 2026-10-09)"),
        "agent_pm_runs": (
            "45 minutes before each scheduled cycle (same weeks), and before a manual "
            "/cycle when its last decision is older than 6h"
        ),
        "broker_readiness_check": "1 hour before each scheduled cycle",
        "_all_jobs_live_in_the_runner": (
            "Every scheduled job — snapshots, macro, rotation, historian, "
            "lessons, guards, PM, committee — runs inside the trader "
            "container's scheduler. If no runner is up, NOTHING updates "
            "and /cycle and /pm run write a flag nobody reads."
        ),
    }

    out["approval_gate"] = {
        "require_cycle_approval": s.require_cycle_approval,
        "timeout_seconds": s.cycle_approval_timeout_s,
        "_meaning": (
            "When true the cycle computes the basket, shows it, and waits "
            "for /approve, /approve N, /approve only SYM, /approve all "
            "except SYM, /approve flat or /reject. The two filtered forms "
            "are rebuilt through risk and need a separate exact-plan "
            "confirmation. No reply within the timeout auto-REJECTS — it "
            "never auto-submits. /pick remains a distinct equal-weight "
            "replacement basket."
        ),
    }

    try:
        from trading.runtime.mode import read_mode

        st = read_mode(Path(state_dir) / "mode.json")
        out["operator_mode"] = {
            "mode": st.mode.value,
            "set_by": st.set_by,
            "set_at": st.set_at,
            "_meaning": (
                "bull/neutral pass through. defense/bear scale the whole "
                "book down. flatten zeroes all targets. Applies to the PM "
                "sleeve as well as the mechanical strategy."
            ),
        }
    except Exception:
        out["operator_mode"] = {"mode": "unknown"}

    try:
        from trading.runner.holds import load_holds

        held = sorted(load_holds(Path(state_dir)))
        out["holds"] = {
            "symbols": held,
            "_meaning": (
                "Pinned symbols. The cycle will neither sell NOR buy them — "
                "frozen in both directions — and the guards skip them. "
                "Manual /buy /sell /close /flatten still work. A hold on a "
                "symbol you do not own blocks the system ever opening it."
            ),
        }
    except Exception:
        out["holds"] = {"symbols": []}

    return out


def operating_manual() -> dict[str, Any]:
    """How to operate the system — the sequences, in order.

    Mirrors ``Cycle._run_inner``. Kept next to ``config_now`` so the
    copilot can answer "how do I refresh the PM" with the actual order of
    operations rather than a plausible guess.
    """
    return {
        "what_a_cycle_does_in_order": [
            "1. Load the universe (~503 S&P symbols) and refresh prices from yfinance (~2 min)",
            "1c. Add the PM's own picks so its off-universe ETFs are priceable",
            "3. Fetch the broker account snapshot",
            "4. Intraday kill switches (daily loss, drawdown) — halts, never sells",
            "5. Mechanical strategy weights, scaled by STRATEGY_SLEEVE_PCT",
            "6b. Operator mode overlay on the strategy weights",
            "7c. Merge the Agent PM's targets, scaled by sleeve %, dollar cap and mode",
            "8. Risk manager: target weights -> per-name delta orders, all caps applied",
            "8d. Approval gate if REQUIRE_CYCLE_APPROVAL — shows the basket and waits",
            "9. Submit under the execution lock, then reconcile fills",
        ],
        "refresh_the_pm_and_trade": [
            "/pm run   — convenes the PM; it reassesses and writes a NEW decision (~1 min)",
            "/pm       — read what it decided",
            "/cycle    — turns that decision into orders (~4 min; refuses a decision older than AGENT_PM_SIGNAL_MAX_AGE_H)",
        ],
        "_pm_run_first": (
            "/cycle ALONE re-trades the EXISTING decision. It does not ask "
            "the PM to think again. /pm run is what makes it reassess."
        ),
        "_committee_is_separate": (
            "/committee is the multi-agent debate that feeds context. It is "
            "not required before /pm run and does not itself decide trades."
        ),
        "stopping_and_starting": {
            "stand_down": "docker compose stop trader-live — a stopped container is unambiguous",
            "halt": "/halt stops NEW trading. It does NOT close positions and does NOT flatten.",
            "exit_everything": "/flatten — the only command that liquidates",
            "resume": "/resume clears the halt",
        },
        "arming_order_matters": [
            "Gateway to LIVE mode FIRST",
            "THEN point STATE_DIR at the live directory",
            "The reverse order wrote paper equity into the live kill-switch baseline on 2026-08-07 and halted the account at -91.82%. State dirs are now stamped and a mismatched runner refuses to start.",
        ],
    }


def operator_interface(state_dir: Path) -> dict[str, Any]:
    """How to TALK to the desk — which door a typed message goes through.

    ``config_now`` taught the copilot the STATE of the desk. This teaches
    it the RULES OF THE INTERFACE, which is a different kind of ignorance
    and a worse one: asked "how do I make you remember I'm long-term
    bullish on TSLA", the copilot had no evidence that mandates expire,
    that tone sets strength, or that /lesson exists — so it could only
    decline or guess.

    Every number and word here is read from ``copilot.mandates`` at call
    time rather than restated. A hand-written copy of the strength
    vocabulary would drift the first time a pattern was added, and the
    copilot would confidently coach the operator into phrasing that no
    longer grades the way it says.
    """
    out: dict[str, Any] = {
        "_read_this_first": (
            "A typed message goes through exactly ONE of four doors, decided "
            "by its shape, not by intent. Getting the door wrong is the most "
            "common reason an instruction has no effect."
        ),
        "four_doors": [
            "1. Starts with '/' -> a COMMAND. Deterministic code. Commands can change their own defined state immediately; a desk-change proposal is the only non-command path that persists, and it still cannot apply until approved.",
            "2. A recognised free-text request to show or change the operator watchlist or an operator lesson -> a DESK-CHANGE PROPOSAL. It changes nothing until the operator approves that exact proposal; it never reaches trading execution.",
            "3. Other free text that parses as an instruction -> stored as a MANDATE for the next run. It never reaches the copilot, so there is no conversational reply, just a confirmation.",
            "4. Anything else -> the COPILOT (me). Read-only. I answer and the statement persists NOWHERE.",
        ],
        "_opinions_do_not_persist": (
            "This is the trap. 'I'm bullish on TSLA' is door 4: it has no "
            "instruction verb and no forward marker, so it is answered and "
            "forgotten. Only a command or a recognised instruction survives "
            "the conversation. Earlier chat turns are never evidence."
        ),
        "_the_copilot_cannot_act": (
            "I cannot place an order, set a hold, or change a trading setting "
            "— a test fails the build if this package so much as imports an "
            "execution path. The Telegram router can stage a recognised "
            "watchlist or operator-lesson proposal, but it cannot apply one "
            "without the operator's exact approval."
        ),
    }

    try:
        from trading.copilot import mandates as _m

        strengths: dict[str, list[str]] = {}
        for strength, pattern in _m._STRENGTH_PATTERNS:
            phrase = pattern.replace(r"\b", "").replace("(?:", "(").replace("'?", "'")
            strengths.setdefault(strength, []).append(phrase)
        out["how_a_mandate_is_graded"] = {
            "_by_tone_not_by_flag": (
                "Strength is read from the operator's phrasing. Unrecognised "
                "phrasing defaults to SOFT on purpose: he can always restate "
                "more firmly, but cannot un-buy a position taken on a misread."
            ),
            "trigger_phrases_by_strength": strengths,
            "what_each_strength_does": {
                "strong": "The desk acts on it unless there is a concrete reason not to.",
                "medium": "The desk weighs it seriously and reports back if it declines.",
                "soft": "The desk considers it and may drop it.",
            },
            "_fixing_a_misread": "/harden <id> or /soften <id>; /mandates to review; /mandates drop <id>",
            "_note_consider_is_soft": (
                "'consider X next round' grades SOFT — it may be dropped "
                "silently. To actually move the book, phrase it strongly: "
                "'I want X in the book next run'."
            ),
        }
        out["mandates_expire"] = {
            "default_ttl_days": _m.DEFAULT_TTL_DAYS,
            "_meaning": (
                f"A mandate is deleted after {_m.DEFAULT_TTL_DAYS} days. It is a "
                "nudge for the next run or two, NOT a standing belief. A "
                "request to remember something 'always', 'permanently' or "
                "'long term' CANNOT be expressed as a mandate — say so and "
                "point at /lesson instead."
            ),
        }
        out["_mandates_cannot_lift_a_limit"] = (
            "Mandates are advisory. They reach the PM as context, but every "
            "position, cluster and gross cap still binds afterwards."
        )
    except Exception:
        out["how_a_mandate_is_graded"] = {"unavailable": True}

    out["which_tool_for_which_intent"] = {
        "ask a question": "just type it — read-only, nothing persists",
        "nudge the next run": "plain text with a forward marker, e.g. 'consider ASML next round' (soft)",
        "make the next run act": "'I want ASML in the book next run' (strong)",
        "a DURABLE belief": (
            "/lesson <statement> — stages a tone-graded proposal: a firm "
            "instruction will land as ESTABLISHED and reach every agent from "
            "the next cycle; softer phrasing will land as a CANDIDATE. The "
            "operator must approve the exact proposal first."
        ),
        "track a research name": (
            "say 'add NVDA to our watchlist' or use /watchlist add NVDA. "
            "The bot stages a change that applies once approved; "
            "it does not add a tradable universe member or place an order. "
            "On a conviction desk the agents look at these names first, and one that is ready by "
            "the rules is checked before any other and can then become a proposed purchase. "
            "/watchlist undo stages an approval-bound reversal of the last change."
        ),
        "stop a position being sold": (
            "/hold <SYMBOL> — a hard mechanical block, checked before every "
            "sell including the position guards. /unhold to release. This is "
            "the mechanical half of 'keep it long term'; /lesson is the "
            "reasoning half, and they are usually wanted together."
        ),
        "review what is standing": (
            "/watchlist for research names, /mandates for instructions, "
            "/lessons for beliefs, /holds for protected names"
        ),
    }

    try:
        from trading.copilot.mandates import for_context as _for_context

        out["mandates_currently_standing"] = _for_context(Path(state_dir))
    except Exception:
        out["mandates_currently_standing"] = []
    return out
