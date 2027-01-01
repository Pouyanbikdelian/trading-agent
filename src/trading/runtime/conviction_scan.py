"""Daily look for the owner's kind of trade. Free, and it never trades.

Why (2027-01-01). The desk now runs when the owner asks, so a strong company
that is beaten down and ready to rebound would go unseen until the next time he
happens to run a cycle.

After the evening price refresh this rebuilds the conviction board from the
local cache, tops up company accounts for the few names that need it, saves the
board for the agents, and sends one message when something is NEW:

* a company that became ready to buy, of any of the three kinds, and again when
  it is heavily beaten down (half its price gone);
* a holding whose plan has run its course (old high reached, or its time is up).

Each is announced once. ``/board`` shows the whole list, including what the
owner's other watchlist names are still waiting for, and the stocks with big
demand that are only bought in a normal market. No model is called.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from trading.agents import conviction, market_plan
from trading.core.logging import logger
from trading.runtime import rule_record

STATE_FILENAME = "conviction_scan.json"
SCHEDULE_TIMEZONE = "America/New_York"
SCHEDULE_HOUR = 19  # after the 17:40 price refresh has finished
SCHEDULE_MINUTE = 5
REMEMBER_DAYS = 60
MAX_NEW = 8
#: Index members whose accounts are looked up per evening until all are known.
LEARN_PER_DAY = 60


def build_board(state_dir: Path, data_dir: Path) -> dict[str, Any]:
    """Today's board from the local price cache, saved for the agents."""
    from trading.core.universes import load_universe
    from trading.runtime.portfolio_stats import _read_close

    def load(symbol: str) -> pd.Series | None:
        series = _read_close(data_dir, symbol)
        return None if series is None else series.iloc[-260:]

    closes: dict[str, pd.Series] = {}
    names = load_universe(os.getenv("UNIVERSE", "sp500"))
    _learn_sizes(data_dir, [i.symbol.upper() for i in names])
    for instrument in names:
        series = load(instrument.symbol)
        if series is not None and not series.empty:
            closes[instrument.symbol.upper()] = series
    board = conviction.assemble_board(
        state_dir,
        closes=closes,
        load=load,
        fundamentals_path=Path(data_dir) / "fundamentals.parquet",
        refresh=True,
    )
    conviction.save_board(state_dir, board)
    if not board.get("unavailable"):
        _keep_score(state_dir, data_dir, board, closes, load("SPY"))
    return board


def _learn_sizes(data_dir: Path, members: list[str]) -> None:
    """Look up index members nobody has asked about yet, a few every evening.

    A solid winner is recognised by what it is worth, and on the day this was
    written most index members had no accounts on file.
    """
    from trading.data.fundamentals_source import ensure_fundamentals, read_fundamentals_cache

    path = Path(data_dir) / "fundamentals.parquet"
    try:
        known = read_fundamentals_cache(path)
        first = [s for s in conviction.LARGEST if s in members]
        unknown = [s for s in dict.fromkeys([*first, *members]) if s not in known]
        if unknown:
            ensure_fundamentals(path, unknown[:LEARN_PER_DAY], budget_s=120)
    except Exception:
        logger.bind(component="conviction_scan").exception("company sizes not updated")


def _keep_score(
    state_dir: Path,
    data_dir: Path,
    board: dict[str, Any],
    closes: dict[str, pd.Series],
    bench: pd.Series | None,
) -> None:
    """Write down tonight's cases for ``/rule``. Never costs the board."""
    from trading.data.fundamentals_source import read_fundamentals_cache
    from trading.memory.store import MemoryStore

    if bench is None:
        return
    try:
        funds = read_fundamentals_cache(Path(data_dir) / "fundamentals.parquet")
        market = market_plan.current(state_dir).phase
        tonight = rule_record.cases(board, closes, bench, funds, market=market)
        mem = MemoryStore(Path(state_dir) / "memory")
        try:
            added = sum(
                rule_record.record(mem, origin, picked=picked, passed=passed, market=market)
                for origin, (picked, passed) in tonight.items()
            )
        finally:
            mem.close()
        logger.bind(component="conviction_scan").info(f"{added} new case(s) for the rules' record")
    except Exception:
        logger.bind(component="conviction_scan").exception("the rules' record was not updated")


def monthly_report(state_dir: Path, *, now: datetime | None = None) -> str:
    """``/rule`` as a message, once a month and only when there is a result."""
    from trading.memory.store import MemoryStore

    now = now or datetime.now(tz=timezone.utc)
    announced, key = _load(state_dir), f"rule:{now:%Y-%m}"
    if key in announced:
        return ""
    mem = MemoryStore(Path(state_dir) / "memory")
    try:
        if not any(rule_record.results(mem, o, least_days=63) for o in rule_record.TITLES):
            return ""
        text = rule_record.format_report(mem)
    finally:
        mem.close()
    _save(state_dir, {**announced, key: now.isoformat()}, now)
    return text


def _load(state_dir: Path) -> dict[str, str]:
    try:
        raw = json.loads((Path(state_dir) / STATE_FILENAME).read_text())
        return {str(k): str(v) for k, v in raw["announced"].items()}
    except (OSError, ValueError, KeyError, AttributeError):
        return {}


def _save(state_dir: Path, announced: dict[str, str], now: datetime) -> None:
    path = Path(state_dir) / STATE_FILENAME
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
    with os.fdopen(fd, "w") as f:
        json.dump({"last_scan": now.isoformat(), "announced": announced}, f, indent=1)
    os.replace(tmp, path)


def whats_new(
    board: dict[str, Any], state_dir: Path, *, now: datetime | None = None
) -> dict[str, Any]:
    """Compare the board with what was already announced."""
    from trading.agents.company_check import load_check

    now = now or datetime.now(tz=timezone.utc)
    cutoff = (now - timedelta(days=REMEMBER_DAYS)).isoformat()
    announced = {k: t for k, t in _load(state_dir).items() if t >= cutoff}
    fresh: list[dict[str, Any]] = []
    for source in conviction.SOURCES:
        for row in board["screens"].get(source) or []:
            # The same company near its high, after a fall and at half price is three stories.
            why = "momentum" if row["setup"] == "momentum" else ""
            why = "heavy" if row["off_52w_high"] <= conviction.HEAVY else why
            key = f"{row['symbol']}:ready:{why}"
            if key not in announced:
                fresh.append(row)
                announced[key] = now.isoformat()
    due: list[dict[str, Any]] = []
    rows = conviction.board_rows(board)
    live = conviction.live_positions(state_dir)
    for symbol, record in conviction.load_book(state_dir).items():
        price = (rows.get(symbol) or {}).get("last")
        if live is not None and symbol not in live:
            continue
        reason = conviction.exit_reason(record, load_check(state_dir, symbol), price, now)
        key = f"{symbol}:plan:{(reason or '').split('(')[0].split(':')[0].strip()}"
        if reason and key not in announced:
            due.append({"symbol": symbol, "reason": reason, "price": price, **record})
            announced[key] = now.isoformat()
    _save(state_dir, announced, now)
    return {"new": fresh, "due": due}


def run(state_dir: Path, data_dir: Path, *, now: datetime | None = None) -> dict[str, Any]:
    board = build_board(Path(state_dir), Path(data_dir))
    if board.get("unavailable"):
        logger.bind(component="conviction_scan").warning(f"no board: {board['unavailable']}")
        return {"new": [], "due": [], "unavailable": board["unavailable"]}
    found = whats_new(board, Path(state_dir), now=now)
    logger.bind(component="conviction_scan").info(
        f"{len(found['new'])} new, {len(found['due'])} plan(s) due, "
        f"{sum(map(len, board['screens'].values()))} ready to buy"
    )
    return found


# -------------------------------------------------------------------- format


WHEN = {
    "dip": "on a dip, no signal needed",
    "oversold": "extreme selling in the last two weeks",
    "rising": "already rising again",
    "momentum": "near its high and rising",
}


def _row_lines(row: dict[str, Any]) -> list[str]:
    parts = [f"`{row['symbol']}`" + (f" {row['name']}" if row.get("name") else "")]
    parts.append(conviction.KINDS[row["kind"]])
    parts.append(f"{-row['off_52w_high']:.0%} below its high")
    if row.get("rebound_power") is not None:
        parts.append(f"rebound power {row['rebound_power']:.1f}")
    lines = [" · ".join(parts)]
    share, misses = row.get("quality_share"), ", ".join(row.get("quality_failed") or [])
    detail = [WHEN[row["setup"]]] if row["setup"] else []
    detail.append(
        "no accounts on file"
        if share is None
        else f"passes {share:.0%} of the quality tests" + (f" (misses {misses})" if misses else "")
    )
    if row.get("sales_growth") is not None:
        detail.append(f"sales {row['sales_growth']:+.0%}")
    if row["setup"] == "momentum":
        detail.append(f"{row['ret_6m']:+.0%} in six months")
    lines.append("   " + " · ".join(detail))
    marks = [f"{k} {row[k]:,.2f}" for k in ("support", "resistance") if row.get(k)]
    if marks:
        lines.append(f"   last turned at: {', '.join(marks)} (now {row['last']:,.2f})")
    return lines


def format_found(found: dict[str, Any], plan: market_plan.Plan | None = None) -> str:
    """The evening message, or '' when there is nothing to say."""
    lines: list[str] = []
    if found["new"]:
        lines.append("🎯 *New on the list: ready to buy by the rules*")
        for row in found["new"][:MAX_NEW]:
            lines += _row_lines(row)
        if len(found["new"]) > MAX_NEW:
            lines.append(f"_and {len(found['new']) - MAX_NEW} more on `/board`_")
        if plan is not None:
            lines += ["", f"*Market: {plan.title}.* {plan.do.format(fund=market_plan.fund_name())}"]
        lines.append(
            "_Nobody has checked yet why it fell. `/check SYM` has Claude look into one company, "
            "`/cycle` into all of them, and then you decide._"
        )
    if found["due"]:
        lines += ([""] if lines else []) + ["📌 *A plan has run its course*"]
        for item in found["due"]:
            gain = (
                f", {item['price'] / item['entry_price'] - 1:+.0%} since you bought"
                if item.get("price") and item.get("entry_price")
                else ""
            )
            lines.append(f"`{item['symbol']}`: {item['reason']}{gain}")
        lines.append("_The plan says sell. `/cycle` proposes it, or `/sell SYM all` by hand._")
    return "\n".join(lines)


def format_board(board: dict[str, Any] | None) -> str:
    """``/board``: the whole list, from disk, free."""
    if board is None:
        return "No board yet. It is built every weekday evening after the price refresh."
    lines = [f"🎯 *Board* · prices of {board.get('as_of', 'an unknown day')}"]
    titles = {
        "watchlist": "*Ready, from your watchlist*",
        "agents": "*Ready, named by the agents*",
        "solid": "*Ready, solid winners*",
        "fallen": "*Ready, after a hard fall*",
        "momentum": "*Ready, big demand near the high*",
    }
    for source, title in titles.items():
        rows = (board.get("screens") or {}).get(source) or []
        lines += ["", title]
        for row in rows[:MAX_NEW]:
            lines += _row_lines(row)
        if not rows:
            lines.append("  nobody right now")
        elif len(rows) > MAX_NEW:
            lines.append(f"  _and {len(rows) - MAX_NEW} more_")
    later = board.get("when_normal") or []
    if later:
        names = ", ".join(
            f"`{r['symbol']}` {r['ret_6m']:+.0%}, power {r['rebound_power']:.1f}"
            for r in later[:MAX_NEW]
        )
        lines += [
            "",
            "*Big demand near the high, bought only in a normal market*",
            f"  {names}",
            "  _Six-month rise and rebound power. Bought in a nervous market, such stocks made "
            "+3% in a year, the Nasdaq +17%._",
        ]
    waiting = [r for r in board.get("watchlist_status") or [] if not r.get("setup")]
    if waiting:
        lines += ["", "*Your watchlist, not ready yet. What is missing:*"]
        lines += [
            f"`{r['symbol']}` {r['off_52w_high']:.0%}: {', '.join(r.get('waiting_for') or [])}"
            for r in waiting
        ]
    lines += [
        "",
        "_Rebound power: how many times as much the stock rises as the S&P, on days the S&P "
        f"rises. Under {conviction.POWER}, fallen companies did worse than the Nasdaq. "
        "Support and resistance are for your own judgement, they did not help in the test._",
    ]
    for warning in [*(board.get("warnings") or []), board.get("unavailable")]:
        if warning:
            lines.append(f"⚠️ _{warning}_")
    return "\n".join(lines)
