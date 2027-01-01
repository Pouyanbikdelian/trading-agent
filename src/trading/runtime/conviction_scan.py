"""Daily look for the owner's kind of trade. Free, and it never trades.

Why (2027-01-01). The desk now runs when the owner asks, so a great company
that falls 15% on a Tuesday would go unseen until the next time he happens to
run a cycle. GEN was that trade: a sudden fall on news, bought within days. The
study behind ``agents/conviction.py`` found no cost in waiting up to twenty
sessions after such a drop, so a once-a-day message is early enough.

After the evening price refresh this rebuilds the conviction board from the
local cache, tops up company accounts for the few names that need it, saves the
board for the agents, and sends one message when something is NEW:

* a watchlist name that got cheap (25% below its high), genuinely low (35%) or
  dropped suddenly;
* a best-in-class name after a sudden drop: in full when it qualifies for full
  size, by name only when it does not;
* a holding whose plan has run its course (old high reached, or a year held).

Each is announced once. The weaker "on sale" screen is on ``/board`` but never
pushes. No model is called.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from trading.agents import conviction
from trading.core.logging import logger

STATE_FILENAME = "conviction_scan.json"
SCHEDULE_TIMEZONE = "America/New_York"
SCHEDULE_HOUR = 19  # after the 17:40 price refresh has finished
SCHEDULE_MINUTE = 5
REMEMBER_DAYS = 60
MAX_NEW = 8


def build_board(state_dir: Path, data_dir: Path) -> dict[str, Any]:
    """Today's board from the local price cache, saved for the agents."""
    from trading.core.universes import load_universe
    from trading.runtime.portfolio_stats import _read_close

    def load(symbol: str) -> pd.Series | None:
        series = _read_close(data_dir, symbol)
        return None if series is None else series.iloc[-260:]

    closes: dict[str, pd.Series] = {}
    for instrument in load_universe(os.getenv("UNIVERSE", "sp500")):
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
    return board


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
    for source in ("watchlist", "sudden_drop"):
        for row in board["screens"].get(source) or []:
            # A watchlist name is told again when it goes from cheap to low.
            level = "low" if row["off_52w_high"] <= conviction.DEEP else "cheap"
            stage = level if source == "watchlist" else ""
            key = f"{row['symbol']}:{row.get('drop_date') or 'zone'}:{stage}"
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
        f"{len(board['screens']['sudden_drop'])} in the tested setup"
    )
    return found


# -------------------------------------------------------------------- format


def _row_lines(row: dict[str, Any]) -> list[str]:
    parts = [f"`{row['symbol']}`"]
    if row.get("name"):
        parts[0] += f" {row['name']}"
    if row.get("drop_vs_spy") is not None:
        parts.append(f"{row['drop_vs_spy']:+.0%} vs the S&P around {row['drop_date']}")
    parts.append(f"{-row['off_52w_high']:.0%} below its high")
    if row.get("since_drop") is not None:
        parts.append(f"{row['since_drop']:+.0%} since the drop")
    share = row.get("quality_share")
    misses = ", ".join(row.get("quality_failed") or [])
    quality = (
        "no accounts on file"
        if share is None
        else f"passes {share:.0%} of the quality tests" + (f" (misses {misses})" if misses else "")
    )
    size = (
        "genuinely low"
        if row["full_size"]
        else f"half size at most; genuinely low from {row['buy_zone_below']:,.2f}"
        if row["off_52w_high"] > conviction.DEEP
        else "half size at most"
    )
    return [" · ".join(parts), f"   {quality} · {size}"]


def format_found(found: dict[str, Any]) -> str:
    """The evening message, or '' when there is nothing to say."""
    lines: list[str] = []
    told = [r for r in found["new"] if r["full_size"] or r["source"] == "watchlist"]
    minor = [r for r in found["new"] if r not in told]
    if found["new"]:
        lines.append("🎯 *New on the buy list*")
        for row in told[:MAX_NEW]:
            lines += _row_lines(row)
        if len(told) > MAX_NEW:
            lines.append(f"_and {len(told) - MAX_NEW} more on `/board`_")
        if minor:
            names = ", ".join(f"{r['symbol']} {r['off_52w_high']:.0%}" for r in minor[:12])
            lines.append(f"Also fell, but not low enough or small (half size at most): {names}")
        lines.append(
            "_Cheap and strong on paper. Nobody has checked yet why it fell. "
            "`/check SYM` has Claude look into one company, `/pm run` into all of them. "
            "You have about four weeks: waiting did not cost anything in the past._"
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
    lines = [f"🎯 *Conviction board* · prices of {board['as_of']} · market {board['market_state']}"]
    titles = {
        "watchlist": "*Your watchlist, 25% or more below the high*",
        "sudden_drop": "*Best in class after a sudden drop*",
        "on_sale": "*Best in class, 35% below the high, no sudden drop* (weaker)",
    }
    for source, title in titles.items():
        rows = (board.get("screens") or {}).get(source) or []
        lines += ["", title]
        for row in rows[:MAX_NEW]:
            lines += _row_lines(row)
        if not rows:
            lines.append("  nothing right now")
        elif len(rows) > MAX_NEW:
            lines.append(f"  _and {len(rows) - MAX_NEW} more_")
    waiting = [
        f"{r['symbol']} {r['off_52w_high']:.0%} (from {r['buy_zone_below']:,.0f})"
        for r in board.get("watchlist_status") or []
        if not r.get("setup")
    ]
    if waiting:
        lines += ["", f"*Watchlist, not cheap yet:* {', '.join(waiting)}"]
    for warning in [*(board.get("warnings") or []), board.get("unavailable")]:
        if warning:
            lines.append(f"⚠️ _{warning}_")
    return "\n".join(lines)
