"""Are the agents any good? The same question, asked fairly.

What was wrong (found 2027-01-01). ``MemoryStore.calibration`` scored every
call on the absolute move, and "flat" only counted as right within half a
percent. By luck alone that is right about one time in five for SPY over a
week and one in twelve for a stock over two. So an agent that kept saying
"flat" scored 30% and looked broken, an agent that named a stock was scored on
what the whole market did, and the same call repeated on three days counted
three times.

The rules here:

* A **stock call** is right when the stock beats SPY ("up") or trails it
  ("down") over the call's own horizon. A coin flip scores 50%.
* A **market call** (SPY and friends) is kept apart. It can be right, but it
  does not help pick a company.
* **"Flat" is no call.** It is counted, never scored.
* The same agent repeating the same call within a week is **one** call.
* **Recent calls count most** (half weight after 60 days), and calls made in a
  market like today's count double. Markets change, and an agent can be good in
  one kind and poor in another: the owner's point, and the reason for this.
* **A hot streak is pulled back towards 50%** until there are enough calls, and
  an agent's influence is held between 0.5x and 1.5x. Six right in a row
  happens to one coin-flipper in sixty-four.

Everything is computed from stored predictions and cached prices when asked,
so the whole history is re-scored with no migration and nothing is rewritten.
"""

from __future__ import annotations

from bisect import bisect_right
from datetime import datetime, timedelta, timezone
from math import sqrt
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from trading.core.logging import logger

HALF_LIFE_DAYS = 60.0
OTHER_MARKET_WEIGHT = 0.5
REPEAT_DAYS = 7
#: Calls' worth of doubt every agent starts with.
PRIOR_CALLS = 10.0
INFLUENCE_RANGE = (0.5, 1.5)
MIN_CALLS = 20
#: Two-sided 95%: with eight agents a looser line would condemn one by luck.
Z = 1.96

# fmt: off
MARKET_SUBJECTS = frozenset({
    "SPY", "QQQ", "IWM", "DIA", "VOO", "VTI", "SPX", "NDX", "RUT", "VIX", "^VIX", "^GSPC", "^NDX",
    "TLT", "IEF", "GLD", "USO", "UUP", "HYG", "LQD", "PORTFOLIO", "MARKET",
})
# fmt: on


class _Spy:
    """SPY's close and market state per finished session, looked up by date."""

    def __init__(self, series: pd.Series) -> None:
        self._series = series
        self._days = [label.date() for label in series.index]
        self._states: dict[int, str] = {}

    def _position(self, when: datetime) -> int | None:
        """The last session finished at ``when``, from SPY's own dates.

        The exchange calendar says the same thing at 30ms a question, which
        made a year of predictions take most of a minute.
        """
        local = when.astimezone(ZoneInfo("America/New_York"))
        last_day = local.date() if local.hour >= 16 else local.date() - timedelta(days=1)
        i = bisect_right(self._days, last_day) - 1
        # Past the end of the cache the session is not "the last one we have".
        fresh = i >= 0 and (last_day - self._days[i]).days <= 4
        return i if fresh else None

    def move(self, start: datetime, end: datetime) -> float | None:
        a, b = self._position(start), self._position(end)
        if a is None or b is None:
            return None
        return float(self._series.iloc[b]) / float(self._series.iloc[a]) - 1.0

    def state(self, when: datetime) -> str:
        """What the market looked like to someone deciding at ``when``."""
        from trading.agents.conviction import market_state

        i = self._position(when)
        if i is None:
            return "unknown"
        if i not in self._states:
            self._states[i] = market_state(self._series.iloc[: i + 1])
        return self._states[i]


def _graded_calls(mem: Any) -> list[dict[str, Any]]:
    rows = mem.conn.execute(
        """SELECT ts, due_ts, agent, subject, direction, realized_move
           FROM predictions WHERE graded_ts IS NOT NULL AND realized_move IS NOT NULL
           ORDER BY ts"""
    ).fetchall()
    return [dict(r) for r in rows]


def agent_scorecard(mem: Any, data_dir: Path, *, asof: datetime | None = None) -> dict[str, Any]:
    """Every agent's record, best influence first. Needs SPY in the cache."""
    from trading.agents.conviction import market_state
    from trading.runtime.portfolio_stats import _read_close

    now = asof or datetime.now(tz=timezone.utc)
    bench = _read_close(Path(data_dir), "SPY")
    if bench is None or len(bench) < 5:
        return {"ok": False, "reason": "no SPY prices in the cache", "agents": []}
    spy = _Spy(bench)
    today = market_state(bench)

    agents: dict[str, dict[str, Any]] = {}
    last_call: dict[tuple[str, str, str], float] = {}
    for row in _graded_calls(mem):
        a = agents.setdefault(
            row["agent"],
            {"calls": [], "market": [], "no_view": 0, "repeats": 0},
        )
        if row["direction"] not in ("up", "down"):
            a["no_view"] += 1
            continue
        key = (row["agent"], row["subject"], row["direction"])
        if row["ts"] - last_call.get(key, float("-inf")) < REPEAT_DAYS * 86400:
            a["repeats"] += 1
            continue
        last_call[key] = row["ts"]
        sign = 1.0 if row["direction"] == "up" else -1.0
        if str(row["subject"]).upper() in MARKET_SUBJECTS:
            a["market"].append(sign * float(row["realized_move"]))
            continue
        made = datetime.fromtimestamp(row["ts"], tz=timezone.utc)
        due = datetime.fromtimestamp(row["due_ts"], tz=timezone.utc)
        benchmark = spy.move(made, due)
        if benchmark is None:
            continue
        state = spy.state(made)
        weight = 0.5 ** (max(0.0, (now - made).days) / HALF_LIFE_DAYS)
        if "unknown" not in (state, today) and state != today:
            weight *= OTHER_MARKET_WEIGHT
        a["calls"].append((sign * (float(row["realized_move"]) - benchmark), weight))

    rows = [_row(name, a) for name, a in agents.items()]
    rows.sort(key=lambda r: (-r["influence"], r["agent"]))
    return {"ok": True, "market_state": today, "agents": rows}


def _row(name: str, a: dict[str, Any]) -> dict[str, Any]:
    gains = [g for g, _w in a["calls"]]
    weights = [w for _g, w in a["calls"]]
    total = sum(weights)
    right = sum(w for g, w in a["calls"] if g > 0)
    shrunk = (right + PRIOR_CALLS * 0.5) / (total + PRIOR_CALLS)
    low, high = INFLUENCE_RANGE
    effective = total**2 / sum(w * w for w in weights) if weights else 0.0
    # The verdict uses the plain record: weighting picks who to listen to
    # now, it must not decide who gets dropped.
    n = len(gains)
    rate = sum(g > 0 for g in gains) / n if n else None
    margin = Z * sqrt(0.25 / n) if n else 1.0
    if n < MIN_CALLS or rate is None:
        verdict = "too few calls"
    elif rate - margin > 0.5:
        verdict = "helps"
    elif rate + margin < 0.5:
        verdict = "hurts"
    else:
        verdict = "no edge shown"
    market = a["market"]
    return {
        "agent": name,
        "stock_calls": n,
        "right_vs_spy": None if rate is None else round(rate, 3),
        "average_gain_vs_spy": round(sum(gains) / n, 4) if n else None,
        "recent_right": round(right / total, 3) if total else None,
        "effective_recent_calls": round(effective, 1),
        "influence": round(min(high, max(low, 1.0 + 4.0 * (shrunk - 0.5))), 2),
        "verdict": verdict,
        "market_calls": len(market),
        "market_right": round(sum(m > 0 for m in market) / len(market), 3) if market else None,
        "no_view": a["no_view"],
        "repeats_ignored": a["repeats"],
    }


def for_prompt(mem: Any, data_dir: Path) -> list[dict[str, Any]]:
    """The table the PM and the manager weigh takes by.

    Falls back to the raw table, never to nothing: a decision should not
    stop because the price cache lacks SPY.
    """
    try:
        card = agent_scorecard(mem, data_dir)
        if card["ok"] and card["agents"]:
            return list(card["agents"])
    except Exception:
        logger.bind(component="memory").exception("fair scorecard failed; using the raw table")
    return list(mem.calibration())


def format_scorecard(card: dict[str, Any], *, active: tuple[str, ...] = ()) -> list[str]:
    """Telegram lines. Agents that are switched off are marked."""
    if not card.get("ok"):
        return [f"*Agents:* not scored yet, {card.get('reason')}."]
    if not card["agents"]:
        return ["*Agents:* no graded calls yet."]
    lines = [
        "*Agents: stock calls against SPY* (50% is a coin flip)",
        f"_Market now: {card['market_state']}. Influence favours recent calls in a market like this._",
    ]
    for r in card["agents"]:
        off = " · off" if active and r["agent"] not in active else ""
        name = r["agent"].replace("_", " ")
        if not r["stock_calls"]:
            lines.append(f"  `{name:<14}` no stock calls{off}")
            continue
        lines.append(
            f"  `{name:<14}` {r['right_vs_spy']:.0%} right of {r['stock_calls']} · "
            f"{r['average_gain_vs_spy']:+.1%} a call · {r['influence']:.2f}x · {r['verdict']}{off}"
        )
    silent = sum(r["no_view"] for r in card["agents"])
    market = sum(r["market_calls"] for r in card["agents"])
    lines.append(
        f"_Not scored: {silent} 'flat' calls and {market} calls on the whole market, "
        "which don't help pick a company._"
    )
    return lines
