"""Event odds: what money says about wars, tariffs and the Fed. Free, read-only.

Why (2027-01-01). The owner pointed out that some shocks are in the air before
they happen, and asked to hear about them. A feeling is hard to code, but
people bet real money on exactly these questions. On 30-31 December 2026 the
Polymarket odds that the US-Iran ceasefire would last another day fell from 93%
to 7% within 24 hours, before most front pages had changed.

What it does. Every half hour it reads Polymarket's public data (no key, no
account, no bets), keeps questions that could move the whole market and have
real money behind them, and sends a message when:

* the odds moved 20 points or more in a day; or
* an attack, a war or the end of a ceasefire becomes likely: 70% or more.

One message per story, and another only when it moves on.

What it does not claim. Nobody has shown that such odds time the stock market.
Across some two dozen shocks since the Second World War the S&P lost about 1%
on the first day on average, and a news-based index of geopolitical risk does
not predict returns. Oil, defence and airlines react more. So the message is a
heads-up to look, and it says so. The tested market alerts live in
``runtime/market_signal.py``.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from trading.core.logging import logger

STATE_FILENAME = "event_odds.json"
URL = "https://gamma-api.polymarket.com/markets"
TIMEOUT_S = 20.0

MOVE = 0.20  #: change in a day worth a message
BIG_MOVE = 0.40  #: ... worth one in the middle of the night
LIKELY = 0.70  #: a conflict this probable is worth a message without any move
LIKELY_RESET = 0.50  #: ... and may be told again once it has been below this
MIN_VOLUME = 50_000.0  #: dollars traded in 24 hours
MIN_LIQUIDITY = 15_000.0
MAX_DAYS_OUT = 75
REPEAT_HOURS = 48.0

FetchFn = Callable[[], list[dict[str, Any]]]

_WORSE = (
    r"strikes?|attacks?|invades?|invasion|war|military|missiles?|blockade|nuclear|troops|"
    r"assassinat\w+|coup|martial law|emergency|shutdown|default|tariffs?|sanctions?|"
    r"rate hike|hikes? rates|increase interest rates|raises? rates|close[sd]?"
)
_BETTER = r"ceasefire|peace|truce|deal|agreement|talks|reopen\w*|rate cut|cuts? rates|decrease interest rates|lifted"
#: Questions where a high level matters by itself. A rate decision at 90% is
#: priced in and expected; an attack at 70% is not an ordinary day.
_CONFLICT = re.compile(
    r"\b(strikes?|attacks?|invades?|invasion|war|missiles?|blockade|nuclear|troops|assassinat\w+|"
    r"coup|martial law|ceasefire|truce|peace)\b",
    re.IGNORECASE,
)
_TOPIC = re.compile(
    rf"\b({_WORSE}|{_BETTER}|iran|israel|hormuz|china|taiwan|russia|ukraine|nato|north korea|"
    r"fed|fomc|powell|opec|oil|recession|debt ceiling)\b",
    re.IGNORECASE,
)
#: Sport, films and coins use the same words ("the deal", "attack", "close above").
_OFF_TOPIC = re.compile(
    r"\b(bitcoin|btc|ethereum|eth|solana|xrp|crypto|vs\.?|game|match|cup|league|season|album|"
    r"movie|episode|box office|tweets?|posts?|mentions?|say\b.*\bduring|up or down|nba|nfl|ufc|"
    r"elections?|nominee|primary)\b",
    re.IGNORECASE,
)
_DATES = re.compile(
    r"\b(by|on|before|in|through|until|from|after)?\s*(january|february|march|april|may|june|july|"
    r"august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)"
    r"\b\.?|\b\d{1,4}(st|nd|rd|th)?\b|[?,.]",
    re.IGNORECASE,
)


def _fetch() -> list[dict[str, Any]]:
    import httpx

    out: list[dict[str, Any]] = []
    for offset in (0, 100):
        resp = httpx.get(
            URL,
            params={
                "closed": "false",
                "active": "true",
                "order": "volume24hr",
                "ascending": "false",
                "limit": "100",
                "offset": str(offset),
            },
            timeout=TIMEOUT_S,
        )
        resp.raise_for_status()
        out.extend(resp.json())
    return out


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def story_of(question: str) -> str:
    """The question without its dates, so six deadlines make one story."""
    return re.sub(r"\s+", " ", _DATES.sub(" ", question.lower())).strip()


def read_markets(raw: list[dict[str, Any]], now: datetime) -> list[dict[str, Any]]:
    """Yes/no questions that could move the whole market, with real money in them."""
    out = []
    for m in raw:
        question = str(m.get("question") or "")
        if not _TOPIC.search(question) or _OFF_TOPIC.search(question):
            continue
        try:
            outcomes, prices = (
                json.loads(v) if isinstance(v, str) else v
                for v in (m["outcomes"], m["outcomePrices"])
            )
            ends = datetime.fromisoformat(str(m["endDate"]).replace("Z", "+00:00"))
        except (KeyError, TypeError, ValueError):
            continue
        if [str(o).lower() for o in outcomes or []] != ["yes", "no"]:
            continue
        volume, liquidity = _number(m.get("volume24hr")), _number(m.get("liquidity"))
        if (
            volume < MIN_VOLUME
            or liquidity < MIN_LIQUIDITY
            or not now < ends < now + timedelta(days=MAX_DAYS_OUT)
        ):
            continue
        yes, change = _number(prices[0]), _number(m.get("oneDayPriceChange"))
        out.append(
            {
                "question": question,
                "story": story_of(question),
                "yes": round(yes, 3),
                "was": round(min(1.0, max(0.0, yes - change)), 3),
                "change": round(change, 3),
                "volume": round(volume),
                "ends": ends.date().isoformat(),
            }
        )
    return sorted(out, key=lambda m: (-abs(m["change"]), -m["volume"]))


def direction(market: dict[str, Any]) -> str:
    """``worse``, ``calmer`` or ``unclear``: a falling ceasefire is a rising war."""
    q = market["question"]
    good = bool(re.search(rf"\b({_BETTER})\b", q, re.IGNORECASE))
    bad = bool(re.search(rf"\b({_WORSE})\b", q, re.IGNORECASE))
    if good == bad and not good:
        return "unclear"
    up = market["change"] > 0
    return "calmer" if up == good else "worse"


def danger(market: dict[str, Any]) -> float | None:
    """How likely the bad outcome of a conflict question is, or None."""
    q = market["question"]
    if not _CONFLICT.search(q):
        return None
    good = bool(re.search(rf"\b({_BETTER})\b", q, re.IGNORECASE))
    yes = float(market["yes"])
    return 1.0 - yes if good else yes


def _load(state_dir: Path | str) -> dict[str, Any]:
    try:
        raw = json.loads((Path(state_dir) / STATE_FILENAME).read_text())
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(state_dir: Path, state: dict[str, Any]) -> None:
    path = Path(state_dir) / STATE_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
    with os.fdopen(fd, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, path)


def _is_new(market: dict[str, Any], told: dict[str, Any], now: datetime) -> bool:
    last = told.get(market["story"])
    if not last:
        return True
    if now - datetime.fromisoformat(last["t"]) > timedelta(hours=REPEAT_HOURS):
        return True
    moved = abs(float(market["yes"]) - float(last["yes"])) >= MOVE
    return moved and bool(market["question"] == last["question"])


def run(
    state_dir: Path, *, fetch: FetchFn | None = None, now: datetime | None = None
) -> dict[str, Any]:
    """One look. ``send`` holds the stories that moved, newest move first."""
    from trading.runtime.event_watch import _in_quiet_hours

    now = now or datetime.now(tz=timezone.utc)
    state = _load(state_dir)
    try:
        markets = read_markets((fetch or _fetch)(), now)
    except Exception as exc:
        # Kept on file so /risk can say the feed is down, not that all is calm.
        logger.bind(component="event_odds").warning(f"odds feed unreachable: {exc!r}")
        state["error"] = {"t": now.isoformat(), "what": type(exc).__name__}
        _save(Path(state_dir), state)
        return {"send": [], "error": type(exc).__name__}
    quiet = _in_quiet_hours(now)
    told: dict[str, Any] = state.get("told") or {}
    stories: dict[str, list[dict[str, Any]]] = {}
    for market in markets:
        if abs(market["change"]) >= (BIG_MOVE if quiet else MOVE):
            stories.setdefault(market["story"], []).append(market)
    send = []
    # Conflicts that are likely by now, whether or not the odds just moved.
    # ``likely`` remembers what was told, until the danger has passed.
    levels: dict[str, list[tuple[float, dict[str, Any]]]] = {}
    for market in markets:
        level = danger(market)
        if level is not None:
            levels.setdefault(market["story"], []).append((level, market))
    likely = set(state.get("likely") or [])
    likely -= {s for s, rows in levels.items() if max(r[0] for r in rows) < LIKELY_RESET}
    for story, rows in levels.items():
        rows.sort(key=lambda r: -r[0])
        if rows[0][0] < LIKELY or story in likely or quiet:
            continue
        likely.add(story)
        if story not in stories:  # else the move below tells it
            top = [m for level, m in rows[:3] if level >= LIKELY]
            send.append({"story": story, "markets": top, "reads": "likely"})
    for story, group in stories.items():
        if _is_new(group[0], told, now):
            send.append({"story": story, "markets": group[:3], "reads": direction(group[0])})
            told[story] = {
                "t": now.isoformat(),
                "yes": group[0]["yes"],
                "question": group[0]["question"],
            }
    _save(
        Path(state_dir),
        {
            "checked_at": now.isoformat(),
            "told": told,
            "likely": sorted(likely),
            "markets": markets[:40],
        },
    )
    logger.bind(component="event_odds").info(f"{len(markets)} questions, {len(send)} to tell")
    return {"send": send}


# -------------------------------------------------------------------- format

_MARK = {
    "likely": "🔺 now likely",
    "worse": "🔺 more dangerous",
    "calmer": "🟢 calmer",
    "unclear": "↔️ unclear for stocks",
}


def _line(m: dict[str, Any]) -> str:
    from trading.runtime.event_watch import _md

    return (
        f"{_md(m['question'])}\n   *{m['yes']:.0%} yes*, was {m['was']:.0%} a day ago · "
        f"${m['volume'] / 1e6:.1f}M traded"
    )


def format_alert(send: list[dict[str, Any]], holdings: list[str]) -> str:
    moved = any(item["reads"] != "likely" for item in send)
    lines = ["🌍 *Odds moved fast*" if moved else "🌍 *A conflict is now likely*"]
    for item in send[:4]:
        lines += ["", _MARK[item["reads"]], *(_line(m) for m in item["markets"])]
    lines.append("")
    if any(item["reads"] in ("worse", "likely") for item in send):
        lines.append(
            "Shocks like this cost the S&P about 1% on the first day on average since the Second "
            "World War, and it was usually higher a year later. Oil and defence move more. Worth a look, "
            "not a reason to sell on its own."
        )
    if holdings:
        lines.append(f"You hold: {', '.join(holdings)}.")
    lines.append("_Betting odds from Polymarket, read only. Free. `/risk` has the full picture._")
    return "\n".join(lines)


def format_state(state_dir: Path | str, *, now: datetime | None = None) -> list[str]:
    """The odds part of ``/risk``."""
    now = now or datetime.now(tz=timezone.utc)
    state = _load(state_dir)
    if not state.get("checked_at"):
        error = (state.get("error") or {}).get("what")
        return [
            f"⚠️ _The odds feed can't be reached from this server ({error})._"
            if error
            else "_No event odds yet. They are read every half hour._"
        ]
    lines = ["🌍 *Event odds* (money on the question, last 24 hours)"]
    seen: set[str] = set()
    for market in sorted(state.get("markets") or [], key=lambda m: -m["volume"]):
        if market["story"] in seen:
            continue
        seen.add(market["story"])
        lines.append(_line(market))
        if len(seen) >= 6:
            break
    if not seen:
        lines.append("Nothing with real money in it right now.")
    hours = (now - datetime.fromisoformat(state["checked_at"])).total_seconds() / 3600
    if hours > 3:
        lines.append(f"⚠️ _Last read {hours:.0f}h ago._")
    return lines
