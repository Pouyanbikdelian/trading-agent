"""Conviction desk: what the owner wants to hold, turned into rules.

Why this exists (2027-01-01). The owner buys top companies when they are beaten
down and holds them until they have rebounded. That had been in the PM's prompt
since August as an operator lesson, and the PM could not follow it: the only
list it was allowed to pick from ranked five-month momentum. On 2026-11-09 it
held MRNA at the top of its 52-week range and planned to sell if it got cheaper.

The book, in his words
----------------------
"Around 8 max at any time, not necessarily 8", "two or three solid ones, a good
buy even if the stock temporarily goes down, likes of NVDA and META", "or one of a
kind with momentum like QNT or cybersecurity, in the future it can be anything
with real big demand". So there are three kinds: at most three solid winners,
three rebounds and two with big demand, and never more than eight stocks in the
account, his own included.

* **solid**    a giant ($500bn or more) that passes the quality tests and earned
  at least 5% of its sales in each of the last four years. Bought from 10% below
  its high, without waiting for a signal. Held for two years before anybody asks
  again.
* **rebound**  any other strong company, 25% or more below its high, with
  rebound power of 1.5 or more: on days the S&P rises, it rises at least one and
  a half times as much. Bought when the selling was extreme within the last two
  weeks (RSI at 35 or less) or the price is rising again. Held until it is back
  at the old high, or a year.
* **demand**   sells at least a fifth more than a year ago, and has the same
  rebound power. Two ways in. With momentum: within 10% of its high after rising
  30% in six months, in a normal market only, and held for a year. Or, for a
  company that has not proven itself yet, after a fall of 25% and six months,
  once it is rising again. A watchlist name may use the second way without the
  sales.

How many of them, and where the other money waits, depends on the market:
``agents/market_plan.py``.

What was measured (``scripts/market_plan_study.py``)
----------------------------------------------------
S&P 500 members of the day, accounts as first filed, bought at the next close
and held for a year, November 2018 to May 2025. In brackets the Nasdaq 100 over
the same days.

**Solid.** 84% of purchases made money after a year, +34% on average (+22%), and
93% after two, +81% (+47%). Nearer to the high it was +31% (+20%). Giants that had
earned less than 5% in one of the four years made +19% (+22%), and one size
smaller ($200bn to $500bn) +13% (+20%). This was the era of the giants, though,
and 10 companies are few: META bought in December 2021 had lost 65% a year later,
and Microsoft bought at the end of 1999 needed until 2016.

**Rebound.**

    market    rebound power 1.5+, ready     rebound power under 1.5
    normal    +31% (+18%), 63% made money    +7% (+20%), 56%
    nervous   +41% (+27%), 80%              +20% (+31%), 72%
    panic     +53% (+40%), 86%              +33% (+47%), 85%

The next 20 purchases (May 2025 to March 2026, followed to 31 December 2026 and
sold at the old high or after a year) are not in that table: 18 made money, +33%
on average, Nasdaq +15%. The older rule, a sudden drop and 35% below the high
whatever the rebound power, made 0% in those months. What companies bought since
May 2026 did in the autumn sell-off is not known: the prices end there.

**Demand, after a fall.** Rising again with rebound power of 1.5, they made +53%
(+28%), 78% of them money; 40 purchases, 20 companies, most of them proven ones
that count as rebounds here. 31 well-known young companies (listed 2018 to 2021)
say the same: 36% made money when bought within six months of the high, 76% after
that, once they were rising again. But one in seven was cut in half.

**Demand, with momentum.** In a normal market +24% (+18%), 64% made money, one in
ten lost 33% or more. With less rebound power +8% (+15%). In a nervous market +3%
(+17%): only 14 purchases, but without asking for rebound power it was 73, and
+12% (+27%). The next 34 purchases (June to December 2025, followed for a year)
made +75% (+22%), or +39% without two purchases of Micron. The 14 after those
stood at +8% (+9%) on 31 December 2026. A few big winners pay for the rest, so
selling one early would ruin it.

* A stop ruins these trades. The guards' trailing stop sold after about 18
  sessions and made nothing on the same purchases.
* **No help:** support and resistance, trading volume, and for a proven company
  how long it had been falling. Support and resistance are shown for the
  owner's own judgement and never used to pick.

What to keep in mind: more than half of the rebound purchases were chip
companies. In the others rebound power of 1.7 did not beat the Nasdaq. Companies
that left the index or went bankrupt are missing, which flatters every number.
And no screen can tell a passing problem from a permanent one. That is the
company check's job (``agents/company_check.py``), and it is scored like any
other agent.

Nothing here calls a model, fetches data or creates an order. The board is a
list of names to check; ``enforce`` is the code behind the PM's charter.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from math import isfinite
from pathlib import Path
from typing import Any

import pandas as pd

from trading.core.logging import logger
from trading.core.types import AccountSnapshot, Position
from trading.selection.screens import Fundamentals

SOURCES = ("watchlist", "agents", "solid", "fallen", "momentum")
#: How many names each screen sends to the company check, watchlist first.
REVIEW_SLOTS: dict[str, int] = {
    "watchlist": 4,
    "agents": 2,
    "solid": 3,
    "fallen": 4,
    "momentum": 2,
}
#: The three kinds of stock, and what the owner reads for them.
KINDS = {"solid": "solid winner", "rebound": "rebound", "demand": "big demand"}
#: An idea of the agents is measured for this long after they named it.
NAMED_DAYS = 30
#: A second share class of a company already on the list is not a second company.
TWINS = frozenset({"GOOGL", "FOX", "NWS"})
#: Whose size to look up first. The rule itself goes by today's market value, and
#: the evening scan works through everybody else (runtime/conviction_scan.py).
LARGEST = (
    "NVDA", "AAPL", "MSFT", "GOOG", "AMZN", "META", "AVGO", "TSLA", "BRK-B", "LLY", "JPM", "WMT",
    "V", "ORCL", "MA", "XOM", "NFLX", "COST", "JNJ", "HD", "PG", "BAC", "ABBV", "PLTR", "AMD",
    "MU", "KO", "GE", "CSCO", "CVX", "UNH", "TMUS", "PM", "IBM", "CAT", "LRCX", "AMAT", "CRM",
)  # fmt: skip

# --- the setups, exactly as tested in scripts/market_plan_study.py
GIANT = 5e11  #: worth this much and proven: a solid winner
LASTING = 0.05  #: if it also earned this much of its sales in each of the last four years
SOLID_DIP = -0.10  #: a giant is bought from here, without a signal
DEMAND = 0.20  #: sales growing this much a year: real, big demand
NEAR_HIGH = -0.10  #: momentum is bought within this of the high
MOMENTUM = 0.30  #: and after rising this much in six months
FALLEN = -0.25  #: a fall worth a look starts here
HEAVY = -0.50  #: heavily beaten down
POWER = 1.5  #: least rebound power; below it these stocks trailed the Nasdaq 100
UP_DAY = 0.005  #: what counts as a day the S&P rose
MIN_UP_DAYS = 30  #: fewer than this and rebound power is a guess
OVERSOLD = 35.0  #: RSI (14 sessions) at or below this is extreme selling
OVERSOLD_SESSIONS = 10  #: and it counts for two weeks
LONG_FALL_MONTHS = 6.0  #: how long an unproven company must have been falling
BIG = "worth $20bn+"  #: the quality test a proven company may not fail
#: A fall this sharp against SPY has a date the company check can look up.
SUDDEN_1D = -0.08
SUDDEN_3D = -0.10
SUDDEN_SESSIONS = 20
MIN_BARS = 60
#: A series this far behind SPY is an old price, not a low one.
MAX_LAG_DAYS = 4

# --- quality: the share of these tests a company must pass
QUALITY_PASS = 0.70
MIN_TESTS = 5

# --- portfolio rules, enforced in code by ``enforce``
MAX_NAMES = 8  #: in the account at any time, the owner's own stocks included
MOST_PER_KIND: dict[str, int] = {"solid": 3, "rebound": 3, "demand": 2}
WEIGHT = 0.10  #: one purchase, as a share of the desk's money
PANIC_WEIGHT = 0.125  #: an eighth each, so that eight names use all of it
MAX_WEIGHT = 0.20  #: one purchase that is heavily beaten down
#: Never more than half the desk's money in one group, such as chips.
MAX_GROUP = 0.50
#: A purchase that would get less than this part of its size is left out.
MIN_PART = 0.60
HOLD_DAYS = 365
SOLID_DAYS = 730  #: a solid winner has no target price, only this date to look again
#: A cut of more than a fifth is a sale and needs a reason. Less is ignored.
TRIM_TOLERANCE = 0.80

BOOK_FILENAME = "conviction_book.json"


def enabled() -> bool:
    """True when the operator runs the desk in conviction style."""
    try:
        from trading.core.config import settings

        return str(settings.desk_style) == "conviction"
    except Exception:
        return False


def _num(x: Any, nd: int = 4) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if isfinite(v) else None


def watchlist_symbols(state_dir: Path | str) -> list[str]:
    """The operator's watchlist, including what was added from Telegram.

    Same resolver as ``/watchlist`` and the dashboard, so there is one list.
    An unreadable overlay falls back to the versioned file, never to nothing.
    """
    from trading.bot.desk import WATCHLIST_OVERRIDES_FILE, WatchlistStore
    from trading.core.config import PROJECT_ROOT

    store = WatchlistStore(
        PROJECT_ROOT / "config" / "watchlist.yaml", Path(state_dir) / WATCHLIST_OVERRIDES_FILE
    )
    try:
        return store.items()
    except ValueError as exc:
        logger.bind(component="conviction").warning(f"watchlist overlay unreadable: {exc}")
        try:
            return store.baseline_items()
        except ValueError:
            return []


def named_by_agents(state_dir: Path | str, *, now: datetime | None = None) -> list[str]:
    """Companies the running agents argued for lately, newest first.

    The next wave of demand will not be on anybody's list. An agent that finds it
    can bring a company in this way, and only this: the rules still measure it,
    the company check still judges it, and the owner still approves.
    """
    from trading.agents.committee import active_agents
    from trading.agents.pm import UNIVERSE

    path = Path(state_dir) / "memory" / "memory.db"
    since = (now or datetime.now(tz=timezone.utc)) - timedelta(days=NAMED_DAYS)
    agents = active_agents()
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
            rows = conn.execute(
                "SELECT subject, MAX(ts) AS at FROM predictions WHERE direction = 'up' AND ts >= ? "
                f"AND agent IN ({','.join('?' * len(agents))}) GROUP BY subject ORDER BY at DESC",
                (since.timestamp(), *agents),
            ).fetchall()
    except sqlite3.Error:
        return []  # no memory yet
    names = dict.fromkeys(str(subject).strip().upper() for subject, _ in rows)
    return [n for n in names if re.fullmatch(r"[A-Z]{1,5}(-[A-Z])?", n) and n not in UNIVERSE]


def nasdaq_symbols() -> list[str]:
    """Nasdaq 100 members: some lead a theme without being in the S&P 500 (ZS, ARM, MRVL)."""
    from trading.core.universes import load_universe

    return [i.symbol.upper() for i in load_universe("nasdaq100")]


# ------------------------------------------------------------------- quality


def quality_tests(f: Fundamentals | None) -> dict[str, bool | None]:
    """Seven plain tests of a strong business. None means "no figure"."""
    if f is None:
        return {}

    def at_least(value: float | None, floor: float) -> bool | None:
        return None if value is None else value >= floor

    return {
        "gross margin 40%+": at_least(f.gross_margin, 0.40),
        "net margin 12%+": at_least(f.profit_margin, 0.12),
        "free cash flow 12%+ of sales": at_least(f.fcf_margin, 0.12),
        "return on equity 15%+": at_least(f.roe, 0.15),
        "sales growing 5%+": at_least(f.revenue_growth, 0.05),
        "debt under 1.5x equity": None if f.debt_to_equity is None else f.debt_to_equity <= 1.5,
        BIG: at_least(f.market_cap, 2e10),
    }


def kind_of(f: Fundamentals | None, off: float | None = None) -> str:
    """Which of the three kinds a company is (see the module docstring).

    ``off`` is its distance from the one-year high. A strong company that grows
    fast is bought for its demand near the high, and as a rebound after a fall.
    """
    qual = quality(f)
    if f is None or (qual["share"] or 0.0) < QUALITY_PASS or BIG in qual["failed"]:
        return "demand"
    if (f.market_cap or 0.0) >= GIANT and (f.worst_margin or 0.0) >= LASTING:
        return "solid"
    near = off is not None and off > FALLEN
    return "demand" if near and (f.revenue_growth or 0.0) >= DEMAND else "rebound"


def quality(f: Fundamentals | None) -> dict[str, Any]:
    """``share`` of tests passed, or None when too few figures exist to say."""
    tests = quality_tests(f)
    known = {k: v for k, v in tests.items() if v is not None}
    share = sum(known.values()) / len(known) if len(known) >= MIN_TESTS else None
    return {
        "share": _num(share, 2),
        "passed": [k for k, v in known.items() if v],
        "failed": [k for k, v in known.items() if not v],
        "unknown": [k for k, v in tests.items() if v is None],
    }


# --------------------------------------------------------------------- price


def rebound_power(close: pd.Series, bench: pd.Series) -> float | None:
    """How hard a stock rises when the market rises: 2.0 means twice as much.

    Its average move on days the S&P gained at least half a percent, over the
    S&P's own average on those days, in the last year.
    """
    mine = close.pct_change(fill_method=None).iloc[-252:]
    market = bench.pct_change(fill_method=None).iloc[-252:]
    up = (market > UP_DAY) & mine.notna()
    if int(up.sum()) < MIN_UP_DAYS:
        return None
    return float(mine[up].mean() / market[up].mean())


def rsi(close: pd.Series, sessions: int = 14) -> pd.Series:
    """Relative strength index: near 0 after nothing but losses, 100 after gains."""
    move = close.pct_change(fill_method=None)

    def smooth(x: pd.Series) -> pd.Series:
        return x.ewm(alpha=1 / sessions, min_periods=sessions).mean()

    return 100 - 100 / (1 + smooth(move.clip(lower=0)) / smooth(-move.clip(upper=0)))


def levels(close: pd.Series) -> tuple[float | None, float | None]:
    """(support, resistance): the nearest prices of the last year where it turned."""
    year, last = close.iloc[-252:], float(close.iloc[-1])
    window = year.rolling(21, center=True)
    turns = year[(year == window.min()) | (year == window.max())]
    below, above = turns[turns < last * 0.99], turns[turns > last * 1.01]
    return (
        _num(below.max(), 2) if len(below) else None,
        _num(above.min(), 2) if len(above) else None,
    )


def price_facts(close: pd.Series, bench: pd.Series) -> dict[str, Any] | None:
    """What the price did, measured against SPY over the same sessions."""
    p = close.dropna().astype(float)
    if len(p) < MIN_BARS or float(p.iloc[-1]) <= 0:
        return None
    b = bench.reindex(p.index, method="ffill").astype(float)
    last = float(p.iloc[-1])
    year = p.iloc[-252:]
    high, low = float(year.max()), float(year.min())
    months = (len(year) - 1 - int((year.to_numpy() >= high * 0.9999).nonzero()[0][-1])) / 21
    fifty = p.rolling(50).mean()
    support, resistance = levels(p)
    rel1 = p.pct_change(fill_method=None) - b.pct_change(fill_method=None)
    rel3 = p.pct_change(3, fill_method=None) - b.pct_change(3, fill_method=None)

    facts: dict[str, Any] = {
        "last": _num(last, 2),
        "high_52w": _num(high, 2),
        "off_52w_high": _num(last / high - 1, 3),
        "above_52w_low": _num(last / low - 1, 3),
        "rebound_power": _num(rebound_power(p, b), 2),
        "months_since_high": _num(months, 1),
        "rsi_low_2w": _num(rsi(p).iloc[-OVERSOLD_SESSIONS:].min(), 0),
        # Above its 50-day average, and that average is rising too.
        "rising": bool(last > fifty.iloc[-1] > fifty.iloc[-11]),
        "support": support,
        "resistance": resistance,
        "ret_1w": _num(last / float(p.iloc[-6]) - 1, 3) if len(p) > 5 else None,
        "ret_1m": _num(last / float(p.iloc[-22]) - 1, 3) if len(p) > 21 else None,
        "ret_6m": _num(last / float(p.iloc[-127]) - 1, 3) if len(p) > 126 else None,
        "vs_200d_average": _num(last / float(p.iloc[-200:].mean()) - 1, 3)
        if len(p) >= 200
        else None,
        "bars": len(p),
    }
    window = pd.DataFrame({"d1": rel1, "d3": rel3}).iloc[-SUDDEN_SESSIONS:]
    hit = window[(window["d1"] <= SUDDEN_1D) | (window["d3"] <= SUDDEN_3D)]
    if not hit.empty:
        # The day the drop did most damage, not the first or last day that
        # happened to cross the line.
        day = hit.min(axis=1).idxmin()
        pos = int((p.index <= day).sum()) - 1
        facts["sudden_drop"] = {
            "date": str(getattr(day, "date", lambda day=day: day)()),
            "size_vs_spy": _num(float(hit.loc[day].min()), 3),
            "sessions_ago": len(p) - 1 - pos,
            "since_then": _num(last / float(p.iloc[pos]) - 1, 3),
        }
    return facts


def waiting_for(
    facts: dict[str, Any],
    *,
    kind: str = "rebound",
    growth: float | None = None,
    calm: bool = True,
) -> list[str]:
    """What is still missing before the desk may buy it. Empty means ready.

    ``growth`` is a year of sales growth, ``calm`` a normal market. Both matter
    only to a stock that is bought near its high.
    """
    off, power, high = facts["off_52w_high"], facts.get("rebound_power"), facts["high_52w"]
    if kind == "solid":
        return [] if off <= SOLID_DIP else [f"a lower price, from {high * (1 + SOLID_DIP):,.2f}"]
    missing = []
    lower = f"a lower price, from {high * (1 + FALLEN):,.2f}"
    with_momentum = kind == "demand" and off > FALLEN and (growth or 0.0) >= DEMAND
    if with_momentum and off <= NEAR_HIGH:
        missing.append(f"a price near its high, from {high * (1 + NEAR_HIGH):,.2f}, or {lower}")
    elif not with_momentum and off > FALLEN:
        missing.append(lower)
    if power is None:
        missing.append("more price history to measure its rebound power")
    elif power < POWER:
        missing.append(f"more rebound power ({power:.1f}, needs {POWER})")
    if with_momentum:
        rise = facts.get("ret_6m")
        if rise is None or rise < MOMENTUM:
            so_far = "too short a history" if rise is None else f"{rise:+.0%}"
            missing.append(f"a stronger rise ({so_far} in six months, needs {MOMENTUM:+.0%})")
        return missing if calm else [*missing, "a normal market"]
    months, low = facts.get("months_since_high"), facts.get("rsi_low_2w")
    if kind == "demand" and (months is None or months < LONG_FALL_MONTHS):
        missing.append(f"a longer fall ({months or 0:.0f} months, needs {LONG_FALL_MONTHS:.0f})")
    if not facts.get("rising"):
        if kind == "demand":
            missing.append("a price that is rising again")
        elif low is None or low > OVERSOLD:
            missing.append("extreme selling or a price that is rising again")
    return missing


def setup_of(
    facts: dict[str, Any],
    *,
    kind: str = "rebound",
    growth: float | None = None,
    calm: bool = True,
) -> str | None:
    """Why it may be bought now, or None.

    ``dip``       a solid winner below its high
    ``rising``    it fell hard and has started to recover
    ``oversold``  it fell hard and the selling was extreme in the last two weeks
    ``momentum``  near its high, on big demand
    """
    if waiting_for(facts, kind=kind, growth=growth, calm=calm):
        return None
    if kind == "solid":
        return "dip"
    if kind == "demand" and facts["off_52w_high"] > FALLEN:
        return "momentum"
    return "rising" if facts["rising"] else "oversold"


def size_for(row: dict[str, Any], phase: str) -> float:
    """What one purchase is worth, as a share of the desk's money.

    The owner scales proposals down himself ("let the bot propose"), so nothing
    here shaves a size because the desk is less sure of a name.
    """
    if (row.get("off_52w_high") or 0.0) <= HEAVY:
        return MAX_WEIGHT
    return PANIC_WEIGHT if phase == "panic" else WEIGHT


def market_state(bench: pd.Series) -> str:
    """``rising`` or ``falling``: SPY above or below its 200-day average.

    Deliberately two states. Agents are scored per market state
    (``memory/scorecard.py``), and every extra state halves the evidence.
    """
    b = bench.dropna().astype(float)
    if len(b) < 200:
        return "unknown"
    return "rising" if float(b.iloc[-1]) >= float(b.iloc[-200:].mean()) else "falling"


# --------------------------------------------------------------------- board


def _row(
    source: str,
    symbol: str,
    facts: dict[str, Any],
    qual: dict[str, Any],
    fund: Fundamentals | None,
    calm: bool,
) -> dict[str, Any]:
    drop = facts.get("sudden_drop") or {}
    kind, growth = kind_of(fund, facts["off_52w_high"]), fund.revenue_growth if fund else None
    return {
        "source": source,
        "symbol": symbol,
        "name": fund.name if fund else None,
        "sector": fund.sector if fund else None,
        "kind": kind,
        "setup": setup_of(facts, kind=kind, growth=growth, calm=calm),
        "waiting_for": waiting_for(facts, kind=kind, growth=growth, calm=calm),
        "sales_growth": _num(growth, 2),
        "quality_share": qual["share"],
        "quality_failed": qual["failed"],
        **{k: v for k, v in facts.items() if k != "sudden_drop"},
        "drop_vs_spy": drop.get("size_vs_spy"),
        "drop_date": drop.get("date"),
        "drop_sessions_ago": drop.get("sessions_ago"),
        "since_drop": drop.get("since_then"),
    }


def _score(row: dict[str, Any]) -> float:
    """Who is checked and bought first: the one that rebounds hardest."""
    return float(row.get("rebound_power") or 0.0)


def _first(row: dict[str, Any]) -> tuple[bool, float]:
    """Sorting key: what fell before what stands near its high, then rebound power."""
    return row.get("setup") == "momentum", -_score(row)


def _price_is_right(facts: dict[str, Any]) -> bool:
    """True when only the company's accounts can still rule it out."""
    return bool(setup_of(facts) or setup_of(facts, kind="demand", growth=DEMAND))


def setup_symbols(
    closes: dict[str, pd.Series], bench: pd.Series, giants: frozenset[str] = frozenset()
) -> list[str]:
    """Names whose price alone qualifies, most rebound power first.

    The caller refreshes fundamentals for these only, so 500 companies never
    have to be looked up to judge thirty. ``giants`` qualify from a small dip.
    """
    out = []
    for symbol, series in closes.items():
        facts = price_facts(series, bench)
        if facts and (
            _price_is_right(facts) or (symbol in giants and setup_of(facts, kind="solid"))
        ):
            out.append((-_score(facts), symbol))
    return [symbol for _, symbol in sorted(out)]


def build_conviction_board(
    closes: dict[str, pd.Series],
    *,
    bench: pd.Series,
    fundamentals: dict[str, Fundamentals],
    watchlist: list[str],
    named: list[str] | None = None,
    holdings: list[str] | None = None,
    calm: bool = True,
) -> dict[str, Any]:
    """Every watchlist name, plus the other companies that are ready to buy.

    ``named`` are ideas of the agents (``named_by_agents``). Like the watchlist
    they may come from outside the index, and unlike it they need the sales to
    prove the demand.

    ``holdings`` are names already owned. They are measured whether or not
    they are still cheap, so the PM never judges a position without figures.

    ``calm`` is a normal market. In any other one the stocks with momentum are
    only listed (``when_normal``), for the owner to see.
    """
    watch = list(dict.fromkeys(s.upper() for s in watchlist))
    ideas = {s.upper() for s in named or []} - set(watch)
    owned = {s.upper() for s in holdings or []}
    bench = bench.dropna()
    screens: dict[str, list[dict[str, Any]]] = {s: [] for s in SOURCES}
    status: list[dict[str, Any]] = []
    held_rows: list[dict[str, Any]] = []
    later: list[dict[str, Any]] = []
    no_accounts: list[str] = []
    measured: set[str] = set()
    for symbol, series in closes.items():
        series = series.dropna()
        if symbol in TWINS and symbol not in owned | set(watch):
            continue
        if series.empty or (bench.index[-1] - series.index[-1]).days > MAX_LAG_DAYS:
            continue
        facts = price_facts(series, bench)
        if facts is None:
            continue
        measured.add(symbol)
        fund = fundamentals.get(symbol)
        qual = quality(fund)
        if symbol in owned:
            held_rows.append(_row("holding", symbol, facts, qual, fund, calm))
        row = _row("watchlist", symbol, facts, qual, fund, calm)
        if not calm and row["waiting_for"] == ["a normal market"]:
            later.append(row)
        if symbol in watch:
            status.append(row)
            if row["setup"]:
                screens["watchlist"].append(row)
            continue
        if qual["share"] is None:
            if _price_is_right(facts):
                no_accounts.append(symbol)
            continue
        if not row["setup"]:
            continue
        if row["kind"] == "demand" and (row["sales_growth"] or 0.0) < DEMAND:
            continue
        source = {"dip": "solid", "momentum": "momentum"}.get(row["setup"], "fallen")
        source = "agents" if symbol in ideas else source
        screens[source].append({**row, "source": source})
    for rows in (*screens.values(), later):
        rows.sort(key=lambda r: (*_first(r), r["symbol"]))
    status.sort(key=lambda r: r["off_52w_high"] or 0.0)

    warnings = []
    unsure = sorted(
        s
        for s in measured
        if (fund := fundamentals.get(s))
        and (fund.market_cap or 0.0) >= GIANT
        and fund.worst_margin is None
    )
    if unsure:
        warnings.append(
            f"no yearly accounts for {', '.join(unsure)}, so not counted as solid winners"
        )
    missing = sorted((set(watch) | owned) - measured)
    if missing:
        warnings.append(f"no current prices for: {', '.join(missing)}")
    if no_accounts:
        warnings.append(
            f"{len(no_accounts)} names skipped, no company accounts on file: "
            f"{', '.join(sorted(no_accounts)[:8])}"
        )
    return {
        "desk_style": "conviction",
        "as_of": str(bench.index[-1].date()),
        "sources": list(SOURCES),
        "review_slots": dict(REVIEW_SLOTS),
        "market_state": market_state(bench),
        "watchlist_status": status,
        "holdings_status": held_rows,
        "screens": screens,
        "when_normal": later,
        "warnings": warnings,
        "note": (
            "setup is a reason to check the company, not a buy signal. kind is solid, rebound or "
            "demand. rebound_power decides who comes first within a kind: how hard the stock "
            "rises on days the S&P rises. setup=momentum stands near its high and comes after "
            "the ones that fell. support and resistance are for the owner, they did not help in "
            "the test."
        ),
    }


def assemble_board(
    state_dir: Path | str,
    *,
    closes: dict[str, pd.Series],
    load: Callable[[str], pd.Series | None],
    fundamentals_path: Path,
    refresh: bool,
) -> dict[str, Any]:
    """Build the board from a price set, filling in what it does not cover.

    ``load`` fetches one extra series: SPY, the watchlist and owned names are
    often outside the configured universe (six of fifteen watchlist names on
    the day this was written). Company accounts are topped up only for names
    a decision could use. A failure returns a board that blocks buying.
    """
    from trading.agents.market_plan import current
    from trading.data.fundamentals_source import ensure_fundamentals, read_fundamentals_cache

    try:
        watch, named = watchlist_symbols(state_dir), named_by_agents(state_dir)
        owned = sorted(set(load_book(state_dir)) | set(live_positions(state_dir) or {}))
        have = dict(closes)
        for symbol in dict.fromkeys(["SPY", *watch, *owned, *named, *nasdaq_symbols()]):
            if symbol not in have:
                series = load(symbol)
                if series is not None and not series.empty:
                    have[symbol] = series
        bench = have.pop("SPY", None)
        if bench is None:
            raise ValueError("no SPY prices")
        known = read_fundamentals_cache(fundamentals_path)
        giants = frozenset(
            {s for s, f in known.items() if (f.market_cap or 0.0) >= GIANT * 0.8}
            | {s for s in LARGEST if s not in known}
        )
        ready = setup_symbols(have, bench, giants)
        wanted = list(dict.fromkeys([*watch, *owned, *named, *ready]))
        funds = ensure_fundamentals(fundamentals_path, wanted) if refresh else known
        return build_conviction_board(
            have,
            bench=bench,
            fundamentals=funds,
            watchlist=watch,
            named=named,
            holdings=owned,
            calm=current(state_dir).phase == "calm",
        )
    except Exception as exc:
        logger.bind(component="conviction").exception("conviction board failed")
        return unavailable_board(f"{type(exc).__name__}: {exc}"[:200])


def unavailable_board(reason: str) -> dict[str, Any]:
    """A board that failed to build must block buying, loudly."""
    return {
        "desk_style": "conviction",
        "sources": list(SOURCES),
        "review_slots": dict(REVIEW_SLOTS),
        "market_state": "unknown",
        "watchlist_status": [],
        "holdings_status": [],
        "screens": {s: [] for s in SOURCES},
        "when_normal": [],
        "warnings": [f"conviction board unavailable: {reason}"],
        "unavailable": reason,
    }


def board_of(context: dict[str, Any] | None) -> dict[str, Any] | None:
    """The conviction board in an agent context, or None in classic style.

    The style travels WITH the candidate snapshot, so the PM can never read a
    momentum snapshot under the conviction charter or the reverse.
    """
    ladder = (context or {}).get("candidate_ladder")
    board = ladder.get("conviction_board") if isinstance(ladder, dict) else None
    return board if isinstance(board, dict) else None


def board_rows(board: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Symbol -> its facts, for every name on the board."""
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(board, dict):
        return out
    groups = [
        board.get("holdings_status") or [],
        board.get("watchlist_status") or [],
        *((board.get("screens") or {}).values()),
    ]
    for rows in groups:
        for row in rows or []:
            if isinstance(row, dict) and row.get("symbol"):
                out.setdefault(str(row["symbol"]).upper(), row)
    return out


def ladder_from_board(
    board: dict[str, Any], symbols: list[str], *, base: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The board in the shape every agent already reads (``candidate_ladder``).

    The PM contract, the evidence catalog and the shadow ledger all key on
    that block. Feeding them conviction rows there, instead of the momentum
    ranking, is what stops the ranking from deciding anything in this style.
    ``base`` carries over the runner's risk limits and sector map.
    """
    rows = board_rows(board)
    ranked = []
    for rank, symbol in enumerate((s for s in symbols if s in rows), start=1):
        row = rows[symbol]
        high, low = row.get("high_52w") or 0.0, None
        if row.get("above_52w_low") is not None and row.get("last"):
            low = row["last"] / (1 + row["above_52w_low"])
        span = high - low if low is not None else 0.0
        ranked.append(
            {
                "rank": rank,
                **{k: v for k, v in row.items() if v is not None},
                "score": round(_score(row), 4),
                "pctile_52w": round((row["last"] - low) / span, 2) if low and span > 0 else None,
            }
        )
    keep = ("shadow_risk_limits", "shadow_sector_map", "quote_currencies", "mechanical_weights")
    out: dict[str, Any] = {k: (base or {})[k] for k in keep if k in (base or {})}
    for symbol, row in rows.items():
        if "quote_currencies" in out:
            out["quote_currencies"] = {symbol: "USD", **out["quote_currencies"]}
        if "shadow_sector_map" in out:
            out["shadow_sector_map"] = {
                symbol: row.get("sector") or "Unknown",
                **out["shadow_sector_map"],
            }
    ranked_names = {r["symbol"] for r in ranked}
    out.update(
        {
            "source": "conviction_board",
            "as_of": board.get("as_of"),
            "generated_at": (base or {}).get("generated_at"),
            "market_state": board.get("market_state"),
            "ranked": ranked,
            "selected_mechanical": [],
            "watchlist_not_shown": [
                {"symbol": r["symbol"], "off_52w_high": r["off_52w_high"]}
                for r in board.get("watchlist_status") or []
                if r["symbol"] not in ranked_names
            ],
            "warnings": board.get("warnings") or [],
            "note": board.get("note") or "",
        }
    )
    warning = (base or {}).get("staleness_warning") or board.get("unavailable")
    if warning:
        out["staleness_warning"] = warning
    return out


def _board_file(state_dir: Path | str) -> Path:
    return Path(state_dir) / "conviction_board.json"


def save_board(state_dir: Path | str, board: dict[str, Any]) -> None:
    path = _board_file(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
    with os.fdopen(fd, "w") as f:
        json.dump(board, f, indent=1, default=str)
    os.replace(tmp, path)


def load_board(state_dir: Path | str, *, now: datetime | None = None) -> dict[str, Any] | None:
    """The newest saved board, marked when its prices are old."""
    try:
        board: dict[str, Any] = json.loads(_board_file(state_dir).read_text())
        as_of = datetime.fromisoformat(str(board["as_of"])).replace(tzinfo=timezone.utc)
        if set(board["screens"]) != set(SOURCES):
            return None  # written under an earlier rule
    except (OSError, ValueError, KeyError, TypeError):
        return None
    age = ((now or datetime.now(tz=timezone.utc)) - as_of).days
    if age > MAX_LAG_DAYS:
        board["unavailable"] = f"prices on the board are {age} days old"
    return board


def shortlist(
    board: dict[str, Any],
    *,
    hands_off: set[str] | frozenset[str],
    excluded: set[str] | frozenset[str],
    holdings: set[str] | frozenset[str],
    limit: int,
    places: Callable[[str], int] = lambda kind: MAX_NAMES,
) -> list[dict[str, str]]:
    """Who gets a company check, in order, each with the role it plays.

    ``holding``   owned by this desk: is the reason to own it intact?
    ``candidate`` could become a new position.
    ``advice``    the owner's own shares (``hands_off``: pinned with /hold, or
                  bought by hand). The desk may never trade them, but the
                  owner asked for a view on exactly these names, so they are
                  checked and reported, and never turned into an order. They come
                  last, so that they never cost a candidate its check.

    ``places`` says how many more stocks of a kind the desk may buy. A candidate
    without a place is not worth two model calls.
    """
    picked: dict[str, str] = {s: "holding" for s in sorted(holdings - hands_off - excluded)}
    advice: list[str] = []
    slots = board.get("review_slots") or {}
    screens = board.get("screens") or {}
    for source in board.get("sources") or SOURCES:
        taken = 0
        for row in screens.get(source) or []:
            symbol = str(row.get("symbol", "")).upper()
            if not symbol or symbol in excluded or symbol in picked:
                continue
            if symbol in hands_off:
                advice.append(symbol)
            elif places(str(row.get("kind"))) > 0 and taken < int(slots.get(source, 0)):
                picked[symbol] = "candidate"
                taken += 1
    picked.update({s: "advice" for s in advice})
    return [{"symbol": s, "role": r} for s, r in list(picked.items())[: max(0, limit)]]


# ---------------------------------------------------------------- the book


def book_path(state_dir: Path | str) -> Path:
    return Path(state_dir) / "agent_pm" / BOOK_FILENAME


def load_book(state_dir: Path | str) -> dict[str, dict[str, Any]]:
    """What the desk bought on conviction, and the plan it was bought with."""
    try:
        raw = json.loads(book_path(state_dir).read_text())
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.bind(component="conviction").error(f"conviction book unreadable: {exc!r}")
        return {}
    positions = raw.get("positions") if isinstance(raw, dict) else None
    return {
        str(k).upper(): v
        for k, v in (positions or {}).items()
        if isinstance(v, dict) and v.get("opened_at")
    }


def save_book(state_dir: Path | str, positions: dict[str, dict[str, Any]]) -> None:
    path = book_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
    with os.fdopen(fd, "w") as f:
        json.dump(
            {"saved_at": datetime.now(tz=timezone.utc).isoformat(), "positions": positions},
            f,
            indent=1,
            default=str,
        )
    os.replace(tmp, path)


def _account(state_dir: Path | str) -> AccountSnapshot | None:
    """The account as last seen. The runner saves it once a minute."""
    try:
        from trading.runner.state import RunnerStore

        return RunnerStore(Path(state_dir) / "runner.db").latest_snapshot()
    except Exception as exc:
        logger.bind(component="conviction").warning(f"no account snapshot: {exc!r}")
        return None


def _open_positions(snapshot: AccountSnapshot) -> list[Position]:
    return [p for p in snapshot.positions.values() if float(p.quantity) != 0.0]


def live_positions(state_dir: Path | str) -> dict[str, float] | None:
    """Symbol -> average cost of what the broker account holds, or None.

    None means "no snapshot", which is not the same as "holds nothing".
    """
    snapshot = _account(state_dir)
    if snapshot is None:
        return None
    return {p.instrument.symbol.upper(): float(p.avg_price) for p in _open_positions(snapshot)}


def real_weights(state_dir: Path | str, prices: dict[str, float]) -> dict[str, float] | None:
    """What each position is really worth, as a share of the desk's money.

    The simulated book assumes every proposal was carried out in full. The owner
    scales proposals down, so after one of those it says 10% where the account
    holds 5%, and the next cycle would ask him to buy the half he just refused.
    None when the account, its exchange rates or the desk's size are unknown.
    """
    from trading.core.config import settings
    from trading.core.valuation import position_value_base
    from trading.runner.managed_account import desk_equity

    snapshot = _account(state_dir)
    equity = desk_equity(snapshot, state_dir) if snapshot else None
    if snapshot is None or not equity or settings.agent_pm_sleeve_pct <= 0:
        return None
    money = equity * settings.agent_pm_sleeve_pct
    dollar = 1.0 if snapshot.base_currency == "USD" else snapshot.fx_rates.get("USD", 0.0)
    if settings.pm_sleeve_capital_usd > 0 and dollar > 0:
        money = min(money, settings.pm_sleeve_capital_usd * dollar)
    out: dict[str, float] = {}
    for p in _open_positions(snapshot):
        symbol = p.instrument.symbol.upper()
        value, converted = position_value_base(
            p,
            base_currency=snapshot.base_currency,
            fx_rates=snapshot.fx_rates,
            last_prices={p.instrument.key: prices[symbol]} if symbol in prices else None,
        )
        if not converted:
            return None
        out[symbol] = out.get(symbol, 0.0) + value / money
    return out


def _bought_by_desk(state_dir: Path | str) -> dict[str, float]:
    """Shares the cycles bought, less everything sold since, per symbol.

    From the order ledger. Orders the owner typed (``/buy``) are in there too,
    with an id of their own, and their purchases are not the desk's. A sale
    counts whoever placed it, and never below zero.
    """
    path = Path(state_dir) / "orders.db"
    if not path.exists():
        return {}
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        fills = conn.execute(
            """SELECT o.instrument_json, o.side, o.client_order_id, f.quantity
               FROM fills f JOIN orders o ON o.client_order_id = f.order_id ORDER BY f.ts, f.id"""
        ).fetchall()
    held: dict[str, float] = {}
    for instrument, side, order_id, quantity in fills:
        symbol = str(json.loads(instrument)["symbol"]).upper()
        if str(side).lower() == "sell":
            held[symbol] = max(0.0, held.get(symbol, 0.0) - float(quantity))
        elif not str(order_id).startswith("manual-"):
            held[symbol] = held.get(symbol, 0.0) + float(quantity)
    return held


def own_shares(state_dir: Path | str) -> set[str] | None:
    """Names in the account holding shares the desk did not buy, or None.

    The owner buys NVDA and GOOG himself, and they are exactly what this desk
    would like to own. A target on such a name means "hold this much", so it
    could sell part of his position. The last basket's list of names is no
    proof of ownership: it can keep a name sold months ago. So the share count
    decides, and a mixed position is his. An unreadable ledger makes
    everything his.
    """
    snapshot = _account(state_dir)
    if snapshot is None:
        return None
    try:
        desk = _bought_by_desk(state_dir)
    except Exception as exc:
        logger.bind(component="conviction").error(f"order ledger unreadable: {exc!r}")
        desk = {}
    plans = load_book(state_dir)
    own: set[str] = set()
    for p in _open_positions(snapshot):
        symbol, quantity = p.instrument.symbol.upper(), float(p.quantity)
        bought = desk.get(symbol, 0.0)
        if 0 < quantity <= bought * 1.001:
            continue
        cost = _num((plans.get(symbol) or {}).get("avg_cost"), 6)
        # A split multiplies the shares and divides the cost by the same number.
        if cost and bought and abs(float(p.avg_price) / cost * quantity / bought - 1) < 0.05:
            continue
        own.add(symbol)
    return own


def sync_book(
    book: dict[str, dict[str, Any]], live: dict[str, float] | None
) -> dict[str, dict[str, Any]]:
    """Re-base a plan's prices after a stock split.

    The broker restates the average cost on the day; our stored entry and
    target would otherwise be off by the split ratio for the rest of the year.
    """
    out = {s: dict(r) for s, r in book.items()}
    for symbol, cost in (live or {}).items():
        record = out.get(symbol)
        if record is None or cost <= 0:
            continue
        before = _num(record.get("avg_cost"), 6)
        factor = cost / before if before else 1.0
        if not 0.6 <= factor <= 1.67:  # an added lot never moves the cost this far
            for key in ("entry_price", "target_price"):
                if record.get(key):
                    record[key] = round(float(record[key]) * factor, 4)
        record["avg_cost"] = round(cost, 6)
    return out


def adopt(
    book: dict[str, dict[str, Any]],
    costs: dict[str, float],
    rows: dict[str, dict[str, Any]],
    now: datetime,
) -> dict[str, dict[str, Any]]:
    """Give a plan to names the desk bought before it had plans.

    Without one the first conviction run would sell them for the only reason
    this style refuses: that something else looks better today.
    """
    out = {s: dict(r) for s, r in book.items()}
    for symbol, cost in costs.items():
        if symbol in out or cost <= 0:
            continue
        out[symbol] = {
            **_plan(rows.get(symbol, {}), cost, now),
            "avg_cost": round(cost, 6),
            "why": "bought by the desk before it kept plans",
            "thesis_breakers": [],
        }
    return out


def _plan(row: dict[str, Any], entry: float, now: datetime) -> dict[str, Any]:
    """When to sell again, written down at the purchase.

    What was bought near its high has no target: 10% up it would be gone. That is
    a solid winner or one with momentum. The others go back to their old high.
    Without a usable high the date is the plan.
    """
    solid, high = row.get("kind") == "solid", _num(row.get("high_52w"), 4)
    days = SOLID_DAYS if solid else HOLD_DAYS
    fell = not solid and row.get("setup") != "momentum"
    return {
        "opened_at": now.isoformat(),
        "entry_price": round(entry, 4),
        "kind": row.get("kind"),
        "target_price": high if high and high > entry and fell else None,
        "review_by": (now + timedelta(days=days)).date().isoformat(),
        "setup": row.get("setup"),
        "rebound_power": row.get("rebound_power"),
    }


def exit_reason(
    record: dict[str, Any], check: dict[str, Any] | None, price: float | None, now: datetime
) -> str | None:
    """A reason the code accepts for selling, or None: keep it.

    Three, and only three: the price is back at the old high (what was bought near
    its high has no such target), a year has passed, or two for a solid winner, or
    a fresh company check says the business itself is damaged.
    "It fell" is not one of them, and neither is "something else ranks
    higher". The cycle of 2026-10-23 sold GEN at +12%, six days before its
    results; by the end of the year it stood at +55%.
    """
    target = _num(record.get("target_price"), 4)
    if price is not None and target and price >= target:
        return f"back at the old high ({target:,.2f})"
    try:
        opened = datetime.fromisoformat(str(record["opened_at"]))
        if opened.tzinfo is None:
            opened = opened.replace(tzinfo=timezone.utc)
        solid = record.get("kind") == "solid"
        if now - opened >= timedelta(days=SOLID_DAYS if solid else HOLD_DAYS):
            return "held for two years" if solid else "held for a year"
    except (KeyError, ValueError):
        return "no readable purchase date"
    if check and check.get("thesis") == "broken":
        return f"business damaged: {check.get('why', 'see company check')}"
    return None


def kind_held(
    symbol: str, book: dict[str, dict[str, Any]], rows: dict[str, dict[str, Any]]
) -> str | None:
    """What a stock was bought as. Halfway back to its high it would look like another kind."""
    return (book.get(symbol) or {}).get("kind") or (rows.get(symbol) or {}).get("kind")


def enforce(
    proposed: dict[str, float],
    *,
    prior_weights: dict[str, float],
    book: dict[str, dict[str, Any]],
    checks: dict[str, dict[str, Any]],
    prices: dict[str, float],
    now: datetime,
    blocked: frozenset[str] = frozenset(),
    live_symbols: set[str] | None = None,
    rows: dict[str, dict[str, Any]] | None = None,
    own: list[str] | None = None,
    phase: str = "calm",
    most_names: int = MAX_NAMES,
    most_per_kind: dict[str, int] | None = None,
    limit: float = 1.0,
    groups_of: Callable[[str], dict[str, float]] = lambda symbol: {},
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Apply the desk's rules to what the PM proposed. Returns weights, notes.

    * A new name needs a company check that passed. No check, no purchase.
    * A holding keeps its exact size unless ``exit_reason`` gives the code a
      reason to sell. It is not topped up either: the test bought each company
      once, and a top-up would bring back what the owner had scaled down.
    * A new name gets its full size (``size_for``). The PM picks names, the rule
      sets sizes, and the owner scales the proposal down if he wants less.
    * At most ``most_names`` stocks at any time and ``most_per_kind`` of one kind.
      ``own``, the stocks the owner bought himself, count too. ``limit`` is the
      most that may be invested in total. All of it stops purchases and never
      forces a sale. With more picks than places the solid winners go first, then
      the ones with the most rebound power, and momentum last.
    * ``groups_of`` names the groups a company belongs to and the most each may
      hold. A purchase that does not fit is left out, not made small: the risk
      manager would otherwise shrink every company of that sector.

    ``live_symbols`` is what the broker account holds, when known. A name the
    simulation "owns" but the owner rejected at approval is not a holding, so
    it has to earn its place again rather than be re-proposed for a year.
    """
    rows = rows or {}
    weights: dict[str, float] = {}
    notes: list[dict[str, Any]] = []

    def note(symbol: str, action: str, why: str) -> None:
        notes.append({"symbol": symbol, "action": action, "why": why})

    for symbol, record in book.items():
        prior = float(prior_weights.get(symbol, 0.0))
        owned = live_symbols is None or symbol in live_symbols
        if prior <= 0 or symbol in blocked or not owned:
            continue
        want = float(proposed.get(symbol, 0.0))
        reason = exit_reason(record, checks.get(symbol), prices.get(symbol), now)
        if want < prior * TRIM_TOLERANCE and reason:
            if want > 0:
                weights[symbol] = want
            note(symbol, "sale allowed", reason)
            continue
        weights[symbol] = prior
        if want < prior * TRIM_TOLERANCE:
            note(symbol, "kept", "no accepted reason to sell: target, one year or damaged business")
        elif want > prior / TRIM_TOLERANCE:
            note(
                symbol,
                "not added to",
                "the desk buys a company once. Buy more yourself if you like",
            )

    handled = {s for s in book if s in weights} | {
        n["symbol"] for n in notes if n["action"] == "sale allowed"
    }
    fresh: list[str] = []
    for symbol, weight in proposed.items():
        if symbol in handled or symbol in blocked or weight <= 0:
            continue
        check = checks.get(symbol)
        if not check or not check.get("passes"):
            note(symbol, "not bought", (check or {}).get("why") or "no company check")
            continue
        fresh.append(symbol)

    def kind(symbol: str) -> str | None:
        return kind_held(symbol, book, rows)

    fresh.sort(key=lambda s: (kind(s) != "solid", *_first(rows.get(s) or {}), s))
    for symbol in fresh:
        stocks = [*weights, *(own or [])]
        most = (most_per_kind or {}).get(str(kind(symbol)), most_names)
        if len(stocks) >= most_names:
            note(symbol, "not bought", f"{len(stocks)} stocks already, {most_names} is the most")
            continue
        if sum(kind(s) == kind(symbol) for s in stocks) >= most:
            label = KINDS.get(str(kind(symbol)), "this kind")
            note(symbol, "not bought", f"no free place, at most {most} ({label})")
            continue
        size = size_for(rows.get(symbol) or {}, phase)
        room = limit - sum(weights.values())
        full = "no money left"
        if limit < 1:
            full = f"a market alarm went off within 24 hours, so at most {limit:.0%} is invested"
        for group, most in groups_of(symbol).items():
            left = most - sum(w for s, w in weights.items() if group in groups_of(s))
            if left < room:
                room, full = left, f"enough in one group already: {group}"
        if room < size * MIN_PART:
            note(symbol, "not bought", full)
            continue
        weights[symbol] = round(min(size, room), 4)
    return weights, notes


def update_book(
    book: dict[str, dict[str, Any]],
    weights: dict[str, float],
    *,
    checks: dict[str, dict[str, Any]],
    rows: dict[str, dict[str, Any]],
    prices: dict[str, float],
    now: datetime,
) -> dict[str, dict[str, Any]]:
    """Open a plan for each new name and drop the plans of names sold."""
    out = {s: dict(r) for s, r in book.items() if s in weights}
    for symbol in weights:
        if symbol in out or symbol not in prices:
            continue
        check = checks.get(symbol, {})
        out[symbol] = {
            **_plan(rows.get(symbol, {}), float(prices[symbol]), now),
            "why": check.get("why"),
            "thesis_breakers": check.get("thesis_breakers") or [],
        }
    return out
