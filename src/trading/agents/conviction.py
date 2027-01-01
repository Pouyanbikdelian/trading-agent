"""Conviction desk: best-in-class companies at a genuinely low price.

Why this exists (2027-01-01). The owner's stated style is "top notch, best in
class, when the price is genuinely low, and in a year there is a big chance of
selling higher". That rule had been in the PM's prompt since August as an
operator lesson, and the PM could not follow it: the only list it was allowed
to pick from ranked five-month momentum. On 2026-11-09 it held MRNA at the top
of its 52-week range and planned to sell "if it falls below the 0.8
percentile", i.e. if it got cheaper. Six of the fifteen watchlist names were
not even in the PM's permitted universe, and the watchlist itself only drew
charts on the dashboard.

What is measured here, and what is not
--------------------------------------
``scripts/conviction_study.py`` tested this on S&P 500 members as they were at
the time (2018 to May 2026, accounts as first filed), buying after a sudden
drop and selling at the old high or after a year:

* **How low is low enough: 35% below the high.** A company that passes the
  quality tests and is worth $20bn or more made money in 81% of cases, +37% on
  average, 16 points more than SPY (90% range +9 to +21; without 2020: +15).
  The lead grows with the discount, from +9 at 25% to +22 at 45%.
* **Between 25% and 35% below the high there was no lead** (0 points). Under
  $20bn there was none that could be told from luck (+6, range -4 to +16).
  Such names get half the size.
* **Quality matters.** At the same discount, companies that failed the tests
  only matched SPY outside 2020 (-1). Count the ones that later fell out of
  the index, which the price data leaves out, and the weaker companies trail
  SPY by 6 while the best still lead by 9 (since 2022, 25% below the high).
* Without the sudden drop the lead shrinks to +5. That is the weaker second
  screen.
* An 8-20% trailing stop gives up two thirds of the lead: these names shake
  before they recover. Waiting up to 20 sessions after the drop cost little,
  so there is time to check the company first.

What to keep in mind: the 35% line and the size line were chosen after looking
at seven features, so the future will be less kind. Most of these trades came
in three market sell-offs (2020, 2022, 2025). And no screen can tell a passing
problem from a permanent one. That is the company check's job
(``agents/company_check.py``), and it is scored like any other agent.

Nothing here calls a model, fetches data or creates an order. The board is a
list of names to check; ``enforce`` is the code behind the PM's charter.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from math import isfinite
from pathlib import Path
from typing import Any

import pandas as pd

from trading.core.logging import logger
from trading.selection.screens import Fundamentals

SOURCES = ("watchlist", "sudden_drop", "on_sale")
LABELS = {
    "watchlist": "your watchlist",
    "sudden_drop": "sudden drop",
    "on_sale": "on sale",
    "holding": "holding",
}
#: How many names each screen sends to the company check, watchlist first.
REVIEW_SLOTS: dict[str, int] = {"watchlist": 5, "sudden_drop": 4, "on_sale": 2}

# --- the setup, exactly as tested in scripts/conviction_study.py
SUDDEN_1D = -0.08  #: one-day move against SPY that counts as sudden
SUDDEN_3D = -0.10  #: the same over three sessions
ON_SALE = -0.25  #: worth a look from here, at half size
DEEP = -0.35  #: genuinely low: from here the setup beat SPY
BIG = "worth $20bn+"  #: the quality test a full-size name may not fail
SETUP_SESSIONS = 20  #: a sudden drop stays a valid setup this long
MIN_BARS = 60
#: A series this far behind SPY is an old price, not a low one.
MAX_LAG_DAYS = 4

# --- quality: the share of these tests a company must pass
QUALITY_PASS = 0.70
MIN_TESTS = 5

# --- portfolio rules, enforced in code by ``enforce``
MAX_NAMES = 8
MAX_WEIGHT = 0.10
#: For a name that is not genuinely low yet, is small, or does not earn money
#: (quantum, for one): the lead over SPY was nil, and some of these go to zero.
MAX_WEIGHT_HALF = 0.05
HOLD_DAYS = 365
#: A cut of more than a fifth is a sale, not a trim, and needs a reason.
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


def price_facts(close: pd.Series, bench: pd.Series) -> dict[str, Any] | None:
    """What the price did, measured against SPY over the same sessions."""
    p = close.dropna().astype(float)
    if len(p) < MIN_BARS or float(p.iloc[-1]) <= 0:
        return None
    b = bench.reindex(p.index, method="ffill").astype(float)
    last = float(p.iloc[-1])
    year = p.iloc[-252:]
    high, low = float(year.max()), float(year.min())
    rel1 = p.pct_change(fill_method=None) - b.pct_change(fill_method=None)
    rel3 = p.pct_change(3, fill_method=None) - b.pct_change(3, fill_method=None)

    facts: dict[str, Any] = {
        "last": _num(last, 2),
        "high_52w": _num(high, 2),
        "off_52w_high": _num(last / high - 1, 3),
        "above_52w_low": _num(last / low - 1, 3),
        "buy_zone_below": _num(high * (1 + DEEP), 2),
        "ret_1w": _num(last / float(p.iloc[-6]) - 1, 3) if len(p) > 5 else None,
        "ret_1m": _num(last / float(p.iloc[-22]) - 1, 3) if len(p) > 21 else None,
        "vs_200d_average": _num(last / float(p.iloc[-200:].mean()) - 1, 3)
        if len(p) >= 200
        else None,
        "bars": len(p),
    }
    window = pd.DataFrame({"d1": rel1, "d3": rel3}).iloc[-SETUP_SESSIONS:]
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


def setup_of(facts: dict[str, Any]) -> str | None:
    """Which reason to look there is, if any.

    ``sudden_drop``    fell hard lately and is at least 25% below its high
    ``on_sale``        no sudden drop, but at least 35% below
    ``getting_cheap``  no drop, 25-35% below: of interest for the watchlist only
    """
    off = facts.get("off_52w_high")
    if off is None or off > ON_SALE:
        return None
    if facts.get("sudden_drop"):
        return "sudden_drop"
    return "on_sale" if off <= DEEP else "getting_cheap"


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
    setup: str | None,
) -> dict[str, Any]:
    drop = facts.get("sudden_drop") or {}
    return {
        "source": source,
        "symbol": symbol,
        "name": fund.name if fund else None,
        "sector": fund.sector if fund else None,
        "setup": setup,
        # The two things that separated purchases that beat SPY from the rest.
        "full_size": (facts.get("off_52w_high") or 0.0) <= DEEP and BIG not in qual["failed"],
        "quality_share": qual["share"],
        "quality_failed": qual["failed"],
        **{k: v for k, v in facts.items() if k != "sudden_drop"},
        "drop_vs_spy": drop.get("size_vs_spy"),
        "drop_date": drop.get("date"),
        "drop_sessions_ago": drop.get("sessions_ago"),
        "since_drop": drop.get("since_then"),
    }


def _score(row: dict[str, Any]) -> float:
    """Who is checked first, in the order the study ranks them.

    Genuinely low and large, then a sudden drop, then quality and depth.
    """
    return (
        (2.0 if row["full_size"] else 0.0)
        + (1.0 if row["setup"] == "sudden_drop" else 0.0)
        + 0.5 * float(row["quality_share"] if row["quality_share"] is not None else 0.5)
        + min(abs(float(row["off_52w_high"] or 0.0)), 0.6)
    )


def setup_symbols(closes: dict[str, pd.Series], bench: pd.Series) -> list[str]:
    """Names whose price alone qualifies, cheapest to compute first.

    The caller refreshes fundamentals for these only, so 500 companies never
    have to be looked up to judge thirty.
    """
    out = []
    for symbol, series in closes.items():
        facts = price_facts(series, bench)
        if facts and setup_of(facts) in ("sudden_drop", "on_sale"):
            out.append((symbol, facts["off_52w_high"], bool(facts.get("sudden_drop"))))
    out.sort(key=lambda r: (not r[2], r[1]))
    return [r[0] for r in out]


def build_conviction_board(
    closes: dict[str, pd.Series],
    *,
    bench: pd.Series,
    fundamentals: dict[str, Fundamentals],
    watchlist: list[str],
    holdings: list[str] | None = None,
) -> dict[str, Any]:
    """Every watchlist name, plus the best companies in the tested setup.

    ``holdings`` are names already owned. They are measured whether or not
    they are still cheap, so the PM never judges a position without figures.
    """
    watch = list(dict.fromkeys(s.upper() for s in watchlist))
    owned = {s.upper() for s in holdings or []}
    bench = bench.dropna()
    screens: dict[str, list[dict[str, Any]]] = {s: [] for s in SOURCES}
    status: list[dict[str, Any]] = []
    held_rows: list[dict[str, Any]] = []
    no_accounts: list[str] = []
    measured: set[str] = set()
    for symbol, series in closes.items():
        series = series.dropna()
        if series.empty or (bench.index[-1] - series.index[-1]).days > MAX_LAG_DAYS:
            continue
        facts = price_facts(series, bench)
        if facts is None:
            continue
        measured.add(symbol)
        setup = setup_of(facts)
        fund = fundamentals.get(symbol)
        qual = quality(fund)
        if symbol in owned:
            held_rows.append(_row("holding", symbol, facts, qual, fund, setup))
        if symbol in watch:
            row = _row("watchlist", symbol, facts, qual, fund, setup)
            status.append(row)
            if setup:
                screens["watchlist"].append(row)
            continue
        if setup not in ("sudden_drop", "on_sale"):
            continue
        if qual["share"] is None:
            no_accounts.append(symbol)
            continue
        if qual["share"] >= QUALITY_PASS:
            row = _row(setup, symbol, facts, qual, fund, setup)
            # Without the drop there is no lead left for a small company.
            if setup == "sudden_drop" or row["full_size"]:
                screens[setup].append(row)
    for rows in screens.values():
        rows.sort(key=lambda r: (-_score(r), r["symbol"]))
    status.sort(key=lambda r: r["off_52w_high"] or 0.0)

    warnings = []
    missing = sorted((set(watch) | owned) - measured)
    if missing:
        warnings.append(f"no current prices for: {', '.join(missing)}")
    if no_accounts:
        warnings.append(
            f"{len(no_accounts)} cheap names skipped, no company accounts on file: "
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
        "warnings": warnings,
        "note": (
            "A setup is a reason to check the company, not a buy signal. sudden_drop with "
            "full_size=true is the tested one. full_size=false has only matched SPY."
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
    from trading.data.fundamentals_source import ensure_fundamentals, read_fundamentals_cache

    try:
        watch = watchlist_symbols(state_dir)
        owned = sorted(set(load_book(state_dir)) | set(live_positions(state_dir) or {}))
        have = dict(closes)
        for symbol in dict.fromkeys(["SPY", *watch, *owned]):
            if symbol not in have:
                series = load(symbol)
                if series is not None and not series.empty:
                    have[symbol] = series
        bench = have.pop("SPY", None)
        if bench is None:
            raise ValueError("no SPY prices")
        wanted = list(dict.fromkeys([*watch, *owned, *setup_symbols(have, bench)]))
        funds = (
            ensure_fundamentals(fundamentals_path, wanted)
            if refresh
            else read_fundamentals_cache(fundamentals_path)
        )
        return build_conviction_board(
            have, bench=bench, fundamentals=funds, watchlist=watch, holdings=owned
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
) -> list[dict[str, str]]:
    """Who gets a company check, in order, each with the role it plays.

    ``holding``   owned by this desk: is the reason to own it intact?
    ``candidate`` could become a new position.
    ``advice``    the owner's own shares (``hands_off``: pinned with /hold, or
                  bought by hand). The desk may never trade them, but the
                  owner asked for a view on exactly these names, so they are
                  checked and reported, and never turned into an order.
    """
    picked: dict[str, str] = {s: "holding" for s in sorted(holdings - hands_off - excluded)}
    slots = board.get("review_slots") or {}
    screens = board.get("screens") or {}
    for source in board.get("sources") or SOURCES:
        taken = 0
        for row in screens.get(source) or []:
            symbol = str(row.get("symbol", "")).upper()
            if not symbol or symbol in excluded or symbol in picked:
                continue
            if taken >= int(slots.get(source, 0)):
                break
            picked[symbol] = "advice" if symbol in hands_off else "candidate"
            taken += 1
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


def _snapshot(state_dir: Path | str) -> list[Any] | None:
    """The account's open positions as last seen, or None without a snapshot."""
    try:
        from trading.runner.state import RunnerStore

        snap = RunnerStore(Path(state_dir) / "runner.db").latest_snapshot()
    except Exception as exc:
        logger.bind(component="conviction").warning(f"no account snapshot: {exc!r}")
        return None
    if snap is None:
        return None
    return [p for p in snap.positions.values() if float(p.quantity) != 0.0]


def live_positions(state_dir: Path | str) -> dict[str, float] | None:
    """Symbol -> average cost of what the broker account holds, or None.

    None means "no snapshot", which is not the same as "holds nothing".
    """
    positions = _snapshot(state_dir)
    if positions is None:
        return None
    return {p.instrument.symbol.upper(): float(p.avg_price) for p in positions}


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
    positions = _snapshot(state_dir)
    if positions is None:
        return None
    try:
        desk = _bought_by_desk(state_dir)
    except Exception as exc:
        logger.bind(component="conviction").error(f"order ledger unreadable: {exc!r}")
        desk = {}
    plans = load_book(state_dir)
    own: set[str] = set()
    for p in positions:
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
        high = _num(rows.get(symbol, {}).get("high_52w"), 4)
        out[symbol] = {
            "opened_at": now.isoformat(),
            "entry_price": round(cost, 4),
            "avg_cost": round(cost, 6),
            "target_price": high if high and high > cost else None,
            "review_by": (now + timedelta(days=HOLD_DAYS)).date().isoformat(),
            "setup": None,
            "why": "bought by the desk before it kept plans",
            "thesis_breakers": [],
        }
    return out


def exit_reason(
    record: dict[str, Any], check: dict[str, Any] | None, price: float | None, now: datetime
) -> str | None:
    """A reason the code accepts for selling, or None: keep it.

    Three, and only three: the price is back at the old high, a year has
    passed, or a fresh company check says the business itself is damaged.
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
        if now - opened >= timedelta(days=HOLD_DAYS):
            return "held for a year"
    except (KeyError, ValueError):
        return "no readable purchase date"
    if check and check.get("thesis") == "broken":
        return f"business damaged: {check.get('why', 'see company check')}"
    return None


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
    half_size: frozenset[str] = frozenset(),
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Apply the desk's rules to what the PM proposed. Returns weights, notes.

    * A new name needs a company check that passed. No check, no purchase.
    * A holding stays unless ``exit_reason`` gives the code a reason.
    * ``half_size`` names (not genuinely low yet, or small) and companies that
      lose money get at most half the usual weight. Eight names is the most.

    ``live_symbols`` is what the broker account holds, when known. A name the
    simulation "owns" but the owner rejected at approval is not a holding, so
    it has to earn its place again rather than be re-proposed for a year.
    """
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
        check = checks.get(symbol)
        if want > prior and not (check and check.get("passes")):
            note(symbol, "not added to", (check or {}).get("why") or "no company check")
            want = prior
        elif want > max(prior, MAX_WEIGHT_HALF) and symbol in half_size:
            want = max(prior, MAX_WEIGHT_HALF)
            note(symbol, "capped", f"not genuinely low, or small, so at most {want:.0%}")
        reason = exit_reason(record, check, prices.get(symbol), now)
        if want >= prior * TRIM_TOLERANCE:
            weights[symbol] = min(want, MAX_WEIGHT)
        elif reason is None:
            weights[symbol] = min(prior, MAX_WEIGHT)
            note(symbol, "kept", "no accepted reason to sell: target, one year or damaged business")
        else:
            if want > 0:
                weights[symbol] = want
            note(symbol, "sale allowed", reason)

    handled = {s for s in book if s in weights} | {
        n["symbol"] for n in notes if n["action"] == "sale allowed"
    }
    fresh: list[tuple[str, float]] = []
    for symbol, weight in proposed.items():
        if symbol in handled or symbol in blocked or weight <= 0:
            continue
        check = checks.get(symbol)
        if not check or not check.get("passes"):
            note(symbol, "not bought", (check or {}).get("why") or "no company check")
            continue
        loses_money = check.get("tier") == "pre_profit"
        cap = MAX_WEIGHT_HALF if loses_money or symbol in half_size else MAX_WEIGHT
        if weight > cap:
            why = "loses money" if loses_money else "not genuinely low, or small"
            note(
                symbol,
                "capped",
                f"{weight:.0%} cut to {cap:.0%}" + (f": {why}" if cap < MAX_WEIGHT else ""),
            )
        fresh.append((symbol, min(float(weight), cap)))
    fresh.sort(key=lambda r: (-r[1], r[0]))
    room = max(0, MAX_NAMES - len(weights))
    for symbol, weight in fresh[:room]:
        weights[symbol] = weight
    for symbol, _ in fresh[room:]:
        note(symbol, "not bought", f"the book already holds {MAX_NAMES} names")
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
        facts, check = rows.get(symbol, {}), checks.get(symbol, {})
        entry = float(prices[symbol])
        high = _num(facts.get("high_52w"), 4)
        out[symbol] = {
            "opened_at": now.isoformat(),
            "entry_price": round(entry, 4),
            # Never a target below the entry: with no usable high on file the
            # one-year limit is the plan.
            "target_price": high if high and high > entry else None,
            "review_by": (now + timedelta(days=HOLD_DAYS)).date().isoformat(),
            "setup": facts.get("setup"),
            "why": check.get("why"),
            "thesis_breakers": check.get("thesis_breakers") or [],
        }
    return out
