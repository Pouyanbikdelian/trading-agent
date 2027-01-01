"""Fundamentals adapter — yfinance ``Ticker.info`` with a Parquet cache.

This is the *cheap* fundamentals source: free, ad-hoc, and patchy. Use it
to bootstrap the quality screen; swap in a paid feed (Tiingo $10/mo,
Polygon $30/mo, IEX) when you need reliable coverage on small caps.

Cache layout
------------
One Parquet under ``<data_dir>/fundamentals.parquet`` with one row per
symbol and columns matching ``Fundamentals`` model fields. Refresh weekly;
the runner doesn't need real-time fundamentals.

Why a single file, not per-symbol like the bar cache: the row count is
small (~1000s) and a single file rewrites atomically, which we want when
the refresh job runs.
"""

from __future__ import annotations

import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from trading.core.logging import logger
from trading.selection.screens import Fundamentals

_REQUIRED_FIELDS = (
    "symbol",
    "sector",
    "industry",
    "marketCap",
    "returnOnEquity",
    "debtToEquity",
    "profitMargins",
    "freeCashflow",
)


def fetch_fundamentals_yf(
    symbols: list[str],
    *,
    downloader: Any | None = None,
    pause_seconds: float = 0.2,
) -> dict[str, Fundamentals]:
    """Pull fundamentals from yfinance one symbol at a time.

    ``downloader`` is yfinance-shaped (anything with ``Ticker(sym).info``).
    Tests inject a fake; production calls ``yfinance`` lazily. ``pause_seconds``
    spaces requests to keep yfinance from rate-limiting us on big universes.
    """
    if downloader is None:
        import yfinance as yf

        downloader = yf

    out: dict[str, Fundamentals] = {}
    for sym in symbols:
        try:
            ticker = downloader.Ticker(sym)
            info: dict[str, Any] = ticker.info or {}
        except Exception as e:
            logger.bind(symbol=sym).warning(f"fundamentals fetch failed: {e!r}")
            continue
        # Map yfinance's camelCase / mixed-case keys to our snake_case model.
        de = info.get("debtToEquity")
        # yfinance returns debt-to-equity as a percent (e.g. 137.4 = 137%).
        if de is not None:
            try:
                de = float(de) / 100.0
            except (TypeError, ValueError):
                de = None
        fcf = _safe_float(info.get("freeCashflow"))
        revenue = _safe_float(info.get("totalRevenue"))
        cap = _safe_float(info.get("marketCap"))
        giant, today = (cap or 0.0) >= YEARLY_FROM, datetime.now(tz=timezone.utc).date().isoformat()
        out[sym] = Fundamentals(
            symbol=sym,
            sector=info.get("sector"),
            industry=info.get("industry"),
            market_cap=cap,
            roe=_safe_float(info.get("returnOnEquity")),
            debt_to_equity=de,
            profit_margin=_safe_float(info.get("profitMargins")),
            free_cash_flow_positive=None if fcf is None else fcf > 0,
            name=info.get("longName") or info.get("shortName"),
            gross_margin=_safe_float(info.get("grossMargins")),
            operating_margin=_safe_float(info.get("operatingMargins")),
            fcf_margin=fcf / revenue if fcf is not None and revenue and revenue > 0 else None,
            revenue_growth=_safe_float(info.get("revenueGrowth")),
            earnings_growth=_safe_float(info.get("earningsGrowth")),
            return_on_assets=_safe_float(info.get("returnOnAssets")),
            trailing_pe=_safe_float(info.get("trailingPE")),
            forward_pe=_safe_float(info.get("forwardPE")),
            worst_margin=_worst_margin(sym, ticker) if giant else None,
            yearly_as_of=today if giant else None,
            as_of=today,
        )
        time.sleep(pause_seconds)
    return out


#: From this market value on, the yearly accounts are fetched too (one more request).
YEARLY_FROM = 3e11


def _worst_margin(symbol: str, ticker: Any) -> float | None:
    """The lowest yearly profit margin Yahoo has (four years), or None."""
    try:
        table = ticker.get_income_stmt(freq="yearly")
        profit, sales = (
            pd.to_numeric(table.loc[row], errors="coerce") for row in ("NetIncome", "TotalRevenue")
        )
        margins = (profit / sales.where(sales > 0)).dropna()
    except Exception as e:
        logger.bind(symbol=symbol).warning(f"no yearly accounts: {e!r}")
        return None
    return float(margins.min()) if len(margins) >= 3 else None


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return f


#: A row older than this is refreshed before a conviction decision reads it.
#: One quarter would be enough for the accounts; a month also catches a name
#: whose valuation fields have moved with the price.
MAX_ROW_AGE_DAYS = 30


def _row_is_current(row: Fundamentals | None, today: date, max_age_days: int) -> bool:
    """False for a missing, undated (pre-2027 cache) or old row.

    A giant without its yearly accounts is asked for at once, and then once a day.
    """
    if row is None or not row.as_of:
        return False
    if (row.market_cap or 0.0) >= YEARLY_FROM and row.worst_margin is None:
        return row.yearly_as_of == today.isoformat()
    try:
        return (today - date.fromisoformat(row.as_of)).days <= max_age_days
    except ValueError:
        return False


def ensure_fundamentals(
    path: Path,
    symbols: list[str],
    *,
    max_age_days: int = MAX_ROW_AGE_DAYS,
    budget_s: float = 240.0,
    downloader: Any | None = None,
    today: date | None = None,
) -> dict[str, Fundamentals]:
    """Return the cache with every name in ``symbols`` topped up if old.

    Only the names a decision is about to use are fetched, in the order
    given, inside a time budget: Yahoo throttles a 500-name bulk pass
    (2026-11-20: 145 of 515 failed), and a PM run must not hang on it. What
    the budget did not reach stays missing, and the board says so.
    """
    today = today or datetime.now(tz=timezone.utc).date()
    cache = read_fundamentals_cache(path)
    due = [
        s for s in dict.fromkeys(symbols) if not _row_is_current(cache.get(s), today, max_age_days)
    ]
    if not due:
        return cache
    started = time.monotonic()
    fresh: dict[str, Fundamentals] = {}
    for i in range(0, len(due), 10):
        if time.monotonic() - started > budget_s:
            break
        fresh.update(fetch_fundamentals_yf(due[i : i + 10], downloader=downloader))
    # An empty Yahoo answer carries a symbol and nothing else. Keep the old
    # row in that case rather than replace numbers with blanks.
    useful = {s: f for s, f in fresh.items() if f.market_cap is not None or s not in cache}
    if useful:
        cache = {**cache, **useful}
        write_fundamentals_cache(path, cache)
    logger.bind(component="data").info(
        f"fundamentals top-up: {len(useful)}/{len(due)} refreshed of {len(symbols)} requested"
    )
    return cache


# -------------------------------------------------------------- cache I/O ----


def write_fundamentals_cache(
    path: Path,
    fundamentals: dict[str, Fundamentals],
) -> None:
    """Overwrite the Parquet cache with one row per symbol."""
    if not fundamentals:
        return
    rows = [f.model_dump() for f in fundamentals.values()]
    df = pd.DataFrame(rows)
    df["_refreshed_at"] = datetime.now(tz=timezone.utc)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow", index=False)


def read_fundamentals_cache(path: Path) -> dict[str, Fundamentals]:
    """Read the Parquet cache back into a {symbol: Fundamentals} dict.
    Returns ``{}`` if the file doesn't exist — the screen treats that as
    'no fundamentals available' and skips the quality + sector-momentum
    checks gracefully."""
    if not path.exists():
        return {}
    df = pd.read_parquet(path)
    out: dict[str, Fundamentals] = {}
    for _, row in df.iterrows():
        kwargs = {k: v for k, v in row.items() if k != "_refreshed_at"}
        # Pandas turns missing values into pd.NA / NaN; pydantic wants None.
        kwargs = {k: (None if pd.isna(v) else v) for k, v in kwargs.items()}
        try:
            f = Fundamentals(**kwargs)
        except Exception as e:
            logger.bind(symbol=kwargs.get("symbol")).warning(
                f"skipping malformed fundamentals row: {e!r}"
            )
            continue
        out[f.symbol] = f
    return out
