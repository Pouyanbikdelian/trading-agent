"""Which market alarms are worth having? The test behind runtime/market_signal.py.

Every rule gets the same two questions, on the S&P 500 and the VIX since 1990:

* a warning: how often did the S&P fall another 10% within three months of it,
  against any ordinary day?
* a buy signal: what did the S&P do six and twelve months later, against any
  ordinary day?

Each answer is split into 1990-2007 and 2008-today. A rule that only works in
one half is luck. The rules that failed are kept in the output on purpose: the
famous ones are in there, and somebody will suggest them again.

    python scripts/market_signal_study.py                # downloads from Yahoo
    python scripts/market_signal_study.py --prices x.csv # columns: date,sp,vix
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from trading.runtime.market_signal import CLEAR_MARGIN, PANIC_VIX, TREND_DAYS, signal_path

QUARTER, HALF_YEAR, YEAR = 63, 126, 252
HALVES = (("all", "1990", "2100"), ("90-07", "1990", "2008"), ("08-now", "2008", "2100"))
COST = 0.0005  #: per switch, when the rules are acted on


def load(path: Path | None) -> pd.DataFrame:
    if path:
        return pd.read_csv(path, index_col=0, parse_dates=True)[["sp", "vix"]].dropna()
    import yfinance as yf

    raw = yf.download("^GSPC ^VIX", start="1990-01-01", auto_adjust=False, group_by="ticker")
    return pd.DataFrame({"sp": raw["^GSPC"]["Close"], "vix": raw["^VIX"]["Close"]}).dropna()


def later(price: pd.Series, days: int) -> pd.Series:
    """Return over the next ``days`` sessions."""
    return price.shift(-days) / price - 1


def worst(price: pd.Series, days: int) -> pd.Series:
    """Deepest point below today within the next ``days`` sessions."""
    low = price[::-1].rolling(days + 1, min_periods=days + 1).min()[::-1]
    return low / price - 1


def starts(condition: pd.Series, gap: int = 21) -> pd.DatetimeIndex:
    """First day of each spell; a break shorter than ``gap`` is the same spell."""
    days, last = [], -(10**9)
    for i, on in enumerate(condition.fillna(False).to_numpy()):
        if on:
            if i - last > gap:
                days.append(i)
            last = i
    return condition.index[days]


def warning_row(name: str, days: pd.DatetimeIndex, price: pd.Series) -> dict[str, object]:
    dip = worst(price, QUARTER)
    row: dict[str, object] = {"rule": name}
    for label, a, b in HALVES:
        span = (price.index >= a) & (price.index < b)
        some, any_day = dip.reindex(days[(days >= a) & (days < b)]).dropna(), dip[span].dropna()
        if len(any_day):
            row[f"n {label}"] = len(some)
            row[f"fell 10% {label}"] = f"{(some <= -0.10).mean():.0%}" if len(some) else "-"
            row[f"any day {label}"] = f"{(any_day <= -0.10).mean():.0%}"
    return row


def buy_row(name: str, days: pd.DatetimeIndex, price: pd.Series) -> dict[str, object]:
    row: dict[str, object] = {"rule": name, "n": len(days)}
    for label, h in (("6m", HALF_YEAR), ("12m", YEAR)):
        after = later(price, h)
        some = after.reindex(days).dropna()
        row[label] = f"{some.mean():+.1%} up {(some > 0).mean():.0%}"
        row[f"any day {label}"] = f"{after.mean():+.1%} up {(after.dropna() > 0).mean():.0%}"
    row["next 3m low"] = f"{worst(price, QUARTER).reindex(days).mean():+.1%}"
    return row


def act_on(out: pd.Series, price: pd.Series, name: str) -> dict[str, object]:
    """In the index except while ``out`` is on, decided one day before."""
    hold = (~out.shift(1, fill_value=False)).astype(float)
    daily = price.pct_change().fillna(0) * hold - COST * hold.diff().abs().fillna(0)
    row: dict[str, object] = {"acted on": name}
    for label, a, b in HALVES:
        r = daily[(daily.index >= a) & (daily.index < b)]
        if len(r) < YEAR:
            continue
        wealth = (1 + r).cumprod()
        row[f"a year {label}"] = f"{wealth.iloc[-1] ** (YEAR / len(r)) - 1:.1%}"
        row[f"worst fall {label}"] = f"{(wealth / wealth.cummax() - 1).min():.0%}"
    row["out of the market"] = f"{1 - hold.mean():.0%}"
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prices", type=Path, help="CSV with date, sp, vix")
    parser.add_argument("--save", type=Path, help="write the daily signal to this CSV")
    args = parser.parse_args()

    path = signal_path(load(args.prices))
    sp, vix, average = path["sp"], path["vix"], path["average"]
    risk = path["risk"].astype(bool)
    high = sp / sp.rolling(YEAR, min_periods=200).max() - 1
    below = sp < average
    falling = average < average.shift(20)
    print(f"{sp.index[0].date()} to {sp.index[-1].date()}, {len(sp)} sessions\n")

    began = risk.index[risk & ~risk.shift(1, fill_value=False)]
    ended = risk.index[~risk & risk.shift(1, fill_value=False)]
    warnings = {
        "1% below the 200-day average": below & (sp < average * 0.99),
        "50-day under the 200-day average": sp.rolling(50).mean() < average,
        "VIX up 30% in a week": vix / vix.shift(5) - 1 > 0.30,
        "VIX up 50% in a week": vix / vix.shift(5) - 1 > 0.50,
        "VIX over 20 and 1.25x its quarter": (vix > 20) & (vix > 1.25 * vix.rolling(63).mean()),
        "5% below the high": high <= -0.05,
        "calm near the high (VIX under 13)": (vix < 13) & (high > -0.01),
        "VIX rising while the S&P is at its high": (vix > 1.35 * vix.rolling(21).min())
        & (high > -0.02)
        & (vix > 15),
        "below a falling average, VIX over 25": below & falling & (vix > 25),
        "below the average, VIX under actual swings": below & (vix < path["realised"]),
    }
    rows = [warning_row(name, starts(rule), sp) for name, rule in warnings.items()]
    rows.append(warning_row("=> RISK AHEAD (the last two, joined)", began, sp))
    print("WARNINGS: another 10% fall within three months?")
    print(pd.DataFrame(rows).to_string(index=False), "\n")

    trough = vix.rolling(42).max()
    buys = {
        "VIX peaked over 30, now 30% lower": (trough >= 30) & (vix <= 0.7 * trough),
        "VIX 30 or more": vix >= 30,
        "new high after a 10% fall": (high >= 0) & (high.rolling(200).min() <= -0.10),
        "10% off the low after a 15% fall": (sp / sp.rolling(63).min() - 1 >= 0.10)
        & (high.rolling(63).min() <= -0.15),
    }
    rows = [buy_row(name, starts(rule, 63), sp) for name, rule in buys.items()]
    rows.append(buy_row("=> ALL CLEAR (risk ahead ends)", ended, sp))
    rows.append(buy_row(f"=> PANIC (VIX {PANIC_VIX:.0f})", path.index[path["panic"]], sp))
    print("BUY SIGNALS")
    print(pd.DataFrame(rows).to_string(index=False), "\n")

    plain, state = [], False
    for is_below, is_clear in zip(below, sp > average * CLEAR_MARGIN, strict=True):
        state = (not is_clear) if state else bool(is_below)
        plain.append(state)
    acted = [
        act_on(pd.Series(False, index=sp.index), sp, "hold"),
        act_on(risk, sp, "out while risk ahead"),
        act_on(pd.Series(plain, index=sp.index), sp, f"out below the {TREND_DAYS}-day average"),
    ]
    print("ACTING ON IT (before dividends and interest)")
    print(pd.DataFrame(acted).to_string(index=False), "\n")
    print("Risk ahead began:", ", ".join(str(d.date()) for d in began))
    print("Panic:", ", ".join(str(d.date()) for d in path.index[path["panic"]]))
    print(f"Now: risk ahead is {'ON' if risk.iloc[-1] else 'off'}")
    if args.save:
        path.to_csv(args.save)


if __name__ == "__main__":
    main()
