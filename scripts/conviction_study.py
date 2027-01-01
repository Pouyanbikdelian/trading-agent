"""Does "a great company, suddenly cheap" pay? The desk's first rule, since replaced.

``market_plan_study.py`` holds the rule in use and borrows the data loading from
here. This rule looked good up to May 2025. The 33 purchases it made after that,
followed to 31 December 2026, averaged 0% while the S&P made 11%: nearly all of
them were slow movers (rebound power under 1.3).

The rule under test: a company that passes the quality tests
and is worth $20bn or more drops hard against SPY within three sessions and
stands at least 35% below its 52-week high. Bought at the next close, sold at
the old high or after a year, 0.2% costs.

What keeps it honest:

* only companies that were in the S&P 500 on that day (not today's members);
* accounts as they were first filed, known one day later;
* one purchase per company per quarter, and ranges that treat all purchases in
  one month as a single bet, because they mostly are;
* results with and without 2020, and since 2023 alone.

What it can only partly fix: companies that left the index have no prices in the
local cache, which flatters every result, the weak companies' most of all.
``conviction_study_left_index.csv`` holds purchases in 16 such companies since
2022, from IBKR prices. Eight were drawn by rule from the 32 that shrank out of
the index, so each of their purchases stands for four. The other eight had once
looked like quality. Whether each passed the tests on the day is from memory of
its accounts, not from filings: good enough for a sanity check, no more.

Mind the search: depth and size were picked after looking at seven features.

Needs the local price cache (``data/parquet``), the filed accounts from
``scripts/quality_short_backtest.py`` and, for the alarm split, an S&P/VIX file
(see ``scripts/market_signal_study.py``).

    python scripts/conviction_study.py [--prices spvix.csv]
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from trading.agents.conviction import MIN_TESTS, QUALITY_PASS, SUDDEN_1D, SUDDEN_3D

ROOT = Path(__file__).resolve().parents[1]
ACCOUNTS = "output/quality_short/fundamentals_pit.parquet"
LEFT_INDEX = Path(__file__).with_name("conviction_study_left_index.csv")
MEMBERS = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Ticker%20Intervals.csv"
)
YEAR, GAP, COST = 252, 63, 0.002
ON_SALE, DEEP = -0.25, -0.35  #: the depths this first rule worked with
#: Share counts for companies whose filings give none, or only one class of them.
#: Today's number for every year: close enough to tell $20bn or $500bn apart.
#: Until they were added, Google and Meta were missing from every table.
SHARES = {
    "META": 2.55e9, "GOOG": 12.5e9, "GOOGL": 12.5e9, "V": 2.0e9, "MA": 0.95e9, "BRK-B": 2.2e9,
    "DELL": 0.70e9, "PLTR": 2.2e9, "APP": 0.34e9, "ABNB": 0.63e9, "EL": 0.36e9, "LEN": 0.28e9,
    "DASH": 0.41e9, "SHOP": 1.29e9, "COIN": 0.24e9, "HOOD": 0.88e9, "TTD": 0.49e9, "STZ": 0.185e9,
    "EXPE": 0.135e9, "XYZ": 0.62e9, "MKC": 0.268e9, "RL": 0.062e9, "BF-B": 0.47e9, "HRL": 0.55e9,
    "TSN": 0.355e9, "UHS": 0.064e9, "DDOG": 0.34e9, "SPG": 0.33e9, "CME": 0.36e9, "FOXA": 0.45e9,
    "CRWD": 0.245e9, "BLK": 0.155e9, "GEHC": 0.455e9, "GEV": 0.273e9, "VEEV": 0.16e9,
    "SNDK": 0.147e9, "IBKR": 1.7e9,
}  # fmt: skip
#: Tickers that changed name while the company stayed in the index.
RENAMED = {
    "FB": "META", "NLOK": "GEN", "SYMC": "GEN", "ANTM": "ELV", "FISV": "FI", "UTX": "RTX",
    "WLTW": "WTW", "HCP": "DOC", "PEAK": "DOC", "BLL": "BALL", "PKI": "RVTY", "ABC": "COR",
    "HRS": "LHX", "LB": "BBWI", "CBS": "PARA", "VIAC": "PARA", "MYL": "VTRS", "RE": "EG",
    "CDAY": "DAY", "FLT": "CPAY", "SQ": "XYZ", "MMC": "MRSH", "TMK": "GL", "JEC": "J",
    "BBT": "TFC", "COG": "CTRA", "WRK": "SW", "HFC": "DINO", "PSKY": "PARA", "DWDP": "DD",
    "ARNC": "HWM", "KORS": "CPRI", "PCLN": "BKNG", "WYN": "TNL", "CTL": "LUMN", "UA.C": "UA",
}  # fmt: skip
SPLITS = np.array([1.5, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30, 50])
SPLITS = np.concatenate([SPLITS, 1 / np.array([2, 3, 4, 5, 8, 10])])


def load_prices(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(close, adjusted close), one column per symbol."""
    close, adjusted = {}, {}
    for kind in ("equity", "etf"):
        for file in sorted((root / "data" / "parquet" / kind).glob("*/1[Dd].parquet")):
            symbol = file.parent.name
            if symbol in close:
                continue
            bars = pd.read_parquet(file)
            bars.index = pd.to_datetime(bars.index).tz_localize(None).normalize()
            bars = bars[~bars.index.duplicated(keep="last")]
            close[symbol] = bars["close"]
            adjusted[symbol] = bars.get("adj_close", bars["close"])
    return pd.DataFrame(close).sort_index(), pd.DataFrame(adjusted).sort_index()


def membership(source: str, days: pd.DatetimeIndex, symbols: pd.Index) -> pd.DataFrame:
    table = pd.read_csv(source, parse_dates=["start_date", "end_date"])
    member = pd.DataFrame(False, index=days, columns=symbols)
    for row in table.itertuples():
        end = row.end_date if pd.notna(row.end_date) else pd.Timestamp.max
        # A list, not a set: the order decides which listing a renamed ticker
        # lands on, and a set would change it from run to run.
        for name in (row.ticker, RENAMED.get(row.ticker, ""), str(row.ticker).replace(".", "-")):
            if name in member.columns and end >= days[0]:
                member.loc[(days >= row.start_date) & (days < end), name] = True
                break
    return member


def split_adjusted_shares(shares: pd.DataFrame) -> pd.DataFrame:
    """Filed share counts put on today's basis, or a 10:1 split looks like growth."""
    factor = pd.DataFrame(1.0, index=shares.index, columns=shares.columns)
    for symbol in shares.columns:
        for day, jump in (shares[symbol] / shares[symbol].shift(1)).items():
            if np.isfinite(jump) and not 0.6 <= jump <= 1.4:
                nearest = SPLITS[np.argmin(abs(np.log(SPLITS / jump)))]
                if abs(np.log(nearest / jump)) < 0.06:
                    factor.loc[factor.index < day, symbol] *= nearest
    return shares * factor


def quality(filed: pd.DataFrame, close: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(share of the seven tests passed, market value), known one session later.

    Same tests as ``conviction.quality_tests`` except debt, which the filings
    give as liabilities over assets (at most 65%) and Yahoo as debt to equity.
    """
    filed, days = filed[filed["sym"].isin(close.columns)], close.index

    def table(column: str) -> pd.DataFrame:
        return filed.pivot(index="date", columns="sym", values=column).sort_index()

    sales = table("revenue").where(lambda x: x > 0)
    assets = table("assets").where(lambda x: x > 0)
    equity, income = table("equity"), table("net_income")
    free_cash = table("cfo") - table("capex").abs().fillna(0)
    shares = split_adjusted_shares(table("shares").replace(0, np.nan).ffill())
    for symbol, count in SHARES.items():
        if symbol in shares:
            shares[symbol] = count
    price = close.reindex(shares.index, method="ffill")[shares.columns]
    worth = (shares * price).where(lambda x: (x > 5e8) & (x < 8e12))
    tests = [
        table("gross_profit").fillna(sales - table("cogs")) / sales >= 0.40,
        income / sales >= 0.12,
        free_cash / sales >= 0.12,
        income / equity.where(equity > 0) >= 0.15,
        sales / sales.shift(12) - 1 >= 0.05,
        table("liabilities").fillna(assets - equity) / assets <= 0.65,
        worth >= 2e10,
    ]
    figures = [
        table("gross_profit").fillna(sales - table("cogs")) / sales,
        income / sales,
        free_cash / sales,
        income / equity.where(equity > 0),
        sales / sales.shift(12) - 1,
        table("liabilities").fillna(assets - equity) / assets,
        worth,
    ]
    known = sum(f.notna().astype(float) for f in figures)
    passed = sum((t & f.notna()).astype(float) for t, f in zip(tests, figures, strict=True))
    share = (passed / known).where(known >= MIN_TESTS)

    def daily(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.reindex(days.union(frame.index)).ffill().reindex(days).shift(1)

    return daily(share), daily(worth)


def over_time(filed: pd.DataFrame, price: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(sales against a year earlier, lowest of the last four yearly profit margins)."""
    filed, days = filed[filed["sym"].isin(price.columns)], price.index
    sales, income = (
        filed.pivot(index="date", columns="sym", values=c).sort_index()
        for c in ("revenue", "net_income")
    )
    margin = income / sales.where(sales > 0)  # twelve months each, one row a month
    worst = pd.concat([margin.shift(12 * k) for k in range(4)]).groupby(level=0).min()

    def daily(frame: pd.DataFrame) -> np.ndarray:
        frame = frame.reindex(columns=price.columns)
        return frame.reindex(days.union(frame.index)).ffill().reindex(days).shift(1).to_numpy()

    return daily(sales / sales.shift(12) - 1), daily(worst)


class Study:
    """Prices as arrays, plus the small amount of bookkeeping every table needs."""

    def __init__(self, root: Path, members: str) -> None:
        close, adjusted = load_prices(root)
        share, worth = quality(pd.read_parquet(root / ACCOUNTS), close)
        self.names = pd.Index([c for c in adjusted.columns if c in share.columns])
        price = adjusted[self.names].ffill(limit=5)
        spy = adjusted["SPY"].ffill()
        self.days = price.index
        self.price, self.spy = price.to_numpy(), spy.to_numpy()
        self.high = price.rolling(YEAR, min_periods=200).max().to_numpy()
        self.noise = price.pct_change(fill_method=None).abs().rolling(14).mean().to_numpy()
        member = membership(members, self.days, self.names)
        share, self.worth = share[self.names], worth.reindex(columns=self.names)
        self.large = self.worth >= 2e10
        filed = pd.read_parquet(root / ACCOUNTS)
        self.sales_growth, self.worst_margin = over_time(filed, price)
        day = price.pct_change(fill_method=None).sub(spy.pct_change(fill_method=None), axis=0)
        three = (price / price.shift(3) - 1).sub(spy / spy.shift(3) - 1, axis=0)
        self.best = (share >= QUALITY_PASS) & member
        self.other = (share < QUALITY_PASS) & member
        self.sudden = (day <= SUDDEN_1D) | (three <= SUDDEN_3D)
        self.calm = ~self.sudden.rolling(20, min_periods=1).max().astype(bool)
        self.off = price / price.rolling(YEAR, min_periods=200).max() - 1

    def buys(self, rule: pd.DataFrame, *, spare: int = 0) -> list[tuple[int, int]]:
        """(day, stock) of each purchase with a full year of prices after it."""
        out, last_day = [], len(self.days) - YEAR - 2 - spare
        for j in range(len(self.names)):
            last = -(10**9)
            for i in np.flatnonzero(rule.iloc[:, j].to_numpy()):
                if i - last >= GAP and i <= last_day:
                    last = i
                    if np.isfinite(self.price[[i + 1, i + 1 + YEAR], j]).all():
                        out.append((int(i), j))
        return out

    def result(
        self, buys: list[tuple[int, int]], leave: Callable[[int, int], int] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return of each purchase, and its lead over SPY across the whole year.

        Money from an early sale waits in SPY, so a short trade and a long one
        are compared over the same twelve months.
        """
        own, lead = [], []
        for i, j in buys:
            entry, end = i + 1, i + 1 + YEAR
            out = leave(i, j) if leave else end
            r = self.price[out, j] / self.price[entry, j] - 1 - COST
            own.append(r)
            lead.append((1 + r) * self.spy[end] / self.spy[out] - self.spy[end] / self.spy[entry])
        return np.array(own), np.array(lead)

    def row(
        self,
        name: str,
        buys: list[tuple[int, int]],
        leave: Callable[[int, int], int] | None = None,
    ) -> dict[str, object]:
        if len(buys) < 8:
            return {"rule": name, "n": len(buys)}
        own, lead = self.result(buys, leave)
        month = [str(self.days[i].to_period("M")) for i, _ in buys]
        low, high = by_month(lead, month)
        return {
            "rule": name,
            "n": len(buys),
            "names": len({j for _, j in buys}),
            "months": len(set(month)),
            "up": f"{(own > 0).mean():.0%}",
            "average": f"{own.mean():+.1%}",
            "median": f"{np.median(own):+.1%}",
            "worst tenth": f"{np.percentile(own, 10):+.0%}",
            "vs SPY": f"{lead.mean():+.1%}",
            "90% range": f"{low:+.1%} to {high:+.1%}",
            "beat SPY": f"{(lead > 0).mean():.0%}",
        }


def by_month(x: np.ndarray, month: list[str], draws: int = 3_000) -> tuple[float, float]:
    """90% range of the mean, resampling whole months."""
    rng = np.random.default_rng(1)
    groups = pd.Series(x).groupby(np.array(month))
    total, size = groups.sum().to_numpy(), groups.size().to_numpy()
    pick = rng.integers(0, len(total), (draws, len(total)))
    means = total[pick].sum(1) / size[pick].sum(1)
    low, high = np.percentile(means, [5, 95])
    return float(low), float(high)


def exits(study: Study) -> dict[str, Callable[[int, int], int]]:
    """Ways to sell. Each returns the day it sells on, at most a year later."""
    price, high, noise = study.price, study.high, study.noise

    def first(i: int, j: int, hit: Callable[[int, float], bool], delay: int) -> int:
        entry, end = i + 1, i + 1 + YEAR
        top = price[entry, j]
        for k in range(entry + 1, end + 1):
            top = max(top, price[k, j])
            if hit(k, top):
                return min(k + delay, end)
        return end

    def trailing(i: int, j: int) -> int:
        move = noise[i + 1, j]
        room = min(0.20, max(0.08, 3 * move if np.isfinite(move) else 0.08))
        return first(i, j, lambda k, top: price[k, j] <= top * (1 - room), 1)

    def stop(size: float) -> Callable[[int, int], int]:
        return lambda i, j: first(i, j, lambda k, _: price[k, j] <= price[i + 1, j] * size, 1)

    return {
        "the guards' 8-20% trailing stop": trailing,
        "after 17 sessions (GEN, October)": lambda i, j: i + 18,
        "stop at -25%": stop(0.75),
        "stop at -35%": stop(0.65),
        "back at the old high, or a year": lambda i, j: first(
            i, j, lambda k, _: price[k, j] >= high[i, j], 0
        ),
        "a year": lambda i, j: i + 1 + YEAR,
    }


def left_index(study: Study, rules: dict[str, pd.DataFrame]) -> list[dict[str, object]]:
    """Since 2022, with the companies the price cache leaves out."""
    extra = pd.read_csv(LEFT_INDEX)
    plan = exits(study)["back at the old high, or a year"]
    rows = []
    for name, rule in rules.items():
        group = "weaker" if "WEAKER" in name else "best"
        buys = [(i, j) for i, j in study.buys(rule) if study.days[i].year >= 2022]
        lead = study.result(buys, plan)[1]
        gone = extra[extra["group"] == group]
        if "35%" in name:
            gone = gone[(gone["off_high"] <= DEEP) & (gone["worth_20bn"] == 1)]
        total = len(lead) + gone["weight"].sum()
        both = (lead.sum() + (gone["plan_vs_spy"] * gone["weight"]).sum()) / total
        rows.append(
            {
                "rule": name,
                "n": len(lead),
                "vs SPY": f"{lead.mean():+.1%}",
                "n with them": int(total),
                "vs SPY with them": f"{both:+.1%}",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="where data/ and output/ are")
    parser.add_argument("--members", default=MEMBERS, help="S&P 500 intervals (file or URL)")
    parser.add_argument("--prices", type=Path, help="date, sp, vix: split by the risk alarm")
    args = parser.parse_args()
    study = Study(args.root, args.members)
    print(f"{study.days[0].date()} to {study.days[-1].date()}, {len(study.names)} companies\n")
    periods: dict[str, Callable[[int], bool]] = {
        "all years": lambda y: True,
        "without 2020": lambda y: y != 2020,
        "since 2022": lambda y: y >= 2022,
    }
    plan = exits(study)["back at the old high, or a year"]

    def within(buys: list[tuple[int, int]], keep: Callable[[int], bool]) -> list[tuple[int, int]]:
        return [(i, j) for i, j in buys if keep(study.days[i].year)]

    def table(title: str, rows: list[dict[str, object]]) -> None:
        print(title)
        print(pd.DataFrame(rows).to_string(index=False), "\n")

    best, drop, off = study.best & study.large, study.sudden, study.off
    setup = best & drop & (off <= DEEP)
    shallow = (off <= ON_SALE) & (off > DEEP)
    rules = {
        "=> best, $20bn+, sudden drop, 35% off": setup,
        "the same, only 25-35% off": best & drop & shallow,
        "the same, under $20bn, 25%+ off": study.best & ~study.large & drop & (off <= ON_SALE),
        "the same, no sudden drop, 35% off": best & study.calm & (off <= DEEP),
        "WEAKER company, $20bn+, drop, 35% off": study.other & study.large & drop & (off <= DEEP),
        "best company, any day": study.best,
        "any member, any day": study.best | study.other,
    }
    bought = {name: study.buys(rule) for name, rule in rules.items()}
    for label, keep in periods.items():
        table(
            f"SOLD AT THE OLD HIGH OR AFTER A YEAR, {label}",
            [study.row(name, within(buys, keep), plan) for name, buys in bought.items()],
        )
    steps = (0.25, 0.30, 0.35, 0.40, 0.45)
    depth = {f"{x:.0%}+ below the high": study.buys(best & drop & (off <= -x)) for x in steps}
    for label, keep in periods.items():
        table(
            f"HOW LOW IS LOW ENOUGH (best, $20bn+, sudden drop), {label}",
            [study.row(name, within(buys, keep), plan) for name, buys in depth.items()],
        )
    picks = study.buys(setup, spare=21)
    for label, keep in periods.items():
        chosen = within(picks, keep)
        table(
            f"WAYS TO SELL THE SETUP, {label}",
            [study.row(name, chosen, leave) for name, leave in exits(study).items()],
        )
    table(
        "WAITING BEFORE BUYING THE SETUP, held for a year, all years",
        [study.row(f"{w} sessions", [(i + w, j) for i, j in picks]) for w in (0, 2, 4, 9, 14, 19)],
    )
    table(
        "WITH COMPANIES THAT LEFT THE INDEX, since 2022",
        left_index(
            study,
            {
                "best, sudden drop, 25% off, any size": study.best & drop & (off <= ON_SALE),
                "WEAKER, sudden drop, 25% off, any size": study.other & drop & (off <= ON_SALE),
                "=> best, $20bn+, sudden drop, 35% off": setup,
            },
        ),
    )
    if args.prices:
        from trading.runtime.market_signal import signal_path

        frame = pd.read_csv(args.prices, index_col=0, parse_dates=True)
        risk = signal_path(frame)["risk"].astype(bool)
        on = risk.reindex(study.days, method="ffill").fillna(False).to_numpy()
        for label, keep in periods.items():
            chosen = within(bought["=> best, $20bn+, sudden drop, 35% off"], keep)
            table(
                f"THE SETUP BY RISK ALARM, {label}",
                [
                    study.row("alarm on", [(i, j) for i, j in chosen if on[i]], plan),
                    study.row("alarm off", [(i, j) for i, j in chosen if not on[i]], plan),
                ],
            )


if __name__ == "__main__":
    main()
