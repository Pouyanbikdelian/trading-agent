"""Which stock, in which market, and where does the other money wait?

The test behind ``agents/conviction.py`` (what to buy) and
``agents/market_plan.py`` (how much of it, and when). It uses the desk's own
constants, so a changed rule can be tested by running this again.

* **The stock:** S&P 500 members of the day, bought at the next close and held
  for a year: giants on a dip, strong companies 25% or more below their high,
  and companies whose sales grow by a fifth or more. Compared with the Nasdaq 100
  over the same days, because that is where the money would be otherwise.
* **The whole account:** day by day since 2019, with the places, sizes, exits and
  costs of the plan. When more companies are ready than there are places, solid
  winners go first, then rebounds, then demand, and within a kind the one with the
  most rebound power.

Mind the search. Rebound power came first among 27 measurements of a fallen
stock (depth, length of the fall, RSI, volume, support, resistance and so on),
and a best of 27 always looks better than it is. Three things speak for it: it
worked in every kind of market and every period, more of it was mostly better,
and it held among 31 young companies that were not part of the search (see
``agents/conviction.py``; the newest twenty purchases there are only partly new,
the first look used six-month returns up to November 2025). Against it: more
than half of its purchases were chip companies.

The giants and the stocks with momentum were the owner's ideas, tested with a few
sizes, dips and rises around them. These years were good to the giants: 10
companies, most of them among the largest of the index today. In 2000 the same
rule would have bought Cisco and Intel.

Prices leave out companies that left the index. See ``conviction_study.py``.

    python scripts/market_plan_study.py --prices spvix.csv   # date,sp,vix
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from conviction_study import GAP, MEMBERS, ROOT, YEAR, Study
from market_signal_study import load as load_market
from trading.agents.conviction import (
    DEMAND,
    FALLEN,
    GIANT,
    HEAVY,
    LASTING,
    LONG_FALL_MONTHS,
    MAX_NAMES,
    MAX_WEIGHT,
    MIN_PART,
    MOMENTUM,
    NEAR_HIGH,
    OVERSOLD,
    OVERSOLD_SESSIONS,
    PANIC_WEIGHT,
    POWER,
    SOLID_DIP,
    TWINS,
    UP_DAY,
    WEIGHT,
)
from trading.agents.market_plan import PLANS
from trading.runtime.market_signal import signal_path

PHASES = ("calm", "nervous", "panic")
SWITCH_COST, TRADE_COST = 0.0005, 0.0015
#: Three-month T-bill, for cash.
BILLS = {
    2019: .021, 2020: .004, 2021: .000, 2022: .020,
    2023: .051, 2024: .050, 2025: .041, 2026: .036,
}  # fmt: skip


class Market:
    """Everything the tables need, as arrays of (day, stock)."""

    def __init__(self, root: Path, members: str, prices: Path | None) -> None:
        study = Study(root, members)
        self.days, self.names = study.days, list(study.names)
        self.price, self.high, self.spy = study.price, study.high, study.spy
        price = pd.DataFrame(study.price, self.days, self.names)
        spy = pd.Series(study.spy, self.days)
        fund = pd.read_parquet(root / "data" / "parquet" / "etf" / "QQQ" / "1D.parquet")
        fund.index = pd.to_datetime(fund.index).tz_localize(None).normalize()
        self.fund = fund["adj_close"].reindex(self.days).ffill().to_numpy()
        moves, market = price.pct_change(fill_method=None), spy.pct_change(fill_method=None)
        up = market > UP_DAY
        self.power = (
            moves.where(up)
            .rolling(YEAR, min_periods=40)
            .mean()
            .div(market.where(up).rolling(YEAR, min_periods=40).mean(), axis=0)
            .to_numpy()
        )

        def smooth(x: pd.DataFrame) -> pd.DataFrame:
            return x.ewm(alpha=1 / 14, min_periods=14).mean()

        rsi = 100 - 100 / (1 + smooth(moves.clip(lower=0)) / smooth(-moves.clip(upper=0)))
        low = rsi.rolling(OVERSOLD_SESSIONS, min_periods=1).min()
        fifty = price.rolling(50).mean()
        self.oversold = (low <= OVERSOLD).to_numpy()
        self.rising = ((price > fifty) & (fifty > fifty.shift(10))).to_numpy()
        self.off = study.off.to_numpy()
        # ZTS has a wrong share count in its first filings and would count as a giant.
        usable = np.array([n not in TWINS | {"ZTS"} for n in self.names])
        strong, large = study.best.to_numpy() & usable, study.large.to_numpy()
        worth = study.worth.to_numpy()
        self.giant = strong & (worth >= GIANT) & (study.worst_margin >= LASTING)
        self.unsteady = strong & (worth >= GIANT) & ~self.giant
        self.next_size = strong & (worth >= 2e11) & (worth < GIANT)
        self.fallen = strong & large & (self.off <= FALLEN)
        self.ready = self.oversold | self.rising
        self.grows = (
            (study.best | study.other).to_numpy()
            & usable
            & large
            & ~self.giant
            & (study.sales_growth >= DEMAND)
        )
        self.proven = study.best.to_numpy()
        self.rise = (price / price.shift(YEAR // 2) - 1).to_numpy()
        lately = price.rolling(int(LONG_FALL_MONTHS * 21), min_periods=60).max().to_numpy()
        self.long_fall = lately < self.high * 0.9999
        path = signal_path(load_market(prices))
        self.phase = path["phase"].reindex(self.days, method="ffill").to_numpy()
        self.noise = study.noise

    def purchases(self, rule: np.ndarray, hold: int = YEAR) -> list[tuple[int, int]]:
        """One purchase per company and quarter, with enough prices after it."""
        out, first = [], int(self.days.searchsorted(pd.Timestamp("2018-11-01")))
        for j in range(len(self.names)):
            last = -(10**9)
            for i in np.flatnonzero(rule[:, j]):
                if i < first or i - last < GAP or i + 1 + hold >= len(self.days):
                    continue
                if np.isfinite(self.price[[i + 1, i + 1 + hold], j]).all():
                    last = i
                    out.append((int(i), j))
        return out

    def row(self, name: str, rule: np.ndarray, hold: int = YEAR) -> dict:
        buys = self.purchases(rule, hold)
        if len(buys) < 10:
            return {"rule": name, "n": len(buys)}
        day, stock = np.array(buys).T
        own = self.price[day + 1 + hold, stock] / self.price[day + 1, stock] - 1
        fund = self.fund[day + 1 + hold] / self.fund[day + 1] - 1
        return {
            "rule": name,
            "n": len(buys),
            "companies": len(set(stock)),
            "months": len({str(self.days[i])[:7] for i in day}),
            "made money": f"{(own > 0).mean():.0%}",
            "average": f"{own.mean():+.0%}",
            "1 in 10 worse than": f"{np.percentile(own, 10):+.0%}",
            "Nasdaq 100": f"{fund.mean():+.0%}",
            "beat it": f"{(own > fund).mean():.0%}",
        }


@dataclass(frozen=True)
class Setup:
    """One version of the whole plan."""

    solid: np.ndarray
    rebound: np.ndarray
    #: Big demand, in two ways that share its places: after a long fall, and near the high.
    demand: np.ndarray
    momentum: np.ndarray
    #: Most of a kind, by kind of market. Nothing said means bound by ``total`` only.
    most: dict[str, dict[str, int]] = field(
        default_factory=lambda: {p: PLANS[p].most_per_kind for p in PHASES}
    )
    total: int = MAX_NAMES
    always_in_fund: bool = False
    trailing_stop: bool = False
    size: float | None = None
    solid_days: int = 2 * YEAR


def account(m: Market, s: Setup) -> tuple[np.ndarray, list[str], np.ndarray]:
    """(daily returns since 2019, names bought, return of each finished trade)."""
    first = int(m.days.searchsorted(pd.Timestamp("2019-01-02")))
    n = len(m.days)
    change = np.nan_to_num(m.price[1:] / m.price[:-1] - 1)
    fund = m.fund[1:] / m.fund[:-1] - 1
    held: dict[int, dict] = {}
    last: dict[int, int] = {}
    out, names, done = [], [], []

    def in_fund(day: int) -> bool:
        return s.always_in_fund or m.phase[day] == "calm"

    for i in range(first, n):
        cash = (1 + BILLS.get(m.days[i].year, 0.02)) ** (1 / YEAR) - 1
        idle = fund[i - 1] if in_fund(i - 2) else cash
        used = sum(h["w"] for h in held.values())
        day = sum(h["w"] * change[i - 1, j] for j, h in held.items()) + (1 - used) * idle
        cost = (1 - used) * SWITCH_COST if in_fund(i - 1) != in_fund(i - 2) else 0.0
        for j, h in held.items():
            h["w"] *= (1 + change[i - 1, j]) / (1 + day)
        for j in list(held):
            h, price = held[j], m.price[i, j]
            old = i - h["day"] >= (s.solid_days if h["kind"] == "solid" else YEAR)
            leave = old or price >= h["target"] or h["hit"]
            if s.trailing_stop:  # the guards' stop, with the profit ratchet of the live desk
                h["top"] = max(h["top"], price)
                room = h["room"] * max(0.4, 1 - 1.2 * (h["top"] / h["paid"] - 1))
                h["hit"] = price <= h["top"] * (1 - room)
            if leave:
                cost += h["w"] * TRADE_COST
                done.append(price / h["paid"] - 1)
                del held[j]
        phase = m.phase[i - 1]
        for kind, rule in (
            ("solid", s.solid),
            ("rebound", s.rebound),
            ("demand", s.demand),
            ("demand", s.momentum),
        ):
            ready = [j for j in np.flatnonzero(rule[i - 1]) if j not in held]
            ready.sort(key=lambda j: -np.nan_to_num(m.power[i - 1, j], nan=-9.0))
            for j in ready:
                same = sum(h["kind"] == kind for h in held.values())
                if len(held) >= s.total or same >= s.most[phase].get(kind, s.total):
                    break
                if i - last.get(j, -(10**9)) < GAP or not np.isfinite(m.price[i, j]):
                    continue
                size = s.size or (
                    MAX_WEIGHT
                    if m.off[i - 1, j] <= HEAVY
                    else PANIC_WEIGHT if phase == "panic" else WEIGHT
                )  # fmt: skip
                free = 1 - sum(h["w"] for h in held.values())
                if free < size * MIN_PART:
                    break
                noise = m.noise[i, j]
                held[j] = {
                    "kind": kind,
                    "w": min(size, free),
                    "day": i,
                    "paid": m.price[i, j],
                    # What was bought near its high has no target.
                    "target": np.inf if kind == "solid" or rule is s.momentum else m.high[i - 1, j],
                    "top": m.price[i, j],
                    "room": min(0.20, max(0.08, 3 * noise if np.isfinite(noise) else 0.08)),
                    "hit": False,
                }
                last[j] = i
                cost += min(size, free) * TRADE_COST
                names.append(m.names[j])
        out.append(day - cost)
    return np.array(out), names, np.array(done)


def growth(returns: np.ndarray) -> tuple[float, float]:
    """(return per year, deepest fall)."""
    curve = np.cumprod(1 + returns)
    worst = (curve / np.maximum.accumulate(curve) - 1).min()
    return float(curve[-1] ** (YEAR / len(curve)) - 1), float(worst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="where data/ and output/ are")
    parser.add_argument("--members", default=MEMBERS, help="S&P 500 intervals (file or URL)")
    parser.add_argument("--prices", type=Path, help="date, sp, vix (default: Yahoo)")
    args = parser.parse_args()
    m = Market(args.root, args.members, args.prices)
    strong = m.power >= POWER
    rebound = m.fallen & strong & m.ready
    solid = m.giant & (m.off <= SOLID_DIP)
    here = {p: (m.phase == p)[:, None] for p in PHASES}

    def table(title: str, rows: list[dict]) -> None:
        print(title)
        print(pd.DataFrame(rows).to_string(index=False), "\n")

    table(
        "SOLID WINNERS: $500bn+, PROVEN, EARNED 5%+ OF SALES FOUR YEARS RUNNING",
        [
            m.row(f"=> {-SOLID_DIP:.0%}+ below the high", solid),
            m.row("the same, held for two years", solid, 2 * YEAR),
            m.row("up to 10% below", m.giant & (m.off > SOLID_DIP)),
            m.row("25%+ below", m.giant & (m.off <= FALLEN)),
            m.row("earned less in one of the four years", m.unsteady & (m.off <= SOLID_DIP)),
            m.row(
                "one size smaller ($200bn to $500bn), 10%+ below",
                m.next_size & (m.off <= SOLID_DIP),
            ),
        ],
    )
    table(
        "REBOUNDS: PROVEN, 25%+ BELOW THE HIGH, HELD FOR A YEAR",
        [
            m.row(f"{p}: {name}", rule & here[p])
            for p in PHASES
            for name, rule in (
                (f"=> power {POWER}+, oversold or rising", rebound),
                (f"power under {POWER}, oversold or rising", m.fallen & ~strong & m.ready),
            )
        ],
    )
    table(
        "REBOUND POWER, STEP BY STEP, any market",
        [
            m.row(f"{a} to {b}", m.fallen & m.ready & (m.power >= a) & (m.power < b))
            for a, b in ((0.0, 1.0), (1.0, 1.3), (1.3, 1.5), (1.5, 1.7), (1.7, 2.0), (2.0, 9.0))
        ],
    )
    fell = m.grows & (m.off <= FALLEN) & m.rising
    runs = m.grows & (m.off > NEAR_HIGH) & (m.rise >= MOMENTUM)
    nervous = here["nervous"] | here["panic"]
    table(
        f"BIG DEMAND: SALES GROWING {DEMAND:.0%}+ A YEAR, WITHOUT THE GIANTS",
        [
            m.row("25%+ below, rising again, power 1.5+", fell & strong),
            m.row("25%+ below, rising again, power under 1.5", fell & ~strong),
            m.row("=> momentum: near the high, power 1.5+, calm", runs & strong & here["calm"]),
            m.row("the same, nervous or panic", runs & strong & nervous),
            m.row("near the high, power under 1.5, calm", runs & ~strong & here["calm"]),
            m.row("near the high, any power, nervous or panic", runs & nervous),
            m.row("near the high, any rise, any power", m.grows & (m.off > NEAR_HIGH)),
        ],
    )
    none = np.zeros_like(rebound)
    demand = fell & strong & m.long_fall & ~m.proven
    momentum = runs & strong & here["calm"]
    plan = Setup(solid, rebound, demand, momentum)
    fill = {p: {"solid": 3, "demand": 2} for p in PHASES}
    versions = {
        "=> the plan": plan,
        "no solid winners": replace(plan, solid=none),
        "no big demand": replace(plan, demand=none, momentum=none),
        "no momentum": replace(plan, momentum=none),
        "momentum in any market": replace(plan, momentum=runs & strong),
        "solid winners only": Setup(solid, none, none, none),
        "rebounds only, 3, panic 8": Setup(none, rebound, none, none),
        "momentum only, up to 8": Setup(none, none, none, momentum, most={p: {} for p in PHASES}),
        "rebounds may fill every free place": replace(plan, most=fill),
        "solid winners at any price": replace(plan, solid=m.giant),
        "solid winners that earned less in a year too": replace(
            plan, solid=(m.giant | m.unsteady) & (m.off <= SOLID_DIP)
        ),
        "solid winners from $200bn": replace(
            plan, solid=(m.giant | m.next_size) & (m.off <= SOLID_DIP)
        ),
        "solid winners sold after a year": replace(plan, solid_days=YEAR),
        "any rebound power": replace(plan, rebound=m.fallen & m.ready),
        "every purchase 20%": replace(plan, size=0.20),
        "never out of the fund": replace(plan, always_in_fund=True),
        "with the guards' trailing stop": replace(plan, trailing_stop=True),
        "no stocks, fund in normal markets": Setup(none, none, none, none),
        "no stocks, Nasdaq 100 all the time": Setup(none, none, none, none, always_in_fund=True),
    }
    rows = []
    for name, setup in versions.items():
        returns, names, trades = account(m, setup)
        year, worst = growth(returns)
        rows.append(
            {
                "the whole account, 2019 to May 2026": name,
                "per year": f"{year:.1%}",
                "worst fall": f"{worst:.0%}",
                "purchases": len(names),
                "made money": f"{(trades > 0).mean():.0%}" if len(trades) else "",
                "average": f"{trades.mean():+.0%}" if len(trades) else "",
            }
        )
    table("", rows)
    since = slice(int(m.days.searchsorted(pd.Timestamp("2019-01-02"))), None)
    year, worst = growth((m.spy[1:] / m.spy[:-1] - 1)[since])
    print(f"S&P 500 all the time: {year:.1%} a year, worst fall {worst:.0%}")
    share = pd.Series(m.phase[since]).value_counts(normalize=True)
    print("share of days:", share.round(2).to_dict())


if __name__ == "__main__":
    main()
