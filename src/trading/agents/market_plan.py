"""Which market are we in, and what does the desk do in it.

The owner's rule (2027-01-01): "we should adapt to where the market is. If it is
beaten down and the rest is panicking, buy top quality, and even a high bet is
worth it. It all depends on correctly identifying what market we're in now."
He holds "around 8 max at any time, not necessarily 8", and next to stocks he
believes in not only the fund. Waiting money belongs in a Nasdaq 100 fund, and in
cash when it can fall further. He scales every proposal down himself, so nothing
here makes a purchase smaller.

Up to eight stocks in any market, his own included: at most three solid winners,
three rebounds and two with big demand (``agents/conviction.py``). What changes
with the market, which comes from ``runtime/market_signal.py``:

* **normal**   no risk alarm. Stocks with momentum may be bought near their high,
               and the rest of the money is in the fund.
* **nervous**  risk alarm on. Nothing near its high, and the rest is in cash.
* **panic**    the S&P is 20% or more below its one-year high and not back above
               its 200-day average. Rebounds may take every free place, purchases
               are bigger, and the rest is in cash.

In the code a normal market is called ``calm``.

What was measured (``scripts/market_plan_study.py``). The whole account, day by
day from 2019 to May 2026, costs included:

                                       a year    worst fall
    this plan                          28.7%     39%
    the same without big demand        27.5%     42%
    the same without solid winners     27.7%     37%
    the same, rebounds to fill all 8   27.5%     44%
    Nasdaq 100 fund all the time       24.1%     35%
    S&P 500 all the time               17.8%     34%
    the plan with the trailing stop    20.1%     30%

What to keep in mind. Other sizes, numbers and limits moved the result between
26% and 32% a year, so the exact numbers hardly matter. Half of the lead is one
year: 2023, after buying in the panic of 2022, made +81% and the fund +55%.
Without it the plan was 2 points a year better than the fund, not 5. From May to
December 2026, when the data had ended, the eight stocks it held lost 15% and the
fund 8%. Filling every free place with rebounds earned less and fell deeper, so
there is no wish to be full. Panic means two sell-offs here, 2020 and 2022.
Stepping out of the fund while the alarm is on is an insurance: since 2008 it cost
about 3 points a year and cut the worst fall from 47% to 30%. And the Nasdaq 100
fell 83% from 2000 to 2002, which none of this price data covers.

Two ideas that did not make it. Following the trend (the eight strongest stocks)
looked best of all until the data ended in May 2026; by December seven of those
eight had lost 36% on average and the fund 8%. Trading earnings: great companies
beat the S&P around their report 51% of the time.

Nothing here calls a model, fetches data or creates an order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from trading.agents.conviction import MAX_NAMES, MOST_PER_KIND

#: An older reading describes another market.
MAX_AGE_DAYS = 7
#: Less than this left over stays in cash, and a smaller change is not worth a trade.
MIN_FUND = 0.05


@dataclass(frozen=True)
class Plan:
    """The desk's instructions for one kind of market."""

    phase: Literal["calm", "nervous", "panic", "unknown"]
    title: str
    #: Most stocks in the account, the owner's own included. The desk stops buying there.
    most_names: int
    #: ``in`` puts the waiting money in the fund, ``out`` in cash, ``hold`` changes nothing.
    fund: Literal["in", "out", "hold"]
    do: str
    why: str
    #: Most of one kind. A kind that is missing here is only bound by ``most_names``.
    most_per_kind: dict[str, int] = field(default_factory=dict)


_UP_TO = (
    f"Up to {MAX_NAMES} stocks at any time, your own included, and only what is really good: at "
    f"most {MOST_PER_KIND['solid']} solid winners, {MOST_PER_KIND['rebound']} rebounds and "
    f"{MOST_PER_KIND['demand']} with big demand."
)

PLANS: dict[str, Plan] = {
    "calm": Plan(
        "calm",
        "🟢 Normal",
        MAX_NAMES,
        "in",
        f"{_UP_TO} The rest waits in the {{fund}}.",
        "Bought in a normal market, rebounds made +31% in a year on average and 63% of them made "
        "money. Stocks with big demand and momentum made +24%. The Nasdaq 100 made +18%.",
        MOST_PER_KIND,
    ),
    "nervous": Plan(
        "nervous",
        "🟠 Nervous",
        MAX_NAMES,
        "out",
        f"{_UP_TO} Nothing that stands near its high. The rest waits in cash, in case it goes "
        "lower.",
        "Bought in a nervous market, rebounds made +41% in a year on average and 80% of them made "
        "money. The Nasdaq 100 made +27%. Stocks bought near their high made +3%.",
        MOST_PER_KIND,
    ),
    "panic": Plan(
        "panic",
        "🔥 Panic",
        MAX_NAMES,
        "out",
        f"The best time to buy, with bigger purchases. Up to {MAX_NAMES} stocks, your own included, "
        "and rebounds may take every free place. The rest waits in cash.",
        "Bought in a panic, rebounds made +53% in a year on average and 86% of them made money. "
        "The Nasdaq 100 made +40%. Nearly all of this is 2020 and 2022.",
        {**MOST_PER_KIND, "rebound": MAX_NAMES},
    ),
    "unknown": Plan(
        "unknown",
        "⚪ Unknown",
        0,
        "hold",
        "No fresh market reading, so nothing new is bought and the fund stays as it is.",
        "The reading is taken every weekday after the US close.",
    ),
}


def plan_for(reading: dict[str, Any] | None, now: datetime | None = None) -> Plan:
    """The plan for a saved market reading. Missing or old means unknown, not normal."""
    if not reading or reading.get("phase") not in PLANS:
        return PLANS["unknown"]
    now = now or datetime.now(tz=timezone.utc)
    age = (now.date() - datetime.fromisoformat(str(reading["as_of"])).date()).days
    return PLANS["unknown"] if age > MAX_AGE_DAYS else PLANS[reading["phase"]]


def current(state_dir: Path | str, now: datetime | None = None) -> Plan:
    from trading.runtime.market_signal import load

    return plan_for(load(state_dir), now)


def fund_symbol() -> str:
    """Where waiting money goes, or '' while the owner has not switched it on."""
    from trading.core.config import settings

    return str(settings.idle_fund or "").strip().upper()


def fund_name() -> str:
    symbol = fund_symbol()
    if not symbol:
        return "Nasdaq 100 fund (not switched on yet, so in cash)"
    return f"Nasdaq 100 fund ({symbol})" if symbol == "QQQ" else f"fund ({symbol})"


def fund_weight(plan: Plan, invested: float, prior: float, limit: float = 1.0) -> float:
    """The fund's share of the book after the companies took theirs.

    ``limit`` is the most that may be invested in total. It stops the fund from
    growing and never sells it: that is the risk alarm's decision.
    """
    rest = max(0.0, 1.0 - invested)
    if plan.fund == "out":
        return 0.0
    kept = min(prior, rest)
    weight = max(kept, min(rest, limit - invested)) if plan.fund == "in" else kept
    if weight < MIN_FUND:
        return 0.0
    return prior if prior <= rest and weight - prior < MIN_FUND else round(weight, 4)


def setting_warning() -> str | None:
    """A fund the risk manager would cut to the size of one stock is no home for the rest."""
    from trading.core.config import settings

    if not fund_symbol():
        return "the fund is off (IDLE_FUND is empty), so waiting money stays in cash"
    if settings.max_fund_pct <= settings.max_position_pct:
        return (
            f"MAX_FUND_PCT is not set, so the risk manager cuts the fund to "
            f"{settings.max_position_pct:.0%} like any single stock"
        )
    return None


def where_we_are(reading: dict[str, Any] | None) -> str:
    """One line: how far the S&P is from its high and its average."""
    if not reading or reading.get("off_high") is None:
        return ""
    gap = reading["sp"] / reading["average"] - 1
    return (
        f"S&P 500 {-reading['off_high']:.0%} below its high, {abs(gap):.0%} "
        f"{'under' if gap < 0 else 'over'} its 200-day average · fear index {reading['vix']:.0f}"
    )


def next_change(plan: Plan, reading: dict[str, Any] | None) -> str:
    """The level that would turn this market into another one."""
    if not reading or plan.phase == "unknown":
        return ""
    if plan.phase == "calm":
        return "You get a message when the risk alarm starts."
    line = f"Normal again when the S&P closes above {reading['clear_above']:,.0f}"
    if plan.phase == "nervous" and reading.get("high"):
        line += f", panic below {reading['high'] * 0.8:,.0f}"
    return f"{line}."


def format_plan(reading: dict[str, Any] | None, now: datetime | None = None) -> list[str]:
    """The block on the proposal card and in ``/risk``."""
    plan = plan_for(reading, now)
    lines = [f"🧭 *Market: {plan.title}*", where_we_are(reading)]
    lines += [f"*Plan:* {plan.do.format(fund=fund_name())}", f"_{plan.why}_"]
    lines.append(next_change(plan, reading))
    warning = setting_warning() if plan.fund == "in" else None
    if warning:
        lines.append(f"⚠️ _{warning[0].upper()}{warning[1:]}._")
    return [line for line in lines if line]
