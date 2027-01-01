"""Two market alerts for a desk that runs on request. Free, and never an order.

Why (2027-01-01). The owner switched off scheduled cycles and asked to be told
when the market itself is a reason to run one: risk ahead, or time to take on
risk. About 35 rules were tried on the S&P 500 and the VIX from 1990 to May
2026 (``scripts/market_signal_study.py``, ``docs/CONVICTION_DESK.md``). Most
failed, including the famous ones. After a first close below the 200-day
average, a VIX jump of 30%, a 5% fall from the high or a spike in the absorption
ratio, a further 10% fall within three months came in 12 to 16% of cases. On any
day it is 14%. Three rules are left:

**Risk ahead.** The S&P is below its 200-day average and either that average is
falling with the VIX above 25, or the VIX is lower than what the market
actually did last month (protection is too cheap). It started 27 times. A
further fall of 10% or more within three months followed in 41% of them, against
14% on any day (23% against 12% before 2008, 57% against 16% since). It ends
when the S&P closes 1% above the average. Being out of the index from start to
end gave 9.3% a year with a worst fall of 20%, against 8.8% and 57% for holding,
before dividends. A plain 200-day rule did worse.

**All clear.** The end of that state. Six months later the S&P was up 81% of
the time (+8.1%), against 74% (+4.9%) on any day. A modest edge.

**Panic.** The first VIX close at 40 or more in half a year. Nine times. A year
later +18.6% on average against +10.2%, after falling another 9% first.

Two things to keep in mind. Three rules picked from 35 will look better in the
past than in the future. And these are statements about the index: the desk's
own kind of trade, a great company after a sudden drop, did BEST while the risk
alarm was on (82% made money, 24 points more than SPY, 2018 to 2025 without
2020, against 62% and 3 points when it was off; ``scripts/conviction_study.py``).
The alarm means keep cash for another leg down. It does not mean
sell the best companies.

What was looked at and left out: order books (their information is gone within
minutes), dealer gamma (it says how bumpy a day will be, not where it goes) and
index put/call ratios (no informed trading found in index options). A VIX curve
turned upside down has, if anything, been a sign to buy.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path
from typing import Any

import pandas as pd

from trading.core.logging import logger

STATE_FILENAME = "market_signal.json"
TREND_DAYS = 200
TREND_LOOKBACK = 20
STRESS_VIX = 25.0
PANIC_VIX = 40.0
PANIC_GAP = 126  #: sessions without a panic before the next one counts
CLEAR_MARGIN = 1.01
YEAR = 252
#: The S&P this far below its one-year high is a beaten-down market.
BEATEN = -0.20
MIN_BARS = TREND_DAYS + TREND_LOOKBACK + 5

FetchFn = Callable[[], pd.DataFrame]


def _fetch() -> pd.DataFrame:
    """S&P 500 and VIX closes, three years of them, from Yahoo."""
    import yfinance as yf

    raw = yf.download(
        "^GSPC ^VIX", period="3y", auto_adjust=False, progress=False, group_by="ticker"
    )
    return pd.DataFrame({"sp": raw["^GSPC"]["Close"], "vix": raw["^VIX"]["Close"]}).dropna()


def signal_path(prices: pd.DataFrame) -> pd.DataFrame:
    """The rules, day by day. ``prices`` has ``sp`` and ``vix`` closes."""
    sp, vix = prices["sp"].astype(float), prices["vix"].astype(float)
    average = sp.rolling(TREND_DAYS).mean()
    realised = sp.pct_change(fill_method=None).rolling(21).std() * sqrt(252) * 100
    below = sp < average
    starts = (below & (average < average.shift(TREND_LOOKBACK)) & (vix > STRESS_VIX)) | (
        below & (vix < realised)
    )
    ends = sp > average * CLEAR_MARGIN
    state, risk = False, []
    for start, end in zip(starts, ends, strict=True):
        state = (not end) if state else bool(start)
        risk.append(state)
    high_year = sp.rolling(YEAR, min_periods=TREND_DAYS).max()
    off_high = sp / high_year - 1
    # What the desk does depends on this (agents/market_plan.py). Above the
    # average again is a recovery, however far the old high still is.
    phase = [
        "panic" if fall <= BEATEN and not up else "nervous" if on else "calm"
        for on, fall, up in zip(risk, off_high, ends, strict=True)
    ]
    high = vix >= PANIC_VIX
    panic = high & ~high.shift(1, fill_value=False).rolling(PANIC_GAP, min_periods=1).max().astype(
        bool
    )
    return pd.DataFrame(
        {
            "sp": sp,
            "vix": vix,
            "average": average,
            "realised": realised,
            "risk": risk,
            "panic": panic,
            "high": high_year,
            "off_high": off_high,
            "phase": phase,
        }
    )


def describe(path: pd.DataFrame) -> dict[str, Any]:
    """Today's state with the levels that would change it."""
    last = path.iloc[-1]
    risk = bool(last["risk"])
    changed = path["risk"].ne(path["risk"].shift(1))
    since = path.index[changed][-1]
    average = float(last["average"])
    return {
        "as_of": str(path.index[-1].date()),
        "risk": risk,
        "since": str(since.date()),
        "sp": round(float(last["sp"]), 1),
        "sp_since": round(float(last["sp"]) / float(path.loc[since, "sp"]) - 1, 4),
        "average": round(average, 1),
        "clear_above": round(average * CLEAR_MARGIN, 1),
        "vix": round(float(last["vix"]), 1),
        "realised": round(float(last["realised"]), 1),
        "panic_today": bool(last["panic"]),
        "phase": str(last["phase"]),
        "high": round(float(last["high"]), 1),
        "off_high": round(float(last["off_high"]), 4),
    }


def load(state_dir: Path | str) -> dict[str, Any] | None:
    try:
        raw = json.loads((Path(state_dir) / STATE_FILENAME).read_text())
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) and "risk" in raw else None


def _save(state_dir: Path, state: dict[str, Any]) -> None:
    path = Path(state_dir) / STATE_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
    with os.fdopen(fd, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, path)


def run(
    state_dir: Path, *, fetch: FetchFn | None = None, now: datetime | None = None
) -> dict[str, Any]:
    """One check after the close. ``alerts`` lists what changed since the last.

    The whole path is recomputed each time, so a missed day or a restart
    cannot leave the state out of step with the market.
    """
    now = now or datetime.now(tz=timezone.utc)
    before = load(state_dir)
    prices = (fetch or _fetch)()
    if len(prices) < MIN_BARS:
        raise ValueError(f"only {len(prices)} days of S&P and VIX, need {MIN_BARS}")
    current = describe(signal_path(prices))
    alerts: list[str] = []
    if before is None:
        alerts.append("risk" if current["risk"] else "")
    elif current["risk"] != before["risk"]:
        alerts.append("risk" if current["risk"] else "clear")
    if current["panic_today"] and (before or {}).get("panic_alerted") != current["as_of"]:
        alerts.append("panic")
        current["panic_alerted"] = current["as_of"]
    elif before and before.get("panic_alerted"):
        current["panic_alerted"] = before["panic_alerted"]
    # Once per sell-off: the S&P can cross the line ten times on its way.
    told = (before or {}).get("beaten_told")
    if current["phase"] == "panic" and not told:
        # One message when both come at once: this one carries the plan.
        alerts = [a for a in alerts if a != "risk"] + ["beaten"]
        told = current["as_of"]
    if told and current["phase"] != "calm":
        current["beaten_told"] = told
    current["checked_at"] = now.isoformat()
    _save(state_dir, current)
    logger.bind(component="market_signal").info(
        f"risk={'on' if current['risk'] else 'off'} since {current['since']}, "
        f"S&P {current['sp']}, clear above {current['clear_above']}, VIX {current['vix']}"
    )
    return {**current, "alerts": [a for a in alerts if a]}


# -------------------------------------------------------------------- format


def _levels(s: dict[str, Any]) -> str:
    gap = s["sp"] / s["average"] - 1
    return (
        f"S&P 500 {s['sp']:,.0f}, {abs(gap):.1%} {'below' if gap < 0 else 'above'} its 200-day "
        f"average ({s['average']:,.0f}) · VIX {s['vix']:.0f}, last month's actual swings "
        f"{s['realised']:.0f}"
    )


_RUN = "_`/cycle` proposes it. Nothing has traded._"


def _day(s: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(s["as_of"]).replace(tzinfo=timezone.utc)


def _plan_line(s: dict[str, Any]) -> str:
    from trading.agents.market_plan import fund_name, plan_for

    return f"*The plan now:* {plan_for(s, _day(s)).do.format(fund=fund_name())}"


def format_alert(kind: str, s: dict[str, Any]) -> str:
    """One Telegram message. States the odds, and what the alert is not."""
    from trading.agents.market_plan import plan_for

    if kind == "risk":
        return "\n".join(
            [
                f"🔴 *Risk ahead* · on since {s['since']}",
                _levels(s),
                "",
                "Since 1990 this started 27 times. In 41% of them the S&P fell another 10% or "
                "more within three months. On an ordinary day that chance is 14%.",
                "It is not a sell signal for your best companies. It is a reason to keep cash for "
                "another leg down.",
                _plan_line(s),
                f"The alarm ends when the S&P closes above {s['clear_above']:,.0f}.",
                _RUN,
            ]
        )
    if kind == "clear":
        return "\n".join(
            [
                "🟢 *Time to take on risk* · the risk alarm is over",
                _levels(s),
                "",
                "Six months after earlier all-clears the S&P was up 81% of the time, +8.1% on "
                "average. The usual is 74% and +4.9%. A modest edge, not a promise.",
                _plan_line(s),
                _RUN,
            ]
        )
    if kind == "beaten":
        return "\n".join(
            [
                f"🔥 *Beaten down* · the S&P is {-s['off_high']:.0%} below its high",
                _levels(s),
                "",
                _plan_line(s),
                plan_for(s, _day(s)).why,
                "The market can still fall further first, so nothing says it has to be today.",
                "`/board` shows them.",
                _RUN,
            ]
        )
    return "\n".join(
        [
            f"🟢 *Panic level* · VIX {s['vix']:.0f}",
            _levels(s),
            "",
            "Nine times since 1990. A year later the S&P was 18.6% higher on average (usual: "
            "10.2%), but it fell another 9% first. Nine cases is a small number.",
            _plan_line(s),
            "`/board` shows what is ready.",
            _RUN,
        ]
    )


def format_state(s: dict[str, Any] | None) -> list[str]:
    """The market part of ``/risk``."""
    if s is None:
        return ["No market reading yet. It is taken every weekday after the US close."]
    if s["risk"]:
        head = f"🔴 *Risk alarm ON* since {s['since']} (S&P {s['sp_since']:+.1%} since)"
        next_step = f"Ends when the S&P closes above {s['clear_above']:,.0f}."
    else:
        head = f"🟢 *No risk alarm* since {s['since']}"
        next_step = (
            f"Starts when the S&P is below {s['average']:,.0f} and either the VIX is over 25 with "
            "that average falling, or the VIX is below the market's actual swings."
        )
    return [head, _levels(s), next_step, f"_Prices of {s['as_of']}._"]
