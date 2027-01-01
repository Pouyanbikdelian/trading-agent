"""Are the buying rules still working? The desk keeps its own score, for free.

Why (2027-01-01). The owner: "save these learnings, so you keep track and get
better by time." The rules in ``agents/conviction.py`` were found in the past.
Whether they still pick the right companies can only be seen in new cases, and
nobody will remember to look a year from now.

So every evening each company that qualifies goes into the shadow ledger, once a
quarter, next to the ones a rule passes over:

* **fall**: what the rule would buy after a hard fall, against strong companies
  that lack nothing but rebound power;
* **momentum**: big demand near the high, against the same without rebound power;
* **solid**: the giants on a dip, against proven companies of the next size on
  the same dip.

The runner already grades that ledger against the S&P after three weeks, two
months, four and eight. If a rule still works, its first group does better.
``/rule`` shows it at any time, and from two months on it is sent once a month.

It never changes a rule. It says what it sees, and a person decides.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from trading.agents import conviction
from trading.memory.store import MemoryStore
from trading.selection.screens import Fundamentals

REBOUND, MOMENTUM, SOLID = "rebound_rule", "momentum_rule", "solid_rule"
#: The same company counts again after a quarter, not every evening.
AGAIN = timedelta(days=90)
#: Fewer companies than this on either side and the numbers are luck.
MIN_COMPANIES = 20
#: The comparison for the giants starts here. In the test these trailed the Nasdaq.
NEXT_SIZE = 2e11
LEGS = ((252, "eight months"), (126, "four months"), (63, "two months"), (21, "three weeks"))


def cases(
    board: dict[str, Any],
    closes: dict[str, pd.Series],
    bench: pd.Series,
    fundamentals: dict[str, Fundamentals],
    *,
    market: str = "calm",
) -> dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    """Rule -> (what it would buy tonight, what it passes over)."""
    rule_of = {"dip": SOLID, "momentum": MOMENTUM, "rising": REBOUND, "oversold": REBOUND}
    picked: dict[str, list[dict[str, Any]]] = {rule: [] for rule in TITLES}
    passed: dict[str, list[dict[str, Any]]] = {rule: [] for rule in TITLES}
    for row in (row for screen in board["screens"].values() for row in screen):
        picked[rule_of[row["setup"]]].append(row)
    for symbol, series in closes.items():
        fund, facts = fundamentals.get(symbol), conviction.price_facts(series.dropna(), bench)
        if fund is None or facts is None or symbol in conviction.TWINS:
            continue
        kind, growth = conviction.kind_of(fund, facts["off_52w_high"]), fund.revenue_growth
        row = {"symbol": symbol, **facts}
        if kind != "solid" and (facts["rebound_power"] or conviction.POWER) < conviction.POWER:
            fast = {**facts, "rebound_power": conviction.POWER}
            setup = conviction.setup_of(fast, kind=kind, growth=growth, calm=market == "calm")
            if setup == "momentum" or (setup and kind == "rebound"):
                passed[rule_of[setup]].append(row)
        # A strong company of the next size is never "demand" at this distance.
        next_size = kind == "rebound" and (fund.market_cap or 0.0) >= NEXT_SIZE
        if next_size and not conviction.waiting_for(facts, kind="solid"):
            passed[SOLID].append(row)
    return {rule: (picked[rule], passed[rule]) for rule in TITLES}


def record(
    mem: MemoryStore,
    origin: str,
    *,
    picked: list[dict[str, Any]],
    passed: list[dict[str, Any]],
    market: str,
    now: datetime | None = None,
) -> int:
    """Write down tonight's new cases. Returns how many."""
    now = now or datetime.now(tz=timezone.utc)
    known = mem.shadow_symbols(origin, since=now - AGAIN)
    added = 0
    for side, rows in (("taken", picked), ("passed", passed)):
        for row in rows:
            if row["symbol"] in known:
                continue
            known.add(row["symbol"])
            mem.add_shadow(
                symbol=row["symbol"],
                origin=origin,
                disposition=side,
                score=row.get("rebound_power"),
                why="the rule would buy it" if side == "taken" else "the rule passes it over",
                conditions={"market": market},
                snapshot={k: v for k, v in row.items() if k != "sudden_drop"},
                px_at=row.get("last"),
                ts=now.timestamp(),
            )
            added += 1
    return added


def results(mem: MemoryStore, origin: str, *, least_days: int = 0) -> dict[str, Any] | None:
    """The longest period with something to compare, or None."""
    for days, name in LEGS:
        if days < least_days:
            continue
        for row in mem.edge_report(leg_days=days, since_days=3 * 365):
            if row["origin"] == origin and row["spread"] is not None:
                return {**row, "period": name}
    return None


#: What a rule is called, and what its two groups are, for the owner.
TITLES = {
    REBOUND: ("After a hard fall", "Picked", "Too little rebound power"),
    MOMENTUM: ("Big demand, near the high", "Picked", "Too little rebound power"),
    SOLID: ("Solid winners", "The giants", "The next size ($200-500bn)"),
}


def format_report(mem: MemoryStore) -> str:
    """``/rule``: picked against passed over, in plain words."""
    lines = [
        "📒 *Are the buying rules still working?*",
        "Every evening the bot writes down which companies its rules would buy, and similar ones "
        "they pass over. Later it looks at what became of both.",
    ]
    for origin, (title, picked, passed) in TITLES.items():
        lines += ["", f"*{title}*"]
        found = results(mem, origin)
        if found is None:
            waiting = len(mem.shadow_symbols(origin))
            lines.append(f"_{waiting} companies written down. First results after three weeks._")
            continue
        for name, side in ((picked, "taken"), (passed, "passed")):
            mean, lead = found[f"{side}_ret"], found[f"{side}_excess"]
            lines.append(
                f"  {name}: {found[f'n_{side}_symbols']} companies, {mean:+.1%} after "
                f"{found['period']} (S&P {mean - lead:+.1%})"
            )
        lines.append(_verdict(found))
    return "\n".join(lines)


def _verdict(found: dict[str, Any]) -> str:
    gap = f"{abs(found['spread']) * 100:.0f} points"
    if min(found["n_taken_symbols"], found["n_passed_symbols"]) < MIN_COMPANIES:
        return f"_Too early to say: it takes {MIN_COMPANIES} companies on each side._"
    if found["spread"] > 0:
        return f"✅ The first group did better by {gap}. The rule works."
    return (
        f"⚠️ The second group did better by {gap}. The rule may have stopped working. Look into "
        "it before you buy more on it."
    )
