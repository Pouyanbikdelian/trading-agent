"""Company check: is this really a best-in-class business with a passing problem?

Why this exists (2027-01-01). The owner's question about every pick is who its
partners are, which deals are real, what actually holds the business up, and
whether it is truly best in class. Nothing in the PM's prompt could answer it:
no margins, no growth, no valuation, no deals. The price setup in
``agents/conviction.py`` only says a good company is cheap. The edge, if there
is one, is in telling a temporary problem from a permanent one.

Two model calls per company:

* the **Analyst** makes the case from numbered evidence;
* the **Skeptic** gets the same evidence plus that case and tries to break it.

Then code decides, not prose (``verdict``). A deal only counts as signed when
it cites an SEC filing. A claim citing evidence that does not exist is thrown
out. A name passes when both calls land where they must. Anything missing or
malformed fails, so a broken check can never become a purchase.

Evidence is free: company accounts (Yahoo), the price record, the company's
own SEC filings (agreements and customer concentration, when the owner has set
``SEC_USER_AGENT``) and dated headlines.

Results are cached for two weeks in ``state/company_checks/`` and every verdict
goes to the shadow ledger, where passed names are scored against failed ones
(``/edge``). That is how this agent is judged: on returns, not on eloquence.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from trading.core.logging import logger
from trading.core.text import clip
from trading.selection.screens import Fundamentals

LlmFn = Callable[[str, str], dict[str, Any]]
EvidenceFn = Callable[[str, dict[str, Any], Fundamentals | None], dict[str, Any]]

DIRNAME = "company_checks"
VERSION = 2  #: 2 asks whether the demand is real
CACHE_DAYS = 14
#: Re-check early when the price has moved this far since the last check.
RECHECK_MOVE = 0.15
WORKERS = 4
NEWS_DAYS = 120
MAX_NEWS = 24
NEWS_TOPICS = (
    "partnership OR contract OR agreement OR deal",
    "shares fall OR plunge OR drop OR guidance",
    "competitors OR market share OR customers",
)

ANALYST = (
    "You are the company analyst on a small desk that owns a handful of great companies and holds "
    "them through the swings, for months or years. You judge ONE company. The price screen "
    "already picked it, because it fell or, with setup=momentum in `price`, because it rises on "
    "fast-growing sales. Your job is whether the business deserves to be owned.\n"
    "\n"
    "Work from `evidence`, where each item has an id. You may use general knowledge for how "
    "the industry works and who the rivals are. Every recent event, deal, contract, customer "
    "share or figure must cite an evidence id. If the evidence does not hold it, leave it out "
    "or put it in `not_verified`. Never invent a counterparty, an amount or a date. A headline "
    "proves only that it was written. Filed SEC text proves what was signed: read what the "
    "agreement actually is, because a bank credit line is not a customer.\n"
    "\n"
    "Answer these, in this order:\n"
    "1. Best in class? `leader`: clearly ahead of every rival in the thing that decides its "
    "market. `co_leader`: one of two or three that matter. `follower` or `unclear` otherwise. "
    "Size and fame are not the test. Name the rivals.\n"
    "2. Backbone: who pays, why they keep paying, what it would cost them to leave, and how "
    "much depends on one customer, supplier, patent or government.\n"
    "3. Demand: is it real and big? `booming`: customers want more than the company can deliver, "
    "and a figure shows it: orders, backlog, sold-out capacity, fast-growing sales. `steady` or "
    "`fading` otherwise, `unclear` when the evidence does not say. A hot theme, a big market or "
    "a rising price is not demand, and neither are sales that came with a company it bought.\n"
    "4. Partners and deals that matter to the next two years of sales.\n"
    "5. Why is it cheap? `temporary`: a one-off, a cycle or a scare that leaves the earning "
    "power intact. `market_wide`: it fell with everything else. `structural`: customers, "
    "pricing or technology are moving against it. `not_cheap`: it stands near its high and "
    "nothing went wrong. `unclear` when the evidence does not say. Do not guess `temporary`.\n"
    "6. What observable event would prove you wrong?\n"
    "\n"
    "`conviction`: 5 = you would own it for a year without looking; 4 = strong, one real "
    "doubt; 3 = fine business, ordinary bet; 2 or 1 = pass. Most companies are a 3.\n"
    "\n"
    "Respond ONLY with JSON: "
    '{"best_in_class": "leader|co_leader|follower|unclear", "leads_in": "<what, against whom>", '
    '"rivals": ["<name>"], "backbone": "<2-3 sentences>", '
    '"dependence": "<biggest single dependence, with the figure if the evidence has one>", '
    '"demand": {"level": "booming|steady|fading|unclear", "proof": "<the figure, one line>", '
    '"evidence": ["<id>"]}, '
    '"deals": [{"with": "<who>", "what": "<one line>", "status": "signed|announced|rumour", '
    '"matters": "high|medium|low", "evidence": ["<id>"]}], '
    '"why_cheap": {"type": "temporary|structural|market_wide|not_cheap|unclear", '
    '"cause": "<1-2 sentences>", '
    '"evidence": ["<id>"]}, '
    '"case": "<2-3 sentences: why it should be worth more in a year>", '
    '"thesis_breakers": ["<observable event>"], "not_verified": ["<claim you could not source>"], '
    '"conviction": <1-5>, "summary": "<one plain sentence for a phone screen>"}'
)

SKEPTIC = (
    "You are the skeptic. An analyst wants to buy this company because it is best in class and "
    "either fell for a passing reason or rises on real demand. You get the same evidence and the "
    "analyst's case. Your job is to find the reason it deserves its low price, or why the demand "
    "will not last. You are paid to be right, not to be negative: when the case holds, say so.\n"
    "\n"
    "Check: is it really ahead of its rivals, or only bigger? Does the cause of the fall reach "
    "next year's customers, prices or technology? Do the cited items say what the analyst "
    "claims? Which deals are non-binding, tiny, circular (a supplier funding its own customer) "
    "or just bank debt? Did sales grow because customers buy more, or because it bought another "
    "company? What is the market seeing that the analyst is not? Is a rival the better way to own "
    "the same idea?\n"
    "\n"
    "`damage`: `none`, `repairable` (a bad year, then back), `permanent` (the earning power is "
    "lower for good) or `unknown`. `veto` only for a reason you could defend with evidence: "
    "permanent damage, accounts that can't be trusted, survival at risk, or a false claim the "
    "case rests on. `conviction` is YOUR 1-5 for owning it for a year, same scale: 3 is an "
    "ordinary bet.\n"
    "\n"
    "Respond ONLY with JSON: "
    '{"damage": "none|repairable|permanent|unknown", "strongest_argument": "<2-3 sentences>", '
    '"unsupported": ["<analyst claim the evidence does not back>"], '
    '"deals_that_do_not_count": ["<deal and why>"], "better_rival": "<name or empty>", '
    '"conviction": <1-5>, "veto": <true|false>, "veto_reason": "<one sentence, or empty>"}'
)


# ------------------------------------------------------------------ evidence


def _accounts(fund: Fundamentals | None) -> dict[str, Any]:
    if fund is None:
        return {}
    skip = {"symbol", "name", "sector", "industry", "free_cash_flow_positive"}
    return {
        k: round(v, 4) if isinstance(v, float) else v
        for k, v in fund.model_dump().items()
        if v is not None and k not in skip
    }


def gather_evidence(symbol: str, row: dict[str, Any], fund: Fundamentals | None) -> dict[str, Any]:
    """Everything free we can find on one company, each item with an id."""
    from trading.core.config import settings
    from trading.data import sec_filings
    from trading.data.company_news import company_news

    name = (fund.name if fund else None) or row.get("name")
    items: dict[str, dict[str, Any]] = {}
    if accounts := _accounts(fund):
        items["accounts"] = {"kind": "company accounts", **accounts}
    items["price"] = {
        "kind": "price record",
        **{k: v for k, v in row.items() if v is not None and k not in ("source", "name")},
    }
    filings = sec_filings.recent_filings(symbol, cache_dir=settings.state_dir, since_days=400)
    for i, text in enumerate(sec_filings.deal_texts(filings[:40]), start=1):
        items[f"filing{i}"] = {
            "kind": "SEC filing",
            "date": text["date"],
            "what": text["label"],
            "text": text["text"],
        }
    if customers := sec_filings.customer_sentences(filings):
        items["customers"] = {"kind": "SEC filing", "what": "annual report", "text": customers}
    events = [
        f"{f['date']} {f['form']}: " + ", ".join(sec_filings.ITEM_LABELS[c] for c in f["items"])
        for f in filings
        if f["form"] == "8-K" and f["items"]
    ]
    if events:
        items["filing_list"] = {"kind": "SEC filing list", "events": events[:15]}
    news = company_news(symbol, name, max_age_hours=NEWS_DAYS * 24, topics=NEWS_TOPICS)
    for i, story in enumerate(news[:MAX_NEWS], start=1):
        items[f"news{i}"] = {
            "kind": "headline",
            "date": story["published"][:10],
            "source": story["source"],
            "title": story["title"],
            **({"summary": clip(story["summary"], 400)} if story["summary"] else {}),
        }
    return {
        "symbol": symbol,
        "name": name,
        "sector": fund.sector if fund else None,
        "industry": fund.industry if fund else None,
        "sec_filings_available": bool(filings),
        "evidence": items,
    }


# ------------------------------------------------------------------- verdict


def _score(value: Any) -> int:
    try:
        return max(0, min(5, int(value)))
    except (TypeError, ValueError):
        return 0


def _clean_deals(deals: Any, evidence: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep sourced deals, and call one "signed" only on a filing's word."""
    out = []
    for deal in deals if isinstance(deals, list) else []:
        if not isinstance(deal, dict) or not deal.get("with"):
            continue
        cited = [e for e in deal.get("evidence") or [] if e in evidence]
        if not cited:
            continue
        filed = any(evidence[e]["kind"] == "SEC filing" for e in cited)
        status = str(deal.get("status") or "rumour")
        if status == "signed" and not filed:
            status = "announced"
        out.append(
            {
                "with": str(deal["with"])[:80],
                "what": clip(str(deal.get("what") or ""), 200),
                "status": status,
                "matters": str(deal.get("matters") or "low"),
                "evidence": cited,
            }
        )
    return out


def verdict(
    evidence: dict[str, Any],
    analyst: dict[str, Any],
    skeptic: dict[str, Any],
    fund: Fundamentals | None,
    row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The pass/fail rule, in code. Every condition has to hold.

    A company of the kind ``demand`` is bought for its demand, so somebody has to
    show that it is real. One that stands near its high needs no reason for a fall.
    """
    kind, setup = (row or {}).get("kind"), (row or {}).get("setup")
    rank = str(analyst.get("best_in_class") or "unclear")
    told = analyst.get("why_cheap")
    cheap: dict[str, Any] = told if isinstance(told, dict) else {}
    cause = str(cheap.get("type") or "unclear")
    damage = str(skeptic.get("damage") or "unknown")
    a, s = _score(analyst.get("conviction")), _score(skeptic.get("conviction"))
    sourced = [e for e in cheap.get("evidence") or [] if e in evidence["evidence"]]
    said = analyst.get("demand")
    demand: dict[str, Any] = said if isinstance(said, dict) else {}
    level = str(demand.get("level") or "unclear")
    shown = [e for e in demand.get("evidence") or [] if e in evidence["evidence"]]
    doubt = clip(str(skeptic.get("strongest_argument") or ""), 200)

    fails = []
    if skeptic.get("veto") is True:
        fails.append(f"vetoed: {skeptic.get('veto_reason') or doubt}")
    if rank not in ("leader", "co_leader"):
        fails.append(f"not best in class ({rank})")
    if cause == "structural" or (setup != "momentum" and cause not in ("temporary", "market_wide")):
        fails.append(f"the problem looks {cause}".replace("_", " "))
    elif not sourced and setup != "momentum":
        fails.append("no source for why it is cheap")
    if damage not in ("none", "repairable"):
        fails.append(f"damage looks {damage}")
    if level == "fading":
        fails.append("the demand is fading")
    elif kind == "demand" and not (level == "booming" and shown):
        fails.append(f"no proof of big demand ({level})")
    if min(a, s) < 3 or a + s < 7:
        fails.append(f"conviction too low (analyst {a}/5, skeptic {s}/5)")

    # Selling needs both to agree that the business itself is broken.
    if damage == "permanent" and cause == "structural":
        thesis = "broken"
    elif damage == "permanent" or cause == "structural":
        thesis = "weaker"
    else:
        thesis = "intact"
    margin = fund.profit_margin if fund else None
    return {
        "passes": not fails,
        "why": clip(str(analyst.get("summary") or ""), 220) if not fails else "; ".join(fails),
        "thesis": thesis,
        "tier": "pre_profit" if margin is not None and margin < 0 else "proven",
        "best_in_class": rank,
        "leads_in": clip(str(analyst.get("leads_in") or ""), 200),
        "rivals": [str(r)[:40] for r in (analyst.get("rivals") or [])][:5],
        "backbone": clip(str(analyst.get("backbone") or ""), 500),
        "dependence": clip(str(analyst.get("dependence") or ""), 250),
        "demand": {"level": level, "proof": clip(str(demand.get("proof") or ""), 160)},
        "deals": _clean_deals(analyst.get("deals"), evidence["evidence"]),
        "why_cheap": {"type": cause, "cause": clip(str(cheap.get("cause") or ""), 300)},
        "case": clip(str(analyst.get("case") or ""), 500),
        "summary": clip(str(analyst.get("summary") or ""), 220),
        "doubt": doubt,
        "damage": damage,
        "better_rival": str(skeptic.get("better_rival") or "")[:40],
        "unsupported": [clip(str(u), 160) for u in (skeptic.get("unsupported") or [])][:4],
        "thesis_breakers": [clip(str(t), 160) for t in (analyst.get("thesis_breakers") or [])][:4],
        "conviction": {"analyst": a, "skeptic": s},
    }


# --------------------------------------------------------------------- cache


def _path(state_dir: Path | str, symbol: str) -> Path:
    return Path(state_dir) / DIRNAME / f"{symbol.upper().replace('/', '_')}.json"


def load_check(state_dir: Path | str, symbol: str) -> dict[str, Any] | None:
    try:
        raw = json.loads(_path(state_dir, symbol).read_text())
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) and raw.get("version") == VERSION else None


def _save(state_dir: Path | str, check: dict[str, Any]) -> None:
    path = _path(state_dir, check["symbol"])
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
    with os.fdopen(fd, "w") as f:
        json.dump(check, f, indent=1, default=str)
    os.replace(tmp, path)


def still_valid(check: dict[str, Any] | None, row: dict[str, Any], now: datetime) -> bool:
    """False once it is two weeks old, or the price story has changed."""
    if not check:
        return False
    try:
        if now - datetime.fromisoformat(str(check["checked_at"])) > timedelta(days=CACHE_DAYS):
            return False
    except (KeyError, TypeError, ValueError):
        return False
    if row.get("drop_date") and row["drop_date"] != check.get("drop_date"):
        return False
    then, last = check.get("price"), row.get("last")
    return not (then and last and abs(last / then - 1) > RECHECK_MOVE)


# ----------------------------------------------------------------------- run


def _default_llm(system: str, prompt: str) -> dict[str, Any]:
    from trading.agents.llm import complete_json

    return complete_json(system, prompt, tier="frontier")


def check_company(
    symbol: str,
    row: dict[str, Any],
    fund: Fundamentals | None,
    *,
    now: datetime,
    llm: LlmFn | None = None,
    gather: EvidenceFn | None = None,
) -> dict[str, Any]:
    """Run both calls for one company. Any failure is a recorded fail."""
    base = {
        "version": VERSION,
        "symbol": symbol,
        "name": (fund.name if fund else None) or row.get("name"),
        "checked_at": now.isoformat(),
        "drop_date": row.get("drop_date"),
        "price": row.get("last"),
    }
    try:
        evidence = (gather or gather_evidence)(symbol, row, fund)
        payload = {"decision_at": now.isoformat(), **evidence}
        ask = llm or _default_llm
        analyst = ask(ANALYST, json.dumps(payload, default=str))
        skeptic = ask(SKEPTIC, json.dumps({**payload, "analyst_case": analyst}, default=str))
        judged = verdict(evidence, analyst, skeptic, fund, row)
        return {**base, "ok": True, **judged}
    except Exception as exc:
        logger.bind(component="company_check", symbol=symbol).warning(f"check failed: {exc!r}")
        return {
            **base,
            "ok": False,
            "passes": False,
            "thesis": "unknown",
            "why": f"company check did not finish ({type(exc).__name__})",
        }


def run_checks(
    state_dir: Path | str,
    wanted: list[dict[str, str]],
    *,
    rows: dict[str, dict[str, Any]],
    fundamentals: dict[str, Fundamentals],
    now: datetime | None = None,
    llm: LlmFn | None = None,
    gather: EvidenceFn | None = None,
) -> dict[str, dict[str, Any]]:
    """Checks for a shortlist, reusing recent ones. Symbol -> check."""
    now = now or datetime.now(tz=timezone.utc)
    out: dict[str, dict[str, Any]] = {}
    due: list[str] = []
    for entry in wanted:
        symbol = entry["symbol"]
        cached = load_check(state_dir, symbol)
        if still_valid(cached, rows.get(symbol, {}), now) and cached:
            out[symbol] = {**cached, "reused": True}
        else:
            due.append(symbol)
    if due:
        with ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="check") as pool:
            done = pool.map(
                lambda s: check_company(
                    s, rows.get(s, {}), fundamentals.get(s), now=now, llm=llm, gather=gather
                ),
                due,
            )
            for check in done:
                out[check["symbol"]] = check
                if check["ok"]:  # a failed call is retried next time, not cached
                    _save(state_dir, check)
    logger.bind(component="company_check").info(
        f"{len(due)} checked, {len(out) - len(due)} reused, "
        f"{sum(bool(c.get('passes')) for c in out.values())} passed"
    )
    return {e["symbol"]: {**out[e["symbol"]], "role": e["role"]} for e in wanted}


def for_prompt(check: dict[str, Any]) -> dict[str, Any]:
    """What the PM needs to read, without the bookkeeping."""
    keep = (
        "role", "passes", "why", "thesis", "tier", "best_in_class", "leads_in", "backbone",
        "dependence", "demand", "deals", "why_cheap", "case", "doubt", "damage", "better_rival",
        "thesis_breakers", "conviction", "checked_at",
    )  # fmt: skip
    return {k: check[k] for k in keep if k in check}


def check_on_request(symbol: str, state_dir: Path, data_dir: Path) -> str:
    """``/check SYM``: a fresh check on any US stock, as a message.

    Typing the command is the approval for its two model calls. The result is
    also what the PM will read if it decides within the next two weeks.
    """
    from trading.agents.conviction import kind_of, price_facts, setup_of, waiting_for
    from trading.agents.market_plan import current
    from trading.core.types import AssetClass, Instrument
    from trading.data.cache import ParquetCache
    from trading.data.fundamentals_source import ensure_fundamentals
    from trading.data.yfinance_source import YFinanceSource

    now = datetime.now(tz=timezone.utc)
    cache = ParquetCache(data_dir)

    def closes(name: str) -> Any:
        instrument = Instrument(symbol=name, asset_class=AssetClass.EQUITY)
        frame = cache.get_bars(YFinanceSource(), instrument, now - timedelta(days=420), now, "1D")
        return frame["close"].dropna() if not frame.empty else None

    prices, spy = closes(symbol), closes("SPY")
    if prices is None or spy is None:
        return f"No prices for `{symbol}`. Is the ticker right?"
    facts = price_facts(prices, spy)
    if facts is None:
        return f"`{symbol}` has too little price history to judge."
    fund = ensure_fundamentals(Path(data_dir) / "fundamentals.parquet", [symbol]).get(symbol)
    drop = facts.pop("sudden_drop", None) or {}
    kind, growth = kind_of(fund, facts["off_52w_high"]), fund.revenue_growth if fund else None
    calm = current(state_dir).phase == "calm"
    missing = waiting_for(facts, kind=kind, growth=growth, calm=calm)
    row = {
        "symbol": symbol,
        "name": fund.name if fund else None,
        "kind": kind,
        # Judged as what it would be bought as, also while the market says wait.
        "setup": setup_of(facts, kind=kind, growth=growth),
        "sales_growth": growth,
        "drop_vs_spy": drop.get("size_vs_spy"),
        "drop_date": drop.get("date"),
        "since_drop": drop.get("since_then"),
        **facts,
    }
    check = check_company(symbol, row, fund, now=now)
    if check["ok"]:
        _save(state_dir, check)
    title = f"🔎 *Company check: {check.get('name') or symbol}*"
    lines = [title, *format_check(symbol, check, row)]
    if check["ok"]:
        if check["backbone"]:
            lines += ["", f"*Backbone:* {check['backbone']}"]
        cheap = check["why_cheap"]
        if cheap["type"] != "not_cheap":
            lines.append(f"*Why it is cheap ({cheap['type'].replace('_', ' ')}):* {cheap['cause']}")
        if check["rivals"]:
            lines.append(f"*Rivals:* {', '.join(check['rivals'])}")
        if check["thesis_breakers"]:
            lines += ["*It would be wrong if:*", *(f"  • {t}" for t in check["thesis_breakers"])]
    lines += ["", *price_lines(facts, missing, kind)]
    return "\n".join(lines)


def price_lines(facts: dict[str, Any], missing: list[str], kind: str) -> list[str]:
    """The price side in plain words: rebound power, timing, support, resistance."""
    from trading.agents.conviction import KINDS

    power, months = facts.get("rebound_power"), facts.get("months_since_high") or 0
    lines = [f"*Price* (judged as: {KINDS[kind]})"]
    if power is not None:
        lines.append(
            f"  Rebound power {power:.1f}: on days the S&P rises, it rises {power:.1f} times as much"
        )
    lines.append(
        f"  {-facts['off_52w_high']:.0%} below its high of {facts['high_52w']:,.2f}, "
        f"{months:.0f} months ago"
    )
    marks = [f"{k} {facts[k]:,.2f}" for k in ("support", "resistance") if facts.get(k)]
    if marks:
        lines.append(f"  Last turned at: {', '.join(marks)}")
    lines.append(f"  Not ready yet, it needs {', and '.join(missing)}" if missing else "  Ready")
    return lines


_RANK = {"leader": "the leader", "co_leader": "one of the leaders"}


def format_check(
    symbol: str, check: dict[str, Any], row: dict[str, Any] | None = None
) -> list[str]:
    """A few phone lines on one company, doubt included."""
    mark = "✅" if check.get("passes") else "✖️"
    score = check.get("conviction") or {}
    marks = f" · analyst {score['analyst']}/5, skeptic {score['skeptic']}/5" if score else ""
    from trading.agents.conviction import KINDS

    off, label = (row or {}).get("off_52w_high"), KINDS.get(str((row or {}).get("kind")))
    below = f" · {label}" if label else ""
    below += f" · {-off:.0%} below its high" if off is not None and off < 0 else ""
    if (row or {}).get("rebound_power"):
        below += f" · rebound power {row['rebound_power']:.1f}"  # type: ignore[index]
    lines = [f"{mark} `{symbol}`{below}{marks}", f"   {clip(str(check.get('why') or ''), 220)}"]
    if check.get("best_in_class") in _RANK and check.get("leads_in"):
        lines.append(
            f"   {_RANK[check['best_in_class']].capitalize()}: {clip(check['leads_in'], 140)}"
        )
    demand = check.get("demand") or {}
    if demand.get("level") in ("booming", "fading") and demand.get("proof"):
        lines.append(f"   Demand {demand['level']}: {clip(demand['proof'], 140)}")
    signed = [d for d in check.get("deals") or [] if d["matters"] in ("high", "medium")][:2]
    for deal in signed:
        lines.append(f"   🤝 {deal['with']}: {clip(deal['what'], 110)} ({deal['status']})")
    if check.get("dependence"):
        lines.append(f"   Depends on: {clip(check['dependence'], 140)}")
    if check.get("doubt"):
        lines.append(f"   Doubt: {clip(check['doubt'], 160)}")
    return lines
