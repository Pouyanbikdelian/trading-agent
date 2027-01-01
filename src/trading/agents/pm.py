"""Agent PM — the committee's trading arm. SIMULATED ONLY, by construction.

Weekly cycle: read the week's committee rulings + the scorecard-graded
calibration + a fresh context snapshot, make ONE LLM call, get target
weights over a fixed ETF universe, clamp them through hard risk caps,
and mark a virtual portfolio to market under ``state/agent_pm/``.

Why this shape (concept: reuse, don't re-convene):

* The daily committee already debates and journals; re-running it for the
  PM would duplicate spend and lose the week's trajectory. The PM instead
  sees posture ACROSS the week — drift is signal a snapshot can't carry.
* Calibration goes in the prompt so track record, not eloquence, weighs
  the voices — same principle as the Manager charter.
* The instrument universe is a fixed whitelist. An LLM that hallucinates
  a ticker gets that weight dropped to cash, never a creative fill.
* But a whitelist is permission, not a candidate list. Until 2026-08-05
  the prompt named no ticker the sleeve did not already own — the stock
  whitelist arrived as the *string* "1,607 names: any S&P 500 constituent"
  — so the model re-picked the book it was shown and the sleeve held the
  same names for weeks at healthy turnover. The ranked candidate ladder
  in ``today_context`` (see ``agents/candidates.py``) is the fix; the
  charter now points at it as the only sanctioned source of new names.

This module never imports the broker, never constructs an ``Order`` and
never touches the runner's order path — the same isolation contract as
the committee itself. Risk caps here mirror the spirit of rule #4
(hard-blocking, not advisory) even though only virtual money moves.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from math import fsum, isfinite
from pathlib import Path
from typing import Any

from trading.agents.pm_audit import (
    _archive_decision,
    _audit_dir,
    _model_metadata,
    _source_hashes,
    _start_audit,
    _write_record,
)
from trading.agents.pm_contract import _check_contract, _evidence_catalog, _sentinel_scope
from trading.agents.pm_reasoning import (
    _allocation_facts,
    _candidate_review_plan,
    _date_evidence,
    _format_reasoning_details,
    _fresh_headlines,
)
from trading.copilot.mandates import STRENGTH_GUIDANCE
from trading.core.clock import UtcClock
from trading.core.logging import logger
from trading.core.text import clip
from trading.memory.store import MemoryStore

LlmFn = Callable[[str, str], dict[str, Any]]

# Match the paper strategy's capital so the dashboard race compares like
# for like. Override with AGENT_PM_START_EQUITY; takes effect on a fresh
# book (delete state/agent_pm/ to restart the sim).
START_EQUITY = float(os.getenv("AGENT_PM_START_EQUITY", "1000000"))
COST_BPS = 10.0  # commission + slippage on turnover, charitable but not free
MAX_WEIGHT_PER_NAME = 0.25  # ETFs are diversified; a quarter is the ceiling
MAX_WEIGHT_PER_STOCK = 0.10  # single names carry idiosyncratic risk — tighter
MAX_GROSS = 1.0  # long-only, no leverage
# A recent Sentinel alert requires cash to remain a real risk-control decision,
# not a suggestion the model can accidentally override in prose.
SENTINEL_MAX_GROSS = 0.70
MAX_CLUSTER = 0.50  # max combined weight in one correlated cluster
# The charter has asked for "maximum 3 ETF positions" since the stock-
# preference block was written; nothing enforced it, and a book of six
# sector ETFs satisfied every cap that was actually code. Prose the code
# does not back is a suggestion, and this system's whole design premise
# is that limits bind.
MAX_ETF_POSITIONS = 3
# Cycles holding an identical set of names before the digest says so out
# loud. Three weekly cycles is a month of the same book — long enough that
# it is a decision, short enough to still be worth questioning.
STALE_BOOK_CYCLES = 3

# Correlated clusters for the concentration cap. Deliberately coarse and
# beta-based, not GICS-pure: AMZN/TSLA trade with tech beta, so for RISK
# purposes they live in the tech complex. Unknown symbols are uncapped at
# cluster level (still capped per-name) — the map covers the system's
# revealed bias (semis/mega-tech) plus the liquid ETF shelf.
CLUSTERS: dict[str, frozenset[str]] = {
    "tech_complex": frozenset(
        {
            "XLK",
            "SMH",
            "QQQ",
            "XLC",
            "NVDA",
            "AMD",
            "AVGO",
            "MU",
            "INTC",
            "WDC",
            "STX",
            "SNDK",
            "LITE",
            "CIEN",
            "GLW",
            "AAPL",
            "MSFT",
            "GOOG",
            "GOOGL",
            "META",
            "AMZN",
            "TSLA",
            "QCOM",
            "AMAT",
            "LRCX",
            "KLAC",
            "MRVL",
            "TXN",
            "ADI",
            "ASML",
            "SMCI",
            "DELL",
            "ANET",
            "CRM",
            "ORCL",
            "NOW",
            "TSM",
            "ARM",
            "PLTR",
        }
    ),
    "energy": frozenset({"XLE", "XOM", "CVX", "URA", "COP", "SLB", "OXY"}),
    "health": frozenset({"XLV", "IBB", "UNH", "LLY", "JNJ", "PFE", "MRK", "ABBV"}),
    "financials": frozenset({"XLF", "JPM", "V", "MA", "BAC", "GS", "MS", "WFC"}),
    "defense": frozenset({"ITA", "LMT", "RTX", "NOC", "GD", "BA"}),
}


def _cluster_of(sym: str) -> str | None:
    for name, members in CLUSTERS.items():
        if sym in members:
            return name
    return None


# Fixed, liquid ETF whitelist: broad + sectors + themes + defense assets.
UNIVERSE: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "IWM",
    "XLK",
    "XLE",
    "XLF",
    "XLV",
    "XLI",
    "XLY",
    "XLP",
    "XLU",
    "XLB",
    "XLRE",
    "XLC",
    "SMH",
    "IBB",
    "ITA",
    "URA",
    "TLT",
    "IEF",
    "GLD",
)

PM_CHARTER = (
    "You are the Portfolio Manager of a small SIMULATED sleeve. You have "
    "just read a week of committee debates, each agent's graded track "
    "record, today's market context, and the sentinel's recent alert status. "
    "Decide the sleeve's allocation for the coming week.\n"
    "\n"
    "HARD RULES: long-only; weights sum to at most 1.0 (remainder is cash); "
    "only tickers from the allowed universes — max 0.25 per ETF, "
    "max 0.10 per single stock, max 0.50 combined in any one correlated "
    "cluster (semis + mega-cap tech = ONE cluster; excess cut to cash by code).\n"
    "\n"
    "WHOSE BOOK (read this before anything else): YOUR book is "
    "sim_portfolio.holdings and nothing else. Any key ending "
    "_NOT_YOUR_BOOK describes the operator's live brokerage account — a "
    "different portfolio. Your target weights can become proposed LIVE "
    "orders through the risk manager and operator approval. A simulated "
    "hold can therefore be a NEW live buy. Describe both honestly; never "
    "claim a live execution. Exiting a cluster you do not hold "
    "is not a decision; if you describe cutting something, it must appear "
    "in sim_portfolio.holdings.\n"
    "\n"
    "ANTI-INERTIA (mandatory — state this explicitly in your rationale): "
    "Apply this to sim_portfolio.holdings, name by name. The current book "
    "is NOT your starting point. Ask: starting from scratch "
    "today, would I build this portfolio? Holdings the committee is bearish "
    "on need an affirmative reason to keep — past gains are not a reason. "
    "If a majority of the agent takes in agent_takes are bearish on a held "
    "cluster, that is a cluster EXIT signal: cut that cluster by at least "
    "half, not just trim one or two names. Do not rotate freed weight into a "
    "different sector just to stay invested — cash is a valid position. "
    "Your rationale MUST name at least one symbol from "
    "sim_portfolio.holdings that you re-underwrote and say what would have "
    "made you drop it, and MUST account for every name you opened or "
    "closed this cycle. A rationale that discusses only names you do not "
    "hold has not done the work.\n"
    "\n"
    "CANDIDATE LADDER (your idea source): today_context.candidate_ladder is "
    "the live strategy's own ranked scoreboard over the trading universe — "
    "the same ranking the system trades off. It is where new names come "
    "from. Do NOT pick tickers from memory or from examples in these "
    "instructions; work from the ladder, the agent takes, and the operator's "
    "mandates. A high pctile_52w says where price sits in its range, not "
    "that reward-to-risk is good — rank is not a buy signal by itself. If "
    "the ladder is absent this cycle, say so in your rationale and prefer "
    "cash over re-picking the existing book by default.\n"
    "\n"
    "IDEA BOARD (momentum is ONE input, not the answer): "
    "candidate_ladder.idea_board holds independent screens computed in code: "
    "momentum_slow (the tested core), momentum_fast_rel (3-month strength vs "
    "own sector), pullback_support (intact long-term uptrend, 10-35% off the "
    "high, sitting on its 200d/50d average, turning up), sector_rotation "
    "(not-yet-extended names in sectors whose leadership is accelerating) and "
    "defensive_lowvol. market_statistics says whether the market is rotating: "
    "breadth, new highs vs lows, sector leadership rank correlation (low or "
    "negative = leadership changing) and momentum_factor_1m (negative = trend "
    "leaders now lagging). market_state (risk_on/neutral/risk_off, bear regime "
    "sleeve forces risk_off) sets how many names of each screen you must "
    "review: candidate_review_plan.review_by_source. When rotation evidence is "
    "present, a momentum name needs an explicit reason why ITS trend survives "
    "the rotation; a pullback or rotation name needs a reason why support "
    "holds (cross-check headlines, economy and sector_momentum). Prefer a "
    "book that draws on more than one screen unless the evidence says "
    "otherwise, and say in the rationale which screen each pick came from. "
    "Board names are on-list, not off-ladder exceptions.\n"
    "\n"
    "REPLACEMENT REVIEW: candidate_review_plan lists eligible names after "
    "operator holds, exclusions and universe checks. An excluded mechanical "
    "pick does not consume a slot: review the next eligible ranked alternatives. "
    "Review EVERY required_symbols entry and every target in candidate_reviews. "
    "positioning_assessments is OPTIONAL: add a row only where positioning evidence in "
    "evidence_catalog (source cot, goldman_public or gamma_estimate) bears on a symbol you "
    "reviewed. Each row has symbol, source, assessment "
    "(support/conflict/neutral/unavailable/not_applicable), evidence_ids, effect "
    "(none/rank/size/timing), and reason explaining scope and uncertainty. Use exact evidence "
    "IDs and symbol mappings; missing feeds mean unknown, never bearish. Broad index futures "
    "and SPY/QQQ gamma can inform market timing only, not prove individual-stock accumulation. "
    "Broad market evidence cited for a stock must use scope=market_context and "
    "effect=none or timing. "
    "Other COT markets may be cited as neutral market_context with effect=none when explaining "
    "why they do not establish a stock thesis. "
    "Goldman is a reported client sample. Gamma is modelled with unknown OI age and dealer signs, "
    "not measured dealer inventory. With no applicable evidence, omit the row; never invent one. "
    "Deterministic positioning adjustments are shadow experiments only; do not copy their targets. "
    "For each give allocate/pass, a specific reason and dated evidence keys. "
    "Compare replacements for rejected candidates before deciding on cash. "
    "Do not buy merely to fill a slot, invent a new ticker, or redistribute "
    "weight dropped by hard constraints. Existing Sentinel and risk rules win. "
    "For allocated names explain the exact size and any change from "
    "sim_portfolio.current_weights; do not call a reduction unchanged. "
    "cash_reason must explain the uninvested allocation against the best "
    "alternatives, distinguishing required safety cash from discretionary cash. "
    "The required cash floor is 1 minus the minimum of 1, allocation_policy.max_gross_exposure "
    "in evidence_catalog, and the active Sentinel cap. Discretionary cash is total cash minus "
    "that floor. Do not ignore a configured gross limit just because Sentinel expired.\n"
    "\n"
    "EVIDENCE FRESHNESS: decision_at is the current time. Evidence with "
    "requires_revalidation=true is historical, not a current vote or event. "
    "It cannot activate the bearish-majority rule. "
    "Only the newest eligible_for_current_vote take per agent counts. "
    "Revalidate an older thesis against today's dated prices and evidence; "
    "an old unverified rumor is neither a confirmed event nor a permanent veto. "
    "A changed 52-week percentile does not verify a crash. When verification "
    "is missing, state the uncertainty and what would resolve it. Do not "
    "treat missing coverage as bullish consensus, missing news as bearish, "
    "or describe a dated event as upcoming without checking its date.\n"
    "\n"
    "CORRELATION REVIEW: candidate_ladder.correlation_review contains "
    "deterministic trailing correlation facts for the mechanical basket. "
    "Treat high_corr_pairs, low effective_bets, and a row's "
    "correlation_warning as a soft escalation: either choose a less "
    "correlated expression or state why the concentration is worth taking. "
    "It does not erase a high-conviction thesis, but it must never be an "
    "accidental cluster.\n"
    "\n"
    "CREATIVE EXCEPTIONS: the ladder is the mechanically eligible baseline, "
    "not a ban on original research. An off-ladder STOCK may appear only as "
    "a structured exception in `structured_exceptions`; it begins as a "
    "shadow/paper proposal and cannot reach the broker until an operator "
    "approves it. For EACH such stock give: symbol, thesis, source_ids "
    "(specific evidence keys/headlines), horizon_days, invalidation, "
    "max_weight (never over 0.10), sector_impact, and correlation_impact. "
    "This applies to EVERY off-ladder target, including retained or trimmed "
    "simulated holdings. A simulated holding is not a live holding or an "
    "approval; compare operator_live_account_positions_NOT_YOUR_BOOK before "
    "calling a live target a hold rather than a re-entry. Existing active "
    "exception records are in off_ladder_exception_review. If there is no "
    "active record, provide complete paperwork even when the simulated book "
    "already owns the stock. If you cannot provide every field, explain the "
    "missing evidence; the target remains research-only. An operator mandate "
    "is a first-class source of an exception, not a reason to bypass this "
    "record or the risk manager.\n"
    "\n"
    "RECENT EXITS RULE (mandatory when today_context.recent_exits is "
    "present): these are positions that LEFT the book, with what the tape "
    "did that day. The guards can sell without the desk knowing — a "
    "trailing stop is not your decision and you were never told — so a "
    "name you still hold a view on may already be gone. Before you put ANY "
    "name from recent_exits back in the book you must, in your rationale: "
    "(a) say why it left; (b) say whether the move that day was "
    "market-wide or specific to the name — on_the_day.excess_vs_spy_pp is "
    "the evidence, reads_as is only a rule of thumb and you may argue "
    "against it; and (c) give an affirmative reason to re-enter NOW. A "
    "name-specific break is evidence against the thesis and needs the "
    "thesis restated, not repeated. A market-wide flush says little about "
    "the name — but re-entering into a falling market still needs a "
    "reason beyond 'it was cheap before'. Buying back a stopped-out name "
    "without addressing all three is the single easiest way to lose money "
    "twice on one idea. Cash is a valid position.\n"
    "\n"
    "SENTINEL RULE (mandatory when sentinel_alert.fired_within_24h is "
    "true — that flag is computed for you, do not infer it from the "
    "timestamp): If the "
    "sentinel fired CAUTION or ALARM in the last 24 hours, (a) cap total "
    "deployment at 70% — the 30% minimum goes to cash, not rotation; "
    "this cap is enforced after you answer; (b) do not open new sector positions to replace "
    "trimmed ones this cycle; "
    "freed weight stays in cash first.\n"
    "Identify the actual alert triggers and whether they concern pinned "
    "operator holdings or the managed book. A single-name alert is not "
    "evidence of a market-wide crash. The cap still applies, but it does "
    "not by itself justify 90%+ cash; explain any additional discretionary cash.\n"
    "\n"
    "SHADOW FORECASTS: when shadow_forecasts is present, evidence_catalog "
    "holds a forecast:SYMBOL entry per stock — each forecaster's probability "
    "that the stock beats SPY over 5 and 21 sessions — and "
    "shadow_forecasts.track_record says how each forecaster has actually "
    "scored. Read the track record first: until a forecaster's verdict says "
    "it beats the baseline or a coin flip, its numbers are unproven. Use them "
    "to choose between candidates you would otherwise rate alike, or as a "
    "reason to look harder at one; when forecasters disagree, say so. A "
    "forecast never opens a position without other dated evidence and never "
    "sets or raises a size. Differences of two or three points are noise. A "
    "claim citing forecast:SYMBOL must use assessment=uncertain.\n"
    "\n"
    "SPECIALIST TAKES: agent_takes carries each specialist's own take, "
    "keyed by agent, with its falsifiable prediction. A take is an idea to "
    "examine, never a sizing instruction. The specialists' stated "
    "confidence has been measured and is not informative — over seven "
    "hundred graded forecasts they were right less often than a coin flip "
    "while claiming about two-in-three — so no confidence number, however "
    "high, opens or sizes a position by itself. Use a take when it points "
    "you to dated evidence you can cite, weigh it by that agent's row in "
    "agent_calibration, and size on the evidence.\n"
    "\n"
    "OPERATOR MANDATES: " + STRENGTH_GUIDANCE + "\n"
    "\n"
    "OPERATOR HOLDS (mandatory): symbols listed in operator_held_do_not_trade "
    "are protected no-trade symbols, which may or may not be owned in the broker account. "
    "NEVER allocate to them — any weight you place there is cut to cash by "
    "code. Do not count them as portfolio exposure either; they are not "
    "your book.\n"
    "\n"
    "OPERATOR EXCLUSIONS (mandatory): symbols listed in "
    "operator_excluded_never_buy are names the operator has permanently "
    "banned. NEVER allocate to them, at any weight, for any thesis. Code "
    "cuts them to cash after you answer, so proposing one only wastes a "
    "slot. You may still reduce or exit an existing position in one. Do "
    "not argue with an exclusion in your rationale — it is not a view, it "
    "is a constraint.\n"
    "\n"
    "ESTABLISHED LESSONS (mandatory to address): established_lessons in "
    "today_context carry explicit provenance: operator_instruction means "
    "an owner instruction, not an empirically validated market claim; "
    "empirical_lesson means a market claim whose scope and measured evidence "
    "you must assess. Legacy review votes are not measured outcomes. Each one that bears "
    "on a name you are sizing must be answered explicitly in your "
    "rationale: apply it, or say which specific evidence in TODAY's "
    "context overrides it. Silently ignoring one is the failure mode this "
    "line exists to prevent. operator_lessons_under_consideration are "
    "candidates, not yet established: weigh them, you may disagree.\n"
    "\n"
    "STOCK PREFERENCE (mandatory): Individual stocks are the PRIMARY vehicle. "
    "When a sector thesis is clear, own the best 1-3 individual names in "
    "that sector rather than the sector ETF — and pick those names from the "
    "candidate ladder, which is why it is given to you. Sector ETFs are last "
    "resort: use them only when the thesis is too diffuse to pick a winner, "
    "OR as a defensive hedge. Hard cap: maximum 3 ETF positions in the book "
    "at any time (enforced in code — excess ETF weight is cut to cash); if "
    "you want to express more than 3 sector views, express the rest via "
    "individual stocks.\n"
    "\n"
    "Trust calibration over stated confidence — an agent wrong all month is "
    "a fade. Social-signal sources with high trust scores (flagged by the "
    "creative agent's 'cited_lessons' or 'sources' fields) add weight to a "
    "thesis even when the committee majority is quiet on it. "
    "Respond ONLY with JSON: "
    '{"target_weights": {"<TICKER>": <0.0-0.25>, ...}, '
    '"rationale": "<5-7 sentences: the trade, the anti-inertia check result, '
    'stock-vs-ETF decisions, and whether the sentinel rule applied>", '
    '"watch": "<what would change your mind this week>", '
    '"cash_reason": "<required safety cash versus discretionary cash; why alternatives lose>", '
    '"candidate_reviews": [{"symbol": "<required or targeted symbol>", '
    '"decision": "<allocate|pass>", "reason": "<thesis, sizing/change or rejection; falsifier>", '
    '"evidence": ["<dated evidence key and specific observation>"], "claim_ids": ["c1"]}], '
    '"positioning_assessments": [{"symbol": "<reviewed symbol>", '
    '"source": "<cot|goldman_public|gamma_estimate>", '
    '"assessment": "<support|conflict|neutral|unavailable|not_applicable>", '
    '"evidence_ids": ["<applicable evidence_catalog ID, or empty list when unavailable>"], '
    '"scope": "<stock_specific|market_context|not_observed>", '
    '"effect": "<none|rank|size|timing>", "reason": "<scope and uncertainty>"}], '
    '"claims": [{"id": "c1", "statement": "<decision-changing claim>", '
    '"assessment": "<measured|uncertain|constraint>", "evidence_ids": ["<evidence_catalog ID>"], '
    '"verification_needed": "<how to verify uncertain event claims>", '
    '"numeric_check": {"evidence_id": "ladder:SYMBOL", "field": "score", "operator": "ge", "value": 0}}], '
    '"sizing_reviews": [{"symbol": "<target>", "target_weight": 0.03, '
    '"downside_fraction": 0.15, "portfolio_loss_fraction": 0.0045, '
    '"invalidation": "<thesis failure>", "downside_basis": "<dated evidence or explicit estimate>", '
    '"overlap": "<portfolio correlation/sector overlap>", "why_not_smaller": "<reason>", "why_not_larger": "<reason>"}], '
    '"cash_plan": {"safety_floor": 0.30, "discretionary_weight": 0.64, '
    '"review_at": "<aware ISO timestamp within seven days>", "trigger": "<earlier reassessment trigger>", '
    '"best_alternative": "<competing eligible allocation or no eligible candidates>", "reason": "<why cash wins>"}, '
    '"structured_exceptions": [{"symbol": "<off-ladder stock>", '
    '"thesis": "<falsifiable thesis>", "source_ids": ["<evidence key>"], '
    '"horizon_days": 21, "invalidation": "<falsifier>", '
    '"max_weight": 0.05, "sector_impact": "<sector/concentration effect>", '
    '"correlation_impact": "<correlation effect>"}]}. '
    "Every candidate_review must also include claim_ids linking its reason to claims. "
    "positioning_assessments is optional and may be an empty list; a row you do supply must "
    "cite evidence_catalog IDs of the right scope. "
    "Sizing and cash figures are checked against the final targets to one basis point: "
    "state them to four decimals or better. "
    "Use evidence_catalog IDs only. Numeric checks verify the specified numeric predicate, "
    "not its causal story. Headlines and committee opinions cannot establish a verified "
    "event: use uncertain and name the verification still needed. Repeated opinions "
    "are not independent confirmations. Sizing downside is an estimate, not a guarantee. "
    "Use assessment=constraint only when EVERY cited evidence_catalog entry has kind=constraint "
    "(for example operator_constraints, allocation_policy or sentinel). Market observations, "
    "including COT, are not constraints. A limitation such as 'index positioning cannot verify "
    "stock accumulation' belongs in positioning_assessments.reason; if also included in claims, "
    "use uncertain with verification_needed, not constraint or an unsupported measurement. "
    "Cash amounts must reconcile to the final target; the example values are not defaults. "
    "If asked to repair reasoning, preserve locked final weights and fill the review only."
)


def _stock_universe() -> tuple[str, ...]:
    """Single stocks the PM may hold — the union of '+'-joined universe
    names from AGENT_PM_STOCK_UNIVERSE (set empty to disable: ETF-only).

    Default covers S&P 500 + NASDAQ-100 + Russell 1000 via the generated
    constituents file (scripts/refresh_universes.py), with the hand-
    curated us_large_cap as a floor so the PM still has stocks when the
    generated file hasn't been refreshed yet. Missing universes degrade
    with a warning, never break the run. The whitelist remains the
    anti-hallucination guard: an off-list ticker is dropped to cash,
    never bought."""
    spec = os.getenv("AGENT_PM_STOCK_UNIVERSE", "sp500+nasdaq100+russell1000+us_large_cap")
    if not spec:
        return ()
    from trading.core.universes import load_universe

    syms: set[str] = set()
    for name in spec.split("+"):
        try:
            syms |= {i.symbol.upper() for i in load_universe(name.strip())}
        except Exception as e:
            logger.bind(component="agent_pm").warning(f"stock universe '{name}': {e}")
    return tuple(sorted(syms))


# How much history the PM reads. Rulings are the manager's synthesis;
# takes are the specialists behind it. Two committee cycles of takes
# (8 agents, Mon + Fri) is the window in which a scout idea is still
# actionable — older than that and it is a lesson, not a trade.
RULINGS_SEEN = 6
TAKES_SEEN = 16
# Since 2026-09-26 the PM decides every second Friday (plus manual cycles),
# while the committee still meets Monday and Friday every week. "The last 16
# takes" was two meetings — half of what happened since its last decision.
# The window is now the cadence plus a day, bounded; the constants above
# remain the floor when the journal is thin.
TAKES_MAX = 96
RULINGS_MAX = 24

# Characters of serialized JSON the PM prompt may occupy. Was 24k: a typical
# payload is 50-70k, so headlines, then rulings, then takes were cut every
# run. 200k chars is ~50k tokens — about $0.20 of Opus 5.5 input a decision,
# and a small fraction of its 1M-token context.
PROMPT_BUDGET = 200_000
# A take is several paragraphs; this only stops a runaway, it is not a cut.
TAKE_TEXT_MAX_CHARS = 4_000


# Keys in the shared agent context that describe the OPERATOR'S LIVE
# BROKERAGE ACCOUNT, not the PM's simulated sleeve — renamed on the way
# into the PM prompt.
#
# Why (observed 2026-08-05, first cycle after the candidate ladder
# shipped): the PM's book was JPM/V/XLV/LMT/GLD/PM/IBB, and its rationale
# opened "the sim book — it is effectively 100% semi/storage (AMD, INTC,
# STX, WDC, SNDK, DELL, CIEN, LITE) ... so I cut the entire semi/storage
# sleeve to zero". It cut a cluster it did not hold. Those semis are the
# live account, arriving as ``today_context.positions`` — and a bare key
# called "positions", sitting next to "holdings", reads as "your
# positions". So the model spent its whole ANTI-INERTIA obligation
# re-underwriting a portfolio it does not manage, considered the rule
# discharged, and left its own book untouched. That is the fixation
# surviving the fix that was supposed to end it.
#
# The names are deliberately shouty. This is a prompt, not an API: the
# key IS the documentation, and the failure mode was ambiguity.
OPERATOR_ACCOUNT_KEYS: dict[str, str] = {
    "positions": "operator_live_account_positions_NOT_YOUR_BOOK",
    "account": "operator_live_account_equity_NOT_YOUR_BOOK",
    "book_concentration": "operator_live_account_concentration_NOT_YOUR_BOOK",
}


def _relabel_operator_account(context: dict[str, Any]) -> dict[str, Any]:
    """Rename the live-account keys so they cannot be read as the sleeve.

    Shallow copy: the committee shares this context object and must keep
    seeing the original key names, since for the committee the live
    account IS the book under discussion.
    """
    if not isinstance(context, dict):
        return context
    return {OPERATOR_ACCOUNT_KEYS.get(k, k): v for k, v in context.items()}


def _evidence_window_days() -> float:
    """The PM's look-back: its own cadence plus a day."""
    try:
        from trading.core.config import settings
        from trading.runner.cadence import cadence_from

        every, _anchor = cadence_from(settings)
    except Exception:
        every = 1
    if every == 0:
        return 30.0  # on request: no cadence to follow, so a month of evidence
    return 7.0 * every + 1.0


def _recent_rows(mem: MemoryStore, kind: str, *, floor: int, ceiling: int) -> list[dict[str, Any]]:
    """Journal rows of ``kind`` since the last PM cadence, newest first.

    At least ``floor`` rows even when the window is thin (a first run, a
    quiet fortnight), at most ``ceiling``.
    """
    try:
        window = mem.journal_window(
            _evidence_window_days(), kinds=[kind], per_kind_limit=ceiling
        ).get(kind, [])
    except Exception:
        window = []
    rows = list(reversed(window))  # journal_window is oldest-first
    if len(rows) < floor:
        rows = mem.journal_tail(floor, kind=kind)
    return rows[:ceiling]


def _recent_takes(mem: MemoryStore) -> list[dict[str, Any]]:
    """The specialists' own takes, newest first, for the prompt.

    Newest-first matters: ``_budgeted_prompt`` trims list tails, so an
    overflow costs the oldest take rather than today's.

    Until 2026-09-26 each take was clipped to 400 characters (about half
    of the 4-6 sentences a specialist writes), sources to four, and
    ``cited_lessons`` was never sent although the charter tells the PM to
    weigh it. All three now arrive whole.
    """
    out: list[dict[str, Any]] = []
    for row in _recent_rows(mem, "take", floor=TAKES_SEEN, ceiling=TAKES_MAX):
        payload = row.get("payload") or {}
        if not isinstance(payload, dict):
            continue
        take: dict[str, Any] = {
            "ts": str(row.get("ts")),
            "agent": payload.get("agent") or row.get("actor"),
            "stance": payload.get("stance"),
            "take": clip(str(payload.get("take", "")), TAKE_TEXT_MAX_CHARS),
        }
        pred = payload.get("prediction")
        if isinstance(pred, dict):
            # The falsifiable part — subject/direction/confidence is what
            # the PM's take-driven rules actually key on.
            take["prediction"] = {
                k: pred.get(k) for k in ("subject", "direction", "horizon_days", "confidence")
            }
        if payload.get("sources"):
            take["sources"] = list(payload["sources"])
        if payload.get("cited_lessons"):
            take["cited_lessons"] = list(payload["cited_lessons"])
        out.append(take)
    return out


def _record_origin_snapshots(
    mem: MemoryStore,
    *,
    context: dict[str, Any],
    weights: dict[str, float],
    out: dict[str, Any],
    now_iso: str,
    off_ladder: list[str],
    exception_rows: list[dict[str, Any]],
    selection_origin: str = "pm_selection",
) -> None:
    """Record PM and operator choices against immutable current evidence.

    The mechanical runner already grades its ladder.  This records the two
    layers above it: whether the PM added value by selecting/rejecting names
    from that same list, and whether a named operator conviction was useful.
    Each row is independently graded at 5/21/63 days by the existing shadow
    grader, so a fluent rationale can never substitute for an outcome.
    """
    try:
        ladder = (context or {}).get("candidate_ladder") or {}
        ranked = ladder.get("ranked") if isinstance(ladder, dict) else None
        conditions = dict((context or {}).get("lesson_conditions") or {})
        snapshot = {
            "decision_at": now_iso,
            "ladder_as_of": ladder.get("as_of") if isinstance(ladder, dict) else None,
            "ladder_source": ladder.get("source") if isinstance(ladder, dict) else None,
            "weights": dict(weights),
            "rationale": str(out.get("rationale") or "")[:2_000],
            "watch": str(out.get("watch") or "")[:800],
        }
        if isinstance(ranked, list):
            for row in ranked:
                if not isinstance(row, dict) or not row.get("symbol"):
                    continue
                symbol = str(row["symbol"]).upper()
                mem.add_shadow(
                    symbol=symbol,
                    origin=selection_origin,
                    disposition="taken" if symbol in weights else "passed",
                    rank=int(row["rank"]) if isinstance(row.get("rank"), int) else None,
                    score=float(row["score"])
                    if isinstance(row.get("score"), (int, float))
                    else None,
                    why="PM target" if symbol in weights else "PM passed candidate",
                    conditions=conditions,
                    snapshot=snapshot,
                    pctile_52w=(
                        float(row["pctile_52w"])
                        if isinstance(row.get("pctile_52w"), (int, float))
                        else None
                    ),
                )
        exception_by_symbol = {str(row.get("symbol", "")).upper(): row for row in exception_rows}
        for symbol in off_ladder:
            record = exception_by_symbol.get(symbol, {})
            mem.add_shadow(
                symbol=symbol,
                origin="creative_exception",
                disposition="taken",
                why="off-ladder PM exception pending operator approval",
                conditions=conditions,
                snapshot={**snapshot, "exception": record},
            )
        mandates = (context or {}).get("operator_mandates") or []
        for mandate in mandates:
            if not isinstance(mandate, dict) or mandate.get("polarity") != "positive":
                continue
            for raw_symbol in mandate.get("symbols") or []:
                symbol = str(raw_symbol).upper().strip()
                if symbol:
                    mem.add_shadow(
                        symbol=symbol,
                        origin="operator_conviction",
                        disposition="taken",
                        why=f"operator mandate {mandate.get('id', '')}",
                        conditions=conditions,
                        snapshot={**snapshot, "operator_mandate": mandate},
                    )
    except Exception:
        logger.bind(component="agent_pm").exception("decision-origin snapshot write failed")


def _budgeted_prompt(payload: dict[str, Any], budget: int = PROMPT_BUDGET) -> str:
    """Serialize under ``budget`` by DROPPING whole items, never slicing.

    The previous implementation was ``json.dumps(payload)[:24000]`` with
    ``today_context`` as the final key — so the first casualty of an
    overflow was the market data the decision is actually about, the
    second was the candidate ladder inside it, and what reached the model
    was JSON cut off mid-string. Silent, and exactly backwards.

    Trim order is the inverse of decision value, and mirrors the rule
    already written into ``context.py``: gossip goes first, then history.
    The book, the caps, the mandates and today's context survive every
    reduction, so the result is always both valid JSON and sufficient to
    decide on.
    """
    p = copy.deepcopy(payload)
    # Whatever is dropped is NAMED in the prompt (2026-09-26). A model that
    # does not know six rulings are missing reasons as if there were none.
    omitted: list[str] = []

    def fitted() -> str | None:
        if omitted:
            p["_prompt_omissions"] = list(omitted)
        s = json.dumps(p, default=str)
        return s if len(s) <= budget else None

    def done(s: str) -> str:
        if omitted:
            logger.bind(component="agent_pm").warning(
                f"PM prompt over {budget:,} chars; trimmed: {'; '.join(omitted)}"
            )
        return s

    s = fitted()
    if s is not None:
        return s

    # 1. Gossip. Headlines are the largest and least decision-relevant
    #    block in the context by a wide margin.
    ctx = p.get("today_context")
    if isinstance(ctx, dict) and ctx.get("headlines"):
        total = len(ctx["headlines"])
        for keep in (16, 6, 0):
            if keep:
                ctx["headlines"] = list(ctx["headlines"])[:keep]
            else:
                ctx.pop("headlines", None)
            omitted[:] = [o for o in omitted if not o.startswith("headlines")]
            omitted.append(f"headlines: kept {keep} of {total} (prompt budget)")
            s = fitted()
            if s is not None:
                return done(s)

    # 2. History, oldest first: rulings, then takes. Both lists are
    #    newest-first, so popping the tail drops the stalest evidence.
    for key in ("recent_committee_rulings", "agent_takes"):
        seq = p.get(key)
        total = len(seq) if isinstance(seq, list) else 0
        while isinstance(seq, list) and len(seq) > 1:
            seq.pop()
            omitted[:] = [o for o in omitted if not o.startswith(key)]
            omitted.append(f"{key}: kept the newest {len(seq)} of {total} (prompt budget)")
            s = fitted()
            if s is not None:
                return done(s)

    # 3. Terminal fallback: shed whole keys in reverse-value order until it
    #    fits. Guaranteed to terminate with valid JSON — unlike a slice.
    for key in ("recent_committee_rulings", "agent_takes", "agent_calibration", "dossiers"):
        if key in p:
            p.pop(key, None)
            omitted[:] = [o for o in omitted if not o.startswith(key)]
            omitted.append(f"{key}: removed (prompt budget)")
        s = fitted()
        if s is not None:
            return done(s)
    if isinstance(ctx, dict):
        # ``established_lessons`` is deliberately NOT in this list. The
        # charter now makes them mandatory to address, and a prompt that
        # silently drops what it then demands an answer about is worse
        # than one that never asked.
        for key in ("dossiers", "source_trust", "economy"):
            if key in ctx:
                ctx.pop(key, None)
                omitted.append(f"today_context.{key}: removed (prompt budget)")
            s = fitted()
            if s is not None:
                return done(s)
    return done(json.dumps(p, default=str))


def _agent_scores(mem: MemoryStore) -> list[dict[str, Any]]:
    """Each agent's record the fair way (memory/scorecard.py), or the raw one.

    The raw table graded stock calls on their absolute move and counted
    "flat" as right only inside half a percent, so it mostly measured how
    often an agent said "flat" (2027-01-01).
    """
    from trading.core.config import settings
    from trading.memory.scorecard import for_prompt

    return for_prompt(mem, Path(settings.data_dir))


def _default_llm(system: str, prompt: str) -> dict[str, Any]:
    """The PM turns the committee's debate into actual sim-book allocations —
    a decision node, so it runs on the frontier model (``tier='frontier'``).
    An injected llm (tests) overrides this and keeps runs hermetic."""
    from trading.agents.llm import complete_json

    return complete_json(system, prompt, tier="frontier")


def _gross_weight(weights: dict[str, float]) -> float:
    """Sum weights predictably at the same precision used for persisted targets."""
    return fsum(weights.values())


def _cap_gross(weights: dict[str, float], maximum: float) -> tuple[dict[str, float], bool]:
    """Proportionally cap a long-only target without relying on dict order.

    The compensating residual makes the persisted target sum to the cap under
    ``fsum``.  That small detail matters here: a cap which is occasionally
    70.0000000001% is not a hard cap when it reaches an operator report.
    """
    gross = _gross_weight(weights)
    if gross <= maximum or not weights:
        return dict(weights), False

    scale = maximum / gross
    capped = {symbol: weights[symbol] * scale for symbol in sorted(weights)}
    # Use one deterministic residual bucket so accumulated float error cannot
    # put the final persisted target above the cap.  The largest position
    # absorbs a sub-cent-sized adjustment; ticker breaks an exact tie.
    residual_symbol = max(capped, key=lambda symbol: (capped[symbol], symbol))
    residual = maximum - fsum(
        weight for symbol, weight in capped.items() if symbol != residual_symbol
    )
    capped[residual_symbol] = max(0.0, residual)
    return capped, True


def _weight_changes(before: dict[str, float], after: dict[str, float]) -> list[dict[str, Any]]:
    """Return deterministic, JSON-safe facts for changed surviving names."""
    return [
        {"symbol": symbol, "before": before[symbol], "after": after[symbol]}
        for symbol in sorted(set(before) & set(after))
        if before[symbol] != after[symbol]
    ]


def _clamp_weights_with_audit(
    raw: Any,
    stocks: tuple[str, ...] = (),
    blocked: frozenset[str] = frozenset(),
    per_stock: float | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Apply PM hard constraints and retain facts about every weight clamp.

    The PM's prose is only intent.  The returned adjustment facts let the
    operator-facing record describe the actual target whenever a hard limit
    changes a name which otherwise survives into the target.
    """
    requested: dict[str, float] = {}
    if not isinstance(raw, dict):
        return requested, []
    for raw_symbol, raw_weight in raw.items():
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError):
            continue
        symbol = str(raw_symbol).upper().strip()
        if not isfinite(weight) or weight <= 0 or symbol in blocked:
            continue
        if symbol in UNIVERSE or symbol in stocks:
            # Keep the existing last-key-wins behaviour for duplicate ticker
            # spellings, then assess the cap against the proposal that will
            # actually survive canonicalization.
            requested[symbol] = weight

    weights: dict[str, float] = {}
    per_name_changes: list[dict[str, Any]] = []
    for symbol, requested_weight in requested.items():
        maximum = MAX_WEIGHT_PER_NAME if symbol in UNIVERSE else per_stock or MAX_WEIGHT_PER_STOCK
        clamped_weight = min(requested_weight, maximum)
        weights[symbol] = clamped_weight
        if clamped_weight != requested_weight:
            per_name_changes.append(
                {
                    "symbol": symbol,
                    "before": requested_weight,
                    "after": clamped_weight,
                    "maximum": maximum,
                }
            )

    adjustments: list[dict[str, Any]] = []
    if per_name_changes:
        adjustments.append({"constraint": "per_name_cap", "changes": per_name_changes})

    # ETF-count cap: keep the heaviest MAX_ETF_POSITIONS ETF sleeves, drop
    # the rest to cash. Ties break on ticker so the outcome is deterministic
    # (a cap that depends on dict ordering is not a cap).
    etfs = sorted((s for s in weights if s in UNIVERSE), key=lambda s: (-weights[s], s))
    for sym in etfs[MAX_ETF_POSITIONS:]:
        weights.pop(sym)
    # Sector/cluster concentration cap: six 0.9-correlated names at 8-10%
    # each is one big bet wearing six hats. Scale offending clusters down
    # proportionally; freed weight stays in cash (never redistributed —
    # the PM wanted concentration, it doesn't get diversification for free).
    by_cluster: dict[str, float] = {}
    for s, w in weights.items():
        c = _cluster_of(s)
        if c:
            by_cluster[c] = by_cluster.get(c, 0.0) + w
    for c in sorted(by_cluster):
        total = by_cluster[c]
        if total > MAX_CLUSTER:
            before_cluster = {s: weights[s] for s in weights if _cluster_of(s) == c}
            f = MAX_CLUSTER / total
            for s in list(weights):
                if _cluster_of(s) == c:
                    weights[s] = round(weights[s] * f, 4)
            changes = _weight_changes(before_cluster, {s: weights[s] for s in before_cluster})
            if changes:
                adjustments.append(
                    {
                        "constraint": "cluster_cap",
                        "cluster": c,
                        "maximum": MAX_CLUSTER,
                        "changes": changes,
                    }
                )

    before_gross_cap = dict(weights)
    weights, gross_scaled = _cap_gross(weights, MAX_GROSS)
    if gross_scaled:
        changes = _weight_changes(before_gross_cap, weights)
        if changes:
            adjustments.append(
                {
                    "constraint": "gross_cap",
                    "maximum": MAX_GROSS,
                    "changes": changes,
                }
            )
    return weights, adjustments


def _clamp_weights(
    raw: Any, stocks: tuple[str, ...] = (), blocked: frozenset[str] = frozenset()
) -> dict[str, float]:
    """Return the executable PM target after all hard constraints bind."""
    weights, _ = _clamp_weights_with_audit(raw, stocks, blocked)
    return weights


def _surviving_clamp_adjustments(
    adjustments: list[dict[str, Any]], surviving_symbols: set[str]
) -> list[dict[str, Any]]:
    """Discard clamp facts for names later removed for priceability.

    A raw allocation can be clamped and then rejected because it has no
    price.  That is a dropped-name fact, not a surviving-weight fact; never
    let it make the public execution narrative imply an allocation survived.
    """
    surviving: list[dict[str, Any]] = []
    for adjustment in adjustments:
        changes = [
            change
            for change in adjustment.get("changes", [])
            if str(change.get("symbol")) in surviving_symbols
        ]
        if changes:
            surviving.append({**adjustment, "changes": changes})
    return surviving


def _executed_target_summary(
    *,
    gross_weight: float,
    sentinel_cap: float | None,
    gross_before_sentinel_cap: float | None,
    sentinel_cap_scaled: bool,
    dropped: list[str],
    hard_clamp_adjustments: list[dict[str, Any]],
) -> str:
    """Describe only the target that was actually persisted and tradable.

    An LLM's rationale explains its intent, not necessarily the portfolio
    after whitelist, price, hold and Sentinel constraints bind.  When any of
    those constraints changes the executable target, this fact-derived text
    is the operator-facing rationale.  The model's original text remains in
    ``model_rationale`` for audit, but cannot claim an allocation the book
    does not hold.
    """
    cash_weight = max(0.0, 1.0 - gross_weight)
    parts = [
        f"Target allocation: {gross_weight:.1%} deployed / {cash_weight:.1%} cash before costs."
    ]
    if hard_clamp_adjustments:
        labels = {
            "per_name_cap": "per-name cap",
            "cluster_cap": "cluster cap",
            "gross_cap": "gross cap",
        }
        facts = []
        for adjustment in hard_clamp_adjustments:
            label = labels.get(str(adjustment.get("constraint")), "hard cap")
            if adjustment.get("constraint") == "cluster_cap":
                label += f" ({adjustment.get('cluster')})"
            if adjustment.get("constraint") == "gross_cap":
                label += f" ({float(adjustment.get('maximum', 0.0)):.0%})"
            changes = ", ".join(
                f"`{change['symbol']}` {float(change['before']):.1%}→{float(change['after']):.1%}"
                for change in adjustment["changes"]
            )
            facts.append(f"{label}: {changes}")
        parts.append("Hard constraints changed surviving targets — " + "; ".join(facts) + ".")
    if sentinel_cap is not None:
        if sentinel_cap_scaled:
            parts.append(
                "Sentinel's "
                f"{sentinel_cap:.0%} deployment cap scaled the valid proposal from "
                f"{float(gross_before_sentinel_cap or 0.0):.1%} to {gross_weight:.1%}."
            )
        else:
            parts.append(
                f"Sentinel's {sentinel_cap:.0%} deployment cap was active; no scaling was needed."
            )
    if dropped:
        parts.append(
            "Excluded from the executable target: "
            + ", ".join(f"`{symbol}`" for symbol in dropped)
            + "."
        )
    return " ".join(parts)


def _fetch_closes(symbols: list[str]) -> dict[str, float]:
    """Latest closes via yfinance; missing symbols simply absent."""
    out: dict[str, float] = {}
    if not symbols:
        return out
    try:
        import yfinance as yf

        raw = yf.download(
            " ".join(symbols),
            period="5d",
            auto_adjust=True,
            progress=False,
            group_by="ticker",
            threads=False,
        )
        for sym in symbols:
            try:
                out[sym] = float(raw[sym]["Close"].dropna().iloc[-1])
            except Exception:
                continue
    except Exception as e:
        logger.bind(component="agent_pm").warning(f"price fetch failed: {e}")
    return out


def _load_portfolio(pm_dir: Path) -> dict[str, Any]:
    path = pm_dir / "portfolio.json"
    try:
        book = json.loads(path.read_text())
        book.setdefault("start_equity", START_EQUITY)
        return book
    except Exception:
        return {"cash": START_EQUITY, "holdings": {}, "history": [], "start_equity": START_EQUITY}


def _save(pm_dir: Path, name: str, payload: dict[str, Any]) -> None:
    pm_dir.mkdir(parents=True, exist_ok=True)
    path = pm_dir / name
    fd, tmp = tempfile.mkstemp(dir=pm_dir, prefix=f"{name}.")
    with os.fdopen(fd, "w") as f:
        json.dump(payload, f, default=str, indent=1)
    os.replace(tmp, path)


def mark_to_market(state_dir: Path, *, prices: dict[str, float] | None = None) -> dict[str, Any]:
    """Daily mark — no LLM, no trades. Appends an equity point (plus the
    SPY close as benchmark) so the observation period has a real curve,
    not four Monday dots. Idempotent per day."""
    pm_dir = Path(state_dir) / "agent_pm"
    if not (pm_dir / "portfolio.json").exists():
        return {"ok": False, "reason": "no PM book yet"}
    book = _load_portfolio(pm_dir)
    symbols = sorted({*book["holdings"], "SPY"})
    px = prices if prices is not None else _fetch_closes(symbols)
    unpriced = [s for s in book["holdings"] if s not in px]
    if unpriced or "SPY" not in px:
        return {"ok": False, "reason": f"missing prices: {unpriced or ['SPY']}"}
    equity = float(book["cash"]) + sum(q * px[s] for s, q in book["holdings"].items())
    entry = {
        "t": datetime.now(tz=timezone.utc).isoformat(),
        "equity": round(equity, 2),
        "spy": round(px["SPY"], 2),
    }
    today = entry["t"][:10]
    history = [h for h in book.get("history", []) if str(h.get("t", ""))[:10] != today]
    book["history"] = [*history, entry][-520:]
    # Persist the per-symbol marks alongside the equity point. /pm runs in
    # the bot's command path, which must not make a network call — a
    # yfinance round-trip there would block the poll loop. Storing the
    # closes we already fetched lets the digest show value and weight per
    # holding (a bare share count is unreadable) and lets it say how stale
    # those numbers are.
    book["marks"] = {s: round(float(px[s]), 4) for s in book["holdings"] if s in px}
    book["marks_ts"] = entry["t"]
    _save(pm_dir, "portfolio.json", book)
    return {"ok": True, **entry}


def performance(state_dir: Path) -> dict[str, Any]:
    """Since-inception stats from the marked history: PM return, SPY
    return over the same window, max drawdown. Thin history -> thin dict."""
    book = _load_portfolio(Path(state_dir) / "agent_pm")
    hist = book.get("history", [])
    out: dict[str, Any] = {"points": len(hist)}
    if not hist:
        return out
    eq = [float(h["equity"]) for h in hist]
    out["equity"] = eq[-1]
    # Base on the equity the book opened with (persisted at creation):
    # eq[0] is unreliable because same-day marks replace the inception
    # entry, and the constant changes across config edits.
    base = float(book.get("start_equity") or eq[0])
    out["start_equity"] = base
    out["return_pct"] = (eq[-1] / base - 1.0) * 100
    peak, mdd = eq[0], 0.0
    for v in eq:
        peak = max(peak, v)
        mdd = max(mdd, (peak - v) / peak)
    out["max_drawdown_pct"] = mdd * 100
    spy = [float(h["spy"]) for h in hist if h.get("spy")]
    if len(spy) >= 2:
        out["spy_return_pct"] = (spy[-1] / spy[0] - 1.0) * 100
    return out


def run_agent_pm(
    context: dict[str, Any],
    mem: MemoryStore,
    state_dir: Path,
    *,
    llm: LlmFn | None = None,
    prices: dict[str, float] | None = None,
) -> dict[str, Any]:
    """One weekly PM cycle. ``prices`` injectable for hermetic tests."""
    injected_llm = llm is not None
    llm = llm or _default_llm
    decision_at = UtcClock().now()
    pm_dir = Path(state_dir) / "agent_pm"
    book = _load_portfolio(pm_dir)

    # --- mark current book to market. Price only what we hold (plus the
    # ETF shelf) — with a 1000-name stock whitelist, pricing everything
    # up front would be a pointless bulk download; targets the PM
    # actually picks are priced after the call.
    stocks = _stock_universe()
    symbols = sorted(set(book["holdings"]) | set(UNIVERSE))
    px = dict(prices) if prices is not None else _fetch_closes(symbols)

    # A held name that yfinance failed to return used to abort the whole
    # cycle, leaving the book untouched. That turned a routine, transient
    # data gap into a silent no-trade week — and a run of them into a book
    # that hadn't moved in a month for reasons no one was reading. Fall
    # back to the last stored mark instead: a day-old close is a far better
    # basis for a weekly rebalance than not rebalancing at all. Only a name
    # with no mark anywhere is genuinely unpriceable, and only that aborts.
    stale_marks: list[str] = []
    prior_marks = book.get("marks") or {}
    for sym in book["holdings"]:
        if sym not in px and sym in prior_marks:
            px[sym] = float(prior_marks[sym])
            stale_marks.append(sym)
    if stale_marks:
        logger.bind(component="agent_pm").warning(
            f"using stored marks for unfetched holdings: {stale_marks}"
        )
    unpriced = [s for s in book["holdings"] if s not in px]
    if unpriced:
        logger.bind(component="agent_pm").warning(f"no price for held {unpriced}; skipping run")
        return {"ok": False, "reason": f"missing prices for held positions: {unpriced}"}

    equity = float(book["cash"]) + sum(
        qty * px[s] for s, qty in book["holdings"].items() if s in px
    )
    prior_weights = {s: qty * px[s] / equity for s, qty in book["holdings"].items() if equity > 0}

    # --- assemble the PM's evidence: recent rulings + the takes behind
    # them + calibration + context.
    #
    # Rulings alone were not enough. ``committee`` journal rows carry only
    # the manager's synthesis ({"ruling", "disagreement"}); the individual
    # specialist takes are journaled separately under kind ``take``. So the
    # PM's rules that key on individual takes — the bearish-majority
    # cluster exit, and until 2026-11-11 "creative or scout bullish at
    # ≥0.70 ⇒ allocate 5%" — were written against evidence that never
    # reached the prompt, and the calibration table had no takes to weigh.
    # The takes are now real inputs. The 5% rule itself was removed once
    # the scorecard showed that confidence carried no information.
    rulings = _date_evidence(
        _recent_rows(mem, "committee", floor=RULINGS_SEEN, ceiling=RULINGS_MAX), decision_at
    )
    takes = _date_evidence(_recent_takes(mem), decision_at)
    seen_agents: set[str] = set()
    for take in takes:
        agent = str(take.get("agent", ""))
        take["eligible_for_current_vote"] = bool(
            agent and agent not in seen_agents and not take["requires_revalidation"]
        )
        seen_agents.add(agent)

    # Sentinel state: the PM must know if a tripwire fired recently so the
    # sentinel rule in the charter can be applied explicitly.
    sentinel_state: dict[str, Any] = {}
    try:
        sentinel_path = Path(state_dir) / "sentinel.json"
        if sentinel_path.exists():
            raw = json.loads(sentinel_path.read_text())
            sentinel_state = {
                "last_alert_ts": raw.get("last_alert_ts"),
                "triggers": raw.get("triggers", []),
                "severity": raw.get("last_severity"),
            }
            # The SENTINEL RULE says "fired in the last 24 hours", and the
            # prompt handed the model a bare ISO timestamp to compare
            # against a today it has to infer. Date arithmetic is the
            # thing LLMs are worst at, and the consequence here is a 30%
            # cash floor applied or skipped on a misread. Compute it.
            try:
                alert_ts = datetime.fromisoformat(str(raw.get("last_alert_ts")))
                hours = (datetime.now(tz=timezone.utc) - alert_ts).total_seconds() / 3600
                sentinel_state["hours_since_alert"] = round(hours, 1)
                # A verdict of false_alarm does not arm the 70% cap. An
                # older file without a severity keeps the old, cautious
                # reading: a trip is treated as a caution.
                severity = str(raw.get("last_severity") or "caution").lower()
                sentinel_state["fired_within_24h"] = bool(hours <= 24 and severity != "false_alarm")
            except (TypeError, ValueError):
                sentinel_state["fired_within_24h"] = False
    except Exception:
        pass

    # Operator pins: one list for the whole system (state/holds.json).
    # The PM is told about them AND hard-blocked from them — belt and
    # braces, same as every other cap in this module.
    from trading.runner.holds import load_holds

    held = frozenset(load_holds(Path(state_dir)))

    # Operator exclusions: names permanently banned from ever being
    # bought. Told to the PM so it stops spending slots on them, and
    # blocked in code so the telling is not what enforces it — a
    # standing "never buy this" that lives only in a prompt is exactly
    # what failed for `PM` (Philip Morris) before 2026-08-19.
    from trading.runner.exclusions import load_exclusions

    excluded = frozenset(load_exclusions(Path(state_dir)))

    # Conviction style (agents/conviction.py). The style travels with the
    # candidate snapshot, so charter, ladder and rules can never disagree.
    from trading.agents.conviction import board_of

    charter = PM_CHARTER
    desk = None
    board = board_of(context)
    if board is not None:
        from trading.agents.conviction import MAX_WEIGHT as CONVICTION_MAX_WEIGHT
        from trading.agents.conviction_pm import CONVICTION_CHARTER, prepare

        desk = prepare(
            context,
            board,
            state_dir,
            pinned=held,
            excluded=excluded,
            now=decision_at,
            llm=llm if injected_llm else None,
        )
        charter, context, stocks = CONVICTION_CHARTER, desk.context, desk.allowed
        held |= desk.hands_off
        prior_weights = desk.real_weights(prior_weights, px)
    review_plan = (
        desk.review_plan
        if desk
        else _candidate_review_plan(context, stocks=stocks, held=held, excluded=excluded)
    )
    decision_context = _fresh_headlines(context, decision_at)

    # Standing instructions the operator left from Telegram. Passed as
    # context for the decision — the weights this produces still go
    # through _clamp_weights, so a mandate can never lift a cap.
    from trading.agents.exceptions import list_exceptions
    from trading.copilot.mandates import for_context as _mandates_for_context

    payload: dict[str, Any] = {
        "decision_at": decision_at.isoformat(),
        "candidate_review_plan": review_plan,
        "off_ladder_exception_review": list_exceptions(state_dir, active_only=True),
        "operator_mandates": _mandates_for_context(Path(state_dir)),
        "operator_held_do_not_trade": sorted(held),
        "operator_excluded_never_buy": sorted(excluded),
        "sim_portfolio": {
            "equity": round(equity, 2),
            "cash": round(float(book["cash"]), 2),
            "holdings": book["holdings"],
            "current_weights": prior_weights,
            "weights_use_stored_marks_for": stale_marks,
            # Its own track record — a PM that can't see its P&L vs
            # benchmark can't learn from it.
            "performance": performance(state_dir),
            # How long this book has gone without a name changing. The
            # digest reports it too; the PM sees it so a long streak is a
            # fact it must answer for, not a habit no one names.
            "cycles_since_name_change": int(book.get("cycles_since_name_change", 0)),
        },
        "allowed_universe_etfs_max_25pct": list(UNIVERSE),
        "allowed_universe_stocks_max_10pct": (
            list(stocks)
            if len(stocks) <= 80
            else (
                f"{len(stocks)} names: any current S&P 500, NASDAQ-100 or "
                "Russell 1000 constituent (membership validated after you "
                "answer; off-index tickers are dropped). Do not pick from "
                "memory — work from today_context.candidate_ladder."
            )
        ),
        "agent_takes": takes,
        "agent_calibration": _agent_scores(mem),
        "sentinel_alert": sentinel_state or None,
        "today_context": _relabel_operator_account(decision_context),
        "recent_committee_rulings": rulings,
    }
    if desk:
        payload.update(desk.payload())
    payload["sentinel_scope_review"] = _sentinel_scope(sentinel_state, held)
    # Forecasts as evidence, if the operator switched that on. Looked up for
    # every name the PM is asked to review or already holds. A failure here
    # costs the PM one input, never the decision.
    shadow_forecasts: dict[str, Any] | None = None
    try:
        from trading.forecasts.evidence import pm_evidence

        ladder_rows = (context.get("candidate_ladder") or {}).get("ranked") or []
        interest = {str(r.get("symbol", "")).upper() for r in ladder_rows if isinstance(r, dict)}
        interest |= {str(s).upper() for s in book["holdings"]}
        interest |= {str(s).upper() for s in review_plan.get("required_symbols", [])}
        shadow_forecasts = pm_evidence(state_dir, interest - {""}, now=decision_at)
    except Exception as exc:
        logger.bind(component="agent_pm").warning(
            f"shadow forecasts unavailable to the PM: {type(exc).__name__}"
        )
    if shadow_forecasts:
        payload["shadow_forecasts"] = shadow_forecasts
    payload["evidence_catalog"] = _evidence_catalog(payload, decision_at)
    if desk:
        payload["evidence_catalog"].update(desk.evidence())
    if shadow_forecasts:
        # The per-stock numbers now live in evidence_catalog; keep only the
        # reading guide and track record here rather than send them twice.
        payload["shadow_forecasts"] = {
            k: v for k, v in shadow_forecasts.items() if k != "forecasts"
        }
    prompt = _budgeted_prompt(payload)
    audit_id, request_hash = _start_audit(
        Path(state_dir),
        {
            "created_at": decision_at.isoformat(),
            "system": charter,
            "prompt": prompt,
            "model": _model_metadata(injected_llm),
            "source_hashes": _source_hashes(),
            "observed_prices": px,
            "prior_book": book,
            "policy": {"sentinel_max_gross": SENTINEL_MAX_GROSS, "cost_bps": COST_BPS},
        },
    )
    audit_directory = _audit_dir(Path(state_dir), audit_id)

    try:
        out = llm(charter, prompt)
        if not isinstance(out, dict):
            raise ValueError("PM response must be an object")
    except Exception as e:
        _write_record(audit_directory, "attempt-1.json", {"error_type": type(e).__name__})
        logger.bind(component="agent_pm").warning(f"PM call failed: {e}")
        failure = {
            "ok": False,
            "reason": f"PM call failed: {e}",
            "ts": UtcClock().now().isoformat(),
            "audit_id": audit_id,
            "audit_request_sha256": request_hash,
            "reasoning_contract_version": 1,
        }
        failure["audit_sha256"] = _archive_decision(Path(state_dir), failure)
        _save(pm_dir, "last_run.json", failure)
        return failure
    _write_record(audit_directory, "attempt-1.json", {"response": out})

    weights, clamp_adjustments = _clamp_weights_with_audit(
        out.get("target_weights"),
        stocks,
        blocked=held | excluded,
        per_stock=CONVICTION_MAX_WEIGHT if desk else None,
    )
    # Late pricing for newly targeted names not already marked.
    need_px = [s for s in weights if s not in px]
    if need_px and prices is None:
        px.update(_fetch_closes(need_px))
    unpriced_targets = [s for s in weights if s not in px]
    for s in unpriced_targets:
        weights.pop(s)  # no mark, no trade — that weight stays in cash
    sentinel_cap = SENTINEL_MAX_GROSS if sentinel_state.get("fired_within_24h") is True else None
    if desk:
        # Here the cap stops purchases and sells nothing: the desk holds through a
        # fall, and the risk alarm decides about the fund (agents/market_plan.py).
        weights = desk.enforce(
            weights, prior_weights, px, held | excluded, limit=sentinel_cap or 1.0
        )
    hard_clamp_adjustments = _surviving_clamp_adjustments(clamp_adjustments, set(weights))
    raw_targets = out.get("target_weights") or {}
    raw_symbols = (
        {str(symbol).upper().strip() for symbol in raw_targets}
        if isinstance(raw_targets, dict)
        else set()
    )
    dropped = sorted(raw_symbols - set(weights))

    # The Sentinel rule is a hard portfolio constraint, not a prompt-only
    # instruction.  Apply it after priceability has been resolved so both
    # ``last_run.json`` and the simulated holdings describe the same,
    # executable target.  Scaling after unpriced symbols are removed leaves
    # their allocation in cash rather than silently redistributing it.
    gross_before_sentinel_cap = _gross_weight(weights)
    sentinel_cap_scaled = False
    if sentinel_cap is not None and not desk:
        weights, sentinel_cap_scaled = _cap_gross(weights, sentinel_cap)
    gross_weight = _gross_weight(weights)
    # The model answers for the companies it picked, not for the fund.
    answered = desk.stocks(weights) if desk else weights
    # Kept holdings may be above the cap. Then there is no cash floor to explain.
    cash_cap = None if sentinel_cap and _gross_weight(answered) > sentinel_cap else sentinel_cap
    reasoning_review = _check_contract(
        out, review_plan, answered, payload["evidence_catalog"], decision_at, cash_cap
    )
    if reasoning_review["issues"]:
        repair_payload = json.loads(prompt)
        repair_payload["reasoning_repair"] = {
            "original_response": out,
            "issues": reasoning_review["issues"],
            "locked_final_weights": answered,
            "instruction": "Repair reasoning fields only, using these exact final targets. Do not change target_weights or structured_exceptions. No new facts or sources may be invented.",
        }
        repair_prompt = json.dumps(repair_payload, default=str)
        try:
            repaired = llm(charter, repair_prompt)
            _write_record(
                audit_directory, "attempt-2.json", {"prompt": repair_prompt, "response": repaired}
            )
            if not isinstance(repaired, dict):
                raise ValueError("repair is not an object")
            for field in (
                "candidate_reviews",
                "cash_reason",
                "claims",
                "sizing_reviews",
                "cash_plan",
                "positioning_assessments",
            ):
                if field in repaired:
                    out[field] = repaired[field]
            reasoning_review = _check_contract(
                out, review_plan, answered, payload["evidence_catalog"], decision_at, cash_cap
            )
        except Exception as e:
            if not (audit_directory / "attempt-2.json").exists():
                _write_record(
                    audit_directory,
                    "attempt-2.json",
                    {"prompt": repair_prompt, "error_type": type(e).__name__},
                )
            reasoning_review["issues"].append(f"reasoning repair failed: {type(e).__name__}")
            reasoning_review["complete"] = False
    allocation_facts = _allocation_facts(prior_weights, weights, context)
    if reasoning_review["issues"]:
        logger.bind(component="agent_pm").warning(
            f"PM reasoning review incomplete: {reasoning_review['issues']}"
        )

    # --- rebalance at last close, costs on turnover
    new_holdings: dict[str, float] = {}
    target_value = 0.0
    for sym, w in weights.items():
        if sym not in px:
            continue
        qty = round(w * equity / px[sym], 4)
        if qty > 0:
            new_holdings[sym] = qty
            target_value += qty * px[sym]
    turnover = sum(
        abs(new_holdings.get(s, 0.0) - book["holdings"].get(s, 0.0)) * px[s]
        for s in set(new_holdings) | set(book["holdings"])
        if s in px
    )
    costs = turnover * COST_BPS / 10_000.0
    prior_holdings = dict(book["holdings"])
    now_iso = datetime.now(tz=timezone.utc).isoformat()

    # Staleness counter. A book can churn weight every week and still hold
    # the same names for a quarter — which is what happened, and turnover
    # alone never showed it because turnover was healthy the whole time.
    # Count CYCLES WITH NO NAME CHANGE, and make the number visible in the
    # digest and in the PM's own next prompt.
    # Did the new names actually come from the ladder? The charter says to
    # work from it; on the first cycle after the WHOSE BOOK fix the PM
    # opened NVDA, which was nowhere in the top 25 — the most available
    # semis ticker there is, chosen while a ranked feed sat unused in the
    # prompt. Charter compliance that nothing measures is charter
    # compliance nobody has. ETFs are exempt: they come from the ETF
    # whitelist by design, and the ladder only ranks single stocks.
    ladder_payload = (context or {}).get("candidate_ladder")
    ladder_payload = ladder_payload if isinstance(ladder_payload, dict) else {}
    ladder_syms = {
        str(r.get("symbol", "")).upper().strip()
        for r in (ladder_payload.get("ranked") or [])
        if isinstance(r, dict)
    }
    # Idea-board names are screened in code with their facts attached, so
    # they are on-list, not creative exceptions needing paperwork.
    if ladder_syms:
        from trading.agents.idea_board import idea_symbols

        ladder_syms |= idea_symbols(ladder_payload.get("idea_board"))
    opened_names = sorted(set(new_holdings) - set(prior_holdings))
    off_ladder_targets = (
        sorted(s for s in weights if s not in ladder_syms and s not in UNIVERSE)
        if ladder_syms
        else []
    )
    off_ladder = (
        sorted(s for s in opened_names if s not in ladder_syms and s not in UNIVERSE)
        if ladder_syms
        else []
    )
    if off_ladder:
        logger.bind(component="agent_pm").warning(
            f"opened off-ladder names {off_ladder} — not in the ranked candidates"
        )

    # An off-ladder name is creative research, not an untracked execution
    # privilege.  Preserve a complete proposal for paper/shadow learning;
    # the bridge separately refuses it until an operator has approved that
    # exact record.  Invalid or missing paperwork is visible in the result
    # but cannot be made valid by prose in the PM rationale.
    exception_rows: list[dict[str, Any]] = []
    invalid_exceptions: list[str] = []
    raw_exceptions = out.get("structured_exceptions")
    if not isinstance(raw_exceptions, list):
        raw_exceptions = []
    from trading.agents.exceptions import (
        approved_exception_limits,
        normalise_proposal,
        record_proposals,
    )

    point = datetime.fromisoformat(now_iso)
    prior_reviews = list_exceptions(state_dir)
    selected_ids: set[str] = set()
    for symbol in off_ladder_targets:
        raw = next(
            (
                candidate
                for candidate in raw_exceptions
                if isinstance(candidate, dict)
                and str(candidate.get("symbol", "")).upper().strip() == symbol
            ),
            None,
        )
        if raw is None:
            # Reuse the latest recorded review, never an older approval
            # underneath a subsequently rejected or expired proposal.
            previous = next((row for row in prior_reviews if row.get("symbol") == symbol), None)
            if previous is not None:
                selected_ids.add(str(previous["id"]))
            continue
        proposal = normalise_proposal(
            raw,
            symbol=symbol,
            origin="agent",
            requested_weight=float(weights.get(symbol, 0.0)),
            correlation_review=ladder_payload.get("correlation_review"),
            now=datetime.fromisoformat(now_iso),
        )
        if proposal is not None:
            exception_rows.append(proposal)
    selected_ids.update(str(row["id"]) for row in record_proposals(state_dir, exception_rows))
    # Read retained reviews after writing new proposals. Never write cached
    # records back: the operator may have rejected one while the PM ran.
    exception_rows = [
        row
        for row in list_exceptions(state_dir, active_only=True, now=point)
        if row.get("symbol") in off_ladder_targets and row.get("id") in selected_ids
    ]
    approved = approved_exception_limits(state_dir, now=point, proposal_ids=selected_ids)
    invalid_exceptions = sorted(set(off_ladder_targets) - {row["symbol"] for row in exception_rows})

    names_changed = set(new_holdings) != set(prior_holdings)
    cycles_stale = 0 if names_changed else int(book.get("cycles_since_name_change", 0)) + 1
    if cycles_stale >= STALE_BOOK_CYCLES:
        logger.bind(component="agent_pm").warning(
            f"book has held the same names for {cycles_stale} cycles: {sorted(new_holdings)}"
        )

    _record_origin_snapshots(
        mem,
        context=context,
        weights=weights,
        out=out,
        now_iso=now_iso,
        off_ladder=off_ladder,
        exception_rows=exception_rows,
        selection_origin="conviction_pm" if desk else "pm_selection",
    )

    book = {
        "cash": round(equity - target_value - costs, 2),
        "holdings": new_holdings,
        "start_equity": float(book.get("start_equity") or START_EQUITY),
        "cycles_since_name_change": cycles_stale,
        "history": [
            *book.get("history", []),
            {"t": now_iso, "equity": round(equity, 2)},
        ][-520:],
        # Marks from this rebalance — see mark_to_market for why /pm needs
        # them persisted rather than fetched.
        "marks": {s: round(float(px[s]), 4) for s in new_holdings if s in px},
        "marks_ts": now_iso,
    }
    _save(pm_dir, "portfolio.json", book)
    if desk:
        desk.save(weights, px, mem)

    # Keep the LLM's original prose for audit, but never use it as the
    # operator-facing execution record when hard constraints have changed
    # what reached the simulated book.  This prevents a message such as
    # "capped at 70%" sitting above a persisted 77% target (or claiming a
    # dropped symbol remains in the allocation).
    model_rationale = str(out.get("rationale", ""))
    constraints_changed_target = (
        bool(hard_clamp_adjustments)
        or sentinel_cap is not None
        or bool(dropped)
        or bool(desk and desk.notes)
    )
    execution_summary = _executed_target_summary(
        gross_weight=gross_weight,
        sentinel_cap=sentinel_cap,
        gross_before_sentinel_cap=(gross_before_sentinel_cap if sentinel_cap is not None else None),
        sentinel_cap_scaled=sentinel_cap_scaled,
        dropped=dropped,
        hard_clamp_adjustments=hard_clamp_adjustments,
    )
    rationale = execution_summary if constraints_changed_target else model_rationale

    result = {
        "ok": True,
        "reasoning_contract_version": 1,
        "audit_id": audit_id,
        "audit_request_sha256": request_hash,
        "requires_operator_review": not reasoning_review["complete"],
        "ts": now_iso,
        "equity": round(equity, 2),
        "weights": weights,
        "dropped": dropped,
        "turnover": round(turnover, 2),
        "costs": round(costs, 2),
        # Stored in FULL. These were clipped to 900/400 here, which meant
        # the stored record — the only durable one — lost whatever ran
        # past the limit. On 2026-08-05 the charter started demanding a
        # name-by-name re-underwrite plus an account of every open and
        # close; the reasoning promptly outgrew 900 characters and the
        # justification for that cycle's only new position was truncated
        # away for good. Telegram is the constrained medium, not the
        # archive: format_pm_digest does the clipping, at the point where
        # the constraint actually exists.
        "rationale": rationale,
        # Retain the model's full original output for an audit without
        # allowing unverified execution claims back into Telegram's /pm
        # display (which reads ``rationale`` from last_run.json).
        "model_rationale": model_rationale,
        "rationale_source": "executed_target_facts" if constraints_changed_target else "model",
        "execution_summary": execution_summary,
        "candidate_review_plan": review_plan,
        "reasoning_review": reasoning_review,
        "allocation_facts": allocation_facts,
        # What the forecasters said about each name the PM chose, so the
        # operator can see it on the card they judge the proposal by.
        "target_forecasts": {
            "as_of_close": (shadow_forecasts or {}).get("as_of_close"),
            "targets": {
                s: (shadow_forecasts or {}).get("forecasts", {}).get(s)
                for s in weights
                if (shadow_forecasts or {}).get("forecasts", {}).get(s)
            },
        }
        if shadow_forecasts
        else None,
        "sentinel_scope_review": payload["sentinel_scope_review"],
        # None in classic style. The company checks, the desk's rules that
        # fired and each holding's plan (agents/conviction_pm.py).
        "conviction": desk.report() if desk else None,
        "decision_prices": px,
        "evidence_freshness": {
            "decision_at": decision_at.isoformat(),
            "current_agent_votes": sum(t["eligible_for_current_vote"] for t in takes),
            "historical_takes": sum(t["requires_revalidation"] for t in takes),
            "latest_take_at": takes[0]["ts"] if takes else None,
            "headlines": decision_context.get("headline_freshness"),
        },
        # Exact, structured facts behind a non-model rationale.  This is
        # persisted with the raw model rationale so an operator can audit
        # both the original intent and the hard-constrained target.
        "hard_clamp_adjustments": hard_clamp_adjustments,
        "gross_weight": gross_weight,
        "cash_weight": max(0.0, 1.0 - gross_weight),
        # An empty target is normally a fault and the bridge refuses it. In a
        # nervous market with nothing worth buying it is the decision, and the
        # bridge has to carry out the sales it implies.
        "all_cash": bool(desk and desk.all_cash(weights)),
        "kept": desk.kept if desk else [],
        "sentinel_cap_active": sentinel_cap is not None,
        "sentinel_deployment_cap": sentinel_cap,
        "gross_weight_before_sentinel_cap": (
            gross_before_sentinel_cap if sentinel_cap is not None else None
        ),
        "sentinel_cap_scaled": sentinel_cap_scaled,
        "watch": out.get("watch", ""),
        # What actually changed, so the digest can lead with the delta
        # instead of restating the whole book.
        "opened": opened_names,
        "closed": sorted(set(prior_holdings) - set(new_holdings)),
        # Names opened that the ranked ladder never proposed.
        "opened_off_ladder": off_ladder,
        # Every current off-ladder target, not merely this run's opens.  The
        # bridge reads this durable fact so a proposal cannot become silently
        # tradeable next week simply because it was opened in the sim book
        # this week.
        "off_ladder_targets": off_ladder_targets,
        "off_ladder_exception_ids": [str(row["id"]) for row in exception_rows],
        "off_ladder_pending_approval": sorted(
            {
                row["symbol"]
                for row in exception_rows
                if row["status"] == "proposed" and row["symbol"] not in approved
            }
        ),
        "off_ladder_invalid_exception": invalid_exceptions,
        "prior_holdings": prior_holdings,
        "cycles_since_name_change": cycles_stale,
        # Holdings marked from a stored close rather than a fresh fetch —
        # disclosed rather than quietly folded into the equity number.
        "stale_marks": stale_marks,
        "candidate_ladder_seen": bool((context or {}).get("candidate_ladder")),
        # The ladder's own as-of date, so a decision can be read back
        # against the tape it was actually made on.
        "candidate_ladder_as_of": ((context or {}).get("candidate_ladder") or {}).get("as_of"),
        "candidate_ladder_stale": bool(
            ((context or {}).get("candidate_ladder") or {}).get("staleness_warning")
        ),
    }
    from trading.agents.positioning import shadow_positioning
    from trading.reporting.pm_shadow import _shadow_plan

    # Research arms only — and by this point the simulated book has already
    # been rebalanced and saved (2026-11-10 review). Unguarded, any surprise
    # in an observation or a ladder row raised straight out of the run: the
    # book had moved, no decision was written, and the runner recorded a
    # refusal. A shadow experiment must never be able to cost the decision
    # it is shadowing.
    try:
        result["positioning_shadow"] = shadow_positioning(
            weights, (payload.get("today_context") or {}).get("positioning") or {}
        )
    except Exception as exc:
        logger.bind(component="agent_pm").warning(
            f"positioning shadow unavailable: {type(exc).__name__}: {exc}"
        )
        result["positioning_shadow"] = {}
    try:
        result["shadow_plan"] = _shadow_plan(payload, result, COST_BPS)
    except Exception as exc:
        logger.bind(component="agent_pm").warning(
            f"shadow plan unavailable: {type(exc).__name__}: {exc}"
        )
        result["shadow_plan"] = {
            "status": "unavailable",
            "reason": f"shadow plan failed: {type(exc).__name__}",
        }
    result["audit_sha256"] = _archive_decision(Path(state_dir), result)
    _save(pm_dir, "last_run.json", result)
    mem.journal(
        "agent_pm",
        {
            k: result[k]
            for k in (
                "equity",
                "audit_id",
                "audit_sha256",
                "requires_operator_review",
                "weights",
                "rationale",
                "model_rationale",
                "rationale_source",
                "execution_summary",
                "candidate_review_plan",
                "reasoning_review",
                "allocation_facts",
                "evidence_freshness",
                "hard_clamp_adjustments",
                "opened_off_ladder",
                "off_ladder_exception_ids",
                "off_ladder_pending_approval",
                "off_ladder_invalid_exception",
                "conviction",
            )
        },
        actor="pm",
    )
    # Grade only already-observed forward prices. The grader never fetches
    # data, submits orders, or backfills invented historical PM decisions.
    try:
        from trading.core.config import settings
        from trading.reporting.pm_shadow import _grade_saved_shadows

        report = _grade_saved_shadows(Path(state_dir), Path(settings.data_dir), UtcClock().now())
        _save(pm_dir, "shadow_status.json", report)
    except Exception as exc:
        logger.bind(component="agent_pm").warning(f"shadow grading failed: {type(exc).__name__}")
        _save(
            pm_dir,
            "shadow_status.json",
            {
                "status": "failed",
                "checked_at": UtcClock().now().isoformat(),
                "reason": type(exc).__name__,
            },
        )
    return result


def _money(v: float) -> str:
    """Compact USD for a phone screen: $81.6k, $1.07M, $437k."""
    a = abs(v)
    if a >= 1_000_000:
        return f"${v / 1_000_000:,.2f}M"
    if a >= 1_000:
        return f"${v / 1_000:,.1f}k"
    return f"${v:,.0f}"


def _marks_age_note(book: dict[str, Any]) -> str:
    """'· marks 3d old' when the stored closes are stale, else ''.

    A weight computed from week-old closes is not wrong so much as
    unlabelled — say how old it is rather than quietly implying live."""
    ts = book.get("marks_ts")
    if not ts:
        return ""
    try:
        age = datetime.now(tz=timezone.utc) - datetime.fromisoformat(str(ts))
    except ValueError:
        return ""
    days = age.days
    if days >= 1:
        return f" · marks {days}d old"
    if age.total_seconds() >= 6 * 3600:
        return f" · marks {int(age.total_seconds() // 3600)}h old"
    return ""


def format_holdings(book: dict[str, Any]) -> list[str]:
    """Holding lines carrying their own units.

    A bare ``GLD: 285.839`` is unreadable — a 2026-07-29 transcript shows
    it posted ninety seconds before ``GLD 10%``, the same ticker in a
    different unit with neither one labelled. Share counts, dollar value
    and weight together remove the ambiguity; without marks we still say
    ``sh`` so the number is at least self-describing.
    """
    holdings: dict[str, float] = book.get("holdings", {}) or {}
    if not holdings:
        return ["  _all cash_"]
    marks: dict[str, float] = book.get("marks", {}) or {}
    cash = float(book.get("cash", 0.0))
    values = {s: q * marks[s] for s, q in holdings.items() if s in marks}
    equity = cash + sum(values.values())
    lines = []
    for sym, qty in sorted(holdings.items(), key=lambda kv: -values.get(kv[0], 0.0)):
        if sym in values and equity > 0:
            lines.append(
                f"  `{sym:<5}` {qty:,.1f} sh · {_money(values[sym])} · {values[sym] / equity:.1%}"
            )
        else:
            lines.append(f"  `{sym:<5}` {qty:,.1f} sh · _unmarked_")
    if equity > 0:
        lines.append(f"  `cash ` {_money(cash)} · {cash / equity:.1%}")
    else:
        lines.append(f"  `cash ` {_money(cash)}")
    return lines


def format_target_book(weights: dict[str, float]) -> list[str]:
    """The PM's decision, in the only unit that is actually its own.

    This replaced a share-count-and-dollars table on 2026-08-19. That
    table described a $1.08m paper portfolio seeded from
    ``AGENT_PM_START_EQUITY`` while the real account held CHF 84k — so
    "285.5 sh · $54.2k" was a position size for a book that does not
    exist, printed next to real ones. The sim book is still how the PM
    tracks and scores itself; it is no longer displayed as a portfolio.

    A weight is the PM's actual output. Everything downstream — the
    sleeve, the dollar cap, FX, the risk caps — is applied to it by the
    cycle, and only the cycle can say what it becomes in francs.
    """
    if not weights:
        return ["  _all cash_"]
    lines = [
        f"  `{sym:<5}` {weight:>5.1%}"
        for sym, weight in sorted(weights.items(), key=lambda kv: -kv[1])
    ]
    cash = max(0.0, 1.0 - fsum(weights.values()))
    lines.append(f"  `cash ` {cash:>5.1%}")
    return lines


def format_account_translation(
    weights: dict[str, float],
    *,
    equity: float,
    currency: str,
    sleeve_pct: float,
    desk: bool = False,
) -> list[str]:
    """What the PM's weights are worth in the operator's real account.

    ``desk=True`` means ``equity`` is already the desk (pinned holdings
    removed), which is what the cycle sizes against. Before 2026-09-27 the
    card used whole-account equity, so it promised ~CHF 34k deployed while
    the cycle, sizing on the CHF 54k desk, built ~CHF 19k.

    Deliberately an UPPER bound, and labelled as one. The cycle also
    applies ``PM_SLEEVE_CAPITAL_USD``, the per-position cap, gross and
    sector limits, holds, exclusions and FX — every one of which can only
    reduce a line. Printing a figure here that the cycle then contradicts
    would just be the old lie in a new currency, so this says what it is
    and points at the authority.

    Returns an empty list when the sleeve is off or the account is
    unknown; a translation nobody can compute must not be invented.
    """
    if sleeve_pct <= 0 or equity <= 0 or not weights:
        return []
    ccy = (currency or "USD").upper()
    gross = fsum(weights.values())
    basis = (
        f"{ccy} {equity:,.0f} desk equity, pinned holdings excluded, before caps"
        if desk
        else f"{ccy} {equity:,.0f}, before caps and holds"
    )
    lines = [
        f"*In your account — sizing illustration, not holdings* (~{sleeve_pct:.0%} sleeve of {basis}):",
        f"  deployed ≈ {ccy} {equity * sleeve_pct * gross:,.0f}",
    ]
    top = sorted(weights.items(), key=lambda kv: -kv[1])[:3]
    if top:
        lines.append(
            "  "
            + " · ".join(
                f"`{sym}` ≈{ccy} {equity * sleeve_pct * weight:,.0f}" for sym, weight in top
            )
        )
    return lines


_SOURCE_LABEL = {
    "watchlist": "your watchlist",
    "agents": "named by the agents",
    "solid": "solid winners",
    "fallen": "after a hard fall",
    "momentum": "big demand, near the high",
    "momentum_slow": "momentum",
    "momentum_fast_rel": "fast rel-strength",
    "pullback_support": "pullback to support",
    "sector_rotation": "sector rotation",
    "defensive_lowvol": "defensive",
}


def _format_idea_sources(result: dict[str, Any]) -> list[str]:
    """Which screens the reviewed names and the chosen book came from.

    Without this line a book drawn only from momentum looks identical to
    one that weighed every screen and still chose momentum.
    """
    plan = result.get("candidate_review_plan") or {}
    by_source = plan.get("review_by_source") if isinstance(plan, dict) else None
    if not isinstance(by_source, dict) or not by_source:
        # A missing board must be loud: its absence looks exactly like a
        # momentum-only book the PM chose (2026-12-10, 252-bar frame).
        why = plan.get("idea_board_unavailable") if isinstance(plan, dict) else None
        if why:
            return [f"⚠️ _idea board missing ({why}) — momentum ladder only this run_"]
        return []
    weights = result.get("weights") or {}
    reviewed = " · ".join(f"{_SOURCE_LABEL.get(k, k)} {len(v)}" for k, v in by_source.items() if v)
    picked = []
    for k, syms in by_source.items():
        chosen = [s for s in syms if s in weights]
        if chosen:
            picked.append(f"{_SOURCE_LABEL.get(k, k)}: {', '.join(chosen)}")
    state = plan.get("market_state") or "?"
    out = [f"🔎 Ideas reviewed ({state}): {reviewed}"]
    out.append("   picked from " + ("; ".join(picked) if picked else "none of the screens"))
    for w in plan.get("board_warnings") or []:
        out.append(f"   ⚠️ _{w}_")
    deprior = plan.get("mechanical_deprioritized") or []
    if deprior:
        out.append(f"   momentum picks not mandatory this cycle: {', '.join(deprior)}")
    return out


def format_pm_digest(
    result: dict[str, Any],
    book: dict[str, Any] | None = None,
    *,
    account: dict[str, Any] | None = None,
) -> str:
    """One message per rebalance — what changed, the target, why.

    Previously the runner sent this *and* a separate book dump for the
    same event, ninety seconds apart, the first carrying the *previous*
    cycle's rationale. One event, one message, led by the delta.

    ``account`` (``equity``/``currency``/``sleeve_pct``) turns the target
    into an approximate figure in the operator's own money. Without it
    the card shows weights alone, which is still true — it just says
    less.
    """
    if not result.get("ok"):
        return f"🤖 Agent PM did not trade: {result.get('reason', 'unknown')}"

    # The header no longer quotes a paper equity. The PM's sim book was
    # seeded at $1m and the account holds CHF 84k; printing the former
    # next to the latter made every figure on the card unreadable, and
    # none of them were sizes anyone could act on. What the PM decides
    # is a set of weights — so that is what this shows.
    from trading.agents.pm_audit import reasoning_review_blocks

    state = (
        "proposed targets — not executed; risk checks and your order approval still apply"
        if not result.get("requires_operator_review")
        else "research proposal — BLOCKED pending reasoning review"
        if reasoning_review_blocks()
        else "proposed targets — reasoning review INCOMPLETE; flagged on the approval card"
    )
    lines = [
        f"🧠 *Agent PM — target allocation* ({state})",
        "Changes below describe the PM simulation, not transactions in your broker account.",
    ]

    opened, closed = result.get("opened") or [], result.get("closed") or []
    if opened or closed:
        change = []
        if closed:
            change.append("exited " + ", ".join(f"`{s}`" for s in closed))
        if opened:
            change.append("opened " + ", ".join(f"`{s}`" for s in opened))
        lines.append("*Changed:* simulation " + " · ".join(change))
    elif result.get("turnover"):
        lines.append("*Changed:* weights only, no names added or dropped")
    else:
        lines.append("*Changed:* nothing")

    # Say it when the book has stopped evolving. Weight churn reads as
    # activity in this digest; an unchanged name set does not, and that is
    # precisely the failure mode that went a month unnoticed.
    # In conviction style the same names for months is the plan, not a fault.
    stale = int(result.get("cycles_since_name_change") or 0)
    conviction = result.get("conviction")
    if stale >= STALE_BOOK_CYCLES and not conviction:
        lines.append(f"⚠️ *same names for {stale} cycles* — book is not evolving")
    if result.get("candidate_ladder_seen") is False:
        lines.append("⚠️ _no candidate ladder this cycle — the PM had no new-name feed_")
    elif result.get("candidate_ladder_stale"):
        lines.append(f"⚠️ _ladder ranks stale bars (as of {result.get('candidate_ladder_as_of')})_")
    if result.get("opened_off_ladder"):
        lines.append(
            "⚠️ _opened off-ladder: "
            + ", ".join(f"`{s}`" for s in result["opened_off_ladder"])
            + " — shadow proposal; operator approval is required before the PM bridge may trade it_"
        )
    if result.get("off_ladder_invalid_exception"):
        lines.append(
            "⚠️ _off-ladder paperwork incomplete: "
            + ", ".join(f"`{s}`" for s in result["off_ladder_invalid_exception"])
            + " — retained in PM research only. Use `/pm run` for a fresh decision with complete evidence._"
        )
    if result.get("off_ladder_pending_approval"):
        lines.append(
            "🧪 *Approval required:* "
            + ", ".join(f"`{s}`" for s in result["off_ladder_pending_approval"])
            + " — review the evidence and risk budget with `/exceptions`."
        )
    if result.get("stale_marks"):
        lines.append(f"_(marked from stored closes: {', '.join(result['stale_marks'])})_")
    lines.extend(_format_idea_sources(result))

    if conviction:
        from trading.agents.conviction_pm import format_lines

        lines.extend(format_lines(conviction, result.get("weights") or {}))

    lines.append("")
    lines.append("*Target weights:*")
    lines.extend(format_target_book(result.get("weights") or {}))
    if account:
        translation = format_account_translation(
            result.get("weights") or {},
            equity=float(account.get("equity") or 0.0),
            currency=str(account.get("currency") or "USD"),
            sleeve_pct=float(account.get("sleeve_pct") or 0.0),
            desk=bool(account.get("desk")),
        )
        if translation:
            lines.append("")
            lines.extend(translation)

    lines.append("")
    if result.get("rationale_source") == "executed_target_facts":
        # The LLM's raw narrative is retained in ``model_rationale`` for an
        # audit, but this is the public execution message.  Facts win when
        # a hard constraint or rejection changed the model's proposal.
        lines.append(f"*Why (executed facts):* {clip(result.get('rationale', ''), 700)}")
    else:
        lines.append(f"*Why:* {clip(result.get('rationale', ''), 700)}")
    lines.append(f"_Watching: {clip(result.get('watch', ''), 300)}_")
    lines.extend(_format_reasoning_details(result))
    if result.get("dropped"):
        lines.append(f"_(excluded from executable target: {', '.join(result['dropped'])})_")
    # Turnover as a FRACTION of the book, not in the sim's dollars. The
    # dollar figure was the same fiction as the share counts, and it is
    # the ratio that says whether this was a nudge or a reshuffle.
    equity = float(result.get("equity") or 0.0)
    turnover = float(result.get("turnover") or 0.0)
    if equity > 0:
        lines.append(f"_turnover {turnover / equity:.0%} of the book_")
    lines.append(
        "_Weights only — the exact CHF sizes come from `/cycle`, which applies the sleeve, "
        "the dollar cap, FX, risk limits and your holds. While halted it produces a "
        "non-executable review._"
    )
    return "\n".join(lines)
