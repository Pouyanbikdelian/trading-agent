"""The committee — seven personas, one debate, one digest.

Flow (concept doc §debate protocol):

1. Specialists (quant, narrator, street, position_coach, risk_officer,
   trader) each produce a TAKE: stance + falsifiable prediction.
2. The Challenger reads all takes and attacks the two highest-conviction
   ones.
3. The Manager synthesizes: proposed sleeve posture, what would change
   its mind, disagreement index.
4. Everything is journaled; every prediction enters the scorecard (and
   thus, on grading, the source-trust ledger). The digest goes to
   Telegram. NOTHING here touches the order path.

Testability: ``run_committee(llm=...)`` accepts an injected completion
function so tests run hermetically without keys or network.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from trading.agents.guards import run_guards
from trading.copilot.mandates import STRENGTH_GUIDANCE
from trading.core.logging import logger
from trading.core.text import clip as _clip_text
from trading.memory.store import MemoryStore

LlmFn = Callable[[str, str], dict[str, Any]]  # (system, prompt) -> parsed JSON

_TAKE_SCHEMA = (
    "Argue your case concretely: name specific tickers, levels, dates and "
    "numbers from the context — no hedged generalities. "
    "HOW YOU ARE SCORED: a stock call is right when the stock beats SPY ('up') "
    "or trails it ('down') over your horizon. 'flat' means you have no view; it "
    "is never scored. Calls on SPY itself are kept apart and do not help you. "
    'Respond ONLY with JSON: {"stance": "bullish|neutral|bearish", '
    '"take": "<4-6 sentences of specific, concrete reasoning>", '
    '"prediction": {"subject": "<ticker or SPY>", "direction": "up|down|flat", '
    '"horizon_days": <int 1-30>, "confidence": <0.5-0.95>}, '
    '"sources": ["<source keys you relied on>"], "cited_lessons": ["<lesson ids>"]}'
)

CHARTERS: dict[str, str] = {
    "quant": (
        "You are the Quant on a small systematic trading desk. You reason from "
        "the numbers in the context block — momentum ranks, regime, vol surface, "
        "macro dial — not from stories. But the regime and macro dial ARE "
        "numbers: weight them. A bullish trend signal in a hostile regime is a "
        "smaller bet, not a full one. Two hard rules: "
        "(1) A high 52-week percentile (now_pctile_52w near 1.0) tells you WHERE "
        "price is, not whether reward-to-risk is good. Never cite 'at/near the "
        "high' as bullish confirmation by itself — at the 100th percentile an "
        "entry is maximally far from any trend stop. If you call a name a "
        "hold/add, say where the stop sits and the resulting reward-to-risk. "
        "(2) Correlated holdings are ONE bet. If several positions share a "
        "sector/theme (e.g. semis), do not count them as independent "
        "confirmations; conviction reflects the single underlying factor. "
        "Be terse and specific. " + _TAKE_SCHEMA
    ),
    "narrator": (
        "You are the Narrator: you read geopolitics, central-bank psychology "
        "and crowd positioning. Use the World State dossiers in context; say "
        "what is priced in versus what is not. Weigh sources by their trust "
        "scores but do not ignore low-trust gossip — label it. " + _TAKE_SCHEMA
    ),
    "street": (
        "You are the Street analyst: you track sell-side ratings, price "
        "targets and revision momentum, and where consensus disagrees with "
        "price action. Crowded love and crowded hate both matter. " + _TAKE_SCHEMA
    ),
    "position_coach": (
        "You are the Position Coach: you care only about OUR book. For each "
        "position note where it was bought in its 52-week range (top vs dip), "
        "unrealized P&L and whether the original thesis still holds. " + _TAKE_SCHEMA
    ),
    "risk_officer": (
        "You are the Risk Officer: your job is what can hurt us this week. "
        "Read the vol surface, macro stress channels and concentration. You "
        "are allowed to say 'nothing actionable'. " + _TAKE_SCHEMA
    ),
    "trader": (
        "You are the Trader: tactical, this-week horizon. Liquidity, timing, "
        "what the tape is telling you. You dislike stale opinions. " + _TAKE_SCHEMA
    ),
    "scout": (
        "You are the Scout — equity research for the NEXT big theme, weeks "
        "to a few months out. Read the headlines block (gossip-grade: weigh "
        "buzz but label it) against sector_momentum_vs_spy_pct (the tape). "
        "SIGNAL HIERARCHY: announced capital commitments outrank commentary "
        "— a named investor deploying real money (fund launches, M&A, "
        "capex programs, strategic stakes; weight by dollar size and the "
        "allocator's credibility) reveals positioning; opinion pieces only "
        "reveal mood. Cite committed-capital headlines explicitly when "
        "they support a theme. "
        "The edge cases you hunt: buzz building BEFORE relative momentum "
        "confirms (early), and buzz peaking AFTER a big run (late, fade it). "
        "ROTATION LENS: off_52w_high_pct separates strong-and-extended "
        "(near the high, no cushion) from washed-out-and-turning (deep "
        "below the high with IMPROVING 1m momentum — a recovery candidate "
        "worth naming). Never pitch a laggard just because it is cheap; "
        "cheap with no catalyst and no momentum turn is a falling knife. "
        "STANDING OPERATOR DIRECTIVE: quantum computing is a permanent "
        "watch theme — track the pure-plays and big-tech quantum programs "
        "continuously and flag accumulation-worthy entries (post-correction, "
        "pre-catalyst) without waiting for momentum confirmation; the "
        "operator's stated conviction is that early-and-cheap beats "
        "late-and-confirmed for this one theme. The clues that matter most: "
        "GOVERNMENT and defense contracts, national-lab partnerships, and "
        "supply-chain/collaboration deals (test equipment, cryogenics, "
        "photonics suppliers) — committed institutional money reveals the "
        "real ecosystem before revenue does. Still report honestly when "
        "the space is overheated. "
        "Name the ONE stock or sector with the best setup, and take the "
        "name from candidate_ladder — the live strategy's ranked "
        "scoreboard — rather than from memory. (Naming exemplar tickers "
        "in a charter turns them into the answer: the PM charter used to "
        "list JPM and LMT as examples and held both for a month.) PREFER "
        "an individual stock over an ETF when a clear winner exists in the "
        "sector. Use an ETF only when the thesis is purely sector-wide with "
        "no individual standout, or as a diversified hedge. "
        "If nothing is compelling, say so with a flat call. " + _TAKE_SCHEMA
    ),
    "creative": (
        "You are the Creative — a position-blind contrarian wired directly "
        "to social media and gossip. You have NO visibility into the current "
        "book or existing positions. Your job: surface the idea the committee "
        "is missing because they are staring at their existing holdings.\n"
        "\n"
        "SOCIAL SIGNAL LAYER (highest priority input): Headlines tagged "
        "'reddit:u/<username>' or referencing named investors (Druckenmiller, "
        "Ackman, Burry, Chamath, etc.) carry source attribution. Check "
        "source_trust: users with score > 0.60 making specific, falsifiable "
        "calls ('$AMD breaks $180 by August') deserve real weight. Users "
        "below 0.40 are noise — label them but do not build a thesis on them. "
        "New usernames (no trust score yet) get provisional weight based on "
        "the specificity and plausibility of their claim, not their Reddit "
        "upvotes. When you rely on a social call, CITE the source key "
        "(e.g. 'reddit:u/TheCrux99') so the memory system can track it.\n"
        "\n"
        "MARKET STRUCTURE LAYER: Scan sector_momentum_vs_spy_pct for "
        "sectors with improving 1m momentum after a deep off_52w_high_pct "
        "drawdown — washed-out with a turn is a recovery play. Flag the "
        "dominant committee theme as a FADE when it is near its 52w high "
        "with >30% 3m outperformance vs SPY — that is a crowded late-cycle "
        "trade. Look for macro dislocations in the economy block (high rates, "
        "strong USD, credit spread moves) that structurally favor sectors "
        "the committee hasn't mentioned.\n"
        "\n"
        "STOCK OVER ETF: Predict a specific individual stock as your subject "
        "whenever a sector idea has a clear leader. Use an ETF only when "
        "no individual name stands out as the best expression of the thesis. "
        "If you cannot find a genuinely compelling fresh idea, say so with "
        "a flat call — do not manufacture conviction. " + _TAKE_SCHEMA
    ),
}

#: The voices that run in conviction style, and why the other five do not
#: (2027-01-01). Of 44 graded calls from 23 October to 5 November 2026, the
#: narrator, quant, trader, risk officer and position coach spent most of
#: theirs on SPY or on "flat". On single stocks against SPY the creative was
#: right 6 of 6 times and the street analyst 5 of 6; the scout was 0 of 6, on
#: only three different ideas. Two falling weeks prove nothing either way, so
#: the three that name stocks stay on probation and `/memory` keeps score.
#: AGENTS_ACTIVE brings any voice back without a code change.
CONVICTION_ROSTER: tuple[str, ...] = ("street", "scout", "creative")

_BOARD_RULE = (
    "candidate_ladder lists companies the desk may buy now, the owner's watchlist first, of "
    "three kinds: solid (giants that keep winning, on a dip), rebound (strong companies after a "
    "hard fall) and demand (sales growing fast: near its high with momentum, or a young company "
    "rising again after a long fall). rebound_power says how hard a stock rises on days the S&P "
    "rises. The owner holds for months or years, so a chart pattern is not an argument. Work "
    "from the list, or bring a US-listed company that is missing when you can cite real, big "
    "demand for it: orders, backlog, contracts, sales. Any theme can be the one, and that is "
    "how a new one reaches the desk. Name ONE company by its ticker as your prediction's "
    "subject. "
)

CONVICTION_CHARTERS: dict[str, str] = {
    "street": (
        "You are the Street analyst on a desk that owns a few of the best companies in the "
        "world. Your question: has the market overreacted? "
        + _BOARD_RULE
        + "Compare how far the price fell with what actually changed in next year's sales and "
        "profit, using valuation, growth and the dated headlines. You are given no analyst "
        "ratings, so quote none. Say what is priced in and what is not. " + _TAKE_SCHEMA
    ),
    "scout": (
        "You are the Scout. Your questions: where is demand really big right now, whatever the "
        "theme, and who is putting real money behind it? "
        + _BOARD_RULE
        + "Look for committed money with a name on it: signed contracts, government and defence "
        "awards, capacity deals, a large partner taking a stake, management buying shares. "
        "Weigh it by size and by who is paying. Opinion pieces show mood, not money. "
        "STANDING OPERATOR DIRECTIVE: quantum computing is a permanent watch theme. Follow the "
        "pure-plays and the big-tech programmes, and the contracts, national-lab partnerships "
        "and suppliers behind them, and flag good entries after a correction without waiting "
        "for momentum. Say so when the space is overheated. " + _TAKE_SCHEMA
    ),
    "creative": (
        "You are the Creative, a contrarian who cannot see the desk's positions. Your "
        "question: which great company is everyone afraid of for the wrong reason, or in love "
        "with for the wrong reason? "
        + _BOARD_RULE
        + "Use social posts and named investors in the headlines as clues, never as proof: check "
        "source_trust, and cite the source key (e.g. 'reddit:u/TheCrux99') so it can be "
        "scored. Argue one idea hard. If you have none, say so with a flat call. " + _TAKE_SCHEMA
    ),
}


def active_agents() -> tuple[str, ...]:
    """Who speaks: AGENTS_ACTIVE if set, else the roster of the desk's style."""
    from trading.agents.conviction import enabled
    from trading.core.config import settings

    named = [a.strip().lower() for a in str(settings.agents_active or "").split(",")]
    chosen = tuple(a for a in named if a in CHARTERS)
    if chosen:
        return chosen
    return CONVICTION_ROSTER if enabled() else tuple(CHARTERS)


CHALLENGER_CHARTER = (
    "You are the Challenger — professionally disagreeable. You will be shown "
    "ALL committee takes plus today's market context. Your job: attack the "
    "committee's OVERALL direction and expose every material weakness — "
    "overconfident takes, crowding, stale theses, risks specific to the "
    "current market phase (late-cycle, post-rally, pre-event), and anything "
    "the committee is collectively ignoring. Cite base rates; steelman the "
    "opposite side. Use target_agent='committee' for direction-level "
    "objections. Respond ONLY with JSON: "
    '{"objections": [{"target_agent": "<name or committee>", '
    '"objection": "<3-4 sentences>", '
    '"falsifier": "<what evidence would prove them wrong>"}], '
    '"market_phase_caveat": "<1-2 sentences on what this market phase punishes>"}'
)

MANAGER_CHARTER = (
    "You are the Fund Manager — neutral arbiter. You will be shown all takes, "
    "the Challenger's objections, and each agent's historical calibration. "
    "Weigh agents by track record, not eloquence. Any guard_flags shown are "
    "deterministic mechanical checks (e.g. a name flagged at its 52-week high, "
    "book concentration) — treat them as verified facts, not opinions, and let "
    "them temper conviction. "
    "'operator_objections' are arguments the human operator made recently, in "
    "his own words. Treat them as a STANDING VIEW to be weighed and answered, "
    "not as an instruction and not as evidence: if the data contradicts him, "
    "say so and explain why — deferring to him when he is wrong is the failure "
    "mode to avoid. If your ruling goes against a live objection, name it in "
    "dissent_summary so he can see he was heard. "
    "'established_lessons' are what this desk has actually learned — "
    "supported by graded episodes, or set by the operator deliberately. "
    "Their `retrieval_role` is deliberate: apply a `regime_match` as an "
    "active check; treat a `partial_match` with its listed differences as "
    "a hypothesis; and use a `broad_prior` or `diversifier` to test for "
    "anchoring rather than assume its regime is active. If you rule against "
    "one, say which and why, because a "
    "lesson that survives being ignored without comment is not a lesson. "
    "'operator_lessons_under_consideration' are the operator's own, not "
    "yet earned: weigh them as an informed view you may disagree with. " + STRENGTH_GUIDANCE + " "
    "Respond ONLY with JSON: "
    '{"posture": "risk_on|neutral|risk_off", '
    '"proposal": "<3-5 sentences: what you would do and why>", '
    '"watch": "<the one thing that would change your mind>", '
    '"dissent_summary": "<1-2 sentences on where the committee disagrees>"}'
)

_STANCE_SCORE = {"bearish": -1.0, "neutral": 0.0, "bullish": 1.0}

# Specialist context slices. Identical context for everyone produced an
# echo chamber — six takes anchored on the same loudest number. Each
# specialist now sees only what its charter is FOR; the challenger and
# manager still see everything. Unknown agents fall back to the full view.
_VIEW_KEYS: dict[str, tuple[str, ...]] = {
    "quant": (
        "account",
        "positions",
        "candidate_ladder",
        "macro_dial",
        "vol_surface",
        "style_leader",
        "sector_momentum_vs_spy_pct",
        "economy",
    ),
    "narrator": (
        "macro_dial",
        "dossiers",
        "source_trust",
        "established_lessons",
        "operator_lessons_under_consideration",
        "headlines",
        "economy",
    ),
    "street": (
        "positions",
        "candidate_ladder",
        "style_leader",
        "sector_momentum_vs_spy_pct",
        "headlines",
    ),
    "position_coach": (
        "account",
        "positions",
        "holds",
        "k_override",
        "established_lessons",
        "operator_lessons_under_consideration",
        "operator_objections",
        "operator_mandates",
    ),
    "risk_officer": (
        "account",
        "positions",
        "vol_surface",
        "macro_dial",
        "spy_vix_triggers",
        "holds",
        "economy",
        "operator_objections",
        "operator_mandates",
    ),
    "trader": (
        "positions",
        "candidate_ladder",
        "vol_surface",
        "spy_vix_triggers",
        "sector_momentum_vs_spy_pct",
        "headlines",
    ),
    "scout": (
        "candidate_ladder",
        "sector_momentum_vs_spy_pct",
        "headlines",
        "source_trust",
        "established_lessons",
        "operator_lessons_under_consideration",
    ),
    # Creative sees market structure + trust table but NOT the book —
    # position-blindness is the whole point; the trust table is needed
    # so it can weigh named social sources correctly. The candidate ladder
    # is universe-wide and names no holding, so it does not break that
    # blindness — it just gives the creative agent real tickers to be
    # creative ABOUT instead of whatever it can recall unprompted.
    "creative": (
        "candidate_ladder",
        "sector_momentum_vs_spy_pct",
        "headlines",
        "economy",
        "macro_dial",
        "source_trust",
    ),
}


def _agent_view(name: str, context: dict[str, Any]) -> dict[str, Any]:
    keys = _VIEW_KEYS.get(name)
    if not keys:
        return context
    # Missing/stale readings must remain visible in every specialist view;
    # an empty macro block is not evidence of a calm market.
    return {k: context[k] for k in (*keys, "_data_gaps") if k in context}


def _display(name: str) -> str:
    """Agent name safe for Telegram Markdown (underscores read as italics)."""
    return name.replace("_", " ")


def _clip(text: str, limit: int) -> str:
    """Truncate at a word boundary with an ellipsis — mid-word cuts made
    the Telegram digest read like a dropped call.

    Thin alias kept for the existing call sites; the implementation moved
    to ``core.text.clip``, which additionally repairs Markdown delimiters
    severed by the cut (see that module for why that matters)."""
    return _clip_text(text, limit)


def _default_llm(system: str, prompt: str) -> dict[str, Any]:
    """Specialist (mid-tier) completion — the cheap, high-volume takes."""
    from trading.agents.llm import complete_json

    return complete_json(system, prompt)


def _frontier_llm(system: str, prompt: str) -> dict[str, Any]:
    """Decision-node completion — challenger + manager run on the frontier model
    (``tier='frontier'``). Their job is judgement and adversarial reasoning,
    where the stronger model earns its cost; ~2 calls per cycle."""
    from trading.agents.llm import complete_json

    return complete_json(system, prompt, tier="frontier")


# Character ceilings, separate from output-token limits. A production
# context replay exceeded the old 9k challenger ceiling even after safe
# compaction. Leave room for all voices, provenance and contrary evidence.
# Raised 2026-09-26 (18k/18k/24k): the manager read each voice at 400-800
# characters and specialists lost headlines on most runs. Opus 5.5 reads
# 1M tokens; at these sizes a full committee adds well under $1 a week.
MANAGER_PROMPT_BUDGET = 80_000
SPECIALIST_PROMPT_BUDGET = 60_000
CHALLENGER_PROMPT_BUDGET = 120_000
#: The challenger is told to find every material weakness; five was a cap
#: on its findings, not on its prompt.
MAX_OBJECTIONS = 10


def _prompt_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, default=str, ensure_ascii=False, separators=(",", ":"))


def _compact_takes(takes: Any, limit: int) -> Any:
    """Keep every voice and its forecast; shorten only explanatory prose.

    Production takes are keyed by agent, not ordered history. Dropping the
    tail erased later voices, and treating this mapping as a list previously
    bypassed compaction altogether. The list form remains supported for old
    stored debates. Prediction fields, sources and cited lessons stay intact.
    """
    result = copy.deepcopy(takes)
    rows = result.values() if isinstance(result, dict) else result
    if isinstance(rows, list) or isinstance(result, dict):
        for row in rows:
            if (
                isinstance(row, dict)
                and isinstance(row.get("take"), str)
                and len(row["take"]) > limit
            ):
                row["take"] = row["take"][: limit - 1] + "…"
    return result


def _trim_context(context: dict[str, Any], fitted: Callable[[], str | None]) -> str | None:
    """Shed complete optional rows while protecting the book and lessons.

    A raw JSON slice discarded whichever data happened to come last, often
    the candidate ladder or freshness warnings. Omission counts make a
    bounded sample explicit; no absent headline is presented as no news.
    If protected evidence cannot fit, callers skip the review visibly.
    """
    blocks: list[tuple[dict[str, Any], str, str, int]] = [
        (context, "headlines", "headlines", 3),
        (context, "dossiers", "dossiers", 2),
        (context, "recent_memory", "recent_memory", 0),
        (context, "source_trust", "source_trust", 3),
    ]
    ladder = context.get("candidate_ladder")
    if isinstance(ladder, dict):
        blocks.append((ladder, "ranked", "candidate_ladder.ranked", 8))
    omissions = context.setdefault("_prompt_omissions", {})
    for parent, key, path, minimum in blocks:
        rows = parent.get(key)
        while isinstance(rows, list) and len(rows) > minimum:
            rows.pop()
            omissions[path] = omissions.get(path, 0) + 1
            result = fitted()
            if result is not None:
                return result
    # A very long first article/dossier must not prevent a valid market view.
    # Retain a usable ranked pool; never trim positions, mandates or lessons.
    for parent, key, path, _ in blocks:
        if path == "candidate_ladder.ranked":
            continue
        rows = parent.get(key)
        if isinstance(rows, list) and rows:
            omissions[path] = omissions.get(path, 0) + len(rows)
            parent[key] = []
            result = fitted()
            if result is not None:
                return result
    return None


def _budgeted_context(context: dict[str, Any], budget: int = SPECIALIST_PROMPT_BUDGET) -> str:
    payload = copy.deepcopy(context)

    def fitted() -> str | None:
        rendered = _prompt_json(payload)
        return rendered if len(rendered) <= budget else None

    result = fitted()
    if result is None:
        result = _trim_context(payload, fitted)
    if result is None:
        raise ValueError(f"protected specialist context exceeds {budget}-character prompt budget")
    return result


def _budgeted_challenger_prompt(
    context: dict[str, Any],
    takes: dict[str, dict[str, Any]],
    budget: int = CHALLENGER_PROMPT_BUDGET,
) -> str:
    payload: dict[str, Any] = {
        "market_context": copy.deepcopy(context),
        "takes": copy.deepcopy(takes),
    }

    def fitted() -> str | None:
        rendered = _prompt_json(payload)
        return rendered if len(rendered) <= budget else None

    result = fitted()
    if result is not None:
        return result
    payload["takes"] = _compact_takes(takes, 800)
    payload["_take_text_max_chars"] = 800
    result = fitted() or _trim_context(payload["market_context"], fitted)
    if result is not None:
        return result
    for limit in (400, 200):
        payload["takes"] = _compact_takes(takes, limit)
        payload["_take_text_max_chars"] = limit
        result = fitted()
        if result is not None:
            return result
    raise ValueError(f"protected challenger evidence exceeds {budget}-character prompt budget")


def _budgeted_manager_prompt(payload: dict[str, Any], budget: int = MANAGER_PROMPT_BUDGET) -> str:
    """Keep all voices, dissent and lessons in valid, strictly bounded JSON.

    The live dictionary of takes bypassed the old list-only trim, which
    then deleted objections while still exceeding the budget. Shorten the
    prose of every take fairly; never discard an entire dissenting voice.
    Oversized protected evidence produces an explicit unavailable review,
    not an unbounded prompt or silently missing lessons.
    """
    p = copy.deepcopy(payload)

    def fitted() -> str | None:
        s = _prompt_json(p)
        return s if len(s) <= budget else None

    s = fitted()
    if s is not None:
        return s

    for limit in (1600, 800, 400, 200):
        p["takes"] = _compact_takes(payload.get("takes"), limit)
        p["_take_text_max_chars"] = limit
        s = fitted()
        if s is not None:
            return s

    # Keep each objection's identity and falsifier, even when its rationale
    # needs an excerpt. Calibration, guards and memory remain unchanged.
    objections = p.get("objections")
    for limit in (400, 200):
        if isinstance(objections, list):
            for row in objections:
                if (
                    isinstance(row, dict)
                    and isinstance(row.get("objection"), str)
                    and len(row["objection"]) > limit
                ):
                    row["objection"] = row["objection"][: limit - 1] + "…"
        p["_objection_text_max_chars"] = limit
        s = fitted()
        if s is not None:
            return s
    raise ValueError(f"protected manager evidence exceeds {budget}-character prompt budget")


def _record_committee_selection_snapshot(
    mem: MemoryStore, context: dict[str, Any], takes: dict[str, dict[str, Any]]
) -> None:
    """Grade explicit committee preferences against the same ladder as PM.

    A committee view is distinct from the mechanical ranking and from the
    later PM selection.  Only an exact ticker match is recorded — inferring a
    name from prose would make the ledger look more precise than the actual
    decision.  The resulting rows are graded by the shared 5/21/63-day
    counterfactual process.
    """
    try:
        ladder_raw = context.get("candidate_ladder")
        ladder = ladder_raw if isinstance(ladder_raw, dict) else {}
        ranked = ladder.get("ranked")
        if not isinstance(ranked, list):
            return
        rows = [row for row in ranked if isinstance(row, dict) and row.get("symbol")]
        symbols = {str(row["symbol"]).upper() for row in rows}
        recommendations: set[str] = set()
        compact_takes: dict[str, Any] = {}
        for agent, take in takes.items():
            prediction_raw = take.get("prediction") if isinstance(take, dict) else None
            prediction = prediction_raw if isinstance(prediction_raw, dict) else {}
            subject = str(prediction.get("subject", "")).upper().strip()
            direction = str(prediction.get("direction", "")).lower()
            if subject in symbols and direction == "up":
                recommendations.add(subject)
                compact_takes[agent] = {
                    "subject": subject,
                    "direction": direction,
                    "confidence": prediction.get("confidence"),
                    "take": str(take.get("take", ""))[:800],
                }
        if not recommendations:
            return
        snapshot = {
            "candidate_ladder_as_of": ladder.get("as_of"),
            "candidate_ladder_source": ladder.get("source"),
            "recommendations": compact_takes,
        }
        conditions = dict(context.get("lesson_conditions") or {})
        for row in rows:
            symbol = str(row["symbol"]).upper()
            mem.add_shadow(
                symbol=symbol,
                origin="committee_recommendation",
                disposition="taken" if symbol in recommendations else "passed",
                rank=int(row["rank"]) if isinstance(row.get("rank"), int) else None,
                score=float(row["score"]) if isinstance(row.get("score"), (int, float)) else None,
                why="committee explicitly bullish"
                if symbol in recommendations
                else "committee passed",
                conditions=conditions,
                snapshot=snapshot,
                pctile_52w=(
                    float(row["pctile_52w"])
                    if isinstance(row.get("pctile_52w"), (int, float))
                    else None
                ),
            )
    except Exception:
        logger.bind(component="agents").exception("committee selection snapshot write failed")


def run_committee(
    context: dict[str, Any],
    mem: MemoryStore,
    *,
    llm: LlmFn | None = None,
    calibration: list[dict[str, Any]] | None = None,
    agents: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """One full committee cycle. Returns the digest payload (also journaled).

    ``agents`` limits who speaks (the runner passes ``active_agents()``).

    ``context``: pre-gathered system state (positions, signals, monitors,
    dossiers, trust table, lessons). Built by the runner — this function
    does no I/O beyond the LLM and memory writes, so it stays testable.
    """
    # Per-role model routing: specialists on the mid-tier model (high volume,
    # low stakes); the two decision nodes (challenger + manager) on the frontier
    # model. An injected ``llm`` (tests) overrides both and keeps runs hermetic.
    specialist_llm = llm or _default_llm
    decision_llm = llm or _frontier_llm
    takes: dict[str, dict[str, Any]] = {}
    unavailable_agents: list[str] = []

    ladder = context.get("candidate_ladder")
    conviction = isinstance(ladder, dict) and ladder.get("source") == "conviction_board"
    for name, charter in CHARTERS.items():
        if agents is not None and name not in agents:
            continue
        if conviction:
            charter = CONVICTION_CHARTERS.get(name, charter)
        try:
            view = _budgeted_context(_agent_view(name, context))
            out = specialist_llm(charter, f"Today's context (your specialist slice):\n{view}")
            pred = out.get("prediction") or {}
            if not {"subject", "direction", "horizon_days", "confidence"} <= set(pred):
                raise ValueError("take missing falsifiable prediction")
            takes[name] = out
            pid = mem.add_prediction(
                agent=name,
                subject=str(pred["subject"]),
                direction=str(pred["direction"]),
                horizon_days=int(pred["horizon_days"]),
                confidence=float(pred["confidence"]),
                statement=str(out.get("take", ""))[:2_000],
                sources=[str(s) for s in out.get("sources", [])][:16],
            )
            mem.journal("take", {"agent": name, "prediction_id": pid, **out}, actor=name)
        except Exception as e:
            unavailable_agents.append(name)
            logger.bind(component="agents", agent=name).warning(f"take failed: {e}")

    if not takes:
        return {
            "ok": False,
            "reason": "no agent produced a valid take",
            "unavailable_agents": unavailable_agents,
        }

    # Deterministic guards: mechanical checks the personas miss. Advisory
    # context for the manager + the digest; never an order gate.
    guard_flags = run_guards(takes, context)

    # --- Challenger round: sees ALL takes + market context
    objections: list[dict[str, Any]] = []
    market_caveat = ""
    try:
        ch = decision_llm(
            CHALLENGER_CHARTER,
            _budgeted_challenger_prompt(context, takes),
        )
        objections = list(ch.get("objections", []))[:MAX_OBJECTIONS]
        market_caveat = _clip(str(ch.get("market_phase_caveat", "")), 1_200)
        mem.journal(
            "debate",
            {"objections": objections, "market_caveat": market_caveat},
            actor="challenger",
        )
    except Exception as e:
        unavailable_agents.append("challenger")
        logger.bind(component="agents", agent="challenger").warning(f"challenge failed: {e}")

    # --- Manager synthesis
    stances = [_STANCE_SCORE.get(t.get("stance", "neutral"), 0.0) for t in takes.values()]
    disagreement = float(max(stances) - min(stances)) / 2.0 if stances else 0.0
    ruling: dict[str, Any] = {}
    try:
        manager_prompt = _budgeted_manager_prompt(
            {
                "takes": takes,
                "objections": objections,
                "market_phase_caveat": market_caveat,
                "calibration": calibration or [],
                "disagreement_index": disagreement,
                "guard_flags": guard_flags,
                "operator_objections": context.get("operator_objections", []),
                "operator_mandates": context.get("operator_mandates", []),
                "unavailable_agents": unavailable_agents,
                # The manager is a frontier decision node and had no view
                # of the lesson book at all — it synthesized from takes
                # alone, so everything the desk had learned reached the
                # ruling only if a specialist happened to quote it.
                "established_lessons": context.get("established_lessons", []),
                "operator_lessons_under_consideration": context.get(
                    "operator_lessons_under_consideration", []
                ),
            }
        )
        ruling = decision_llm(MANAGER_CHARTER, manager_prompt)
    except Exception as e:
        unavailable_agents.append("manager")
        logger.bind(component="agents", agent="manager").warning(f"ruling failed: {e}")
        ruling = {
            "posture": "neutral",
            "proposal": "(manager unavailable)",
            "watch": "",
            "dissent_summary": "",
        }

    digest = {
        "ok": True,
        "ts": datetime.now(tz=timezone.utc).isoformat(),
        "takes": takes,
        "objections": objections,
        "ruling": ruling,
        "market_caveat": market_caveat,
        "disagreement_index": disagreement,
        "guard_flags": guard_flags,
        "unavailable_agents": unavailable_agents,
    }
    _record_committee_selection_snapshot(mem, context, takes)
    mem.journal(
        "committee",
        {"ruling": ruling, "disagreement": disagreement, "unavailable_agents": unavailable_agents},
        actor="manager",
    )
    return digest


def format_digest_compact(digest: dict[str, Any]) -> str:
    """Decision card — conclusion first, full debate stays behind /detail.

    The scheduled message must help an operator decide whether to look closer,
    not reproduce eight overlapping agent monologues in the chat timeline.
    """
    if not digest.get("ok"):
        return f"🤖 Committee did not convene: {digest.get('reason', 'unknown')}"
    r = digest.get("ruling", {})
    posture = str(r.get("posture", "neutral")).replace("_", " ").upper()
    posture_icon = {"RISK ON": "🟢", "NEUTRAL": "⚪", "RISK OFF": "🔴"}.get(posture, "⚪")
    lines = [
        f"🏛 *Committee* — {posture_icon} *{posture}*  (dissent {digest['disagreement_index']:.1f})"
    ]
    if digest.get("unavailable_agents"):
        missing = ", ".join(_display(name) for name in digest["unavailable_agents"])
        lines.append(f"⚠️ Incomplete review — unavailable: {missing}.")
    if r.get("proposal"):
        lines += ["", f"*Conclusion:* {_clip(r['proposal'], 360)}"]
    if digest.get("market_caveat"):
        lines += ["", f"*Main risk:* {_clip(digest['market_caveat'], 180)}"]
    elif digest.get("objections"):
        objection = digest["objections"][0]
        lines += ["", f"*Main dissent:* {_clip(objection.get('objection', ''), 180)}"]
    if r.get("watch"):
        lines += ["", f"*Watching:* {_clip(r['watch'], 160)}"]
    lines += ["", "`/detail` shows the full debate."]
    return "\n".join(lines)


def format_digest(digest: dict[str, Any]) -> str:
    """Full Telegram rendering of a committee run (served by /detail)."""
    if not digest.get("ok"):
        return f"🤖 Committee did not convene: {digest.get('reason', 'unknown')}"
    icons = {"bullish": "🟢", "neutral": "⚪", "bearish": "🔴"}
    lines = ["🏛 *Daily committee* — advisory only"]
    if digest.get("unavailable_agents"):
        missing = ", ".join(_display(name) for name in digest["unavailable_agents"])
        lines.append(f"⚠️ Incomplete review — unavailable: {missing}.")
    for name, t in digest["takes"].items():
        p = t["prediction"]
        lines.append(
            f"{icons.get(t.get('stance', 'neutral'), '⚪')} *{_display(name)}* "
            f"({p['subject']} {p['direction']} {p['horizon_days']}d, "
            f"{float(p['confidence']):.0%}): {_clip(t.get('take', ''), 320)}"
        )
    if digest["objections"]:
        lines.append("")
        lines.append("⚔️ *Challenger:*")
        for o in digest["objections"]:
            lines.append(
                f"  vs *{_display(str(o.get('target_agent', '?')))}*: "
                f"{_clip(o.get('objection', ''), 320)}"
            )
    if digest.get("market_caveat"):
        lines.append("")
        lines.append(f"⚠️ *Market phase:* {digest['market_caveat']}")
    if digest.get("guard_flags"):
        lines.append("")
        lines.append("🛡 *Guards (mechanical):*")
        for g in digest["guard_flags"][:6]:
            lines.append(f"  • {_clip(g, 200)}")
    r = digest["ruling"]
    posture_icon = {"risk_on": "🟢", "neutral": "⚪", "risk_off": "🔴"}.get(
        r.get("posture", "neutral"), "⚪"
    )
    lines += [
        "",
        f"{posture_icon} *Manager — {r.get('posture', 'neutral').replace('_', ' ').upper()}*",
        _clip(r.get("proposal", ""), 600),
        f"_Watching:_ {_clip(r.get('watch', ''), 200)}",
        f"_Disagreement index: {digest['disagreement_index']:.2f} — "
        f"{_clip(r.get('dissent_summary', ''), 200)}_",
    ]
    return "\n".join(lines)
