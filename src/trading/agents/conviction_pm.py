"""The PM's side of the conviction desk: charter, inputs, rules, report.

``agents/conviction.py`` measures, ``agents/company_check.py`` judges the
company, and this module puts both in front of the PM and then holds the PM to
the desk's rules. It plugs into ``run_agent_pm`` so that a conviction decision
goes through the same audit, reasoning contract, caps, risk manager and
approval card as every decision before it. It adds no path to the broker.

Two standing problems it fixes (2027-01-01):

* The old charter told the PM to rebuild the book from scratch every cycle
  ("ANTI-INERTIA") and asked what looked best today. The owner buys to hold for
  about a year. Here a holding stays unless code sees one of three reasons.
* The PM sized from momentum ranks. Here it may only size companies that
  passed a check, and the check is in the prompt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from trading.agents import company_check, conviction
from trading.agents.pm import PM_CHARTER
from trading.core.logging import logger
from trading.core.text import clip
from trading.memory.store import MemoryStore


def _keep(*headings: str) -> str:
    """Rules that are the same in both styles are taken over, not retyped."""
    return "\n\n".join(p for p in PM_CHARTER.split("\n\n") if p.startswith(headings))


_OLD_RATIONALE = (
    "<5-7 sentences: the trade, the anti-inertia check result, "
    "stock-vs-ETF decisions, and whether the sentinel rule applied>"
)
_NEW_RATIONALE = (
    "<4-6 plain sentences: what you buy or keep, why each is best in class, why its "
    "problem is temporary, and what you passed on>"
)

CONVICTION_CHARTER = (
    "You are the Portfolio Manager of a small desk that owns a few of the best companies in the "
    "world, bought when their price is genuinely low, and held for about a year. You are not a "
    "trader. Most weeks the right answer is to change nothing.\n"
    "\n"
    "HARD RULES: long-only; weights sum to at most 1.0 (remainder is cash); only symbols in "
    "allowed_universe_stocks_max_10pct; no ETFs; at most "
    f"{conviction.MAX_NAMES} names; max {conviction.MAX_WEIGHT:.2f} per name, and "
    f"{conviction.MAX_WEIGHT_HALF:.2f} when the ladder says full_size=false or the check says "
    "tier=pre_profit; max 0.50 combined in any one correlated cluster. Code enforces all of it "
    "after you answer. "
    "Leave structured_exceptions empty.\n"
    "\n"
    "WHAT YOU MAY BUY: a name whose entry in company_checks has passes=true. Nothing else. The "
    "check was made by an analyst and attacked by a skeptic. Read both: `case`, `backbone`, "
    "`deals`, `dependence` and `doubt`. A pass makes a name eligible, not a must. The owner would "
    "rather hold cash than a company he is not very sure about.\n"
    "\n"
    "HOW TO CHOOSE: first, names with source=watchlist: the owner follows these companies and "
    "wants them considered before anything else. full_size=true marks a price that is genuinely "
    "low: at least 35% below the high, for a company worth $20bn or more. With "
    "setup=sudden_drop that is the tested setup. It beat SPY in about two of three cases, and "
    "the further below the high, the better. setup=on_sale (no sudden drop) had a smaller lead. "
    "full_size=false has only matched SPY, so such a name needs a reason of its own. When two "
    "names are the same bet, own the better one.\n"
    "\n"
    "SIZE: 0.08 to 0.10 for full_size=true when analyst and skeptic conviction are both 4 or "
    "more and the doubt is small. 0.05 to 0.07 for other full_size=true passes. 0.03 to 0.05 for "
    "the rest. Do not split a good idea into five small ones.\n"
    "\n"
    "HOLD BY DEFAULT: desk_positions lists what this desk owns and the plan it was bought with. "
    "Keep each at its current weight unless (a) the price is back at target_price, the old high, "
    "(b) review_by has passed, or (c) its company check says thesis=broken. Those are the only "
    "reasons code accepts for a sale. A lower price, a bad week, a bearish take or a better-looking "
    "idea is not one. At (a) the plan is to sell; say so if you argue for keeping it. Add to a "
    "holding only if its check passes and the size allows.\n"
    "\n"
    "THE OWNER'S OWN SHARES: names with role=advice in company_checks are his, not the desk's. "
    "They are never in your target. Their checks are reported to him separately.\n"
    "\n"
    "CANDIDATE LADDER: today_context.candidate_ladder.ranked holds the facts for every name you "
    "review: how far below the 52-week high, the sudden drop against SPY and its date, and the "
    "share of quality tests passed. Cite them as ladder:SYMBOL. Cite a company check as "
    "check:SYMBOL with assessment=uncertain: it is a judgement, not a measurement. market_state is "
    "SPY against its 200-day average. It never decides a company by itself.\n"
    "\n"
    "MARKET SIGNAL: market_signal is the one market reading this desk has tested. risk_alarm=on "
    "means a further 10% fall of the S&P within three months has followed in 41% of past cases "
    "instead of the usual 14%. Then do not spend all the cash in one run: keep enough for a "
    "second round at lower prices, and say in cash_reason how much and why. It is never a reason "
    "to sell a holding or to refuse a name that passed, because this desk's setup did best when "
    "it was bought in such markets. Missing or old means unknown, not calm.\n"
    "\n"
    "REVIEW: cover every symbol in candidate_review_plan.required_symbols and every target in "
    "candidate_reviews, with allocate or pass, a specific reason and evidence. cash_reason says "
    "why the rest stays in cash. 'Nothing else passed' is a good reason.\n"
    "\n"
    "AGENTS: agent_calibration scores each agent's stock calls against SPY, recent calls in a "
    "market like today's counting most. `influence` is what its opinion is worth here: 1.0 is a "
    "coin flip, above is better, below is worse. Weigh takes by it. A take never opens a position.\n"
    "\n"
    + _keep(
        "WHOSE BOOK",
        "EVIDENCE FRESHNESS",
        "RECENT EXITS RULE",
        "SENTINEL RULE",
        "SHADOW FORECASTS",
        "OPERATOR MANDATES",
        "OPERATOR HOLDS",
        "OPERATOR EXCLUSIONS",
        "ESTABLISHED LESSONS",
    )
    + "\n\n"
    + PM_CHARTER[PM_CHARTER.index("Respond ONLY with JSON") :]
    .replace(_OLD_RATIONALE, _NEW_RATIONALE)
    .replace('"<TICKER>": <0.0-0.25>', '"<TICKER>": <0.0-0.10>')
)


@dataclass
class Desk:
    """One conviction decision in progress."""

    state_dir: Path
    board: dict[str, Any]
    rows: dict[str, dict[str, Any]]
    book: dict[str, dict[str, Any]]
    checks: dict[str, dict[str, Any]]
    hands_off: frozenset[str]
    live: set[str] | None
    allowed: tuple[str, ...]
    review_plan: dict[str, Any]
    context: dict[str, Any]
    now: datetime
    notes: list[dict[str, Any]] = field(default_factory=list)

    def payload(self) -> dict[str, Any]:
        """What the PM reads on top of the usual prompt."""
        return {
            "market_signal": _market_signal(self.state_dir, self.now),
            "allowed_universe_etfs_max_25pct": [],
            "allowed_universe_stocks_max_10pct": list(self.allowed),
            "company_checks": {s: company_check.for_prompt(c) for s, c in self.checks.items()},
            "desk_positions": self.book,
        }

    def evidence(self) -> dict[str, Any]:
        """Catalog entries, so a claim can cite a check. Never "measured"."""
        return {
            f"check:{s}": {
                "kind": "opinion",
                "observed_at": c.get("checked_at"),
                "requires_revalidation": False,
                "independence_key": "company_check",
                "facts": {"passes": c.get("passes"), "thesis": c.get("thesis")},
                "note": "Analyst and skeptic judgement; see company_checks for the text.",
            }
            for s, c in self.checks.items()
        }

    def enforce(
        self,
        weights: dict[str, float],
        prior_weights: dict[str, float],
        prices: dict[str, float],
        blocked: frozenset[str],
    ) -> dict[str, float]:
        """The desk's rules on the PM's answer. Notes say what changed."""
        out, self.notes = conviction.enforce(
            weights,
            prior_weights=prior_weights,
            book=self.book,
            checks=self.checks,
            prices=prices,
            now=self.now,
            blocked=blocked,
            live_symbols=self.live,
            half_size=frozenset(s for s, r in self.rows.items() if not r.get("full_size")),
        )
        return out

    def save(self, weights: dict[str, float], prices: dict[str, float], mem: MemoryStore) -> None:
        """Store the plans, and put fresh verdicts on the scoreboard."""
        self.book = conviction.update_book(
            self.book,
            weights,
            checks=self.checks,
            rows=self.rows,
            prices=prices,
            now=self.now,
        )
        conviction.save_book(self.state_dir, self.book)
        for symbol, check in self.checks.items():
            if check.get("reused") or not check.get("ok"):
                continue
            row = self.rows.get(symbol, {})
            try:
                mem.add_shadow(
                    symbol=symbol,
                    origin="company_check",
                    disposition="taken" if check["passes"] else "passed",
                    score=float(sum((check.get("conviction") or {}).values())),
                    why=clip(str(check.get("why") or ""), 300),
                    conditions={"market_state": self.board.get("market_state")},
                    snapshot={"check": company_check.for_prompt(check), "facts": row},
                    px_at=row.get("last"),
                )
            except Exception:
                logger.bind(component="conviction").exception("check not recorded in the ledger")

    def report(self) -> dict[str, Any]:
        """The durable record behind the digest. Call it after ``save``."""
        return {
            "market_state": self.board.get("market_state"),
            "warnings": self.board.get("warnings") or [],
            "unavailable": self.board.get("unavailable"),
            "checks": self.checks,
            "facts": {
                s: {k: self.rows[s].get(k) for k in ("off_52w_high", "setup", "source")}
                for s in self.checks
                if s in self.rows
            },
            "notes": self.notes,
            "own_shares": sorted(self.hands_off),
            "plans": self.book,
        }


#: Older than this and the reading is about another market.
MARKET_SIGNAL_MAX_AGE_DAYS = 7


def _market_signal(state_dir: Path, now: datetime) -> dict[str, Any]:
    """The tested market reading (runtime/market_signal.py), or why there is none."""
    from trading.runtime.market_signal import load

    state = load(state_dir)
    if state is None:
        return {"risk_alarm": "unknown", "why": "not measured yet"}
    age = (now.date() - datetime.fromisoformat(state["as_of"]).date()).days
    if age > MARKET_SIGNAL_MAX_AGE_DAYS:
        return {"risk_alarm": "unknown", "why": f"the last reading is {age} days old"}
    return {
        "risk_alarm": "on" if state["risk"] else "off",
        "since": state["since"],
        "as_of": state["as_of"],
        "sp500": state["sp"],
        "sp500_200d_average": state["average"],
        "alarm_ends_above": state["clear_above"],
        "vix": state["vix"],
    }


def prepare(
    context: dict[str, Any],
    board: dict[str, Any],
    state_dir: Path | str,
    *,
    pinned: frozenset[str],
    excluded: frozenset[str],
    now: datetime,
    llm: company_check.LlmFn | None = None,
    gather: company_check.EvidenceFn | None = None,
) -> Desk:
    """Load the plans, check the shortlist and build the PM's inputs."""
    from trading.core.config import settings
    from trading.data.fundamentals_source import read_fundamentals_cache

    state_dir = Path(state_dir)
    live = conviction.live_positions(state_dir)
    if live is None:
        # Not knowing what he owns, a target could resize the owner's shares.
        board = conviction.unavailable_board(
            "no account snapshot, so the desk can't tell your own shares from its own"
        )
    # Shares in the account the desk did not buy are the owner's own. A target
    # on one would be read as "hold this much" and could sell part of his.
    own = conviction.own_shares(state_dir) or set()
    hands_off = frozenset(pinned | own)
    book = conviction.sync_book(
        {s: r for s, r in conviction.load_book(state_dir).items() if s not in hands_off}, live
    )
    rows = conviction.board_rows(board)
    bought = {s: c for s, c in (live or {}).items() if s not in hands_off}
    book = conviction.adopt(book, bought, rows, now)
    wanted = conviction.shortlist(
        board,
        hands_off=hands_off,
        excluded=excluded,
        holdings=frozenset(book),
        limit=int(settings.company_check_max),
    )
    checks = (
        company_check.run_checks(
            state_dir,
            wanted,
            rows=rows,
            fundamentals=read_fundamentals_cache(Path(settings.data_dir) / "fundamentals.parquet"),
            now=now,
            llm=llm,
            gather=gather,
        )
        if wanted
        else {}
    )
    deskable = [e["symbol"] for e in wanted if e["role"] != "advice"]
    reviewed = list(dict.fromkeys([*book, *deskable]))
    ladder = conviction.ladder_from_board(
        board, reviewed, base=(context or {}).get("candidate_ladder")
    )
    by_source: dict[str, list[str]] = {}
    for entry in wanted:
        if entry["role"] == "candidate":
            source = str(rows.get(entry["symbol"], {}).get("source") or "watchlist")
            by_source.setdefault(source, []).append(entry["symbol"])
    plan = {
        "blocked_mechanical": {},
        "eligible_ranked": deskable,
        "mechanical_to_review": [],
        "alternatives_to_review": deskable,
        "review_by_source": by_source,
        "market_state": board.get("market_state"),
        "board_warnings": list(board.get("warnings") or []),
        "required_symbols": reviewed,
        "note": "Each name went through a company check. Only a passed check may be bought.",
    }
    return Desk(
        state_dir=state_dir,
        board=board,
        rows=rows,
        book=book,
        checks=checks,
        hands_off=hands_off,
        live=None if live is None else set(live),
        allowed=tuple(sorted(set(reviewed))),
        review_plan=plan,
        context={**context, "candidate_ladder": ladder},
        now=now,
    )


# -------------------------------------------------------------------- report


def format_lines(record: dict[str, Any], weights: dict[str, float]) -> list[str]:
    """The conviction part of the PM card: what was checked and what it said."""
    checks: dict[str, dict[str, Any]] = record.get("checks") or {}
    facts = record.get("facts") or {}
    lines: list[str] = []
    if record.get("unavailable"):
        lines.append(
            f"⚠️ *No new buys possible:* {record['unavailable']}. Holdings were left alone."
        )
    groups = (
        ("Desk holdings", [s for s, c in checks.items() if c.get("role") == "holding"]),
        ("Passed the company check", _by(checks, "candidate", True)),
        ("Failed the company check", _by(checks, "candidate", False)),
        ("Your own shares (advice only)", [s for s, c in checks.items() if c["role"] == "advice"]),
    )
    for title, symbols in groups:
        if not symbols:
            continue
        lines += ["", f"*{title}*"]
        for symbol in symbols:
            full = company_check.format_check(symbol, checks[symbol], facts.get(symbol))
            # A rejection needs its reason, not its whole file.
            lines += full if title != "Failed the company check" else full[:2]
    changed = [
        n
        for n in record.get("notes") or []
        if n["symbol"] not in checks or n["action"] != "not bought"
    ]
    if changed:
        lines += ["", "*Desk rules applied*"]
        lines += [f"  `{n['symbol']}` {n['action']}: {clip(n['why'], 160)}" for n in changed[:8]]
    plans = [
        (symbol, plan)
        for symbol in sorted(weights)
        if (plan := (record.get("plans") or {}).get(symbol))
    ]
    if plans:
        lines += ["", "*The plan*"]
    for symbol, plan in plans:
        target = plan.get("target_price")
        exits = [f"{target:,.2f}"] if target else []
        exits += [str(plan["review_by"])] if plan.get("review_by") else []
        lines.append(f"  `{symbol}` sell at {' or on '.join(exits) or 'one year'}")
    return lines


def _by(checks: dict[str, dict[str, Any]], role: str, passes: bool) -> list[str]:
    return [s for s, c in checks.items() if c["role"] == role and bool(c.get("passes")) is passes]
