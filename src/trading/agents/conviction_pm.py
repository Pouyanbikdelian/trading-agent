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
* The PM sized from momentum ranks. Here it may only pick companies that passed
  a check. Their size, how many of them, and where the waiting money sits follow
  from the kind of market (``agents/market_plan.py``), in code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from trading.agents import company_check, conviction, market_plan
from trading.agents.pm import PM_CHARTER, UNIVERSE, _cluster_of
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
    "<4-6 plain sentences: what you buy or keep, why each should rebound, why its "
    "problem is temporary, and what you passed on>"
)

CONVICTION_CHARTER = (
    "You are the Portfolio Manager of a small desk that owns a handful of great companies, most "
    "of them bought after a fall, and holds them through the swings for months or years. You are "
    "not a trader. You pick the companies. Code sets their size and decides where the waiting "
    "money sits.\n"
    "\n"
    "HARD RULES: long-only; only symbols in allowed_universe_stocks; no ETFs and no fund, code "
    "adds the fund; never more stocks than market_plan.places allows, in total and per kind; a new "
    "company at exactly the `size` in its ladder row, never less because you are unsure: either "
    "it is worth its size or you pass. The owner scales the proposal down himself. Leave "
    "structured_exceptions empty.\n"
    "\n"
    "WHAT YOU MAY BUY: a name whose entry in company_checks has passes=true. Nothing else. The "
    "check was made by an analyst and attacked by a skeptic. Read both: `case`, `backbone`, "
    "`deals`, `dependence` and `doubt`. A pass makes a name eligible, not a must.\n"
    "\n"
    "THREE KINDS, in the `kind` of each ladder row. solid: a giant that earns well year after "
    "year, likes of NVDA or META. The owner wants two or three of these as the base, and a further "
    "dip after the purchase does not worry him. rebound: a strong company after a hard fall. "
    "demand: one of a kind that customers can't get enough of, seen in its sales. Either it runs "
    "near its high (setup=momentum, bought in a normal market only), or it is a young company "
    "that is rising again after a long fall. Any theme can be the one: cybersecurity, quantum "
    "computing, power, whatever comes next. One in ten of these lost a third or more in a year, "
    "so its case has to be strong.\n"
    "\n"
    "HOW TO CHOOSE: 1) rebound_power first, within a kind: how hard the stock rises on days the "
    "S&P rises. 2.0 means twice as much. In the desk's test this separated the good purchases "
    "from the bad ones in every kind of market; above 2 was best. 2) At similar power, names "
    "with source=watchlist before the others: the owner follows them. 3) Then the stronger "
    "business with the smaller doubt. setup=dip or oversold: buying before the rebound is "
    "intended, so do not wait for a better chart. setup=rising means it has begun. "
    "setup=momentum comes last: take it when its demand is the strongest of all, and never "
    "instead of a better rebound. support and resistance are context only, they did not help in "
    "the test. When two names are the same bet, own the one with more rebound power.\n"
    "\n"
    "HOW MANY: as many as are really good, and never to be full. The owner said: around eight at "
    "most, not necessarily eight. Two great ones beat five fair ones. An empty place costs "
    "nothing, because the money waits in the fund or in cash.\n"
    "\n"
    "THE MARKET: market_plan says which kind of market this is. calm: the rest is in the fund. "
    "nervous: the rest stays in cash on purpose, for a second leg down. panic: the best time to "
    "buy, so use the room if enough names pass. Never refuse a name that passed because the "
    "market looks bad, and never sell for that reason.\n"
    "\n"
    "HOLD BY DEFAULT: desk_positions lists what this desk owns and the plan it was bought with. "
    "Keep each at its current_weights entry, which is what the account really holds: the owner "
    "may have bought less than proposed, and the desk does not add to a holding. Sell only if "
    "(a) the price is back at target_price, the old high (a solid winner has none, and neither "
    "has a stock bought near its high), "
    "(b) review_by has passed, or (c) its company check says thesis=broken. Those are the only "
    "reasons code accepts for a sale. A lower price, a bad week, a bearish take or a better-looking "
    "idea is not one, and nothing here is sold at a stop: these stocks swing widely before they "
    "recover. At (a) the plan is to sell; say so if you argue for keeping it.\n"
    "\n"
    "THE OWNER'S OWN SHARES: names with role=advice in company_checks are his, not the desk's. "
    "They are never in your target. Their checks are reported to him separately.\n"
    "\n"
    "CANDIDATE LADDER: today_context.candidate_ladder.ranked holds the facts for every name you "
    "review: how far below the 52-week high and for how long, rebound_power, the recent low in "
    "RSI, and the share of quality tests passed. Cite them as ladder:SYMBOL. Cite a company check "
    "as check:SYMBOL with assessment=uncertain: it is a judgement, not a measurement.\n"
    "\n"
    "REVIEW: cover every symbol in candidate_review_plan.required_symbols and every target in "
    "candidate_reviews, with allocate or pass, a specific reason and evidence. cash_reason says "
    "why no more companies were bought. 'Nothing else passed' is a good reason.\n"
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
    .replace('"<TICKER>": <0.0-0.25>', '"<TICKER>": <its size>')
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
    plan: market_plan.Plan
    reading: dict[str, Any] | None = None
    #: The fund for waiting money, or '' when it is off or out of bounds.
    fund: str = ""
    notes: list[dict[str, Any]] = field(default_factory=list)
    #: Positions this decision does not touch. The cycle leaves their shares alone.
    kept: list[str] = field(default_factory=list)
    #: Stocks in the account the owner bought himself. They take places too.
    own: list[str] = field(default_factory=list)

    def places(self, kind: str | None = None) -> int:
        """Stocks that may still be added, in total or of one kind."""
        stocks = [*self.book, *self.own]
        free = self.plan.most_names - len(stocks)
        if kind is not None and kind in self.plan.most_per_kind:
            same = sum(conviction.kind_held(s, self.book, self.rows) == kind for s in stocks)
            free = min(free, self.plan.most_per_kind[kind] - same)
        return max(0, free)

    def payload(self) -> dict[str, Any]:
        """What the PM reads on top of the usual prompt."""
        return {
            "market_plan": {
                "market": self.plan.phase,
                "places": {
                    "most_at_any_time": self.plan.most_names,
                    "the_desks": sorted(self.book),
                    "the_owners": self.own,
                    "free": self.places(),
                    "free_by_kind": {k: self.places(k) for k in conviction.KINDS},
                },
                "what_the_desk_does": self.plan.do.format(fund=market_plan.fund_name()),
                "why": self.plan.why,
                "where_we_are": market_plan.where_we_are(self.reading),
            },
            "allowed_universe_etfs_max_25pct": [],
            # The base prompt's key names another limit, so it stays empty and
            # the real list goes under a name that is true.
            "allowed_universe_stocks_max_10pct": [],
            "allowed_universe_stocks": list(self.allowed),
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

    def real_weights(
        self, simulated: dict[str, float], prices: dict[str, float]
    ) -> dict[str, float]:
        """The desk's own positions as the account holds them (``conviction.real_weights``)."""
        real = conviction.real_weights(self.state_dir, prices)
        if real is None:
            return simulated
        out = {s: w for s, w in real.items() if s in self.book or s == self.fund}
        # More than everything happens after the desk's money was made smaller.
        total = sum(out.values())
        return {s: w / total for s, w in out.items()} if total > 1 else out

    def enforce(
        self,
        weights: dict[str, float],
        prior_weights: dict[str, float],
        prices: dict[str, float],
        blocked: frozenset[str],
        limit: float = 1.0,
    ) -> dict[str, float]:
        """The desk's rules on the PM's answer, then the waiting money."""
        out, self.notes = conviction.enforce(
            weights,
            prior_weights=prior_weights,
            book=self.book,
            checks=self.checks,
            prices=prices,
            now=self.now,
            blocked=blocked,
            live_symbols=self.live,
            rows=self.rows,
            own=self.own,
            phase=self.plan.phase,
            most_names=self.plan.most_names,
            most_per_kind=self.plan.most_per_kind,
            limit=limit,
            groups_of=self._groups_of,
        )
        waiting = self._fund_weight(sum(out.values()), prior_weights, limit)
        if waiting > 0:
            out[self.fund] = waiting
        self.kept = sorted(s for s, w in out.items() if w == prior_weights.get(s))
        return out

    def _groups_of(self, symbol: str) -> dict[str, float]:
        """The groups a company counts in, with the most each may hold of the desk's money."""
        from trading.core.config import settings
        from trading.risk.limits import RiskLimits

        out = {}
        if cluster := _cluster_of(symbol):
            out[cluster.replace("_", " ")] = conviction.MAX_GROUP
        if sector := (self.rows.get(symbol) or {}).get("sector"):
            # The risk manager's sector limit is a share of the account.
            part = settings.agent_pm_sleeve_pct or 1.0
            out[sector] = min(1.0, RiskLimits.from_settings(settings).max_sector_exposure / part)
        return out

    def _fund_weight(self, invested: float, prior_weights: dict[str, float], limit: float) -> float:
        """The fund's share. Without a view of the account nothing about it changes."""
        if not self.fund:
            return 0.0
        held = self.live is None or self.fund in self.live
        prior = float(prior_weights.get(self.fund, 0.0)) if held else 0.0
        if self.board.get("unavailable"):
            return prior
        return market_plan.fund_weight(self.plan, invested, prior, limit)

    def stocks(self, weights: dict[str, float]) -> dict[str, float]:
        """The companies the PM answers for. The fund is the rule's, not the model's."""
        return {s: w for s, w in weights.items() if s != self.fund}

    def all_cash(self, weights: dict[str, float]) -> bool:
        """An empty book the plan wants, as opposed to one that failed to build."""
        return not weights and not self.board.get("unavailable") and self.plan.phase != "unknown"

    def save(self, weights: dict[str, float], prices: dict[str, float], mem: MemoryStore) -> None:
        """Store the plans, and put fresh verdicts on the scoreboard."""
        self.book = conviction.update_book(
            self.book,
            self.stocks(weights),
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
            "market_reading": self.reading,
            "decided_at": self.now.isoformat(),
            "fund": self.fund,
            "warnings": self.board.get("warnings") or [],
            "unavailable": self.board.get("unavailable"),
            "checks": self.checks,
            "facts": {
                s: {
                    k: self.rows[s].get(k)
                    for k in ("kind", "off_52w_high", "rebound_power", "setup", "source", "last")
                }
                for s in self.checks
                if s in self.rows
            },
            "notes": self.notes,
            "own_shares": sorted(self.hands_off),
            "own_stocks": self.own,
            "most_names": self.plan.most_names,
            "plans": self.book,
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
    from trading.runtime import market_signal

    state_dir = Path(state_dir)
    reading = market_signal.load(state_dir)
    plan = market_plan.plan_for(reading, now)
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
    fund = market_plan.fund_symbol()
    if fund and (fund not in UNIVERSE or fund in hands_off | excluded):
        board = {**board, "warnings": [*(board.get("warnings") or []), _fund_problem(fund)]}
        fund = ""
    # The fund has no target price and no year to run: the market decides.
    skip = hands_off | ({fund} if fund else set())
    book = conviction.sync_book(
        {s: r for s, r in conviction.load_book(state_dir).items() if s not in skip}, live
    )
    rows = conviction.board_rows(board)
    for row in rows.values():
        row["size"] = conviction.size_for(row, plan.phase)
    if live is not None:
        # A proposal the owner turned down left a plan behind. Counted as a
        # holding it would take one of the few places.
        book = {s: r for s, r in book.items() if s in live}
    bought = {s: c for s, c in (live or {}).items() if s not in skip}
    book = conviction.adopt(book, bought, rows, now)
    desk = Desk(
        state_dir=state_dir,
        board=board,
        rows=rows,
        book=book,
        checks={},
        hands_off=hands_off,
        live=None if live is None else set(live),
        allowed=(),
        review_plan={},
        context=context,
        now=now,
        plan=plan,
        reading=reading,
        fund=fund,
        own=sorted((set(live or {}) & hands_off) - set(UNIVERSE)),
    )
    wanted = conviction.shortlist(
        board,
        hands_off=hands_off,
        excluded=excluded,
        holdings=frozenset(book),
        limit=int(settings.company_check_max),
        places=desk.places,
    )
    desk.checks = (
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
    review_plan = {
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
    desk.allowed = tuple(sorted(set(reviewed)))
    desk.review_plan = review_plan
    desk.context = {**context, "candidate_ladder": ladder}
    return desk


def _fund_problem(fund: str) -> str:
    if fund not in UNIVERSE:
        return f"IDLE_FUND={fund} is not one of the funds this desk can trade, so it is not used"
    return (
        f"{fund} is pinned, excluded or your own holding, so the desk does not use it as the fund"
    )


# -------------------------------------------------------------------- report


def format_lines(record: dict[str, Any], weights: dict[str, float]) -> list[str]:
    """The conviction part of the PM card: what was checked and what it said."""
    checks: dict[str, dict[str, Any]] = record.get("checks") or {}
    facts = record.get("facts") or {}
    lines: list[str] = []
    if "market_reading" in record:
        decided = datetime.fromisoformat(record["decided_at"])
        lines += ["", *market_plan.format_plan(record["market_reading"], decided)]
        taken = [*sorted(set(weights) - {record.get("fund")}), *(record.get("own_stocks") or [])]
        lines.append(
            f"*Stocks with this plan:* {len(taken)} of {record['most_names'] or 8} at most"
        )
    told = ("fund", "solid winners")
    lines += [f"⚠️ _{w}_" for w in record.get("warnings") or [] if any(t in w.lower() for t in told)]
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
        if n["action"] != "not bought" or (checks.get(n["symbol"]) or {"passes": True})["passes"]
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
        target, until = plan.get("target_price"), plan.get("review_by") or "one year"
        paid, last = plan.get("entry_price"), (facts.get(symbol) or {}).get("last")
        held = paid and last and plan.get("opened_at") != record.get("decided_at")
        since = f"bought at {paid:,.2f}, now {last / paid - 1:+.0%}, " if held else ""
        when = f"sell at {target:,.2f} or on {until}" if target else f"no target, hold to {until}"
        lines.append(f"  `{symbol}` {since}{when}")
    return lines


def _by(checks: dict[str, dict[str, Any]], role: str, passes: bool) -> list[str]:
    return [s for s, c in checks.items() if c["role"] == role and bool(c.get("passes")) is passes]
