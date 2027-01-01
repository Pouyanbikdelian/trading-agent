"""Holdings news: free, in plain sight, and with nothing to approve.

Why (2027-01-01). The event watch asks before it spends Claude money, and the
owner noticed that the headlines on that approval card were useful on their
own, before any run. He asked for the same about what he owns, with more
detail. So this job never calls a model. It reads free feeds, throws out the
filler in code, and sends what is left to Telegram:

* each holding with its price, today's move, the owner's own gain or loss and
  the distance to the 52-week high;
* up to three stories per holding: what kind of story, a short summary where
  the feed has one, how many outlets carry it, and a link;
* filings with the SEC on the day they land, in plain words;
* for the watchlist, only the big stories, and which names have become cheap.

When it speaks: a big story goes out within the hour, everything else waits
for one of two daily digests (``HOLDINGS_NEWS_DIGEST_HOURS``, default 8 and 15
local time). Quiet hours are the event watch's. Nothing here trades.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from trading.core.logging import logger
from trading.core.text import clip

STATE_FILENAME = "holdings_news.json"
FLAG_FILENAME = "holdings_news_now.flag"
MAX_AGE_HOURS = 36.0
KEEP_HOURS = 72.0
STORIES_PER_HOLDING = 3
MAX_WATCHLIST_STORIES = 6
MAX_PUSHES_PER_DAY = 8
BIG_SCORE = 4

NewsFn = Callable[[str, str | None], list[dict[str, str]]]

# What kind of story is it? First match wins, so the order is the priority.
# (label, weight, pattern on the lowercased title)
_KINDS: tuple[tuple[str, int, str], ...] = (
    (
        "⚠️ Accounting",
        4,
        r"\b(fraud|restat\w+|accounting (probe|issue|irregular\w*)|short[- ]seller|delist\w*)\b",
    ),
    (
        "📊 Results",
        3,
        r"\b(q[1-4]|quarter\w*|earnings|results)\b.*\b(beat\w*|miss\w*|top\w*|report\w*|post\w*|ris\w+|rose|fall\w*|fell|jump\w*|drop\w*|surg\w+)\b|\b(guidance|outlook|forecast)\b.*\b(cut\w*|lower\w*|slash\w*|rais\w*|lift\w*|withdraw\w*)\b|\b(cut|cuts|lowers?|slashes|raises?|lifts?|withdraws?)\b.*\b(guidance|outlook|forecast)\b|\b(beats?|misses|tops?)\b.*\b(estimates|expectations)\b",
    ),
    (
        "🤝 Deal",
        3,
        r"\b(acquir\w+|acquisition|merger|takeover|buyout|contract|supply (deal|agreement)|partner\w*|teams? up|collaborat\w+|joint venture|order worth|stake in|signs?|awarded|wins?)\b",
    ),
    (
        "⚖️ Legal",
        3,
        r"\b(lawsuit|sue[sd]?|suing|probe\w*|investigat\w+|antitrust|subpoena|fined?|settle\w*|ban(s|ned)?|recall\w*|export (curb|control|ban)\w*|fda|regulator\w*)\b",
    ),
    (
        "👤 Management",
        3,
        r"\b(ceo|cfo|coo|chief executive|chief financial|chairman)\b.*\b(steps? down|resign\w*|depart\w*|leav\w+|fired|ousted|retir\w+|replac\w+|named|appoint\w*)\b",
    ),
    (
        "💵 Funding",
        2,
        r"\b(share|stock|debt|bond|convertible)\b.*\b(offering|sale|issue)\b|\b(buyback|repurchase|dividend|stock split)\b|\braises? \$",
    ),
    (
        "📉 Price move",
        2,
        r"\b(plung\w+|plummet\w*|tumbl\w+|sink\w*|sank|crash\w*|slid\w*|soar\w*|surg\w+|jump\w*|rall(y|ies|ied))\b",
    ),
    (
        "🎯 Analyst",
        1,
        r"\b(upgrad\w+|downgrad\w+|price target|initiat\w+ coverage|overweight|underweight|outperform)\b",
    ),
    ("🧾 Insider", 1, r"\binsider\b|\b(sells?|sold|bought|buys?)\b.*\bshares\b"),
    ("🚀 Product", 1, r"\b(launch\w*|unveil\w*|introduc\w+|announc\w+|approv\w+)\b"),
)
#: Filler that names the company and says nothing about it.
_FILLER = re.compile(
    r"should you|is it (time|too late)|time to buy|a buy\b|better buy|buy now|stocks? to (buy|watch|own)|"
    r"\b\d+ (\w+ )?(stocks?|reasons|things)\b|if you('d| had)? invested|millionaire|prediction|"
    r"here'?s (why|how|what)|motley fool|zacks|unusual options|options (traders|activity)|"
    r"what to (know|expect)|ahead of earnings|earnings preview|explained|opinion|podcast|"
    r"\bvs\.?\b|trending stock|most active|stock market today|wall street (lunch|breakfast)|"
    r"(holdings|stake|position|shares) (lifted|raised|boosted|trimmed|cut|reduced|increased|lowered) by|"
    r"\b(llc|l\.p\.|lp|advisors?|wealth|capital management|asset management|pension fund)\b",
    re.IGNORECASE,
)

#: "Smith Capital buys 1,200 shares of Nvidia": a fund's quarterly form, not
#: news. The same sentence about a director is, and keeps its insider label.
_FUND_TRADE = re.compile(
    r"\b(acquires?|purchases?|buys?|sells?|sold|bought|has|holds)\b.*\b[\d,.]+ (million )?"
    r"(shares|stock position|position|holdings)\b",
    re.IGNORECASE,
)
_INSIDER = re.compile(r"\b(insider|ceo|cfo|coo|director|chief|founder|president)\b", re.IGNORECASE)


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _local(now: datetime) -> datetime:
    try:
        return now.astimezone(ZoneInfo(os.getenv("EVENT_WATCH_TZ", "Europe/Zurich")))
    except Exception:
        return now


def _digest_hours() -> list[int]:
    raw = os.getenv("HOLDINGS_NEWS_DIGEST_HOURS", "") or "8,15"
    try:
        return sorted({int(h) for h in raw.split(",") if h.strip()})
    except ValueError:
        return [8, 15]


def enabled() -> bool:
    return os.getenv("HOLDINGS_NEWS_ENABLED", "true").strip().lower() not in ("false", "0", "no")


# ------------------------------------------------------------------- stories


def classify(title: str) -> tuple[str, int]:
    """(label, weight). Weight 0 means filler: never sent."""
    text = title.lower()
    if _FILLER.search(text) or (_FUND_TRADE.search(text) and not _INSIDER.search(text)):
        return "", 0
    for label, weight, pattern in _KINDS:
        if re.search(pattern, text):
            return label, weight
    return "📰 News", 1


def group_stories(items: list[dict[str, str]]) -> list[dict[str, Any]]:
    """One entry per story. More outlets carrying it means more weight."""
    from trading.runtime.event_watch import cluster

    rows: list[dict[str, Any]] = []
    for item in items:
        label, weight = classify(item["title"])
        if weight:
            rows.append({**item, "score": weight, "label": label})
    by_title = {r["title"]: r for r in rows}
    out = []
    for c in cluster(rows):
        members = [by_title[t] for t in c["titles"] if t in by_title]
        lead = next((m for m in members if m.get("summary")), members[0])
        best = max(members, key=lambda m: m["score"])
        out.append(
            {
                "symbol": lead["symbol"],
                "title": lead["title"],
                "summary": lead.get("summary", ""),
                "url": lead.get("url", ""),
                "label": best["label"],
                "score": c["score"],
                "sources": sorted(s for s in c["sources"] if s and s != "?"),
                "published": max(m["published"] for m in members),
            }
        )
    return sorted(out, key=lambda s: (-s["score"], s["published"]))


def filing_story(filing: dict[str, Any], text: str = "") -> dict[str, Any] | None:
    """A filing as a story, or None when it is routine."""
    from trading.data.sec_filings import BIG_ITEMS, ITEM_LABELS

    form, codes = filing["form"], filing["items"]
    if form == "8-K":
        told = [ITEM_LABELS[c] for c in codes if c not in ("7.01",)]
        if not told:
            return None
        what, big = ", ".join(told), any(c in BIG_ITEMS for c in codes)
    elif form in ("424B5", "S-3"):
        what, big = "may sell new shares or debt", form == "424B5"
    elif form.startswith("NT "):
        what, big = "will file its accounts late", True
    elif form in ("10-K", "10-Q", "20-F", "40-F"):
        what, big = "full accounts published", False
    else:
        return None
    return {
        "symbol": filing["symbol"],
        "title": f"{form}: {what}",
        "summary": text,
        "url": filing["url"],
        "label": "📄 SEC filing",
        "score": BIG_SCORE + 1 if big else 2,
        "sources": ["SEC"],
        "published": f"{filing['date']}T12:00:00+00:00",
    }


# --------------------------------------------------------------------- facts


def _quotes(symbols: list[str]) -> dict[str, dict[str, Any]]:
    """Last price, latest move and distance to the 52-week high, from Yahoo.

    SPY always rides along, so a fall can be read against the market's.
    """
    import yfinance as yf

    wanted = list(dict.fromkeys([*symbols, "SPY"]))
    raw = yf.download(
        " ".join(wanted),
        period="1y",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=False,
    )
    today = datetime.now(tz=ZoneInfo("America/New_York")).date()
    out: dict[str, dict[str, Any]] = {}
    for symbol in wanted:
        try:
            close = raw[symbol]["Close"].dropna()
            last = float(close.iloc[-1])
            out[symbol] = {
                "last": last,
                "day": last / float(close.iloc[-2]) - 1.0,
                # Before the US opens, the newest bar is yesterday's.
                "when": "today" if close.index[-1].date() == today else "last session",
                "off_high": last / float(close.max()) - 1.0,
            }
        except Exception:
            continue
    return out


def _next_results(symbol: str) -> str | None:
    """ISO date of the next results, when Yahoo knows it."""
    import yfinance as yf

    dates = (yf.Ticker(symbol).calendar or {}).get("Earnings Date") or []
    return dates[0].isoformat() if dates else None


# --------------------------------------------------------------------- state


def _load(state_dir: Path) -> dict[str, Any]:
    try:
        raw = json.loads((Path(state_dir) / STATE_FILENAME).read_text())
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(state_dir: Path, state: dict[str, Any]) -> None:
    path = Path(state_dir) / STATE_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
    with os.fdopen(fd, "w") as f:
        json.dump(state, f, default=str, indent=1)
    os.replace(tmp, path)


def _fresh(stamp: Any, now: datetime, hours: float) -> bool:
    try:
        return now - datetime.fromisoformat(str(stamp)) <= timedelta(hours=hours)
    except (TypeError, ValueError):
        return False


def _due_slot(state: dict[str, Any], now: datetime) -> str | None:
    """The latest digest slot of today that has passed and was not served."""
    local = _local(now)
    passed = [h for h in _digest_hours() if local.hour >= h]
    if not passed:
        return None
    slot = f"{local.date().isoformat()}T{passed[-1]:02d}"
    return slot if state.get("last_digest_slot") != slot else None


# ----------------------------------------------------------------------- run


def run_holdings_news(
    state_dir: Path,
    *,
    holdings: dict[str, float],
    watchlist: list[str],
    names: dict[str, str | None] | None = None,
    news: NewsFn | None = None,
    filings: Callable[[str], list[dict[str, Any]]] | None = None,
    quotes: Callable[[list[str]], dict[str, dict[str, Any]]] | None = None,
    next_results: Callable[[str], str | None] | None = None,
    now: datetime | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """One pass. Returns ``{"send": None | "alert" | "digest", ...}``.

    ``holdings`` maps symbol to average cost. A feed that fails leaves its
    company without news for this hour; it never stops the others.
    """
    from trading.runtime.event_watch import _in_quiet_hours, title_key

    log = logger.bind(component="holdings_news")
    state_dir = Path(state_dir)
    now = now or _now()
    state = _load(state_dir)
    names = names or {}
    seen: dict[str, str] = {
        k: t for k, t in (state.get("seen") or {}).items() if _fresh(t, now, KEEP_HOURS * 2)
    }
    recent = [s for s in state.get("recent") or [] if _fresh(s.get("found"), now, KEEP_HOURS)]
    pending = [s for s in state.get("pending") or [] if _fresh(s.get("found"), now, KEEP_HOURS)]
    own = {s.upper(): c for s, c in holdings.items()}
    watch = [s.upper() for s in watchlist if s.upper() not in own]
    failed: list[str] = []
    fetched = 0
    new: list[dict[str, Any]] = []
    for symbol in [*own, *watch]:
        stories: list[dict[str, Any]] = []
        try:
            items = (news or _default_news)(symbol, names.get(symbol))
            fetched += len(items)
            unseen = [i for i in items if f"{symbol}:{title_key(i['title'])}" not in seen]
            stories.extend(group_stories(unseen))
            for item in unseen:
                seen[f"{symbol}:{title_key(item['title'])}"] = now.isoformat()
        except Exception as exc:
            failed.append(symbol)
            log.info(f"news for {symbol} failed: {exc!r}")
        for filing in (filings or _default_filings)(symbol):
            if f"sec:{filing['id']}" in seen:
                continue
            seen[f"sec:{filing['id']}"] = now.isoformat()
            story = filing_story(filing, str(filing.get("text") or ""))
            if story:
                stories.append(story)
        for story in stories:
            big = story["score"] >= BIG_SCORE
            if symbol in own or big:
                new.append({**story, "big": big, "own": symbol in own, "found": now.isoformat()})

    quiet = _in_quiet_hours(now) and not force
    day = _local(now).date().isoformat()
    pushes = state.get("pushes") if (state.get("pushes") or {}).get("day") == day else None
    pushes = pushes or {"day": day, "n": 0}
    slot = _due_slot(state, now)
    pending.extend(new)
    # The first digest of a trading day goes out even without news: prices and
    # the buy-zone line are worth a look. Later slots and weekends need a story.
    first = slot is not None and int(slot[-2:]) == _digest_hours()[0] and _local(now).weekday() < 5
    kind: str | None = None
    if force or (slot and not quiet and (pending or first)):
        kind = "digest"
        chosen, pending = pending, []
        state["last_digest_slot"] = slot or state.get("last_digest_slot")
    elif any(s["big"] for s in new) and not quiet and pushes["n"] < MAX_PUSHES_PER_DAY:
        kind = "alert"
        fresh_ids = {id(s) for s in new}
        chosen = [s for s in pending if s["big"] and id(s) in fresh_ids]
        pending = [s for s in pending if not (s["big"] and id(s) in fresh_ids)]
        pushes["n"] += 1
    else:
        chosen = []

    facts: dict[str, dict[str, Any]] = {}
    if kind:
        wanted = list(own) + (watch if kind == "digest" else [s["symbol"] for s in chosen])
        try:
            facts = (quotes or _quotes)(list(dict.fromkeys(wanted)))
        except Exception as exc:
            log.info(f"quotes failed: {exc!r}")
        for symbol in own if kind == "digest" else ():
            try:
                due = (next_results or _next_results)(symbol)
            except Exception:
                due = None
            if due:
                facts.setdefault(symbol, {})["next_results"] = due

    state.update(
        {
            "seen": seen,
            "recent": [*recent, *new][-200:],
            "pending": pending[-100:],
            "pushes": pushes,
            "last_scan": {"t": now.isoformat(), "fetched": fetched, "failed": failed},
        }
    )
    if facts:
        state["facts"] = facts
    _save(state_dir, state)
    log.info(
        f"holdings news: {fetched} stories read, {len(new)} kept, {len(failed)} feeds failed, "
        f"sending {kind or 'nothing'}"
    )
    return {
        "send": kind,
        "stories": chosen,
        "holdings": own,
        "watchlist": watch,
        "facts": facts,
        "failed": failed,
        "t": now.isoformat(),
    }


def _default_news(symbol: str, name: str | None) -> list[dict[str, str]]:
    from trading.data.company_news import company_news

    return company_news(symbol, name, max_age_hours=MAX_AGE_HOURS)


def _default_filings(symbol: str) -> list[dict[str, Any]]:
    from trading.core.config import settings
    from trading.data.sec_filings import deal_texts, recent_filings

    found = recent_filings(symbol, cache_dir=settings.state_dir, since_days=2)
    texts = {t["id"]: t["text"] for t in deal_texts(found, limit=2)}
    return [{**f, "text": texts.get(f["id"], "")} for f in found]


# -------------------------------------------------------------------- format


def _md(text: str) -> str:
    from trading.runtime.event_watch import _md as escape

    return escape(text)


def _link(title: str, url: str) -> str:
    """Telegram breaks on brackets in the text and on ')' in the address."""
    title = _md(title.replace("[", "(").replace("]", ")"))
    return f"[{title}]({url.replace(')', '%29')})" if url.startswith("http") else title


def _age(stamp: str, now: datetime) -> str:
    try:
        hours = (now - datetime.fromisoformat(stamp)).total_seconds() / 3600
    except (TypeError, ValueError):
        return ""
    return f"{max(1, round(hours))}h ago" if hours < 36 else f"{round(hours / 24)}d ago"


def _story_lines(story: dict[str, Any], now: datetime) -> list[str]:
    lines = [f"{story['label']} · {_link(story['title'], story.get('url', ''))}"]
    summary = clip(story.get("summary") or "", 240)
    if summary and summary.lower()[:60] != story["title"].lower()[:60]:
        lines.append(f"   {_md(summary)}")
    sources = story.get("sources") or []
    who = sources[0] if sources else "one outlet"
    if len(sources) > 1:
        who += f" +{len(sources) - 1} more"
    lines.append(f"   _{_md(who)} · {_age(story['published'], now)}_")
    return lines


def _head(symbol: str, cost: float | None, facts: dict[str, Any], now: datetime) -> str:
    parts = [f"*{symbol}*"]
    if facts.get("last"):
        parts[0] += f" ${facts['last']:,.2f}"
        parts.append(f"{facts['day']:+.1%} {facts.get('when', 'today')}")
        if cost:
            parts.append(f"you {facts['last'] / cost - 1:+.1%}")
        if facts["off_high"] <= -0.05:
            parts.append(f"{-facts['off_high']:.0%} below its high")
    if facts.get("next_results"):
        days = (datetime.fromisoformat(facts["next_results"]).date() - now.date()).days
        if 0 <= days <= 21:
            parts.append("results today" if days == 0 else f"results in {days}d")
    return " · ".join(parts)


def format_news(result: dict[str, Any], *, title: str | None = None) -> str:
    """The Telegram message for one alert or digest."""
    now = datetime.fromisoformat(result["t"])
    stories: list[dict[str, Any]] = result["stories"]
    own, facts = result["holdings"], result["facts"]
    digest = result["send"] != "alert"
    by_symbol: dict[str, list[dict[str, Any]]] = {}
    for story in sorted(stories, key=lambda s: -s["score"]):
        by_symbol.setdefault(story["symbol"], []).append(story)
    lines = [title or ("📰 *Your holdings*" if digest else "⚡ *Big news on your names*")]
    spy = facts.get("SPY") or {}
    if spy.get("last"):
        lines.append(f"S&P 500 {spy['day']:+.1%} {spy.get('when', 'today')}")
    for symbol, cost in own.items():
        mine = by_symbol.pop(symbol, [])
        if not mine and not digest:
            continue
        lines += ["", _head(symbol, cost, facts.get(symbol, {}), now)]
        for story in mine[:STORIES_PER_HOLDING]:
            lines += _story_lines(story, now)
        if len(mine) > STORIES_PER_HOLDING:
            lines.append(f"   _and {len(mine) - STORIES_PER_HOLDING} smaller stories_")
        if not mine:
            lines.append("   _nothing new_")
    others = [s for rows in by_symbol.values() for s in rows][:MAX_WATCHLIST_STORIES]
    if others:
        lines += ["", "👀 *Watchlist, big news only*"]
        for story in others:
            lines.append(_head(story["symbol"], None, facts.get(story["symbol"], {}), now))
            lines += _story_lines(story, now)
    if digest:
        from trading.agents.conviction import FALLEN, HEAVY

        cheap = sorted(
            (facts[s]["off_high"], s)
            for s in result["watchlist"]
            if facts.get(s, {}).get("off_high", 0.0) <= FALLEN
        )
        low = ", ".join(f"{s} {off:.0%}" for off, s in cheap if off <= HEAVY)
        near = ", ".join(f"{s} {off:.0%}" for off, s in cheap if off > HEAVY)
        if low:
            lines += ["", f"🛒 *Watchlist, heavily beaten down* ({-HEAVY:.0%}+): {low}"]
        if near:
            lines += ["", f"👣 *Watchlist, {-FALLEN:.0%}+ below the high:* {near}"]
        if cheap:
            lines.append("_`/board` says which of them are ready to buy._")
    if result.get("failed"):
        lines += ["", f"⚠️ _no news feed for {', '.join(result['failed'])} this time_"]
    lines += ["", "_Free feeds, no Claude run, nothing to approve._"]
    return "\n".join(lines)


def format_recent(state_dir: Path, *, hours: float = 48.0, now: datetime | None = None) -> str:
    """``/news``: what was found in the last two days, from disk, no network."""
    now = now or _now()
    state = _load(Path(state_dir))
    scan = state.get("last_scan") or {}
    if not scan:
        return "📰 No holdings news yet: the first scan has not run. `/news now` starts one."
    from trading.agents.conviction import live_positions, watchlist_symbols

    own = live_positions(state_dir) or {}
    stories = [s for s in state.get("recent") or [] if _fresh(s.get("found"), now, hours)]
    text = format_news(
        {
            "send": "digest",
            "stories": stories,
            "holdings": own,
            "watchlist": [s for s in watchlist_symbols(state_dir) if s not in own],
            "facts": state.get("facts") or {},
            "failed": scan.get("failed") or [],
            "t": now.isoformat(),
        },
        title=f"📰 *Your holdings, last {hours:.0f}h*",
    )
    return f"{text}\n_Last scan {_age(str(scan.get('t')), now)}._"
