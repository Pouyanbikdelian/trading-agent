"""Free news about ONE company: Yahoo Finance plus Google News.

Shared by the holdings news (``runtime/holdings_news.py``) and the company
check (``agents/company_check.py``), so both judge the same stories.

Yahoo sends a short summary with each story; Google News sends only a title
but reaches many more outlets, and the number of separate outlets is the best
free sign that a story is real. Neither costs money or needs a key.

Yahoo's per-ticker feed is padded with stories that merely list the ticker
among thirty others, so a story only counts when it names the company.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

from trading.core.logging import logger

#: Names headlines use that the legal name does not give away.
_ALSO: dict[str, tuple[str, ...]] = {
    "AIG": ("AIG",),
    "AMD": ("AMD",),
    "BRK.B": ("Berkshire",),
    "CVS": ("CVS",),
    "GOOG": ("Google",),
    "GOOGL": ("Google",),
    "HPQ": ("HP",),
    "IBM": ("IBM",),
    "JNJ": ("J&J",),
    "JPM": ("JPMorgan",),
    "KLAC": ("KLA",),
    "LLY": ("Lilly",),
    "META": ("Meta", "Facebook"),
    "MMM": ("3M",),
    "PG": ("P&G", "Procter"),
    "QBTS": ("D-Wave",),
    "T": ("AT&T",),
    "TSM": ("TSMC",),
    "UPS": ("UPS",),
}
_LEGAL = re.compile(
    r"[,.]|\b(inc|corp|corporation|company|co|plc|ltd|limited|holdings?|group|sa|nv|ag|se|"
    r"class [abc]|common stock|the)\b",
    re.IGNORECASE,
)
#: Words headlines drop: "NextEra Energy" is usually just "NextEra".
_DESCRIPTORS = frozenset(
    [
        "brands",
        "communications",
        "computing",
        "digital",
        "energy",
        "entertainment",
        "financial",
        "industries",
        "international",
        "laboratories",
        "materials",
        "networks",
        "pharmaceuticals",
        "platforms",
        "quantum",
        "resources",
        "semiconductor",
        "software",
        "solutions",
        "systems",
        "technologies",
        "technology",
        "therapeutics",
    ]
)
#: ... unless what is left is an ordinary word.
_TOO_PLAIN = frozenset(
    [
        "advanced",
        "american",
        "applied",
        "first",
        "general",
        "global",
        "national",
        "public",
        "united",
        "universal",
        "western",
    ]
)

FetchFn = Callable[[str, str], list[dict[str, str]]]


def aliases(symbol: str, name: str | None) -> tuple[str, ...]:
    """The brand names to look for in a headline, most used first."""
    found = list(_ALSO.get(symbol.upper(), ()))
    words = re.sub(r"\s+", " ", _LEGAL.sub(" ", name or "")).strip().split(" ")
    while words and words[-1].lower() in ("&", "and", ""):
        words.pop()
    if words:
        found.append(" ".join(words))
        while len(words) > 1 and words[-1].lower() in _DESCRIPTORS:
            words.pop()
        short = " ".join(words)
        if len(short) >= 5 and short.lower() not in _TOO_PLAIN:
            found.append(short)
    return tuple(dict.fromkeys(found))


def mentions(text: str, names: tuple[str, ...], symbol: str = "") -> bool:
    """Does the text name the company?

    Half of all tickers are ordinary words (NOW, ALL, FORM, GEN), so a ticker
    only counts where it is clearly one: "(NOW)", "$NOW", "NYSE: NOW", "NOW stock".
    """
    for name in names:
        # Short capitals are words in lower case ("ups and downs"), so those
        # must be written UPS or Ups. "NVIDIA" may be written any way at all.
        acronym = name.isupper() and len(name) <= 4
        forms = f"{re.escape(name)}|{re.escape(name.title())}" if acronym else re.escape(name)
        if re.search(rf"(?<!\w)(?:{forms})(?!\w)", text, 0 if acronym else re.IGNORECASE):
            return True
    if not symbol:
        return False
    ticker = re.escape(symbol.upper())
    return bool(re.search(rf"[$(:]\s?{ticker}\b|\b{ticker} (stock|shares)\b", text))


def _published(value: str) -> datetime | None:
    for parse in (datetime.fromisoformat, parsedate_to_datetime):
        try:
            stamp = parse(value.replace("Z", "+00:00"))
        except (TypeError, ValueError, IndexError):
            continue
        return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)
    return None


def _yahoo(symbol: str, max_age_hours: float) -> list[dict[str, str]]:
    from trading.reporting.news import fetch_news_for_symbols

    rows = fetch_news_for_symbols(
        [symbol], max_per_symbol=20, max_age_hours=max_age_hours, pause_seconds=0.0
    )
    return [
        {
            "title": h.title,
            "summary": h.summary,
            "source": h.source,
            "url": h.url,
            "published": h.published.isoformat(),
        }
        for h in rows.get(symbol, [])
    ]


def _google(symbol: str, query: str) -> list[dict[str, str]]:
    from trading.runtime.event_watch import _fetch_query

    return _fetch_query(symbol, query)


def company_news(
    symbol: str,
    name: str | None,
    *,
    max_age_hours: float,
    topics: tuple[str, ...] = ("stock",),
    now: datetime | None = None,
    yahoo: Callable[[str, float], list[dict[str, str]]] | None = None,
    google: FetchFn | None = None,
) -> list[dict[str, str]]:
    """Dated stories that name the company, newest first.

    ``topics`` are added to the company name, one Google News search each. A
    feed that fails costs its stories and a log line, never the caller.
    """
    now = now or datetime.now(tz=timezone.utc)
    names = aliases(symbol, name)
    # The shortest brand is the one headlines use: "Charles River", not
    # "Charles River Laboratories International".
    label = min(names, key=len) if names else symbol
    days = max(1, round(max_age_hours / 24))
    raw: list[dict[str, str]] = []
    log = logger.bind(component="company_news", symbol=symbol)
    try:
        raw.extend((yahoo or _yahoo)(symbol, max_age_hours))
    except Exception as exc:
        log.info(f"Yahoo news failed: {exc!r}")
    for topic in topics:
        try:
            raw.extend((google or _google)(symbol, f'"{label}" {topic} when:{days}d'))
        except Exception as exc:
            log.info(f"Google News failed: {exc!r}")
    oldest = now - timedelta(hours=max_age_hours)
    out: list[dict[str, str]] = []
    for item in raw:
        stamp = _published(str(item.get("published") or ""))
        if stamp is None or not oldest <= stamp <= now + timedelta(hours=1):
            continue
        summary = re.sub(r"\s+", " ", str(item.get("summary") or "")).strip()
        if not mentions(f"{item['title']} {summary[:200]}", names, symbol):
            continue
        out.append(
            {
                "symbol": symbol.upper(),
                "title": str(item["title"]).strip(),
                "summary": summary,
                "source": str(item.get("source") or "?"),
                "url": str(item.get("url") or ""),
                "published": stamp.astimezone(timezone.utc).isoformat(),
            }
        )
    return sorted(out, key=lambda r: r["published"], reverse=True)
