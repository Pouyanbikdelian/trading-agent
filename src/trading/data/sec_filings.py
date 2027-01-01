"""SEC filings: the free, official record of what a company actually signed.

Why (2027-01-01). The owner wants each pick's partners, deals and real
backbone assessed. A headline says "partnership"; an 8-K under item 1.01 says
who signed, for how much and until when. AVAV's 1.01 filing of 2026-11-04 was
a bigger bank credit line, not a customer, and only the filing text shows that.

No key and no cost. The SEC asks automated readers to name a contact, so this
stays off until the owner sets ``SEC_USER_AGENT`` in ``.env``, and it keeps
under the SEC's limit of ten requests a second. A company that does not file on
US forms, or any failed request, returns an empty list with the reason in the
log. Callers must read that as "not available", never as "no deals".
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from trading.core.logging import logger

TIMEOUT_S = 20.0
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
TICKERS_MAX_AGE_DAYS = 30

#: Plain words for the 8-K items worth telling the owner about.
ITEM_LABELS: dict[str, str] = {
    "1.01": "signed a material agreement",
    "1.02": "ended a material agreement",
    "1.03": "bankruptcy filing",
    "1.05": "cybersecurity incident",
    "2.01": "completed a purchase or sale of a business",
    "2.02": "published results",
    "2.03": "took on new debt",
    "2.05": "restructuring costs",
    "2.06": "wrote down assets",
    "3.01": "delisting notice",
    "3.02": "sold shares privately",
    "4.01": "changed its auditor",
    "4.02": "says past accounts can't be relied on",
    "5.01": "change of control",
    "5.02": "management or board change",
    "7.01": "investor update",
    "8.01": "other company news",
}
#: Items that can change the reason to own the stock.
BIG_ITEMS = frozenset(
    {"1.01", "1.02", "1.03", "1.05", "2.01", "2.02", "2.06", "3.01", "4.02", "5.01"}
)
#: Items whose text is worth reading for partners and deals.
DEAL_ITEMS = ("1.01", "1.02", "2.01", "4.02", "2.06")
FORMS = frozenset(
    {"8-K", "10-K", "10-Q", "6-K", "20-F", "40-F", "424B5", "S-3", "NT 10-K", "NT 10-Q"}
)

GetFn = Callable[[str], str]


def configured() -> bool:
    """True once the owner has given the SEC a contact to show."""
    return bool(os.getenv("SEC_USER_AGENT", "").strip())


def _get(url: str) -> str:
    import httpx

    resp = httpx.get(
        url,
        headers={
            "User-Agent": os.environ["SEC_USER_AGENT"].strip(),
            "Accept-Encoding": "gzip",
        },
        timeout=TIMEOUT_S,
        follow_redirects=True,
    )
    resp.raise_for_status()
    time.sleep(0.12)  # the SEC's limit is ten requests a second
    return resp.text


def _tickers(cache_dir: Path, get: GetFn) -> dict[str, int]:
    """Ticker -> company number, cached on disk for a month."""
    path = Path(cache_dir) / "sec_tickers.json"
    try:
        if time.time() - path.stat().st_mtime < TICKERS_MAX_AGE_DAYS * 86400:
            return {str(k): int(v) for k, v in json.loads(path.read_text()).items()}
    except (OSError, ValueError):
        pass
    rows = json.loads(get(TICKERS_URL))
    table = {str(r["ticker"]).upper(): int(r["cik_str"]) for r in rows.values()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table))
    return table


def recent_filings(
    symbol: str,
    *,
    cache_dir: Path,
    since_days: int = 180,
    today: date | None = None,
    get: GetFn | None = None,
) -> list[dict[str, Any]]:
    """Company filings, newest first: form, date, 8-K items and a link."""
    if get is None and not configured():
        return []
    get = get or _get
    today = today or datetime.now(tz=timezone.utc).date()
    log = logger.bind(component="sec", symbol=symbol)
    try:
        table = _tickers(cache_dir, get)
        cik = table.get(symbol.upper()) or table.get(symbol.upper().replace(".", "-"))
        if not cik:
            log.info("no SEC company number for this ticker")
            return []
        listing = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
        recent = listing["filings"]["recent"]
    except Exception as exc:
        log.warning(f"SEC filings unavailable: {exc!r}")
        return []
    out: list[dict[str, Any]] = []
    cutoff = (today - timedelta(days=since_days)).isoformat()
    for form, filed, items, accession, document in zip(
        recent["form"],
        recent["filingDate"],
        recent["items"],
        recent["accessionNumber"],
        recent["primaryDocument"],
        strict=False,
    ):
        if filed < cutoff or form not in FORMS:
            continue
        codes = [c.strip() for c in str(items or "").split(",") if c.strip() in ITEM_LABELS]
        out.append(
            {
                "symbol": symbol.upper(),
                "id": accession,
                "form": form,
                "date": filed,
                "items": codes,
                "url": (
                    f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                    f"{accession.replace('-', '')}/{document}"
                ),
            }
        )
    return sorted(out, key=lambda r: r["date"], reverse=True)


def _plain_text(markup: str) -> str:
    text = re.sub(r"(?is)<(script|style|ix:header)\b.*?</\1>", " ", markup)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return re.sub(r"\s+", " ", text).strip()


def item_section(markup: str, code: str, limit: int = 1_800) -> str:
    """The words under one 8-K item, or '' when the heading is not found."""
    text = _plain_text(markup)
    start = re.search(rf"item\s*{re.escape(code)}\b[.\s:]*", text, re.IGNORECASE)
    if not start:
        return ""
    rest = text[start.end() :]
    end = re.search(r"item\s*\d\.\d\d\b|signatures?\s+pursuant", rest, re.IGNORECASE)
    return rest[: end.start() if end else None].strip()[:limit]


def deal_texts(
    filings: list[dict[str, Any]], *, limit: int = 3, get: GetFn | None = None
) -> list[dict[str, Any]]:
    """What the company's latest agreements say, in its own filed words."""
    get = get or _get
    out: list[dict[str, Any]] = []
    for filing in filings:
        codes = [c for c in DEAL_ITEMS if c in filing["items"]]
        if not codes or filing["form"] != "8-K":
            continue
        if len(out) >= limit:
            break
        try:
            markup = get(filing["url"])
        except Exception as exc:
            logger.bind(component="sec", symbol=filing["symbol"]).warning(
                f"filing text unavailable: {exc!r}"
            )
            continue
        for code in codes:
            text = item_section(markup, code)
            if text:
                out.append({**filing, "item": code, "label": ITEM_LABELS[code], "text": text})
    return out


_SHARE_OF_SALES = re.compile(
    r"customers?\b.*\d+\s?%.*\b(revenue|sales)\b|\b(revenue|sales)\b.*\bcustomers?\b.*\d+\s?%",
    re.IGNORECASE,
)


def customer_sentences(filings: list[dict[str, Any]], *, get: GetFn | None = None) -> list[str]:
    """Sentences on customer concentration from the latest annual report.

    The plainest measure of who the business really depends on, and a figure
    no news feed carries.
    """
    annual = next((f for f in filings if f["form"] in ("10-K", "20-F", "40-F")), None)
    if annual is None:
        return []
    try:
        text = _plain_text((get or _get)(annual["url"]))
    except Exception as exc:
        logger.bind(component="sec", symbol=annual["symbol"]).warning(
            f"annual report unavailable: {exc!r}"
        )
        return []
    found: list[str] = []
    # "the U.S. Government" is one customer, not the end of a sentence.
    for sentence in re.split(r"(?<![A-Z]\.)(?<=[.;])\s+(?=[A-Z])", text):
        if len(sentence) <= 400 and _SHARE_OF_SALES.search(sentence) and sentence not in found:
            found.append(sentence)
        if len(found) >= 5:
            break
    return found
