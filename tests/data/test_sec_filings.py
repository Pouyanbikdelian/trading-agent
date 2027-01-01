"""SEC filings: off without a contact, and read for what was really signed."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from trading.data import sec_filings as sec

TODAY = date(2026, 12, 31)
LISTING = {
    "filings": {
        "recent": {
            "form": ["8-K", "4", "8-K", "10-K", "8-K"],
            "filingDate": ["2026-11-04", "2026-11-03", "2026-10-01", "2026-06-25", "2024-01-01"],
            "items": ["1.01,2.03,9.01", "", "7.01", "", "1.01"],
            "accessionNumber": ["0001-26-1", "0001-26-2", "0001-26-3", "0001-26-4", "0001-24-5"],
            "primaryDocument": ["a.htm", "b.xml", "c.htm", "k.htm", "e.htm"],
        }
    }
}
EIGHT_K = (
    "<html><style>x{}</style><p>Item 1.01&nbsp; Entry into a Material Definitive Agreement.</p>"
    "<p>On November 4, 2026 the Company entered into a credit agreement with Bank of America.</p>"
    "<p>Item 2.03 Creation of a Direct Financial Obligation</p><p>See above.</p></html>"
)
TEN_K = (
    "<p>We sell drones. Sales to our largest customer, the U.S. Army, were 41% of revenue in "
    "fiscal 2026. We have offices in Virginia.</p>"
)


def get(url: str) -> str:
    if "company_tickers" in url:
        return json.dumps({"0": {"ticker": "AVAV", "cik_str": 1368622, "title": "x"}})
    if "submissions" in url:
        assert url.endswith("CIK0001368622.json")
        return json.dumps(LISTING)
    return TEN_K if url.endswith("k.htm") else EIGHT_K


def test_off_until_the_owner_names_a_contact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    assert not sec.configured()
    assert sec.recent_filings("AVAV", cache_dir=tmp_path) == []


def test_recent_filings_keep_what_matters(tmp_path: Path) -> None:
    got = sec.recent_filings("AVAV", cache_dir=tmp_path, since_days=400, today=TODAY, get=get)
    assert [(f["form"], f["date"], f["items"]) for f in got] == [
        ("8-K", "2026-11-04", ["1.01", "2.03"]),
        ("8-K", "2026-10-01", ["7.01"]),
        ("10-K", "2026-06-25", []),
    ]
    assert got[0]["url"].endswith("/data/1368622/0001261/a.htm")


def test_a_company_without_us_filings_is_empty_not_an_error(tmp_path: Path) -> None:
    assert sec.recent_filings("SAMSUNG", cache_dir=tmp_path, today=TODAY, get=get) == []


def test_the_text_shows_a_bank_loan_is_not_a_customer(tmp_path: Path) -> None:
    filings = sec.recent_filings("AVAV", cache_dir=tmp_path, since_days=400, today=TODAY, get=get)
    texts = sec.deal_texts(filings, get=get)
    assert len(texts) == 1 and texts[0]["item"] == "1.01"
    assert "credit agreement with Bank of America" in texts[0]["text"]
    assert "See above" not in texts[0]["text"]


def test_customer_concentration_comes_from_the_annual_report(tmp_path: Path) -> None:
    filings = sec.recent_filings("AVAV", cache_dir=tmp_path, since_days=400, today=TODAY, get=get)
    got = sec.customer_sentences(filings, get=get)
    assert len(got) == 1 and "41% of revenue" in got[0]


def test_a_refused_request_is_empty(tmp_path: Path) -> None:
    def refuse(url: str) -> str:
        raise PermissionError("403")

    assert sec.recent_filings("AVAV", cache_dir=tmp_path, today=TODAY, get=refuse) == []
