"""Free news on what the owner holds (runtime/holdings_news.py)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from trading.runtime import holdings_news as hn

#: A Tuesday, 11:00 in Zurich: after the first digest slot, before the second.
NOW = datetime(2026, 12, 29, 10, tzinfo=timezone.utc)
QUOTES = {
    "NVDA": {"last": 150.0, "day": -0.06, "when": "today", "off_high": -0.32},
    "AVAV": {"last": 200.0, "day": 0.01, "when": "today", "off_high": -0.02},
    "QNT": {"last": 30.0, "day": 0.0, "when": "today", "off_high": -0.40},
    "SPY": {"last": 720.0, "day": -0.011, "when": "today", "off_high": -0.05},
}


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVENT_WATCH_TZ", "Europe/Zurich")
    monkeypatch.delenv("HOLDINGS_NEWS_DIGEST_HOURS", raising=False)
    monkeypatch.setattr("trading.runtime.event_watch._in_quiet_hours", lambda now: False)


def story(title: str, source: str = "Reuters", hours: float = 2, **extra: str) -> dict[str, str]:
    return {
        "title": title,
        "source": source,
        "summary": "",
        "url": "https://example.com/a",
        "published": (NOW - timedelta(hours=hours)).isoformat(),
        **extra,
    }


def scan(state: Path, feed: dict[str, list[dict[str, str]]], **kw: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "holdings": {"NVDA": 134.85, "AVAV": 127.37},
        "watchlist": ["NVDA", "QNT"],
        "news": lambda s, name: [{**i, "symbol": s} for i in feed.get(s, [])],
        "filings": lambda s: [],
        "quotes": lambda symbols: {s: QUOTES[s] for s in [*symbols, "SPY"]},
        "next_results": lambda s: "2027-01-06" if s == "NVDA" else None,
        "now": NOW,
        **kw,
    }
    return hn.run_holdings_news(state, **args)


@pytest.mark.parametrize(
    ("title", "label"),
    [
        ("Nvidia beats estimates as quarterly revenue jumps", "📊 Results"),
        ("Nvidia signs supply agreement with Samsung", "🤝 Deal"),
        ("US antitrust probe into Nvidia widens", "⚖️ Legal"),
        ("AeroVironment CFO resigns", "👤 Management"),
        ("Nvidia shares tumble after export news", "📉 Price move"),
        ("Short seller calls AeroVironment accounts a fraud", "⚠️ Accounting"),
    ],
)
def test_it_says_what_kind_of_story_it_is(title: str, label: str) -> None:
    assert hn.classify(title)[0] == label


@pytest.mark.parametrize(
    "title",
    [
        "Is it too late to buy Nvidia stock?",
        "3 AI stocks to buy in 2027",
        "Smith Wealth Advisors LLC acquires 1,200 shares of Nvidia",
        "If you had invested $1,000 in Nvidia ten years ago",
        "Nvidia vs. AMD: which is better?",
    ],
)
def test_filler_is_thrown_out(title: str) -> None:
    assert hn.classify(title) == ("", 0)


def test_the_morning_digest_has_price_gain_and_stories(tmp_path: Path) -> None:
    feed = {
        "NVDA": [
            story("Nvidia signs supply agreement with Samsung", summary="A deal to 2030."),
            story("Nvidia signs a supply agreement with Samsung", "Bloomberg"),
        ]
    }
    out = scan(tmp_path, feed)
    assert out["send"] == "digest"
    text = hn.format_news(out)
    assert "*NVDA* $150.00 · -6.0% today · you +11.2% · 32% below its high · results in 8d" in text
    assert "🤝 Deal · [Nvidia signs supply agreement with Samsung](https://example.com/a)" in text
    assert "A deal to 2030." in text and "+1 more" in text
    assert "*AVAV* $200.00" in text and "nothing new" in text
    assert "S&P 500 -1.1% today" in text
    assert "QNT -40%" in text and "nothing to approve" in text


def test_a_story_is_told_once(tmp_path: Path) -> None:
    feed = {"NVDA": [story("Nvidia signs supply agreement with Samsung")]}
    assert scan(tmp_path, feed)["send"] == "digest"
    later = scan(tmp_path, feed, now=NOW + timedelta(hours=1))
    assert later["send"] is None and later["stories"] == []


def test_small_news_waits_for_the_digest_and_big_news_does_not(tmp_path: Path) -> None:
    scan(tmp_path, {})
    small = {"NVDA": [story("Nvidia launches a new driver")]}
    assert scan(tmp_path, small, now=NOW + timedelta(hours=1))["send"] is None
    same = "Nvidia CEO Jensen Huang steps down"
    big = {"NVDA": [story(same, s) for s in ("Reuters", "Bloomberg", "CNBC")]}
    out = scan(tmp_path, big, now=NOW + timedelta(hours=2))
    assert out["send"] == "alert"
    text = hn.format_news(out)
    assert "Big news" in text and "steps down" in text
    assert "new driver" not in text and "AVAV" not in text
    digest = scan(tmp_path, {}, now=NOW + timedelta(hours=5))
    assert digest["send"] == "digest" and "new driver" in hn.format_news(digest)


def test_only_big_news_counts_for_the_watchlist(tmp_path: Path) -> None:
    small = scan(tmp_path, {"QNT": [story("Quantinuum launches a new tool")]})
    assert "Quantinuum" not in hn.format_news(small)
    same = "Quantinuum wins contract worth $2bn"
    big = {"QNT": [story(same, s) for s in ("Reuters", "Bloomberg", "CNBC")]}
    out = scan(tmp_path, big, now=NOW + timedelta(hours=1))
    assert out["send"] == "alert" and "Watchlist, big news only" in hn.format_news(out)


def test_quiet_hours_hold_everything(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("trading.runtime.event_watch._in_quiet_hours", lambda now: True)
    same = "Nvidia CEO Jensen Huang steps down"
    feed = {"NVDA": [story(same, s) for s in ("Reuters", "Bloomberg", "CNBC")]}
    assert scan(tmp_path, feed)["send"] is None
    assert scan(tmp_path, {}, force=True)["send"] == "digest"


def test_a_big_filing_goes_out_in_plain_words(tmp_path: Path) -> None:
    filing = {
        "symbol": "AVAV",
        "id": "1",
        "form": "8-K",
        "date": "2026-12-29",
        "items": ["1.01"],
        "url": "https://www.sec.gov/x",
        "text": "Entered into a credit agreement with Bank of America.",
    }
    scan(tmp_path, {})
    out = scan(
        tmp_path,
        {},
        filings=lambda s: [filing] if s == "AVAV" else [],
        now=NOW + timedelta(hours=1),
    )
    text = hn.format_news(out)
    assert out["send"] == "alert"
    assert "8-K: signed a material agreement" in text and "credit agreement" in text
    assert hn.filing_story({**filing, "items": ["7.01"]}) is None


def test_one_dead_feed_does_not_silence_the_rest(tmp_path: Path) -> None:
    def news(symbol: str, name: str | None) -> list[dict[str, str]]:
        if symbol == "NVDA":
            raise ConnectionError
        return [{**story("AeroVironment wins Army contract"), "symbol": symbol}]

    text = hn.format_news(scan(tmp_path, {}, news=news))
    assert "wins Army contract" in text and "no news feed for NVDA" in text


def test_news_command_reads_from_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "has not run" in hn.format_recent(tmp_path, now=NOW)
    monkeypatch.setattr(
        "trading.agents.conviction.live_positions", lambda s: {"NVDA": 134.85, "AVAV": 127.37}
    )
    scan(tmp_path, {"NVDA": [story("Nvidia signs supply agreement with Samsung")]})
    text = hn.format_recent(tmp_path, now=NOW + timedelta(hours=3))
    assert "Samsung" in text and "Last scan 3h ago" in text


def test_it_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    assert hn.enabled()
    monkeypatch.setenv("HOLDINGS_NEWS_ENABLED", "false")
    assert not hn.enabled()
