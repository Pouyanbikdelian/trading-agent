"""Free company news: only stories that name the company."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from trading.data.company_news import aliases, company_news, mentions

NOW = datetime(2026, 12, 29, 10, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("symbol", "name", "expected"),
    [
        ("NVDA", "NVIDIA Corporation", ("NVIDIA",)),
        ("GOOG", "Alphabet Inc.", ("Google", "Alphabet")),
        ("NEE", "NextEra Energy, Inc.", ("NextEra Energy", "NextEra")),
        ("AEP", "American Electric Power Company, Inc.", ("American Electric Power",)),
        ("GD", "General Dynamics Corporation", ("General Dynamics",)),
    ],
)
def test_brand_names(symbol: str, name: str, expected: tuple[str, ...]) -> None:
    assert aliases(symbol, name) == expected


def test_a_ticker_that_is_a_word_needs_ticker_context() -> None:
    names = aliases("NOW", "ServiceNow, Inc.")
    assert mentions("ServiceNow wins a contract", names, "NOW")
    assert mentions("Shares of (NOW) fall", names, "NOW")
    assert not mentions("Buy these three stocks NOW", names, "NOW")


@pytest.mark.parametrize(
    ("symbol", "name", "text", "named"),
    [
        # The legal name is in capitals and no headline is (found by this test).
        ("NVDA", "NVIDIA Corporation", "Nvidia falls after export news", True),
        ("NKE", "NIKE, Inc.", "Nike cuts its outlook", True),
        ("UPS", "United Parcel Service, Inc.", "UPS raises prices", True),
        ("UPS", "United Parcel Service, Inc.", "The ups and downs of chip stocks", False),
    ],
)
def test_capitals(symbol: str, name: str, text: str, named: bool) -> None:
    assert mentions(text, aliases(symbol, name), symbol) is named


def item(title: str, hours: float, **extra: str) -> dict[str, str]:
    return {
        "title": title,
        "source": "Reuters",
        "url": "https://example.com",
        "published": (NOW - timedelta(hours=hours)).isoformat(),
        **extra,
    }


def test_old_undated_and_unrelated_stories_are_dropped() -> None:
    queries: list[str] = []

    def google(symbol: str, query: str) -> list[dict[str, str]]:
        queries.append(query)
        return [
            item("Nvidia signs a deal", 3),
            item("Nvidia signed a deal last month", 900),
            item("Markets fall on rate fears", 1),
            {**item("Nvidia, undated", 1), "published": ""},
        ]

    got = company_news(
        "NVDA",
        "NVIDIA Corporation",
        max_age_hours=36,
        now=NOW,
        yahoo=lambda s, h: [item("Chip stocks slide", 1, summary="Nvidia led the fall.")],
        google=google,
    )
    assert [g["title"] for g in got] == ["Chip stocks slide", "Nvidia signs a deal"]
    assert queries == ['"NVIDIA" stock when:2d']


def test_one_failed_feed_leaves_the_other() -> None:
    def down(symbol: str, hours: float) -> list[dict[str, str]]:
        raise ConnectionError

    got = company_news(
        "NVDA",
        "NVIDIA Corporation",
        max_age_hours=36,
        now=NOW,
        yahoo=down,
        google=lambda s, q: [item("Nvidia signs a deal", 3)],
    )
    assert len(got) == 1
