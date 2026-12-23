"""Tests for marksights.ingest.news, above all that analyst views never get through."""

import datetime as dt

import pytest

from marksights.ingest import news


@pytest.mark.parametrize(
    "headline",
    [
        "Goldman upgrades Apple to Buy",
        "Morgan Stanley downgraded Tesla",
        "Apple price target raised to $250 at JPMorgan",
        "Wedbush lifts Nvidia target on AI demand",
        "Barclays initiates coverage of Uber",
        "Citi reiterates Neutral on Ford",
        "Microsoft rated Overweight at KeyBanc",
        "Is Pfizer a Strong Buy now?",
        "What analysts think of Boeing",
        "Netflix beats earnings estimates",
        "Nike misses Wall Street expectations",
        "Consensus sees 12% growth for Amazon",
        "Intel PT cut at Bernstein",
        "Zacks Industry Outlook highlights Chevron",
    ],
)
def test_analyst_views_are_caught(headline):
    assert news.mentions_analyst_view(headline)


@pytest.mark.parametrize(
    "headline",
    [
        "Apple opens new store in Mumbai",
        "Target reports holiday sales growth",
        "Pfizer to buy Metsera for $4.9 billion",
        "Boeing workers vote to end strike",
        "Fed holds rates steady",
        "Microsoft raises quarterly dividend",
        "Ford recalls 300,000 trucks",
        "Tesla to sell Shanghai-built cars in Europe",
    ],
)
def test_ordinary_news_is_kept(headline):
    assert not news.mentions_analyst_view(headline)


def test_parse_drops_views_found_in_the_summary():
    stories = [
        {"id": 1, "datetime": 1700000000, "headline": "Apple opens store", "summary": "In Mumbai."},
        {"id": 2, "datetime": 1700000000, "headline": "Apple news", "summary": "UBS upgraded it."},
        {"id": 3, "datetime": 0, "headline": "No date", "summary": ""},
    ]
    df = news.parse_news(stories, "AAPL")
    assert list(df["news_id"]) == [1]
    assert df.loc[0, "available_at"] == dt.datetime(2023, 11, 14, 22, 13, 20, tzinfo=dt.UTC)


def test_busy_company_is_fetched_in_smaller_periods():
    """A fake Finnhub with 100 stories a day that never returns more than 250."""

    class FakeFinnhub:
        def get_json(self, url, params):
            first = dt.date.fromisoformat(params["from"])
            last = dt.date.fromisoformat(params["to"])
            days = [first + dt.timedelta(days=n) for n in range((last - first).days + 1)]
            stories = [{"id": day.toordinal() * 1000 + n} for day in days for n in range(100)]
            return stories[-250:]

    stories = news.fetch_news("AAPL", dt.date(2026, 11, 1), dt.date(2026, 11, 30), FakeFinnhub())
    assert len(stories) == 3000
    assert len({story["id"] for story in stories}) == 3000
