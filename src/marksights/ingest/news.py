"""Company news from Finnhub, the raw text for market sentiment.

Run with:  python -m marksights.ingest.news

Docs: https://finnhub.io/docs/api/company-news (free tier: 60 calls a minute, one year back)
"""

from __future__ import annotations

import datetime as dt
import re

import httpx
import pandas as pd
import psycopg

from marksights.config import get_settings
from marksights.ingest.http import JsonClient

URL = "https://finnhub.io/api/v1/company-news"
SOURCE = "finnhub"
FIRST_LOAD = dt.timedelta(days=30)
OVERLAP = dt.timedelta(days=2)

# In our first live run no answer had more than 250 stories, and busy companies sat
# right at that number, so a nearly full answer is treated as cut off.
NEARLY_FULL = 200

NEWS_COLUMNS = [
    "ticker", "news_id", "headline", "summary", "publisher", "url", "source", "available_at",
]

# Hard rule 1: no analyst views in the model. News is full of them ("Goldman
# upgrades Apple"), so any story matching this is never stored. It is
# deliberately broad: losing some ordinary news is better than leaking a rating.
ANALYST_VIEW = re.compile(
    r"""
      \banalysts?\b | \bbrokerages?\b | \bconsensus\b
    | \b(up|down)grad(e|es|ed|ing)\b
    | \b(price|pt|stock)[ -]?(target|objective)s?\b | \btarget\ price\b
    | (?-i:\bPT\b)\s+(cut|raised|lowered|lifted|to|of|\$)
    | \b(raises?|raised|cuts?|lowers?|lowered|lifts?|lifted|hikes?|boosts?|trims?)\b.{0,40}\btargets?\b
    | \b(initiat|reiterat|reaffirm|maintain|resum)\w*\b.{0,60}\b(coverage|rating|buy|sell|hold|neutral)\b
    | \b(over|under)(weight|perform)\w*\b | \b(equal|market)[ -](weight|perform)\w*\b
    | \b(strong|moderate)[ -](buy|sell)\b | \b(buy|sell|hold|neutral)[ -]rat(ing|ed)\b
    | \brat(ed|ing|ings)\b.{0,30}\b(buy|sell|hold|neutral)\b
    | \b(beat|beats|miss|misses|missed|tops?|topped|exceeds?|exceeded)\b.{0,40}\b(estimate|expectation|forecast)s?\b
    | \b(wall\ street|street|eps|earnings|revenue|profit|sales)\b.{0,40}\b(estimate|expectation)s?\b
    | \bestimates\b | \bzacks\b
    """,
    re.IGNORECASE | re.VERBOSE | re.DOTALL,
)


def mentions_analyst_view(text: str) -> bool:
    return ANALYST_VIEW.search(text) is not None


def fetch_news(ticker: str, first: dt.date, last: dt.date, http: JsonClient) -> list[dict]:
    """Every story from `first` to `last`, both included.

    If an answer looks cut off, ask again for each half of the period, down to
    single days. A story returned twice is kept once.
    """
    params = {
        "symbol": ticker.replace("-", "."),  # Finnhub writes BRK.B
        "from": first.isoformat(),
        "to": last.isoformat(),
    }
    stories = http.get_json(URL, params)
    if len(stories) < NEARLY_FULL or first >= last:
        return stories
    middle = first + (last - first) // 2
    halves = fetch_news(ticker, first, middle, http) + fetch_news(
        ticker, middle + dt.timedelta(days=1), last, http
    )
    return list({story["id"]: story for story in stories + halves}.values())


def parse_news(payload: list[dict], ticker: str) -> pd.DataFrame:
    """Turn Finnhub's list of stories into NEWS_COLUMNS, without analyst views."""
    rows = []
    for story in payload:
        headline = (story.get("headline") or "").strip()
        summary = (story.get("summary") or "").strip()
        if not headline or not story.get("datetime"):
            continue
        if mentions_analyst_view(f"{headline}\n{summary}"):
            continue
        rows.append(
            (
                ticker,
                story["id"],
                headline,
                summary or None,
                story.get("source"),
                story.get("url"),
                SOURCE,
                dt.datetime.fromtimestamp(story["datetime"], tz=dt.UTC),
            )
        )
    return pd.DataFrame(rows, columns=NEWS_COLUMNS, dtype=object)


def save_news(df: pd.DataFrame, conn) -> int:
    if df.empty:
        return 0
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO market.news"
            " (ticker, news_id, headline, summary, publisher, url, source, available_at)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"
            " ON CONFLICT (ticker, news_id, source) DO NOTHING",
            list(df[NEWS_COLUMNS].itertuples(index=False, name=None)),
        )
        inserted = cur.rowcount
    conn.commit()
    return inserted


def refresh(conn, limit: int | None = None, days: int | None = None) -> None:
    """Fetch what is new for each member, or the last `days` days again if given."""
    key = get_settings().finnhub_api_key
    if not key:
        print("Skipped: no FINNHUB_API_KEY in .env")
        return
    tickers = [t for (t,) in conn.execute("SELECT ticker FROM market.sp500_members ORDER BY 1")]
    if not tickers:
        raise RuntimeError("The S&P 500 list is empty. Load the universe first.")
    tickers = tickers[:limit]
    latest = dict(conn.execute("SELECT ticker, max(available_at)::date FROM market.news GROUP BY 1"))
    today = dt.datetime.now(tz=dt.UTC).date()

    failed = []
    # The key goes in a header, not the URL, so error messages can't show it.
    with httpx.Client(timeout=30, headers={"X-Finnhub-Token": key}) as client:
        http = JsonClient(client, per_second=0.9)
        for number, ticker in enumerate(tickers, start=1):
            if days is not None:
                since = today - dt.timedelta(days=days)
            elif ticker in latest:
                since = latest[ticker] - OVERLAP
            else:
                since = today - FIRST_LOAD
            try:
                payload = fetch_news(ticker, since, today, http)
                kept = parse_news(payload, ticker)
                new = save_news(kept, conn)
                result = f"{len(payload)} stories, {len(kept)} without analyst views, {new} new"
            except httpx.HTTPStatusError as error:
                if error.response.status_code in (401, 403):
                    raise RuntimeError("Finnhub refused the key. Check FINNHUB_API_KEY.") from None
                failed.append(ticker)
                result = f"FAILED (HTTP {error.response.status_code})"
            except httpx.TransportError as error:
                failed.append(ticker)
                result = f"FAILED ({type(error).__name__})"
            print(f"[{number}/{len(tickers)}] {ticker}: {result}")
    if failed:
        raise RuntimeError(f"{len(failed)} tickers failed: {', '.join(failed)}")


def main():
    with psycopg.connect(get_settings().database_url) as conn:
        refresh(conn)


if __name__ == "__main__":
    main()
