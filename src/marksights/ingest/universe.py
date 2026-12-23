"""S&P 500 membership over time, so backtests avoid survivorship bias.

Survivorship bias: if we only use *today's* 500 companies, every backtest is
run on firms we already know survived and grew. Companies that shrank, were
taken over or went bust are missing, and the model looks smarter than it is.

The fix: start from today's list and walk Wikipedia's "changes" table
backwards in time to rebuild who was in the index on any past date.

fetch_wikipedia_tables() is PROVIDED (it's plumbing: downloading and tidying
an HTML page). The three functions below it are YOURS TO WRITE:
    pytest tests/test_universe.py -v
Order: normalize_ticker -> members_as_of -> all_tickers_since.

Caveat: Wikipedia's change log is good but not perfect, especially before
~2010. It's a big improvement on today's list; a paid source would be better.
"""

from __future__ import annotations

import datetime as dt
import io

import httpx
import pandas as pd

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# Wikipedia asks automated clients to identify themselves.
USER_AGENT = "Marksights/0.1 (personal research project)"


def fetch_wikipedia_tables(client: httpx.Client) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download the S&P 500 page and return (current, changes).

    current: columns ticker, name, sector, cik   (one row per member today)
    changes: columns effective_date (datetime.date), added, removed
             (added/removed are tickers, or None when that side is blank)
    """
    response = client.get(WIKI_URL, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    response.raise_for_status()
    tables = pd.read_html(io.StringIO(response.text))

    cur = tables[0]
    current = pd.DataFrame(
        {
            "ticker": cur["Symbol"],
            "name": cur["Security"],
            "sector": cur["GICS Sector"],
            "cik": cur["CIK"],
        }
    )

    ch = tables[1]
    # The changes table has two header rows, e.g. ("Added", "Ticker").
    # Flatten them to "Added Ticker", "Effective Date", and so on.
    ch.columns = [
        " ".join(dict.fromkeys(col)) if isinstance(col, tuple) else col for col in ch.columns
    ]
    changes = pd.DataFrame(
        {
            "effective_date": pd.to_datetime(ch["Effective Date"], format="mixed").dt.date,
            "added": ch["Added Ticker"],
            "removed": ch["Removed Ticker"],
        }
    )
    changes = changes.astype(object).where(changes.notna(), None)
    return current, changes


def normalize_ticker(ticker: str) -> str:
    """Convert Wikipedia's ticker style to Yahoo's.

    Wikipedia writes share classes with a dot (BRK.B); Yahoo uses a dash (BRK-B).
    Everything else stays the same.
    """
    raise NotImplementedError


def members_as_of(current: list[str], changes: pd.DataFrame, when: dt.date) -> set[str]:
    """Who was in the index on `when`?

    Start from `current` (today's members). Then undo every change that
    happened AFTER `when`:
      - a ticker that was `added` after `when` was not a member yet -> take it out
      - a ticker that was `removed` after `when` was still a member -> put it back
    A change dated exactly on `when` has already happened, so leave it.
    Skip blanks (None) in added/removed.
    """
    raise NotImplementedError


def all_tickers_since(current: list[str], changes: pd.DataFrame, start: dt.date) -> set[str]:
    """Every ticker that was a member at ANY point from `start` until today.

    This is the list to download prices for. It's today's members plus every
    ticker removed after `start` (they were members for part of the period).
    """
    raise NotImplementedError
