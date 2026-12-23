"""S&P 500 membership over time, so backtests avoid survivorship bias.

Survivorship bias: if we only use *today's* 500 companies, every backtest is
run on firms we already know survived and grew. Companies that shrank, were
taken over or went bust are missing, and the model looks smarter than it is.

The fix: start from today's list and walk Wikipedia's "changes" table
backwards in time to rebuild who was in the index on any past date.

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
    changes: columns effective_date (datetime.date), added, removed, removed_name
             (None when that side is blank)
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
            "removed_name": ch["Removed Security"],
        }
    )
    changes = changes.astype(object).where(changes.notna(), None)
    return current, changes


def normalize_ticker(ticker: str) -> str:
    """Convert Wikipedia's ticker style (BRK.B) to the dash style Yahoo and the SEC use (BRK-B)."""
    return ticker.strip().replace(".", "-")


def members_as_of(current: list[str], changes: pd.DataFrame, when: dt.date) -> set[str]:
    """Who was in the index on `when`?

    Start from today's members and undo every change dated after `when`, newest
    first. The order matters for a ticker that left and later came back.
    """
    members = set(current)
    newest_first = changes.sort_values("effective_date", ascending=False, kind="stable")
    for change in newest_first.itertuples(index=False):
        if change.effective_date <= when:
            break
        if pd.notna(change.added):
            members.discard(change.added)
        if pd.notna(change.removed):
            members.add(change.removed)
    return members


def all_tickers_since(current: list[str], changes: pd.DataFrame, start: dt.date) -> set[str]:
    """Every ticker that was a member at ANY point from `start` until today."""
    removed_later = changes.loc[changes["effective_date"] > start, "removed"]
    return set(current) | set(removed_later.dropna())


def save_universe(current: pd.DataFrame, changes: pd.DataFrame, conn) -> None:
    """Replace the stored member list and change log with a fresh download."""
    if len(current) < 450 or changes.empty:
        raise ValueError(f"Expected about 500 members, got {len(current)}. Did the page change?")
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM market.sp500_members")
        cur.executemany(
            "INSERT INTO market.sp500_members (ticker, name, sector, cik) VALUES (%s, %s, %s, %s)",
            [
                (row.ticker, row.name, row.sector, int(row.cik))
                for row in current.itertuples(index=False)
            ],
        )
        cur.execute("DELETE FROM market.sp500_changes")
        cur.executemany(
            "INSERT INTO market.sp500_changes"
            " (effective_date, added, removed, removed_name, available_at)"
            " VALUES (%s, %s, %s, %s, %s)",
            [
                (row.effective_date, row.added, row.removed, row.removed_name, row.effective_date)
                for row in changes.itertuples(index=False)
            ],
        )
    conn.commit()


def load_universe(conn) -> tuple[list[str], pd.DataFrame]:
    """Read back (today's tickers, change log) in the shape the functions above expect."""
    current = [t for (t,) in conn.execute("SELECT ticker FROM market.sp500_members ORDER BY 1")]
    columns = ["effective_date", "added", "removed", "removed_name"]
    rows = conn.execute(
        "SELECT effective_date, added, removed, removed_name FROM market.sp500_changes"
        " ORDER BY effective_date DESC"
    ).fetchall()
    return current, pd.DataFrame(rows, columns=columns, dtype=object)


def refresh(conn) -> None:
    with httpx.Client(timeout=30) as client:
        current, changes = fetch_wikipedia_tables(client)
    current["ticker"] = current["ticker"].map(normalize_ticker)
    for side in ("added", "removed"):
        changes[side] = [None if t is None else normalize_ticker(t) for t in changes[side]]
    save_universe(current, changes, conn)
    print(f"S&P 500: {len(current)} members today, {len(changes)} past changes")
