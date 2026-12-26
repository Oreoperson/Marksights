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
import re

import httpx
import pandas as pd

MEMBERS_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
CHANGES_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"

# Wikipedia asks automated clients to identify themselves.
USER_AGENT = "Marksights/0.1 (personal research project)"


def _find_table(html: str, needed: set[str], page: str) -> pd.DataFrame:
    """The first table on the page that has all the needed columns.

    Tables are found by heading, not position, so an extra table on the page
    does no harm and a real change gives a clear error.
    """
    seen = []
    for table in pd.read_html(io.StringIO(html)):
        # Two header rows, e.g. ("Added", "Ticker"), are flattened to "Added Ticker".
        table.columns = [
            " ".join(dict.fromkeys(str(part) for part in col)) if isinstance(col, tuple) else col
            for col in table.columns
        ]
        if needed <= set(table.columns):
            return table
        seen.append(list(table.columns))
    raise ValueError(f"No table with columns {sorted(needed)} on {page}. Found: {seen}")


def _clean(column: pd.Series) -> list[str | None]:
    """Text cells without footnote marks like [5], and None where the cell is blank."""
    cells = [None if pd.isna(v) else re.sub(r"\[.*?\]", "", str(v)).strip() for v in column]
    return [cell or None for cell in cells]


def fetch_wikipedia_tables(client: httpx.Client) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download both S&P 500 pages and return (current, changes).

    current: columns ticker, name, sector, cik, added_on   (one row per member today)
    changes: columns effective_date (datetime.date), added, removed, removed_name
             (None when that side is blank)
    """
    html = {}
    for url in (MEMBERS_URL, CHANGES_URL):
        response = client.get(url, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
        response.raise_for_status()
        html[url] = response.text

    needed = {"Symbol", "Security", "GICS Sector", "CIK"}
    cur = _find_table(html[MEMBERS_URL], needed, MEMBERS_URL)
    current = pd.DataFrame(
        {
            "ticker": _clean(cur["Symbol"]),
            "name": _clean(cur["Security"]),
            "sector": _clean(cur["GICS Sector"]),
            "cik": cur["CIK"],
        }
    )
    joined = _clean(cur["Date added"]) if "Date added" in cur else None
    current["added_on"] = pd.to_datetime(
        pd.Series(joined, index=cur.index, dtype=object), format="%Y-%m-%d", errors="coerce"
    )

    needed = {"Effective Date", "Added Ticker", "Removed Ticker", "Removed Security"}
    ch = _find_table(html[CHANGES_URL], needed, CHANGES_URL)
    dates = pd.to_datetime(
        pd.Series(_clean(ch["Effective Date"])), format="%B %d, %Y", errors="coerce"
    )
    changes = pd.DataFrame(
        {
            "effective_date": dates.dt.date,
            "added": _clean(ch["Added Ticker"]),
            "removed": _clean(ch["Removed Ticker"]),
            "removed_name": _clean(ch["Removed Security"]),
        },
        dtype=object,
    )
    unreadable = dates.isna()
    if unreadable.any():
        print(f"Skipped {unreadable.sum()} index changes with an unreadable date")
    return current, changes[~unreadable].reset_index(drop=True)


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


def left_index_on(current: list[str], changes: pd.DataFrame) -> dict[str, dt.date]:
    """The last day each former member left the index. Today's members are not in it."""
    former = changes.dropna(subset=["removed"])
    former = former[~former["removed"].isin(current)]
    return former.groupby("removed")["effective_date"].max().to_dict()


def save_universe(current: pd.DataFrame, changes: pd.DataFrame, conn) -> None:
    """Replace the stored member list and change log with a fresh download."""
    if len(current) < 450 or changes.empty:
        raise ValueError(f"Expected about 500 members, got {len(current)}. Did the page change?")
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM market.sp500_members")
        cur.executemany(
            "INSERT INTO market.sp500_members (ticker, name, sector, cik, added_on)"
            " VALUES (%s, %s, %s, %s, %s)",
            [
                (
                    row.ticker,
                    row.name,
                    row.sector,
                    int(row.cik),
                    None if pd.isna(row.added_on) else row.added_on.date(),
                )
                for row in current.itertuples(index=False)
            ],
        )
        cur.execute("DELETE FROM market.sp500_changes")
        cur.executemany(
            "INSERT INTO market.sp500_changes"
            " (effective_date, added, removed, removed_name, available_at)"
            " VALUES (%s, %s, %s, %s, %s)",
            [
                # A blank can be NaN here, which Postgres would store as the text "NaN".
                (day, *(None if pd.isna(v) else v for v in names), day)
                for day, *names in changes[
                    ["effective_date", "added", "removed", "removed_name"]
                ].itertuples(index=False)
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
