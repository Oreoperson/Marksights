"""SEC EDGAR: company details, filings and reported fundamentals.

Run with:  python -m marksights.ingest.edgar

API docs: https://www.sec.gov/search-filings/edgar-application-programming-interfaces
The SEC allows 10 requests a second and wants a User-Agent with contact details.
"""

from __future__ import annotations

import datetime as dt
import re

import httpx
import pandas as pd
import psycopg

from marksights.config import get_settings
from marksights.ingest import universe
from marksights.ingest.http import JsonClient

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

START = dt.date(2014, 1, 1)  # a year before prices, so 2015 has year-on-year growth
EDGAR_TZ = "America/New_York"

FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A", "8-K", "8-K/A"}
REPORT_FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A"}

# Companies pick different tags for the same idea, revenue above all, so keep the variants.
TAGS = {
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "CostOfRevenue",
    "GrossProfit",
    "OperatingIncomeLoss",
    "NetIncomeLoss",
    "EarningsPerShareBasic",
    "EarningsPerShareDiluted",
    "ResearchAndDevelopmentExpense",
    "InterestExpense",
    "Assets",
    "AssetsCurrent",
    "Liabilities",
    "LiabilitiesCurrent",
    "StockholdersEquity",
    "CashAndCashEquivalentsAtCarryingValue",
    "LongTermDebt",
    "LongTermDebtNoncurrent",
    "NetCashProvidedByUsedInOperatingActivities",
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PaymentsOfDividends",
    "PaymentsForRepurchaseOfCommonStock",
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "EntityCommonStockSharesOutstanding",
}

# Some companies got a new SEC number (CIK) after a merger or a move to a new
# legal home. Their older accounts are still filed under the old number.
PREDECESSORS = {
    "APA": [6769],
    "APO": [1411494],
    "AVGO": [1441634, 1649338],
    "BG": [1144519],
    "BLK": [1364742],
    "CI": [701221],
    "DIS": [1001039],
    "GOOG": [1288776],
    "GOOGL": [1288776],
    "LIN": [884905],  # Praxair
    "MRVL": [1058057],
    "SKYD": [813828],  # Paramount
    "TKO": [1091907],  # WWE
    "VTRS": [1623613],  # Mylan
    "XOM": [34088],
    "XRX": [108772],
}

FILING_COLUMNS = ["accession_no", "cik", "form_type", "period_of_report", "available_at"]
FACT_COLUMNS = [
    "cik", "tag", "unit", "period_start", "period_end", "value",
    "fiscal_year", "fiscal_period", "form", "accession_no", "available_at",
]


def parse_filings(block: dict, cik: int) -> pd.DataFrame:
    """Turn one block of the submissions API (parallel lists) into FILING_COLUMNS.

    The timestamps end in "Z" (UTC), but we read them as New York time. If the
    SEC really means UTC, that makes available_at 4 to 5 hours late, which is
    harmless. The opposite mistake would leak filings to the model early.
    """
    rows = []
    for accession, form, period, accepted in zip(
        block["accessionNumber"],
        block["form"],
        block["reportDate"],
        block["acceptanceDateTime"],
        strict=True,
    ):
        available_at = pd.Timestamp(accepted[:19]).tz_localize(
            EDGAR_TZ, ambiguous=False, nonexistent="shift_forward"
        )
        if form in FORMS and available_at.date() >= START:
            period_date = dt.date.fromisoformat(period) if period else None
            rows.append((accession, cik, form, period_date, available_at))
    return pd.DataFrame(rows, columns=FILING_COLUMNS)


def parse_facts(payload: dict, cik: int) -> pd.DataFrame:
    """Turn a companyfacts payload into FACT_COLUMNS, keeping only TAGS.

    A number appears once per filing that reported it, so restatements are
    separate rows. available_at is the day AFTER the filing date: many reports
    arrive after the market closes, so using the same day would be look-ahead.
    """
    rows = []
    for taxonomy in ("us-gaap", "dei"):
        for tag, fact in payload.get("facts", {}).get(taxonomy, {}).items():
            if tag not in TAGS:
                continue
            for unit, entries in fact["units"].items():
                for entry in entries:
                    filed = dt.date.fromisoformat(entry["filed"])
                    if entry["form"] not in REPORT_FORMS or filed < START:
                        continue
                    start = entry.get("start")
                    rows.append(
                        (
                            cik,
                            tag,
                            unit,
                            dt.date.fromisoformat(start) if start else None,
                            dt.date.fromisoformat(entry["end"]),
                            float(entry["val"]),
                            entry.get("fy"),
                            entry.get("fp"),
                            entry["form"],
                            entry["accn"],
                            filed + dt.timedelta(days=1),
                        )
                    )
    return pd.DataFrame(rows, columns=FACT_COLUMNS, dtype=object)


def _tuples(df: pd.DataFrame) -> list[tuple]:
    return [
        tuple(None if pd.isna(v) else v for v in row)
        for row in df.itertuples(index=False, name=None)
    ]


def save_company(cik: int, ticker: str | None, name: str, sic: str | None, conn) -> None:
    conn.execute(
        "INSERT INTO market.companies (cik, ticker, name, sic) VALUES (%s, %s, %s, %s)"
        " ON CONFLICT (cik) DO UPDATE"
        " SET ticker = EXCLUDED.ticker, name = EXCLUDED.name, sic = EXCLUDED.sic",
        (cik, ticker, name, sic),
    )


def save_filings(df: pd.DataFrame, conn) -> int:
    if df.empty:
        return 0
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO market.filings"
            " (accession_no, cik, form_type, period_of_report, available_at)"
            " VALUES (%s, %s, %s, %s, %s) ON CONFLICT (accession_no) DO NOTHING",
            _tuples(df[FILING_COLUMNS]),
        )
        return cur.rowcount


def save_facts(df: pd.DataFrame, conn) -> int:
    if df.empty:
        return 0
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO market.fundamentals"
            " (cik, tag, unit, period_start, period_end, value,"
            "  fiscal_year, fiscal_period, form, accession_no, available_at)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            _tuples(df[FACT_COLUMNS]),
        )
        return cur.rowcount


def _first_word(name: str) -> str:
    words = re.findall(r"[a-z0-9]+", name.lower().replace("'", "").removeprefix("the "))
    return words[0] if words else ""


def find_companies(
    members: list[tuple[str, int]], changes: pd.DataFrame, sec_tickers: dict
) -> dict[int, str]:
    """Which companies to load, as {cik: ticker}.

    Today's members come with a CIK. Companies that left the index don't, so
    look their ticker up in the SEC's list. Tickers get reused, so accept the
    match only when the company name agrees too.
    """
    companies = {cik: ticker for ticker, cik in sorted(members, reverse=True)}
    listed = {row["ticker"]: (row["cik_str"], row["title"]) for row in sec_tickers.values()}
    for change in changes.itertuples(index=False):
        if change.effective_date <= START or change.removed not in listed:
            continue
        cik, title = listed[change.removed]
        if change.removed_name and _first_word(change.removed_name) == _first_word(title):
            companies.setdefault(cik, change.removed)
    return companies


def _accessions(table: str, cik: int, conn) -> set[str]:
    """Accession numbers already stored for one company."""
    rows = conn.execute(
        f"SELECT DISTINCT accession_no FROM market.{table} WHERE cik = %s", (cik,)
    )
    return {accession for (accession,) in rows}


def with_predecessors(companies: list[tuple[int, str]]) -> list[tuple[int, str | None, str]]:
    """Add the old SEC numbers, as (cik, ticker, name to print).

    Old numbers are saved without a ticker, so that a ticker still leads to
    exactly one company.
    """
    out = [(cik, ticker, ticker) for cik, ticker in companies]
    old = {cik: ticker for _, ticker in companies for cik in PREDECESSORS.get(ticker, [])}
    return out + [(cik, None, f"{ticker} (old SEC number)") for cik, ticker in old.items()]


def update_company(cik: int, ticker: str | None, http: JsonClient, conn) -> tuple[int, int]:
    """Load one company's filings and fundamentals. Returns (new filings, new facts)."""
    info = http.get_json(SUBMISSIONS_URL.format(name=f"CIK{cik:010d}.json"))
    blocks = [info["filings"]["recent"]]
    known = _accessions("filings", cik, conn)
    if not known:  # first load: older filings live in extra files
        for extra in info["filings"]["files"]:
            if dt.date.fromisoformat(extra["filingTo"]) >= START:
                blocks.append(http.get_json(SUBMISSIONS_URL.format(name=extra["name"])))

    filings = pd.concat([parse_filings(block, cik) for block in blocks], ignore_index=True)

    # The facts file is several MB, so only download it when a report is missing
    # from our facts. Retry for 30 days, because the SEC can publish the facts
    # later than the filing, and some amendments never get any.
    have = _accessions("fundamentals", cik, conn)
    retry_after = pd.Timestamp.now(tz=EDGAR_TZ) - pd.Timedelta(days=30)
    needs_facts = not have or any(
        report.form_type in REPORT_FORMS
        and report.accession_no not in have
        and (report.accession_no not in known or report.available_at >= retry_after)
        for report in filings.itertuples(index=False)
    )

    facts = pd.DataFrame(columns=FACT_COLUMNS)
    if needs_facts:
        facts = parse_facts(http.get_json(FACTS_URL.format(cik=cik)), cik)

    save_company(cik, ticker, info["name"], info.get("sic") or None, conn)
    new_filings = save_filings(filings, conn)
    new_facts = save_facts(facts, conn)
    conn.commit()  # all of one company, or none of it
    return new_filings, new_facts


def refresh(conn, limit: int | None = None) -> None:
    agent = get_settings().sec_user_agent
    if "@" not in agent:
        raise RuntimeError(
            'SEC_USER_AGENT in .env needs contact details, like "Marksights you@example.com"'
        )
    members = conn.execute("SELECT ticker, cik FROM market.sp500_members").fetchall()
    if not members:
        raise RuntimeError("The S&P 500 list is empty. Load the universe first.")
    _, changes = universe.load_universe(conn)

    failed = []
    with httpx.Client(timeout=60, headers={"User-Agent": agent}, follow_redirects=True) as client:
        http = JsonClient(client, per_second=8)  # a little under the SEC's limit of 10
        sec_tickers = http.get_json(TICKERS_URL, max_age=dt.timedelta(days=1))
        companies = sorted(find_companies(members, changes, sec_tickers).items(), key=lambda c: c[1])
        companies = with_predecessors(companies[:limit])
        for number, (cik, ticker, label) in enumerate(companies, start=1):
            try:
                filings, facts = update_company(cik, ticker, http, conn)
                result = f"{filings} new filings, {facts} new facts"
            except psycopg.OperationalError:
                raise
            except Exception as error:  # noqa: BLE001 - one bad company must not stop the rest
                conn.rollback()
                failed.append(label)
                result = f"FAILED ({type(error).__name__}: {error})"
            print(f"[{number}/{len(companies)}] {label}: {result}")
    if failed:
        raise RuntimeError(f"{len(failed)} companies failed: {', '.join(failed)}")


def main():
    with psycopg.connect(get_settings().database_url) as conn:
        refresh(conn)


if __name__ == "__main__":
    main()
