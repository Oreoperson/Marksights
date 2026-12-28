"""Insider trades: what directors, officers and large shareholders bought and sold.

Run with:  python -m marksights.ingest.insiders

They must report a trade to the SEC within two business days, on Form 4 (a few go on
Form 5 after the year ends). There are two sources, and both are needed:

1. Quarterly files with every form, back to 2006. They come out after the quarter ends.
   https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets
2. The forms themselves, one small XML file each, for the days since the last quarterly file.

Only trades on the open market are kept (codes P and S). Share awards, option exercises,
gifts and shares withheld for tax say little about what an insider thinks.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from urllib.parse import urljoin

import httpx
import pandas as pd
import psycopg

from marksights.config import get_settings
from marksights.ingest.edgar import SUBMISSIONS_URL
from marksights.ingest.http import JsonClient

PAGE = "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"
FORM_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{name}"

FIRST_QUARTER = "2012q1"  # four years before the first prediction, to learn people's habits
FORMS = {"4", "4/A", "5", "5/A"}
CODES = {"P", "S"}
A_DAY = dt.timedelta(days=1)

FILING_COLUMNS = [
    "accession_no", "cik", "owner_cik", "is_director", "is_officer", "is_ten_percent",
    "form_type", "available_at",
]
TRADE_COLUMNS = ["accession_no", "line", "code", "trade_date", "shares", "price", "available_at"]


# ---------------------------------------------------------------------------
# The quarterly files
# ---------------------------------------------------------------------------


def find_quarters(page: str) -> dict[str, str]:
    """The quarterly files linked on the SEC's page, as {'2026q3': address}, oldest first.

    The addresses are read from the page because the SEC has moved new files to another folder.
    """
    links = re.findall(r"""href=["']([^"']*?(\d{4}q[1-4])_form345\.zip)["']""", page, re.IGNORECASE)
    return {quarter.lower(): urljoin(PAGE, link) for link, quarter in sorted(links, key=lambda x: x[1])}


def quarter_end(quarter: str) -> dt.date:
    return pd.Period(quarter.upper(), freq="Q").end_time.date()


def _read_table(archive: zipfile.ZipFile, table: str, columns: list[str]) -> pd.DataFrame:
    name = next(n for n in archive.namelist() if re.search(rf"(^|/){table}\.\w+$", n, re.IGNORECASE))
    with archive.open(name) as file:
        return pd.read_csv(
            file,
            sep="\t",
            dtype=str,
            usecols=columns,
            quoting=csv.QUOTE_NONE,  # a lone " in a name would otherwise swallow many lines
            on_bad_lines="warn",
            keep_default_na=False,
        )


def parse_quarter(content: bytes, ciks: set[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read one quarterly zip. Returns (filings, trades) for these companies."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        forms = _read_table(
            archive, "SUBMISSION", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"]
        )
        owners = _read_table(
            archive, "REPORTINGOWNER", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"]
        )
        trades = _read_table(
            archive,
            "NONDERIV_TRANS",
            ["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "TRANS_DATE", "TRANS_CODE",
             "TRANS_SHARES", "TRANS_PRICEPERSHARE"],
        )

    forms["cik"] = pd.to_numeric(forms["ISSUERCIK"], errors="coerce")
    forms = forms[forms["cik"].isin(ciks) & forms["DOCUMENT_TYPE"].isin(FORMS)]
    forms = forms.drop_duplicates("ACCESSION_NUMBER")

    owners = owners[owners["ACCESSION_NUMBER"].isin(forms["ACCESSION_NUMBER"])].copy()
    role = owners["RPTOWNER_RELATIONSHIP"].str.upper().str.replace(r"[^A-Z]", "", regex=True)
    owners["is_director"] = role.str.contains("DIRECTOR")
    owners["is_officer"] = role.str.contains("OFFICER")
    owners["is_ten_percent"] = role.str.contains("TENPERCENT")
    owners["owner_cik"] = pd.to_numeric(owners["RPTOWNERCIK"], errors="coerce")
    owners = _main_owner(owners.dropna(subset=["owner_cik"]), "ACCESSION_NUMBER")

    filings = forms.merge(owners, on="ACCESSION_NUMBER").rename(
        columns={"ACCESSION_NUMBER": "accession_no", "DOCUMENT_TYPE": "form_type"}
    )
    # Forms can arrive after the market closes, so they count from the next day.
    filings["available_at"] = (
        pd.to_datetime(filings["FILING_DATE"], format="%d-%b-%Y") + A_DAY
    ).dt.date
    filings = filings.astype({"cik": int, "owner_cik": int})

    trades = trades[trades["TRANS_CODE"].isin(CODES)].rename(
        columns={"ACCESSION_NUMBER": "accession_no", "TRANS_CODE": "code"}
    )
    trades = trades.merge(filings[["accession_no", "available_at"]], on="accession_no")
    trades["trade_date"] = pd.to_datetime(trades["TRANS_DATE"], format="%d-%b-%Y", errors="coerce")
    trades["shares"] = pd.to_numeric(trades["TRANS_SHARES"], errors="coerce")
    trades["price"] = pd.to_numeric(trades["TRANS_PRICEPERSHARE"], errors="coerce")
    trades["order"] = pd.to_numeric(trades["NONDERIV_TRANS_SK"], errors="coerce")
    trades = trades.dropna(subset=["trade_date"]).sort_values(["accession_no", "order"])
    trades["line"] = trades.groupby("accession_no").cumcount() + 1
    trades["trade_date"] = trades["trade_date"].dt.date
    return filings[FILING_COLUMNS], trades[TRADE_COLUMNS].reset_index(drop=True)


def _main_owner(owners: pd.DataFrame, form: str) -> pd.DataFrame:
    """One owner per form. A director often files together with their own trust or fund,
    and counting each of them would turn one trade into several. Prefer the person in office."""
    in_office = owners["is_director"] | owners["is_officer"]
    ordered = owners.assign(other=~in_office).sort_values([form, "other", "owner_cik"])
    return ordered.drop_duplicates(form).drop(columns="other")


# ---------------------------------------------------------------------------
# Single forms, for the days the quarterly files don't cover yet
# ---------------------------------------------------------------------------


def recent_forms(submissions: dict, since: dt.date) -> list[tuple[str, dt.date, str, str]]:
    """Forms 4 and 5 filed from `since` on: (accession number, filing date, form, document)."""
    block = submissions["filings"]["recent"]
    columns = (block[c] for c in ("accessionNumber", "filingDate", "form", "primaryDocument"))
    return [
        (accession, dt.date.fromisoformat(filed), form, document)
        for accession, filed, form, document in zip(*columns, strict=True)
        if form in FORMS and dt.date.fromisoformat(filed) >= since
    ]


def form_url(cik: int, accession: str, document: str) -> str:
    """The SEC lists the page for people, xslF345X05/form4.xml. The data is form4.xml itself."""
    name = document.rsplit("/", 1)[-1]
    if not name.lower().endswith(".xml"):
        raise ValueError(f"{accession} is not an XML form")
    return FORM_URL.format(cik=cik, folder=accession.replace("-", ""), name=name)


def parse_form(
    content: bytes, accession: str, filed: dt.date, form: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read one form. Returns (filings, trades) in the same shape as parse_quarter."""
    root = ET.fromstring(content)
    available_at = filed + A_DAY

    def ticked(owner, name: str) -> bool:
        text = owner.findtext(f"reportingOwnerRelationship/{name}") or ""
        return text.strip().lower() in ("1", "true")

    owners = pd.DataFrame(
        [
            {
                "accession_no": accession,
                "cik": int(root.findtext("issuer/issuerCik")),
                "owner_cik": int(owner.findtext("reportingOwnerId/rptOwnerCik")),
                "is_director": ticked(owner, "isDirector"),
                "is_officer": ticked(owner, "isOfficer"),
                "is_ten_percent": ticked(owner, "isTenPercentOwner"),
                "form_type": form,
                "available_at": available_at,
            }
            for owner in root.findall("reportingOwner")
        ]
    )
    if owners.empty:
        raise ValueError(f"{accession} names no owner")

    rows = []
    for trade in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        code = (trade.findtext("transactionCoding/transactionCode") or "").strip()
        day = pd.to_datetime((trade.findtext("transactionDate/value") or "")[:10], errors="coerce")
        if code not in CODES or pd.isna(day):
            continue
        shares, price = (
            pd.to_numeric(trade.findtext(f"transactionAmounts/{name}/value"), errors="coerce")
            for name in ("transactionShares", "transactionPricePerShare")
        )
        rows.append((accession, len(rows) + 1, code, day.date(), shares, price, available_at))
    filings = _main_owner(owners, "accession_no")[FILING_COLUMNS]
    return filings, pd.DataFrame(rows, columns=TRADE_COLUMNS)


# ---------------------------------------------------------------------------
# Saving and refreshing
# ---------------------------------------------------------------------------


def _insert(table: str, df: pd.DataFrame, conn) -> int:
    if df.empty:
        return 0
    rows = [
        tuple(None if pd.isna(value) else value for value in row)
        for row in df.astype(object).itertuples(index=False, name=None)
    ]
    with conn.cursor() as cur:
        cur.executemany(
            f"INSERT INTO market.{table} ({', '.join(df.columns)})"
            f" VALUES ({', '.join(['%s'] * len(df.columns))}) ON CONFLICT DO NOTHING",
            rows,
        )
        return cur.rowcount


def save(filings: pd.DataFrame, trades: pd.DataFrame, conn) -> tuple[int, int]:
    """Store forms and their trades. A form that is already stored stays as it is."""
    return _insert("insider_filings", filings, conn), _insert("insider_trades", trades, conn)


def load_quarters(quarters: dict[str, str], ciks: set[int], http: JsonClient, conn) -> None:
    """Load the quarterly files that some company still needs. Stops and resumes safely."""
    loaded: dict[str, set[int]] = {}
    for quarter, cik in conn.execute("SELECT quarter, cik FROM market.insider_loads"):
        loaded.setdefault(quarter, set()).add(cik)
    todo = {q: ciks - loaded.get(q, set()) for q in quarters if q >= FIRST_QUARTER}
    todo = {quarter: missing for quarter, missing in todo.items() if missing}
    for number, (quarter, missing) in enumerate(todo.items(), start=1):
        filings, trades = parse_quarter(http.get_bytes(quarters[quarter]), missing)
        new_filings, new_trades = save(filings, trades, conn)
        done = pd.DataFrame({"cik": sorted(missing), "quarter": quarter})
        _insert("insider_loads", done, conn)
        conn.commit()  # all of one quarter, or none of it
        print(f"[{number}/{len(todo)}] {quarter}: {new_filings:,} forms, {new_trades:,} trades")


def load_recent(
    companies: list[tuple[int, str]], since: dt.date, http: JsonClient, conn
) -> None:
    """Load the forms filed since the last quarterly file, one by one."""
    stored = {
        accession
        for (accession,) in conn.execute(
            "SELECT accession_no FROM market.insider_filings WHERE available_at >= %s", (since,)
        )
    }
    read, failed = 0, []
    for number, (cik, label) in enumerate(companies, start=1):
        found = trades_found = 0
        try:
            forms = recent_forms(
                http.get_json(SUBMISSIONS_URL.format(name=f"CIK{cik:010d}.json")), since
            )
        except (httpx.HTTPError, KeyError, ValueError) as error:
            failed.append(f"{label} ({type(error).__name__})")
            continue
        for accession, filed, form, document in forms:
            if accession in stored:
                continue
            try:
                content = http.get_bytes(form_url(cik, accession, document))
                filings, trades = parse_form(content, accession, filed, form)
            except (httpx.HTTPError, ET.ParseError, TypeError, ValueError) as error:
                failed.append(f"{label} {accession} ({type(error).__name__})")
                continue
            save(filings, trades, conn)
            stored.add(accession)
            found += 1
            trades_found += len(trades)
        conn.commit()
        read += found
        if found:
            print(f"[{number}/{len(companies)}] {label}: {found} new forms, {trades_found} trades")
    print(f"{read:,} new forms since {since}")
    if failed:
        print(f"{len(failed)} could not be read and will be tried again next time:")
        print("  " + ", ".join(failed[:5]) + (" ..." if len(failed) > 5 else ""))
        # One odd form is normal. Many mean that something changed at the SEC.
        if len(failed) > 5 and len(failed) > 0.05 * (read + len(failed)):
            raise RuntimeError(f"{len(failed)} insider forms could not be read")


def refresh(conn, limit: int | None = None) -> None:
    agent = get_settings().sec_user_agent
    if "@" not in agent:
        raise RuntimeError(
            'SEC_USER_AGENT in .env needs contact details, like "Marksights you@example.com"'
        )
    companies = conn.execute(
        "SELECT cik, coalesce(ticker, name) FROM market.companies ORDER BY ticker NULLS LAST, cik"
    ).fetchall()[:limit]
    if not companies:
        raise RuntimeError("No companies are stored yet. Load edgar first.")

    with httpx.Client(timeout=120, headers={"User-Agent": agent}, follow_redirects=True) as client:
        http = JsonClient(client, per_second=8)  # a little under the SEC's limit of 10
        quarters = find_quarters(http.get_bytes(PAGE).decode("utf-8", errors="replace"))
        if not quarters:
            raise RuntimeError(f"No quarterly files found on {PAGE}. Did the page change?")
        newest = max(quarters)
        if limit:  # a quick trial: the full history is about 60 files of 10 MB
            quarters = {newest: quarters[newest]}
        load_quarters(quarters, {cik for cik, _ in companies}, http, conn)
        # Forms filed late on a quarter's last day only appear in the next file,
        # so start on that day and not on the one after.
        load_recent(companies, quarter_end(newest), http, conn)


def main():
    with psycopg.connect(get_settings().database_url) as conn:
        refresh(conn)


if __name__ == "__main__":
    main()
