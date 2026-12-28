"""Read analyst reports into the analyst store.

    python -m marksights.reports.read                 # every new PDF in data/reports
    python -m marksights.reports.read my_report.pdf   # just this one

A file that was read before is not sent again. Use --again to repeat one. Only use
reports you are allowed to have, and note that each PDF is sent to Google Gemini.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import httpx2
import psycopg
from google.genai import errors

from marksights.config import get_settings
from marksights.db.apply import apply_schema
from marksights.reports import extract
from marksights.reports.extract import Report, ReportError

FOLDER = Path("data/reports")


def clean_ticker(ticker: str | None) -> str | None:
    """'AAPL US', '$AAPL' and 'BRK.B' as our tables write them: AAPL, BRK-B."""
    words = (ticker or "").upper().lstrip("$").split()
    return words[0].replace(".", "-").replace("/", "-") if words else None


def findings(report: Report) -> list[tuple]:
    """One row per finding: kind, label, period, value, unit, quote, page."""
    rows = []

    def add(kind, item, label, period=None, value=None, unit=None):
        rows.append((kind, label, period, value, unit, item.source.quote, item.source.page))

    if report.rating:
        add("rating", report.rating, report.rating.as_written)
    if report.published:
        add("date", report.published, report.published.date.isoformat())
    if target := report.price_target:
        add("target", target, "Price target", value=target.value, unit=target.currency)
    if price := report.price_then:
        add("price", price, "Share price in the report", value=price.value, unit=price.currency)
    for p in report.projections:
        add("projection", p, p.metric, p.period, p.value, p.unit)
    for point in report.thesis:
        add("thesis", point, point.summary)
    for point in report.catalysts:
        add("catalyst", point, point.summary)
    for point in report.risks:
        add("risk", point, point.summary)
    return rows


def save(report: Report, ticker: str, file: str, digest: str, model: str, conn) -> int:
    """Store a checked report. Reading the same file again replaces the earlier reading."""
    rating, target = report.rating, report.price_target
    row = {
        "ticker": ticker,
        "company": report.company,
        "broker": report.broker,
        "published_at": report.published and report.published.date,
        "rating": rating.call if rating and rating.call != "Not rated" else None,
        "rating_as_written": rating and rating.as_written,
        "price_target": target and target.value,
        "currency": target and target.currency,
        "horizon_months": report.horizon_months,
        "price_then": report.price_then and report.price_then.value,
        "file_name": file,
        "file_sha256": digest,
        "read_by": model,
    }
    columns, values = ", ".join(row), ", ".join(f"%({name})s" for name in row)
    with conn.transaction():
        conn.execute("DELETE FROM analyst.reports WHERE file_sha256 = %s", (digest,))
        report_id = conn.execute(
            f"INSERT INTO analyst.reports ({columns}) VALUES ({values}) RETURNING report_id", row
        ).fetchone()[0]
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO analyst.report_findings"
                " (report_id, position, kind, label, period, value, unit, quote, page)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [(report_id, i, *finding) for i, finding in enumerate(findings(report))],
            )
    return report_id


def show(report: Report, ticker: str, dropped: list[str]) -> None:
    date = f"{report.published.date:%d %B %Y}" if report.published else "date not confirmed"
    print(f"  {report.company} ({ticker}), {report.broker or 'unknown broker'}, {date}")
    if not report.rating:
        print("  Rating: none confirmed, so this report cannot be compared with the model")
    elif report.rating.call == "Not rated":
        print("  Rating: not rated, so this report cannot be compared with the model")
    else:
        print(f"  Rating: {report.rating.call} (the report says {report.rating.as_written!r})")
    if target := report.price_target:
        line = f"  Price target: {target.value:,.10g} {target.currency}"
        then = report.price_then
        if then and then.value > 0 and then.currency == target.currency:
            line += f", {target.value / then.value - 1:+.0%} from {then.value:,.10g} in the report"
        print(line)
    for kind, label, period, value, unit, quote, page in findings(report):
        amount = f" {period}: {value:,.10g} {unit}" if kind == "projection" else ""
        print(f'    [{kind}] {label}{amount}\n        page {page}: "{quote}"')
    if dropped:
        print("  Thrown away, because the PDF does not back them up:")
        for name in dropped:
            print(f"    {name}")


def read_file(path: Path, conn, client, again: bool = False) -> None:
    pdf = path.read_bytes()
    digest = hashlib.sha256(pdf).hexdigest()
    known = conn.execute(
        "SELECT ticker FROM analyst.reports WHERE file_sha256 = %s", (digest,)
    ).fetchone()
    conn.commit()  # don't hold a transaction open while waiting for Gemini
    if known and not again:
        print(f"  Already read ({known[0]}). Use --again to repeat it.")
        return

    pages = extract.read_pages(pdf)
    print(f"  {len(pages)} pages. Asking Gemini, which can take a minute or two...", flush=True)
    report, model = extract.ask_gemini(pdf, client)
    print(f"  Read by {model}")
    ticker = clean_ticker(report.ticker)
    if not ticker:
        raise ReportError("Gemini found no US-listed company in it")
    report, dropped = extract.confirm(report, pages)
    save(report, ticker, path.name, digest, model, conn)
    show(report, ticker, dropped)
    member = "SELECT 1 FROM market.sp500_members WHERE ticker = %s"
    if not conn.execute(member, (ticker,)).fetchone():
        print(f"  Note: {ticker} is not in our S&P 500 list, so the model has no view on it.")
    conn.commit()


def main() -> int:
    parser = argparse.ArgumentParser(description="Read analyst report PDFs.")
    parser.add_argument("files", nargs="*", type=Path, help=f"default: every PDF in {FOLDER}")
    parser.add_argument("--again", action="store_true", help="repeat files that were read before")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")  # stars, when Windows saves the output to a file

    files = args.files or sorted(p for p in FOLDER.glob("*") if p.suffix.lower() == ".pdf")
    if not files:
        FOLDER.mkdir(parents=True, exist_ok=True)
        print(f"No reports yet. Put your PDFs in {FOLDER.resolve()}")
        return 1

    settings = get_settings()
    if not settings.gemini_api_key:
        print("No Gemini key. Add GEMINI_API_KEY to your .env file. It is free:")
        print("https://aistudio.google.com/apikey")
        return 1
    client = extract.connect(settings.gemini_api_key)
    problems = 0
    with psycopg.connect(settings.database_url) as conn:
        apply_schema(conn)
        for path in files:
            print(f"\n{path.name}")
            try:
                read_file(path, conn, client, args.again)
            except extract.LimitReached:
                print("  STOPPED: the free Gemini limit is used up. Wait a minute and run this")
                print("  again. If that doesn't help, the daily limit resets around 8 am UK time.")
                return 1
            except errors.APIError as error:
                if error.code in (401, 403) or "api key" in str(error.message).lower():
                    print("  STOPPED: Google refused the key. Check GEMINI_API_KEY in .env.")
                    return 1
                problems += 1
                print(f"  PROBLEM: Gemini answered with error {error.code}: {error.message}")
            except httpx2.TransportError:
                problems += 1
                print("  PROBLEM: could not reach Google. Check your internet connection.")
            except (OSError, ReportError) as error:
                problems += 1
                print(f"  PROBLEM: {error}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
