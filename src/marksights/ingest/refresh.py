"""Update everything with one command. Safe to run as often as you like.

    python -m marksights.ingest.refresh                       everything
    python -m marksights.ingest.refresh --limit 5             quick trial: 5 companies
    python -m marksights.ingest.refresh --only prices edgar   just these steps
    python -m marksights.ingest.refresh --news-days 30        load the last 30 days of news again
    python -m marksights.ingest.refresh --status              what is stored, download nothing
"""

from __future__ import annotations

import argparse
import re
import sys
import time

import psycopg

from marksights.config import get_settings
from marksights.db.apply import apply_schema
from marksights.ingest import edgar, insiders, load_fred, load_prices, news, universe

STEPS = ("fred", "universe", "prices", "edgar", "insiders", "news")

STATUS = [
    ("Macro (FRED)", "macro_observations", "series_id", "obs_date"),
    ("Prices", "prices_daily", "ticker", "trade_date"),
    ("Splits and dividends", "corporate_actions", "ticker", "ex_date"),
    ("Index changes", "sp500_changes", "removed", "effective_date"),
    ("Filings", "filings", "cik", "available_at::date"),
    ("Fundamentals", "fundamentals", "cik", "available_at"),
    ("Insider forms", "insider_filings", "cik", "available_at"),
    ("Insider trades", "insider_trades", "accession_no", "trade_date"),
    ("News", "news", "ticker", "available_at::date"),
]


def redact(message: str) -> str:
    """Hide API keys that appear in URLs inside error messages."""
    return re.sub(r"((?:api_key|token)=)[^&\s']+", r"\1***", message)


def run_step(name: str, conn, limit: int | None, news_days: int | None = None) -> None:
    if name == "fred":
        load_fred.refresh(conn)
    elif name == "universe":
        universe.refresh(conn)
    elif name == "prices":
        load_prices.refresh(conn, limit)
    elif name == "edgar":
        edgar.refresh(conn, limit)
    elif name == "insiders":
        insiders.refresh(conn, limit)
    elif name == "news":
        news.refresh(conn, limit, news_days)


def print_status(conn) -> None:
    print(f"\n{'':<22}{'rows':>12}{'names':>8}   from        to")
    for label, table, name, day in STATUS:
        rows, names, first, last = conn.execute(
            f"SELECT count(*), count(DISTINCT {name}), min({day}), max({day}) FROM market.{table}"
        ).fetchone()
        print(f"{label:<22}{rows:>12,}{names:>8,}   {first or '-'}  {last or '-'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Update the Marksights data store.")
    parser.add_argument("--only", nargs="+", choices=STEPS, help="run just these steps")
    parser.add_argument("--limit", type=int, help="only the first N companies, for a quick trial")
    parser.add_argument("--news-days", type=int, help="load this many past days of news (max 365)")
    parser.add_argument("--status", action="store_true", help="show what is stored and stop")
    args = parser.parse_args(argv)

    problems = {}
    with psycopg.connect(get_settings().database_url) as conn:
        apply_schema(conn)
        if not args.status:
            for name in args.only or STEPS:
                print(f"\n=== {name} ===")
                started = time.monotonic()
                try:
                    run_step(name, conn, args.limit, args.news_days)
                except psycopg.OperationalError:
                    raise
                except Exception as error:  # noqa: BLE001 - a broken source must not block the others
                    conn.rollback()
                    problems[name] = redact(f"{type(error).__name__}: {error}")
                    print(f"PROBLEM: {problems[name]}")
                print(f"({time.monotonic() - started:.0f} seconds)")
        print_status(conn)

    if problems:
        print("\nFinished with problems:")
        for name, message in problems.items():
            print(f"  {name}: {message}")
        return 1
    print("\nAll done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
