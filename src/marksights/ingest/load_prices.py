"""Load daily prices for every ticker in STARTER_TICKERS into the database.

Run with:  python -m marksights.ingest.load_prices
"""

import datetime as dt

import psycopg

from marksights.config import get_settings
from marksights.ingest import prices

START = dt.date(2015, 1, 1)


def main():
    s = get_settings()
    with psycopg.connect(s.database_url) as conn:
        for ticker in prices.STARTER_TICKERS:
            raw = prices.fetch_history(ticker, START, dt.date.today())
            df = prices.parse_history(raw, ticker)
            new = prices.save_prices(df, conn)
            print(f"{ticker}: {len(df)} rows, {new} new")


if __name__ == "__main__":
    main()