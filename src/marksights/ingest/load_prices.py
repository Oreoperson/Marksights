"""Load daily prices for every S&P 500 member since START, plus the benchmarks.

Run with:  python -m marksights.ingest.load_prices
The first run downloads about ten years for each ticker. Later runs only fetch new days.
"""

import datetime as dt
import time

import pandas as pd
import psycopg
from yfinance.exceptions import YFRateLimitError

from marksights.config import get_settings
from marksights.ingest import prices, universe

START = dt.date(2015, 1, 1)
OVERLAP = dt.timedelta(days=10)
PAUSE_SECONDS = 0.3


def update_ticker(ticker: str, conn, now: pd.Timestamp) -> str:
    """Bring one ticker up to date and return a short description of what happened."""
    tomorrow = now.date() + dt.timedelta(days=1)  # yfinance leaves out the end date
    last = conn.execute(
        "SELECT max(trade_date) FROM market.prices_daily WHERE ticker = %s AND source = %s",
        (ticker, prices.SOURCE),
    ).fetchone()[0]

    first_day = START if last is None else last - OVERLAP
    raw = prices.fetch_history(ticker, first_day, tomorrow)
    df = prices.drop_unfinished(prices.parse_history(raw, ticker), now)
    if df.empty:
        return "no data"

    if last is not None:
        stored = {
            day: (close, adj_close)
            for day, close, adj_close in conn.execute(
                "SELECT trade_date, close, adj_close FROM market.prices_daily"
                " WHERE ticker = %s AND source = %s AND trade_date >= %s",
                (ticker, prices.SOURCE, first_day),
            )
        }
        if prices.history_was_rescaled(df, stored):
            raw = prices.fetch_history(ticker, START, tomorrow)
            df = prices.drop_unfinished(prices.parse_history(raw, ticker), now)
            if df.empty or df["trade_date"].max() < last:
                raise RuntimeError("full reload came back incomplete, kept the stored history")
            prices.replace_prices(df, conn)
            prices.save_actions(prices.parse_actions(raw, ticker), conn)
            return f"{len(df)} rows reloaded after a split or dividend"

    new = prices.save_prices(df, conn)
    prices.save_actions(prices.parse_actions(raw, ticker), conn)
    return f"{new} new"


def refresh(conn, limit: int | None = None) -> None:
    current, changes = universe.load_universe(conn)
    if not current:
        raise RuntimeError("The S&P 500 list is empty. Load the universe first.")
    members = sorted(universe.all_tickers_since(current, changes, START))
    tickers = prices.BENCHMARKS + members[:limit]
    now = pd.Timestamp.now(tz=prices.MARKET_TZ)

    no_data, failed = [], []
    for number, ticker in enumerate(tickers, start=1):
        try:
            try:
                result = update_ticker(ticker, conn, now)
            except YFRateLimitError:
                print("Yahoo asked us to slow down. Waiting a minute.")
                time.sleep(60)
                result = update_ticker(ticker, conn, now)
        except psycopg.OperationalError:
            raise  # the database is gone, so every other ticker would fail too
        except Exception as error:  # noqa: BLE001 - one bad ticker must not stop the other 600
            conn.rollback()
            failed.append(ticker)
            result = f"FAILED ({type(error).__name__}: {error})"
        if result == "no data":
            no_data.append(ticker)
        print(f"[{number}/{len(tickers)}] {ticker}: {result}")
        time.sleep(PAUSE_SECONDS)

    if no_data:
        print(f"No data for {len(no_data)} tickers (usually delisted): {', '.join(no_data)}")
    if failed:
        raise RuntimeError(f"{len(failed)} tickers failed: {', '.join(failed)}")


def main():
    with psycopg.connect(get_settings().database_url) as conn:
        refresh(conn)


if __name__ == "__main__":
    main()
