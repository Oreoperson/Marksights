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
RETRY_SECONDS = 60

# With fewer stored days than this, the first load was cut short: start again.
SHORT_HISTORY = 30

NO_DATA = "no data"
NOT_THE_MEMBER = "no data from its time in the index"

# This many failures in a row means the connection is gone, not one bad ticker.
GIVE_UP_AFTER = 5


def update_ticker(
    ticker: str, conn, now: pd.Timestamp, left_index: dt.date | None = None
) -> str:
    """Bring one ticker up to date and return a short description of what happened.

    `left_index` is the day a former member left the S&P 500. Tickers get reused:
    SE was Spectra Energy until 2017 and is Sea Limited now. Prices that only
    start after that day belong to another company, so they are not kept.
    """
    tomorrow = now.date() + dt.timedelta(days=1)  # yfinance leaves out the end date
    first, last, days = conn.execute(
        "SELECT min(trade_date), max(trade_date), count(*) FROM market.prices_daily"
        " WHERE ticker = %s AND source = %s",
        (ticker, prices.SOURCE),
    ).fetchone()

    first_day = START if days < SHORT_HISTORY else last - OVERLAP
    raw = prices.fetch_history(ticker, first_day, tomorrow)
    df = prices.drop_unfinished(prices.parse_history(raw, ticker), now)
    if df.empty:
        return NO_DATA

    if left_index is not None and min(first or dt.date.max, df["trade_date"].min()) > left_index:
        prices.delete_ticker(ticker, conn)
        return NOT_THE_MEMBER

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
    left_index = universe.left_index_on(current, changes)
    tickers = prices.BENCHMARKS + members[:limit]
    now = pd.Timestamp.now(tz=prices.MARKET_TZ)

    # An early version read blank cells in the change log as a ticker called "NaN".
    prices.delete_ticker("NaN", conn)

    no_data, failed, failed_in_a_row = [], [], 0
    for number, ticker in enumerate(tickers, start=1):
        try:
            try:
                result = update_ticker(ticker, conn, now, left_index.get(ticker))
            except (YFRateLimitError, OSError) as error:  # OSError covers network problems
                print(f"{ticker}: {type(error).__name__}. Trying again in a minute.")
                time.sleep(RETRY_SECONDS)
                result = update_ticker(ticker, conn, now, left_index.get(ticker))
            failed_in_a_row = 0
        except psycopg.OperationalError:
            raise  # the database is gone, so every other ticker would fail too
        except Exception as error:  # noqa: BLE001 - one bad ticker must not stop the other 600
            conn.rollback()
            failed.append(ticker)
            failed_in_a_row += 1
            result = f"FAILED ({type(error).__name__}: {error})"
        if result in (NO_DATA, NOT_THE_MEMBER):
            no_data.append(ticker)
        print(f"[{number}/{len(tickers)}] {ticker}: {result}")
        if failed_in_a_row == GIVE_UP_AFTER:
            raise RuntimeError(
                f"{GIVE_UP_AFTER} tickers in a row failed, so prices stopped at {ticker}."
                " Check the internet connection and run it again."
            )
        time.sleep(PAUSE_SECONDS)

    former = [ticker for ticker in no_data if ticker in left_index]
    missing = [ticker for ticker in no_data if ticker not in left_index]
    if former:
        print(f"No data for {len(former)} former members (expected): {', '.join(former)}")
    if missing:
        print(f"NO DATA FOR {len(missing)} CURRENT MEMBERS (not expected): {', '.join(missing)}")
    short = [
        ticker
        for (ticker,) in conn.execute(
            "SELECT ticker FROM market.prices_daily WHERE source = %s"
            " GROUP BY ticker HAVING count(*) < %s ORDER BY ticker",
            (prices.SOURCE, SHORT_HISTORY),
        )
    ]
    if short:
        print(f"Under {SHORT_HISTORY} days of prices: {', '.join(short)}")
    if failed:
        raise RuntimeError(f"{len(failed)} tickers failed: {', '.join(failed)}")


def main():
    with psycopg.connect(get_settings().database_url) as conn:
        refresh(conn)


if __name__ == "__main__":
    main()
