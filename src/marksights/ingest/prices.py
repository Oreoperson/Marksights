"""Daily prices from Yahoo Finance via yfinance (personal, non-commercial use)."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFTickerMissingError

SOURCE = "yfinance"

# By default yfinance turns a lost connection into "no data", which looks just
# like a delisted company. Raise the real error instead.
yf.config.debug.hide_exceptions = False

# US markets close at 16:00 New York time. A day's prices are known from then.
MARKET_CLOSE = dt.time(16, 0)
MARKET_TZ = "America/New_York"

PRICE_COLUMNS = [
    "ticker", "trade_date", "open", "high", "low", "close",
    "adj_close", "volume", "source", "available_at",
]

ACTION_COLUMNS = ["ticker", "ex_date", "kind", "value", "source", "available_at"]

# SPY is the market; the XL* funds are sector ETFs, which the model's label needs.
STARTER_TICKERS = ["SPY", "AAPL", "MSFT", "JPM", "XOM", "XLK", "XLF", "XLE"]

# The market plus all 11 sector ETFs.
BENCHMARKS = [
    "SPY", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY",
]


INSERT_PRICE = """
    INSERT INTO market.prices_daily
        (ticker, trade_date, open, high, low, close, adj_close, volume, source, available_at)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (ticker, trade_date, source) DO NOTHING
"""


def _rows(df: pd.DataFrame, columns: list[str]) -> list[tuple]:
    """The table as a list of tuples for the database, with blanks as None."""
    return [
        tuple(None if pd.isna(v) else v for v in row)
        for row in df[columns].itertuples(index=False)
    ]


def fetch_history(ticker: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    """Download daily bars for one ticker, with both Close and Adj Close.

    Empty if Yahoo doesn't have the ticker. A network problem raises an error.
    """
    try:
        return yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False)
    except YFTickerMissingError:
        return pd.DataFrame()


def parse_history(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Turn yfinance's DataFrame into exactly PRICE_COLUMNS, stamped with available_at."""
    if raw.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS)

    raw = raw.dropna(subset=["Close"])

    df = pd.DataFrame()
    df["trade_date"] = raw.index.date
    df["open"] = raw["Open"].values
    df["high"] = raw["High"].values
    df["low"] = raw["Low"].values
    df["close"] = raw["Close"].values
    df["adj_close"] = raw["Adj Close"].values
    df["volume"] = raw["Volume"].astype("int64").values
    df["ticker"] = ticker
    df["source"] = SOURCE
    df["available_at"] = [
        pd.Timestamp(dt.datetime.combine(d, MARKET_CLOSE), tz=MARKET_TZ)
        for d in df["trade_date"]
    ]

    df = df[PRICE_COLUMNS]
    df = df.sort_values("trade_date").reset_index(drop=True)
    return df


def save_prices(df: pd.DataFrame, conn) -> int:
    """Insert into market.prices_daily; skip rows already stored; return how many were new."""
    if df.empty:
        return 0

    with conn.cursor() as cur:
        cur.executemany(INSERT_PRICE, _rows(df, PRICE_COLUMNS))
        inserted = cur.rowcount
    conn.commit()
    return inserted


def drop_unfinished(df: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Remove today's bar if the market hasn't closed yet.

    During trading hours Yahoo returns a half-finished bar for today. Saving it
    would store a wrong close. The 30 minutes allow for Yahoo's delayed quotes.
    """
    if df.empty:
        return df
    finished = df["available_at"] + pd.Timedelta(minutes=30) <= now
    return df[finished].reset_index(drop=True)


def history_was_rescaled(df: pd.DataFrame, stored: dict[dt.date, tuple[float, float]]) -> bool:
    """Has Yahoo rescaled this ticker's past prices since we stored them?

    After a split Yahoo divides every past close, and after a dividend it lowers
    every past adj_close. Adding new rows next to old ones on the previous scale
    would create a fake jump, so the caller must reload the full history.
    `stored` maps trade_date to (close, adj_close).
    """
    for row in df.itertuples(index=False):
        if row.trade_date not in stored:
            continue
        for new, old in zip((row.close, row.adj_close), stored[row.trade_date], strict=True):
            if old is None or abs(new - old) > 0.0005 * abs(old):
                return True
    return False


def replace_prices(df: pd.DataFrame, conn) -> int:
    """Swap one ticker's whole stored history for `df`, all or nothing.

    This doesn't break the "never overwrite" rule: a rescale changes the unit,
    not the information. Returns between any two days stay the same.
    """
    tickers = df["ticker"].unique()
    if len(tickers) != 1:
        raise ValueError("replace_prices needs exactly one ticker")
    with conn.transaction():
        conn.execute(
            "DELETE FROM market.prices_daily WHERE ticker = %s AND source = %s",
            (tickers[0], SOURCE),
        )
        with conn.cursor() as cur:
            cur.executemany(INSERT_PRICE, _rows(df, PRICE_COLUMNS))
    conn.commit()
    return len(df)


def delete_ticker(ticker: str, conn) -> None:
    """Remove everything stored for a ticker that turned out to be the wrong company."""
    with conn.transaction():
        for table in ("prices_daily", "corporate_actions"):
            conn.execute(
                f"DELETE FROM market.{table} WHERE ticker = %s AND source = %s", (ticker, SOURCE)
            )
    conn.commit()


def parse_actions(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Pull dividends and splits out of yfinance's DataFrame, one row each.

    Yahoo's Close is already split-adjusted, so a 2018 close is not the price
    people saw in 2018. Features that need the real price level (P/E, market
    cap) must multiply back by the splits that came later, using these rows.
    """
    rows = []
    for column, kind in (("Dividends", "dividend"), ("Stock Splits", "split")):
        if column not in raw:
            continue
        for stamp, value in raw.loc[raw[column] > 0, column].items():
            day = stamp.date()
            opening = pd.Timestamp(dt.datetime.combine(day, dt.time(9, 30)), tz=MARKET_TZ)
            rows.append((ticker, day, kind, float(value), SOURCE, opening))
    return pd.DataFrame(rows, columns=ACTION_COLUMNS)


def save_actions(df: pd.DataFrame, conn) -> int:
    """Insert into market.corporate_actions; skip rows already stored."""
    if df.empty:
        return 0
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO market.corporate_actions"
            " (ticker, ex_date, kind, value, source, available_at)"
            " VALUES (%s, %s, %s, %s, %s, %s)"
            " ON CONFLICT (ticker, ex_date, kind, source) DO NOTHING",
            _rows(df, ACTION_COLUMNS),
        )
        inserted = cur.rowcount
    conn.commit()
    return inserted
