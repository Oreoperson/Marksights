"""Daily prices from Yahoo Finance via yfinance (personal, non-commercial use)."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import yfinance as yf

SOURCE = "yfinance"

# US markets close at 16:00 New York time. A day's prices are known from then.
MARKET_CLOSE = dt.time(16, 0)
MARKET_TZ = "America/New_York"

PRICE_COLUMNS = [
    "ticker", "trade_date", "open", "high", "low", "close",
    "adj_close", "volume", "source", "available_at",
]

# SPY is the market; the XL* funds are sector ETFs, which the model's label needs.
STARTER_TICKERS = ["SPY", "AAPL", "MSFT", "JPM", "XOM", "XLK", "XLF", "XLE"]


def fetch_history(ticker: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    """Download daily bars for one ticker, with both Close and Adj Close."""
    return yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False)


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

    rows = []
    for row in df[PRICE_COLUMNS].itertuples(index=False):
        rows.append(tuple(None if pd.isna(v) else v for v in row))

    sql = """
        INSERT INTO market.prices_daily
            (ticker, trade_date, open, high, low, close, adj_close, volume, source, available_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (ticker, trade_date, source) DO NOTHING
    """

    with conn.cursor() as cur:
        cur.executemany(sql, rows)
        inserted = cur.rowcount
    conn.commit()
    return inserted