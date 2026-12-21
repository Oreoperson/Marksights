"""Daily prices from Yahoo Finance via yfinance (personal, non-commercial use).

YOURS TO WRITE, like fred.py. tests/test_prices.py is the contract:
    pytest tests/test_prices.py -v
Suggested order: parse_history -> fetch_history -> save_prices.

yfinance docs: https://ranaroussi.github.io/yfinance/
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

SOURCE = "yfinance"

# US markets close at 16:00 New York time. A day's prices are known from then.
MARKET_CLOSE = dt.time(16, 0)
MARKET_TZ = "America/New_York"

PRICE_COLUMNS = [
    "ticker", "trade_date", "open", "high", "low", "close",
    "adj_close", "volume", "source", "available_at",
]

# Start small. The S&P 500 list comes later.
# SPY is the market; the XL* funds are sector ETFs, which the model's label
# (return relative to the sector) needs.
STARTER_TICKERS = ["SPY", "AAPL", "MSFT", "JPM", "XOM", "XLK", "XLF", "XLE"]


def fetch_history(ticker: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    """Download daily bars for one ticker and return yfinance's DataFrame as-is.

    Use yf.Ticker(ticker).history(...) with start, end and auto_adjust=False,
    so you get both "Close" (what traded) and "Adj Close" (split and dividend
    adjusted). Not tested here because it needs the internet.
    """
    raise NotImplementedError


def parse_history(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Turn yfinance's DataFrame into exactly PRICE_COLUMNS.

    yfinance gives: a DatetimeIndex (the trading days) and columns
    Open, High, Low, Close, Adj Close, Volume (plus extras you can ignore).

    - trade_date: the index, as datetime.date
    - open/high/low/close/adj_close: from the matching columns
    - volume: whole numbers (int)
    - ticker and source: the same on every row
    - available_at: 16:00 New York time on trade_date (tz-aware)
    - drop rows where close is missing
    - sorted by trade_date; index reset
    - empty input -> empty DataFrame with PRICE_COLUMNS
    """
    raise NotImplementedError


def save_prices(df: pd.DataFrame, conn) -> int:
    """Insert into market.prices_daily; return how many rows were new.

    Same idea as fred.save_observations: ON CONFLICT on the primary key
    (ticker, trade_date, source) DO NOTHING, and NaN -> None.
    """
    raise NotImplementedError
