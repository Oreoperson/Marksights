"""Tests for marksights.ingest.prices."""

import datetime as dt
import math

import pandas as pd
import pytest
from yfinance.exceptions import YFTzMissingError

from marksights.ingest import prices

D = dt.date
NY = "America/New_York"

# Shaped like yf.Ticker(...).history(auto_adjust=False). Numbers are made up.
# Jan 4 has a missing close (Yahoo does this occasionally) and must be dropped.
RAW = pd.DataFrame(
    {
        "Open": [187.15, 184.22, 182.15, 181.99],
        "High": [188.44, 185.88, 183.09, 182.76],
        "Low": [183.89, 183.43, 180.88, 180.17],
        "Close": [185.64, 184.25, math.nan, 181.18],
        "Adj Close": [184.73, 183.35, math.nan, 180.29],
        "Volume": [82488700, 58414500, 71983600, 62303300],
        "Dividends": [0.0, 0.0, 0.0, 0.0],
        "Stock Splits": [0.0, 0.0, 0.0, 0.0],
    },
    index=pd.DatetimeIndex(
        ["2024-01-03", "2024-01-02", "2024-01-04", "2024-01-05"], name="Date"
    ).tz_localize(NY),
)


def parsed() -> pd.DataFrame:
    return prices.parse_history(RAW, "AAPL")


def test_columns_and_constants():
    df = parsed()
    assert list(df.columns) == prices.PRICE_COLUMNS
    assert (df["ticker"] == "AAPL").all()
    assert (df["source"] == "yfinance").all()


def test_missing_close_is_dropped():
    df = parsed()
    assert len(df) == 3
    assert D(2024, 1, 4) not in set(df["trade_date"])


def test_trade_date_is_date_and_sorted():
    df = parsed()
    assert isinstance(df.loc[0, "trade_date"], dt.date)
    assert list(df["trade_date"]) == [D(2024, 1, 2), D(2024, 1, 3), D(2024, 1, 5)]


def test_values_map_to_the_right_columns():
    first = parsed().iloc[0]  # 2024-01-02
    assert first["open"] == 184.22
    assert first["close"] == 184.25
    assert first["adj_close"] == 183.35
    assert first["volume"] == 58414500


def test_volume_is_whole_numbers():
    assert pd.api.types.is_integer_dtype(parsed()["volume"])


def test_available_at_is_market_close_new_york():
    first = parsed().iloc[0]
    assert first["available_at"] == pd.Timestamp("2024-01-02 16:00", tz=NY)


def test_available_at_never_before_the_trading_day():
    df = parsed()
    for _, row in df.iterrows():
        assert row["available_at"].date() == row["trade_date"]
        assert row["available_at"].hour == 16


def test_empty_input_returns_empty_table():
    df = prices.parse_history(RAW.iloc[0:0], "AAPL")
    assert df.empty
    assert list(df.columns) == prices.PRICE_COLUMNS


def test_todays_unfinished_bar_is_dropped():
    df = parsed()  # last day is Jan 5
    at_noon = prices.drop_unfinished(df, pd.Timestamp("2024-01-05 12:00", tz=NY))
    assert D(2024, 1, 5) not in set(at_noon["trade_date"])
    in_evening = prices.drop_unfinished(df, pd.Timestamp("2024-01-05 18:00", tz=NY))
    assert D(2024, 1, 5) in set(in_evening["trade_date"])


def test_rescale_is_noticed():
    df = parsed()
    same = {D(2024, 1, 2): (184.25, 183.35)}
    after_split = {D(2024, 1, 2): (737.00, 733.40)}
    after_dividend = {D(2024, 1, 2): (184.25, 183.60)}
    assert not prices.history_was_rescaled(df, same)
    assert prices.history_was_rescaled(df, after_split)
    assert prices.history_was_rescaled(df, after_dividend)


def test_actions_keep_only_real_events():
    raw = RAW.copy()
    raw["Dividends"] = [0.0, 0.24, 0.0, 0.0]
    raw["Stock Splits"] = [0.0, 0.0, 0.0, 4.0]
    actions = prices.parse_actions(raw, "AAPL")
    assert list(zip(actions["ex_date"], actions["kind"], actions["value"], strict=True)) == [
        (D(2024, 1, 2), "dividend", 0.24),
        (D(2024, 1, 5), "split", 4.0),
    ]


def test_unknown_ticker_is_empty_but_a_lost_connection_is_an_error(monkeypatch):
    """A dropped connection must never look like a delisted company."""

    def answer_with(error):
        def history(*args, **kwargs):
            raise error

        monkeypatch.setattr(prices.yf.Ticker, "history", history)

    answer_with(YFTzMissingError("GONE"))
    assert prices.fetch_history("GONE", D(2024, 1, 1), D(2024, 1, 5)).empty
    answer_with(ConnectionError("no internet"))
    with pytest.raises(ConnectionError):
        prices.fetch_history("NFLX", D(2024, 1, 1), D(2024, 1, 5))
    assert prices.yf.config.debug.hide_exceptions is False
