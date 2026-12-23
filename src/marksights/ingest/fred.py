"""FRED / ALFRED ingestion: rates and macro series, with every vintage kept.

YOURS TO WRITE. The signatures and docstrings are the contract; tests/test_fred.py
checks it. Run `pytest tests/test_fred.py -v` and make the tests go green,
roughly in this order: parse_observations -> as_of -> fetch_observations -> save_observations.

API docs: https://fred.stlouisfed.org/docs/api/fred/series_observations.html
Real-time periods (vintages): https://fred.stlouisfed.org/docs/api/fred/realtime_period.html
"""

from __future__ import annotations

import datetime as dt

import httpx
import pandas as pd

BASE_URL = "https://api.stlouisfed.org/fred/series/observations"

# Series for phase 1. Feel free to add to it.
SERIES: dict[str, str] = {
    "DFF": "Effective federal funds rate (daily)",
    "SOFR": "Secured overnight financing rate (daily)",
    "DGS3MO": "3-month Treasury yield (daily)",
    "DGS2": "2-year Treasury yield (daily)",
    "DGS10": "10-year Treasury yield (daily)",
    "T10Y2Y": "10Y minus 2Y spread (daily)",
    "T10Y3M": "10Y minus 3M spread (daily)",
    "DFII10": "10-year real yield, TIPS (daily)",
    "MORTGAGE30US": "30-year fixed mortgage rate (weekly)",
    "BAMLH0A0HYM2": "High-yield credit spread (daily, FRED keeps only the last 3 years)",
    "BAA10Y": "Baa corporate yield minus 10Y Treasury (daily, full history from 1986)",
    "VIXCLS": "VIX (daily)",
    "CPIAUCSL": "CPI, all items (monthly, revised)",
    "UNRATE": "Unemployment rate (monthly, revised)",
    "GDP": "Nominal GDP (quarterly, heavily revised)",
}

# Series that get revised after first release. Only these need full vintage history.
REVISED_SERIES = {"GDP", "CPIAUCSL", "UNRATE"}

COLUMNS = ["series_id", "obs_date", "value", "available_at"]


def fetch_observations(
    series_id: str,
    api_key: str,
    client: httpx.Client,
    all_vintages: bool = True,
) -> dict:
    """Call FRED's series/observations endpoint and return the JSON payload.

    - Always ask for file_type=json.
    - With all_vintages=True, request the full real-time range
      (realtime_start=1776-07-04, realtime_end=9999-12-31) so revised series
      come back with one row per vintage.
    - Raise on a non-2xx response (httpx has a one-liner for this).

    Stretch: FRED allows 120 requests a minute. Where should rate limiting live,
    here or in a shared client?
    """
    params = {"series_id": series_id, "api_key": api_key, "file_type": "json"}
    if all_vintages == True:
            params["realtime_start"] = "1776-07-04"
            params["realtime_end"] = "9999-12-31"
    response = client.get(BASE_URL, params=params)
    response.raise_for_status()
    return response.json()

def parse_observations(payload: dict, series_id: str) -> pd.DataFrame:
    """Turn a FRED payload into a tidy DataFrame with exactly COLUMNS.

    - obs_date: the observation's "date", as datetime.date
    - value: float, or NaN where FRED sends "." (missing)
    - available_at: the observation's "realtime_start", as datetime.date
    - sorted by obs_date, then available_at; index reset
    """
    raw = pd.DataFrame(payload["observations"])
    if raw.empty:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame()
    df["obs_date"] = pd.to_datetime(raw["date"]).dt.date
    df["value"] = pd.to_numeric(raw["value"], errors="coerce")
    df["available_at"] = pd.to_datetime(raw["realtime_start"]).dt.date
    df["series_id"] = series_id
    df = df[COLUMNS]
    df = df.sort_values(["obs_date", "available_at"]).reset_index(drop=True)
    return df




def as_of(df: pd.DataFrame, when: dt.date) -> pd.DataFrame:
    """Point-in-time view: what we would have known on `when`.
    revision of the FRED data would make our backtesting look
    better than it actually is therefore we must ensure we use the data
    that was present at that current moment

    For each (series_id, obs_date), keep only the latest vintage whose
    available_at <= when. Observations not yet published on `when` must not
    appear at all. Returns the same columns, sorted by series_id, obs_date.

    This is the function that stops look-ahead. Get it right and test it hard.
    """
    known = df[df["available_at"] <= when]
    known = known.sort_values("available_at")
    latest = known.groupby(["series_id", "obs_date"]).tail(1)
    latest = latest.sort_values([ "series_id", "obs_date"]).reset_index(drop=True)
    return latest


def save_observations(df: pd.DataFrame, conn) -> int:
    """Insert rows into market.macro_observations; return how many were new.

    Re-running ingestion must be safe: a row that is already there should be
    skipped, not duplicated and not overwritten. (Hint: ON CONFLICT.)
    `conn` is a psycopg connection.
    """
    if df.empty:
        return 0

    rows = []
    for series_id, obs_date, value, available_at in df[COLUMNS].itertuples(index = False):
        if pd.isna(value):
            value = None
        rows.append((series_id, obs_date, value, available_at))

    sql = """
        INSERT INTO market.macro_observations (series_id, obs_date, value, available_at)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (series_id, obs_date, available_at) DO NOTHING
    """

    with conn.cursor() as cur:
        cur.executemany(sql, rows)
        inserted = cur.rowcount
    conn.commit()
    return inserted


