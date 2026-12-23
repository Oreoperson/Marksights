"""Load every FRED series in SERIES into the database.

Run with:  python -m marksights.ingest.load_fred
"""

import datetime as dt

import httpx
import psycopg

from marksights.config import get_settings
from marksights.ingest import fred


def refresh(conn) -> None:
    s = get_settings()
    if not s.fred_api_key:
        raise RuntimeError("FRED_API_KEY is missing from .env")
    with httpx.Client(timeout=30) as client:
        for series_id in fred.SERIES:
            revised = series_id in fred.REVISED_SERIES
            payload = fred.fetch_observations(
                series_id, s.fred_api_key, client, all_vintages=revised
            )
            df = fred.parse_observations(payload, series_id)
            if not revised:
                df["available_at"] = df["obs_date"] + dt.timedelta(days=1)
            new = fred.save_observations(df, conn)
            print(f"{series_id}: {len(df)} rows, {new} new")


def main():
    with psycopg.connect(get_settings().database_url) as conn:
        refresh(conn)


if __name__ == "__main__":
    main()
