"""Load every FRED series in SERIES into the database.

Run with:  python -m marksights.ingest.load_fred
"""

import httpx
import psycopg

from marksights.config import get_settings
from marksights.ingest import fred
import datetime as dt



def main():
    s = get_settings()
    with httpx.Client(timeout=30) as client, psycopg.connect(s.database_url) as conn:
        for series_id in fred.SERIES:
            if series_id in fred.REVISED_SERIES:
                payload = fred.fetch_observations(series_id, s.fred_api_key, client)
                df = fred.parse_observations(payload, series_id)
            else:
                payload = fred.fetch_observations(series_id, s.fred_api_key, client, all_vintages=False)
                df = fred.parse_observations(payload, series_id)
                df["available_at"] = df["obs_date"] + dt.timedelta(days=1)
            new = fred.save_observations(df, conn)
            print(f"{series_id}: {len(df)} rows, {new} new")


if __name__ == "__main__":
    main()