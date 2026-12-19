"""Contract tests for marksights.ingest.fred. These fail until you implement it."""

import datetime as dt
import math

import pandas as pd

from marksights.ingest import fred

D = dt.date

# Shaped like a real ALFRED response with all vintages. Numbers are made up.
# Q3 GDP is first printed on Oct 30, then revised on Nov 27.
# Q4 GDP is first printed on Jan 30. One FRED-style "." missing value too.
PAYLOAD = {
    "realtime_start": "1776-07-04",
    "realtime_end": "9999-12-31",
    "observations": [
        {"realtime_start": "2019-10-30", "realtime_end": "2019-11-26",
         "date": "2019-07-01", "value": "21525.0"},
        {"realtime_start": "2019-11-27", "realtime_end": "9999-12-31",
         "date": "2019-07-01", "value": "21542.5"},
        {"realtime_start": "2020-01-30", "realtime_end": "9999-12-31",
         "date": "2019-10-01", "value": "21729.1"},
        {"realtime_start": "2020-01-30", "realtime_end": "9999-12-31",
         "date": "2019-04-01", "value": "."},
    ],
}


def parsed() -> pd.DataFrame:
    return fred.parse_observations(PAYLOAD, "GDP")


def test_parse_has_expected_columns_and_rows():
    df = parsed()
    assert list(df.columns) == fred.COLUMNS
    assert len(df) == 4
    assert (df["series_id"] == "GDP").all()


def test_parse_types():
    df = parsed()
    assert isinstance(df.loc[0, "obs_date"], dt.date)
    assert isinstance(df.loc[0, "available_at"], dt.date)
    assert df["value"].dtype == float


def test_parse_missing_value_becomes_nan():
    df = parsed()
    row = df[df["obs_date"] == D(2019, 4, 1)].iloc[0]
    assert math.isnan(row["value"])


def test_parse_available_at_is_realtime_start_and_sorted():
    df = parsed()
    q3 = df[df["obs_date"] == D(2019, 7, 1)]
    assert list(q3["available_at"]) == [D(2019, 10, 30), D(2019, 11, 27)]
    assert list(df["obs_date"]) == sorted(df["obs_date"])


def test_as_of_before_anything_published_is_empty():
    assert fred.as_of(parsed(), D(2019, 10, 1)).empty


def test_as_of_sees_first_print_not_revision():
    view = fred.as_of(parsed(), D(2019, 11, 1))
    assert len(view) == 1
    assert view.iloc[0]["value"] == 21525.0  # the revision on Nov 27 is the future


def test_as_of_on_revision_day_sees_revision():
    view = fred.as_of(parsed(), D(2019, 11, 27))
    assert view.iloc[0]["value"] == 21542.5


def test_as_of_never_returns_future_observations():
    view = fred.as_of(parsed(), D(2020, 1, 29))
    assert D(2019, 10, 1) not in set(view["obs_date"])  # Q4 published Jan 30


def test_as_of_one_row_per_observation():
    view = fred.as_of(parsed(), D(2021, 1, 1))
    assert len(view) == 3
    assert not view.duplicated(["series_id", "obs_date"]).any()


def test_parse_empty_payload_returns_empty_table():
    df = fred.parse_observations({"observations": []}, "GDP")
    assert df.empty
    assert list(df.columns) == fred.COLUMNS