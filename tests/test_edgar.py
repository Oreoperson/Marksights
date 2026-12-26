"""Tests for marksights.ingest.edgar. Shapes follow the SEC's APIs; numbers are made up."""

import datetime as dt

import pandas as pd

from marksights.ingest import edgar

D = dt.date


def fact(**changes):
    base = {
        "start": "2024-01-01", "end": "2024-03-31", "val": 100, "accn": "A-1",
        "fy": 2024, "fp": "Q1", "form": "10-Q", "filed": "2024-05-02",
    }
    return base | changes


def payload(entries, tag="NetIncomeLoss"):
    return {"facts": {"us-gaap": {tag: {"units": {"USD": entries}}}}}


def test_filings_keep_wanted_forms_with_new_york_time():
    block = {
        "accessionNumber": ["A-1", "A-2", "A-3"],
        "form": ["10-Q", "4", "8-K"],
        "reportDate": ["2024-03-31", "", ""],
        "acceptanceDateTime": [
            "2024-05-02T16:31:05.000Z", "2024-05-03T10:00:00.000Z", "2013-01-01T10:00:00.000Z",
        ],
    }
    df = edgar.parse_filings(block, 320193)
    assert list(df["accession_no"]) == ["A-1"]  # Form 4 and the 2013 filing are dropped
    assert df.loc[0, "available_at"] == pd.Timestamp("2024-05-02 16:31:05", tz="America/New_York")
    assert df.loc[0, "period_of_report"] == D(2024, 3, 31)


def test_facts_are_available_the_day_after_filing():
    df = edgar.parse_facts(payload([fact()]), 1)
    assert df.loc[0, "available_at"] == D(2024, 5, 3)


def test_restatement_is_a_second_row():
    restated = fact(val=90, accn="A-9", filed="2025-05-01")
    df = edgar.parse_facts(payload([fact(), restated]), 1)
    assert list(df["value"]) == [100, 90]


def test_facts_skip_other_tags_forms_and_old_filings():
    assert edgar.parse_facts(payload([fact()], tag="SomethingElse"), 1).empty
    assert edgar.parse_facts(payload([fact(form="S-1")]), 1).empty
    assert edgar.parse_facts(payload([fact(filed="2012-05-02")]), 1).empty


def test_balance_sheet_items_have_no_start():
    entry = fact()
    del entry["start"]
    assert edgar.parse_facts(payload([entry], tag="Assets"), 1).loc[0, "period_start"] is None


def test_find_companies_rejects_a_reused_ticker():
    changes = pd.DataFrame(
        {
            "effective_date": [D(2020, 1, 1), D(2021, 1, 1), D(2010, 1, 1)],
            "added": [None, None, None],
            "removed": ["GAP", "XYZ", "OLD"],
            "removed_name": ["The Gap", "Xylo Zinc", "Old Co"],
        }
    )
    sec = {
        "0": {"cik_str": 11, "ticker": "GAP", "title": "GAP INC"},
        "1": {"cik_str": 22, "ticker": "XYZ", "title": "Block, Inc."},
        "2": {"cik_str": 33, "ticker": "OLD", "title": "Old Co"},
    }
    found = edgar.find_companies([("GOOGL", 44), ("GOOG", 44)], changes, sec)
    assert found == {44: "GOOG", 11: "GAP"}  # XYZ is another company now; OLD left before START


def test_old_sec_numbers_are_loaded_without_a_ticker():
    companies = edgar.with_predecessors([(1, "AAPL"), (2, "XOM")])
    assert companies[:2] == [(1, "AAPL", "AAPL"), (2, "XOM", "XOM")]
    assert companies[2:] == [(34088, None, "XOM (old SEC number)")]
