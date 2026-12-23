"""Tests against a real TimescaleDB. Skipped unless TEST_DATABASE_URL is set.

They create and drop their own database, so your data is never touched:
    TEST_DATABASE_URL=postgresql://marksights:marksights@localhost:5432/marksights pytest
"""

import datetime as dt
import os
import uuid

import pandas as pd
import psycopg
import pytest
from psycopg import conninfo

from marksights.db.apply import apply_schema
from marksights.ingest import edgar, load_prices, news, prices, refresh, universe

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")

D = dt.date
NY = "America/New_York"


@pytest.fixture(scope="module")
def database():
    name = f"marksights_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(URL, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
        try:
            yield conninfo.make_conninfo(URL, dbname=name)
        finally:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def conn(database):
    with psycopg.connect(database) as connection:
        apply_schema(connection)
        tables = "prices_daily, corporate_actions, fundamentals, filings, companies, news"
        connection.execute(f"TRUNCATE {', '.join('market.' + t for t in tables.split(', '))}")
        connection.commit()
        yield connection


def count(conn, table):
    return conn.execute(f"SELECT count(*) FROM market.{table}").fetchone()[0]


def bars(closes, first="2024-01-02", splits=None):
    """yfinance-shaped data for consecutive business days."""
    index = pd.bdate_range(first, periods=len(closes), tz=NY)
    columns = dict.fromkeys(["Open", "High", "Low", "Close", "Adj Close"], closes)
    extra = {"Volume": 100, "Dividends": 0.0, "Stock Splits": splits or 0.0}
    return pd.DataFrame(columns | extra, index=index)


def test_schema_can_be_applied_twice_and_keeps_data(conn):
    prices.save_prices(prices.parse_history(bars([10.0]), "KEEP"), conn)
    apply_schema(conn)
    assert count(conn, "prices_daily") == 1


def test_split_reloads_history_instead_of_mixing_scales(conn, monkeypatch):
    now = pd.Timestamp("2024-01-05 20:00", tz=NY)
    monkeypatch.setattr(prices, "fetch_history", lambda *args: bars([100.0, 102.0]))
    assert load_prices.update_ticker("AAA", conn, now) == "2 new"
    assert load_prices.update_ticker("AAA", conn, now) == "0 new"

    after = bars([50.0, 51.0, 52.0], splits=[0.0, 0.0, 2.0])
    monkeypatch.setattr(prices, "fetch_history", lambda *args: after)
    assert "reloaded" in load_prices.update_ticker("AAA", conn, now)
    closes = conn.execute("SELECT close FROM market.prices_daily ORDER BY trade_date").fetchall()
    assert closes == [(50.0,), (51.0,), (52.0,)]
    assert count(conn, "corporate_actions") == 1


def test_incomplete_reload_keeps_the_old_history(conn, monkeypatch):
    now = pd.Timestamp("2024-01-05 20:00", tz=NY)
    monkeypatch.setattr(prices, "fetch_history", lambda *args: bars([100.0, 102.0]))
    load_prices.update_ticker("AAA", conn, now)
    answers = [bars([50.0, 51.0]), bars([50.0])]
    monkeypatch.setattr(prices, "fetch_history", lambda *args: answers.pop(0))
    with pytest.raises(RuntimeError):
        load_prices.update_ticker("AAA", conn, now)
    conn.rollback()
    assert count(conn, "prices_daily") == 2


class FakeSec:
    def __init__(self):
        self.calls = []

    def get_json(self, url, max_age=None):
        self.calls.append(url)
        if "companyfacts" in url:
            quarter = {
                "start": "2024-04-01", "end": "2024-06-30", "val": 5, "accn": "A-1",
                "fy": 2024, "fp": "Q2", "form": "10-Q", "filed": "2024-08-01",
            }
            entries = [quarter, quarter | {"start": "2024-01-01", "val": 9}]
            return {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": entries}}}}}
        recent = {
            "accessionNumber": ["A-1"],
            "form": ["10-Q"],
            "reportDate": ["2024-06-30"],
            "acceptanceDateTime": ["2024-08-01T16:30:00.000Z"],
        }
        return {"name": "Test Co", "sic": "3571", "filings": {"recent": recent, "files": []}}


def test_company_keeps_quarter_and_year_to_date_and_downloads_facts_once(conn):
    sec = FakeSec()
    assert edgar.update_company(1, "TST", sec, conn) == (1, 2)
    assert edgar.update_company(1, "TST", sec, conn) == (0, 0)
    assert sum("companyfacts" in url for url in sec.calls) == 1
    edgar.save_facts(edgar.parse_facts(sec.get_json("companyfacts"), 1), conn)
    assert count(conn, "fundamentals") == 2


def test_universe_round_trip(conn):
    current = pd.DataFrame(
        {
            "ticker": [f"T{i}" for i in range(500)],
            "name": "Name",
            "sector": "Energy",
            "cik": range(500),
        }
    )
    changes = pd.DataFrame(
        {
            "effective_date": [D(2024, 6, 1), D(2019, 5, 1)],
            "added": ["T1", None],
            "removed": ["OLD", "DEAD"],
            "removed_name": ["Old Co", None],
        }
    )
    universe.save_universe(current, changes, conn)
    universe.save_universe(current, changes, conn)
    tickers, log = universe.load_universe(conn)
    assert len(tickers) == 500
    assert universe.members_as_of(tickers, log, D(2020, 1, 1)) == set(tickers) - {"T1"} | {"OLD"}
    with pytest.raises(ValueError, match="Did the page change"):
        universe.save_universe(current.head(3), changes, conn)


def test_news_is_saved_once(conn):
    story = {"id": 1, "datetime": 1700000000, "headline": "Apple opens store", "summary": ""}
    df = news.parse_news([story], "AAPL")
    assert (news.save_news(df, conn), news.save_news(df, conn)) == (1, 0)


def test_model_reader_sees_market_but_never_analyst(conn):
    conn.execute("SET ROLE model_reader")
    conn.execute("SELECT * FROM market.news")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("SELECT * FROM analyst.reports")


def test_status_runs(conn, capsys):
    refresh.print_status(conn)
    assert "Fundamentals" in capsys.readouterr().out


def test_redact_hides_keys():
    message = "400 for url 'https://x.test/?series_id=DFF&api_key=secret&file_type=json'"
    assert "secret" not in refresh.redact(message)
    assert "file_type=json" in refresh.redact(message)
