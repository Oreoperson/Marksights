"""Tests against a real TimescaleDB. Skipped unless TEST_DATABASE_URL is set.

They create and drop their own database, so your data is never touched:
    TEST_DATABASE_URL=postgresql://marksights:marksights@localhost:5432/marksights pytest
"""

import datetime as dt
import os
import threading
import time
import uuid
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psycopg
import pytest
from psycopg import conninfo
from starlette.testclient import TestClient
from test_insiders import QUARTER, form_xml
from test_reports import PDF, FakeGemini, answer, source

from marksights import compare
from marksights.db.apply import apply_schema
from marksights.ingest import edgar, insiders, load_prices, news, prices, refresh, universe
from marksights.model import dataset, predict
from marksights.reports import read
from marksights.web import app as web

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
        tables += ", insider_filings, insider_trades, insider_loads"
        connection.execute(f"TRUNCATE {', '.join('market.' + t for t in tables.split(', '))}")
        connection.execute("TRUNCATE analyst.reports CASCADE")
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


def test_history_cut_short_is_loaded_again_from_the_start(conn, monkeypatch):
    now = pd.Timestamp("2024-06-03 20:00", tz=NY)
    monkeypatch.setattr(prices, "fetch_history", lambda *args: bars([10.0], first="2024-05-31"))
    load_prices.update_ticker("AAA", conn, now)

    starts = []

    def full(ticker, start, end):
        starts.append(start)
        return bars([10.0] * 109)  # 2 January to 31 May

    monkeypatch.setattr(prices, "fetch_history", full)
    assert load_prices.update_ticker("AAA", conn, now) == "108 new"
    load_prices.update_ticker("AAA", conn, now)
    assert starts == [load_prices.START, D(2024, 5, 21)]


def test_reused_ticker_is_removed_but_a_real_former_member_is_kept(conn, monkeypatch):
    now = pd.Timestamp("2024-06-03 20:00", tz=NY)
    monkeypatch.setattr(prices, "fetch_history", lambda *args: bars([10.0] * 40))
    load_prices.update_ticker("SE", conn, now)  # stored before the check existed
    assert load_prices.update_ticker("SE", conn, now, D(2017, 2, 28)) == load_prices.NOT_THE_MEMBER
    assert count(conn, "prices_daily") == 0
    assert load_prices.update_ticker("OLD", conn, now, D(2024, 1, 31)) == "40 new"
    assert load_prices.update_ticker("OLD", conn, now, D(2024, 1, 31)) == "0 new"


def test_lost_connection_stops_the_price_step(conn, monkeypatch):
    changes = pd.DataFrame(columns=["effective_date", "added", "removed", "removed_name"])
    monkeypatch.setattr(universe, "load_universe", lambda conn: (["AAA"], changes))
    monkeypatch.setattr(load_prices, "RETRY_SECONDS", 0)
    monkeypatch.setattr(load_prices, "PAUSE_SECONDS", 0)

    def offline(*args):
        raise ConnectionError("no internet")

    monkeypatch.setattr(prices, "fetch_history", offline)
    with pytest.raises(RuntimeError, match="internet connection"):
        load_prices.refresh(conn)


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


class FakeInsiderSite:
    """Plays the SEC: the quarterly file for 2024 Q1, and single forms filed after it."""

    def __init__(self):
        self.asked = []
        self.forms = {"A-1": "2024-03-31", "A-8": "2024-04-03"}
        self.broken = set()

    def get_bytes(self, url):
        self.asked.append(url.rsplit("/", 1)[-1])
        if url == insiders.PAGE:
            return b'<a href="/files/x/2024q1_form345.zip">'
        if url.endswith(".zip"):
            return QUARTER
        return b"<html>" if any(name in url for name in self.broken) else form_xml()

    def get_json(self, url):
        return {"filings": {"recent": {
            "accessionNumber": list(self.forms),
            "filingDate": list(self.forms.values()),
            "form": ["4"] * len(self.forms),
            "primaryDocument": ["xslF345X05/form4.xml"] * len(self.forms),
        }}}


def test_insider_trades_are_loaded_once_and_kept_up_to_date(conn, monkeypatch, capsys):
    site = FakeInsiderSite()
    monkeypatch.setattr(insiders, "JsonClient", lambda client, per_second: site)
    monkeypatch.setattr(insiders, "get_settings", lambda: SimpleNamespace(sec_user_agent="a@b.c"))
    edgar.save_company(7, "SEVN", "Seven Inc", None, conn)

    insiders.refresh(conn)
    assert site.asked[1:] == ["2024q1_form345.zip", "form4.xml"]  # A-1 was in the quarterly file
    assert (count(conn, "insider_filings"), count(conn, "insider_trades")) == (3, 3)

    site.asked.clear()
    insiders.refresh(conn)
    assert len(site.asked) == 1  # only the page with the links

    edgar.save_company(99, "NEW", "New Member Inc", None, conn)
    insiders.refresh(conn)
    assert "2024q1_form345.zip" in site.asked  # a new company needs the old files again
    assert (count(conn, "insider_filings"), count(conn, "insider_trades")) == (4, 4)

    # An unreadable form is skipped and tried again. It doesn't stop the others.
    site.forms |= {"A-10": "2024-04-05", "A-11": "2024-04-05"}
    site.broken = {"/A10/"}
    insiders.refresh(conn)
    assert "SEVN A-10 (ParseError)" in capsys.readouterr().out
    site.broken = set()
    insiders.refresh(conn)
    assert count(conn, "insider_filings") == 6


def test_the_model_reads_insider_trades_without_corrections_or_outside_owners(conn, database):
    filings, trades = insiders.parse_quarter(QUARTER, {7})
    insiders.save(filings, trades, conn)
    for name, changes in {"C": {"form_type": "4/A"}, "T": {"is_director": False, "is_officer": False}}.items():
        copy = filings.head(1).assign(accession_no=name, **changes)
        insiders.save(copy, trades.assign(accession_no=name), conn)
    conn.commit()
    reader = conninfo.make_conninfo(database, user="model_reader", password="model_reader")
    with psycopg.connect(reader) as model:
        found = dataset.load_insiders(model)
    assert sorted(found["code"].fillna("-")) == ["-", "P", "S"]
    assert set(found["owner_cik"]) == {60, 61}


def test_universe_round_trip(conn):
    current = pd.DataFrame(
        {
            "ticker": [f"T{i}" for i in range(500)],
            "name": "Name",
            "sector": "Energy",
            "cik": range(500),
            "added_on": [pd.Timestamp("2020-05-01"), *[pd.NaT] * 499],
        }
    )
    changes = pd.DataFrame(
        {
            "effective_date": [D(2024, 6, 1), D(2019, 5, 1), D(2018, 5, 1)],
            "added": ["T1", None, "T2"],
            "removed": ["OLD", "DEAD", None],
            "removed_name": ["Old Co", None, None],
        }
    )
    universe.save_universe(current, changes, conn)
    universe.save_universe(current, changes, conn)
    tickers, log = universe.load_universe(conn)
    assert len(tickers) == 500
    assert universe.members_as_of(tickers, log, D(2020, 1, 1)) == set(tickers) - {"T1"} | {"OLD"}
    assert universe.all_tickers_since(tickers, log, D(2015, 1, 1)) == set(tickers) | {"OLD", "DEAD"}
    assert universe.left_index_on(tickers, log) == {"OLD": D(2024, 6, 1), "DEAD": D(2019, 5, 1)}
    with pytest.raises(ValueError, match="Did the page change"):
        universe.save_universe(current.head(3), changes, conn)


def test_news_is_saved_once(conn):
    story = {"id": 1, "datetime": 1700000000, "headline": "Apple opens store", "summary": ""}
    df = news.parse_news([story], "AAPL")
    assert (news.save_news(df, conn), news.save_news(df, conn)) == (1, 0)


def test_model_reader_sees_market_but_never_analyst(conn):
    conn.execute("SET ROLE model_reader")
    conn.execute("SELECT * FROM market.news")
    for table in ("reports", "report_findings"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
            conn.execute(f"SELECT * FROM analyst.{table}")


def test_a_report_is_stored_once_and_gemini_is_asked_once(conn, tmp_path, capsys):
    path = tmp_path / "acme.pdf"
    path.write_bytes(PDF)
    invented = {"value": 300, "currency": "USD", "source": source("We see it at $300.")}
    gemini = FakeGemini(answer(price_target=invented))
    read.read_file(path, conn, gemini)
    read.read_file(path, conn, gemini)
    assert len(gemini.requests) == 1
    query = "SELECT ticker, rating, rating_as_written, price_target, published_at FROM"
    stored = conn.execute(f"{query} analyst.reports").fetchall()
    assert stored == [("ACME", "Buy", "Overweight", None, D(2026, 12, 14))]
    assert "price target 300" in capsys.readouterr().out

    # Read again on purpose: the new reading replaces the old one, findings included.
    gemini = FakeGemini(answer())
    read.read_file(path, conn, gemini, again=True)
    assert conn.execute(f"{query} analyst.reports").fetchall()[0][3] == 250
    kinds = conn.execute("SELECT kind FROM analyst.report_findings ORDER BY position").fetchall()
    assert [k for (k,) in kinds] == ["rating", "date", "target", "price", "projection", "thesis", "risk"]


def test_status_runs(conn, capsys):
    refresh.print_status(conn)
    assert "Fundamentals" in capsys.readouterr().out


def test_redact_hides_keys():
    message = "400 for url 'https://x.test/?series_id=DFF&api_key=secret&file_type=json'"
    assert "secret" not in refresh.redact(message)
    assert "file_type=json" in refresh.redact(message)


def test_model_loads_its_data_without_access_to_analyst_views(conn, database, monkeypatch):
    prices.save_prices(prices.parse_history(bars([10.0, 11.0]), "SPY"), conn)
    settings = type("Settings", (), {"database_url": database})
    monkeypatch.setattr(dataset, "get_settings", lambda: settings)
    with dataset.connect_as_model() as model_conn:
        tables = dataset.load_tables(model_conn)
    assert list(tables.prices["close"]) == [10.0, 11.0]
    assert tables.prices["trade_date"].iloc[0] == pd.Timestamp("2024-01-02")

    conn.execute("GRANT USAGE ON SCHEMA analyst TO model_reader")
    conn.commit()
    try:
        with pytest.raises(RuntimeError, match="must not"):
            dataset.connect_as_model()
    finally:
        apply_schema(conn)  # takes the access away again


def store_report(conn, published, broker="Example Securities", **changes):
    row = {
        "ticker": "ACME", "broker": broker, "published_at": published, "rating": "Buy",
        "rating_as_written": "Overweight", "price_target": 400.0, "currency": "USD",
        "horizon_months": 12, "price_then": 320.0,
    } | changes  # fmt: skip
    names = ", ".join(f"%({n})s" for n in row)
    conn.execute(f"INSERT INTO analyst.reports ({', '.join(row)}) VALUES ({names})", row)


def test_only_the_newest_report_of_each_broker_is_compared(conn):
    store_report(conn, D(2026, 6, 1), rating="Hold")
    store_report(conn, D(2026, 9, 1), rating="Buy")
    store_report(conn, D(2026, 5, 1), broker="Other Bank", rating="Sell")
    store_report(conn, D(2026, 5, 1), ticker="ZZZ")
    found = [(r.broker, r.rating) for r in compare.load_reports(conn, ["ACME"])]
    assert found == [("Example Securities", "Buy"), ("Other Bank", "Sell")]
    assert len(compare.load_reports(conn, [])) == 3


def test_comparison_undoes_a_split_after_the_report(conn, capsys):
    # A $400 target, then a 4-for-1 split: $100 in today's shares, which trade at $80.
    split = [0.0] * 49 + [4.0]
    history = prices.parse_history(bars([80.0] * 50, first="2026-10-01", splits=split), "ACME")
    prices.save_prices(history, conn)
    prices.save_actions(
        prices.parse_actions(bars([80.0] * 50, first="2026-10-01", splits=split), "ACME"), conn
    )
    store_report(conn, D(2026, 10, 5))
    panel = pd.DataFrame({"ticker": ["ACME", "B", "C", "D"]})
    chances = np.array([[0.6, 0.3, 0.1], *[[0.3, 0.4, 0.3]] * 3])  # ACME comes last
    view = predict.View(pd.Timestamp("2026-12-09"), "", panel, panel, chances, chances[:, 2] - chances[:, 0], panel)
    view.drivers = lambda row: [("Volatility", -0.2, "high")]

    report = compare.load_reports(conn, [])[0]
    compare.show(report, view, conn, D(2026, 12, 10))
    text = capsys.readouterr().out
    assert "CONTRADICTS: the report says Buy, the model says Sell" in text
    assert "Target: 100.00 against 80.00 now, +25% to go" in text
    assert "It was +25% when written" in text

    compare.show(report, view, conn, D(2027, 11, 1))
    text = capsys.readouterr().out
    assert "OUT OF DATE" in text and "CONTRADICTS" not in text


def test_terminal_shows_reports_before_and_after_the_model_answers(conn, database, monkeypatch):
    prices.save_prices(prices.parse_history(bars([80.0, 82.0]), "ACME"), conn)
    store_report(conn, D(2026, 10, 5), published_at=dt.date.today())
    conn.commit()
    settings = type("Settings", (), {"database_url": database})
    monkeypatch.setattr(web, "get_settings", lambda: settings)
    panel = pd.DataFrame({"ticker": ["ACME"], "size": 24.0, "earnings_yield": 0.05,
                          "sales_growth": 0.1, "operating_margin": 0.2})  # fmt: skip
    chances = np.array([[0.1, 0.3, 0.6]])
    view = predict.View(pd.Timestamp("2024-01-03"), "", panel, panel, chances, chances[:, 2] - chances[:, 0], panel)
    view.drivers = lambda row: []
    may_answer = threading.Event()
    monkeypatch.setattr(predict, "look", lambda: may_answer.wait(10) and view)
    monkeypatch.setattr(web, "model_view", web.ModelView())

    with TestClient(web.app, base_url="http://localhost") as client:
        assert "ACME" in [c["ticker"] for c in client.get("/api/companies").json()]
        assert client.get("/api/company/nope").status_code == 404
        company = client.get("/api/company/acme").json()
        assert company["closes"] == [["2024-01-02", 80.0], ["2024-01-03", 82.0]]

        first = client.get("/api/company/ACME/verdict").json()
        assert (first["status"], first["reports"][0]["verdict"]) == ("thinking", "Not compared")
        may_answer.set()
        for _ in range(100):
            answer = client.get("/api/company/ACME/verdict").json()
            if answer["status"] != "thinking":
                break
            time.sleep(0.05)
        assert answer["model"]["verdict"] == "Buy"
        assert answer["reports"][0]["verdict"] == "Supports"
        assert client.get("/api/reports").json()["reports"][0]["ticker"] == "ACME"
