"""The terminal's web server: it answers the page's questions from the database.

Everything runs on this PC. The page asks for one company at a time, and the
model's view of the whole index is worked out once and kept until prices or the
model change.
"""

from __future__ import annotations

import datetime as dt
import math
import threading
from bisect import bisect_right
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import psycopg
from fastapi import Depends, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from marksights import compare
from marksights.config import get_settings
from marksights.model import predict
from marksights.model.dataset import MARKET

STATIC = Path(__file__).with_name("static")


class ModelView:
    """The model's view of today, worked out in the background because it takes a while."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._made_from = None  # which prices and which model the answer belongs to
        self._view: predict.View | None = None
        self._problem = ""
        self._busy = False

    def get(self, conn) -> tuple[str, predict.View | None, str]:
        """Returns ready, thinking or unavailable, then the view and the problem."""
        made_from = self._sources(conn)
        with self._lock:
            if made_from != self._made_from and not self._busy:
                self._busy = True
                threading.Thread(target=self._work, args=(made_from,), daemon=True).start()
            if self._busy:
                return "thinking", None, ""
            if self._view is None:
                return "unavailable", None, self._problem
            return "ready", self._view, ""

    @staticmethod
    def _sources(conn) -> tuple:
        newest = conn.execute(
            "SELECT max(trade_date) FROM market.prices_daily WHERE ticker = %s", (MARKET,)
        ).fetchone()[0]
        file = predict.OUTPUT / "model.joblib"
        return newest, file.stat().st_mtime if file.exists() else None

    def _work(self, made_from: tuple) -> None:
        view, problem = None, ""
        try:
            view = predict.look()
        except LookupError as error:
            problem = str(error)
        except Exception as error:  # noqa: BLE001 - the page must hear about it, whatever it is
            problem = f"The model could not answer: {type(error).__name__}: {error}"
        with self._lock:
            self._view, self._problem = view, problem
            self._made_from, self._busy = made_from, False


def database() -> Iterator[psycopg.Connection]:
    with psycopg.connect(get_settings().database_url) as conn:
        yield conn


Database = Annotated[psycopg.Connection, Depends(database)]
model_view = ModelView()

app = FastAPI(title="Marksights", docs_url=None, redoc_url=None)
# Only answer to this PC's own name, so no website can reach the terminal through the browser.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


def number(value) -> float | None:
    """JSON has no NaN or infinity, so those become null."""
    return None if value is None or not math.isfinite(value) else float(value)


@app.get("/api/companies")
def companies(conn: Database) -> list[dict]:
    """Everything the search box can find: today's index, and companies with a report."""
    rows = conn.execute(
        """
        SELECT ticker, name FROM market.sp500_members
        UNION ALL
        SELECT ticker, min(company) FROM analyst.reports
        WHERE ticker NOT IN (SELECT ticker FROM market.sp500_members) GROUP BY ticker
        ORDER BY ticker
        """
    ).fetchall()
    return [{"ticker": ticker, "name": name or ticker} for ticker, name in rows]


@app.get("/api/company/{ticker}")
def company(ticker: str, conn: Database) -> dict:
    ticker = ticker.upper()
    member = conn.execute(
        "SELECT name, sector FROM market.sp500_members WHERE ticker = %s", (ticker,)
    ).fetchone()
    report = conn.execute(
        "SELECT company FROM analyst.reports WHERE ticker = %s LIMIT 1", (ticker,)
    ).fetchone()
    prices = conn.execute(
        "SELECT trade_date, close, adj_close, volume FROM market.prices_daily"
        " WHERE ticker = %s AND close IS NOT NULL ORDER BY trade_date",
        (ticker,),
    ).fetchall()
    if not (member or report or prices):
        raise HTTPException(404, f"We have nothing on {ticker}")
    news = conn.execute(
        "SELECT headline, publisher, url, available_at FROM market.news"
        " WHERE ticker = %s ORDER BY available_at DESC LIMIT 8",
        (ticker,),
    ).fetchall()
    return {
        "ticker": ticker,
        "name": (member or report or (ticker,))[0] or ticker,
        "sector": member[1] if member else None,
        "price": latest(prices),
        "closes": [[day.isoformat(), close] for day, close, _, _ in prices],
        "news": [
            {"headline": h, "publisher": p, "url": u, "at": at.isoformat()} for h, p, u, at in news
        ],
    }


def latest(prices: list[tuple]) -> dict | None:
    if not prices:
        return None
    day, close, _, volume = prices[-1]
    days, adjusted = [row[0] for row in prices], [row[2] for row in prices]

    def gain(months: int) -> float | None:
        """Total return, dividends included, since the last close on or before that day."""
        start = (pd.Timestamp(day) - pd.DateOffset(months=months)).date()
        i = bisect_right(days, start) - 1
        if i < 0 or not adjusted[i] or not adjusted[-1]:
            return None
        return number(adjusted[-1] / adjusted[i] - 1)

    before = prices[-2][1] if len(prices) > 1 else None
    return {
        "date": day.isoformat(),
        "close": close,
        "change": number(close / before - 1) if before else None,
        "volume": volume,
        "return_3m": gain(3),
        "return_1y": gain(12),
    }


@app.get("/api/company/{ticker}/verdict")
def verdict(ticker: str, conn: Database) -> dict:
    """The model's view and every report. The page asks again while `status` is thinking."""
    ticker = ticker.upper()
    status, view, problem = model_view.get(conn)
    row = view.row(ticker) if view else None
    if status == "ready" and row is None:
        problem = "The model only covers S&P 500 companies with recent prices."
    return {
        "status": status,
        "problem": problem,
        "model": describe_model(view, row) if row is not None else None,
        "reports": [
            describe_report(report, view, conn) for report in compare.load_reports(conn, [ticker])
        ],
    }


def describe_model(view: predict.View, row: int) -> dict:
    sell, _, buy = (float(p) for p in view.probabilities[row])
    usual_sell, _, usual_buy = (float(p) for p in view.probabilities.mean(axis=0))
    facts = view.panel.loc[row]

    def fact(name: str) -> float | None:
        return number(facts[name]) if pd.notna(facts[name]) else None

    size, earnings = fact("size"), fact("earnings_yield")
    return {
        "date": view.date.date().isoformat(),
        "verdict": view.verdict(row),
        "rank": view.rank(row),
        "companies": len(view.places),
        "place": float(view.places[row]),  # 0 is worst, 1 is best
        "buy": buy,
        "usual_buy": usual_buy,
        "sell": sell,
        "usual_sell": usual_sell,
        "tested": view.tested,
        "drivers": [
            {"name": name, "push": float(push), "detail": detail}
            for name, push, detail in view.drivers(row)
        ],
        "facts": {
            "market_value": float(np.exp(size)) if size else None,
            "price_to_earnings": 1 / earnings if earnings and earnings > 0 else None,
            "sales_growth": fact("sales_growth"),
            "operating_margin": fact("operating_margin"),
        },
    }


def describe_report(report, view: predict.View | None, conn) -> dict:
    result = compare.assess(report, view, conn, dt.date.today())
    findings = conn.execute(
        "SELECT kind, label, period, value, unit, quote, page FROM analyst.report_findings"
        " WHERE report_id = %s ORDER BY position",
        (report.report_id,),
    ).fetchall()
    names = ("kind", "label", "period", "value", "unit", "quote", "page")
    target = result.target
    return {
        "ticker": report.ticker,
        "company": report.company,
        "broker": report.broker or report.file_name,
        "published": report.published_at and report.published_at.isoformat(),
        "rating": report.rating,
        "rating_as_written": report.rating_as_written,
        "price_target": report.price_target,
        "currency": report.currency,
        "verdict": result.verdict,
        "why": result.why,
        "target": target
        and {
            "value": target.target,
            "move": target.move,
            "explained": compare.explain_target(target),
        },
        "target_note": result.target_note,
        "findings": [dict(zip(names, finding, strict=True)) for finding in findings],
    }


@app.get("/api/reports")
def reports(conn: Database) -> dict:
    """The report library: the newest report of each broker on each company."""
    status, view, problem = model_view.get(conn)
    found = [describe_report(report, view, conn) for report in compare.load_reports(conn, [])]
    for report in found:
        del report["findings"]
    found.sort(key=lambda report: report["published"] or "", reverse=True)
    return {"status": status, "problem": problem, "reports": found}


app.mount("/", StaticFiles(directory=STATIC, html=True), name="page")
