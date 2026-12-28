"""Compare analyst reports with the model's own view.

    python -m marksights.compare          # every company we have a report on
    python -m marksights.compare AAPL     # just this one

This is the only place where analyst views and the model meet. The model has
already made up its mind by then: it reads its data as model_reader, which cannot
open the analyst schema, and nothing here is passed back to it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import psycopg
from psycopg.rows import namedtuple_row

from marksights.config import get_settings
from marksights.db.apply import apply_schema
from marksights.model import predict

SUPPORTS, NEUTRAL, CONTRADICTS = "Supports", "Neutral", "Contradicts"
OUT_OF_DATE, NOT_COMPARED = "Out of date", "Not compared"

HORIZON = 12  # months, when the report gives none: what brokers normally mean
DAYS_A_MONTH = 21  # trading days
OLD_PRICE = 14  # days
ENOUGH_HISTORY = 3 * 252  # periods needed before a share of them means anything


def judge(rating: str, probabilities) -> tuple[str, str]:
    """Does the model back the report's rating? Returns the verdict and why."""
    model = predict.verdict(probabilities)
    if model == predict.NO_VIEW:
        return NEUTRAL, "the model has no clear view"
    if model == rating:
        return SUPPORTS, f"both say {rating}"
    if {model, rating} == {"Buy", "Sell"}:
        return CONTRADICTS, f"the report says {rating}, the model says {model}"
    return NEUTRAL, f"the report says {rating}, the model says {model}, one step apart"


def months_left(published: dt.date, horizon: int, today: dt.date) -> float:
    end = pd.Timestamp(published) + pd.DateOffset(months=horizon)
    return (end - pd.Timestamp(today)).days / (365.25 / 12)


@dataclass
class TargetCheck:
    target: float  # in today's shares
    price: float
    move: float  # still needed to reach the target
    months: int  # left to get there
    share: float | None  # of past periods this long with a move at least this big
    since: dt.date


def check_target(target: float, closes: pd.Series, months: float) -> TargetCheck:
    """How often has this share moved as much as the target needs, in the time left?

    Counts every past period of that length, so neighbouring ones overlap a lot.
    It is a sense of scale, not a probability.
    """
    price = float(closes.iloc[-1])
    move = target / price - 1
    months = max(1, round(months))
    past = (closes / closes.shift(months * DAYS_A_MONTH) - 1).dropna()
    share = None
    if len(past) >= ENOUGH_HISTORY:
        share = float(np.mean(past >= move) if move >= 0 else np.mean(past <= move))
    return TargetCheck(target, price, move, months, share, closes.index[0])


def load_reports(conn, tickers: list[str]) -> list:
    """The newest report from each broker on each company."""
    with conn.cursor(row_factory=namedtuple_row) as cursor:
        return cursor.execute(
            """
            SELECT DISTINCT ON (ticker, coalesce(broker, file_name)) *
            FROM analyst.reports
            WHERE %(tickers)s::text[] = '{}' OR ticker = ANY(%(tickers)s)
            ORDER BY ticker, coalesce(broker, file_name),
                     published_at DESC NULLS LAST, read_at DESC
            """,
            {"tickers": tickers},
        ).fetchall()


def load_closes(conn, ticker: str) -> pd.Series:
    rows = conn.execute(
        "SELECT trade_date, close FROM market.prices_daily"
        " WHERE ticker = %s AND close IS NOT NULL ORDER BY trade_date",
        (ticker,),
    ).fetchall()
    return pd.Series(dict(rows), dtype=float)


def splits_since(conn, ticker: str, published: dt.date) -> float:
    """A $400 target from before a 4-for-1 split is a $100 target now."""
    rows = conn.execute(
        "SELECT value FROM market.corporate_actions"
        " WHERE ticker = %s AND kind = 'split' AND ex_date > %s",
        (ticker, published),
    ).fetchall()
    return float(np.prod([value for (value,) in rows]))


@dataclass
class Comparison:
    verdict: str
    why: str
    target: TargetCheck | None = None
    target_note: str = ""  # why there is no target check


def assess(report, view: predict.View | None, conn, today: dt.date) -> Comparison:
    """Everything we can say about one report. `view` is None while there is no model."""
    left = float(report.horizon_months or HORIZON)
    if report.published_at:
        left = months_left(report.published_at, int(left), today)
    if left <= 0:
        return Comparison(OUT_OF_DATE, "the period this report was about has ended")

    row = view.row(report.ticker) if view else None
    if report.rating is None:
        result = Comparison(NOT_COMPARED, "the report has no confirmed Buy, Hold or Sell rating")
    elif view is None:
        result = Comparison(NOT_COMPARED, "there is no model answer yet")
    elif row is None:
        why = "the model only covers S&P 500 companies with recent prices"
        result = Comparison(NOT_COMPARED, why)
    else:
        result = Comparison(*judge(report.rating, view.probabilities[row]))

    if not report.price_target:
        result.target_note = "the report has no confirmed price target"
    elif report.currency not in (None, "USD"):
        result.target_note = f"it is in {report.currency}, and our prices are in USD"
    else:
        closes = load_closes(conn, report.ticker)
        if closes.empty or (today - closes.index[-1]).days > OLD_PRICE:
            result.target_note = "we have no recent price"
        else:
            splits = splits_since(conn, report.ticker, report.published_at or today)
            result.target = check_target(report.price_target / splits, closes, left)
    return result


def explain_target(check: TargetCheck) -> str:
    if check.share is None:
        return "Not enough price history to say how unusual that move would be"
    direction = "risen" if check.move >= 0 else "fallen"
    return (
        f"The share has {direction} that much in {check.share:.0%} of"
        f" {check.months}-month periods since {check.since:%Y}"
    )


def show(report, view: predict.View, conn, today: dt.date) -> None:
    date = f"{report.published_at:%d %B %Y}" if report.published_at else "date not confirmed"
    print(f"\n{report.ticker}: {report.broker or report.file_name}, {date}")
    result = assess(report, view, conn, today)
    print(f"  {result.verdict.upper()}: {result.why}")
    if result.verdict == OUT_OF_DATE:
        return

    row = view.row(report.ticker)
    if report.rating:
        print(f"  Report: {report.rating} ({report.rating_as_written})")
    if row is not None:
        sell, hold, buy = p = view.probabilities[row]
        print(f"  Model:  {predict.verdict(p)} (Buy {buy:.0%}, Hold {hold:.0%}, Sell {sell:.0%})")
    if check := result.target:
        print(
            f"  Target: {check.target:,.2f} against {check.price:,.2f} now, {check.move:+.0%} to go"
        )
        if report.price_then:
            print(f"    It was {report.price_target / report.price_then - 1:+.0%} when written")
        print(f"    {explain_target(check)}")
    else:
        print(f"  Target: not checked, because {result.target_note}")
    if row is not None:
        print("  What moved the model most:")
        predict.show_drivers(view, row)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare analyst reports with the model.")
    parser.add_argument("tickers", nargs="*", type=str.upper)
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")  # stars, when Windows saves the output to a file

    with psycopg.connect(get_settings().database_url) as conn:
        apply_schema(conn)
        reports = load_reports(conn, args.tickers)
        conn.commit()
        if not reports:
            print("No reports stored for that. Run: python -m marksights.reports.read")
            return 1
        try:
            view = predict.look()
        except LookupError as error:
            print(error)
            return 1
        print(f"Using prices up to {view.date:%d %B %Y}")
        print("The model in testing: " + view.tested)
        for report in reports:
            show(report, view, conn, dt.date.today())
    return 0


if __name__ == "__main__":
    sys.exit(main())
