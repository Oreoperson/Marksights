"""Ask the trained model about a company today, and see why it answered that.

    python -m marksights.model.predict AAPL MSFT

This is the model's own view, from raw data only. Analyst reports are never used.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from marksights.model import dataset
from marksights.model.features import FEATURES, MACRO_FEATURES
from marksights.model.train import INPUTS, OUTPUT


def drivers(model, X: pd.DataFrame) -> pd.DataFrame:
    """How much each feature pushed each row towards Buy (+) or Sell (-).

    These are SHAP values, which LightGBM can calculate itself. For each class
    it returns one number per feature plus a constant.
    """
    parts = np.asarray(model.predict_proba(X, pred_contrib=True))
    parts = parts.reshape(len(X), 3, len(X.columns) + 1)[:, :, :-1]
    return pd.DataFrame(parts[:, dataset.BUY] - parts[:, dataset.SELL], X.index, X.columns)


CLEAR_LEAD = 0.10
NO_VIEW = "No clear view"


def verdict(probabilities) -> str:
    """The most likely outcome, if it leads the next one by at least 10 points.

    Without this, 36% against 34% would read as a firm "Sell", and the next small
    change to the model would turn it into a "Buy".
    """
    order = np.argsort(probabilities)
    if probabilities[order[-1]] - probabilities[order[-2]] < CLEAR_LEAD:
        return NO_VIEW
    return dataset.LABELS[order[-1]]


def describe(name: str, value: float, x: float) -> str:
    """`x` is what the model saw: for company features, a rank from -0.5 to 0.5."""
    if pd.isna(x):
        return "not reported"
    if name in MACRO_FEATURES:
        return f"{value:.3g}, the same for every company"
    return f"higher than {x + 0.5:.0%} of the index"


@dataclass
class View:
    """What the model thinks of every current S&P 500 member on one day."""

    date: pd.Timestamp  # of the last prices used
    tested: str  # how well the model did in testing, in one sentence
    panel: pd.DataFrame  # ticker and the raw features
    inputs: pd.DataFrame  # what the model saw
    probabilities: np.ndarray  # Sell, Hold, Buy
    pushes: pd.DataFrame

    def row(self, ticker: str) -> int | None:
        found = self.panel.index[self.panel["ticker"] == ticker]
        return None if found.empty else found[0]

    def drivers(self, row: int, count: int = 6) -> list[tuple[str, float, str]]:
        """The features that mattered most: description, push, and the company's value."""
        strongest = self.pushes.loc[row].sort_values(key=abs, ascending=False).head(count)
        return [
            (FEATURES[n], push, describe(n, self.panel.at[row, n], self.inputs.at[row, n]))
            for n, push in strongest.items()
        ]


def look() -> View:
    """Ask the saved model about today. Raises LookupError if there is no usable model."""
    if not (OUTPUT / "model.joblib").exists():
        raise LookupError("No model yet. Run: python -m marksights.model.train")
    saved = joblib.load(OUTPUT / "model.joblib")
    if saved["features"] != INPUTS:
        raise LookupError("The features changed. Run: python -m marksights.model.train")

    with dataset.connect_as_model() as conn:
        tables = dataset.load_tables(conn)
    market = tables.prices.loc[tables.prices["ticker"] == dataset.MARKET, "trade_date"]
    panel = dataset.build_panel(tables, [market.max()])
    X = dataset.model_input(panel)[INPUTS]
    return View(
        date=market.max(),
        tested=json.loads((OUTPUT / "backtest.json").read_text())["summary"],
        panel=panel,
        inputs=X,
        probabilities=saved["model"].predict_proba(X),
        pushes=drivers(saved["model"].model, X),
    )


def show_drivers(view: View, row: int) -> None:
    for name, push, detail in view.drivers(row):
        print(f"  {'Buy ' if push > 0 else 'Sell'} {abs(push):.2f}  {name} ({detail})")


def main() -> int:
    parser = argparse.ArgumentParser(description="The model's verdict on S&P 500 companies.")
    parser.add_argument("tickers", nargs="+", type=str.upper)
    args = parser.parse_args()
    try:
        view = look()
    except LookupError as error:
        print(error)
        return 1

    print(f"Using prices up to {view.date:%d %B %Y}")
    print("In testing: " + view.tested)
    for ticker in args.tickers:
        i = view.row(ticker)
        if i is None:
            print(f"\n{ticker}: not in the S&P 500 today, or no recent price")
            continue
        sell, hold, buy = p = view.probabilities[i]
        print(f"\n{ticker}: {verdict(p)}   (Buy {buy:.0%}, Hold {hold:.0%}, Sell {sell:.0%})")
        show_drivers(view, i)
    return 0


if __name__ == "__main__":
    sys.exit(main())
