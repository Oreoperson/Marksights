"""Ask the trained model about a company today, and see why it answered that.

    python -m marksights.model.predict AAPL MSFT

This is the model's own view, from raw data only. Analyst reports are never used.
"""

from __future__ import annotations

import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd

from marksights.model import dataset
from marksights.model.features import FEATURES, MACRO_FEATURES
from marksights.model.train import OUTPUT


def drivers(model, X: pd.DataFrame) -> pd.DataFrame:
    """How much each feature pushed each row towards Buy (+) or Sell (-).

    These are SHAP values, which LightGBM can calculate itself. For each class
    it returns one number per feature plus a constant.
    """
    parts = np.asarray(model.predict_proba(X, pred_contrib=True))
    parts = parts.reshape(len(X), 3, len(X.columns) + 1)[:, :, :-1]
    return pd.DataFrame(parts[:, dataset.BUY] - parts[:, dataset.SELL], X.index, X.columns)


def describe_value(name: str, value: float, rank: float) -> str:
    if pd.isna(value):
        return "not reported"
    if name in MACRO_FEATURES:
        return f"{value:.3g}"
    return f"higher than {rank + 0.5:.0%} of the index"


def main() -> int:
    parser = argparse.ArgumentParser(description="The model's verdict on S&P 500 companies.")
    parser.add_argument("tickers", nargs="+", type=str.upper)
    args = parser.parse_args()

    if not (OUTPUT / "model.joblib").exists():
        print("No model yet. Run: python -m marksights.model.train")
        return 1
    saved = joblib.load(OUTPUT / "model.joblib")
    if saved["features"] != list(FEATURES):
        print("The features changed since training. Run: python -m marksights.model.train")
        return 1

    with dataset.connect_as_model() as conn:
        tables = dataset.load_tables(conn)
    market = tables.prices.loc[tables.prices["ticker"] == dataset.MARKET, "trade_date"]
    today = market.max()
    panel = dataset.build_panel(tables, [today])
    X = dataset.model_input(panel)
    probabilities = saved["model"].predict_proba(X)
    pushes = drivers(saved["model"], X)

    print(f"Using prices up to {today:%d %B %Y}")
    print("In testing: " + json.loads((OUTPUT / "backtest.json").read_text())["summary"])
    for ticker in args.tickers:
        row = panel.index[panel["ticker"] == ticker]
        if row.empty:
            print(f"\n{ticker}: not in the S&P 500 today, or no recent price")
            continue
        i = row[0]
        sell, hold, buy = probabilities[i]
        verdict = dataset.LABELS[int(np.argmax(probabilities[i]))]
        print(f"\n{ticker}: {verdict}   (Buy {buy:.0%}, Hold {hold:.0%}, Sell {sell:.0%})")
        strongest = pushes.loc[i].sort_values(key=abs, ascending=False).head(6)
        for name, push in strongest.items():
            towards = "Buy " if push > 0 else "Sell"
            detail = describe_value(name, panel.at[i, name], X.at[i, name])
            print(f"  {towards} {abs(push):.2f}  {FEATURES[name]} ({detail})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
