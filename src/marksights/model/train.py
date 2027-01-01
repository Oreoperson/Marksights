"""Train the model and test it honestly on years it has not seen.

    python -m marksights.model.train             build the data, test on 2019 to 2024, save the model
    python -m marksights.model.train --holdout   also score the final year. Do this ONCE, at the end.

The test copies real life. To predict 2021, the model may only learn from rows
whose 12-month outcome was already known a month before 2021 began.

Every version tried is listed in docs/experiments.md, with the reason for the choice.

The final year (HOLDOUT_YEAR) is kept back. Each time you look at a score and
change the model, you fit it a little to that score, so one year must stay unseen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import log_loss

from marksights.model import dataset
from marksights.model.features import (
    FEATURES,
    IN_SECTOR,
    INSIDER_FEATURES,
    MACRO_FEATURES,
    SECTOR_FEATURES,
    STOCK_FEATURES,
)
from marksights.model.models import EMBARGO, BaseRates, Ranker, Simple, Trees, call, places

TEST_YEARS = range(2019, 2025)
HOLDOUT_YEAR = 2025
OUTPUT = Path("models")

# Each model is tested with and without insider trades, to see what they add.
ALL_INPUTS = list(FEATURES)
ALL_SECTOR_INPUTS = [*SECTOR_FEATURES, *MACRO_FEATURES, "vol_12m"]
INPUTS = [name for name in ALL_INPUTS if name not in INSIDER_FEATURES]
SECTOR_INPUTS = [
    name for name in ALL_SECTOR_INPUTS if name.removesuffix(IN_SECTOR) not in INSIDER_FEATURES
]
PROBABILITIES = ["p_sell", "p_hold", "p_buy"]


MODELS = {  # name: (how to make it, which features it sees)
    "base rates": (BaseRates, INPUTS),
    "simple": (Simple, [name for name in STOCK_FEATURES if name not in INSIDER_FEATURES]),
    "lightgbm": (Trees, INPUTS),
    "ranker": (Ranker, SECTOR_INPUTS),
    "lightgbm+ins": (Trees, ALL_INPUTS),
    "ranker+ins": (Ranker, ALL_SECTOR_INPUTS),
}
WITH_INSIDERS = ["lightgbm+ins", "ranker+ins"]
IN_USE = "lightgbm"  # the one that is saved. docs/experiments.md says when to change it
KNOWN_LATER = ["date", "label_known", "relative_return"]


def training_rows(panel: pd.DataFrame, test_start: pd.Timestamp) -> pd.Series:
    """True for rows whose outcome was known a month or more before the test starts."""
    return panel["label"].notna() & (panel["label_known"] < test_start - EMBARGO)


def predict_year(panel: pd.DataFrame, X: pd.DataFrame, year: int, make_model) -> pd.DataFrame:
    test = (panel["date"].dt.year == year) & panel["label"].notna()
    train = training_rows(panel, pd.Timestamp(year, 1, 1))
    if not test.any() or panel.loc[train, "label"].nunique() < 3:
        raise ValueError(f"Not enough data to test {year}")
    model = make_model().fit(
        X[train], panel.loc[train, "label"], panel.loc[train, KNOWN_LATER]
    )
    columns = ["date", "ticker", "relative_return", "label"]
    out = panel.loc[test, columns].copy()
    out[PROBABILITIES] = model.predict_proba(X[test])
    out["score"] = model.score(X[test])
    return out


def score(predictions: pd.DataFrame) -> dict[str, float]:
    """How good the predictions were.

    log_loss: lower is better. Punishes confident mistakes.
    rank_ic:  did higher scores go with higher returns? Average monthly rank
              correlation. 0 is luck, and 0.05 is already good for stocks.
    buys, sells: what the companies it called Buy and Sell returned over 12 months,
              compared with their sector. gap is the difference.
    """
    monthly = []
    for _, month in predictions.groupby("date"):
        place = places(month["score"])
        if len(np.unique(place)) < 5:
            continue
        returns = month["relative_return"].to_numpy()
        calls = np.array([call(p) for p in place])
        buys, sells = returns[calls == "Buy"].mean(), returns[calls == "Sell"].mean()
        monthly.append((spearmanr(place, returns).statistic, buys, sells, buys - sells))
    rank_ic, buys, sells, gap = np.mean(monthly, axis=0) if monthly else np.zeros(4)
    return {
        "log_loss": log_loss(predictions["label"], predictions[PROBABILITIES], labels=[0, 1, 2]),
        "rank_ic": float(rank_ic),
        "buys": float(buys),
        "sells": float(sells),
        "gap": float(gap),
    }


def backtest(panel: pd.DataFrame, X: pd.DataFrame, years) -> pd.DataFrame:
    """One row per model and year, plus an "all" row over every year together."""
    rows = []
    for name, (make_model, inputs) in MODELS.items():
        if name in WITH_INSIDERS and panel[list(INSIDER_FEATURES)].isna().all(axis=None):
            continue  # nothing to test yet
        parts = {year: predict_year(panel, X[inputs], year, make_model) for year in years}
        for year, part in parts.items():
            rows.append({"model": name, "year": str(year), **score(part)})
        rows.append({"model": name, "year": "all", **score(pd.concat(parts.values()))})
    return pd.DataFrame(rows)


def verdict_on(results: pd.DataFrame, name: str = IN_USE) -> str:
    """How far a model's calls can be trusted, in words that fit on the page."""
    total = results[results["year"] == "all"].set_index("model")["log_loss"]
    yearly = results[(results["model"] == name) & (results["year"] != "all")]
    gaps = 100 * yearly["gap"]
    gap = gaps.mean()
    # How far the average could be off by luck, judging by how much the years differ.
    margin = 2 * gaps.std() / len(gaps) ** 0.5
    text = (
        f"In {yearly['year'].min()} to {yearly['year'].max()}, its Buys returned"
        f" {abs(gap):.1f} points {'more' if gap >= 0 else 'less'} than its Sells over"
        f" 12 months, give or take {margin:.1f}, and did better in"
        f" {(gaps > 0).sum()} of {len(gaps)} years."
    )
    if gap > margin:
        text += " That is more than luck explains."
    else:
        text += " That could be luck, so treat its calls as a weak hint."
    if total[name] >= total["base rates"]:
        text += " Its probabilities are no better than past averages."
    return text


def print_results(results: pd.DataFrame) -> None:
    print(f"\n{'model':<14}{'year':>6}{'log loss':>11}{'rank IC':>10}{'Buys':>8}{'Sells':>8}{'gap':>8}")
    for row in results.itertuples(index=False):
        print(
            f"{row.model:<14}{row.year:>6}{row.log_loss:>11.4f}"
            f"{row.rank_ic:>10.3f}{row.buys:>8.1%}{row.sells:>8.1%}{row.gap:>8.1%}"
        )


def describe(panel: pd.DataFrame) -> None:
    labelled = panel[panel["label"].notna()]
    print(
        f"{len(panel):,} rows: {panel['ticker'].nunique()} companies,"
        f" {panel['date'].min():%b %Y} to {panel['date'].max():%b %Y},"
        f" {len(labelled):,} with a known outcome"
    )
    share = labelled["label"].value_counts(normalize=True)
    print("Outcomes: " + ", ".join(f"{n} {share.get(i, 0):.0%}" for i, n in enumerate(dataset.LABELS)))
    per_date = panel.groupby("date").size()
    print(f"Companies with prices per month: {per_date.min()} to {per_date.max()} (of about 500)")
    filled = panel[list(FEATURES)].notna().mean()
    thin = filled[filled < 0.7].sort_values()
    if len(thin):
        print("Often blank: " + ", ".join(f"{n} ({v:.0%} filled)" for n, v in thin.items()))


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and test the Marksights model.")
    parser.add_argument(
        "--holdout", action="store_true", help=f"also score {HOLDOUT_YEAR}. Only once, at the end."
    )
    args = parser.parse_args()

    print("Loading data...", flush=True)
    with dataset.connect_as_model() as conn:
        tables = dataset.load_tables(conn)
    print("Building features (a minute or two)...", flush=True)
    panel = dataset.build_panel(tables)
    X = dataset.model_input(panel)
    OUTPUT.mkdir(exist_ok=True)
    panel.to_pickle(OUTPUT / "panel.pkl")
    describe(panel)

    print("\nTesting year by year...", flush=True)
    results = backtest(panel, X, TEST_YEARS)
    print_results(results)
    summary = verdict_on(results)
    tested = set(results["model"])
    if not tested.issuperset(WITH_INSIDERS):
        print("\nNo insider trades are stored yet, so the models that use them were skipped.")
        print("To load them: python -m marksights.ingest.refresh --only insiders")
    for name in MODELS:
        if name not in tested or name in ("base rates", "simple"):
            continue
        used = "in use" if name == IN_USE else "being tested"
        print(f"\n{name} ({used}): {verdict_on(results, name)}")
    if args.holdout:
        print(f"\nHold-out year {HOLDOUT_YEAR}:")
        print_results(backtest(panel, X, [HOLDOUT_YEAR]))
    else:
        print(f"{HOLDOUT_YEAR} was kept back and not scored.")

    # The saved model learns from every known outcome, including the hold-out year.
    labelled = panel["label"].notna()
    make_model, inputs = MODELS[IN_USE]
    model = make_model().fit(
        X.loc[labelled, inputs],
        panel.loc[labelled, "label"],
        panel.loc[labelled, KNOWN_LATER],
    )
    joblib.dump({"model": model, "name": IN_USE, "features": inputs}, OUTPUT / "model.joblib")
    record = {"summary": summary, "results": results.to_dict("records")}
    (OUTPUT / "backtest.json").write_text(json.dumps(record, indent=2))
    print(f"\nSaved the {IN_USE} model to {OUTPUT / 'model.joblib'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
