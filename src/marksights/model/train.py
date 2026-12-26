"""Train the model and test it honestly on years it has not seen.

    python -m marksights.model.train             build the data, test on 2019 to 2024, save the model
    python -m marksights.model.train --holdout   also score the final year. Do this ONCE, at the end.

The test copies real life. To predict 2021, the model may only learn from rows
whose 12-month outcome was already known a month before 2021 began.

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
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from marksights.model import dataset
from marksights.model.features import FEATURES

TEST_YEARS = range(2019, 2025)
HOLDOUT_YEAR = 2025
EMBARGO = pd.Timedelta(days=30)
OUTPUT = Path("models")

PROBABILITIES = ["p_sell", "p_hold", "p_buy"]


class BaseRates:
    """The model to beat: the same probabilities for everyone, from past frequencies."""

    def fit(self, X, y):
        self.rates = np.bincount(y.astype(int), minlength=3) / len(y)
        return self

    def predict_proba(self, X):
        return np.tile(self.rates, (len(X), 1))


class Simple:
    """Logistic regression with a ridge penalty. Blanks become 0, the middle rank."""

    def fit(self, X, y):
        self.typical = X.median().where(lambda m: X.columns.isin(dataset.f.MACRO_FEATURES), 0.0)
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
        self.model.fit(X.fillna(self.typical).fillna(0.0), y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X.fillna(self.typical).fillna(0.0))


def boosted_trees() -> LGBMClassifier:
    """Deliberately cautious settings, chosen before seeing any result.

    There are thousands of rows, but companies move together and the 12-month
    windows overlap, so there is far less real information than it seems.
    """
    return LGBMClassifier(
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=300,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=10.0,
        random_state=7,
        verbose=-1,
    )


MODELS = {"base rates": BaseRates, "simple": Simple, "lightgbm": boosted_trees}


def training_rows(panel: pd.DataFrame, test_start: pd.Timestamp) -> pd.Series:
    """True for rows whose outcome was known a month or more before the test starts."""
    return panel["label"].notna() & (panel["label_known"] < test_start - EMBARGO)


def predict_year(panel: pd.DataFrame, X: pd.DataFrame, year: int, make_model) -> pd.DataFrame:
    test = (panel["date"].dt.year == year) & panel["label"].notna()
    train = training_rows(panel, pd.Timestamp(year, 1, 1))
    if not test.any() or panel.loc[train, "label"].nunique() < 3:
        raise ValueError(f"Not enough data to test {year}")
    model = make_model().fit(X[train], panel.loc[train, "label"])
    columns = ["date", "ticker", "relative_return", "label"]
    out = panel.loc[test, columns].copy()
    out[PROBABILITIES] = model.predict_proba(X[test])
    return out


def score(predictions: pd.DataFrame) -> dict[str, float]:
    """How good the predictions were.

    log_loss: lower is better. Punishes confident mistakes.
    rank_ic:  did higher scores go with higher returns? Average monthly rank
              correlation. 0 is luck, and 0.05 is already good for stocks.
    spread:   average 12-month return of the top fifth minus the bottom fifth.
    """
    outlook = predictions["p_buy"] - predictions["p_sell"]
    monthly_ic, monthly_spread = [], []
    for _, month in predictions.assign(outlook=outlook).groupby("date"):
        if month["outlook"].nunique() < 5:
            continue
        monthly_ic.append(month["outlook"].corr(month["relative_return"], method="spearman"))
        place = month["outlook"].rank(pct=True)
        returns = month["relative_return"]
        monthly_spread.append(returns[place > 0.8].mean() - returns[place <= 0.2].mean())
    return {
        "log_loss": log_loss(predictions["label"], predictions[PROBABILITIES], labels=[0, 1, 2]),
        "rank_ic": float(np.mean(monthly_ic)) if monthly_ic else 0.0,
        "spread": float(np.mean(monthly_spread)) if monthly_spread else 0.0,
    }


def backtest(panel: pd.DataFrame, X: pd.DataFrame, years) -> pd.DataFrame:
    """One row per model and year, plus an "all" row over every year together."""
    rows = []
    for name, make_model in MODELS.items():
        parts = {year: predict_year(panel, X, year, make_model) for year in years}
        for year, part in parts.items():
            rows.append({"model": name, "year": str(year), **score(part)})
        rows.append({"model": name, "year": "all", **score(pd.concat(parts.values()))})
    return pd.DataFrame(rows)


def verdict_on(results: pd.DataFrame) -> str:
    """One honest sentence about whether LightGBM earned its place."""
    total = results[results["year"] == "all"].set_index("model")
    yearly = results[(results["model"] == "lightgbm") & (results["year"] != "all")]
    trees, simple, base = (total.loc[m] for m in ("lightgbm", "simple", "base rates"))
    good_years = f"{(yearly['rank_ic'] > 0).sum()} of {len(yearly)} years"
    if trees["log_loss"] >= base["log_loss"]:
        return (
            "LightGBM's probabilities are no better than always quoting past averages"
            f" (its ranking was right in {good_years}). Don't trust its verdicts yet."
        )
    if trees["log_loss"] >= simple["log_loss"]:
        return "The model beats past averages, but the simple one does at least as well."
    return f"LightGBM beats both baselines. Its ranking was right in {good_years}."


def print_results(results: pd.DataFrame) -> None:
    print(f"\n{'model':<12}{'year':>6}{'log loss':>11}{'rank IC':>10}{'top-bottom':>12}")
    for row in results.itertuples(index=False):
        print(
            f"{row.model:<12}{row.year:>6}{row.log_loss:>11.4f}"
            f"{row.rank_ic:>10.3f}{row.spread:>12.1%}"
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
    print(f"\n{summary}")
    if args.holdout:
        print(f"\nHold-out year {HOLDOUT_YEAR}:")
        print_results(backtest(panel, X, [HOLDOUT_YEAR]))
    else:
        print(f"{HOLDOUT_YEAR} was kept back and not scored.")

    # The saved model learns from every known outcome, including the hold-out year.
    labelled = panel["label"].notna()
    model = boosted_trees().fit(X[labelled], panel.loc[labelled, "label"])
    joblib.dump({"model": model, "features": list(FEATURES)}, OUTPUT / "model.joblib")
    record = {"summary": summary, "results": results.to_dict("records")}
    (OUTPUT / "backtest.json").write_text(json.dumps(record, indent=2))
    print(f"Saved the model to {OUTPUT / 'model.joblib'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
