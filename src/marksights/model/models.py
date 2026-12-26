"""The models. They live in their own file so a saved one can be loaded by any script.

Each has fit(X, y, when) and predict_proba(X), which returns Sell, Hold, Buy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Gap between the last known outcome in training and the first day predicted.
EMBARGO = pd.Timedelta(days=30)


class BaseRates:
    """The model to beat: the same probabilities for everyone, from past frequencies."""

    def fit(self, X, y, when=None):
        self.rates = np.bincount(y.astype(int), minlength=3) / len(y)
        return self

    def predict_proba(self, X):
        return np.tile(self.rates, (len(X), 1))


class Simple:
    """Logistic regression with a ridge penalty. Blanks become 0, the middle rank."""

    def fit(self, X, y, when=None):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
        self.model.fit(X.fillna(0.0), y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X.fillna(0.0))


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


class Trees:
    """LightGBM, pulled towards past averages by as much as its own record deserves.

    Boosted trees are overconfident on noisy data. So first practise: train on the
    older part of the training rows, predict the newer part, and see which mix of
    "model" and "past averages" would have scored best. Then train on everything
    and use that mix. Every number comes from the training rows, never the test year.

    Mixing makes probabilities more modest but keeps the ranking of companies.
    """

    TRUSTS = np.linspace(0.05, 1, 20)
    NOT_ENOUGH = 0.5  # used when there is too little history to practise on

    def fit(self, X, y, when):
        """`when` has the columns date and label_known for the same rows as X."""
        self.trust = self._practise(X, y, when)
        self.rates = BaseRates().fit(X, y)
        self.model = boosted_trees().fit(X, y)
        return self

    def _practise(self, X, y, when) -> float:
        dates = np.sort(when["date"].unique())
        start = pd.Timestamp(dates[len(dates) * 2 // 3])
        old = when["label_known"] < start - EMBARGO
        new = when["date"] >= start
        if when.loc[old, "date"].nunique() < 6 or y[old].nunique() < 3:
            return self.NOT_ENOUGH
        trees = boosted_trees().fit(X[old], y[old]).predict_proba(X[new])
        rates = BaseRates().fit(X[old], y[old]).predict_proba(X[new])
        losses = [
            log_loss(y[new], trust * trees + (1 - trust) * rates, labels=[0, 1, 2])
            for trust in self.TRUSTS
        ]
        return float(self.TRUSTS[int(np.argmin(losses))])

    def predict_proba(self, X):
        trees = self.model.predict_proba(X)
        return self.trust * trees + (1 - self.trust) * self.rates.predict_proba(X)


class RawTrees:
    """LightGBM as it comes, for comparison."""

    def fit(self, X, y, when=None):
        self.model = boosted_trees().fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)
