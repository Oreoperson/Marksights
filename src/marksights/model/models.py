"""The models. They live in their own file so a saved one can be loaded by any script.

Each has fit(X, y, when) and predict_proba(X), which returns Sell, Hold, Buy, and
score(X), which is higher for companies it likes more. `when` has the columns date,
label_known and relative_return for the same rows as X. The two that can be used for
real also have pushes(X): how much each feature moved each score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from marksights.model.features import MACRO_FEATURES

SELL_BELOW, BUY_ABOVE = 0.3, 0.7

# Gap between the last known outcome in training and the first day predicted.
EMBARGO = pd.Timedelta(days=30)


def places(scores) -> np.ndarray:
    """Where each company stands among all of them that day: near 0 is worst, 1 is best."""
    return pd.Series(np.asarray(scores)).rank(pct=True).to_numpy()


def call(place: float) -> str:
    """The top 30% are Buys, the bottom 30% Sells and the rest Holds.

    Ranking, because one share's next 12 months are mostly chance: an honest
    probability stays close to average, so "above 50%" would almost never happen.
    What can be asked of a model is which companies look better than which.
    """
    if place > BUY_ABOVE:
        return "Buy"
    return "Sell" if place <= SELL_BELOW else "Hold"


class Classifier:
    """For models that predict Sell, Hold or Buy: like a company more if a Buy is likelier."""

    def score(self, X) -> np.ndarray:
        probabilities = self.predict_proba(X)
        return probabilities[:, 2] - probabilities[:, 0]


class BaseRates(Classifier):
    """The model to beat: the same probabilities for everyone, from past frequencies."""

    def fit(self, X, y, when=None):
        self.rates = np.bincount(y.astype(int), minlength=3) / len(y)
        return self

    def predict_proba(self, X):
        return np.tile(self.rates, (len(X), 1))


class Simple(Classifier):
    """Logistic regression with a ridge penalty. Blanks become 0, the middle rank."""

    def fit(self, X, y, when=None):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
        self.model.fit(X.fillna(0.0), y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X.fillna(0.0))


# Deliberately cautious settings, chosen before seeing any result. There are thousands
# of rows, but companies move together and the 12-month windows overlap, so there is
# far less real information than it seems.
CAUTIOUS = {
    "n_estimators": 200,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 300,
    "subsample": 0.7,
    "subsample_freq": 1,
    "colsample_bytree": 0.5,
    "reg_lambda": 10.0,
    "verbose": -1,
}


def boosted_trees() -> LGBMClassifier:
    return LGBMClassifier(**CAUTIOUS, random_state=7)


def practice_split(when) -> tuple[pd.Series, pd.Series]:
    """Split training rows into an older part to learn from and a newer part to practise on."""
    dates = np.sort(when["date"].unique())
    start = pd.Timestamp(dates[len(dates) * 2 // 3])
    return when["label_known"] < start - EMBARGO, when["date"] >= start


class Trees(Classifier):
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
        self.trust = self._practise(X, y, when)
        self.rates = BaseRates().fit(X, y)
        self.model = boosted_trees().fit(X, y)
        return self

    def _practise(self, X, y, when) -> float:
        old, new = practice_split(when)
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

    def pushes(self, X: pd.DataFrame) -> pd.DataFrame:
        """How much each feature pushed each row towards Buy (+) or Sell (-).

        These are SHAP values, which LightGBM can calculate itself. For each class
        it returns one number per feature plus a constant.
        """
        parts = np.asarray(self.model.predict_proba(X, pred_contrib=True))
        parts = parts.reshape(len(X), 3, len(X.columns) + 1)[:, :, :-1]
        return pd.DataFrame(parts[:, 2] - parts[:, 0], X.index, X.columns)


class Ranker:
    """Learns the order of companies by what they returned, not just three groups.

    The target is each company's place that month: beating its sector by 60 points
    counts for more than beating it by 11. The score is the average of a few boosted
    trees with different random draws, and a straight-line model that sees no economy.
    Averaging models that make different mistakes cancels some of the mistakes.

    Probabilities come second. They start from how often shares this volatile ended as
    Sell, Hold or Buy, and then lean towards Buy or Sell with the score. How far to lean
    is learned by practising inside the training years, and it can be not at all.
    """

    SEEDS = range(5)
    LEANS = np.linspace(0, 1.5, 31)
    GROUPS = 5  # of volatility
    EXTRA_ROWS = 1000

    def fit(self, X, y, when):
        self.lean = self._practise(X, y, when)
        return self._learn(X, y, when)

    def _learn(self, X, y, when):
        target = when.groupby("date")["relative_return"].rank(pct=True) - 0.5
        self.trees = [
            LGBMRegressor(**CAUTIOUS, random_state=seed).fit(X, target) for seed in self.SEEDS
        ]
        self.company = [name for name in X.columns if name not in MACRO_FEATURES]
        self.line = Ridge(alpha=1000).fit(X[self.company].fillna(0.0), target)
        # With more data the scores spread out more, so a lean learned while practising
        # would be too strong later. Dividing by the spread keeps it the same size.
        self.spread = max(float(np.std(self.score(X))), 1e-9)
        overall = BaseRates().fit(X, y).rates
        group = self._volatility(X)
        counts = np.array(
            [np.bincount(y[group == g].astype(int), minlength=3) for g in range(self.GROUPS)]
        )
        # As if each group also had this many rows of the usual mix, so small groups stay modest.
        counts = counts + self.EXTRA_ROWS * overall
        self.usual = counts / counts.sum(axis=1, keepdims=True)
        return self

    def _practise(self, X, y, when) -> float:
        old, new = practice_split(when)
        if when.loc[old, "date"].nunique() < 6:
            return 0.0
        trial = type(self)()._learn(X[old], y[old], when[old])
        losses = []
        for lean in self.LEANS:
            trial.lean = lean
            losses.append(log_loss(y[new], trial.predict_proba(X[new]), labels=[0, 1, 2]))
        return float(self.LEANS[int(np.argmin(losses))])

    def _volatility(self, X) -> np.ndarray:
        """Which fifth of the index the share is in, from calm (0) to wild. Blank is the middle."""
        place = X["vol_12m"].fillna(0.0).to_numpy() + 0.5
        return np.clip((place * self.GROUPS).astype(int), 0, self.GROUPS - 1)

    def score(self, X) -> np.ndarray:
        trees = np.mean([tree.predict(X) for tree in self.trees], axis=0)
        return (trees + self.line.predict(X[self.company].fillna(0.0))) / 2

    def predict_proba(self, X) -> np.ndarray:
        leaning = np.outer(self.lean * self.score(X) / self.spread, [-1, 0, 1])
        odds = self.usual[self._volatility(X)] * np.exp(leaning)
        return odds / odds.sum(axis=1, keepdims=True)

    def pushes(self, X: pd.DataFrame) -> pd.DataFrame:
        """How much each feature added to the score. Together with a constant they add up to it."""
        trees = np.mean([tree.predict(X, pred_contrib=True)[:, :-1] for tree in self.trees], axis=0)
        out = pd.DataFrame(trees, X.index, X.columns)
        out[self.company] += X[self.company].fillna(0.0) * self.line.coef_
        return out / 2
