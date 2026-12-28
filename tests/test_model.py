"""Tests for marksights.model. The first one matters most: nothing from the future leaks in."""

import dataclasses
import datetime as dt
import re

import fake_market
import numpy as np
import pandas as pd
import pytest

from marksights.ingest import universe
from marksights.model import dataset, features, models, predict, sectors, train

D = dt.date


@pytest.fixture(scope="module")
def market():
    return fake_market.make()


@pytest.fixture(scope="module")
def panel(market):
    return dataset.build_panel(market)


def as_it_was(tables, day):
    """The same data as if we had downloaded it on `day`, before anything later happened."""
    prices = tables.prices.copy()
    for split in tables.splits.itertuples():  # Yahoo had not divided by later splits yet
        if split.ex_date > day:
            mine = prices["ticker"] == split.ticker
            prices.loc[mine, ["close", "adj_close"]] *= split.value
            prices.loc[mine, "volume"] /= split.value
    names = universe.members_as_of(list(tables.members["ticker"]), tables.changes, day.date())
    members = tables.companies[tables.companies["ticker"].isin(names)]
    return dataclasses.replace(
        tables,
        prices=prices[prices["trade_date"] <= day],
        splits=tables.splits[tables.splits["ex_date"] <= day],
        facts=tables.facts[tables.facts["available_at"] <= day],
        macro=tables.macro[tables.macro["available_at"] <= day],
        members=members.assign(sector="Information Technology", added_on=pd.NaT),
        changes=tables.changes[tables.changes["effective_date"] <= day.date()],
    )


@pytest.mark.parametrize("month", ["2017-03", "2018-02"])
def test_features_are_the_same_with_the_future_deleted(market, panel, month):
    """If deleting everything after a day changes that day's features, they used the future."""
    day = panel.loc[panel["date"].dt.strftime("%Y-%m") == month, "date"].iloc[0]
    with_future = panel[panel["date"] == day].reset_index(drop=True)
    without = dataset.build_panel(as_it_was(market, day), [day])
    columns = ["ticker", *features.FEATURES]
    pd.testing.assert_frame_equal(with_future[columns], without[columns])
    assert without["label"].isna().all()  # the outcome was not known yet


def test_every_feature_gets_filled(panel):
    late = panel[panel["date"] > "2017-01-01"]
    empty = [name for name in features.FEATURES if late[name].isna().all()]
    assert empty == ["operating_margin"]  # the fake companies don't report operating income


def test_no_analyst_data_among_the_features():
    words = ("analyst", "target", "rating", "estimate", "consensus", "recommend", "surprise")
    text = " ".join([*features.FEATURES, *features.FEATURES.values()]).lower()
    assert not [word for word in words if re.search(rf"\b{word}", text)]


def test_membership_follows_the_change_log(panel):
    before, after = (
        set(panel.loc[panel["date"].dt.strftime("%Y-%m") == month, "ticker"])
        for month in ("2017-05", "2017-06")
    )
    assert before - after == {"C029"}
    assert after - before == {"C000"}


def test_renamed_company_is_not_a_member_before_it_joined(market):
    members = market.members.copy()
    members["added_on"] = members["added_on"].astype("datetime64[ns]")
    members.loc[members["ticker"] == "C005", "added_on"] = pd.Timestamp("2017-01-10")
    tables = dataclasses.replace(market, members=members)
    dates = [pd.Timestamp("2016-12-30"), pd.Timestamp("2017-01-31")]
    rows = dataset.membership(tables, dates)
    assert list(rows.loc[rows["ticker"] == "C005", "date"]) == dates[1:]


def test_trailing_year_from_a_quarterly_report():
    flow = {
        D(2022, 12, 31): {D(2022, 1, 1): 100.0},
        D(2022, 6, 30): {D(2022, 1, 1): 40.0, D(2022, 4, 1): 25.0},
        D(2023, 6, 30): {D(2023, 1, 1): 60.0, D(2023, 4, 1): 33.0},
    }
    assert features.trailing_year(flow, D(2023, 6, 30)) == 100 + 60 - 40
    assert features.trailing_year(flow, D(2022, 12, 31)) == 100
    assert features.trailing_year(flow, D(2022, 6, 30)) is None  # no 2021 to work from


def test_restated_number_only_counts_from_its_filing_date():
    columns = ["tag", "unit", "period_start", "period_end", "value", "available_at"]
    year = (D(2022, 1, 1), D(2022, 12, 31))
    facts = pd.DataFrame(
        [
            ("Revenues", "USD", *year, 100.0, D(2023, 2, 1)),
            ("Revenues", "USD", *year, 90.0, D(2023, 9, 1)),
        ],
        columns=columns,
    )
    rows = features.company_snapshots(facts)
    assert list(zip(rows["available_at"], rows["revenue"], strict=True)) == [
        (D(2023, 2, 1), 100.0),
        (D(2023, 9, 1), 90.0),
    ]


def test_market_value_survives_a_later_split():
    """100 shares at $40 is $4,000, also after Yahoo turns the $40 into $10."""
    rows = pd.DataFrame(
        {"ticker": ["A", "A", "B"], "shares_as_of": pd.to_datetime(["2020-01-01", "2022-01-01"] + ["2020-01-01"])}
    )
    splits = pd.DataFrame({"ticker": ["A"], "ex_date": pd.to_datetime(["2021-01-01"]), "value": [4.0]})
    assert list(dataset.splits_since(rows, splits)) == [4.0, 1.0, 1.0]
    assert 10 * 100 * 4.0 == 40 * 100


def test_old_accounts_are_used_until_the_first_report_under_the_new_number(monkeypatch):
    monkeypatch.setattr(dataset, "PREDECESSORS", {"APA": [1]})
    days = pd.to_datetime(["2020-02-01", "2021-05-01", "2021-08-01"])
    facts = pd.DataFrame({"cik": [1, 2, 1], "available_at": days, "value": [10.0, 20.0, 30.0]})
    rows = pd.DataFrame({"ticker": ["APA", "XYZ"], "cik": [2.0, np.nan]})
    joined = dataset.join_predecessors(facts, rows)
    assert sorted(joined.loc[joined["cik"] == 2, "value"]) == [10.0, 20.0]


def label_for(stock, etf, monkeypatch):
    monkeypatch.setattr(dataset, "HORIZON", 3)
    days = pd.bdate_range("2020-01-01", periods=5)
    adj = pd.DataFrame({"A": stock, "XLK": etf, "SPY": 1.0}, index=days)
    rows = pd.DataFrame({"date": days[[0, 2]], "ticker": "A", "etf": "XLK", "market": "SPY"})
    return dataset.add_labels(rows, adj)


def test_label_compares_with_the_sector(monkeypatch):
    out = label_for([10, 10, 10, 13, 13], [10, 10, 10, 11, 11], monkeypatch)
    assert out.loc[0, "relative_return"] == pytest.approx(0.2)
    assert out.loc[0, "label"] == dataset.BUY
    assert pd.isna(out.loc[1, "label"])  # its outcome lies beyond our data


def test_company_taken_over_is_measured_to_its_last_price(monkeypatch):
    out = label_for([10, 10, 8, np.nan, np.nan], [10, 10, 10, 20, 20], monkeypatch)
    assert out.loc[0, "relative_return"] == pytest.approx(-0.2)
    assert out.loc[0, "label"] == dataset.SELL


def test_training_stops_before_outcomes_overlap_the_test_year(panel):
    start = pd.Timestamp("2018-01-01")
    chosen = panel[train.training_rows(panel, start)]
    assert len(chosen) > 0
    assert chosen["label_known"].max() < start - pd.Timedelta(days=30)
    assert chosen["date"].max() < pd.Timestamp("2016-12-31")


def test_sector_etf():
    assert sectors.etf_for("Energy", None) == "XLE"
    assert sectors.etf_for(np.nan, "2834") == "XLV"
    assert sectors.etf_for(None, "2800") == "XLB"
    assert sectors.etf_for(None, np.nan) == "SPY"


@pytest.fixture(scope="module")
def results():
    out = {}
    for signal in (0.0, 0.25):
        tables = fake_market.make(companies=60, end="2020-12-31", signal=signal)
        panel = dataset.build_panel(tables)
        X = dataset.model_input(panel)
        out[signal] = train.backtest(panel, X, [2018, 2019]).set_index(["model", "year"])
    return out


def test_model_finds_a_real_pattern(results):
    assert results[0.25].loc[("lightgbm", "all"), "rank_ic"] > 0.3
    assert results[0.25].loc[("simple", "all"), "rank_ic"] > 0.3
    assert results[0.25].loc[("lightgbm", "all"), "gap"] > 0.05


def test_model_finds_nothing_in_pure_luck(results):
    """If this scores well, the test itself is leaking the answers."""
    assert abs(results[0.0].loc[("lightgbm", "all"), "rank_ic"]) < 0.15
    assert "could be luck" in train.verdict_on(results[0.0].reset_index())


def test_drivers_add_up_to_the_difference_between_buy_and_sell(panel):
    X = dataset.model_input(panel)
    known = panel["label"].notna()
    model = models.boosted_trees().fit(X[known], panel.loc[known, "label"])
    pushes = predict.drivers(model, X.head(5))
    raw = np.asarray(model.predict_proba(X.head(5), raw_score=True))
    everything = np.asarray(model.predict_proba(X.head(5), pred_contrib=True)).reshape(5, 3, -1)
    constant = everything[:, dataset.BUY, -1] - everything[:, dataset.SELL, -1]
    np.testing.assert_allclose(
        pushes.sum(axis=1) + constant, raw[:, dataset.BUY] - raw[:, dataset.SELL], atol=1e-6
    )


def test_mixing_keeps_the_ranking_and_practises_on_the_past(monkeypatch):
    panel = dataset.build_panel(fake_market.make(end="2020-12-31"))
    X = dataset.model_input(panel)[train.INPUTS]
    known = panel["label"].notna()
    when = panel.loc[known, ["date", "label_known"]]
    seen = []
    real = models.boosted_trees

    def spy():
        model = real()
        fit = model.fit
        monkeypatch.setattr(model, "fit", lambda X, y: (seen.append(X.index), fit(X, y))[1])
        return model

    monkeypatch.setattr(models, "boosted_trees", spy)
    mixed = models.Trees().fit(X[known], panel.loc[known, "label"], when)
    practice_rows = panel.loc[seen[0]]
    dates = np.sort(when["date"].unique())
    assert practice_rows["label_known"].max() < pd.Timestamp(dates[len(dates) * 2 // 3])

    month = X[panel["date"] == panel["date"].max()]
    plain, modest = mixed.model.predict_proba(month), mixed.predict_proba(month)
    np.testing.assert_allclose(modest.sum(axis=1), 1)
    ranks = [pd.Series(p[:, dataset.BUY] - p[:, dataset.SELL]) for p in (plain, modest)]
    assert ranks[0].corr(ranks[1], method="spearman") > 0.999


def test_every_company_gets_a_place_and_a_call():
    # Nobody has a big lead here, and still the model has to choose.
    buy = np.linspace(0.30, 0.36, 10)
    probabilities = np.column_stack([0.66 - buy, np.full(10, 0.34), buy])
    calls = [models.call(place) for place in models.places(probabilities)]
    assert calls == ["Sell"] * 3 + ["Hold"] * 4 + ["Buy"] * 3


def test_a_model_without_an_opinion_only_says_hold():
    same = np.tile([0.36, 0.34, 0.30], (10, 1))
    assert {models.call(place) for place in models.places(same)} == {"Hold"}


def test_score_measures_what_the_calls_returned():
    buy = np.linspace(0.30, 0.36, 10)
    predictions = pd.DataFrame(
        {
            "date": pd.Timestamp("2020-01-31"),
            "label": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
            "relative_return": [-0.3, -0.2, -0.1, 0, 0, 0, 0, 0.1, 0.2, 0.6],
            "p_sell": 0.66 - buy,
            "p_hold": 0.34,
            "p_buy": buy,
        }
    )
    found = train.score(predictions)
    assert found["buys"] == pytest.approx(0.3)
    assert found["sells"] == pytest.approx(-0.2)
    assert found["gap"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("gaps", "expected"),
    [((0.10, -0.08), "could be luck"), ((0.10, 0.09), "more than luck explains")],
)
def test_summary_says_whether_it_could_be_luck(gaps, expected):
    rows = [
        (model, year, loss, gap)
        for model, loss in (("base rates", 1.10), ("lightgbm", 1.09))
        for year, gap in (("2019", gaps[0]), ("2020", gaps[1]), ("all", 0.0))
    ]
    results = pd.DataFrame(rows, columns=["model", "year", "log_loss", "gap"])
    assert expected in train.verdict_on(results)
