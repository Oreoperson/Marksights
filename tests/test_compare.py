"""Tests for marksights.compare: the one place where reports and the model meet."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from marksights import compare


@pytest.mark.parametrize(
    ("rating", "model", "expected"),
    [
        ("Buy", "Buy", compare.SUPPORTS),
        ("Hold", "Hold", compare.SUPPORTS),
        ("Sell", "Sell", compare.SUPPORTS),
        ("Buy", "Sell", compare.CONTRADICTS),
        ("Sell", "Buy", compare.CONTRADICTS),
        ("Buy", "Hold", compare.NEUTRAL),
        ("Hold", "Sell", compare.NEUTRAL),
    ],
)
def test_verdict(rating, model, expected):
    assert compare.judge(rating, model)[0] == expected


def closes(values):
    return pd.Series(values, index=pd.bdate_range("2015-01-01", periods=len(values)).date)


def test_target_check_counts_how_often_the_share_moved_that_much():
    steady = closes(100 * 1.001 ** np.arange(1500))  # up about 28.6% every 252 days
    price = steady.iloc[-1]
    easy = compare.check_target(price * 1.2, steady, 12)
    hard = compare.check_target(price * 1.4, steady, 12)
    fall = compare.check_target(price * 0.9, steady, 12)
    assert (easy.share, hard.share, fall.share) == (1.0, 0.0, 0.0)
    assert easy.move == pytest.approx(0.2)
    # With half the time left, the same 20% is out of reach.
    assert compare.check_target(price * 1.2, steady, 6).share == 0.0


def test_target_check_stays_silent_without_enough_history():
    check = compare.check_target(120, closes(np.full(300, 100.0)), 12)
    assert check.share is None
    assert check.move == pytest.approx(0.2)


def test_months_left_count_from_the_report():
    published = dt.date(2026, 6, 15)
    assert compare.months_left(published, 12, dt.date(2026, 12, 15)) == pytest.approx(6, abs=0.1)
    assert compare.months_left(published, 12, dt.date(2027, 6, 16)) < 0
