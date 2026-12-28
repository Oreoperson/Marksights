"""Tests for the terminal's server that need no database."""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from marksights.model import predict
from marksights.web import app as web


def test_page_and_its_files_are_served():
    with TestClient(web.app, base_url="http://localhost") as client:
        page = client.get("/")
        assert "<title>Marksights</title>" in page.text
        for file in ("app.js", "style.css", "lightweight-charts.js"):
            assert client.get(f"/{file}").status_code == 200


def test_other_websites_cannot_reach_it():
    with TestClient(web.app, base_url="http://evil.example") as client:
        assert client.get("/").status_code == 400


def test_latest_price_and_returns():
    days = pd.date_range("2025-06-01", "2026-12-24", freq="D").date
    # The close halves on the last day, but the adjusted close shows it was a dividend.
    prices = [(day, 100.0, 50.0 + i / 10, 5) for i, day in enumerate(days)]
    prices[-1] = (days[-1], 80.0, prices[-1][2], 7)
    found = web.latest(prices)
    assert (found["date"], found["close"], found["volume"]) == ("2026-12-24", 80.0, 7)
    assert found["change"] == pytest.approx(-0.2)
    a_year_ago = prices[list(days).index(dt.date(2025, 12, 24))][2]
    assert found["return_1y"] == pytest.approx(prices[-1][2] / a_year_ago - 1)


def test_latest_copes_with_short_or_empty_history():
    assert web.latest([]) is None
    found = web.latest([(dt.date(2026, 1, 2), 10.0, None, None)])
    assert found["change"] is None and found["return_1y"] is None


def test_missing_facts_become_null_not_nan():
    facts = {"size": [np.log(5e10)], "earnings_yield": [-0.02], "sales_growth": [np.nan]}
    panel = pd.DataFrame({"ticker": ["AAA"], "operating_margin": [0.2]} | facts)
    chances = np.array([[0.2, 0.3, 0.5]])
    view = predict.View(pd.Timestamp("2026-12-24"), "fine", panel, panel, chances, chances[:, 2] - chances[:, 0], panel)
    view.drivers = lambda row: [("Beta", np.float64(0.2), "high")]
    model = web.describe_model(view, 0)
    json.dumps(model, allow_nan=False)
    assert (model["verdict"], model["rank"], model["companies"]) == ("Buy", 1, 1)
    assert model["facts"]["market_value"] == pytest.approx(5e10)
    assert model["facts"]["price_to_earnings"] is None  # it makes a loss
    assert model["facts"]["sales_growth"] is None
