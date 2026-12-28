"""A made-up stock market for testing the model code. All numbers are random."""

import datetime as dt

import numpy as np
import pandas as pd

from marksights.model.dataset import Tables


def make(companies=30, start="2015-01-01", end="2018-12-31", signal=0.0, seed=1) -> Tables:
    """`signal` is how strongly profitable companies outperform. 0 means pure luck."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    names = [f"C{i:03d}" for i in range(companies)]
    quality = rng.normal(size=companies)

    market = rng.normal(0.0003, 0.01, len(days))
    own = rng.normal(0, 0.015, (len(days), companies)) + signal * quality / 252
    returns = np.column_stack([market, market + rng.normal(0, 0.003, len(days)),
                               market[:, None] + own])
    close = pd.DataFrame(100 * np.exp(returns.cumsum(axis=0)), days, ["SPY", "XLK", *names])
    prices = close.rename_axis("trade_date").reset_index().melt(
        "trade_date", var_name="ticker", value_name="close"
    )
    prices["adj_close"] = prices["close"]
    prices["volume"] = 1e6

    facts = []
    for i in range(companies):
        def add(tag, first, last, value, filed, unit="USD", cik=i):
            facts.append((cik, tag, unit, first, last, value, filed))

        for year in range(int(start[:4]) - 2, int(end[:4]) + 1):
            first = pd.Timestamp(year, 1, 1)
            for quarter, month in enumerate((3, 6, 9, 12), start=1):
                last = pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0)
                filed = last + pd.Timedelta(days=int(rng.integers(25, 60)))
                sales = 1e9 * quarter * (1 + 0.05 * (year - 2013))
                add("Revenues", first, last, sales, filed)
                add("NetIncomeLoss", first, last, sales * (0.1 + 0.03 * quality[i]), filed)
                add("NetCashProvidedByUsedInOperatingActivities", first, last, sales / 8, filed)
                add("Assets", pd.NaT, last, 1e10, filed)
                add("StockholdersEquity", pd.NaT, last, 5e9, filed)
                add("EntityCommonStockSharesOutstanding", pd.NaT, last, 1e8, filed, "shares")

    macro = []
    for name in ("DFF", "DGS10", "T10Y2Y", "DFII10", "BAA10Y", "VIXCLS"):
        for day in days:
            macro.append((name, day, rng.normal(3, 0.5), day + pd.Timedelta(days=1)))
    for month in pd.date_range("2013-01-01", end, freq="MS"):
        for name in ("CPIAUCSL", "UNRATE"):
            for delay in (45, 75):  # first print, then a revision
                value = rng.normal(100, 1)
                macro.append((name, month, value, month + pd.Timedelta(days=delay)))

    # Two insiders per company, on random days. One form in three has no open-market trade.
    traded = pd.DatetimeIndex(rng.choice(days, 40 * companies))
    insiders = pd.DataFrame(
        {
            "cik": np.arange(40 * companies) % companies,
            "owner_cik": rng.integers(1000, 1002, 40 * companies),
            "code": rng.choice(["P", "S", None], 40 * companies),
            "trade_date": traded,
            "available_at": traded + pd.to_timedelta(rng.integers(1, 5, len(traded)), unit="D"),
        }
    )
    insiders.loc[insiders["code"].isna(), "trade_date"] = pd.NaT

    return Tables(
        prices=prices,
        splits=pd.DataFrame({"ticker": ["C000"], "ex_date": [days[-100]], "value": [4.0]}),
        facts=pd.DataFrame(
            facts,
            columns=["cik", "tag", "unit", "period_start", "period_end", "value", "available_at"],
        ),
        macro=pd.DataFrame(macro, columns=["series_id", "obs_date", "value", "available_at"]),
        members=pd.DataFrame(
            {
                "ticker": names[:-1],
                "sector": "Information Technology",
                "cik": range(companies - 1),
                "added_on": pd.NaT,
            }
        ),
        companies=pd.DataFrame({"ticker": names, "cik": range(companies), "sic": "7372"}),
        changes=pd.DataFrame(
            {
                "effective_date": [dt.date(2017, 6, 15)],
                "added": [names[0]],
                "removed": [names[-1]],
                "removed_name": ["Gone Inc"],
            },
            dtype=object,
        ),
        insiders=insiders,
    )
