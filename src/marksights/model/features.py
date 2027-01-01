"""Turn raw market data into features. Pure functions: no database, no network.

Every function here only looks backwards. Which rows were known on a given day
is decided in dataset.py; tests/test_model.py checks that later data never
changes an earlier feature.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

YEAR = 252  # trading days
MONTH = 21

# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------

PRICE_FEATURES = {
    "ret_1m": "Return over the last month",
    "ret_6m": "Return over the last 6 months",
    "momentum": "Return over the last year, leaving out the last month",
    "rel_6m": "6-month return compared with its sector ETF",
    "vol_3m": "Volatility over 3 months",
    "vol_12m": "Volatility over 12 months",
    "beta": "Beta: how strongly it moves with the market",
    "from_high": "Distance below its 12-month high",
    "turnover": "Dollar volume traded per day",
}


def price_features(adj: pd.DataFrame, close: pd.DataFrame, volume: pd.DataFrame) -> dict:
    """Wide tables (dates down, tickers across) in, one wide table per feature out.

    Returns use adj_close, which Yahoo lowers for later dividends. That doesn't
    leak: the same factor applies to both ends of a return, so it cancels.
    """
    filled = adj.ffill(limit=5)  # bridge the odd missing day, not a delisting
    daily = filled.pct_change(fill_method=None)
    market = daily["SPY"]
    dollars = (close * volume).rolling(63, min_periods=40).mean()
    return {
        "ret_1m": filled / filled.shift(MONTH) - 1,
        "ret_6m": filled / filled.shift(6 * MONTH) - 1,
        "momentum": filled.shift(MONTH) / filled.shift(YEAR) - 1,
        "vol_3m": daily.rolling(63, min_periods=50).std() * YEAR**0.5,
        "vol_12m": daily.rolling(YEAR, min_periods=200).std() * YEAR**0.5,
        "beta": daily.rolling(YEAR, min_periods=200).cov(market).div(
            market.rolling(YEAR, min_periods=200).var(), axis=0
        ),
        "from_high": filled / filled.rolling(YEAR, min_periods=200).max() - 1,
        "turnover": np.log(dollars.where(dollars > 0)),
    }


# ---------------------------------------------------------------------------
# Company accounts
# ---------------------------------------------------------------------------

# Companies use different tags for the same idea. The first one listed wins.
FLOWS = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "net_income": ["NetIncomeLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "operating_cash": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "dividends": ["PaymentsOfDividends"],
    "buybacks": ["PaymentsForRepurchaseOfCommonStock"],
}
BALANCES = {"assets": "Assets", "equity": "StockholdersEquity"}
COVER_SHARES = "EntityCommonStockSharesOutstanding"  # counted on the day it names
AVERAGE_SHARES = "WeightedAverageNumberOfDilutedSharesOutstanding"

SNAPSHOT_COLUMNS = [
    "available_at", "period_end", "shares", "shares_as_of",
    *FLOWS, "revenue_before", "net_income_before", *BALANCES, "assets_before",
]

A_YEAR = dt.timedelta(days=365)
CLOSE_ENOUGH = dt.timedelta(days=10)  # some fiscal years are 52 or 53 weeks


def _near(dates, target: dt.date) -> dt.date | None:
    best = min(dates, key=lambda d: abs(d - target), default=None)
    return best if best is not None and abs(best - target) <= CLOSE_ENOUGH else None


def trailing_year(flow: dict[dt.date, dict[dt.date, float]], end: dt.date) -> float | None:
    """The total for the 12 months up to `end`. `flow` is {period_end: {period_start: value}}.

    Quarterly reports give the year so far, not the last 12 months, so:
    last full year + this year so far - the same part of last year.
    """
    full_year, so_far = None, None
    for start, value in flow[end].items():
        days = (end - start).days
        if 350 <= days <= 380:
            full_year = value
        elif 75 <= days <= 290 and (so_far is None or start < so_far):
            so_far = start
    if full_year is not None:
        return full_year
    if so_far is None:
        return None

    last_year_end = _near(flow, so_far - dt.timedelta(days=1))
    same_end = _near(flow, end - A_YEAR)
    if last_year_end is None or same_end is None:
        return None
    same_start = _near(flow[same_end], so_far - A_YEAR)
    year_start = _near(flow[last_year_end], last_year_end - A_YEAR)
    if same_start is None or year_start is None:
        return None
    return flow[last_year_end][year_start] + flow[end][so_far] - flow[same_end][same_start]


def company_snapshots(facts: pd.DataFrame) -> pd.DataFrame:
    """What one company's accounts looked like after each filing, using only filings so far.

    facts: tag, unit, period_start, period_end, value, available_at (dates as
    datetime.date). Returns one row per available_at with SNAPSHOT_COLUMNS.
    """
    flow_tags = {tag: (name, i) for name, tags in FLOWS.items() for i, tag in enumerate(tags)}
    balance_tags = {tag: name for name, tag in BALANCES.items()}
    flows: dict[str, dict] = {name: {} for name in FLOWS}
    rank: dict[tuple, int] = {}
    balances: dict[str, dict] = {name: {} for name in BALANCES}
    shares: dict[str, tuple] = {}

    rows = []
    facts = facts.sort_values(["available_at", "period_end"], kind="stable")
    for known_on, batch in facts.groupby("available_at", sort=True):
        columns = (batch[c] for c in ("tag", "unit", "period_start", "period_end", "value"))
        for tag, unit, start, end, value in zip(*columns, strict=True):
            if end > known_on:
                continue  # a typing mistake in the filing
            # A later filing replaces the value: that is what people knew from then on.
            if tag in flow_tags and unit == "USD" and pd.notna(start):
                name, priority = flow_tags[tag]
                if priority <= rank.get((name, start, end), 99):
                    rank[name, start, end] = priority
                    flows[name].setdefault(end, {})[start] = value
            elif tag in balance_tags and unit == "USD":
                balances[balance_tags[tag]][end] = value
            elif (
                tag in (COVER_SHARES, AVERAGE_SHARES)
                and value > 0
                and (tag not in shares or end >= shares[tag][0])
            ):
                # Average shares are restated for any split before the filing date.
                shares[tag] = (end, value, end if tag == COVER_SHARES else known_on)

        ends = [end for flow in (*flows.values(), *balances.values()) for end in flow]
        if not ends:
            continue
        period_end = max(ends)
        row = {"available_at": known_on, "period_end": period_end}

        count = shares.get(COVER_SHARES)
        if count is None or (known_on - count[0]).days > 200:
            count = shares.get(AVERAGE_SHARES, count)
        if count is not None:
            row["shares"], row["shares_as_of"] = count[1], count[2]

        for name, flow in flows.items():
            end = _near(flow, period_end)
            if end is None:
                continue
            row[name] = trailing_year(flow, end)
            if name in ("revenue", "net_income"):
                before = _near(flow, end - A_YEAR)
                row[f"{name}_before"] = trailing_year(flow, before) if before else None
        for name, balance in balances.items():
            end = _near(balance, period_end)
            row[name] = balance[end] if end else None
            if name == "assets" and end:
                before = _near(balance, end - A_YEAR)
                row["assets_before"] = balance[before] if before else None
        rows.append(row)
    return pd.DataFrame(rows, columns=SNAPSHOT_COLUMNS)


ACCOUNT_FEATURES = {
    "size": "Market value",
    "earnings_yield": "Profit compared with market value",
    "book_yield": "Book value compared with market value",
    "sales_yield": "Sales compared with market value",
    "cash_yield": "Free cash flow compared with market value",
    "payout_yield": "Dividends and buybacks compared with market value",
    "operating_margin": "Operating margin",
    "return_on_equity": "Return on equity",
    "debt_ratio": "Share of assets funded by debt and other liabilities",
    "accruals": "Profit not backed by cash",
    "sales_growth": "Sales growth over a year",
    "profit_change": "Change in profit compared with assets",
    "asset_growth": "Asset growth over a year",
}


def account_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Ratios from snapshot columns plus market_value, one row per company and date."""

    def ratio(top, bottom):
        return top / bottom.where(bottom > 0)

    value = rows["market_value"]
    # No S&P 500 company is this small or large: the share count must be wrong.
    # (Berkshire reports its average shares as A shares, for example.)
    value = value.where(value.between(1e9, 2e13))
    payout = rows["dividends"].fillna(0) + rows["buybacks"].fillna(0)
    nothing_known = rows["operating_cash"].isna()
    return pd.DataFrame(
        {
            "size": np.log(value),
            "earnings_yield": rows["net_income"] / value,
            "book_yield": rows["equity"] / value,
            "sales_yield": rows["revenue"] / value,
            "cash_yield": (rows["operating_cash"] - rows["capex"].fillna(0)) / value,
            "payout_yield": payout.mask(nothing_known) / value,
            "operating_margin": ratio(rows["operating_income"], rows["revenue"]),
            "return_on_equity": ratio(rows["net_income"], rows["equity"]),
            "debt_ratio": 1 - ratio(rows["equity"], rows["assets"]),
            "accruals": ratio(rows["net_income"] - rows["operating_cash"], rows["assets"]),
            "sales_growth": ratio(rows["revenue"], rows["revenue_before"]) - 1,
            "profit_change": ratio(
                rows["net_income"] - rows["net_income_before"], rows["assets_before"]
            ),
            "asset_growth": ratio(rows["assets"], rows["assets_before"]) - 1,
        }
    )


# ---------------------------------------------------------------------------
# Insider trades: what the company's own directors and officers do with their money
# ---------------------------------------------------------------------------

INSIDER_FEATURES = {
    "insider_buyers": "Directors and officers buying its shares",
    "insider_balance": "Insiders buying rather than selling",
    "insider_selling": "More insiders selling than usual for this company",
}
HALF_YEAR = pd.Timedelta(days=182)
HABIT_YEARS = 3


def insider_features(known: pd.DataFrame, when: pd.Timestamp) -> pd.DataFrame:
    """One row per company (cik) for the 6 months up to `when`.

    known: cik, owner_cik, code (P bought, S sold, blank for a form without either),
    trade_date and available_at, for forms public by `when`. It counts people, not
    dollars, because prices and amounts in these forms contain typing mistakes.

    Someone who trades in the same month every year is following a habit, and research
    finds that such trades say nothing about the shares (Cohen, Malloy and Pomorski,
    "Decoding Inside Information", 2012). So those people are left out for the year.
    """
    # A company always files something in a year. If not, its data is missing.
    active = known.loc[known["available_at"] > when - pd.Timedelta(days=365), "cik"].unique()
    out = pd.DataFrame(index=pd.Index(np.sort(active), name="cik"))

    trades = known[known["code"].notna() & (known["trade_date"] <= when)]
    person = ["cik", "owner_cik"]
    years, months = trades["trade_date"].dt.year, trades["trade_date"].dt.month
    past = trades[years.between(when.year - HABIT_YEARS, when.year - 1)]
    past = past[person].assign(year=years, month=months).drop_duplicates()
    habit = past.groupby([*person, "month"]).size()
    habit = habit[habit == HABIT_YEARS].reset_index()[person].drop_duplicates()
    trades = trades.merge(habit, on=person, how="left", indicator="habit")
    trades = trades[trades["habit"] == "left_only"]

    ago = (when - trades["trade_date"]) // HALF_YEAR  # 0 is the last 6 months
    people = trades.assign(ago=ago).drop_duplicates([*person, "code", "ago"])

    def count(code: str, first: int, last: int) -> pd.Series:
        chosen = people[(people["code"] == code) & people["ago"].between(first, last)]
        return chosen.groupby("cik").size().reindex(out.index, fill_value=0)

    buyers, sellers = count("P", 0, 0), count("S", 0, 0)
    out["insider_buyers"] = buyers.astype(float)
    out["insider_balance"] = (buyers - sellers) / (buyers + sellers).clip(lower=1)
    out["insider_selling"] = sellers - count("S", 1, 4) / 4  # against the 2 years before
    return out


# ---------------------------------------------------------------------------
# Economy
# ---------------------------------------------------------------------------

MACRO_FEATURES = {
    "fed_funds": "Fed funds rate",
    "treasury_10y": "10-year Treasury yield",
    "treasury_10y_change": "Change in the 10-year yield over 6 months",
    "curve": "Yield curve: 10-year minus 2-year",
    "real_yield": "10-year real yield",
    "credit_spread": "Baa corporate bond spread",
    "vix": "VIX: expected market volatility",
    "inflation": "Inflation over a year",
    "unemployment_change": "Change in unemployment over a year",
}


def macro_features(known: pd.DataFrame, when: pd.Timestamp) -> dict[str, float]:
    """The economy on `when`. `known` is what fred.as_of returns for that day."""
    known = known.dropna(subset=["value"])
    series = {name: group.set_index("obs_date")["value"] for name, group in known.groupby("series_id")}

    def latest(name, before: pd.Timestamp = when):
        values = series.get(name, pd.Series(dtype=float))
        values = values[values.index <= before]
        return values.iloc[-1] if len(values) else np.nan

    def year_ago(name):
        """The value for the same month a year before the newest one."""
        if name not in series:
            return np.nan
        return series[name].get(series[name].index[-1] - pd.DateOffset(years=1), np.nan)

    return {
        "fed_funds": latest("DFF"),
        "treasury_10y": latest("DGS10"),
        "treasury_10y_change": latest("DGS10")
        - latest("DGS10", when - pd.DateOffset(months=6)),
        "curve": latest("T10Y2Y"),
        "real_yield": latest("DFII10"),
        "credit_spread": latest("BAA10Y"),
        "vix": latest("VIXCLS"),
        "inflation": latest("CPIAUCSL") / year_ago("CPIAUCSL") - 1,
        "unemployment_change": latest("UNRATE") - year_ago("UNRATE"),
    }


STOCK_FEATURES = PRICE_FEATURES | ACCOUNT_FEATURES | INSIDER_FEATURES
FEATURES = STOCK_FEATURES | MACRO_FEATURES

# The same company features, but ranked among companies in the same sector.
IN_SECTOR = "_in_sector"
SECTOR_FEATURES = {name + IN_SECTOR: text for name, text in STOCK_FEATURES.items()}
