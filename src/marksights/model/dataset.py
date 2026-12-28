"""Build the training table: one row per S&P 500 member per month.

Each row describes a company at the close of the last trading day of a month,
using only what was known then, plus a label saying what happened over the
following 12 months. The label is the one place that looks ahead.
"""

from __future__ import annotations

import datetime as dt
import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
import psycopg
from psycopg import conninfo

from marksights.config import get_settings
from marksights.ingest import fred, universe
from marksights.ingest.edgar import PREDECESSORS
from marksights.model import features as f
from marksights.model.sectors import MARKET, etf_for

FIRST_DATE = dt.date(2016, 1, 1)  # prices start in 2015 and features need a year of them
HORIZON = f.YEAR  # trading days ahead

# Buy: beat the sector ETF by more than 10 percentage points. Sell: lagged by more than 10.
BAND = 0.10
SELL, HOLD, BUY = 0, 1, 2
LABELS = ["Sell", "Hold", "Buy"]

STALE_ACCOUNTS = pd.Timedelta(days=270)


@dataclass
class Tables:
    """Raw data as loaded. Dates are pandas timestamps, except in changes."""

    prices: pd.DataFrame  # trade_date, ticker, close, adj_close, volume
    splits: pd.DataFrame  # ticker, ex_date, value
    facts: pd.DataFrame  # cik, tag, unit, period_start, period_end, value, available_at
    macro: pd.DataFrame  # series_id, obs_date, value, available_at
    members: pd.DataFrame  # ticker, sector, cik, added_on
    companies: pd.DataFrame  # ticker, cik, sic
    changes: pd.DataFrame  # effective_date, added, removed (datetime.date)
    insiders: pd.DataFrame  # cik, owner_cik, code, trade_date, available_at


def connect_as_model() -> psycopg.Connection:
    """Connect as model_reader, which has no access to analyst views. Checked, not assumed."""
    url = conninfo.make_conninfo(
        get_settings().database_url, user="model_reader", password="model_reader"
    )
    conn = psycopg.connect(url)
    if conn.execute("SELECT has_schema_privilege('analyst', 'USAGE')").fetchone()[0]:
        conn.close()
        raise RuntimeError("The model can read the analyst schema. It must not: see CLAUDE.md.")
    return conn


def _read(conn, query: str, dates: tuple[str, ...] = (), text: tuple[str, ...] = ()):
    """Run a query and return a DataFrame. COPY is many times faster than fetching rows."""
    buffer = io.BytesIO()
    with conn.cursor().copy(f"COPY ({query}) TO STDOUT WITH (FORMAT csv, HEADER)") as copy:
        for block in copy:
            buffer.write(block)
    buffer.seek(0)
    # keep_default_na: otherwise the ticker "NA" or "NAN" would become a blank.
    return pd.read_csv(
        buffer,
        parse_dates=list(dates),
        dtype=dict.fromkeys(text, "object"),
        keep_default_na=False,
        na_values=[""],
    )


def load_tables(conn) -> Tables:
    tags = [t for tags in f.FLOWS.values() for t in tags]
    tags += [*f.BALANCES.values(), f.COVER_SHARES, f.AVERAGE_SHARES]
    tag_list = ", ".join(f"'{tag}'" for tag in tags)
    _, changes = universe.load_universe(conn)
    return Tables(
        prices=_read(
            conn,
            "SELECT trade_date, ticker, close, adj_close, volume FROM market.prices_daily"
            " WHERE source = 'yfinance' ORDER BY trade_date",
            dates=("trade_date",),
            text=("ticker",),
        ),
        splits=_read(
            conn,
            "SELECT ticker, ex_date, value FROM market.corporate_actions"
            " WHERE kind = 'split' AND source = 'yfinance'",
            dates=("ex_date",),
            text=("ticker",),
        ),
        facts=_read(
            conn,
            "SELECT cik, tag, unit, period_start, period_end, value, available_at"
            f" FROM market.fundamentals WHERE tag IN ({tag_list})",
            dates=("period_start", "period_end", "available_at"),
        ),
        macro=_read(
            conn,
            "SELECT series_id, obs_date, value, available_at FROM market.macro_observations"
            " WHERE obs_date >= '2013-01-01'",
            dates=("obs_date", "available_at"),
        ),
        members=_read(
            conn,
            "SELECT ticker, sector, cik, added_on FROM market.sp500_members",
            dates=("added_on",),
            text=("ticker",),
        ),
        companies=_read(
            conn, "SELECT ticker, cik, sic FROM market.companies", text=("ticker", "sic")
        ),
        changes=changes,
        insiders=load_insiders(conn),
    )


INSIDER_COLUMNS = ["cik", "owner_cik", "code", "trade_date", "available_at"]


def load_insiders(conn) -> pd.DataFrame:
    """What directors and officers traded. Forms without a trade have a blank code.

    Corrections (4/A) are left out: most repeat the whole form, so the same trade would
    count twice, and the original is what people saw first.
    """
    if conn.execute("SELECT to_regclass('market.insider_filings')").fetchone()[0] is None:
        return pd.DataFrame(columns=INSIDER_COLUMNS)  # refresh has not made the table yet
    return _read(
        conn,
        "SELECT DISTINCT f.cik, f.owner_cik, t.code, t.trade_date, f.available_at"
        " FROM market.insider_filings f LEFT JOIN market.insider_trades t USING (accession_no)"
        " WHERE f.form_type IN ('4', '5') AND (f.is_director OR f.is_officer)",
        dates=("trade_date", "available_at"),
        text=("code",),
    )


def month_ends(days: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """The last trading day of each finished month from FIRST_DATE."""
    last = pd.Series(days, index=days).groupby(days.to_period("M")).max()
    return [day for day in last.iloc[:-1] if day.date() >= FIRST_DATE]


def membership(tables: Tables, dates: list[pd.Timestamp]) -> pd.DataFrame:
    """Columns date, ticker: who was in the index on each date."""
    current = list(tables.members["ticker"])
    # A company added under an old name (FB, now META) can't be matched to the
    # change log, so the log alone would put it in the index before it joined.
    in_log = set(tables.changes["added"].dropna())
    joined = tables.members.set_index("ticker")["added_on"].drop(labels=in_log, errors="ignore")
    joined = joined.dropna()
    rows = []
    for date in dates:
        members = universe.members_as_of(current, tables.changes, date.date())
        members -= set(joined.index[joined > date])
        rows.extend((date, ticker) for ticker in sorted(members))
    return pd.DataFrame(rows, columns=["date", "ticker"])


def _lookup(wide: pd.DataFrame, rows: pd.DataFrame, column: str = "ticker") -> np.ndarray:
    """Values of a wide table (dates by tickers) for each (date, ticker) row."""
    i = wide.index.get_indexer(rows["date"])
    j = wide.columns.get_indexer(rows[column])
    found = (i >= 0) & (j >= 0)
    values = np.full(len(rows), np.nan)
    values[found] = wide.to_numpy()[i[found], j[found]]
    return values


def splits_since(rows: pd.DataFrame, splits: pd.DataFrame) -> np.ndarray:
    """How many of today's shares one share from `shares_as_of` has become.

    Yahoo divides past closes by later splits, but a share count from a filing
    is the real one on its day. Multiplying by every split since that day puts
    both in the same units, so future splits cancel out and nothing leaks.
    """
    factor = np.ones(len(rows))
    by_ticker = {ticker: group for ticker, group in splits.groupby("ticker")}
    for ticker, positions in rows.reset_index(drop=True).groupby("ticker").groups.items():
        if ticker not in by_ticker:
            continue
        as_of = rows["shares_as_of"].to_numpy()[positions]
        for ex_date, ratio in by_ticker[ticker][["ex_date", "value"]].itertuples(index=False):
            factor[positions] *= np.where(as_of < np.datetime64(ex_date), ratio, 1.0)
    return factor


def join_predecessors(facts: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Give a company the accounts it filed under an older SEC number.

    Only up to its first report under the new number: Apache, for example, still
    files its own accounts as a subsidiary of APA.
    """
    ciks = rows.dropna(subset=["cik"]).drop_duplicates("ticker").set_index("ticker")["cik"]
    parts = [facts]
    for new, tickers in ciks.groupby(ciks).groups.items():
        first_new = facts.loc[facts["cik"] == new, "available_at"].min()
        for old in {cik for ticker in tickers for cik in PREDECESSORS.get(ticker, [])}:
            before = facts[facts["cik"] == old]
            if pd.notna(first_new):
                before = before[before["available_at"] < first_new]
            parts.append(before.assign(cik=new))
    return pd.concat(parts, ignore_index=True)


def add_accounts(rows: pd.DataFrame, tables: Tables, close: pd.DataFrame) -> pd.DataFrame:
    """Join each row to the newest accounts filed by its date, and compute the ratios."""
    facts = join_predecessors(tables.facts, rows)
    facts = facts[facts["cik"].isin(rows["cik"].dropna())].copy()
    for column in ("period_start", "period_end", "available_at"):
        facts[column] = facts[column].astype(object).map(
            lambda day: day.date() if pd.notna(day) else None
        )
    parts = [
        f.company_snapshots(group).assign(cik=cik) for cik, group in facts.groupby("cik")
    ]
    parts = [part for part in parts if not part.empty]
    if not parts:
        parts = [pd.DataFrame(columns=[*f.SNAPSHOT_COLUMNS, "cik"])]
    snapshots = pd.concat([part.astype(object) for part in parts], ignore_index=True)
    for column in ("available_at", "period_end", "shares_as_of"):
        snapshots[column] = pd.to_datetime(snapshots[column]).astype("datetime64[ns]")
    numbers = snapshots.columns.difference(["available_at", "period_end", "shares_as_of"])
    snapshots[numbers] = snapshots[numbers].astype(float)

    rows = rows.assign(order=np.arange(len(rows)), cik=rows["cik"].astype(float))
    rows["date"] = rows["date"].astype("datetime64[ns]")
    known = rows["cik"].notna()
    joined = pd.merge_asof(
        rows[known].sort_values("date"),
        snapshots.sort_values("available_at"),
        left_on="date",
        right_on="available_at",
        by="cik",
    )
    joined = pd.concat([joined, rows[~known]]).sort_values("order").reset_index(drop=True)

    stale = joined["date"] - joined["period_end"] > STALE_ACCOUNTS
    joined.loc[stale, list(numbers.drop("cik"))] = np.nan
    joined["market_value"] = (
        _lookup(close, joined) * joined["shares"] * splits_since(joined, tables.splits)
    )
    ratios = f.account_features(joined)
    return pd.concat([rows.drop(columns="order").reset_index(drop=True), ratios], axis=1)


def add_insiders(rows: pd.DataFrame, insiders: pd.DataFrame) -> pd.DataFrame:
    """Join each row to its insider features, from the forms public by that date."""
    empty = rows.assign(**dict.fromkeys(f.INSIDER_FEATURES, np.nan))
    if insiders.empty or rows.empty:
        return empty
    known = join_predecessors(insiders, rows)
    for column in ("trade_date", "available_at"):
        known[column] = known[column].astype("datetime64[ns]")
    parts = []
    for date in rows["date"].unique():
        date = pd.Timestamp(date)
        recent = known["available_at"].between(date - pd.DateOffset(years=f.HABIT_YEARS + 2), date)
        parts.append(f.insider_features(known[recent], date).assign(date=date).reset_index())
    found = pd.concat(parts, ignore_index=True).astype({"cik": float})
    keys = rows[["date", "cik"]].astype({"date": "datetime64[ns]", "cik": float})
    found["date"] = found["date"].astype("datetime64[ns]")
    joined = keys.merge(found, on=["date", "cik"], how="left")
    return rows.assign(**{name: joined[name].to_numpy() for name in f.INSIDER_FEATURES})


def add_labels(rows: pd.DataFrame, adj: pd.DataFrame) -> pd.DataFrame:
    """Add relative_return, label and label_known (when the outcome could be seen).

    If a company was taken over or delisted during the 12 months, measure both
    it and the ETF up to its last price. Leaving it out would be survivorship bias.
    """
    days = adj.index
    start = days.get_indexer(rows["date"])
    target = start + HORIZON
    finished = target < len(days)

    values = adj.to_numpy()
    last_price = {t: np.flatnonzero(~np.isnan(values[:, j])).max(initial=-1)
                  for j, t in enumerate(adj.columns)}
    end = np.minimum(target, rows["ticker"].map(last_price).to_numpy())
    ok = finished & (end > start)

    filled = adj.ffill()  # only ever read up to a ticker's last price

    def change(column: str) -> np.ndarray:
        j = adj.columns.get_indexer(rows[column])
        out = np.full(len(rows), np.nan)
        use = ok & (j >= 0)
        table = filled.to_numpy()
        out[use] = table[end[use], j[use]] / table[start[use], j[use]] - 1
        return out

    # XLC and XLRE are younger than our data. Before they existed, use the market.
    benchmark = np.where(np.isnan(change("etf")), change("market"), change("etf"))
    relative = change("ticker") - benchmark
    label = np.select([relative > BAND, relative < -BAND], [BUY, SELL], HOLD).astype(float)
    rows = rows.assign(
        relative_return=relative,
        label=np.where(np.isnan(relative), np.nan, label),
        label_known=pd.NaT,
    )
    rows["label_known"] = pd.Series(pd.NaT, index=rows.index, dtype="datetime64[ns]")
    rows.loc[finished, "label_known"] = days[target[finished]]
    return rows


def build_panel(tables: Tables, dates: list[pd.Timestamp] | None = None) -> pd.DataFrame:
    """One row per member per date: date, ticker, etf, every feature, and the label."""
    prices = tables.prices
    wide = {
        column: prices.pivot(index="trade_date", columns="ticker", values=column)
        for column in ("adj_close", "close", "volume")
    }
    days = wide["adj_close"].index[wide["adj_close"][MARKET].notna()]
    adj, close, volume = (wide[c].loc[days] for c in ("adj_close", "close", "volume"))
    dates = month_ends(days) if dates is None else dates

    rows = membership(tables, dates)
    rows = rows[~np.isnan(_lookup(adj, rows))].reset_index(drop=True)  # it must have a price

    info = pd.concat([tables.members, tables.companies]).groupby("ticker").first()
    rows["cik"] = rows["ticker"].map(info["cik"])
    sic = tables.companies.drop_duplicates("ticker").set_index("ticker")["sic"]
    etf = {t: etf_for(info["sector"].get(t), sic.get(t)) for t in rows["ticker"].unique()}
    rows["etf"] = rows["ticker"].map(etf)
    rows["market"] = MARKET

    technical = f.price_features(adj, close, volume)
    for name, table in technical.items():
        rows[name] = _lookup(table, rows)
    sector = _lookup(technical["ret_6m"], rows, "etf")
    market = _lookup(technical["ret_6m"], rows, "market")
    rows["rel_6m"] = rows["ret_6m"] - np.where(np.isnan(sector), market, sector)

    rows = add_accounts(rows, tables, close)
    rows = add_insiders(rows, tables.insiders)

    economy = {}
    for date in dates:
        recent = tables.macro[tables.macro["obs_date"] > date - pd.DateOffset(years=3)]
        economy[date] = f.macro_features(fred.as_of(recent, date), date)
    for name in f.MACRO_FEATURES:
        rows[name] = rows["date"].map({date: values[name] for date, values in economy.items()})

    rows = add_labels(rows, adj)
    keep = ["date", "ticker", "etf", *f.FEATURES, "relative_return", "label", "label_known"]
    return rows[keep]


def model_input(panel: pd.DataFrame) -> pd.DataFrame:
    """The table the models see: company features as ranks within each date.

    Ranks (from -0.5 lowest to 0.5 highest) compare each company with its peers
    on the same day. They ignore outliers, and use nothing from other dates.
    Each feature comes twice: ranked in the whole index, and ranked in its sector.
    """
    names = list(f.STOCK_FEATURES)
    ranks = panel.groupby("date")[names].rank(pct=True) - 0.5
    in_sector = panel.groupby(["date", "etf"])[names].rank(pct=True) - 0.5
    in_sector.columns = list(f.SECTOR_FEATURES)
    return pd.concat([ranks, panel[list(f.MACRO_FEATURES)], in_sector], axis=1)
