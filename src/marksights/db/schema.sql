-- DRAFT for review. Questions for you are marked "Q:".
--
-- Point-in-time rule: every table in `market` has an `available_at` column,
-- the moment that value could first have been known. Feature building must
-- always filter `available_at <= prediction time`. That one filter is what
-- keeps the model free of look-ahead.

CREATE EXTENSION IF NOT EXISTS timescaledb;

-- `market`: everything the model may read.
-- `analyst`: reports, ratings, targets, consensus. The model must never read it.
CREATE SCHEMA IF NOT EXISTS market;
CREATE SCHEMA IF NOT EXISTS analyst;

-- ---------------------------------------------------------------------------
-- Macro and rates (FRED / ALFRED)
-- One row per (series, observation date, vintage). A revised GDP print is a
-- new row with a later available_at, not an overwrite.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS market.macro_observations (
    series_id     TEXT             NOT NULL,   -- e.g. 'DGS10'
    obs_date      DATE             NOT NULL,   -- the date the value is about
    value         DOUBLE PRECISION,            -- NULL when FRED reports '.'
    available_at  DATE             NOT NULL,   -- ALFRED realtime_start
    ingested_at   TIMESTAMPTZ      NOT NULL DEFAULT now(),
    PRIMARY KEY (series_id, obs_date, available_at)
);
-- Q: available_at is a DATE here because ALFRED vintages are daily.
--    Should it be a TIMESTAMPTZ to match the other tables? What would we gain?

-- ---------------------------------------------------------------------------
-- Companies and filings (SEC EDGAR)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS market.companies (
    cik       BIGINT PRIMARY KEY,
    ticker    TEXT,
    name      TEXT NOT NULL,
    sic       TEXT
);
-- Q: tickers change and get reused (FB -> META). Is one ticker column enough?

CREATE TABLE IF NOT EXISTS market.filings (
    accession_no     TEXT PRIMARY KEY,         -- e.g. '0000320193-24-000123'
    cik              BIGINT NOT NULL REFERENCES market.companies (cik),
    form_type        TEXT NOT NULL,            -- 10-K, 10-Q, 8-K ...
    period_of_report DATE,
    available_at     TIMESTAMPTZ NOT NULL      -- EDGAR acceptance time
);

-- XBRL facts from the companyfacts API: one row per reported number.
CREATE TABLE IF NOT EXISTS market.fundamentals (
    cik           BIGINT NOT NULL,
    tag           TEXT   NOT NULL,             -- e.g. 'Revenues'
    unit          TEXT   NOT NULL,             -- 'USD', 'shares', 'USD/shares'
    period_start  DATE,                        -- NULL for balance-sheet items
    period_end    DATE   NOT NULL,
    value         DOUBLE PRECISION NOT NULL,
    fiscal_year   INT,
    fiscal_period TEXT,                        -- FY, Q1, Q2, Q3
    form          TEXT,
    accession_no  TEXT   NOT NULL,
    available_at  DATE   NOT NULL,             -- companyfacts 'filed' date
    PRIMARY KEY (cik, tag, unit, period_end, accession_no)
);
-- Q: the same quarter's revenue shows up again in later filings (restated or
--    as a comparative). Why is that good for point-in-time, and why is
--    accession_no in the primary key?

-- ---------------------------------------------------------------------------
-- Daily prices
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS market.prices_daily (
    ticker        TEXT   NOT NULL,
    trade_date    DATE   NOT NULL,
    open          DOUBLE PRECISION,
    high          DOUBLE PRECISION,
    low           DOUBLE PRECISION,
    close         DOUBLE PRECISION,
    adj_close     DOUBLE PRECISION,
    volume        BIGINT,
    source        TEXT   NOT NULL,             -- 'yfinance', 'massive'
    available_at  TIMESTAMPTZ NOT NULL,        -- that day's close
    PRIMARY KEY (ticker, trade_date, source)
);
-- Q: adj_close is recomputed by the provider after every split and dividend,
--    so the value we download today is not what was known in 2018. Is that
--    look-ahead? Does it matter for returns-based features?
SELECT create_hypertable('market.prices_daily', by_range('trade_date', INTERVAL '1 year'),
                         if_not_exists => TRUE);

-- ---------------------------------------------------------------------------
-- Analyst store: placeholder until phase 3 (report parser).
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS analyst.reports (
    report_id     BIGSERIAL PRIMARY KEY,
    ticker        TEXT NOT NULL,
    broker        TEXT,
    published_at  DATE,
    rating        TEXT,                        -- buy / hold / sell
    price_target  DOUBLE PRECISION,
    source_url    TEXT
);

-- ---------------------------------------------------------------------------
-- Leakage guard in the database itself: the training pipeline connects as
-- model_reader, which cannot see the analyst schema at all.
-- ---------------------------------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'model_reader') THEN
        CREATE ROLE model_reader LOGIN PASSWORD 'model_reader';
    END IF;
END $$;
GRANT USAGE ON SCHEMA market TO model_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA market TO model_reader;
ALTER DEFAULT PRIVILEGES IN SCHEMA market GRANT SELECT ON TABLES TO model_reader;
REVOKE ALL ON SCHEMA analyst FROM model_reader;
