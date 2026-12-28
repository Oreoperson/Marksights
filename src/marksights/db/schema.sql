-- Safe to run again and again: it only adds what is missing and never deletes data.
-- `python -m marksights.ingest.refresh` runs it at the start of every refresh.
-- Design questions are marked "Q:".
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
    available_at     TIMESTAMPTZ NOT NULL      -- EDGAR acceptance time, read as New York time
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
    available_at  DATE   NOT NULL              -- the day AFTER companyfacts 'filed'
);
-- period_start must be part of the key. A 10-Q reports both the 3-month and the
-- year-to-date figure for the same period_end, and without it one is lost.
ALTER TABLE market.fundamentals DROP CONSTRAINT IF EXISTS fundamentals_pkey;
CREATE UNIQUE INDEX IF NOT EXISTS fundamentals_key ON market.fundamentals
    (cik, tag, unit, period_start, period_end, accession_no) NULLS NOT DISTINCT;
-- Q: the same quarter's revenue shows up again in later filings (restated or
--    as a comparative). Why is that good for point-in-time, and why is
--    accession_no in the unique key?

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

-- Dividends and splits. Yahoo's close is already split-adjusted, so these are
-- needed to get back to the price people really saw on a past day.
CREATE TABLE IF NOT EXISTS market.corporate_actions (
    ticker        TEXT   NOT NULL,
    ex_date       DATE   NOT NULL,
    kind          TEXT   NOT NULL CHECK (kind IN ('dividend', 'split')),
    value         DOUBLE PRECISION NOT NULL,   -- dollars per share, or split ratio
    source        TEXT   NOT NULL,
    available_at  TIMESTAMPTZ NOT NULL,        -- market open on the ex-date
    PRIMARY KEY (ticker, ex_date, kind, source)
);

-- ---------------------------------------------------------------------------
-- S&P 500 membership (Wikipedia). Rebuild any past date with universe.members_as_of.
-- sp500_members is today's list. Never use it alone for a past date: that is
-- survivorship bias.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS market.sp500_members (
    ticker        TEXT   PRIMARY KEY,
    name          TEXT   NOT NULL,
    sector        TEXT,
    cik           BIGINT NOT NULL,
    available_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE market.sp500_members ADD COLUMN IF NOT EXISTS added_on DATE;  -- when it joined

CREATE TABLE IF NOT EXISTS market.sp500_changes (
    effective_date DATE NOT NULL,
    added          TEXT,
    removed        TEXT,
    removed_name   TEXT,
    available_at   DATE NOT NULL               -- effective_date
);

-- ---------------------------------------------------------------------------
-- Insider trades (SEC forms 4 and 5): what a company's own directors, officers and
-- large shareholders bought and sold. One row per form, and one per open-market trade.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS market.insider_filings (
    accession_no  TEXT    PRIMARY KEY,
    cik           BIGINT  NOT NULL,            -- the company whose shares they are
    owner_cik     BIGINT  NOT NULL,            -- the person. Joint forms keep one of them
    is_director   BOOLEAN NOT NULL,
    is_officer    BOOLEAN NOT NULL,
    is_ten_percent BOOLEAN NOT NULL,           -- owns more than 10% of the company
    form_type     TEXT    NOT NULL,            -- 4, 5, or 4/A and 5/A for corrections
    available_at  DATE    NOT NULL             -- the day AFTER the filing date
);
CREATE INDEX IF NOT EXISTS insider_filings_company ON market.insider_filings (cik, available_at);

CREATE TABLE IF NOT EXISTS market.insider_trades (
    accession_no  TEXT    NOT NULL REFERENCES market.insider_filings ON DELETE CASCADE,
    line          INTEGER NOT NULL,            -- order within the form
    code          TEXT    NOT NULL CHECK (code IN ('P', 'S')),   -- bought or sold
    trade_date    DATE    NOT NULL,
    shares        DOUBLE PRECISION,            -- as written, before any later split
    price         DOUBLE PRECISION,
    available_at  DATE    NOT NULL,            -- same as the form's
    PRIMARY KEY (accession_no, line)
);

-- Which of the SEC's quarterly files have been loaded for which company.
CREATE TABLE IF NOT EXISTS market.insider_loads (
    cik           BIGINT  NOT NULL,
    quarter       TEXT    NOT NULL,            -- e.g. '2026q3'
    available_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (cik, quarter)
);

-- ---------------------------------------------------------------------------
-- Company news (Finnhub). Stories about analyst ratings, targets or estimates
-- are dropped before saving. See ingest/news.py.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS market.news (
    ticker        TEXT   NOT NULL,
    news_id       BIGINT NOT NULL,             -- Finnhub's id
    headline      TEXT   NOT NULL,
    summary       TEXT,
    publisher     TEXT,
    url           TEXT,
    source        TEXT   NOT NULL,             -- 'finnhub'
    available_at  TIMESTAMPTZ NOT NULL,        -- publication time
    PRIMARY KEY (ticker, news_id, source)
);

-- ---------------------------------------------------------------------------
-- Analyst store: reports read by marksights.reports. Only findings whose quote
-- was found in the PDF are kept. Used for the final comparison, never training.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS analyst.reports (
    report_id     BIGSERIAL PRIMARY KEY,
    ticker        TEXT NOT NULL,
    broker        TEXT,
    published_at  DATE,
    rating        TEXT,                        -- Buy / Hold / Sell, NULL if none was confirmed
    price_target  DOUBLE PRECISION,
    source_url    TEXT
);
ALTER TABLE analyst.reports ADD COLUMN IF NOT EXISTS company TEXT;
ALTER TABLE analyst.reports ADD COLUMN IF NOT EXISTS rating_as_written TEXT;     -- e.g. 'Overweight'
ALTER TABLE analyst.reports ADD COLUMN IF NOT EXISTS currency TEXT;              -- of the target
ALTER TABLE analyst.reports ADD COLUMN IF NOT EXISTS horizon_months INTEGER;
ALTER TABLE analyst.reports ADD COLUMN IF NOT EXISTS price_then DOUBLE PRECISION; -- in the report
ALTER TABLE analyst.reports ADD COLUMN IF NOT EXISTS file_name TEXT;
ALTER TABLE analyst.reports ADD COLUMN IF NOT EXISTS file_sha256 TEXT;           -- same file, one row
ALTER TABLE analyst.reports ADD COLUMN IF NOT EXISTS read_by TEXT;               -- which AI model
ALTER TABLE analyst.reports ADD COLUMN IF NOT EXISTS read_at TIMESTAMPTZ DEFAULT now();
CREATE UNIQUE INDEX IF NOT EXISTS reports_file ON analyst.reports (file_sha256);

-- The words behind each finding, and where they are in the PDF.
CREATE TABLE IF NOT EXISTS analyst.report_findings (
    report_id  BIGINT  NOT NULL REFERENCES analyst.reports ON DELETE CASCADE,
    position   INTEGER NOT NULL,               -- order within the report
    kind       TEXT    NOT NULL,               -- rating, date, target, price, projection,
                                               -- thesis, catalyst, risk
    label      TEXT    NOT NULL,               -- e.g. 'Revenue', or the point in one sentence
    period     TEXT,                           -- projections only, e.g. 'FY2027E'
    value      DOUBLE PRECISION,
    unit       TEXT,
    quote      TEXT    NOT NULL,
    page       INTEGER NOT NULL,
    PRIMARY KEY (report_id, position)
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
