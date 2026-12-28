# Marksights

Marksights is a platform designed to align an equity analyst report with market movements to derive whether what has been concluded in the report aligns with market data.

It reads an analyst's report, extracts the rating (buy/hold/sell), price target and key projections, and compares that call with an independent verdict from its own machine learning model. The model is trained only on raw market data, macro and interest rate data, fundamentals and market sentiment.

Full plan: [Equity research terminal: build plan](https://claude.ai/artifact/Q5TESUtG5JHjCeTbyo6Rv8)

## Ground rule: no analyst views in the model

- The model trains and predicts on raw data and market sentiment only.
- Analyst reports, ratings, price targets, estimates and consensus never enter training data or features.
- Reports are sourced online and used only at the end, to compare the analyst's call with the model's finding.
- Consensus data is display-only, for the snapshot panels.

## Architecture

```mermaid
flowchart LR
    subgraph MODEL["Model side: raw data and market sentiment only"]
        direction LR
        MACRO["Macro and rates<br/>FRED, ALFRED"]
        FILINGS["Filings<br/>SEC EDGAR"]
        PRICES["Prices<br/>yfinance, Massive"]
        NEWS["News and sentiment<br/>Finnhub, GDELT, 8-Ks"]
        INGEST["Ingest jobs<br/>daily refresh"]
        STORE[("Market store<br/>point-in-time")]
        FEATURES["Feature builder<br/>as of each date"]
        ML["Model<br/>LightGBM + SHAP"]
        MACRO --> INGEST
        FILINGS --> INGEST
        PRICES --> INGEST
        NEWS --> INGEST
        INGEST --> STORE --> FEATURES --> ML
    end

    subgraph REPORT["Report side: analyst views enter only here"]
        direction LR
        PDF["Analyst report<br/>sourced online"]
        PARSER["Report parser<br/>rating, target, projections"]
        COMPARE{"Comparison<br/>report vs model"}
        PDF --> PARSER --> COMPARE
    end

    DISPLAY["Display-only data<br/>consensus, prices"]
    UI["Terminal UI<br/>snapshot + verdict"]

    ML --> COMPARE
    COMPARE --> UI
    DISPLAY --> UI
```

The verdict is **supports**, **neutral** or **contradicts**, with the company's rank in the index and the factors that set it apart (SHAP). The top 30% of the index are Buys and the bottom 30% are Sells.

## Reading a report

Put PDFs you are allowed to use in `data/reports` (kept out of git), add a free `GEMINI_API_KEY` to `.env`, then:

```bash
python -m marksights.reports.read
```

Google Gemini reads the PDF and returns the rating, price target, projections, thesis, catalysts and risks, each with the words it came from. Every quote is looked up in the PDF's own text, and findings that are not there are thrown away.

Star ratings, as Morningstar uses, count as Buy (4 or 5), Hold (3) or Sell (1 or 2), and its fair value estimate counts as the price target. A PDF whose pages are only pictures is refused, because its quotes can't be checked.

It uses `gemini-3.8-flash`, and falls back to `gemini-3.5-flash-lite` when the first one's free limit is used up. The PDF is sent to Google, so leave out anything confidential.

## Comparing it with the model

```bash
python -m marksights.compare
```

| Report and model | Verdict |
| --- | --- |
| The same call | Supports |
| Buy against Sell | Contradicts |
| One step apart | Neutral |

It also shows how often the share has moved as far as the price target needs in the time left. A report whose period has ended is not compared.

## The terminal page

```bash
python -m marksights.web
```

This opens http://localhost:8000 in your browser: price chart with the reports' targets (MTD to 10Y), the model's view and what drove it, every report with its verdict and quotes, and the news. Only your own computer can open it. Keep the command running while you use the page, and stop it with Ctrl+C.

## Updating the data every day

```bash
python -m marksights.daily --schedule 07:00   # Windows runs the update every day at 7:00
python -m marksights.daily --status           # when it runs next, and how the last one went
python -m marksights.daily --unschedule       # stop it
```

If the PC is off or asleep at that time, the update runs once it is back on. It starts Docker Desktop if needed, works without a window, and keeps the last 30 logs in `data/logs`. The model gives its view on the new data, but it is not trained again.

## Data sources (free and legal)

| Need | Source | Free tier limit |
| --- | --- | --- |
| Interest rates (Fed funds, SOFR, Treasury curve, real yields, mortgage rates), inflation, GDP, unemployment, credit spreads, VIX | FRED / ALFRED | 120 requests a minute |
| Financial statements and filings | SEC EDGAR APIs | 10 requests a second, User-Agent required |
| Daily prices | yfinance (personal use), Massive (formerly Polygon) | Massive: 5 calls a minute, 2 years |
| News, earnings calendar | Finnhub, GDELT | Finnhub: about 60 calls a minute |
| Sentiment scoring | FinBERT, run locally | Free |
| Consensus (display only) | Finnhub, FMP | Thin on free tiers |

## Model

- **Target:** 12-month forward return relative to the sector ETF, bucketed into Buy / Hold / Sell.
- **Features:** price and risk, valuation, fundamentals, macro and interest rates, market sentiment. No analyst inputs.
- **Leakage guards:** point-in-time data (filing dates, ALFRED vintages), purged walk-forward validation with an embargo, transforms fitted inside each fold, a separate report store the training pipeline cannot read, and a check that fails the build if an analyst column appears in the features.
- **Explanations:** SHAP drivers plus checks of the report's projections against history.

## Tech stack

Python (FastAPI, pandas, LightGBM, scikit-learn, SHAP, MLflow), Postgres with TimescaleDB, pypdf and the Gemini API for report parsing, FinBERT for sentiment, a plain HTML and JavaScript page with TradingView Lightweight Charts for the UI, Docker Compose to run it.

## Timeline: 2 weeks full time

| Days | Phase | Deliverables | Done when |
| --- | --- | --- | --- |
| 1 to 2 | Data foundation | FRED, EDGAR and price ingestion with caching and rate limits; point-in-time store; daily refresh job | 10 years of clean daily data for the S&P 500 |
| 3 to 4 | Snapshot view | FastAPI endpoints; a page with header, price target, ratings and price chart (MTD to 10Y) | The snapshot works for any US-listed ticker |
| 5 to 6 | Report parser | PDF upload, extraction with source quotes, review screen | Rating and target extracted correctly on a test set of reports |
| 7 to 9 | Model v1 | Features, labels, purged walk-forward backtest, ridge baseline vs LightGBM, SHAP | Beats the baseline out of sample and on an untouched hold-out year |
| 10 | Verdict and live loop | Verdict panel, comparison with the report, daily re-scoring | A report gets a verdict that updates with new data |

At this pace each phase gets its core working version only. Polish, drift monitoring and monthly retraining come after the two weeks.

## Known limits

- Free analyst consensus data (ratings counts, average targets) is thin, so those panels will be empty for many tickers.
- Most free data tiers are for personal use only; publishing or selling the terminal needs paid licences.
- 12-month returns are noisy, so the model reports probabilities, not certainties.
