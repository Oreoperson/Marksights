# Marksights: rules for Claude Code

Equity research terminal. It compares an analyst report's Buy/Hold/Sell call with
an independent model's verdict. See README.md for the plan and architecture.

## How to work with me

- I'm building this myself and want to learn. Act as a pair programmer and mentor.
- Do not write the ingestion modules (`src/marksights/ingest/*.py`) or model code
  for me unless I ask. Explain, give hints, review, and point at docs instead.
- Plumbing (config, Docker, packaging, CI) you may write, but say what you changed.
- When I ask for a review, flag look-ahead and leakage risks first, then bugs, then style.

## Hard rules (never break these)

1. **No analyst views in the model.** Analyst reports, ratings, price targets,
   estimates and consensus must never enter training data or features. They
   live only in the `analyst` Postgres schema and are used at the final
   comparison step and for display.
2. **Point-in-time everything.** Every row in the `market` schema has
   `available_at`, the moment it could first have been known. Feature code must
   filter `available_at <= prediction time`. Never overwrite a revised value:
   store the new vintage as a new row.
3. **Free and legal data only.** Official APIs (FRED/ALFRED, SEC EDGAR, Finnhub,
   GDELT, etc.). No scraping paywalled sites. Respect rate limits: FRED 120/min,
   SEC 10/sec with a descriptive User-Agent.
4. **No secrets in git.** Keys go in `.env` (see `.env.example`).
5. Open a PR for every change. Never push to `main`.

## Layout

- `src/marksights/db/schema.sql`: database schema (`market` and `analyst` schemas)
- `src/marksights/ingest/`: one module per source (fred, universe, prices, edgar, news);
  `refresh.py` runs them all, `http.py` holds rate limits, retries and the cache
- `tests/`: pytest; tests must not hit the network (use fixtures)

## Commands

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env            # then fill in keys
docker compose up -d            # Postgres + TimescaleDB, schema applied on first start
python -m marksights.ingest.refresh            # update all data (add --limit 5 for a trial)
python -m marksights.ingest.refresh --status   # what is stored
pytest -v
ruff check .
```
