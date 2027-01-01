# Marksights: rules for Claude Code

Equity research terminal. It compares an analyst report's Buy/Hold/Sell call with
an independent model's verdict. See README.md for the plan and architecture.

## How to work with me

- Claude writes the code, one PR per piece, and explains each piece in plain words.
  I review, run it on my PC and make the decisions. (Changed on 2026-12-26. Before
  that I wrote the ingestion code myself, with Claude as a mentor.)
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
- `src/marksights/ingest/`: one module per source (fred, universe, prices, edgar, insiders, news);
  `refresh.py` runs them all, `http.py` holds rate limits, retries and the cache
- `src/marksights/model/`: `features.py` (pure functions), `dataset.py` (point-in-time table
  and labels, reads as `model_reader`), `models.py`, `train.py` (year-by-year test), `predict.py`
- `src/marksights/reports/`: `extract.py` (Gemini reads a PDF, every quote is checked against it),
  `read.py` (command, saves to the `analyst` schema). `model/` and `ingest/` must never import it
- `src/marksights/compare.py`: report against model, the only place where the two meet
- `src/marksights/web/`: the terminal page. `app.py` answers the page's questions (FastAPI) and shows
  what `compare.py` found; `static/` is the page itself (plain HTML, CSS and JavaScript, no build step)
- `src/marksights/daily.py`: runs `refresh.py` every day through Windows Task Scheduler, logs in `data/logs`
- `docs/experiments.md`: every model version tried. Add a row for each new one, and never
  tune against the hold-out year (2025)
- `tests/`: pytest; tests must not hit the network (use fixtures)

## Commands

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env            # then fill in keys
docker compose up -d            # Postgres + TimescaleDB, schema applied on first start
python -m marksights.ingest.refresh            # update all data (add --limit 5 for a trial)
python -m marksights.ingest.refresh --status   # what is stored
python -m marksights.model.train               # build features, test year by year, save the model
python -m marksights.model.predict AAPL        # verdict and the reasons for it
python -m marksights.reports.read             # read new PDFs in data/reports (free Gemini key)
python -m marksights.compare                  # every stored report against the model
python -m marksights.web                      # the terminal page, http://localhost:8000
python -m marksights.daily --schedule 07:00   # update the data every day (Windows)
pytest -v
ruff check .
```
