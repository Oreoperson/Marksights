"""Open the terminal in your browser.

    python -m marksights.web

It runs on this PC only. Press Ctrl+C in the terminal window to stop it.
"""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser

import psycopg
import uvicorn

from marksights.config import get_settings
from marksights.db.apply import apply_schema
from marksights.web.app import app


def main() -> int:
    parser = argparse.ArgumentParser(description="Open the Marksights terminal.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser")
    args = parser.parse_args()
    try:
        with psycopg.connect(get_settings().database_url, connect_timeout=5) as conn:
            apply_schema(conn)
    except psycopg.OperationalError:
        print("The database is not running. Start Docker Desktop, then: docker compose up -d")
        return 1

    url = f"http://localhost:{args.port}"
    print(f"Marksights is running at {url}   (Ctrl+C stops it)")
    if not args.no_browser:
        threading.Timer(1, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
