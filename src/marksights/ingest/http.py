"""Shared download client: rate limiting, retries and an optional on-disk cache."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from pathlib import Path

import httpx

CACHE_DIR = Path("data/cache")
RETRY_STATUSES = {429, 500, 502, 503, 504}


class JsonClient:
    """Wraps httpx.Client so every source is polite in the same way.

    per_second: the most requests to send each second.
    cache_dir: where get_json(..., max_age=...) keeps responses.
    """

    def __init__(
        self,
        client: httpx.Client,
        per_second: float,
        cache_dir: Path = CACHE_DIR,
        max_tries: int = 4,
        sleep=time.sleep,
        clock=time.monotonic,
    ):
        self.client = client
        self.min_interval = 1 / per_second
        self.cache_dir = cache_dir
        self.max_tries = max_tries
        self._sleep = sleep
        self._clock = clock
        self._last_request: float | None = None

    def _wait_for_turn(self) -> None:
        if self._last_request is not None:
            wait = self.min_interval - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._clock()

    def _cache_path(self, url: str, params: dict | None) -> Path:
        key = json.dumps([url, params], sort_keys=True)
        return self.cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def get_json(self, url: str, params: dict | None = None, max_age: dt.timedelta | None = None):
        """GET a URL and return its JSON.

        max_age: reuse a saved response younger than this. None means always download.
        Never use max_age when params holds an API key.
        """
        path = self._cache_path(url, params)
        if (
            max_age is not None
            and path.exists()
            and time.time() - path.stat().st_mtime < max_age.total_seconds()
        ):
            return json.loads(path.read_text(encoding="utf-8"))

        payload = self._download(url, params).json()

        if max_age is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            # Write then rename, so a crash never leaves half a file in the cache.
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload), encoding="utf-8")
            temporary.replace(path)
        return payload

    def get_bytes(self, url: str) -> bytes:
        """GET a file that isn't JSON, such as a zip or a web page. Never cached."""
        return self._download(url, None).content

    def _download(self, url: str, params: dict | None) -> httpx.Response:
        for attempt in range(1, self.max_tries + 1):
            self._wait_for_turn()
            last_try = attempt == self.max_tries
            try:
                response = self.client.get(url, params=params)
            except httpx.TransportError:
                if last_try:
                    raise
                self._sleep(2**attempt)
                continue
            if response.status_code in RETRY_STATUSES and not last_try:
                retry_after = response.headers.get("Retry-After", "")
                self._sleep(int(retry_after) if retry_after.isdigit() else 2**attempt)
                continue
            response.raise_for_status()
            return response
