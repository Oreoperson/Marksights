"""Tests for the shared JSON client. No network and no real waiting."""

import datetime as dt

import httpx
import pytest

from marksights.ingest.http import JsonClient


class FakeTime:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def make(responses, tmp_path, per_second=10):
    """A JsonClient that plays back `responses` in order."""
    time, queue, calls = FakeTime(), list(responses), []

    def handler(request):
        calls.append(request)
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    client = httpx.Client(transport=httpx.MockTransport(handler))
    http = JsonClient(client, per_second, tmp_path, sleep=time.sleep, clock=time.clock)
    return http, time, calls


def ok(value=1):
    return httpx.Response(200, json={"value": value})


def test_requests_are_spaced_out(tmp_path):
    http, time, _ = make([ok(), ok(), ok()], tmp_path, per_second=10)
    for _ in range(3):
        http.get_json("https://example.test")
    assert time.sleeps == pytest.approx([0.1, 0.1])


def test_retries_when_busy_and_after_connection_errors(tmp_path):
    busy = httpx.Response(429, headers={"Retry-After": "7"})
    http, time, calls = make([busy, httpx.ConnectError("down"), ok(5)], tmp_path)
    assert http.get_json("https://example.test") == {"value": 5}
    assert len(calls) == 3
    assert 7 in time.sleeps


def test_gives_up_eventually(tmp_path):
    http, _, calls = make([httpx.Response(503)] * 4, tmp_path)
    with pytest.raises(httpx.HTTPStatusError):
        http.get_json("https://example.test")
    assert len(calls) == 4


def test_missing_page_is_not_retried(tmp_path):
    http, _, calls = make([httpx.Response(404)], tmp_path)
    with pytest.raises(httpx.HTTPStatusError):
        http.get_json("https://example.test")
    assert len(calls) == 1


def test_cache_is_used_only_when_asked(tmp_path):
    http, _, calls = make([ok(1), ok(2)], tmp_path)
    day = dt.timedelta(days=1)
    assert http.get_json("https://example.test", max_age=day) == {"value": 1}
    assert http.get_json("https://example.test", max_age=day) == {"value": 1}
    assert len(calls) == 1
    assert http.get_json("https://example.test") == {"value": 2}
