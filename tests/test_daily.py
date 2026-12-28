"""Tests for the daily update. Nothing here starts Docker or touches Windows' schedule."""

import argparse
import subprocess
from pathlib import PureWindowsPath

import pytest

from marksights import daily
from marksights.ingest import refresh


@pytest.fixture(autouse=True)
def a_quiet_project(tmp_path, monkeypatch):
    monkeypatch.setattr(daily, "PROJECT", tmp_path)
    monkeypatch.setattr(daily, "LOGS", tmp_path / "logs")
    monkeypatch.chdir(tmp_path)


def only_log(tmp_path) -> str:
    (path,) = (tmp_path / "logs").glob("*.log")
    return path.read_text(encoding="utf-8")


def test_an_update_is_written_to_the_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(daily, "start_database", lambda: None)
    monkeypatch.setattr(refresh, "main", lambda argv: print("AAPL: 1 new ★") or 0)
    assert daily.update() == 0
    assert "AAPL: 1 new ★" in only_log(tmp_path)
    assert "AAPL: 1 new" in capsys.readouterr().out


def test_it_works_without_a_screen(tmp_path, monkeypatch):
    monkeypatch.setattr(daily, "start_database", lambda: None)
    monkeypatch.setattr(refresh, "main", lambda argv: print("still logged") or 0)
    monkeypatch.setattr("sys.stdout", None)  # as pythonw has it
    monkeypatch.setattr("sys.stderr", None)
    assert daily.update() == 0
    assert "still logged" in only_log(tmp_path)


def test_a_crash_ends_up_in_the_log_without_keys(tmp_path, monkeypatch):
    def crash(argv):
        raise RuntimeError("no answer from https://example.com/?api_key=SECRET")

    monkeypatch.setattr(daily, "start_database", lambda: None)
    monkeypatch.setattr(refresh, "main", crash)
    assert daily.update() == 1
    log = only_log(tmp_path)
    assert "no answer from" in log and "Finished with problems" in log
    assert "SECRET" not in log


def test_old_logs_are_removed(tmp_path, monkeypatch):
    (tmp_path / "logs").mkdir()
    for day in range(1, 32):
        (tmp_path / "logs" / f"2020-01-{day:02}_070000.log").write_text("old")
    monkeypatch.setattr(daily, "start_database", lambda: None)
    monkeypatch.setattr(refresh, "main", lambda argv: 0)
    daily.update()
    names = sorted(p.name for p in (tmp_path / "logs").iterdir())
    assert len(names) == daily.KEEP_LOGS
    assert names[0] == "2020-01-03_070000.log"


def test_docker_is_started_only_when_needed(monkeypatch):
    commands, up = [], set()

    def fake_run(*command, timeout=60):
        commands.append(command)
        if command[:3] == ("docker", "desktop", "start"):
            up.add("docker")
        if command[:3] == ("docker", "compose", "up"):
            up.add("database")
        code = 0 if command[1] != "info" or "docker" in up else 1
        return subprocess.CompletedProcess(command, code, "", "")

    monkeypatch.setattr(daily, "run", fake_run)
    monkeypatch.setattr(daily, "database_answers", lambda: "database" in up)
    daily.start_database()
    assert [c[1] for c in commands] == ["info", "desktop", "info", "compose"]
    commands.clear()
    daily.start_database()
    assert commands == []


def test_a_docker_that_stays_away_is_explained(monkeypatch):
    failed = subprocess.CompletedProcess([], 1, "", "")
    monkeypatch.setattr(daily, "run", lambda *command, timeout=60: failed)
    monkeypatch.setattr(daily, "database_answers", lambda: False)
    monkeypatch.setattr(daily, "wait_for", lambda check, seconds: check())
    with pytest.raises(daily.Problem, match="Docker Desktop did not start"):
        daily.start_database()


def test_the_schedule_survives_odd_folder_names(monkeypatch):
    folder = PureWindowsPath(r"C:\Users\O'Neil\my code")
    monkeypatch.setattr(daily, "PROJECT", folder)
    script = daily.schedule_script("07:00", folder / ".venv" / "python.exe")
    assert r"'C:\Users\O''Neil\my code\.venv\pythonw.exe'" in script
    assert r"-WorkingDirectory 'C:\Users\O''Neil\my code'" in script
    assert "-At '07:00'" in script


def test_times_are_checked():
    assert daily.clock_time("7:05") == "07:05"
    with pytest.raises(argparse.ArgumentTypeError):
        daily.clock_time("7am'; rm")
