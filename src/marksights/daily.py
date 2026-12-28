"""Update the data every day, without anyone having to think of it.

    python -m marksights.daily                    update now, and keep a log
    python -m marksights.daily --schedule 07:00   let Windows do that every day at 7:00
    python -m marksights.daily --status           when it runs next, and how the last one went
    python -m marksights.daily --unschedule       stop doing it

If the PC is off or asleep at that time, Windows runs it once the PC is back on. It starts
Docker Desktop when that is closed. The model is not trained again, only its data is updated.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import datetime as dt
import io
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path, PurePath

import psycopg

from marksights.config import get_settings
from marksights.ingest import refresh

PROJECT = Path(__file__).parents[2]  # the folder with docker-compose.yml
LOGS = PROJECT / "data" / "logs"
KEEP_LOGS = 30
TASK = "Marksights daily update"
WINDOWS = sys.platform == "win32"
DOCKER_DESKTOP = r"C:\Program Files\Docker\Docker\Docker Desktop.exe"


class Problem(Exception):
    """Something a person has to fix, said in plain words."""


# --- the update ----------------------------------------------------------------


def run(*command: str, timeout: int = 60) -> subprocess.CompletedProcess:
    """Run a program without a window popping up."""
    flags = subprocess.CREATE_NO_WINDOW if WINDOWS else 0
    try:
        return subprocess.run(
            command,
            check=False,
            cwd=PROJECT,
            capture_output=True,
            text=True,
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            creationflags=flags,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return subprocess.CompletedProcess(command, 1, "", str(error))


def database_answers() -> bool:
    try:
        psycopg.connect(get_settings().database_url, connect_timeout=5).close()
    except psycopg.OperationalError:
        return False
    return True


def wait_for(check, seconds: int, sleep=time.sleep) -> bool:
    for _ in range(seconds // 5):
        if check():
            return True
        sleep(5)
    return check()


def docker_answers() -> bool:
    return run("docker", "info").returncode == 0


def start_database() -> None:
    """Make sure the database is up, starting Docker Desktop first if needed."""
    if database_answers():
        return
    if not docker_answers():
        print("Starting Docker Desktop.")
        started = run("docker", "desktop", "start", "--detach")
        if started.returncode and Path(DOCKER_DESKTOP).exists():
            # Older versions have no such command.
            subprocess.Popen([DOCKER_DESKTOP])
        if not wait_for(docker_answers, 300):
            raise Problem("Docker Desktop did not start within 5 minutes. Open it yourself once.")
    print("Starting the database.")
    result = run("docker", "compose", "up", "-d", timeout=300)
    if result.returncode:
        raise Problem(f"The database did not start: {result.stderr.strip()[-500:]}")
    if not wait_for(database_answers, 120):
        raise Problem("The database started but does not answer. Try: docker compose logs db")


@contextlib.contextmanager
def stay_awake():
    """Ask Windows not to fall asleep halfway. The screen may still turn off."""
    if not WINDOWS:
        yield
        return
    continuous, system_required = 0x80000000, 0x00000001
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state(ctypes.c_uint(continuous | system_required))
    try:
        yield
    finally:
        set_state(ctypes.c_uint(continuous))


class Tee(io.TextIOBase):
    """Writes to the log, and to the screen when there is one. A scheduled run has none."""

    def __init__(self, log, screen):
        self.log, self.screen = log, screen

    def write(self, text: str) -> int:
        self.log.write(text)
        self.log.flush()
        if self.screen:
            self.screen.write(text)
        return len(text)

    def flush(self) -> None:
        if self.screen:
            self.screen.flush()


def update() -> int:
    """One full update, written to a log of its own. Returns 0 when all went well."""
    LOGS.mkdir(parents=True, exist_ok=True)
    os.chdir(PROJECT)  # the cache folder is found from here
    started = dt.datetime.now()
    path = LOGS / f"{started:%Y-%m-%d_%H%M%S}.log"
    with path.open("w", encoding="utf-8") as log:
        out, err = Tee(log, sys.stdout), Tee(log, sys.stderr)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), stay_awake():
            print(f"Marksights daily update, {started:%d %B %Y %H:%M}")
            try:
                start_database()
                code = refresh.main([])
            except Problem as problem:
                print(f"\nPROBLEM: {problem}")
                code = 1
            except Exception:  # noqa: BLE001 - nobody is watching, so it must be in the log
                print(refresh.redact(traceback.format_exc()))
                code = 1
            minutes = (dt.datetime.now() - started).total_seconds() / 60
            print(f"{'Finished with problems' if code else 'Finished'} after {minutes:.0f} minutes.")
    for old in sorted(LOGS.glob("*.log"))[:-KEEP_LOGS]:
        old.unlink()
    return code


# --- the Windows schedule ------------------------------------------------------


def quoted(text) -> str:
    """As a PowerShell string. Between single quotes, only a single quote is special."""
    return "'" + str(text).replace("'", "''") + "'"


def schedule_script(at: str, python: PurePath) -> str:
    """The PowerShell that makes the daily task, or replaces the one that was there."""
    # pythonw is Python without a window.
    windowless = python.with_name("pythonw.exe")
    return f"""\
$ErrorActionPreference = 'Stop'
$action = New-ScheduledTaskAction -Execute {quoted(windowless)} `
    -Argument '-m marksights.daily' -WorkingDirectory {quoted(PROJECT)}
$trigger = New-ScheduledTaskTrigger -Daily -At {quoted(at)}
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 6)
Register-ScheduledTask -TaskName {quoted(TASK)} -Action $action -Trigger $trigger `
    -Settings $settings -Description 'Updates the Marksights data' -Force | Out-Null
"""


STATUS_SCRIPT = f"""\
$ErrorActionPreference = 'Stop'
$task = Get-ScheduledTask -TaskName {quoted(TASK)}
($task | Get-ScheduledTaskInfo).NextRunTime.ToString('dd/MM/yyyy HH:mm')
"""


def powershell(script: str) -> subprocess.CompletedProcess:
    return run("powershell", "-NoProfile", "-NonInteractive", "-Command", script)


def clock_time(text: str) -> str:
    try:
        return dt.datetime.strptime(text, "%H:%M").strftime("%H:%M")
    except ValueError:
        raise argparse.ArgumentTypeError("write the time like 07:00") from None


def schedule(at: str) -> int:
    result = powershell(schedule_script(at, Path(sys.executable)))
    if result.returncode:
        print(f"Windows refused to make the task:\n{result.stderr.strip()}")
        return 1
    print(f"Done. The data now updates every day at {at}, or as soon as the PC is on after that.")
    print("You have to be signed in to Windows, but a locked screen is fine.")
    print("Check on it with: python -m marksights.daily --status")
    return 0


def unschedule() -> int:
    stop = f"Unregister-ScheduledTask -TaskName {quoted(TASK)} -Confirm:$false -ErrorAction Stop"
    if powershell(stop).returncode:
        print("There was no daily update to stop.")
        return 1
    print("The daily update is off.")
    return 0


def status() -> int:
    if WINDOWS:
        result = powershell(STATUS_SCRIPT)
        next_run = "not set up" if result.returncode else result.stdout.strip()
        print(f"Next update: {next_run}")
    logs = sorted(LOGS.glob("*.log"))
    if not logs:
        print("It has not run yet.")
        return 0
    lines = logs[-1].read_text(encoding="utf-8").splitlines()
    print(f"Last update: {logs[-1]}\n")
    print("\n".join(lines[-20:]))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Update the data every day.")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--schedule", type=clock_time, metavar="07:00", help="run daily at this time")
    choice.add_argument("--unschedule", action="store_true", help="stop the daily update")
    choice.add_argument("--status", action="store_true", help="next run, and how the last one went")
    args = parser.parse_args()
    if sys.stdout:
        sys.stdout.reconfigure(errors="replace")
    if (args.schedule or args.unschedule) and not WINDOWS:
        print("This sets up Windows only. Elsewhere, add `python -m marksights.daily` to cron.")
        return 1
    if args.schedule:
        return schedule(args.schedule)
    if args.unschedule:
        return unschedule()
    if args.status:
        return status()
    return update()


if __name__ == "__main__":
    sys.exit(main())
