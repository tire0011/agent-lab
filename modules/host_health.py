"""Host health checks at the start of every initiative tick.

2026-11-22 the VM disk was 93 % full (30,000 leftover test directories in
/tmp) and nobody noticed. Each tick now checks fixed limits without a model:
free disk, free memory and leftover /tmp entries. On low disk Nexus first
cleans up after itself; if a blocking problem remains, the tick starts no new
work, and the owner hears about each problem at most once a day.

2026-12-08 llama-server crash-looped for hours on an unsupported --mlock flag
and nobody noticed (#987). A crash-looping or long-inactive llama-server is
now a blocking health problem the same way: Nexus runs on that local model,
so no new work while it is down.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

GB = 1024 ** 3
DISK_BLOCK_FREE_RATIO = 0.10
DISK_BLOCK_FREE_BYTES = 3 * GB
DISK_WARN_FREE_RATIO = 0.20
DISK_WARN_FREE_BYTES = 5 * GB
MEMORY_WARN_AVAILABLE_RATIO = 0.10
TMP_WARN_ENTRIES = 5000
# #987: llama-server health. Inactive (not "active") for longer than this, or
# this many restarts, is a blocking problem: the local model is down or
# crash-looping and Nexus runs on it.
LLAMA_SERVICE = "llama-server"
LLAMA_INACTIVE_LIMIT = timedelta(minutes=10)
LLAMA_CRASH_RESTARTS = 5
LLAMA_RESTART_WINDOW = timedelta(minutes=20)  # Covers the 15-minute tick cadence.
SYSTEMD_RESTART_SCHEDULED = "5eb03494b6584870a536b337290809b3"
# #991: where the system journal lives. The directories themselves are
# world-readable on most systems (0755 root:systemd-journal); what actually
# lets journalctl return entries for a non-privileged user is read access to
# a *.journal file inside (usually limited to the systemd-journal/adm groups).
JOURNAL_DIRS = ("/var/log/journal", "/run/log/journal")
# Own leftovers in the temp dir older than this are removed when disk is low.
OWN_TMP_MAX_AGE_SECONDS = 2 * 86400
MEMINFO = "/proc/meminfo"
ALARM_DECISION = "health_alarm"
ALARM_REPEAT = timedelta(hours=24)


@dataclass(frozen=True)
class Problem:
    name: str
    detail: str
    blocking: bool = False


def _disk(path: str) -> Problem | None:
    usage = shutil.disk_usage(path)
    free, ratio = usage.free, usage.free / usage.total if usage.total else 1.0
    detail = f"disk {path}: {free / GB:.1f} GB free ({ratio:.0%})"
    if ratio < DISK_BLOCK_FREE_RATIO or free < DISK_BLOCK_FREE_BYTES:
        return Problem("disk_low", detail, blocking=True)
    if ratio < DISK_WARN_FREE_RATIO or free < DISK_WARN_FREE_BYTES:
        return Problem("disk_low", detail)
    return None


def _memory() -> Problem | None:
    try:
        values = {}
        for line in Path(MEMINFO).read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            values[key] = int(rest.split()[0])
        ratio = values["MemAvailable"] / values["MemTotal"]
    except (OSError, KeyError, ValueError, IndexError, ZeroDivisionError):
        return None
    if ratio < MEMORY_WARN_AVAILABLE_RATIO:
        return Problem("memory_low", f"memory: {ratio:.0%} available")
    return None


def _tmp_entries(tmp: str) -> Problem | None:
    try:
        count = sum(1 for _ in os.scandir(tmp))
    except OSError:
        return None
    if count > TMP_WARN_ENTRIES:
        return Problem("tmp_leftovers", f"{tmp}: {count} entries (leftovers of test or agent runs?)")
    return None


def _systemctl_show(service: str, properties: tuple[str, ...]) -> dict[str, str]:
    """`systemctl show` as a key=value dict (empty when systemd is absent)."""
    try:
        done = subprocess.run(
            ["systemctl", "show", service, *(f"--property={p}" for p in properties)],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    values: dict[str, str] = {}
    for line in done.stdout.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            values[key.strip()] = value.strip()
    return values


def _parse_systemd_timestamp(text: str) -> datetime | None:
    """Parse a `systemctl show` timestamp like 'Mon 2026-12-08 09:30:12 UTC'."""
    text = text.strip()
    if not text or text.startswith("n/a"):
        return None
    for fmt in ("%a %Y-%m-%d %H:%M:%S %Z", "%a %Y-%m-%d %H:%M:%S"):
        try:
            stamp = datetime.strptime(text, fmt)
        except ValueError:
            continue
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp
    return None


def _journal_readable() -> bool:
    """True when this user can read at least one system journal file.

    A user outside systemd-journal/adm gets exit 0 with no lines from
    journalctl (#991), so journal readability decides whether an empty
    result means "no restarts" or "unknown".
    """
    for base in JOURNAL_DIRS:
        try:
            machines = os.listdir(base)
        except OSError:
            continue
        for machine in machines:
            directory = os.path.join(base, machine)
            try:
                names = os.listdir(directory)
            except OSError:
                continue
            for name in names:
                if name.endswith((".journal", ".journal~")) and os.access(os.path.join(directory, name), os.R_OK):
                    return True
    return False


def _recent_llama_restarts(service: str, now: datetime) -> int | None:
    """Count automatic restart jobs in this boot, even between health ticks.

    None means unknown: no readable system journal, a failed journalctl, or
    an empty result. journalctl exits 0 with no lines when the journal is
    unreadable (#991); that must not count as 0 restarts, or an active crash
    loop would go unnoticed and the NRestarts fallback in _llama_server
    would never run.
    """
    if not _journal_readable():
        return None
    try:
        done = subprocess.run(
            ["journalctl", "--boot", "--no-pager", "--quiet", "--output=cat",
             f"--unit={service}.service", f"--lines={LLAMA_CRASH_RESTARTS}",
             f"--since=@{(now - LLAMA_RESTART_WINDOW).timestamp():.0f}",
             f"--until=@{now.timestamp():.0f}", f"MESSAGE_ID={SYSTEMD_RESTART_SCHEDULED}"],
            capture_output=True, text=True, timeout=15, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = done.stdout.splitlines()
    if not lines:
        # With --quiet an unreadable journal is indistinguishable from zero
        # entries; treat it as unknown so the NRestarts fallback can run.
        return None
    return len(lines)


def _llama_server(now: datetime, service: str = LLAMA_SERVICE) -> Problem | None:
    """A crash-looping or long-inactive llama-server is a host problem (#987).

    Never crash-looping silently again: 2026-12-08 the service restarted
    hundreds of times on an unsupported --mlock flag while Nexus kept working.
    """
    props = _systemctl_show(service, ("LoadState", "ActiveState", "NRestarts", "StateChangeTimestamp"))
    if props.get("LoadState", "not-found") == "not-found" or not props.get("ActiveState"):
        return None  # no llama-server unit on this host
    state = props["ActiveState"]
    try:
        restarts = int(props.get("NRestarts") or 0)
    except ValueError:
        restarts = 0
    recent = _recent_llama_restarts(service, now)
    if recent is not None and recent >= LLAMA_CRASH_RESTARTS:
        return Problem(
            "llama_server_crashloop",
            f"llama-server is {state} with at least {recent} automatic restarts "
            f"in the last {int(LLAMA_RESTART_WINDOW.total_seconds() // 60)} min (crash-looping)",
            blocking=True,
        )
    if state != "active":
        if recent is None and restarts >= LLAMA_CRASH_RESTARTS:
            return Problem(
                "llama_server_crashloop",
                f"llama-server is {state} after {restarts} automatic restarts "
                "(crash-looping? Recent journal unavailable)",
                blocking=True,
            )
        changed = _parse_systemd_timestamp(props.get("StateChangeTimestamp", ""))
        if changed is not None and now - changed > LLAMA_INACTIVE_LIMIT:
            minutes = int((now - changed).total_seconds() // 60)
            return Problem(
                "llama_server_down",
                f"llama-server is {state} for {minutes} min "
                f"(systemctl is-active != active for more than {int(LLAMA_INACTIVE_LIMIT.total_seconds() // 60)} min)",
                blocking=True,
            )
    return None


def check(disk_path: str = "/", tmp: str | None = None,
          now: datetime | None = None) -> list[Problem]:
    tmp = tmp or tempfile.gettempdir()
    now = now or datetime.now(timezone.utc)
    checks: list[Callable[[], Problem | None]] = [
        lambda: _disk(disk_path), _memory, lambda: _tmp_entries(tmp),
        lambda: _llama_server(now),
    ]
    problems = []
    for run in checks:
        try:
            problem = run()
        except OSError:
            problem = None
        if problem is not None:
            problems.append(problem)
    return problems


def clean_own_tmp(tmp: str | None = None, max_age_seconds: float = OWN_TMP_MAX_AGE_SECONDS,
                  now: float | None = None) -> int:
    """Remove this user's top-level temp entries untouched for *max_age_seconds*."""
    tmp = tmp or tempfile.gettempdir()
    now = time.time() if now is None else now
    uid = os.getuid()
    removed = 0
    try:
        entries = list(os.scandir(tmp))
    except OSError:
        return 0
    for entry in entries:
        try:
            info = entry.stat(follow_symlinks=False)
            if info.st_uid != uid or now - info.st_mtime < max_age_seconds:
                continue
            if entry.is_dir(follow_symlinks=False):
                shutil.rmtree(entry.path, ignore_errors=True)
            else:
                os.unlink(entry.path)
            removed += not os.path.lexists(entry.path)
        except OSError:
            continue
    return removed


def _should_alarm(db_path: str, name: str, now: datetime) -> bool:
    """True once a day per problem; records the alarm."""
    try:
        conn = sqlite3.connect(db_path, timeout=30)
    except sqlite3.Error:
        return True
    try:
        rows = conn.execute(
            "SELECT created_at FROM nexus_initiative_log WHERE decision = ? AND source_ref = ? "
            "ORDER BY created_at DESC LIMIT 1", (ALARM_DECISION, name),
        ).fetchall()
        if rows and now - datetime.fromisoformat(rows[0][0]) < ALARM_REPEAT:
            return False
        with conn:
            conn.execute(
                "INSERT INTO nexus_initiative_log (tick_id, created_at, decision, source_ref) "
                "VALUES (?, ?, ?, ?)",
                (f"health-{name}-{now.isoformat()}", now.isoformat(), ALARM_DECISION, name),
            )
        return True
    except (sqlite3.Error, ValueError):
        return True
    finally:
        conn.close()


@dataclass
class HealthResult:
    problems: list[Problem]
    messages: list[str]
    cleaned: int = 0

    @property
    def blocking(self) -> list[Problem]:
        return [p for p in self.problems if p.blocking]


def run(db_path: str, *, disk_path: str = "/", tmp: str | None = None,
        cleanups: list[Callable[[], int]] | None = None,
        now: datetime | None = None) -> HealthResult:
    """Check, clean up once if the disk is low, check again; owner messages
    for new problems (at most once a day each)."""
    now = now or datetime.now(timezone.utc)
    problems = check(disk_path, tmp, now)
    cleaned = 0
    if any(p.name in {"disk_low", "tmp_leftovers"} for p in problems):
        for cleanup in cleanups if cleanups is not None else [lambda: clean_own_tmp(tmp)]:
            try:
                cleaned += cleanup()
            except Exception:  # noqa: BLE001 - a failed cleanup must not break the tick
                continue
        problems = check(disk_path, tmp, now)
    messages = []
    for problem in problems:
        if _should_alarm(db_path, problem.name, now):
            action = "no new work until fixed" if problem.blocking else "warning"
            messages.append(f"Health: {problem.detail} ({action}; cleaned {cleaned} own temp entries)")
    return HealthResult(problems, messages, cleaned)
