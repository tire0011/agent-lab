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

2026-12-09 (#994, review follow-up for #991): the NRestarts fallback
(_recent_counter_growth) can only see growth between two health ticks inside
LLAMA_RESTART_WINDOW, so a tick gap wider than the window can hide an active
crash loop when the journal is unreadable. Every health check is therefore
recorded, and a gap beyond the window is reported as a non-blocking
health_tick_gap problem (the owner hears about it at most once a day).

2026-12-10 (#1001, review follow-up for #994): a gap that crosses a boot-id
change (VM reboot, planned downtime, first tick after a deploy) is expected,
not a blind spot - after a reboot the journal and the NRestarts counter start
fresh anyway. health_tick_gap warnings therefore ignore gaps between ticks
recorded under different boot ids; gaps inside one boot still warn.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from contextlib import closing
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
# #994: health-tick cadence is recorded so a gap wider than LLAMA_RESTART_WINDOW
# - under which the NRestarts fallback can miss a crash loop - is visible.
# #1001: gaps that cross a boot-id change (reboot, planned downtime) are
# expected and never warn.
HEALTH_TICK_RETENTION = timedelta(days=8)
SYSTEMD_RESTART_SCHEDULED = "5eb03494b6584870a536b337290809b3"
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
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
    if done.returncode:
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
                if (name.startswith(("system.", "system@"))
                        and name.endswith((".journal", ".journal~"))
                        and os.access(os.path.join(directory, name), os.R_OK)):
                    return True
    return False


def _recent_llama_restarts(service: str, now: datetime) -> int | None:
    """Count automatic restart jobs in this boot, even between health ticks.

    None means the query could not establish whether there were entries.
    """
    if not _journal_readable():
        return None
    command = ["journalctl", "--system", "--boot", "--no-pager",
               f"--until=@{now.timestamp():.0f}"]
    options = dict(env={**os.environ, "LC_ALL": "C"}, capture_output=True,
                   text=True, timeout=15, check=True)
    try:
        done = subprocess.run(
            [*command, "--output=short-unix", f"--unit={service}.service",
             f"--lines={LLAMA_CRASH_RESTARTS}",
             f"--since=@{(now - LLAMA_RESTART_WINDOW).timestamp():.0f}",
             f"MESSAGE_ID={SYSTEMD_RESTART_SCHEDULED}"], **options,
        )
        lines = done.stdout.strip().splitlines()
        if done.stderr.strip() or not lines:
            return None
        if lines == ["-- No entries --"]:
            # A readable file could be from an earlier boot. Verify that
            # journalctl can actually see the current boot's manager entries.
            probe = subprocess.run(
                [*command, "--output=json", "--output-fields=_PID", "--lines=1", "_PID=1"],
                **options,
            )
            if probe.stderr.strip() or not probe.stdout.strip():
                return None
            entry = json.loads(probe.stdout)
            return 0 if isinstance(entry, dict) and entry.get("_PID") == "1" else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    # short-unix prefixes each entry with its Unix timestamp. Continuation
    # lines in multiline messages are indented and must not count as entries.
    entries = sum(bool(re.match(r"^\d+\.\d+ +", line)) for line in lines)
    return entries or None


def _recent_counter_growth(db_path: str, service: str, now: datetime, count: int) -> int:
    """Record a sample and compute a lower bound on restarts in the window."""
    try:
        boot_id = BOOT_ID.read_text().strip()
        if not boot_id:
            return 0
        stamp = now.timestamp()
        cutoff = (now - LLAMA_RESTART_WINDOW).timestamp()
        with closing(sqlite3.connect(db_path, timeout=1)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS host_restart_samples (
                    service TEXT, boot_id TEXT, observed REAL, count INTEGER,
                    PRIMARY KEY (service, observed)
                )
            """)
            latest = conn.execute(
                "SELECT observed, count FROM host_restart_samples WHERE service = ? "
                "AND boot_id = ? ORDER BY observed DESC LIMIT 1", (service, boot_id),
            ).fetchone()
            if latest and stamp < latest[0]:
                return 0
            conn.execute(
                "DELETE FROM host_restart_samples WHERE service = ? "
                "AND (boot_id != ? OR observed < ?)", (service, boot_id, cutoff),
            )
            if latest and count < latest[1]:
                conn.execute("DELETE FROM host_restart_samples WHERE service = ?", (service,))
            conn.execute(
                "INSERT INTO host_restart_samples VALUES (?, ?, ?, ?) "
                "ON CONFLICT(service, observed) DO UPDATE SET count = excluded.count",
                (service, boot_id, stamp, count),
            )
            baseline, = conn.execute(
                "SELECT count FROM host_restart_samples WHERE service = ? "
                "ORDER BY observed LIMIT 1", (service,),
            ).fetchone()
            return count - baseline
    except (OSError, sqlite3.Error):
        return 0


def _ensure_health_tick_table(conn: sqlite3.Connection) -> None:
    """Create host_health_ticks with its boot_id column, migrating older
    databases whose table predates the column (#1001)."""
    conn.execute("CREATE TABLE IF NOT EXISTS host_health_ticks "
                 "(observed REAL PRIMARY KEY, boot_id TEXT)")
    columns = {row[1] for row in conn.execute("PRAGMA table_info(host_health_ticks)")}
    if "boot_id" not in columns:
        conn.execute("ALTER TABLE host_health_ticks ADD COLUMN boot_id TEXT")


def _record_health_tick(db_path: str, now: datetime) -> float | None:
    """Record this health check; seconds since the previous tick (None on the
    first tick or when the store cannot be written). Never raises.

    #1001: None is also returned when the previous tick was recorded under a
    different boot id - a gap across a reboot is expected, so it must not
    raise a health_tick_gap warning. Rows migrated from before the boot_id
    column have NULL there and count as a different boot (one quiet tick
    after an upgrade, never a false alarm).
    """
    try:
        boot_id = BOOT_ID.read_text().strip()
        stamp = now.timestamp()
        cutoff = (now - HEALTH_TICK_RETENTION).timestamp()
        with closing(sqlite3.connect(db_path, timeout=1)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            _ensure_health_tick_table(conn)
            latest = conn.execute(
                "SELECT observed, boot_id FROM host_health_ticks ORDER BY observed DESC LIMIT 1"
            ).fetchone()
            conn.execute("DELETE FROM host_health_ticks WHERE observed < ?", (cutoff,))
            conn.execute("INSERT OR IGNORE INTO host_health_ticks VALUES (?, ?)", (stamp, boot_id))
            if latest is None or latest[1] != boot_id:
                return None
            return stamp - latest[0]
    except (OSError, sqlite3.Error):
        return None


def tick_cadence(db_path: str, *, limit: int = 1000) -> list[float]:
    """Gaps in seconds between consecutive recorded health ticks, oldest first.

    Empty when nothing was recorded or the store is unreadable. Read-only, so
    it is safe to point at the production snapshot (NEXUS_PROD_DB_SNAPSHOT).
    """
    try:
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)) as conn:
            rows = conn.execute(
                "SELECT observed FROM host_health_ticks ORDER BY observed LIMIT ?",
                (limit + 1,),
            ).fetchall()
    except (OSError, sqlite3.Error):
        return []
    stamps = [float(row[0]) for row in rows]
    return [later - earlier for earlier, later in zip(stamps, stamps[1:])]


def _llama_server(now: datetime, service: str = LLAMA_SERVICE,
                  *, db_path: str | None = None) -> Problem | None:
    """Detect recent crash loops and extended inactivity (#987, #991)."""
    props = _systemctl_show(service, ("LoadState", "ActiveState", "NRestarts", "StateChangeTimestamp"))
    if props.get("LoadState", "not-found") == "not-found" or not props.get("ActiveState"):
        return None
    state = props["ActiveState"]
    recent = _recent_llama_restarts(service, now)
    try:
        restarts = int(props.get("NRestarts", ""))
    except ValueError:
        restarts = -1
    # Keep samples even when the journal is available so a subsequent failure
    # can use an established baseline.
    growth = _recent_counter_growth(db_path, service, now, restarts) if db_path and restarts >= 0 else 0
    if recent is None:
        recent = growth
    if recent >= LLAMA_CRASH_RESTARTS:
        return Problem(
            "llama_server_crashloop",
            f"llama-server is {state} with at least {recent} automatic restarts "
            f"in the last {int(LLAMA_RESTART_WINDOW.total_seconds() // 60)} min (crash-looping)",
            blocking=True,
        )
    if state != "active":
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
          now: datetime | None = None, *, db_path: str | None = None) -> list[Problem]:
    tmp = tmp or tempfile.gettempdir()
    now = now or datetime.now(timezone.utc)
    checks: list[Callable[[], Problem | None]] = [
        lambda: _disk(disk_path), _memory, lambda: _tmp_entries(tmp),
        lambda: _llama_server(now, db_path=db_path),
    ]
    problems = []
    for run in checks:
        try:
            problem = run()
        except OSError:
            problem = None
        if problem is not None:
            problems.append(problem)
    if db_path:
        gap = _record_health_tick(db_path, now)
        # 2026-12-12: with a readable journal the restart count comes from the
        # journal itself, so a wide tick gap hides nothing; only warn without it.
        if (gap is not None and gap > LLAMA_RESTART_WINDOW.total_seconds()
                and not _journal_readable()):
            window = int(LLAMA_RESTART_WINDOW.total_seconds() // 60)
            problems.append(Problem(
                "health_tick_gap",
                f"health checks {int(gap // 60)} min apart (> {window} min): the NRestarts "
                "crash-loop fallback can miss restarts between ticks when the journal is "
                "unreadable (#994)",
            ))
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
    problems = check(disk_path, tmp, now, db_path=db_path)
    cleaned = 0
    if any(p.name in {"disk_low", "tmp_leftovers"} for p in problems):
        for cleanup in cleanups if cleanups is not None else [lambda: clean_own_tmp(tmp)]:
            try:
                cleaned += cleanup()
            except Exception:  # noqa: BLE001 - a failed cleanup must not break the tick
                continue
        problems = check(disk_path, tmp, now, db_path=db_path)
    messages = []
    for problem in problems:
        if _should_alarm(db_path, problem.name, now):
            action = "no new work until fixed" if problem.blocking else "warning"
            messages.append(f"Health: {problem.detail} ({action}; cleaned {cleaned} own temp entries)")
    return HealthResult(problems, messages, cleaned)
