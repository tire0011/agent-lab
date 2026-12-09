#!/usr/bin/env python3
"""Post-merge live verification for issue #994 (review follow-up for #991).

Run on the production VM as the Nexus user. Records, as one JSON report:

1. Startup smoke checks for the claude, codex and vibe CLIs through the guarded
   worker path (``GuardedWorker`` -> ``worker_command`` -> ``setpriv
   --no-new-privs``), confirming each CLI process starts with NoNewPrivs set.
2. That ``modules/host_health._recent_llama_restarts`` really finds the
   llama-server restart journal entries for the Nexus user (live journalctl,
   no mocks), and that the llama tune state lives under /var/lib/nexus/llama.
3. The actual health tick cadence from the recorded ``host_health_ticks``
   samples, to confirm the 20-minute LLAMA_RESTART_WINDOW still covers it
   (a wider gap can hide a crash loop from the NRestarts fallback, #994).

Every section has an ``outcome`` of ``passed``, ``failed`` or ``incomplete``
(#994 review): a skipped, substituted, interrupted or inconclusive check is
never ``passed``. The report's ``outcome`` is ``passed`` only when every
section passed; exit code 0 = passed, 1 = failed, 2 = incomplete,
130 = interrupted.

Real Nexus data is read only through the NEXUS_PROD_DB_SNAPSHOT copy, opened
read-only; the live database is never opened. Nothing here tunes, restarts or
reconfigures the live llama-server (#987).
"""

from __future__ import annotations

import argparse
import json
import os
import pwd
import re
import stat
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules import host_health  # noqa: E402
from modules import worker_smoke  # noqa: E402

PASSED, FAILED, INCOMPLETE = "passed", "failed", "incomplete"
SECTIONS = ("worker_smoke", "llama_journal", "llama_tune_state", "tick_cadence")

# #987: the one place the llama tune state must live. NEXUS_LLAMA_STATE_DIR can
# move it (scripts/nexus-llama-model.sh), which is exactly what this check has
# to rule out, so the expected location is fixed here, not read from the env.
EXPECTED_LLAMA_STATE_DIR = "/var/lib/nexus/llama"
LLAMA_STATE_ENV = "NEXUS_LLAMA_STATE_DIR"
TUNE_SNAPSHOT = "llama-tune.snapshot"
# Present only while a tune runs or after one was interrupted (nexus-llama-model.sh).
TUNE_IN_FLIGHT = ("llama-tune.pending", "llama-tune.finalizing", "llama-tune.reload")
# Where the tune state lived before #987 (inside the deployed checkout).
LEGACY_STATE_SUBDIR = "state"
# The service user every Nexus unit runs as (deploy/*.service: User=agent).
DEFAULT_NEXUS_USER = os.environ.get("NEXUS_USER", "agent")
PROD_DB_SNAPSHOT_ENV = "NEXUS_PROD_DB_SNAPSHOT"
_ENTRY_RE = re.compile(r"^(\d+\.\d+) +")


def current_user() -> str:
    """The effective user (not $USER, which a caller can set to anything)."""
    try:
        return pwd.getpwuid(os.geteuid()).pw_name
    except KeyError:
        return str(os.geteuid())


def overall_outcome(sections: dict[str, dict]) -> str:
    outcomes = [sections.get(name, {}).get("outcome", INCOMPLETE) for name in SECTIONS]
    if FAILED in outcomes:
        return FAILED
    if all(o == PASSED for o in outcomes):
        return PASSED
    return INCOMPLETE


# --- 1. CLI startup smoke checks -------------------------------------------

def worker_smoke_report(repo_root: str, bins: dict[str, str], timeout: int, *,
                        workdir: str | None = None,
                        runner: Callable[..., list] = worker_smoke.run_all) -> dict:
    """All three CLIs must start through the guarded path with NoNewPrivs=1.

    A substituted binary (``--bin``) proves the wrapper, not the real CLI, so
    an otherwise clean run with overrides is only ``incomplete``.
    """
    # A fresh directory per run: a rerun never sees the previous run's files.
    if workdir:
        Path(workdir).mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"overrides": sorted(bins)}
    try:
        with tempfile.TemporaryDirectory(prefix="nexus-994-smoke-", dir=workdir) as scratch:
            results = runner(scratch, repo_root, bins=bins or None, timeout_seconds=timeout)
    except Exception as exc:  # noqa: BLE001 - a crashed run is a failed check
        report.update(outcome=FAILED, status="error", error=f"{type(exc).__name__}: {exc}")
        return report
    report["providers"] = [
        {
            "provider": r.provider,
            "binary": r.binary,
            "ok": bool(r.ok),
            "started": r.started,
            "no_new_privs": r.no_new_privs,
            "argv_prefix": r.argv_prefix,
            "exit_code": r.exit_code,
            "success": r.success,
            "error": r.error,
        }
        for r in results
    ]
    seen = [p["provider"] for p in report["providers"]]
    missing = [p for p in worker_smoke.SMOKE_PROVIDERS if p not in seen]
    failing = [p["provider"] for p in report["providers"] if not p["ok"]]
    if failing:
        report.update(outcome=FAILED, status="cli_failed", failing=failing)
    elif missing:
        report.update(outcome=INCOMPLETE, status="providers_missing", missing=missing)
    elif bins:
        report.update(outcome=INCOMPLETE, status="stub_override")
    else:
        report.update(outcome=PASSED, status="all_started_with_no_new_privs")
    return report


def skipped_worker_smoke() -> dict:
    return {"outcome": INCOMPLETE, "status": "skipped",
            "detail": "--skip-workers: the CLI NoNewPrivs startup check was not run"}


# --- 2a. llama-server restart journal --------------------------------------

def latest_llama_restart(service: str, now: datetime) -> tuple[str, float | None]:
    """The newest scheduled-restart journal entry of *service* in this boot.

    Returns ``("found", unix_ts)``, ``("none", None)`` when the journal has no
    such entry, or ``("error", None)`` when the query itself failed.
    """
    command = ["journalctl", "--system", "--boot", "--no-pager", "--output=short-unix",
               f"--until=@{now.timestamp():.0f}", f"--unit={service}.service",
               "--lines=1", f"MESSAGE_ID={host_health.SYSTEMD_RESTART_SCHEDULED}"]
    try:
        done = subprocess.run(command, env={**os.environ, "LC_ALL": "C"},
                              capture_output=True, text=True, timeout=15, check=True)
    except (OSError, subprocess.SubprocessError):
        return "error", None
    if done.stderr.strip():
        return "error", None
    lines = done.stdout.strip().splitlines()
    if lines == ["-- No entries --"]:
        return "none", None
    for line in reversed(lines):
        match = _ENTRY_RE.match(line)
        if match:
            return "found", float(match.group(1))
    return "error", None


def journal_report(now: datetime, *, user: str | None = None,
                   expected_user: str = DEFAULT_NEXUS_USER,
                   service: str = host_health.LLAMA_SERVICE) -> dict:
    """Live (unmocked) proof that the #991 detector finds restart entries.

    ``passed`` only for a positive match as the Nexus user: either restarts
    inside the current window, or - on a quiet host - the detector replayed at
    the newest restart entry of this boot finds it. A readable journal without
    any restart entry is ``incomplete``; a restart entry the detector misses
    is ``failed``.
    """
    user = user or current_user()
    report: dict[str, Any] = {
        "user": user,
        "expected_user": expected_user,
        "restart_window_minutes": int(host_health.LLAMA_RESTART_WINDOW.total_seconds() // 60),
        "systemctl": host_health._systemctl_show(
            service, ("LoadState", "ActiveState", "NRestarts", "StateChangeTimestamp")),
        "journal_readable": host_health._journal_readable(),
    }
    if user != expected_user:
        report.update(outcome=INCOMPLETE, status="wrong_user",
                      detail=f"run as {expected_user!r}: journal access is per user")
        return report
    if not report["journal_readable"]:
        report.update(outcome=FAILED, status="journal_unreadable")
        return report
    live = host_health._recent_llama_restarts(service, now)
    report["recent_llama_restarts"] = live
    if live:
        report.update(outcome=PASSED, status="confirmed", matched_at=now.isoformat(),
                      matched_restarts=live)
        return report
    lookup, stamp = latest_llama_restart(service, now)
    report["latest_restart_lookup"] = lookup
    if lookup == "error":
        report.update(outcome=FAILED, status="journal_query_failed")
        return report
    if lookup == "none":
        # Readable, but nothing to match: not a confirmation (#994 review).
        report.update(outcome=INCOMPLETE, status="no_matching_entries",
                      detail="no llama-server restart entry in this boot; rerun after one")
        return report
    latest = datetime.fromtimestamp(stamp, tz=timezone.utc)
    report["latest_restart_at"] = latest.isoformat()
    if live is None or latest >= now - host_health.LLAMA_RESTART_WINDOW:
        report.update(outcome=FAILED, status="detector_missed_entry",
                      detail="the current health query did not establish the expected result")
        return report
    at = datetime.fromtimestamp(stamp + 1, tz=timezone.utc)
    replay = host_health._recent_llama_restarts(service, at)
    report["replay_restarts"] = replay
    if replay:
        report.update(outcome=PASSED, status="confirmed", matched_at=at.isoformat(),
                      matched_restarts=replay)
    else:
        report.update(outcome=FAILED, status="detector_missed_entry",
                      detail="journalctl has a restart entry the health check did not find")
    return report


# --- 2b. llama tune state location -----------------------------------------

def tune_state_report(*, expected_dir: str = EXPECTED_LLAMA_STATE_DIR,
                      env: dict[str, str] | None = None,
                      repo_root: str | os.PathLike = ROOT) -> dict:
    """The tune state must really be in /var/lib/nexus/llama (#987).

    ``passed`` only when the tune snapshot is a non-empty regular file directly
    in that directory (not a symlink, not a relocated directory) and no tune is
    in flight. An alternate NEXUS_LLAMA_STATE_DIR, a symlinked directory or a
    snapshot left in the deployed checkout is ``failed``; an empty directory
    (no tune ran yet) or an interrupted/running tune is ``incomplete``.
    """
    env = os.environ if env is None else env
    report: dict[str, Any] = {"expected_dir": expected_dir}
    configured = env.get(LLAMA_STATE_ENV)
    report["configured_dir"] = configured
    if configured and (
        ".." in Path(configured).parts or Path(configured) != Path(expected_dir)
    ):
        report.update(outcome=FAILED, status="alternate_dir",
                      detail=f"{LLAMA_STATE_ENV} points the tune state away from {expected_dir}")
        return report
    legacy = Path(repo_root) / LEGACY_STATE_SUBDIR / TUNE_SNAPSHOT
    if os.path.lexists(legacy):
        report.update(outcome=FAILED, status="state_in_checkout", legacy_snapshot=str(legacy))
        return report
    try:
        dir_stat = os.lstat(expected_dir)
    except OSError as exc:
        report.update(outcome=INCOMPLETE, status="missing", error=str(exc))
        return report
    if not stat.S_ISDIR(dir_stat.st_mode) or os.path.realpath(expected_dir) != os.path.normpath(expected_dir):
        report.update(outcome=FAILED, status="relocated",
                      resolved_dir=os.path.realpath(expected_dir))
        return report
    try:
        entries = sorted(os.listdir(expected_dir))
    except OSError as exc:
        report.update(outcome=FAILED, status="unreadable", error=str(exc))
        return report
    report["entries"] = entries
    in_flight = [name for name in TUNE_IN_FLIGHT
                 if name in entries or f"{name}.nice" in entries or f"{name}.nice.absent" in entries]
    if in_flight:
        report.update(outcome=INCOMPLETE, status="tune_in_flight", in_flight=in_flight,
                      detail="a tune is running or was interrupted; rerun after it settles")
        return report
    snapshot = os.path.join(expected_dir, TUNE_SNAPSHOT)
    try:
        snap_stat = os.lstat(snapshot)
    except OSError:
        report.update(outcome=INCOMPLETE, status="no_tune_state",
                      detail=f"no {TUNE_SNAPSHOT} yet (no tune has run since #987)")
        return report
    if not stat.S_ISREG(snap_stat.st_mode):
        report.update(outcome=FAILED, status="snapshot_not_regular_file")
        return report
    if snap_stat.st_size == 0:
        report.update(outcome=FAILED, status="snapshot_empty")
        return report
    # Tune snapshots and transaction markers are published via rename. A
    # directory change during inspection invalidates the combined observation.
    try:
        final_entries = sorted(os.listdir(expected_dir))
        final_dir = os.lstat(expected_dir)
        final_snap = os.lstat(snapshot)
    except OSError:
        report.update(outcome=INCOMPLETE, status="state_changed")
        return report
    def version(info: os.stat_result) -> tuple[int, int, int, int]:
        return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns

    if (final_entries != entries or version(final_dir) != version(dir_stat)
            or version(final_snap) != version(snap_stat)):
        report.update(outcome=INCOMPLETE, status="state_changed")
        return report
    report.update(outcome=PASSED, status="present", snapshot=snapshot,
                  snapshot_bytes=snap_stat.st_size,
                  dropin_companion=next((n for n in (f"{TUNE_SNAPSHOT}.nice",
                                                     f"{TUNE_SNAPSHOT}.nice.absent")
                                         if n in entries), None))
    return report


# --- 3. health tick cadence ------------------------------------------------

def cadence_report(db_path: str | None) -> dict:
    """Actual health tick cadence from the recorded samples (read-only)."""
    window = host_health.LLAMA_RESTART_WINDOW.total_seconds()
    report: dict[str, Any] = {"db": db_path, "window_minutes": int(window // 60)}
    if not db_path or not os.path.isfile(db_path):
        report.update(outcome=INCOMPLETE, status="no_snapshot",
                      error=f"no snapshot database available (set {PROD_DB_SNAPSHOT_ENV})")
        return report
    gaps = host_health.tick_cadence(db_path)
    report["ticks_recorded"] = len(gaps) + 1 if gaps else 0
    report["max_gap_minutes"] = round(max(gaps) / 60, 1) if gaps else None
    report["gaps_over_window"] = sum(1 for g in gaps if g > window)
    report["covered_by_window"] = bool(gaps) and report["gaps_over_window"] == 0
    if not gaps:
        report.update(outcome=INCOMPLETE, status="not_enough_ticks")
    elif report["gaps_over_window"]:
        report.update(outcome=FAILED, status="gap_over_window")
    else:
        report.update(outcome=PASSED, status="covered")
    return report


# --- report ----------------------------------------------------------------

def write_report(path: str, text: str) -> None:
    """Atomic: an interrupted write never leaves a truncated report behind,
    and a second run replaces the first one whole."""
    target = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent or "."))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _section(fn: Callable[[], dict]) -> dict:
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - one crashed check must not hide the rest
        return {"outcome": FAILED, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def build_report(args: argparse.Namespace, now: datetime) -> tuple[dict, bool]:
    """Run all sections; returns (report, interrupted)."""
    bins = dict(item.split("=", 1) for item in args.bin if "=" in item)
    report: dict[str, Any] = {
        "issue": 994,
        "recorded_at": now.isoformat(),
        "host": os.uname().nodename,
        "user": current_user(),
    }
    steps: list[tuple[str, Callable[[], dict]]] = [
        ("worker_smoke", skipped_worker_smoke if args.skip_workers else
         (lambda: worker_smoke_report(args.repo_root, bins, args.timeout, workdir=args.workdir))),
        ("llama_journal", lambda: journal_report(now, expected_user=args.nexus_user)),
        ("llama_tune_state", lambda: tune_state_report(repo_root=args.repo_root)),
        ("tick_cadence", lambda: cadence_report(os.environ.get(PROD_DB_SNAPSHOT_ENV))),
    ]
    interrupted = False
    for name, fn in steps:
        if interrupted:
            report[name] = {"outcome": INCOMPLETE, "status": "not_run"}
            continue
        try:
            report[name] = _section(fn)
        except KeyboardInterrupt:
            interrupted = True
            report[name] = {"outcome": INCOMPLETE, "status": "interrupted"}
    report["outcome"] = INCOMPLETE if interrupted else overall_outcome(report)
    report["ok"] = report["outcome"] == PASSED
    report["incomplete"] = [n for n in SECTIONS if report[n]["outcome"] == INCOMPLETE]
    report["failed"] = [n for n in SECTIONS if report[n]["outcome"] == FAILED]
    return report, interrupted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--workdir", default=None,
                        help="parent directory for a fresh temporary smoke workspace")
    parser.add_argument("--bin", action="append", default=[], metavar="PROVIDER=PATH",
                        help="substitute a CLI (the smoke section is then only 'incomplete')")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--nexus-user", default=DEFAULT_NEXUS_USER,
                        help="the user the journal check must run as (default: %(default)s)")
    parser.add_argument("--skip-workers", action="store_true",
                        help="skip the CLI smoke checks; the report is then 'incomplete', never 'passed'")
    parser.add_argument("--out", default=None, help="also write the JSON report to this path")
    args = parser.parse_args(argv)

    report, interrupted = build_report(args, datetime.now(timezone.utc))
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        write_report(args.out, text)
    if interrupted:
        return 130
    return {PASSED: 0, FAILED: 1}.get(report["outcome"], 2)


if __name__ == "__main__":
    sys.exit(main())
