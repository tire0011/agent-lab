#!/usr/bin/env python3
"""Post-merge live verification for issue #994 (review follow-up for #991).

Run on the production VM as the Nexus user. Records, as one JSON report:

1. Startup smoke checks for the claude, codex and vibe CLIs through the guarded
   worker path (``GuardedWorker`` -> ``worker_command`` -> ``setpriv
   --no-new-privs``), confirming each CLI process starts with NoNewPrivs set.
   Use ``--bin provider=path`` to substitute a stub instead of a real CLI.
2. That ``modules/host_health._recent_llama_restarts`` really finds the
   llama-server restart journal entries for the Nexus user (live journalctl,
   no mocks), and that the llama tune state lives under /var/lib/nexus/llama.
3. The actual health tick cadence from the recorded ``host_health_ticks``
   samples, to confirm the 20-minute LLAMA_RESTART_WINDOW still covers it
   (a wider gap can hide a crash loop from the NRestarts fallback, #994).

Real Nexus data is read only through the NEXUS_PROD_DB_SNAPSHOT copy, opened
read-only; the live database is never opened. Nothing here tunes, restarts or
reconfigures the live llama-server (#987).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules import host_health  # noqa: E402
from modules import worker_smoke  # noqa: E402

LLAMA_STATE_DIR = os.environ.get("NEXUS_LLAMA_STATE_DIR", "/var/lib/nexus/llama")
PROD_DB_SNAPSHOT_ENV = "NEXUS_PROD_DB_SNAPSHOT"


def worker_smoke_report(repo_root: str, workdir: str, bins: dict[str, str], timeout: int) -> dict:
    results = worker_smoke.run_all(workdir, repo_root, bins=bins or None, timeout_seconds=timeout)
    return {
        "ok": all(r.ok for r in results),
        "providers": [
            {
                "provider": r.provider,
                "binary": r.binary,
                "started": r.started,
                "no_new_privs": r.no_new_privs,
                "argv_prefix": r.argv_prefix,
                "exit_code": r.exit_code,
                "success": r.success,
                "error": r.error,
            }
            for r in results
        ],
    }


def journal_report(now: datetime) -> dict:
    """Live (unmocked) view of what the #991 restart detection sees."""
    props = host_health._systemctl_show(
        host_health.LLAMA_SERVICE,
        ("LoadState", "ActiveState", "NRestarts", "StateChangeTimestamp"),
    )
    return {
        "journal_readable": host_health._journal_readable(),
        "recent_llama_restarts": host_health._recent_llama_restarts(host_health.LLAMA_SERVICE, now),
        "restart_window_minutes": int(host_health.LLAMA_RESTART_WINDOW.total_seconds() // 60),
        "systemctl": props,
    }


def tune_state_report(state_dir: str = LLAMA_STATE_DIR) -> dict:
    """The llama tune state must live outside the deployed checkout (#987)."""
    path = Path(state_dir)
    try:
        entries = sorted(p.name for p in path.iterdir())
    except OSError as exc:
        return {"state_dir": state_dir, "exists": path.is_dir(), "error": str(exc), "entries": []}
    return {"state_dir": state_dir, "exists": path.is_dir(), "entries": entries}


def cadence_report(db_path: str | None, now: datetime) -> dict:
    """Actual health tick cadence from the recorded samples (read-only)."""
    report: dict = {"db": db_path, "window_minutes": int(host_health.LLAMA_RESTART_WINDOW.total_seconds() // 60)}
    if not db_path or not os.path.isfile(db_path):
        report["error"] = "no snapshot database available (set NEXUS_PROD_DB_SNAPSHOT)"
        return report
    gaps = host_health.tick_cadence(db_path)
    report["ticks_recorded"] = len(gaps) + 1
    report["max_gap_minutes"] = round(max(gaps) / 60, 1) if gaps else None
    report["gaps_over_window"] = sum(
        1 for g in gaps if g > host_health.LLAMA_RESTART_WINDOW.total_seconds()
    )
    report["covered_by_window"] = bool(gaps) and report["gaps_over_window"] == 0
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--workdir", default=None, help="scratch dir for the smoke tasks")
    parser.add_argument("--bin", action="append", default=[], metavar="PROVIDER=PATH")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--skip-workers", action="store_true",
                        help="skip the CLI smoke checks (e.g. when no CLI login is available)")
    parser.add_argument("--out", default=None, help="also write the JSON report to this path")
    args = parser.parse_args(argv)

    now = datetime.now(timezone.utc)
    bins = dict(item.split("=", 1) for item in args.bin if "=" in item)
    report = {
        "issue": 994,
        "recorded_at": now.isoformat(),
        "host": os.uname().nodename,
        "user": os.environ.get("USER") or os.environ.get("LOGNAME"),
    }
    if not args.skip_workers:
        workdir = args.workdir or str(Path(os.environ.get("TMPDIR", "/tmp")) / "nexus-994-smoke")
        Path(workdir).mkdir(parents=True, exist_ok=True)
        report["worker_smoke"] = worker_smoke_report(args.repo_root, workdir, bins, args.timeout)
    report["llama_journal"] = journal_report(now)
    report["llama_tune_state"] = tune_state_report()
    report["tick_cadence"] = cadence_report(os.environ.get(PROD_DB_SNAPSHOT_ENV), now)

    report["ok"] = (
        report.get("worker_smoke", {"ok": True})["ok"]
        and report["llama_journal"]["journal_readable"]
        and report["llama_journal"]["recent_llama_restarts"] is not None
        and report["llama_tune_state"]["exists"]
        and report["tick_cadence"].get("covered_by_window", False)
    )
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
