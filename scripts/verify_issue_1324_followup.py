#!/usr/bin/env python3
"""Post-merge measurement for #1324 (review follow-up for #1305).

Measures, over a half-open UTC window:

- bare timing-check errors: needs_review experiments whose error is the bare
  "timing check failed closed: error" without a reason code. #1305 replaced
  these with reason-coded errors, so the count should be zero post-merge.
- paid retries saved: host faults that #1305 excludes from paid retry. Each
  is one paid retry not made:
  * host_faults: needs_review experiments with a host-fault error;
  * preflight_host_fault_blocks: activity-log (nexus_initiative_log)
    preflight_blocked entries whose detail.error is a host fault - #1305
    blocks preflight on host faults, so no paid coding start ran.

Reuses count_timing_errors from scripts/timing_error_report.py (#1327).
Read-only: opens the NEXUS_PROD_DB_SNAPSHOT copy with mode=ro; the live
database is never opened. Exit 0 = measured, 2 = usage error, 1 = DB error.
"""
import argparse, json, os, sqlite3, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.timing_check import host_fault  # noqa: E402
from scripts.timing_error_report import _utc, count_timing_errors  # noqa: E402


def count_host_fault_preflight_blocks(preflight_rows):
    """Activity-log preflight_blocked entries whose detail.error is a host
    fault (#1305): the paid start was blocked before any coding work ran."""
    count = 0
    for row in preflight_rows:
        try:
            detail = json.loads(str(row.get("detail") or ""))
        except ValueError:
            continue
        if not isinstance(detail, dict):
            continue
        error = str(detail.get("error") or "")
        if error.startswith("error:") and host_fault(error):
            count += 1
    return count


def measure(db_path, since, until):
    """Read-only measurement over the half-open UTC window [since, until)."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {db_path}")
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        experiments = conn.execute(
            "SELECT e.id, e.status, e.error, e.created_at, l.issue_number FROM experiments e"
            " LEFT JOIN github_experiment_links l ON l.experiment_id = e.id"
            " WHERE julianday(e.created_at) >= julianday(?) AND julianday(e.created_at) < julianday(?)",
            (since, until)).fetchall()
        preflight = conn.execute(
            "SELECT source_ref, detail FROM nexus_initiative_log WHERE decision='preflight_blocked'"
            " AND julianday(created_at) >= julianday(?) AND julianday(created_at) < julianday(?)",
            (since, until)).fetchall()
    finally:
        conn.close()
    rows = [{"id": str(r[0]), "issue": r[4], "status": str(r[1] or ""), "error": str(r[2] or ""),
             "created_at": str(r[3] or "")} for r in experiments]
    pf_rows = [{"source_ref": str(r[0] or ""), "detail": str(r[1] or "")} for r in preflight]
    report = count_timing_errors(rows, pf_rows)
    hf_blocks = count_host_fault_preflight_blocks(pf_rows)
    report["paid_retries_saved"] = {
        "host_faults": report["host_faults"]["count"],
        "preflight_host_fault_blocks": hf_blocks,
        "total": report["host_faults"]["count"] + hf_blocks,
    }
    return report


def main(argv=None):
    p = argparse.ArgumentParser(prog="verify_issue_1324_followup.py")
    p.add_argument("--db", default=os.environ.get("NEXUS_PROD_DB_SNAPSHOT"))
    p.add_argument("--since", required=True, help="UTC window start (inclusive)")
    p.add_argument("--until", required=True, help="UTC window end (exclusive)")
    p.add_argument("--json", action="store_true", help="JSON instead of Markdown")
    args = p.parse_args(argv)
    if not args.db:
        print("error: no database: pass --db or set NEXUS_PROD_DB_SNAPSHOT", file=sys.stderr)
        return 2
    bounds = []
    for bound in (args.since, args.until):
        dt = _utc(bound)
        if dt is None:
            print(f"error: not a UTC ISO timestamp: {bound}", file=sys.stderr)
            return 2
        bounds.append(dt.isoformat())
    try:
        report = measure(args.db, *bounds)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except sqlite3.Error as exc:
        print(f"error: cannot read database {args.db}: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    saved = report["paid_retries_saved"]
    out = [
        f"window: {args.since} .. {args.until} (UTC, half-open)", "",
        "| metric | count |", "| --- | --- |",
        f"| bare_error | {report['bare_error']} |",
        f"| paid_retries_saved.total | {saved['total']} |",
        f"| paid_retries_saved.host_faults | {saved['host_faults']} |",
        f"| paid_retries_saved.preflight_host_fault_blocks | {saved['preflight_host_fault_blocks']} |",
        "",
        "note: paid_retries_saved counts host faults #1305 excludes from paid",
        "retry: needs_review host faults plus activity-log preflight blocks",
        "whose detail.error is a host fault (no paid coding start ran).",
    ]
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
