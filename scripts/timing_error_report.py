"""Timing-check error report CLI, part 1 of #1324 (#1327).
    python scripts/timing_error_report.py --since ISO --until ISO [--db PATH] [--json]
Counts what count_timing_errors counts over the half-open UTC window in the run_store
DB (default: NEXUS_PROD_DB_SNAPSHOT, read-only mode=ro); Markdown or JSON (--json).
Missing DB or table: non-zero exit, never zeros.
"""
import argparse
import json
import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.timing_check import error_kind, host_fault  # noqa: E402

CLOSED = "timing check failed closed: "

def _parse(error: str) -> tuple[str, str | None] | None:
    """(result, recorded main_sha) of a failed-closed error, marker line removed."""
    if not error.startswith(CLOSED):
        return None
    head, sep, tail = error.rpartition("\nmain_sha=")
    tail = tail.strip()
    if sep and tail and "\n" not in tail and tail.isalnum():
        return head[len(CLOSED):], tail
    return error[len(CLOSED):], None

def count_timing_errors(experiment_rows, preflight_rows) -> dict:
    """Count timing-check errors and preflight blocks (pure; #1327).

    Rows are mappings (experiments: id, issue, status, error, created_at;
    preflight: source_ref, detail JSON). Returns bare_error (error
    exactly CLOSED + "error", trailing main_sha=... marker ignored), by_kind
    (per #1305 reason code via error_kind), host_faults (via host_fault),
    repeated_on_same_main (host-fault runs followed by a later experiment of
    the same issue with the same recorded main_sha marker - paid retries not
    saved), unknown_main (missing or "unknown" marker) - each listing issue
    numbers, one per run - and preflight_blocks (one group per signature, with
    issue numbers, distinct main commits and the first failing test id).
    """
    bare, by_kind, faults, recorded = 0, {}, [], []
    for row in experiment_rows:
        parsed = _parse(str(row.get("error") or ""))
        when = str(row.get("created_at") or "")
        if parsed and parsed[1] and parsed[1] != "unknown" \
                and row.get("issue") is not None:
            recorded.append((row["issue"], parsed[1], when, str(row.get("id"))))
        if row.get("status") != "needs_review" or not parsed:
            continue
        result, sha = parsed
        if result == "error":
            bare += 1
        kind = error_kind(result)
        if kind:
            by_kind[kind] = by_kind.get(kind, 0) + 1
        if host_fault(result):
            faults.append((row.get("issue"), sha, when, str(row.get("id"))))
    repeated, unknown = [], []
    for issue, sha, when, eid in faults:
        if not sha or sha == "unknown":
            unknown.append(issue)
        elif any(o[0] == issue and o[1] == sha and (o[2], o[3]) > (when, eid)
                 for o in recorded):
            repeated.append(issue)
    groups = {}
    for row in preflight_rows:
        try:
            detail = json.loads(str(row.get("detail") or ""))
            if not isinstance(detail, dict):
                detail = {}
        except ValueError:
            detail = {}
        sig = str(detail.get("signature") or "")
        group = groups.setdefault(sig, {"n": 0, "issues": set(), "mains": set(),
                                       "test": None})
        group["n"] += 1
        ref = str(row.get("source_ref") or "")
        if ref.isdigit():
            group["issues"].add(int(ref))
        if detail.get("main_sha"):
            group["mains"].add(str(detail["main_sha"]))
        ids = detail.get("ids") or []
        if group["test"] is None and ids:
            group["test"] = str(ids[0])

    def section(runs) -> dict:
        return {"count": len(runs), "issues": sorted(i for i in runs if i is not None)}

    return {"bare_error": bare, "by_kind": dict(sorted(by_kind.items())),
            "host_faults": section([f[0] for f in faults]),
            "repeated_on_same_main": section(repeated), "unknown_main": section(unknown),
            "preflight_blocks": [{"signature": s, "count": g["n"],
                                  "issues": sorted(g["issues"]),
                                  "mains": len(g["mains"]), "first_test": g["test"]}
                                 for s, g in sorted(groups.items())]}

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="timing_error_report.py",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--db", default=os.environ.get("NEXUS_PROD_DB_SNAPSHOT"))
    parser.add_argument("--since", required=True, help="UTC window start (inclusive)")
    parser.add_argument("--until", required=True, help="UTC window end (exclusive)")
    parser.add_argument("--json", action="store_true", help="JSON instead of Markdown")
    args = parser.parse_args(argv)
    if not args.db:
        print("error: no database: pass --db or set NEXUS_PROD_DB_SNAPSHOT",
              file=sys.stderr)
        return 2
    for bound in (args.since, args.until):
        try:
            datetime.fromisoformat(bound.strip().replace("Z", "+00:00"))
        except ValueError:
            print(f"error: not an ISO timestamp: {bound}", file=sys.stderr)
            return 2
    path = Path(args.db)
    if not path.is_file():
        print(f"error: database not found: {args.db}", file=sys.stderr)
        return 2
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            experiments = conn.execute(
                "SELECT e.id, e.status, e.error, e.created_at, l.issue_number"
                " FROM experiments e"
                " LEFT JOIN github_experiment_links l ON l.experiment_id = e.id"
                " WHERE julianday(e.created_at) >= julianday(?)"
                " AND julianday(e.created_at) < julianday(?)",
                (args.since, args.until)).fetchall()
            preflight = conn.execute(
                "SELECT source_ref, detail FROM nexus_initiative_log"
                " WHERE decision='preflight_blocked'"
                " AND julianday(created_at) >= julianday(?)"
                " AND julianday(created_at) < julianday(?)",
                (args.since, args.until)).fetchall()
    except sqlite3.Error as exc:
        print(f"error: cannot read database {args.db}: {exc}", file=sys.stderr)
        return 1
    rows = [{"id": str(r[0]), "issue": r[4], "status": str(r[1] or ""),
             "error": str(r[2] or ""), "created_at": str(r[3] or "")}
            for r in experiments]
    report = count_timing_errors(rows, [
        {"source_ref": str(r[0] or ""), "detail": str(r[1] or "")}
        for r in preflight])
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    rows = [("bare_error", report["bare_error"], "-")]
    rows += [(f"reason: {c}", n, "-") for c, n in report["by_kind"].items()]
    rows += [(k, report[k]["count"], ", ".join(f"#{n}" for n in report[k]["issues"]) or "-")
             for k in ("host_faults", "repeated_on_same_main", "unknown_main")]
    lines = [f"window: {args.since} .. {args.until} (UTC, half-open)", "",
             "| metric | count | issues |", "| --- | --- | --- |"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    lines += ["", "| signature | blocks | issues | mains | first test |",
              "| --- | --- | --- | --- | --- |"]
    for b in report["preflight_blocks"]:
        issues = ", ".join(f"#{n}" for n in b["issues"]) or "-"
        lines.append(f"| {b['signature']} | {b['count']} | {issues} "
                     f"| {b['mains']} | {b['first_test'] or '-'} |")
    print("\n".join(lines))
    return 0

if __name__ == "__main__":
    sys.exit(main())
