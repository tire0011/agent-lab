"""Timing-check error report (#1327). Usage: python scripts/timing_error_report.py
--since ISO --until ISO [--db PATH] [--json]. Half-open UTC window; default DB
NEXUS_PROD_DB_SNAPSHOT, read-only. Missing DB/table exits non-zero."""
import argparse, json, os, re, sqlite3, sys
from datetime import datetime, timedelta
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.timing_check import error_kind, host_fault  # noqa: E402
CLOSED = "timing check failed closed: "

def count_timing_errors(experiment_rows, preflight_rows):
    """Count timing-check errors. repeated_on_same_main is a lower bound: a host
    fault counts as repeated only when a later run inside the window also failed
    closed carrying the same main_sha marker; retries that succeeded, failed
    without that marker, or ran outside the window are not counted."""
    bare, by_kind, faults, recorded = 0, {}, [], []
    for row in experiment_rows:
        error = str(row.get("error") or "")
        parsed = None
        if error.startswith(CLOSED):
            head, sep, tail = error.rpartition("\nmain_sha=")
            parsed = ((head[len(CLOSED):], tail.strip()) if sep and tail.strip() and "\n" not in tail
                      else (error[len(CLOSED):], None))
        if parsed and parsed[1] and parsed[1] != "unknown" and row.get("issue") is not None:
            recorded.append((row["issue"], parsed[1], str(row.get("created_at") or ""), str(row.get("id"))))
        if row.get("status") != "needs_review" or not parsed:
            continue
        result, sha = parsed
        if result == "error": bare += 1
        kind = error_kind(result)
        if kind: by_kind[kind] = by_kind.get(kind, 0) + 1
        if host_fault(result):
            faults.append((row.get("issue"), sha, str(row.get("created_at") or ""), str(row.get("id"))))
    repeated, unknown = [], []
    for issue, sha, when, eid in faults:
        if not sha or sha == "unknown": unknown.append(issue)
        elif any(o[0] == issue and o[1] == sha and (o[2], o[3]) > (when, eid) for o in recorded):
            repeated.append(issue)
    groups = {}
    for row in preflight_rows:
        try:
            detail = json.loads(str(row.get("detail") or ""))
            if not isinstance(detail, dict): detail = {}
        except ValueError: detail = {}
        g = groups.setdefault(str(detail.get("signature") or ""), {"n": 0, "issues": set(), "mains": set(), "test": None})
        g["n"] += 1
        ref = str(row.get("source_ref") or "")
        if ref.isdigit(): g["issues"].add(int(ref))
        if detail.get("main_sha"): g["mains"].add(str(detail["main_sha"]))
        ids = detail.get("ids") or []
        if g["test"] is None and ids: g["test"] = str(ids[0])
    sec = lambda r: {"count": len(r), "issues": sorted(i for i in r if i is not None)}
    return {"bare_error": bare, "by_kind": dict(sorted(by_kind.items())),
            "host_faults": sec([f[0] for f in faults]), "repeated_on_same_main": sec(repeated),
            "unknown_main": sec(unknown), "preflight_blocks": [
                {"signature": s, "count": g["n"], "issues": sorted(g["issues"]),
                 "mains": len(g["mains"]), "first_test": g["test"]} for s, g in sorted(groups.items())]}

def _utc(value):
    v = value.strip()
    # Normalize UTC ISO-8601 variants (compact YYYYMMDDTHHMMSS, +HHMM offsets,
    # trailing Z) that fromisoformat rejects before Python 3.11 and that SQLite
    # julianday() never parses raw, so acceptance is version-independent.
    v = re.sub(r"^(\d{4})(\d{2})(\d{2})T", r"\1-\2-\3T", v)
    v = re.sub(r"T(\d{2})(\d{2})(\d{2})", r"T\1:\2:\3", v)
    v = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", v)
    v = v.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(v)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None and dt.utcoffset() == timedelta(0) else None

def main(argv=None):
    p = argparse.ArgumentParser(prog="timing_error_report.py")
    p.add_argument("--db", default=os.environ.get("NEXUS_PROD_DB_SNAPSHOT"))
    p.add_argument("--since", required=True, help="UTC window start (inclusive)")
    p.add_argument("--until", required=True, help="UTC window end (exclusive)")
    p.add_argument("--json", action="store_true", help="JSON instead of Markdown")
    args = p.parse_args(argv)
    if not args.db:
        print("error: no database: pass --db or set NEXUS_PROD_DB_SNAPSHOT", file=sys.stderr); return 2
    bounds = []
    for bound in (args.since, args.until):
        dt = _utc(bound)
        if dt is None:
            print(f"error: not a UTC ISO timestamp: {bound}", file=sys.stderr); return 2
        bounds.append(dt.isoformat())
    since, until = bounds
    path = Path(args.db)
    if not path.is_file():
        print(f"error: database not found: {args.db}", file=sys.stderr); return 2
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        experiments = conn.execute(
            "SELECT e.id, e.status, e.error, e.created_at, l.issue_number FROM experiments e"
            " LEFT JOIN github_experiment_links l ON l.experiment_id = e.id"
            " WHERE julianday(e.created_at) >= julianday(?) AND julianday(e.created_at) < julianday(?)",
            (since, until)).fetchall()
        preflight = conn.execute(
            "SELECT source_ref, detail FROM nexus_initiative_log WHERE decision='preflight_blocked'"
            " AND julianday(created_at) >= julianday(?) AND julianday(created_at) < julianday(?)",
            (since, until)).fetchall()
        conn.close()
    except sqlite3.Error as exc:
        print(f"error: cannot read database {args.db}: {exc}", file=sys.stderr); return 1
    rows = [{"id": str(r[0]), "issue": r[4], "status": str(r[1] or ""), "error": str(r[2] or ""),
             "created_at": str(r[3] or "")} for r in experiments]
    report = count_timing_errors(rows, [{"source_ref": str(r[0] or ""), "detail": str(r[1] or "")} for r in preflight])
    if args.json:
        print(json.dumps(report, indent=2)); return 0
    out = [f"window: {args.since} .. {args.until} (UTC, half-open)", "",
           "| metric | count | issues |", "| --- | --- | --- |", f"| bare_error | {report['bare_error']} | - |"]
    out += [f"| reason: {c} | {n} | - |" for c, n in report["by_kind"].items()]
    out += [f"| {k} | {report[k]['count']} | {', '.join(f'#{n}' for n in report[k]['issues']) or '-'} |"
            for k in ("host_faults", "repeated_on_same_main", "unknown_main")]
    out += ["", "| signature | blocks | issues | mains | first test |", "| --- | --- | --- | --- | --- |"]
    for b in report["preflight_blocks"]:
        out.append(f"| {b['signature']} | {b['count']} | {', '.join(f'#{n}' for n in b['issues']) or '-'}"
                   f" | {b['mains']} | {b['first_test'] or '-'} |")
    out += ["", "note: repeated_on_same_main is a lower bound; only later qualifying"
            " timing-check failures inside the window are counted."]
    print("\n".join(out)); return 0

if __name__ == "__main__":
    sys.exit(main())
