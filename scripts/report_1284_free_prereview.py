#!/usr/bin/env python3
"""#1314 (#1284 part 2): the free pre-review probe report, read-only.

Re-derives the report from the part-1 record stored under
service_settings/prereview_probe_last: per-model n / recall / false_alarm_share /
median latency / errors, the #1170 verdict
(modules.prereview_replay.prereview_decision), the case ids and the Mistral 5
Nano cost per review from the stored diff sizes at the #1284 prices ($0.105
input / $0.30 output per 1M tokens). No model call, no network, no write: the
snapshot (NEXUS_PROD_DB_SNAPSHOT or --db PATH) is opened mode=ro. Exit 0 =
report, 1 = error, 2 = incomplete (no record, or a model still 'partial';
#1314 says comment the progress and stop).
"""
from __future__ import annotations
import json, os, sqlite3, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules import prereview_replay as prereview  # noqa: E402

SETTING_KEY = "prereview_probe_last"
NANO_INPUT_USD, NANO_OUTPUT_USD, NANO_OUTPUT_TOKENS = 0.105, 0.30, 1024  # #1284 prices
BYTES_PER_TOKEN = 4  # rough diff-bytes-to-token estimate for the input side
def _rows(db_path: str, sql: str, args: tuple = ()) -> list:
    # one SELECT on the snapshot (mode=ro): never created, never written
    if not Path(db_path).is_file():
        raise FileNotFoundError(f"database not found: {db_path}")
    with sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True) as conn:
        return conn.execute(sql, args).fetchall()
def load_record(db_path: str) -> dict | None:
    """The stored probe record, or None when the setting has no row."""
    row = _rows(db_path, "SELECT value FROM service_settings WHERE key = ?", (SETTING_KEY,))
    return json.loads(str(row[0][0])) if row else None
def load_diff_bytes(db_path: str, case_ids: list) -> dict[str, int]:
    """Stored diff_text byte lengths of the probe cases (0 for a missing row)."""
    ids = [str(c) for c in case_ids]
    if not ids:
        return {}
    rows = _rows(db_path, "SELECT id, length(CAST(diff_text AS BLOB)) FROM experiments "
                         f"WHERE id IN ({','.join('?' * len(ids))})", tuple(ids))
    return {str(r[0]): int(r[1] or 0) for r in rows}
def parse_summary_markdown(md_text: str) -> dict[str, dict]:
    """Parse the stored summary table back into the summarize() dict shape;
    '-' means an empty denominator (None). Lines with a wrong cell count, the
    header/separator, and rows with a non-numeric cell are skipped."""
    summary: dict[str, dict] = {}
    for line in str(md_text or "").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != len(prereview.SUMMARY_COLUMNS) + 1 or cells[0] in ("model", "---", ""):
            continue
        values = []
        for cell in cells[1:]:
            if cell == "-":
                values.append(None)
                continue
            number = float(cell)
            values.append(int(number) if number.is_integer() else number)
        summary[cells[0]] = dict(zip(prereview.SUMMARY_COLUMNS, values))
    return summary
def probe_state(record: dict) -> dict:
    """Finished flag and per-model status/errors (never private text)."""
    models = {str(m): {"status": str((s or {}).get("status") or ""),
                       "errors": int((s or {}).get("errors") or 0)}
              for m, s in (record.get("models") or {}).items()}
    return {"finished": bool(models) and all(
        s["status"] == "done" or s["status"].startswith("provider_unavailable")
        for s in models.values()), "models": models}
def nano_cost(diff_bytes: int) -> dict:
    """One Mistral 5 Nano review cost from a diff size at the #1284 prices."""
    in_tok, out_usd = diff_bytes / BYTES_PER_TOKEN, NANO_OUTPUT_TOKENS / 1e6 * NANO_OUTPUT_USD
    in_usd = in_tok / 1e6 * NANO_INPUT_USD
    return {"diff_bytes": diff_bytes, "input_tokens": in_tok, "input_usd": in_usd,
            "output_tokens": NANO_OUTPUT_TOKENS, "output_usd": out_usd, "total_usd": in_usd + out_usd}
def build_report(record: dict, diff_bytes: dict[str, int]) -> dict:
    """The full #1284 part-2 report dict from the stored record and diff sizes."""
    summary = parse_summary_markdown(record.get("summary_markdown") or "")
    state = probe_state(record)
    unavailable = {m: s["status"] for m, s in state["models"].items()
                   if s["status"].startswith("provider_unavailable") and m not in summary}
    cases, sizes = record.get("cases") or [], sorted(b for b in diff_bytes.values() if b > 0)
    return {"case_ids": [str(c) for c in record.get("case_ids") or []],
            "blocked": sum(1 for c in cases if c.get("blocked")),
            "clean": sum(1 for c in cases if not c.get("blocked")),
            "finished_at": record.get("finished_at"), "probe": state, "summary": summary,
            "decision": prereview.prereview_decision(summary, unavailable=unavailable),
            "nano_cost_per_review": {"priced_cases": len(sizes),
                                     "mean": nano_cost(round(sum(sizes) / len(sizes))) if sizes else None,
                                     "largest": nano_cost(sizes[-1]) if sizes else None}}
def render_markdown(report: dict) -> str:
    """The postable record: metrics table, #1170 verdicts, Nano cost, case ids."""
    fmt = lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    lines = ["| model | n | recall | false_alarm_share | median_latency_s | errors |",
             "| --- | --- | --- | --- | --- | --- |"]
    for model in sorted(report["summary"]):
        group = report["summary"][model]
        errors = (report["probe"]["models"].get(model) or {}).get("errors", 0)
        lines.append(f"| {model} | {fmt(group.get('n'))} | {fmt(group.get('recall'))} | "
                     f"{fmt(group.get('false_alarm_share'))} | {fmt(group.get('median_latency_s'))} | {errors} |")
    verdicts = prereview.decision_markdown(report["summary"], report["decision"]).splitlines()
    lines += ["", *verdicts[verdicts.index("") + 1:]]
    cost = report["nano_cost_per_review"]
    if cost["mean"] is not None:
        mean, largest = cost["mean"], cost["largest"]
        lines += ["", f"Mistral 5 Nano cost per review (over {cost['priced_cases']} stored diffs): "
                  f"${mean['total_usd']:.6f} at the mean diff ({mean['diff_bytes']} B, "
                  f"{mean['input_tokens']:.0f} input tok + {mean['output_tokens']} output tok), "
                  f"${largest['total_usd']:.6f} at the largest ({largest['diff_bytes']} B)."]
    lines += ["", f"cases: {len(report['case_ids'])} ({report['blocked']} blocked, {report['clean']} clean)",
              "case ids: " + " ".join(report["case_ids"])]
    return "\n".join(lines)
def main(argv=None) -> int:
    """Run the read-only report; exit 0 report, 1 error, 2 incomplete probe."""
    args = list(sys.argv[1:] if argv is None else argv)
    db = args[args.index("--db") + 1] if "--db" in args else os.environ.get("NEXUS_PROD_DB_SNAPSHOT") or ""
    try:
        if not db:
            raise FileNotFoundError("no database (set NEXUS_PROD_DB_SNAPSHOT or pass --db PATH)")
        record = load_record(db)
        diff_bytes = load_diff_bytes(db, record.get("case_ids") or []) if isinstance(record, dict) else {}
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    state = probe_state(record) if isinstance(record, dict) else None
    if not isinstance(record, dict) or not record.get("case_ids"):
        print(f"incomplete: no {SETTING_KEY!r} record yet; the probe has not started", file=sys.stderr)
        return 2
    if not state["finished"]:
        print(f"incomplete: a model of {SETTING_KEY!r} is still running (partial); "
              "comment the progress and stop (#1314)", file=sys.stderr)
        return 2
    print(render_markdown(build_report(record, diff_bytes)))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
