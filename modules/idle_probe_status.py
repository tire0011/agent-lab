"""#1394 (#1372 part 1): read-only status of the two free idle-tick probes.

Prereview replay (#1313) stores JSON in service_settings/prereview_probe_last;
function-fill probe (#1344) stores rows in local_function_fills plus a markdown
summary under function_fill_probe_last. Only counts, states and the summary are
returned - never stored case text. Never raises; missing/broken data gives
not_started or unreadable.
"""

import json
import os
import sqlite3

from modules.function_fill_probe_scheduler import CASES as FF_CASES, SETTING_KEY as FF_KEY
from modules.prereview_probe_scheduler import MODELS, SETTING_KEY as PR_KEY


def _setting_raw(conn, key):
    try:
        row = conn.execute("SELECT value FROM service_settings WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row else None
    except sqlite3.Error:
        return None


def _prereview(conn):
    raw = _setting_raw(conn, PR_KEY)
    if raw is None:
        return {"state": "not_started"}
    try:
        record = json.loads(raw)
        if not isinstance(record, dict):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        return {"state": "unreadable"}
    models = record.get("models") or {}
    entries = {m: {"status": str((models.get(m) or {}).get("status") or ""),
                   "errors": int((models.get(m) or {}).get("errors") or 0)} for m in MODELS}
    statuses = [e["status"] for e in entries.values()]
    state = ("finished" if all(s == "done" or s.startswith("provider_unavailable") for s in statuses)
             else "partial" if any(statuses) else "not_started")
    return {"state": state, "finished_at": record.get("finished_at"),
            "cases": len(record.get("case_ids") or []), "models": entries,
            "summary_markdown": record.get("summary_markdown")}


def _function_fill(conn):
    summary = _setting_raw(conn, FF_KEY)
    try:
        rows = conn.execute('SELECT module, function, "commit", outcome FROM local_function_fills').fetchall()
    except sqlite3.Error:
        rows = []
    keys = {(c["module"], c["function"], c["commit"]) for c in FF_CASES}
    seen = {(r[0], r[1], r[2]): r[3] for r in rows if (r[0], r[1], r[2]) in keys}
    total, finished = len(keys), len(seen)
    state = ("not_started" if finished == 0 and summary is None
             else "finished" if finished >= total else "partial")
    outcomes = {}
    for o in seen.values():
        outcomes[o] = outcomes.get(o, 0) + 1
    return {"state": state, "finished_cases": finished, "total_cases": total,
            "outcomes": outcomes, "summary_markdown": summary}


def idle_probe_status(db_path):
    """Read-only status of both idle-tick probes; never raises."""
    if not os.path.exists(db_path):
        return {"prereview": {"state": "not_started"}, "function_fill": {"state": "not_started"}}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            return {"prereview": _prereview(conn), "function_fill": _function_fill(conn)}
        finally:
            conn.close()
    except Exception:
        return {"prereview": {"state": "unreadable"}, "function_fill": {"state": "unreadable"}}
