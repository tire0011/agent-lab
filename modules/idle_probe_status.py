"""Read-only progress for both idle probes (#1394)."""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from modules.function_fill_probe_scheduler import (
    CASES as FF_CASES, SETTING_KEY as FF_KEY, SETTING_KEY_R2 as FF_KEY_R2, TABLE_R2 as FF_TABLE_R2,
)
from modules.prereview_probe_scheduler import MODELS, SETTING_KEY as PR_KEY


def _missing_table(exc):
    """True when the DB is valid but empty (no such table yet); other errors mean unreadable."""
    return isinstance(exc, sqlite3.OperationalError) and "no such table" in str(exc)


def _setting_raw(conn, key):
    try:
        row = conn.execute("SELECT value FROM service_settings WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row else None
    except sqlite3.Error as exc:
        if _missing_table(exc):
            return None
        raise


def _prereview(conn):
    try:
        raw = _setting_raw(conn, PR_KEY)
    except sqlite3.Error:
        return {"state": "unreadable"}
    if raw is None:
        return {"state": "not_started"}
    try:
        record = json.loads(raw)
        models = record.get("models", {})
        cases = record.get("case_ids", record.get("cases", []))
        if not isinstance(cases, list) or any(
            not isinstance(record.get(k, ""), (str, type(None))) for k in ("finished_at", "summary_markdown")
        ):
            raise ValueError
        entries = {}
        for model in MODELS:
            data = models.get(model, {})
            status, errors = data.get("status", ""), data.get("errors", 0)
            if not isinstance(status, str) or type(errors) is not int or errors < 0:
                raise ValueError
            entries[model] = {"status": status, "errors": errors}
    except (ValueError, AttributeError, RecursionError):
        return {"state": "unreadable"}
    statuses = [e["status"] for e in entries.values()]
    # A stored record means the probe started (the scheduler writes it only after
    # loading cases), so without model statuses it is in progress, not not_started (#1397).
    state = ("finished" if all(s == "done" or s.startswith("provider_unavailable") for s in statuses)
             else "partial")
    return {"state": state, "finished_at": record.get("finished_at"),
            "cases": len(cases), "models": entries,
            "summary_markdown": record.get("summary_markdown")}


def _function_fill(conn, table="local_function_fills", setting_key=FF_KEY):
    try:
        summary = _setting_raw(conn, setting_key)
    except sqlite3.Error:
        return {"state": "unreadable"}
    try:
        rows = conn.execute(f'SELECT module, function, "commit", outcome FROM {table} ORDER BY id').fetchall()
    except sqlite3.Error as exc:
        if not _missing_table(exc):
            return {"state": "unreadable"}
        rows = []
    keys = {(c["module"], c["function"], c["commit"]) for c in FF_CASES}
    seen = {(r[0], r[1], r[2]): r[3] for r in rows if (r[0], r[1], r[2]) in keys}
    total, finished = len(keys), len(seen)
    state = ("not_started" if finished == 0 and summary is None
             else "finished" if finished >= total else "partial")
    return {"state": state, "finished_cases": finished, "total_cases": total,
            "outcomes": dict(Counter(seen.values())), "summary_markdown": summary}


def idle_probe_status(db_path):
    path = Path(db_path)
    if not path.exists():
        return {"prereview": {"state": "not_started"}, "function_fill": {"state": "not_started"},
                "function_fill_r2": {"state": "not_started"}}
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            return {"prereview": _prereview(conn), "function_fill": _function_fill(conn),
                    "function_fill_r2": _function_fill(conn, FF_TABLE_R2, FF_KEY_R2)}
    except sqlite3.Error:
        return {"prereview": {"state": "unreadable"}, "function_fill": {"state": "unreadable"},
                "function_fill_r2": {"state": "unreadable"}}
