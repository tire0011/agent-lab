"""#1397: review follow-up for #1394 — started-but-statusless prereview records and
query-time SQLite errors must not be reported as not_started."""

import json
import sqlite3

import pytest

from modules import prereview_probe_scheduler as pr_sched
from modules.idle_probe_status import idle_probe_status


@pytest.fixture
def db(tmp_path):
    return tmp_path / "agent.db"


def _set(db, key, value):
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE IF NOT EXISTS service_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)")
        c.execute("INSERT OR REPLACE INTO service_settings (key, value, updated_at) VALUES (?, ?, 'now')", (key, value))


def test_prereview_record_without_model_statuses_is_partial(db):
    # maybe_start_probe stores models={} immediately after loading cases (#1397).
    _set(db, pr_sched.SETTING_KEY, json.dumps({
        "case_ids": ["e1", "e2"],
        "cases": [{"experiment_id": "e1"}, {"experiment_id": "e2"}],
        "models": {},
        "finished_at": "2026-01-01T00:00:00+00:00"}))
    pr = idle_probe_status(db)["prereview"]
    assert pr["state"] == "partial"
    assert pr["cases"] == 2
    assert all(m == {"status": "", "errors": 0} for m in pr["models"].values())


def test_non_sqlite_file_reports_unreadable(db):
    db.write_bytes(b"this is not a sqlite database at all" * 10)
    r = idle_probe_status(db)
    assert r["prereview"] == {"state": "unreadable"}
    assert r["function_fill"] == {"state": "unreadable"}


def test_empty_database_still_not_started(db):
    db.touch()
    r = idle_probe_status(db)
    assert r["prereview"]["state"] == "not_started"
    assert r["function_fill"]["state"] == "not_started"


def test_query_error_only_marks_affected_probe_unreadable(db):
    _set(db, pr_sched.SETTING_KEY, json.dumps({
        "models": {m: {"status": "done", "errors": 0} for m in pr_sched.MODELS}}))
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE local_function_fills (id INTEGER PRIMARY KEY)")
    r = idle_probe_status(db)
    assert r["prereview"]["state"] == "finished"
    assert r["function_fill"] == {"state": "unreadable"}
