import json
import sqlite3

import pytest

from modules import function_fill_probe_scheduler as ff_sched
from modules import prereview_probe_scheduler as pr_sched
from modules.idle_probe_status import idle_probe_status
from modules.nexus_mcp_tools import READ_ONLY_TOOLS, WRITE_TOOLS


@pytest.fixture
def db(tmp_path):
    return tmp_path / "agent.db"


def _set(db, key, value):
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE IF NOT EXISTS service_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)")
        c.execute("INSERT OR REPLACE INTO service_settings (key, value, updated_at) VALUES (?, ?, 'now')", (key, value))


def _fill(db, case, outcome="pass"):
    with sqlite3.connect(db) as c:
        c.execute('CREATE TABLE IF NOT EXISTS local_function_fills (id INTEGER PRIMARY KEY, module, function, "commit", outcome)')
        c.execute('INSERT INTO local_function_fills VALUES (NULL, :module, :function, :commit, :outcome)',
                  dict(case, outcome=outcome))


def test_empty_database_both_not_started(db):
    db.touch()
    r = idle_probe_status(db)
    assert r["prereview"]["state"] == "not_started"
    assert r["function_fill"]["state"] == "not_started"


def test_prereview_partial_with_error_counts(db):
    _set(db, pr_sched.SETTING_KEY, json.dumps({
        "cases": [{"reason": "PRIVATE_REASON"}, {"prompt": "PRIVATE_PROMPT", "answer": "PRIVATE_ANSWER"}],
        "models": {"codestral": {"status": "done", "errors": 0},
                   "mistral-small": {"status": "partial", "errors": 2}},
        "finished_at": "2026-01-01T00:00:00+00:00", "summary_markdown": "## Summary\n"}))
    pr = idle_probe_status(db)["prereview"]
    assert "PRIVATE_" not in json.dumps(pr)
    assert pr["state"] == "partial" and pr["cases"] == 2
    assert pr["models"]["codestral"] == {"status": "done", "errors": 0}
    assert pr["models"]["mistral-small"] == {"status": "partial", "errors": 2}
    assert pr["finished_at"] == "2026-01-01T00:00:00+00:00"
    assert pr["summary_markdown"] == "## Summary\n"


def test_prereview_finished_when_all_done_or_provider_unavailable(db):
    _set(db, pr_sched.SETTING_KEY, json.dumps({
        "models": {"codestral": {"status": "done", "errors": 0},
                   "mistral-small": {"status": "provider_unavailable: no key", "errors": 0},
                   "gemini-3.5-flash-lite": {"status": "done", "errors": 1}}}))
    assert idle_probe_status(db)["prereview"]["state"] == "finished"


def test_function_fill_duplicate_rows_count_once(db, monkeypatch):
    case = ff_sched.CASES[0]
    _fill(db, case, "error")
    _fill(db, case)
    connect = sqlite3.connect

    def reversed_scan(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.execute("PRAGMA reverse_unordered_selects = ON")
        return conn

    monkeypatch.setattr(sqlite3, "connect", reversed_scan)
    ff = idle_probe_status(db)["function_fill"]
    assert ff["finished_cases"] == 1 and ff["total_cases"] == len(ff_sched.CASES)
    assert ff["outcomes"] == {"pass": 1} and ff["state"] == "partial"


@pytest.mark.parametrize("raw", ["{broken json", '{"models":[]}', '{"models":{"codestral":null}}',
                                 '{"models":{"codestral":{"errors":"bad"}}}'])
def test_bad_prereview_preserves_fill(db, raw):
    _fill(db, ff_sched.CASES[0])
    _set(db, pr_sched.SETTING_KEY, raw)
    r = idle_probe_status(db)
    assert r["prereview"] == {"state": "unreadable"}
    assert r["function_fill"]["outcomes"] == {"pass": 1}


def test_crash_before_summary_and_repeated_reads(db):
    for case in ff_sched.CASES:
        _fill(db, case)
    result = idle_probe_status(db)
    assert result["function_fill"]["state"] == "finished"
    assert result == idle_probe_status(db)
    _set(db, ff_sched.SETTING_KEY, "summary")
    assert idle_probe_status(db)["function_fill"]["summary_markdown"] == "summary"


def test_function_fill_r2_alongside_function_fill(db):
    """#1432: the second run is reported next to the first, even before its table exists."""
    db.touch()
    r = idle_probe_status(db)
    assert r["function_fill"]["state"] == "not_started"
    assert r["function_fill_r2"]["state"] == "not_started"
    for case in ff_sched.CASES:
        _fill(db, case)
    r = idle_probe_status(db)
    assert r["function_fill"]["state"] == "finished"
    assert r["function_fill_r2"]["state"] == "not_started"  # r2 table does not exist yet
    _set(db, ff_sched.SETTING_KEY_R2, "r2 summary")
    assert idle_probe_status(db)["function_fill_r2"]["summary_markdown"] == "r2 summary"


def test_tool_classification():
    assert "idle_probes_status" in READ_ONLY_TOOLS and "idle_probes_status" not in WRITE_TOOLS
