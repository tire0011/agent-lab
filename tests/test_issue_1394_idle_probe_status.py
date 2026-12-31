"""#1394: idle probe status tests; temporary SQLite file, no network, no model."""

import json
import sqlite3

from modules import function_fill_probe_scheduler as ff_sched
from modules import prereview_probe_scheduler as pr_sched
from modules.idle_probe_status import idle_probe_status
from modules.nexus_mcp_tools import READ_ONLY_TOOLS, WRITE_TOOLS


def _set(db, key, value):
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE IF NOT EXISTS service_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)")
        c.execute("INSERT OR REPLACE INTO service_settings (key, value, updated_at) VALUES (?, ?, 'now')", (key, value))


def _fill(db, case, outcome="pass"):
    with sqlite3.connect(db) as c:
        c.execute('CREATE TABLE IF NOT EXISTS local_function_fills (id INTEGER PRIMARY KEY AUTOINCREMENT, module TEXT NOT NULL, function TEXT NOT NULL, "commit" TEXT NOT NULL, outcome TEXT NOT NULL, prompt_tokens INTEGER NOT NULL, answer_tokens INTEGER NOT NULL, seconds REAL NOT NULL, repair_round INTEGER NOT NULL, created_at TEXT NOT NULL)')
        c.execute('INSERT INTO local_function_fills (module, function, "commit", outcome, prompt_tokens, answer_tokens, seconds, repair_round, created_at) VALUES (?,?,?,?,?,?,?,?,?)',
                  (case["module"], case["function"], case["commit"], outcome, 100, 20, 1.5, 0, "now"))


def test_empty_database_both_not_started(tmp_path):
    db = str(tmp_path / "agent.db")
    with sqlite3.connect(db):
        pass
    r = idle_probe_status(db)
    assert r["prereview"]["state"] == "not_started"
    assert r["function_fill"]["state"] == "not_started"


def test_prereview_partial_with_error_counts(tmp_path):
    db = str(tmp_path / "agent.db")
    _set(db, pr_sched.SETTING_KEY, json.dumps({
        "case_ids": ["e1", "e2"],
        "models": {"codestral": {"status": "done", "errors": 0},
                   "mistral-small": {"status": "partial", "errors": 2}},
        "finished_at": "2026-01-01T00:00:00+00:00", "summary_markdown": "## Summary\n"}))
    pr = idle_probe_status(db)["prereview"]
    assert pr["state"] == "partial" and pr["cases"] == 2
    assert pr["models"]["codestral"] == {"status": "done", "errors": 0}
    assert pr["models"]["mistral-small"] == {"status": "partial", "errors": 2}
    assert pr["finished_at"] == "2026-01-01T00:00:00+00:00"
    assert pr["summary_markdown"] == "## Summary\n"


def test_prereview_finished_when_all_done_or_provider_unavailable(tmp_path):
    db = str(tmp_path / "agent.db")
    _set(db, pr_sched.SETTING_KEY, json.dumps({
        "case_ids": ["e1"],
        "models": {"codestral": {"status": "done", "errors": 0},
                   "mistral-small": {"status": "provider_unavailable: no key", "errors": 0},
                   "gemini-3.5-flash-lite": {"status": "done", "errors": 1}}}))
    assert idle_probe_status(db)["prereview"]["state"] == "finished"


def test_function_fill_duplicate_rows_count_once(tmp_path):
    db = str(tmp_path / "agent.db")
    case = ff_sched.CASES[0]
    _fill(db, case)
    _fill(db, case)
    ff = idle_probe_status(db)["function_fill"]
    assert ff["finished_cases"] == 1 and ff["total_cases"] == len(ff_sched.CASES)
    assert ff["outcomes"] == {"pass": 1} and ff["state"] == "partial"


def test_broken_json_gives_unreadable(tmp_path):
    db = str(tmp_path / "agent.db")
    _set(db, pr_sched.SETTING_KEY, "{broken json")
    r = idle_probe_status(db)
    assert r["prereview"]["state"] == "unreadable"
    assert r["function_fill"]["state"] == "not_started"


def test_no_reason_or_answer_text_in_output(tmp_path):
    db = str(tmp_path / "agent.db")
    _set(db, pr_sched.SETTING_KEY, json.dumps({
        "case_ids": ["e1"],
        "cases": [{"experiment_id": "e1", "reason": "SECRET_REASON_XYZ", "title": "T"}],
        "models": {"codestral": {"status": "done", "errors": 0, "answer": "SECRET_ANSWER_XYZ"}},
        "summary_markdown": "public summary"}))
    out = json.dumps(idle_probe_status(db))
    assert "SECRET_REASON_XYZ" not in out and "SECRET_ANSWER_XYZ" not in out


def test_tool_classification():
    assert "idle_probes_status" in READ_ONLY_TOOLS
    assert "idle_probes_status" not in WRITE_TOOLS
