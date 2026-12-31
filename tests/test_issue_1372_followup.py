"""#1372 (review follow-up for #1368): the Measure-step script.

Temp SQLite only, no network, no model call: each test checks the window
count, the undraftable replay (the exact tick call) and the 10-case fill count.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "verify_issue_1372_followup", ROOT / "scripts" / "verify_issue_1372_followup.py")
verify = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verify)

from modules.function_fill_probe_scheduler import CASES  # noqa: E402
from modules.local_function_probe import SCHEMA as FILLS_SCHEMA  # noqa: E402
from modules.run_store import init_db  # noqa: E402

SINCE, UNTIL = "2026-12-30T14:00:16+00:00", "2027-01-02T14:00:16+00:00"
_DRAFTABLE = {"number": 101, "title": "Fix the log tail", "body": "Change modules/log.py."}


class Store:
    """A temp run_store with helpers to insert drafts and function fills."""

    def __init__(self, case: unittest.TestCase, *, drafts=True, fills=True):
        tmp = tempfile.TemporaryDirectory(prefix="nexus-1372-")
        case.addCleanup(tmp.cleanup)
        self.db_path = str(Path(tmp.name) / "agent.db")
        self.conn = init_db(self.db_path) if drafts else sqlite3.connect(self.db_path)
        case.addCleanup(self.conn.close)
        if fills:
            self.conn.execute(FILLS_SCHEMA)
        if not drafts:
            self.conn.execute("DROP TABLE IF EXISTS local_drafts")
        self.conn.commit()

    def add_draft(self, issue: int, created_at: str, outcome: str = "applied_tests_pass"):
        self.conn.execute(
            "INSERT INTO local_drafts (issue, main_sha, outcome, created_at) VALUES (?, ?, ?, ?)",
            (issue, f"sha-{issue}", outcome, created_at))
        self.conn.commit()

    def add_fill(self, case: dict, outcome: str = "pass"):
        self.conn.execute(
            'INSERT INTO local_function_fills (module, function, "commit", outcome,'
            " prompt_tokens, answer_tokens, seconds, repair_round, created_at)"
            " VALUES (?, ?, ?, ?, 1, 1, 1.0, 0, '2026-12-31T00:00:00+00:00')",
            (case["module"], case["function"], case["commit"], outcome))
        self.conn.commit()


class MeasureTests(unittest.TestCase):
    def _report(self, store, issues=None, since=SINCE, until=UNTIL):
        return verify.measure(store.conn, since, until, issues)

    def test_window_counts_only_drafts_after_the_merge(self):
        store = Store(self)
        store.add_draft(100, "2026-12-29T00:00:00+00:00")   # before the merge: out
        store.add_draft(101, SINCE)                        # at the start bound: in
        store.add_draft(102, "2026-12-31T09:00:00+00:00", "no_diff")
        store.add_draft(103, UNTIL)                        # at the end bound: out
        report = self._report(store, issues=[])
        self.assertEqual((report["drafts_started"], report["draft_outcomes"]),
                         (2, {"applied_tests_pass": 1, "no_diff": 1}))

    def test_missing_tables_count_as_empty(self):
        report = self._report(Store(self, drafts=False, fills=False), issues=[])
        self.assertEqual((report["drafts_started"], report["function_fill_with_result"],
                          report["function_fill_total"]), (0, 0, len(CASES)))

    def test_undraftable_counts_only_issues_the_filter_names(self):
        store = Store(self)
        store.add_draft(101, SINCE)
        store.add_draft(102, SINCE)
        issues = [_DRAFTABLE, {"number": 102, "title": "Try the new model",
                               "body": "Not before 2027-06-01 anything else."}]
        report = self._report(store, issues=issues)
        self.assertEqual(report["undraftable_drafts"], 1)
        self.assertEqual(report["undraftable_by_reason"], {"not_before": 1})

    def test_no_issues_export_is_unknown_not_zero(self):
        store = Store(self)
        store.add_draft(101, SINCE)
        report = self._report(store, issues=None)
        self.assertIsNone(report["undraftable_drafts"])
        self.assertFalse(report["undraftable_checked"])

    def test_function_fill_counts_only_the_ten_cases(self):
        store = Store(self)
        for case in CASES[:2]:
            store.add_fill(case)
        store.conn.execute(
            'INSERT INTO local_function_fills (module, function, "commit", outcome,'
            " prompt_tokens, answer_tokens, seconds, repair_round, created_at)"
            " VALUES ('modules/other.py', 'gone', 'deadbeef', 'pass', 1, 1, 1.0, 0, 'x')")
        report = self._report(store, issues=[])
        self.assertEqual((report["function_fill_with_result"], report["function_fill_total"]),
                         (2, len(CASES)))


class CliTests(unittest.TestCase):
    def _run(self, *argv):
        out = StringIO()
        with redirect_stdout(out):
            return verify.main([str(a) for a in argv]), out.getvalue()

    def test_missing_db_is_a_usage_error(self):
        # conftest assigns AGENT_DB_PATH suite-wide; empty is falsy, so the
        # script finds no path to fall back on (patch.dict restores them).
        with mock.patch.dict(os.environ,
                             {"NEXUS_PROD_DB_SNAPSHOT": "", "AGENT_DB_PATH": ""}):
            code, out = self._run()
        self.assertEqual((code, "error" in out), (verify.EXIT_USAGE, False))

    def test_report_on_a_real_file(self):
        store = Store(self)
        store.add_draft(101, SINCE)
        issues_path = Path(store.db_path).parent / "issues.json"
        issues_path.write_text(json.dumps([_DRAFTABLE]), encoding="utf-8")
        code, out = self._run("--db", store.db_path, "--issues-json", issues_path)
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["drafts_started"], 1)
        self.assertEqual(report["undraftable_drafts"], 0)
        self.assertTrue(report["undraftable_checked"])

    def test_bad_issues_export_is_a_usage_error(self):
        store = Store(self)
        bad = Path(store.db_path).parent / "bad.json"
        bad.write_text("{", encoding="utf-8")
        self.assertEqual(self._run("--db", store.db_path, "--issues-json", bad)[0],
                         verify.EXIT_USAGE)


if __name__ == "__main__":
    unittest.main()
