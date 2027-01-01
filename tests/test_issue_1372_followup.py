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
from contextlib import redirect_stderr, redirect_stdout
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
# A closed issue with a date: makes an export a full (open + closed) history,
# so the open set at each draft's start can be reconstructed.
_CLOSED_OLD = {"number": 999, "title": "Ancient history", "state": "closed",
               "closed_at": "2026-01-01T00:00:00+00:00"}
# Same fills table without the UNIQUE constraint: a store where the runner
# ran twice can hold duplicate rows for one case identity.
NO_UNIQUE_SCHEMA = FILLS_SCHEMA.replace(', UNIQUE (module, function, "commit")', "")


class Store:
    def __init__(self, case: unittest.TestCase, *, drafts=True, fills=True,
                 fills_schema=FILLS_SCHEMA):
        tmp = tempfile.TemporaryDirectory(prefix="nexus-1372-")
        case.addCleanup(tmp.cleanup)
        self.db_path = str(Path(tmp.name) / "agent.db")
        self.conn = init_db(self.db_path) if drafts else sqlite3.connect(self.db_path)
        case.addCleanup(self.conn.close)
        if fills:
            self.conn.execute(fills_schema)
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
        issues = [_DRAFTABLE, _CLOSED_OLD, {"number": 102, "title": "Try the new model",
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

    def test_drafts_missing_from_the_export_make_the_count_unknown(self):
        store = Store(self)
        store.add_draft(101, SINCE)
        store.add_draft(102, SINCE)
        report = self._report(store, issues=[_DRAFTABLE, _CLOSED_OLD])  # 102 absent
        self.assertIsNone(report["undraftable_drafts"])
        self.assertFalse(report["undraftable_checked"])
        self.assertEqual(report["undraftable_missing"], [102])
        empty = self._report(store, issues=[])  # an empty export checks nothing
        self.assertIsNone(empty["undraftable_drafts"])
        self.assertFalse(empty["undraftable_checked"])
        self.assertEqual(empty["undraftable_missing"], [101, 102])

    def test_not_before_is_judged_at_the_drafts_own_date(self):
        store = Store(self)
        store.add_draft(101, "2026-12-31T09:00:00+00:00")
        issues = [_CLOSED_OLD,
                  {"number": 101, "title": "Fix the log tail", "state": "open",
                   # future at the draft's start, past at measurement time
                   "body": "Not before 2027-01-01 anything else."}]
        report = self._report(store, issues=issues)
        self.assertEqual(report["undraftable_by_reason"], {"not_before": 1})
        self.assertEqual(report["undraftable_drafts"], 1)
        self.assertTrue(report["undraftable_checked"])

    def test_waits_for_uses_the_open_set_at_the_drafts_start(self):
        store = Store(self)
        store.add_draft(101, "2026-12-31T09:00:00+00:00")
        issues = [{"number": 101, "title": "Fix the log tail", "state": "open",
                   "body": "Do it only after #205.\nDetails."},
                  # closed since, but still open when the draft started
                  {"number": 205, "title": "Dependency", "state": "closed",
                   "closed_at": "2027-01-05T00:00:00+00:00"}]
        report = self._report(store, issues=issues)
        self.assertEqual(report["undraftable_by_reason"], {"waits_for": 1})
        self.assertEqual(report["undraftable_drafts"], 1)
        self.assertEqual(report["undraftable_unreliable"], [])
        self.assertTrue(report["undraftable_checked"])

    def test_a_dependency_the_export_cannot_date_is_flagged_unreliable(self):
        store = Store(self)
        store.add_draft(101, "2026-12-31T09:00:00+00:00")
        draft_issue = {"number": 101, "title": "Fix the log tail", "state": "open",
                       "body": "Do it only after #205.\nDetails."}
        # 205 has closed since and is absent from this current snapshot
        report = self._report(store, issues=[draft_issue])
        self.assertIsNone(report["undraftable_drafts"])
        self.assertFalse(report["undraftable_checked"])
        self.assertEqual(report["undraftable_unreliable"], ["split_parent", "waits_for"])
        # closed but undated: the export cannot say whether it was open at the start
        undated = self._report(store, issues=[draft_issue,
                                              {"number": 205, "title": "Dependency",
                                               "state": "closed"}])
        self.assertEqual(undated["undraftable_unreliable"], ["split_parent", "waits_for"])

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

    def test_function_fill_counts_distinct_cases_not_rows(self):
        store = Store(self, fills_schema=NO_UNIQUE_SCHEMA)
        store.add_fill(CASES[0])
        store.add_fill(CASES[0])  # the runner ran twice: one case, not two results
        store.add_fill(CASES[1], "fail")
        report = self._report(store, issues=[])
        self.assertEqual(report["function_fill_with_result"], 2)
        self.assertEqual(report["function_fill_outcomes"], {"pass": 1, "fail": 1})

    def test_function_fill_unsuccessful_outcomes_are_retained_separately(self):
        store = Store(self, fills_schema=NO_UNIQUE_SCHEMA)
        store.add_fill(CASES[0], "error")       # no measurement stored
        store.add_fill(CASES[1], "invalid_case")  # no measurement stored
        store.add_fill(CASES[2], "error")
        store.add_fill(CASES[2], "pass")        # retried and succeeded
        report = self._report(store, issues=[])
        self.assertEqual(report["function_fill_with_result"], 1)
        self.assertEqual(report["function_fill_outcomes"], {"pass": 1})
        self.assertEqual(report["function_fill_unsuccessful"], {"error": 2, "invalid_case": 1})

    def test_interrupted_drafts_and_half_finished_fills(self):
        store = Store(self)
        store.add_draft(101, SINCE, "running")       # interrupted mid-run
        store.add_draft(102, SINCE, "interrupted")   # the owner process died
        for case in CASES[:2]:
            store.add_fill(case)                     # finished cases
        store.add_fill(CASES[2], "error")            # failed case, no measurement
        report = self._report(store, issues=[_DRAFTABLE, _CLOSED_OLD,
                                             {"number": 102, "title": "t", "body": "b"}])
        self.assertEqual((report["drafts_started"], report["draft_outcomes"]),
                         (2, {"running": 1, "interrupted": 1}))
        self.assertEqual((report["function_fill_with_result"], report["function_fill_total"]),
                         (2, len(CASES)))
        self.assertEqual(report["function_fill_unsuccessful"], {"error": 1})

    def test_malformed_rows_are_tracked_not_crashes(self):
        store = Store(self)
        # inside the string window but not a parseable timestamp
        store.add_draft(101, "2026-13-45T99:00:00+00:00")
        report = self._report(store, issues=[{"number": "abc"}, "junk",
                                             _DRAFTABLE, _CLOSED_OLD])
        self.assertEqual(report["drafts_started"], 1)
        self.assertIsNone(report["undraftable_drafts"])
        self.assertFalse(report["undraftable_checked"])
        self.assertEqual(report["undraftable_missing"], [101])


class CliTests(unittest.TestCase):
    def _run(self, *argv):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            return verify.main([str(a) for a in argv]), out.getvalue(), err.getvalue()

    def test_no_db_path_is_a_usage_error(self):
        # conftest assigns AGENT_DB_PATH suite-wide; empty is falsy, so the
        # script finds no path to fall back on (patch.dict restores them).
        with mock.patch.dict(os.environ,
                             {"NEXUS_PROD_DB_SNAPSHOT": "", "AGENT_DB_PATH": ""}):
            code, out, err = self._run()
        self.assertEqual((code, out), (verify.EXIT_USAGE, ""))
        self.assertIn("error", err)

    def test_missing_db_file_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = self._run("--db", Path(tmp) / "nope.db")
        self.assertEqual((code, out), (verify.EXIT_ERROR, ""))
        self.assertIn("error", err)

    def test_corrupt_db_file_is_an_error(self):
        store = Store(self)
        bad = Path(store.db_path).parent / "corrupt.db"
        bad.write_bytes(b"this is not a sqlite database")
        code, out, err = self._run("--db", bad)
        self.assertEqual((code, out), (verify.EXIT_ERROR, ""))
        self.assertIn("error", err)

    def test_report_on_a_real_file(self):
        store = Store(self)
        store.add_draft(101, SINCE)
        issues_path = Path(store.db_path).parent / "issues.json"
        issues_path.write_text(json.dumps([_DRAFTABLE, _CLOSED_OLD]), encoding="utf-8")
        code, out, _ = self._run("--db", store.db_path, "--issues-json", issues_path)
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["drafts_started"], 1)
        self.assertEqual(report["undraftable_drafts"], 0)
        self.assertTrue(report["undraftable_checked"])

    def test_rerun_prints_the_same_report(self):
        store = Store(self)
        store.add_draft(101, SINCE)
        issues_path = Path(store.db_path).parent / "issues.json"
        issues_path.write_text(json.dumps([_DRAFTABLE, _CLOSED_OLD]), encoding="utf-8")
        argv = ("--db", store.db_path, "--issues-json", issues_path)
        code1, out1, _ = self._run(*argv)
        code2, out2, _ = self._run(*argv)
        self.assertEqual((code1, code2), (0, 0))
        self.assertEqual({k: v for k, v in json.loads(out1).items() if k != "until"},
                         {k: v for k, v in json.loads(out2).items() if k != "until"})

    def test_bad_issues_export_is_a_usage_error(self):
        store = Store(self)
        bad = Path(store.db_path).parent / "bad.json"
        bad.write_text("{", encoding="utf-8")
        self.assertEqual(self._run("--db", store.db_path, "--issues-json", bad)[0],
                         verify.EXIT_USAGE)


if __name__ == "__main__":
    unittest.main()
