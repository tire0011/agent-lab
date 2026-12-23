"""#1184: size forecast before a paid start (feature extraction, gate decision).

Pure forecast tests use a fake history; gate tests use fresh temp fixtures.
No network, no model calls.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from modules import review_size_stats as rss
from modules.nexus_initiative import DECISION_FORECAST_SPLIT
from modules.nexus_planner import IssuePlanner
from modules.run_store import init_db
from tests.test_nexus_initiative import InitiativeFixture

GATE = rss.FORECAST_GATE_PRECISION_ENV
FIVE = "- one\n- two\n- three\n- four\n- five\n"  # heuristic: 40 + 5*60 = 340 lines


class ForecastPureTests(unittest.TestCase):
    def test_feature_extraction(self):
        body = ("Change modules/a.py and tests/test_a.py. See e.g. 1.2; update "
                "forecast_diff_lines(x), def helper_fn, run foo().\n"
                "- one\n* two\n1. three\nand also four\nTests kept to 120 lines.\n")
        f = rss.extract_size_features(body)
        self.assertEqual(f.files, ("modules/a.py", "tests/test_a.py"))
        self.assertEqual(f.functions, ("forecast_diff_lines", "helper_fn", "foo"))
        self.assertEqual((f.items, f.test_cap), (4, 120))
        self.assertEqual(rss.explicit_size_cap(body), 120)
        self.assertEqual(rss.explicit_size_cap("keep the diff under 200 lines"), 200)
        self.assertEqual(rss.explicit_size_cap("at most 300 lines"), 300)
        self.assertIsNone(rss.explicit_size_cap("the last attempt changed 450 lines"))
        self.assertIsNone(rss.extract_size_features("plain prose").test_cap)

    def test_forecast_with_fake_history(self):
        history = [{"files": ["modules/a.py"], "lines": 400},
                   {"files": ["modules/a.py", "b.py"], "lines": 500},
                   {"files": ["other.py"], "lines": 9000},  # no shared file
                   (["modules/a.py"], None)]  # unsized
        fc = rss.forecast_diff_lines("Change modules/a.py\n- one\n", history)
        self.assertEqual(fc.lines, 450)  # median of the matching 400 and 500
        self.assertIn("median", fc.basis)
        pairs = [(["modules/a.py"], 120), (["modules/a.py"], 100)]
        self.assertEqual(rss.forecast_diff_lines("Change modules/a.py", pairs).lines, 110)

    def test_forecast_heuristic_cap_and_determinism(self):
        self.assertEqual(rss.forecast_diff_lines("- one\n- two\n", []).lines, 160)
        capped = rss.forecast_diff_lines(FIVE + "Tests kept to 120 lines.", [])
        self.assertEqual(capped.lines, 160)  # the cap drops the per-item term
        body, hist = "Change modules/a.py\n- one\n", [{"files": ["modules/a.py"], "lines": 350}]
        self.assertEqual(rss.forecast_diff_lines(body, hist), rss.forecast_diff_lines(body, hist))

    def test_gate_qualification_and_reason(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(GATE, None)
            self.assertFalse(rss.forecast_gate_enabled())
            for raw, on in (("0.8", True), ("0.7", True), ("0.69", False), ("abc", False)):
                with patch.dict(os.environ, {GATE: raw}):
                    self.assertEqual(rss.forecast_gate_enabled(), on)
        self.assertEqual(rss.forecast_split_reason(450, 300), "forecast 450 lines > 300 before start")

    def test_diff_text_files_and_history_db(self):
        text = "diff --git a/m/x.py b/m/x.py\ndiff --git a/y.md b/y.md\n"
        self.assertEqual(rss.diff_text_files(text), ("m/x.py", "y.md"))
        db = str(Path(tempfile.mkdtemp()) / "a.db")
        init_db(db).close()
        conn = sqlite3.connect(db)
        conn.execute("INSERT INTO experiments (id, goal, status, created_at, ended_at, diff_text, "
                     "diff_added, diff_removed) VALUES ('e1', 'g', 'succeeded', '2026-01-01', "
                     "'2026-01-01', 'diff --git a/m/x.py b/m/x.py\\n', 30, 10)")
        conn.commit(); conn.close()
        self.assertEqual([(h["files"], h["lines"]) for h in rss.file_size_history(db)],
                         [(("m/x.py",), 40)])
        empty = str(Path(tempfile.mkdtemp()) / "b.db")
        sqlite3.connect(empty).close()
        self.assertEqual(rss.file_size_history(empty), [])


class GateDecisionTests(unittest.TestCase):
    ISSUE = {"number": 232, "author": {"login": "tire0011"}, "title": "Wide issue"}

    def setUp(self):
        saved = {var: os.environ.get(var) for var in (GATE, rss.SPLIT_DIFF_LINES_ENV)}
        for var in saved:
            os.environ.pop(var, None)

        def restore():
            for var, value in saved.items():
                if value is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = value

        self.addCleanup(restore)
        env = patch.dict(os.environ, {"NEXUS_GATE_PREFLIGHT": "0"})  # no repo test run
        env.start()
        self.addCleanup(env.stop)

    def _service(self, body, **extra):
        fx = InitiativeFixture()
        issue = dict(self.ISSUE, body=body)
        extra.setdefault("issue_lister", lambda: [dict(issue)])
        svc = fx.service(**extra)
        self.addCleanup(svc.close)
        return fx, svc

    def _rows(self, fx, columns="source_ref, reason"):
        conn = sqlite3.connect(fx.db_path)
        rows = conn.execute(f"SELECT {columns} FROM nexus_initiative_log "
                            "WHERE decision = ?", (DECISION_FORECAST_SPLIT,)).fetchall()
        conn.close()
        return rows

    def _tick(self, body, gate="0.8", **extra):
        if gate:
            os.environ[GATE] = gate
        fx, svc = self._service(body, **extra)
        return svc.tick().decision, fx.controller.issues, self._rows(fx)

    def test_gate_off_or_unqualified_dispatches(self):
        self.assertEqual(self._tick(FIVE, gate=""), ("dispatched", [232], []))
        self.assertEqual(self._tick(FIVE, gate="0.5"), ("dispatched", [232], []))

    def test_small_forecast_or_explicit_cap_dispatches(self):
        self.assertEqual(self._tick("- one\n- two\n"), ("dispatched", [232], []))
        self.assertEqual(self._tick(FIVE + "Tests kept to 120 lines."), ("dispatched", [232], []))

    def test_large_forecast_blocks_and_marks_split_required(self):
        self.assertEqual(self._tick(FIVE),
                         ("idle", [], [("232", "forecast 340 lines > 300 before start")]))

    def test_threshold_comes_from_the_environment(self):
        os.environ[rss.SPLIT_DIFF_LINES_ENV] = "200"
        self.assertEqual(self._tick("- one\n- two\n- three\n- four\n")[2],
                         [("232", "forecast 280 lines > 200 before start")])

    def test_history_of_earlier_experiments_drives_the_forecast(self):
        os.environ[GATE] = "0.8"
        fx, svc = self._service("Change modules/foo.py\n- one\n")
        with sqlite3.connect(fx.db_path) as conn:
            for column, kind in (("diff_added", "INTEGER"), ("diff_removed", "INTEGER"),
                                 ("diff_text", "TEXT")):
                conn.execute(f"ALTER TABLE experiments ADD COLUMN {column} {kind}")
        fx.add_experiment("e1", "succeeded", adoption="adopted", ended="2026-10-01T00:00:00+00:00")
        with sqlite3.connect(fx.db_path) as conn:
            conn.execute("UPDATE experiments SET diff_added = 390, diff_removed = 10, diff_text = "
                         "'diff --git a/modules/foo.py b/modules/foo.py\\n' WHERE id = 'e1'")
        self.assertEqual(svc.tick().decision, "idle")
        self.assertEqual(self._rows(fx, "reason"), [("forecast 400 lines > 300 before start",)])

    def test_planner_sees_split_required_and_skip_recorded_once(self):
        prompts = []

        def complete(prompt):
            prompts.append(prompt)
            return json.dumps({"issue": None, "reason": "split it first"})

        os.environ[GATE] = "0.8"
        fx, svc = self._service(FIVE, planner=IssuePlanner(complete), issue_creator=MagicMock())
        self.assertEqual(svc.tick().decision, "idle")
        self.assertEqual(fx.controller.issues, [])
        section = prompts[0].split("ISSUES OUT OF ATTEMPTS:", 1)[1]
        self.assertIn("#232 Wide issue [split required]: forecast 340 lines > 300 before start",
                      section)
        svc._issue_candidates()
        self.assertEqual(len(self._rows(fx)), 1)  # recorded once per issue body
        self.assertTrue(any(e.get("split_guard") for e in svc._exhausted_issues))


if __name__ == "__main__":
    unittest.main()
