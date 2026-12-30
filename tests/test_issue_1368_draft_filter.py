"""#1346 part 2: the local draft skips issues draft_skip_reason() names; fake candidates, no network/model/git."""

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from modules import draft_eligibility, local_draft
from modules.nexus_initiative import DECISION_PROVIDERS_COOLING_DOWN, EXTERNAL_ISSUE_MARK
from modules.nexus_initiative import KIND_ISSUE, Candidate, NexusInitiativeService
from tests.test_nexus_initiative import InitiativeFixture

SHA = "a" * 40
EU_TITLE = "ai-research-graph: attach the baseline"


def _candidate(number, title, body):
    return Candidate(KIND_ISSUE, str(number), title, "approved open issue", {"body": body})


def _fake_draft_next(candidate, sha, db, *, repo_root=None):
    # Stands in for the claim row the real draft_next writes.
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO local_drafts (issue, main_sha, created_at) VALUES (?, ?, ?)",
                     (int(candidate.ref), sha, "2026-12-29T00:00:00+00:00"))
    return True


def _draft_rows(db_path):
    with sqlite3.connect(db_path) as conn:
        return [r[0] for r in conn.execute("SELECT issue FROM local_drafts").fetchall()]


class DraftFilterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="nexus-1368-")
        self.addCleanup(tmp.cleanup)
        self.db_path = str(Path(tmp.name) / "agent.db")
        with sqlite3.connect(self.db_path) as conn:
            local_draft._ensure_table(conn)

    def _service(self, candidates, lister):
        svc = NexusInitiativeService(
            db_path=self.db_path, experiment_service=SimpleNamespace(repo_root="/nonexistent"),
            issue_lister=lister, idea_lister=lambda: [], repository="",
            reflection_sweep=lambda **kw: None, lessons_sweep=lambda **kw: None)
        self.addCleanup(svc.close)
        svc._issue_candidates = MagicMock(return_value=candidates)
        return svc

    def _run(self, svc, call=None):
        with patch("modules.gate_preflight.main_sha", return_value=SHA), \
                patch.object(local_draft, "draft_next", _fake_draft_next):
            return (call or svc._maybe_start_local_draft)()

    def _rows(self):
        return _draft_rows(self.db_path)

    def test_skipped_first_candidate_drafts_the_second_and_writes_no_row_for_it(self):
        waiter = _candidate(1401, "Wait for the dependency", "Run this only after #1402 is merged.")
        clean = _candidate(1403, "Fix the calculator", "The calculator cannot add. Change: pkg/calc.py")
        lister = MagicMock(return_value=[
            {"number": n, "title": t} for n, t in (
                (1401, "Wait for the dependency"), (1402, "The dependency"), (1403, "Fix the calculator"))])
        svc = self._service([waiter, clean], lister)

        self.assertTrue(self._run(svc))
        self.assertEqual(self._rows(), [1403])  # no row for the skipped #1401
        lister.assert_called_once_with()  # open issues fetched at most once per tick

    def test_all_candidates_skipped_returns_false_and_the_probe_path_runs(self):
        eu = _candidate(1401, EU_TITLE, "Target: Taskboard#438.")
        ext = _candidate(1402, "lightly-train: enter autocast", EXTERNAL_ISSUE_MARK + ": patch here.")
        svc = self._service([eu, ext], lambda: [{"number": 1401, "title": EU_TITLE}])
        svc._providers_cooling_down = lambda: {"p": "2027-01-01T00:00:00+00:00"}
        probe = MagicMock()
        svc._maybe_start_speed_probe = probe

        decision = self._run(svc, svc.tick)

        self.assertEqual(decision.decision, DECISION_PROVIDERS_COOLING_DOWN)
        probe.assert_called_once_with()
        self.assertEqual(self._rows(), [])

    def test_lister_none_or_raising_still_skips_the_eu_issue(self):
        eu = _candidate(1401, EU_TITLE, "Target: Taskboard#438.")
        for lister in (None, MagicMock(side_effect=RuntimeError("outage"))):
            with self.subTest(lister=lister):
                svc = self._service([eu], lister)
                self.assertFalse(self._run(svc))
                self.assertEqual(self._rows(), [])

    def test_exception_in_draft_skip_reason_lets_the_draft_start(self):
        clean = _candidate(1403, "Fix the calculator", "The calculator cannot add.")
        svc = self._service([clean], lambda: [])
        with patch.object(draft_eligibility, "draft_skip_reason", side_effect=RuntimeError("boom")):
            self.assertTrue(self._run(svc))
        self.assertEqual(self._rows(), [1403])

    def test_off_switch_restores_todays_behaviour(self):
        eu = _candidate(1401, EU_TITLE, "Target: Taskboard#438.")
        svc = self._service([eu], lambda: [{"number": 1401, "title": EU_TITLE}])
        with patch.dict(os.environ, {"NEXUS_DRAFT_ELIGIBILITY": "0"}):
            self.assertTrue(self._run(svc))
        self.assertEqual(self._rows(), [1401])


class RealScanTests(unittest.TestCase):
    """#1368 review: with the real _issue_candidates (a MagicMock hid the
    duplicate lookup), the lister runs at most once per tick, also when it
    fails, and a re-run or a mid-draft crash leaves no broken state."""

    def setUp(self):
        self.fx = InitiativeFixture()
        self.addCleanup(self.fx._tmp_dir.cleanup)
        with sqlite3.connect(self.fx.db_path) as conn:
            local_draft._ensure_table(conn)
        self.issues = [
            {"number": 1401, "title": EU_TITLE, "body": "Target: Taskboard#438."},
            {"number": 1403, "title": "Fix the calculator",
             "body": "The calculator cannot add. Change: pkg/calc.py"},
        ]

    def _service(self, lister):
        svc = self.fx.service(issue_lister=lister)  # seeds the approvals
        self.addCleanup(svc.close)
        return svc

    def _run(self, svc, draft_next=_fake_draft_next):
        with patch("modules.gate_preflight.main_sha", return_value=SHA), \
                patch.object(local_draft, "draft_next", draft_next):
            return svc._maybe_start_local_draft()

    def test_one_lookup_per_tick_shared_with_the_real_scan_and_a_rerun(self):
        calls = []

        def lister():
            calls.append(1)
            return self.issues

        svc = self._service(lister)
        self.assertTrue(self._run(svc))  # tick 1: #1401 skipped, #1403 drafted
        self.assertEqual(_draft_rows(self.fx.db_path), [1403])
        self.assertEqual(len(calls), 1)  # filter and scan share the one lookup

        self.assertFalse(self._run(svc))  # tick 2 (runs twice): draft exists
        self.assertEqual(_draft_rows(self.fx.db_path), [1403])
        self.assertEqual(len(calls), 2)  # fetched fresh each tick, never cached

    def test_a_failing_lister_is_called_at_most_once(self):
        calls = []

        def lister():
            calls.append(1)
            raise RuntimeError("outage")

        svc = self._service(lister)
        self.assertFalse(self._run(svc))
        self.assertEqual(len(calls), 1)  # the scan must not retry the lookup
        self.assertEqual(_draft_rows(self.fx.db_path), [])

    def test_a_crash_mid_draft_never_fails_the_tick_and_writes_no_row(self):
        calls = []

        def lister():
            calls.append(1)
            return self.issues

        svc = self._service(lister)
        boom = MagicMock(side_effect=RuntimeError("boom"))
        self.assertFalse(self._run(svc, draft_next=boom))  # after the #1401 skip
        self.assertEqual(_draft_rows(self.fx.db_path), [])
        self.assertEqual(len(calls), 1)
