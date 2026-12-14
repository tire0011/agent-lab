"""Owner 2026-12-14: Nexus sat idle for hours with ~25 open issues.

Two causes: a merge that main guard reverted left its experiment counted as a
success, so the reopened issue was never picked again; and with nothing
workable the planner was never asked for new work.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from modules import main_guard
from modules.nexus_initiative import DECISION_IDLE_REFILL, IDLE_REFILL_MARK
from modules.nexus_planner import IssuePlanner, parse_choice
from tests.test_nexus_initiative import InitiativeFixture


class RevertFreesTheIssueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.conn = sqlite3.connect(str(Path(tmp.name) / "agent.db"))
        self.addCleanup(self.conn.close)
        self.conn.executescript(
            """
            CREATE TABLE experiment_adoptions (experiment_id TEXT, status TEXT, reason TEXT);
            CREATE TABLE github_experiment_links (experiment_id TEXT, issue_number INTEGER);
            INSERT INTO github_experiment_links VALUES ('old', 974), ('new', 974), ('other', 5);
            INSERT INTO experiment_adoptions VALUES ('old', 'adopted', NULL);
            INSERT INTO experiment_adoptions VALUES ('new', 'adopted', NULL);
            INSERT INTO experiment_adoptions VALUES ('other', 'adopted', NULL);
            """
        )
        self.calls = []

    def runner(self, argv, **_):
        self.calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    def status(self, experiment):
        return self.conn.execute(
            "SELECT status, reason FROM experiment_adoptions WHERE experiment_id = ?", (experiment,)
        ).fetchone()

    def test_the_newest_adoption_of_the_reopened_issue_counts_as_failed(self):
        main_guard._reopen_issue(self.runner, "/repo", "OS tuning (#974)\n\nCloses #974", "ef36693aabb", self.conn)
        self.assertEqual(self.calls[0][:4], ["gh", "issue", "reopen", "974"])
        status, reason = self.status("new")
        self.assertEqual(status, "failed")
        self.assertIn("Reverted after merge", reason)
        self.assertIn("ef36693a", reason)
        self.assertEqual(self.status("old")[0], "adopted")  # only the newest one
        self.assertEqual(self.status("other")[0], "adopted")  # other issues untouched

    def test_without_a_connection_only_the_issue_is_reopened(self):
        main_guard._reopen_issue(self.runner, "/repo", "x\n\nCloses #974", "ef36693a")
        self.assertEqual(self.status("new")[0], "adopted")


class IdlePlannerTests(unittest.TestCase):
    ANSWER = json.dumps({
        "issue": None, "reason": "nothing is workable",
        "proposal": {"title": "Measure X", "body": "Run the probe and post the numbers."},
    })

    def test_a_proposal_alone_is_a_valid_answer_only_when_idle(self):
        self.assertIsNone(parse_choice(self.ANSWER, set(), set()))
        choice = parse_choice(self.ANSWER, set(), set(), proposal_only=True)
        self.assertEqual(choice.proposal_title, "Measure X")
        self.assertEqual(choice.issue, 0)

    def test_the_planner_is_asked_with_no_issues_when_idle(self):
        prompts = []
        planner = IssuePlanner(lambda p: prompts.append(p) or self.ANSWER)
        self.assertIsNone(planner.choose([]))  # not idle: nothing to ask
        self.assertEqual(prompts, [])
        choice = planner.choose([], idle=True)
        self.assertEqual(choice.proposal_title, "Measure X")
        self.assertIn('"issue" is null', prompts[0])


class StubPlanner:
    def __init__(self, title="Measure X", body="Run the probe and post the numbers."):
        self.calls = 0
        self.title, self.body = title, body

    def choose(self, issues, **kwargs):
        self.calls += 1
        return SimpleNamespace(issue=0, reason="nothing is workable", split_parts=[], split_issue=None,
                               proposal_title=self.title, proposal_body=self.body)


class IdleRefillTickTests(unittest.TestCase):
    def setUp(self):
        self.fx = InitiativeFixture()
        self.created: list[tuple[str, str]] = []
        self.proposed: list[tuple[str, str]] = []

    def _tick(self, planner):
        svc = self.fx.service(
            issue_lister=lambda: [], planner=planner,
            issue_creator=lambda t, b: self.created.append((t, b)) or 901,
            proposal_creator=lambda t, b: self.proposed.append((t, b)),
        )
        self.addCleanup(svc.close)
        return svc.tick()

    def test_an_idle_tick_opens_the_next_step_once_per_six_hours(self):
        planner = StubPlanner()
        decision = self._tick(planner)
        self.assertEqual(decision.decision, "idle")
        self.assertEqual([t for t, _ in self.created], ["Measure X"])
        self.assertIn(IDLE_REFILL_MARK, self.created[0][1])
        self._tick(planner)  # a second idle tick right after: no new call
        self.assertEqual(planner.calls, 1)
        with sqlite3.connect(self.fx.db_path) as conn:
            details = [r[0] for r in conn.execute(
                "SELECT detail FROM nexus_initiative_log WHERE decision = ?", (DECISION_IDLE_REFILL,))]
        self.assertTrue(any("opened #901" in d for d in details))

    def test_a_step_that_names_a_safeguard_stays_a_proposal(self):
        self._tick(StubPlanner(title="Raise the daily budget", body="change daily_budget"))
        self.assertEqual(self.created, [])
        self.assertEqual([t for t, _ in self.proposed], ["Raise the daily budget"])


if __name__ == "__main__":
    unittest.main()
