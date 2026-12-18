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
from modules.nexus_initiative import (
    DECISION_IDLE_REFILL,
    EU_PROPOSAL_MARK,
    IDLE_REFILL_MARK,
    PLANNER_PROPOSAL_MARK,
)
from modules.nexus_planner import IssuePlanner, parse_choice, planning_prompt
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
        self.kwargs = kwargs
        return SimpleNamespace(issue=0, reason="nothing is workable", split_parts=[], split_issue=None,
                               proposal_title=self.title, proposal_body=self.body)


class IdleRefillTickTests(unittest.TestCase):
    def setUp(self):
        self.fx = InitiativeFixture()
        self.created: list[tuple[str, str]] = []
        self.proposed: list[tuple[str, str]] = []

    def _tick(self, planner, **extra):
        svc = self.fx.service(
            issue_lister=lambda: [], planner=planner,
            issue_creator=lambda t, b: self.created.append((t, b)) or 901,
            proposal_creator=lambda t, b: self.proposed.append((t, b)),
            **extra,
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


class EuDirectionTests(unittest.TestCase):
    """Owner 2026-12-16: idle Nexus proposes steps for open European AI
    research from ai-research-graph; the owner approves and reviews them."""

    CANDIDATES = "- OpenEuroLLM/Taskboard#467: Prelude 9B post-training"

    def setUp(self):
        self.fx = InitiativeFixture()
        self.created, self.proposed = [], []

    def _tick(self, planner, reader):
        svc = self.fx.service(
            issue_lister=lambda: [], planner=planner,
            issue_creator=lambda t, b: self.created.append((t, b)) or 901,
            proposal_creator=lambda t, b: self.proposed.append((t, b)),
            eu_candidate_reader=reader,
        )
        self.addCleanup(svc.close)
        svc.tick()
        return svc

    def test_an_eu_step_opens_as_work_without_approval(self):
        # Owner 2026-12-18: work on ai-research-graph needs no approval.
        planner = StubPlanner(title="Check #467 evidence", body="Compare the stored results.")
        self._tick(planner, lambda: self.CANDIDATES)
        self.assertEqual(planner.kwargs["eu_candidates"], self.CANDIDATES)
        self.assertEqual(self.proposed, [])
        [(title, body)] = self.created
        self.assertEqual(title, "Check #467 evidence")
        self.assertIn(EU_PROPOSAL_MARK, body)

    def test_an_eu_step_naming_a_safeguard_still_waits_as_a_proposal(self):
        self._tick(StubPlanner(title="Raise the daily budget", body="change daily_budget"),
                   lambda: self.CANDIDATES)
        self.assertEqual(self.created, [])
        self.assertEqual([t for t, _ in self.proposed], ["Raise the daily budget"])

    def _eu_issue(self, number, title):
        return {"number": number, "title": title, "author": {"login": "tire0011"},
                "labels": [{"name": "proposal"}], "createdAt": "2099-01-01T00:00:00+00:00",
                "body": f"x\n\n---\n{EU_PROPOSAL_MARK}: waits.", "comments": []}

    def _tick_with(self, issues):
        planner = StubPlanner(title="Next EU step", body="b")
        svc = self.fx.service(
            issue_lister=lambda: [dict(i) for i in issues], planner=planner,
            issue_creator=lambda t, b: self.created.append((t, b)) or 901,
            proposal_creator=lambda t, b: self.proposed.append((t, b)),
            eu_candidate_reader=lambda: self.CANDIDATES,
        )
        self.addCleanup(svc.close)
        svc.tick()
        return planner

    def test_open_eu_steps_are_shown_so_they_are_not_proposed_again(self):
        # 2026-12-18: #1096 repeated #1088, whose PR was still in review.
        planner = self._tick_with([self._eu_issue(1088, "One card per source issue")])
        sent = planner.kwargs["eu_candidates"]
        self.assertIn("do not propose the same again", sent)
        self.assertIn("- One card per source issue", sent)
        self.assertIn(self.CANDIDATES, sent)
        self.assertEqual([t for t, _ in self.created], ["Next EU step"])

    def test_at_three_open_eu_steps_no_new_one_is_proposed(self):
        issues = [self._eu_issue(n, f"Step {n}") for n in (1, 2, 3)]
        planner = self._tick_with(issues)
        self.assertEqual(planner.kwargs["eu_candidates"], "")
        self.assertEqual(self.proposed, [])
        self.assertEqual([t for t, _ in self.created], ["Next EU step"])  # the plain refill runs instead

    def test_without_candidates_the_plain_refill_runs(self):
        def broken():
            raise OSError("offline")
        planner = StubPlanner()
        self._tick(planner, broken)
        self.assertEqual(planner.kwargs["eu_candidates"], "")
        self.assertEqual([t for t, _ in self.created], ["Measure X"])

    def test_nexus_never_releases_an_eu_proposal_itself(self):
        released = []
        svc = self.fx.service(issue_lister=lambda: [],
                              proposal_releaser=lambda n, t: released.append(n))
        self.addCleanup(svc.close)
        issue = {"number": 5, "title": "EU step", "createdAt": "2020-01-01T00:00:00+00:00",
                 "body": f"x\n\n{EU_PROPOSAL_MARK}: ...\n{PLANNER_PROPOSAL_MARK}.", "comments": []}
        self.assertFalse(svc._release_own_proposal(issue))
        self.assertEqual(released, [])
        issue["body"] = f"x\n{PLANNER_PROPOSAL_MARK}."
        self.assertTrue(svc._release_own_proposal(issue))  # a plain one still is

    def test_the_prompt_turns_to_eu_research_only_when_idle_with_candidates(self):
        prompt = planning_prompt([], idle=True, eu_candidates=self.CANDIDATES)
        self.assertIn("European AI research", prompt)
        self.assertIn("Taskboard#467", prompt)
        self.assertNotIn("European AI research", planning_prompt([], idle=True))
        self.assertNotIn("Taskboard#467", planning_prompt([], eu_candidates=self.CANDIDATES))


if __name__ == "__main__":
    unittest.main()
