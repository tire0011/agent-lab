"""Owner rule 2026-12-04: a question about an issue goes onto the issue, and
Nexus leaves the issue alone until someone answers there. Picking an issue
twice without starting work leads to the same wait (#707 was picked 15 times,
#891 10 times, without a result). On an issue the controller's step limit no
longer ends as an unanswered clarification."""

from __future__ import annotations

import sqlite3
import unittest
from types import SimpleNamespace

from modules.nexus_initiative import (
    DECISION_NO_WORK,
    DECISION_WAITING_ON_ISSUE,
    WAITING_MARKER,
    _waiting_and_answer,
)
from modules.task_orchestrator_parts.controller import _step_limit_issue_result
from modules.task_orchestrator_parts.core import ACTION_ANSWER, ACTION_NEW_EXPERIMENT
from tests.test_nexus_initiative import InitiativeFixture


class ScriptedController:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls: list[tuple[int, str]] = []

    def handle_issue(self, number, *, title, body, **_):
        self.calls.append((number, body))
        return self.outcomes.pop(0)


def _issue(comments=()):
    return {"number": 707, "title": "Probe", "body": "Run the probe.",
            "author": {"login": "tire0011"}, "comments": list(comments)}


class WaitingOnAnswerTests(unittest.TestCase):
    def setUp(self):
        self.fx = InitiativeFixture()
        self.comments: list[tuple[int, str]] = []
        self.issue = _issue()

    def _tick(self, outcomes, **extra):
        self.fx.controller = ScriptedController(outcomes)
        svc = self.fx.service(
            issue_lister=lambda: [dict(self.issue)],
            issue_commenter=lambda number, text: self.comments.append((number, text)),
            **extra,
        )
        self.addCleanup(svc.close)
        return svc, svc.tick()

    def _decisions(self, decision):
        with sqlite3.connect(self.fx.db_path) as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM nexus_initiative_log WHERE decision = ?", (decision,)
            ).fetchone()[0]

    def test_a_question_goes_onto_the_issue_and_the_issue_waits_for_an_answer(self):
        question = SimpleNamespace(action="clarification", message="Which replay set?",
                                   required_inputs=["the seed"], reason="")
        self._tick([question])
        self.assertEqual(len(self.comments), 1)
        number, text = self.comments[0]
        self.assertEqual(number, 707)
        self.assertTrue(text.startswith(WAITING_MARKER))
        self.assertIn("Which replay set?", text)
        self.assertIn("- the seed", text)

        self.issue = _issue([{"body": text}])
        svc, decision = self._tick([])
        self.assertEqual(self.fx.controller.calls, [])  # not picked while waiting

        self.issue = _issue([{"body": text}, {"body": "Use set #649, seed 7."}])
        svc, decision = self._tick([SimpleNamespace(action="new_experiment", reason="")])
        self.assertEqual(len(self.fx.controller.calls), 1)
        body = self.fx.controller.calls[0][1]
        self.assertIn("Which replay set?", body)
        self.assertIn("Use set #649, seed 7.", body)

    def test_two_picks_without_work_make_the_issue_wait(self):
        answer = SimpleNamespace(action="answer", reason="nothing to do", message="")
        self._tick([answer])
        self.assertEqual(self.comments, [])
        self.assertEqual(self._decisions(DECISION_NO_WORK), 1)

        self._tick([answer])
        self.assertEqual(len(self.comments), 1)
        self.assertIn("picked this issue 2 times without starting work", self.comments[0][1])
        self.assertTrue(self.comments[0][1].startswith(WAITING_MARKER))
        self.assertEqual(self._decisions(DECISION_WAITING_ON_ISSUE), 1)

    def test_a_final_answer_closes_the_issue_with_the_answer(self):
        """2026-12-07: #856, #891, #914 were answered as done twice but stayed open."""
        closed: list[tuple[int, str]] = []
        answer = SimpleNamespace(action="answer", reason="", message=(
            "Already fixed on main by #912: the replay now reads ended_at in one statement, "
            "see tests/test_issue_912.py."))
        self._tick([answer], issue_closer=lambda n, t: closed.append((n, t)))
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0][0], 707)
        self.assertIn("Already fixed on main by #912", closed[0][1])
        self.assertEqual(self.comments, [])
        self.assertEqual(self._decisions(DECISION_NO_WORK), 0)

    def test_an_answer_that_nothing_was_started_does_not_close_the_issue(self):
        """2027-01-01: #1407 was closed as done although its start date was ahead."""
        closed: list[tuple[int, str]] = []
        answer = SimpleNamespace(action="answer", reason="", message=(
            "Not started: the task is gated until 2027-01-03, and the current date is "
            "2027-01-01. No repository or GitHub changes were made."))
        self._tick([answer], issue_closer=lambda n, t: closed.append((n, t)))
        self.assertEqual(closed, [])
        self.assertEqual(len(self.comments), 1)
        self.assertTrue(self.comments[0][1].startswith(WAITING_MARKER))
        self.assertIn("gated until 2027-01-03", self.comments[0][1])
        self.assertEqual(self._decisions(DECISION_WAITING_ON_ISSUE), 1)

    def test_an_issue_is_not_picked_before_its_date(self):
        """2027-01-01: #1328 cost two coding runs before its start date."""
        work = SimpleNamespace(action="new_experiment", reason="")
        self.issue = dict(_issue([]), body="Do not start before 2999-01-01. Measure again.")
        self._tick([])
        self.assertEqual(self.fx.controller.calls, [])
        self.issue = dict(_issue([]), body="Do not start before 2020-01-01. Measure again.")
        self._tick([work])
        self.assertEqual(len(self.fx.controller.calls), 1)

    def test_a_bare_done_does_not_close_the_issue(self):
        """2026-12-07: #953 was closed with just "done" 17 s after it was picked."""
        closed: list[tuple[int, str]] = []
        self._tick([SimpleNamespace(action="answer", reason="", message="done")],
                   issue_closer=lambda n, t: closed.append((n, t)))
        self.assertEqual(closed, [])
        self.assertEqual(self._decisions(DECISION_NO_WORK), 1)

    def test_an_empty_question_is_not_posted_but_counted(self):
        """2026-12-07: #699 got "Nexus needs more information." with no question."""
        empty = SimpleNamespace(action="clarification", message="I need one more piece of information.",
                                required_inputs=[], reason="")
        self._tick([empty])
        self.assertEqual(self.comments, [])
        self.assertEqual(self._decisions(DECISION_NO_WORK), 1)
        self._tick([empty])
        self.assertEqual(len(self.comments), 1)
        self.assertIn("picked this issue 2 times without starting work", self.comments[0][1])

    def test_starting_work_is_not_counted(self):
        for _ in range(3):
            self._tick([SimpleNamespace(action="new_experiment", reason="")])
        self.assertEqual(self.comments, [])
        self.assertEqual(self._decisions(DECISION_NO_WORK), 0)


class WaitingCommentParsingTests(unittest.TestCase):
    def test_without_a_waiting_comment_nothing_waits(self):
        self.assertEqual(_waiting_and_answer(_issue([{"body": "hi"}])), (False, ""))
        self.assertEqual(_waiting_and_answer({"comments": 3}), (False, ""))

    def test_only_the_newest_waiting_comment_counts(self):
        issue = _issue([{"body": f"{WAITING_MARKER}\nold"}, {"body": "reply"},
                        {"body": f"{WAITING_MARKER}\nnew"}])
        self.assertEqual(_waiting_and_answer(issue), (True, ""))


class GitHubToolIsFoundTests(unittest.TestCase):
    def test_posting_a_comment_names_the_github_tool(self):
        """2026-12-05: find_tool answered not_found for "post a comment on #811"."""
        from modules.operations_registry import OperationsRegistry

        spec = OperationsRegistry.__new__(OperationsRegistry)._build_specs()["github_mcp_call"]
        self.assertTrue(spec.description.startswith("Post a comment on a GitHub issue"))
        self.assertIn("post comment", spec.tags)
        self.assertIn("comment on issue", spec.tags)


class StepLimitOnIssueTests(unittest.TestCase):
    def test_issue_runs_get_ten_steps(self):
        from modules.task_orchestrator_parts.controller import ISSUE_MAX_STEPS

        self.assertEqual(ISSUE_MAX_STEPS, 10)

    def test_a_github_write_already_done_finishes_the_run(self):
        observations = [{"tool": "operation", "operation": "github_mcp_call",
                         "args": {"tool": "add_issue_comment"}, "result": {"success": True}}]
        result = _step_limit_issue_result("s1", observations)
        self.assertEqual(result.action, ACTION_ANSWER)
        self.assertIn("add_issue_comment", result.reason)

    def test_the_posted_comment_is_the_evidence_for_closing(self):
        observations = [{"tool": "operation", "operation": "github_mcp_call",
                         "args": {"tool": "add_issue_comment",
                                  "arguments": {"issue_number": 811, "body": "Weekly shares: 3/20, 5/21."}},
                         "result": {"success": True}}]
        result = _step_limit_issue_result("s1", observations)
        self.assertIn("Weekly shares: 3/20, 5/21.", result.message)

    def test_reads_only_hand_the_findings_to_an_experiment(self):
        observations = [
            {"tool": "operation", "operation": "github_mcp_call",
             "args": {"tool": "issue_read"}, "result": {"success": True}},
            {"tool": "operation", "operation": "github_mcp_call",
             "args": {"tool": "add_issue_comment"}, "result": {"success": False}},
        ]
        result = _step_limit_issue_result("s1", observations)
        self.assertEqual(result.action, ACTION_NEW_EXPERIMENT)
        self.assertEqual(result.session_id, "s1")


if __name__ == "__main__":
    unittest.main()
