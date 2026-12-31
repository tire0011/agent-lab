"""Review blockades converge (2026-11-22: 66 blocked vs 56 adopted; #782 and
#763 took 3-4 rounds, each review finding a new edge case). From the second
block on an issue, only task, bug and regression problems block; edge cases
become a follow-up issue and outside work a question to the owner."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import modules.nexus_reviewer as nexus_reviewer
from modules.nexus_reviewer import NexusReviewer, ReviewResult, converge, parse_problems, parse_review


def _answer(*problems):
    return json.dumps({"verdict": "block", "summary": "Adds the bounded wait.",
                       "problems": [{"kind": k, "problem": t} for k, t in problems]})


class ParseTests(unittest.TestCase):
    def test_kinds_are_parsed_and_plain_strings_count_as_bugs(self):
        raw = json.dumps({"verdict": "block", "summary": "s",
                          "problems": ["old style", {"kind": "edge_case", "problem": "rare"},
                                       {"kind": "nonsense", "problem": "x"}]})
        self.assertEqual(parse_problems(raw), [("bug", "old style"), ("edge_case", "rare"), ("bug", "x")])
        self.assertIn("(2) rare", parse_review(raw)[1])

    def test_first_block_always_blocks(self):
        self.assertEqual(converge("block", "s", [("edge_case", "rare")], False)[0], "block")

    def test_later_block_with_only_edge_cases_approves_and_defers_them(self):
        verdict, summary, deferred = converge(
            "block", "s Blocking problems: (1) rare", [("edge_case", "rare"), ("elsewhere", "mailbox client")], True)
        self.assertEqual(verdict, "approve")
        self.assertIn("deferred to follow-up", summary)
        self.assertEqual(deferred, [("edge_case", "rare"), ("elsewhere", "mailbox client")])

    def test_after_merge_steps_never_block_not_even_the_first_review(self):
        """#799: 'measure the next 20 ticks' blocked every attempt with all three reviewers."""
        verdict, _summary, deferred = converge(
            "block", "s", [("after_merge", "run the probe on the next 20 ticks")], False)
        self.assertEqual(verdict, "approve")
        self.assertEqual(deferred, [("after_merge", "run the probe on the next 20 ticks")])
        self.assertEqual(converge("block", "s", [("after_merge", "x"), ("edge_case", "y")], False)[0], "block")
        self.assertIn('"after_merge"', nexus_reviewer.review_prompt("g", "d", can_read_files=True))

    def test_later_block_with_a_real_bug_still_blocks(self):
        self.assertEqual(converge("block", "s", [("edge_case", "rare"), ("regression", "drops check")], True)[0],
                         "block")


class ReviewerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = str(Path(tmp.name) / "agent.db")
        patcher = mock.patch.object(nexus_reviewer, "_diff", return_value="diff --git a/x b/x")
        patcher.start()
        self.addCleanup(patcher.stop)
        with sqlite3.connect(self.db) as conn:
            conn.execute("CREATE TABLE github_experiment_links (issue_number INTEGER, experiment_id TEXT)")
            conn.executemany("INSERT INTO github_experiment_links VALUES (?, ?)", [(797, "e1"), (797, "e2")])

    def test_the_second_attempt_at_an_issue_converges(self):
        answer = _answer(("edge_case", "a late worker start can outrun the deadline"))
        reviewer = NexusReviewer(db_path=self.db, runners={"codex": lambda p, w: answer})
        with mock.patch.object(nexus_reviewer, "REVIEWERS", ("codex",)):
            first = reviewer.review(experiment_id="e1", goal="g", worktree_path=".", base_sha="")
            second = reviewer.review(experiment_id="e2", goal="g", worktree_path=".", base_sha="")
        self.assertEqual(first.verdict, "block")
        self.assertEqual(second.verdict, "approve")
        self.assertEqual(second.deferred, [("edge_case", "a late worker start can outrun the deadline")])

    def test_later_reviews_only_check_the_first_reviews_findings(self):
        """Owner rule 2026-11-25: the 2nd and 3rd review check that the first
        review's findings are fixed; other new findings never block."""
        prompts = []
        answers = iter([
            _answer(("bug", "migration runs without a lock")),           # 1st review
            _answer(("unfixed", "migration runs without a lock")),       # 2nd: not fixed
            _answer(("follow_up", "a 5000-digit cache value is slow")),  # 3rd: only new
        ])
        reviewer = NexusReviewer(db_path=self.db, runners={
            n: (lambda p, w, n=n: prompts.append((n, p)) or next(answers)) for n in ("codex", "claude")})
        with sqlite3.connect(self.db) as conn:
            conn.execute("INSERT INTO github_experiment_links VALUES (797, 'e3')")
        with mock.patch.object(nexus_reviewer, "REVIEWERS", ("codex", "claude")):
            results = [reviewer.review(experiment_id=e, goal="g", worktree_path=".", base_sha="")
                       for e in ("e1", "e2", "e3")]
        self.assertEqual([r.verdict for r in results], ["block", "block", "approve"])
        self.assertEqual(results[2].deferred, [("follow_up", "a 5000-digit cache value is slow")])
        self.assertNotIn("FOLLOW-UP REVIEW", prompts[0][1])
        for _name, prompt in prompts[1:]:
            self.assertIn("Check ONLY whether each of these findings is fixed", prompt)
            self.assertIn("migration runs without a lock", prompt)  # the FIRST review's findings
        self.assertEqual([name for name, _ in prompts], ["codex", "claude", "codex"])

    def test_a_plain_problem_in_a_follow_up_counts_as_unfixed(self):
        self.assertEqual(converge("block", "s", [("unfixed", "x")], True)[0], "block")
        raw = json.dumps({"verdict": "block", "summary": "s", "problems": ["still broken"]})
        self.assertEqual(parse_problems(raw, "unfixed"), [("unfixed", "still broken")])

    def test_mistral_is_one_of_the_reviewers(self):
        self.assertIn("mistral", nexus_reviewer.REVIEWERS)
        self.assertIn("mistral", NexusReviewer(db_path=self.db)._runners)

    def test_the_prompt_asks_for_problem_kinds(self):
        prompt = nexus_reviewer.review_prompt("g", "d", can_read_files=True)
        for kind in ("task", "bug", "regression", "edge_case", "elsewhere", "after_merge"):
            self.assertIn(f'"{kind}"', prompt)


class FollowUpTests(unittest.TestCase):
    def _run(self, deferred, issue_title, **tracking):
        from modules.experiment_adoption_parts import github_pr

        holder = github_pr.GitHubPrMixin()
        holder.github_work_tracking = mock.Mock(**tracking)
        holder.github_work_tracking.get_issue.return_value = {"title": issue_title}
        result = ReviewResult("codex", "approve", "s", deferred)
        holder._open_review_follow_ups(
            SimpleNamespace(issue_number=797, pr_number=12), result, None)
        return holder.github_work_tracking

    def test_a_normal_source_opens_a_follow_up_as_today(self):
        tracking = self._run([("edge_case", "rare")], "Add the bounded wait")
        title, body = tracking.open_issue.call_args[0]
        self.assertIn("#797", title)
        self.assertIn("- rare", body)
        self.assertEqual(tracking.comment.call_count, 0)

    def test_findings_only_off_a_follow_up_are_recorded_in_one_comment(self):
        tracking = self._run([("edge_case", "rare"), ("follow_up", "a 5000-digit value is slow")],
                             "Review follow-up for #1348")
        self.assertEqual(tracking.open_issue.call_count, 0)
        self.assertEqual(tracking.comment.call_count, 1)
        self.assertEqual(tracking.comment.call_args[0][0], 797)
        body = tracking.comment.call_args[0][1]
        self.assertIn("codex", body)
        self.assertIn("PR #12", body)
        for text in ("- [edge_case] rare", "- [follow_up] a 5000-digit value is slow"):
            self.assertIn(text, body)
        self.assertIn("not scheduled", body)

    def test_a_bug_on_a_follow_up_still_opens_an_issue_the_edge_case_is_recorded(self):
        tracking = self._run([("bug", "missing lock"), ("edge_case", "rare")],
                             "Review follow-up for #1348")
        _title, body = tracking.open_issue.call_args[0]
        self.assertIn("- missing lock", body)
        self.assertNotIn("rare", body)
        self.assertIn("[edge_case] rare", tracking.comment.call_args[0][1])

    def test_elsewhere_on_a_follow_up_still_asks_the_owner(self):
        tracking = self._run([("elsewhere", "mailbox client")], "Review follow-up for #1348")
        self.assertIn("mailbox client", tracking.open_need_issue.call_args[0][1])
        self.assertEqual(tracking.comment.call_count, 0)

    def test_a_failing_get_issue_or_comment_still_opens_the_follow_up(self):
        for kwargs in ({"get_issue.side_effect": RuntimeError("api")}, {"comment.side_effect": RuntimeError("api")}):
            tracking = self._run([("edge_case", "rare")], "Review follow-up for #1348", **kwargs)
            self.assertIn("- rare", tracking.open_issue.call_args[0][1])

    def test_split_chain_findings_keeps_every_other_kind_openable(self):
        from modules.experiment_adoption_parts.github_pr import split_chain_findings

        deferred = [("edge_case", "a"), ("follow_up", "b"), ("bug", "c"), ("task", "d"),
                    ("after_merge", "e"), ("elsewhere", "f"), ("mystery", "g")]
        self.assertEqual(split_chain_findings("Review follow-up for #1348", deferred),
                         ([("bug", "c"), ("task", "d"), ("after_merge", "e"),
                           ("elsewhere", "f"), ("mystery", "g")],
                          [("edge_case", "a"), ("follow_up", "b")]))
        self.assertEqual(split_chain_findings("Add the bounded wait", deferred)[0], deferred)
        self.assertEqual(split_chain_findings("Add the bounded wait", deferred)[1], [])


if __name__ == "__main__":
    unittest.main()
