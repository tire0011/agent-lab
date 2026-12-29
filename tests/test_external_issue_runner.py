"""Owner 2026-12-23: Nexus prepares patches for issues of other European AI
projects. The owner releases each one; nothing is sent to the project."""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import nexus_tick
from modules.codex_worker import CodexWorker
from modules.external_issue_runner import (
    ExternalIssueRunner,
    ExternalResult,
    _CLAIM_RE,
    parse_target,
    proposal_body,
    review_prompt,
    task_prompt,
    without_backlinks,
)
from modules.nexus_initiative import EXTERNAL_ISSUE_MARK, PLANNER_PROPOSAL_MARK, WAITING_MARKER
from modules.nexus_planner import planning_prompt
from tests.test_idle_refill_and_revert_retry import StubPlanner
from tests.test_nexus_initiative import InitiativeFixture

BODY = "Target: `acme/widget#7`\n\nSmall and clear."


class TextTests(unittest.TestCase):
    def test_the_target_line_is_read_and_our_own_repositories_are_not_external(self):
        self.assertEqual(parse_target("Target: acme/widget#7\nWhy"), ("acme/widget", 7))
        self.assertEqual(parse_target(BODY), ("acme/widget", 7))
        for body in ("", "see acme/widget#7", "Target: tire0011/ai-research-graph#3",
                     "Target: ../etc#1", "Target: acme/widget#7; rm -rf"):
            self.assertIsNone(parse_target(body), body)

    def test_links_to_other_projects_leave_no_trace_there(self):
        text = ("[x #7](https://github.com/acme/widget/issues/7), https://github.com/acme/widget/pull/8#issue-1, "
                "acme/widget#9 and https://github.com/tire0011/ai-research-graph/pull/83 tire0011/agent-lab#5 "
                "https://github.com/acme/widget")
        out = without_backlinks(text)
        for gone in ("widget/issues/7", "widget/pull/8", "widget#9"):
            self.assertNotIn(gone, out)
        self.assertIn("`acme/widget issue 9`", out)
        for kept in ("ai-research-graph/pull/83", "tire0011/agent-lab#5", "https://github.com/acme/widget"):
            self.assertIn(kept, out)

    def test_the_proposal_keeps_a_readable_target(self):
        body = proposal_body("Target: acme/widget#7\nSee https://github.com/acme/widget/issues/7")
        self.assertEqual(parse_target(body), ("acme/widget", 7))
        self.assertNotIn("issues/7", body)


class PromptTests(unittest.TestCase):
    def test_worker_and_reviewer_stop_at_a_condition_nexus_cannot_meet(self):
        self.assertIn("GPU benchmarks", task_prompt("acme/widget", 7, "x", "y"))
        self.assertIn("asks for something before a fix goes in", review_prompt("x", "y"))


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.upstream = self.root / "upstream"
        self.upstream.mkdir()
        self._git("init", "-q")
        (self.upstream / "a.py").write_text("x = 1\n")
        self._git("add", "-A")
        self._git("-c", "user.name=T", "-c", "user.email=t@example.org", "commit", "-q", "-m", "base")
        self.commands, self.issue_state, self.timeline = [], "open", []
        self.issue_body = "x is wrong"
        self.checks = (True, "the tests pass with the change and fail without it")
        self.verdict = '{"verdict": "approve", "summary": "Sets x.", "problems": []}'

    def _git(self, *args):
        subprocess.run(["git", *args], cwd=self.upstream, check=True, capture_output=True)

    def _command(self, argv, **kwargs):
        self.commands.append(argv)
        if argv[0] == "gh":
            data = self.timeline if "timeline" in argv[2] else ([{"user": {"login": "bob"}, "body": "me too"}] if "comments" in argv[2]
                    else {"title": "Crash", "body": self.issue_body, "state": self.issue_state})
            return subprocess.CompletedProcess(argv, 0, json.dumps(data), "")
        argv = [f"file://{self.upstream}" if a.startswith("https://github.com/") else a for a in argv]
        return subprocess.run(argv, **kwargs)

    def _run(self, change, body=BODY, success=True):
        prompts = []

        def work(task, working_dir, **kwargs):
            prompts.append(task)
            change(Path(working_dir))
            return SimpleNamespace(success=success, error="crashed", stderr="",
                                   final_message="Fixed acme/widget#7, tests ran.")

        self.runner = ExternalIssueRunner(
            str(self.root), SimpleNamespace(run=work), runner=self._command,
            checker=SimpleNamespace(run=lambda *args: self.checks), review=lambda prompt: self.verdict)
        self.result = self.runner.run(40, "t", body)
        return self.result.text, prompts

    def test_a_change_is_saved_as_a_patch_and_never_sent(self):
        for _ in range(2):  # the second run starts from a clean checkout again
            text, prompts = self._run(lambda d: (d / "a.py").write_text("x = 2\n"))
            self.assertIn("ready for review", text)
            self.assertNotIn("widget#7", text)
            patch = (self.root / "external" / "patches" / "agent-lab-40.patch").read_text()
            self.assertIn("+x = 2", patch)
        self.assertIn("me too", prompts[0])
        self.assertIn("Do not push", prompts[0])
        self.assertFalse([c for c in self.commands if "push" in c or "POST" in c or c[:2] == ["gh", "pr"]])

    def test_no_change_a_failed_run_and_a_closed_issue_are_reported(self):
        self.assertIn("No change was made", self._run(lambda d: None)[0])
        self.assertIn("crashed", self._run(lambda d: None, success=False)[0])
        self.issue_state = "closed"
        text, prompts = self._run(lambda d: None)
        self.assertIn("no longer free: it is closed", text)
        self.assertEqual(prompts, [])

    def test_an_open_pull_request_stops_the_work_or_is_reported_after_it(self):
        def link(state):
            self.timeline = [{"event": "cross-referenced", "source": {"issue": {
                "number": 9, "state": state, "pull_request": {}, "x": 1}}}]
            self.timeline[0]["source"]["issue"]["pull_request"] = {"url": "u"}

        link("open")
        text, prompts = self._run(lambda d: None)
        self.assertIn("open pull request 9", text)
        self.assertEqual(prompts, [])
        link("closed")  # an abandoned attempt does not block

        def change(d):
            (d / "a.py").write_text("x = 2\n")
            link("open")

        text, _ = self._run(change)
        self.assertIn("ready for review", text.replace(" (no longer free: open pull request 9 mentions it) is", " is"))
        self.assertIn("no longer free: open pull request 9", text)

    def test_only_a_tested_and_approved_patch_is_ready(self):
        def change(d):
            (d / "a.py").write_text("x = 2\n")

        self._run(change)
        self.assertTrue(self.result.ready)
        spec = json.loads((self.root / "external/patches/agent-lab-40.json").read_text())
        self.assertEqual((spec["repo"], spec["issue"], spec["ready"], spec["summary"]),
                         ("acme/widget", 7, True, "Sets x."))
        self.assertEqual(self.runner.tried(), ["acme/widget#7"])
        for checks, verdict in (((False, "the tests fail with the change"), self.verdict),
                                (self.checks, '{"verdict": "block", "summary": "Wrong.", "problems": ["x"]}'),
                                (self.checks, "no json")):
            with self.subTest(checks=checks, verdict=verdict):
                self.checks, self.verdict = checks, verdict
                text, _ = self._run(change)
                self.assertFalse(self.result.ready)
                self.assertIn("Ready to submit: no", text)

    def test_an_offer_to_do_it_is_a_claim(self):
        for text in (
            "I have a small fix with tests: the hooks mark the later parts. Would you accept a PR for this?",
            "Would you accept this behavior? Happy to share the patch and offset tests.",
            "Asking it to be assigned. I already have a fix and a test ready.",
            "If so, I would like to investigate and implement a fix.",
            "I\u2019d like to take this one",
            "Please assign me.",
            "/take",
        ):
            with self.subTest(text=text):
                self.assertIsNotNone(_CLAIM_RE.search(text.replace("\u2019", "'")))
        for text in ("I can reproduce this on main.", "The fix would be to clamp the value.",
                     "A fix is welcome directly as a pull request.", "I have a dataframe with two columns.",
                     "This assigns the wrong value.", "I would like to see an error here."):
            with self.subTest(text=text):
                self.assertIsNone(_CLAIM_RE.search(text))

    def test_a_claim_in_the_text_stops_the_work(self):
        self.issue_body = "x is wrong. I would like to implement a fix."
        text, prompts = self._run(lambda d: None)
        self.assertIn('somebody offers to do it ("I would like to implement")', text)
        self.assertEqual(prompts, [])

    def test_a_large_patch_says_so(self):
        text, _ = self._run(lambda d: (d / "b.py").write_text("y\n" * 400))
        self.assertIn("over the limit", text)

    def test_the_worker_has_no_network_and_cannot_escalate(self):
        cmd = CodexWorker(offline=True)._build_command("t", "/w", "workspace-write")
        self.assertNotIn("--approve-for-me", cmd)
        self.assertIn("sandbox_workspace_write.network_access=false", cmd)
        self.assertIn('approval_policy="never"', cmd)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(nexus_tick._external_issue_runner(f"{tmp}/a.db")._worker.offline)


class InitiativeTests(unittest.TestCase):
    def setUp(self):
        self.fx = InitiativeFixture()
        self.created, self.proposed, self.comments, self.runs = [], [], [], []
        self.budget = None
        self.ready, self.tried, self.submitted, self.closed = True, [], [], []

    def _tick(self, issues=(), planner=None):
        svc = self.fx.service(
            issue_lister=lambda: [dict(i) for i in issues], planner=planner,
            issue_creator=lambda t, b: self.created.append((t, b)) or 901,
            proposal_creator=lambda t, b: self.proposed.append((t, b)),
            eu_candidate_reader=lambda: "- acme/widget#7",
            external_issue_runner=SimpleNamespace(
                run=lambda n, t, b: self.runs.append(n) or ExternalResult(self.ready, "patch ready"),
                submit=lambda n: self.submitted.append(n) or (True, "opened"),
                tried=lambda: self.tried),
            issue_closer=lambda n, t: self.closed.append((n, t)),
            issue_commenter=lambda n, t: self.comments.append((n, t)),
            proposal_releaser=lambda n, t: self.fail("only the owner releases it"),
        )
        self.addCleanup(svc.close)
        svc.daily_budget = self.budget
        self.svc = svc
        return svc.tick()

    def _issue(self, labels=()):
        return {"number": 40, "title": "Fix crash", "author": {"login": "tire0011"},
                "labels": [{"name": name} for name in labels], "createdAt": "2020-01-01T00:00:00+00:00",
                "body": f"{BODY}\n\n---\n{EXTERNAL_ISSUE_MARK}: x\n{PLANNER_PROPOSAL_MARK}.", "comments": []}

    def test_an_external_issue_is_opened_without_a_release(self):
        self._tick(planner=StubPlanner(title="Fix acme/widget#7", body="Target: acme/widget#7\nClear."))
        self.assertEqual(self.proposed, [])
        [(title, body)] = self.created
        self.assertNotIn("widget#7", title)
        self.assertEqual(parse_target(body), ("acme/widget", 7))
        self.assertIn(EXTERNAL_ISSUE_MARK, body)

    def test_an_unreleased_one_is_neither_run_nor_joined_by_a_second(self):
        planner = StubPlanner(title="Another", body="Target: acme/other#8\nClear.")
        self._tick([self._issue(["proposal"])], planner)
        self.assertIn("already open", planner.kwargs["eu_candidates"])
        self.assertEqual((self.runs, self.proposed, self.created), ([], [], []))

    def test_it_comes_before_own_work_and_the_budget(self):
        own = {**self._issue(), "number": 41, "body": "Own work."}
        self.fx.controller = SimpleNamespace(handle_issue=lambda *a, **k: self.fail("own work came first"))
        self.budget = 1
        self.fx.service().close()
        self._tick([own, self._issue()])
        self.assertEqual(self.runs, [40])

    def test_the_search_runs_three_times_a_day_although_own_work_is_open(self):
        own = {**self._issue(), "number": 41, "body": "Own work."}
        self.fx.controller = SimpleNamespace(handle_issue=lambda *a, **k: None)
        planner = StubPlanner(title="Fix it", body="Target: acme/widget#7\nClear.")
        self._tick([own], planner)
        self.assertEqual(len(self.created), 1)
        self.assertIn("acme/widget#7", self.created[0][1])
        for tick in range(5):
            self.svc._external_step(f"t{tick}")
        self.assertEqual(len(self.created), 3)
        # Late searches of yesterday do not use up today's.
        self.svc._conn.execute(
            "UPDATE nexus_initiative_log SET created_at = ? WHERE decision = 'external_search'",
            ((datetime.now(timezone.utc) - timedelta(days=1)).replace(hour=23, minute=59).isoformat(),))
        self.svc._external_step("next day")
        self.assertEqual(len(self.created), 4)

    def test_a_released_one_runs_and_waits_with_the_result(self):
        self.fx.controller = SimpleNamespace(handle_issue=lambda *a, **k: self.fail("controller must not run"))
        self._tick([self._issue()])
        self.assertEqual(self.runs, [40])
        [(number, text)] = self.comments
        self.assertEqual(number, 40)
        self.assertTrue(text.startswith(f"{WAITING_MARKER}\npatch ready"))
        self.assertEqual(self.closed, [])

    def test_an_unusable_result_closes_the_issue_and_frees_the_place(self):
        self.ready = False
        self._tick([self._issue()])
        self.assertEqual((self.closed, self.comments), ([(40, "patch ready")], []))

    def test_only_the_label_submits_a_finished_patch(self):
        waiting = {"body": f"{WAITING_MARKER}\npatch", "author": {"login": "tire0011"},
                   "createdAt": "2020-01-02T00:00:00Z"}
        self._tick([{**self._issue(), "comments": [waiting]}])
        self.assertEqual((self.submitted, self.runs), ([], []))
        self._tick([{**self._issue(["submit"]), "comments": [waiting]}])
        self.assertEqual((self.submitted, self.runs, self.closed), ([40], [], [(40, "opened")]))

    def test_an_issue_tried_before_is_not_taken_again(self):
        self.tried = ["acme/widget#7"]
        planner = StubPlanner(title="Fix it", body="Target: acme/widget#7\nClear.")
        self._tick(planner=planner)
        self.assertIn("ALREADY TRIED", planner.kwargs["eu_candidates"])
        self.assertEqual(self.created, [])

    def test_the_prompt_asks_for_a_target(self):
        self.assertIn("Target: owner/repo#123", planning_prompt([], idle=True, eu_candidates="x"))


class WideReportTests(unittest.TestCase):
    reviewed: list = []
    pages: dict = {}

    def test_the_planner_reads_what_people_wrote(self):
        # 2026-12-23: two people had offered to fix a "solvable" issue, and the
        # best one was filed as "unclear".
        card = lambda number, status: {"repository": "acme/widget", "issue_number": number,  # noqa: E731
                                       "solvability": {"status": status}}
        self.reviewed = [card(1, "unclear"), card(2, "solvable"), card(3, "excluded"), card(4, "solvable"),
                         {"repository": "acme/widget", "issue_number": 5, "solvability": None}]
        issue = {"title": "Crash", "state": "open", "body": "It\nbreaks", "comments": 1, "assignees": []}
        comment = {"user": {"login": "bob"}, "author_association": "NONE", "body": "I will fix this"}
        self.pages = {"repos/acme/widget/issues/1": {**issue, "comments": 0},
                      "repos/acme/widget/issues/2": issue,
                      "repos/acme/widget/issues/2/comments?per_page=100": [comment]}
        with self._api([self._artifact(1, 22)]):
            text = nexus_tick._read_eu_wide_report(".")
        self.assertLess(text.index("widget#2"), text.index("widget#1"))
        self.assertIn("It breaks", text)
        self.assertIn("bob (NONE", text)
        self.assertIn("I will fix this", text)
        self.assertFalse([p for p in self.paths if p.endswith(("issues/3", "issues/5"))])
        prompt = planning_prompt([], idle=True, eu_candidates=text)
        self.assertIn("already offered to work on it", prompt)

    def test_a_condition_late_in_a_long_issue_reaches_the_planner(self):
        # 2026-12-28, #1339: "needs a benchmark per task before rollout" stood
        # behind the first 800 characters, so a patch was built for nothing.
        late = "word " * 500 + "It needs a benchmark (mAP, speed, memory) per task before rollout."
        self.reviewed = [{"repository": "acme/widget", "issue_number": n, "solvability": {"status": "solvable"}}
                         for n in range(1, 13)]
        self.pages = {f"repos/acme/widget/issues/{n}": {"title": "Slow", "state": "open", "body": late, "comments": 0}
                      for n in range(1, 12)}
        self.pages["repos/acme/widget/issues/12"] = {"title": "Long", "state": "open", "body": "x" * 5000, "comments": 0}
        with self._api([self._artifact(1, 22)]):
            text = nexus_tick._read_eu_wide_report(".")
        prompt = planning_prompt([], idle=True, eu_candidates=text)
        self.assertEqual(prompt.count("per task before rollout."), 11)
        self.assertIn("[cut, 1000 more characters]", prompt)
        self.assertIn("GPU benchmarks", prompt.split("EU RESEARCH CANDIDATES (from")[0])

    def _api(self, artifacts):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("OPPORTUNITIES.md", "- kyutai-labs/moshi")
            archive.writestr("opportunities.json", json.dumps({"all_reviewed": self.reviewed}))
        self.paths = []

        def run(argv, **kwargs):
            self.paths.append(argv[2])
            if argv[2] in self.pages:
                return subprocess.CompletedProcess(argv, 0, json.dumps(self.pages[argv[2]]).encode(), b"")
            if "/issues/" in argv[2]:
                return subprocess.CompletedProcess(argv, 1, b"", b"HTTP 404")
            out = data.getvalue() if argv[2].endswith("/zip") else json.dumps({"artifacts": artifacts}).encode()
            return subprocess.CompletedProcess(argv, 0, out, b"")

        return mock.patch.object(nexus_tick.subprocess, "run", run)

    def _artifact(self, number, day, branch="main", expired=False):
        return {"id": number, "created_at": f"2026-12-{day}T00:00:00Z", "expired": expired,
                "workflow_run": {"head_branch": branch}}

    def test_the_newest_report_of_main_is_read(self):
        with self._api([self._artifact(1, 15), self._artifact(2, 22), self._artifact(3, 23, "nexus/x"),
                        self._artifact(4, 24, expired=True)]):
            text = nexus_tick._read_eu_wide_report(".")
        self.assertIn("kyutai-labs/moshi", text)
        self.assertTrue(any(p.endswith("/2/zip") for p in self.paths))

    def test_without_it_the_committed_results_still_count(self):
        page = mock.MagicMock()
        page.__enter__.return_value.read.return_value = b"committed"
        with self._api([]), mock.patch.object(nexus_tick.urllib.request, "urlopen", return_value=page):
            self.assertIn("committed", nexus_tick._read_eu_candidates("."))


if __name__ == "__main__":
    unittest.main()
