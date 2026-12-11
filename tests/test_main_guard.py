"""A Nexus merge that turned main red is reverted - after one CI re-run (#1022)."""

from __future__ import annotations

import json
import subprocess
import unittest

from modules.main_guard import guard_main


class FakeRunner:
    def __init__(self, message, conclusion="failure", fail_on=None):
        self.message, self.conclusion, self.fail_on = message, conclusion, fail_on
        self.calls = []

    def __call__(self, argv, **_kwargs):
        self.calls.append(argv)
        out, code = "", 0
        if argv[:2] == ["gh", "api"] and argv[2].endswith("commits/main"):
            out = json.dumps({"sha": "abc123", "commit": {"message": self.message}})
        elif argv[:2] == ["gh", "api"]:
            out = json.dumps({"workflow_runs": [
                {"head_sha": "abc123", "status": "completed", "conclusion": self.conclusion}
            ]})
        if self.fail_on and argv[:2] == self.fail_on:
            code = 1
        return subprocess.CompletedProcess(argv, code, out, "")

    def ran(self, *prefix):
        return any(c[: len(prefix)] == list(prefix) for c in self.calls)


NEXUS = "Do something (#410)\n\nCloses #410\n\nNexus-Experiment: 58cb72de"


class MainGuardTests(unittest.TestCase):
    def test_red_nexus_merge_is_reverted_and_its_issue_reopened(self):
        runner = FakeRunner(NEXUS)
        message = guard_main("/repo", runner=runner)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertTrue(runner.ran("git", "revert", "--no-edit", "abc123"))
        self.assertTrue(runner.ran("gh", "issue", "reopen", "410"))

    def test_the_revert_lands_through_a_pull_request_never_a_direct_push(self):
        runner = FakeRunner(NEXUS)
        guard_main("/repo", runner=runner)
        pushes = [c for c in runner.calls if c[:2] == ["git", "push"]]
        self.assertEqual(pushes, [["git", "push", "--force", "origin", "HEAD:refs/heads/nexus/revert-abc123"]])
        self.assertTrue(runner.ran("gh", "pr", "create", "--base", "main", "--head", "nexus/revert-abc123"))
        self.assertTrue(runner.ran("gh", "pr", "merge", "nexus/revert-abc123", "--squash"))
        order = [c[:3] for c in runner.calls]
        self.assertLess(order.index(["gh", "pr", "create"]), order.index(["gh", "pr", "merge"]))

    def test_a_failed_pr_merge_is_reported_and_the_issue_stays_closed(self):
        runner = FakeRunner(NEXUS, fail_on=["gh", "pr"])
        self.assertIn("automatic revert failed", guard_main("/repo", runner=runner))
        self.assertFalse(runner.ran("gh", "issue", "reopen"))

    def test_green_main_is_left_alone(self):
        runner = FakeRunner(NEXUS, conclusion="success")
        self.assertIsNone(guard_main("/repo", runner=runner))
        self.assertFalse(runner.ran("git", "revert"))

    def test_a_human_commit_is_never_reverted(self):
        runner = FakeRunner("Human fix (#466)")
        self.assertIsNone(guard_main("/repo", runner=runner))
        self.assertFalse(runner.ran("git", "revert"))

    def test_a_failed_revert_is_reported(self):
        runner = FakeRunner(NEXUS, fail_on=["git", "push"])
        self.assertIn("automatic revert failed", guard_main("/repo", runner=runner))
        self.assertFalse(runner.ran("gh", "issue", "reopen"))


FLAKY_LOG = "FAILED tests/test_concurrent.py::test_hook_once - assert 1 == 2\n"
OTHER_LOG = "FAILED tests/test_other.py::test_something - assert False\n"


class CIRerunRunner:
    """Fake runner with one re-runnable CI run (id 555, jobs 1001/1002 by attempt)."""

    def __init__(self, message, *, original_log, rerun_log, rerun_conclusion):
        self.message = message
        self.logs = {1001: original_log, 1002: rerun_log}
        self.rerun_conclusion = rerun_conclusion
        self.calls = []
        self.rerun_count = 0
        self._rerun_done = False

    def _run_payload(self):
        if self._rerun_done:
            return {"id": 555, "head_sha": "abc123", "status": "completed",
                    "conclusion": self.rerun_conclusion, "run_attempt": 2}
        return {"id": 555, "head_sha": "abc123", "status": "completed",
                "conclusion": "failure", "run_attempt": 1}

    def __call__(self, argv, **_kwargs):
        self.calls.append(argv)
        out = ""
        if argv[:2] == ["gh", "api"] and argv[2] == "-X":
            self.rerun_count += 1
            self._rerun_done = True
            out = "{}"
        elif argv[:2] == ["gh", "api"]:
            path = argv[2]
            if path.endswith("commits/main"):
                out = json.dumps({"sha": "abc123", "commit": {"message": self.message}})
            elif "/actions/jobs/" in path and path.endswith("/logs"):
                job_id = int(path.split("/actions/jobs/")[1].split("/")[0])
                out = self.logs.get(job_id, "")
            elif "/actions/runs/" in path and "/jobs" in path:
                jobs = [{"id": 1001, "run_attempt": 1, "conclusion": "failure"}]
                if self._rerun_done:
                    conclusion = "failure" if self.rerun_conclusion == "failure" else "success"
                    jobs.append({"id": 1002, "run_attempt": 2, "conclusion": conclusion})
                out = json.dumps({"jobs": jobs})
            elif "/actions/runs/" in path:
                out = json.dumps(self._run_payload())
            else:
                out = json.dumps({"workflow_runs": [self._run_payload()]})
        return subprocess.CompletedProcess(argv, 0, out, "")

    def ran(self, *prefix):
        return any(c[: len(prefix)] == list(prefix) for c in self.calls)


class MainGuardRerunTests(unittest.TestCase):
    def test_rerun_passes_keeps_the_merge_and_logs_flaky_main_ci(self):
        runner = CIRerunRunner(NEXUS, original_log=FLAKY_LOG, rerun_log="", rerun_conclusion="success")
        with self.assertLogs("modules.main_guard", level="WARNING") as logs:
            message = guard_main("/repo", runner=runner, rerun_poll_seconds=0.01)
        self.assertIsNone(message)
        self.assertFalse(runner.ran("git", "revert"))
        self.assertEqual(runner.rerun_count, 1)
        self.assertTrue(
            any("flaky_main_ci" in line and "tests/test_concurrent.py::test_hook_once" in line
                for line in logs.output),
            logs.output,
        )

    def test_rerun_fails_with_the_same_test_reverts(self):
        runner = CIRerunRunner(NEXUS, original_log=FLAKY_LOG, rerun_log=FLAKY_LOG,
                               rerun_conclusion="failure")
        message = guard_main("/repo", runner=runner, rerun_poll_seconds=0.01)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertTrue(runner.ran("git", "revert", "--no-edit", "abc123"))
        self.assertEqual(runner.rerun_count, 1)

    def test_rerun_fails_with_a_different_test_keeps_the_merge(self):
        runner = CIRerunRunner(NEXUS, original_log=FLAKY_LOG, rerun_log=OTHER_LOG,
                               rerun_conclusion="failure")
        message = guard_main("/repo", runner=runner, rerun_poll_seconds=0.01)
        self.assertIsNone(message)
        self.assertFalse(runner.ran("git", "revert"))
        self.assertEqual(runner.rerun_count, 1)

    def test_never_reruns_more_than_once_per_merge(self):
        runner = CIRerunRunner(NEXUS, original_log=FLAKY_LOG, rerun_log=OTHER_LOG,
                               rerun_conclusion="failure")
        guard_main("/repo", runner=runner, rerun_poll_seconds=0.01)
        # Next tick, same red main: compared, not re-run again, still kept.
        message = guard_main("/repo", runner=runner, rerun_poll_seconds=0.01)
        self.assertIsNone(message)
        self.assertEqual(runner.rerun_count, 1)
        self.assertFalse(runner.ran("git", "revert"))


if __name__ == "__main__":
    unittest.main()
