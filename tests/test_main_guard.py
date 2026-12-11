"""A Nexus merge that turned main red is reverted - only after one confirmed CI re-run (#1022).

Every revert must be confirmed by a single ``rerun-failed-jobs`` whose attempt 2
completed and failed with at least one of the original attempt's ``FAILED tests/...``
names. Unresolved paths keep the merge; a passing re-run records a durable
``flaky_main_ci`` event naming the flaky test(s).
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import tempfile
import unittest

from modules.main_guard import FLAKY_MAIN_CI_EVENT, guard_main

NEXUS = "Do something (#410)\n\nCloses #410\n\nNexus-Experiment: 58cb72de"
SHA = "abc123de56"
MOVED_SHA = "fff999000111"
FLAKY_LOG = "FAILED tests/test_concurrent.py::test_hook_once - assert 1 == 2\n"
OTHER_LOG = "FAILED tests/test_other.py::test_something - assert False\n"


class GitHubFake:
    """Scriptable fake for the gh/git commands the main guard runs."""

    def __init__(self, message=NEXUS, sha=SHA, fail_on=None):
        self.fail_on = fail_on
        self.sha = sha
        self.tip_sha = sha  # tests may move the tip after the first lookup
        self.message = message
        self.runs = {}  # run_id -> payload
        self.run_order = []  # listing order
        self.jobs = {}  # run_id -> [job dicts]
        self.logs = {}  # job_id -> stdout
        self.log_failures = set()  # job_ids whose log request exits 1
        self.rerun_calls = []
        self.rerun_ok = True
        # "instant": the POST completes attempt 2 immediately;
        # "stall": the POST starts attempt 2 but leaves it in_progress.
        self.rerun_behavior = "instant"
        self.rerun_conclusion = "success"
        self.rerun_log = ""
        self.fetch_queues = {}  # run_id -> [payloads returned before the current state]
        self.fail_jobs_listing = False
        self.calls = []
        self._tip_calls = 0

    def add_run(self, run_id, *, attempt=1, status="completed", conclusion="failure", head_sha=None):
        payload = {"id": run_id, "head_sha": head_sha or self.sha, "status": status,
                   "conclusion": conclusion, "run_attempt": attempt}
        self.runs[run_id] = payload
        self.run_order.append(run_id)
        return payload

    def add_job(self, run_id, job_id, *, attempt=1, conclusion="failure", log=""):
        self.jobs.setdefault(run_id, []).append(
            {"id": job_id, "run_attempt": attempt, "conclusion": conclusion})
        self.logs[job_id] = log

    def complete_rerun(self, run_id, *, conclusion, attempt=2, job_id=None, log=""):
        run = self.runs[run_id]
        run["run_attempt"] = attempt
        run["status"] = "completed"
        run["conclusion"] = conclusion
        if job_id is not None:
            self.add_job(run_id, job_id, attempt=attempt,
                         conclusion="failure" if conclusion == "failure" else "success", log=log)

    def __call__(self, argv, **_kwargs):
        argv = list(argv)
        self.calls.append(argv)
        if self.fail_on and argv[: len(self.fail_on)] == list(self.fail_on):
            return subprocess.CompletedProcess(argv, 1, "", "forced failure")
        if argv[:2] == ["gh", "api"] and argv[2] == "-X":
            run_id = int(argv[4].split("/actions/runs/")[1].split("/")[0])
            self.rerun_calls.append(run_id)
            if not self.rerun_ok:
                return subprocess.CompletedProcess(argv, 1, "", "rerun request rejected")
            run = self.runs[run_id]
            if self.rerun_behavior == "instant":
                run["run_attempt"] = 2
                run["status"] = "completed"
                run["conclusion"] = self.rerun_conclusion
                self.add_job(run_id, 9000 + run_id, attempt=2,
                             conclusion="failure" if self.rerun_conclusion == "failure" else "success",
                             log=self.rerun_log)
            elif self.rerun_behavior == "stall":
                run["run_attempt"] = 2
                run["status"] = "in_progress"
                run["conclusion"] = None
            return subprocess.CompletedProcess(argv, 0, "{}", "")
        if argv[:2] == ["gh", "api"]:
            path = argv[2]
            if path.endswith("commits/main"):
                self._tip_calls += 1
                sha = self.sha if self._tip_calls == 1 else self.tip_sha
                return self._json(argv, {"sha": sha, "commit": {"message": self.message}})
            if "/actions/workflows/" in path and "/runs?" in path:
                head_sha = dict(p.split("=") for p in path.split("?")[1].split("&"))["head_sha"]
                runs = [self.runs[r] for r in self.run_order if self.runs[r]["head_sha"] == head_sha]
                return self._json(argv, {"workflow_runs": runs})
            if "/actions/runs/" in path and "/jobs" in path:
                if self.fail_jobs_listing:
                    return subprocess.CompletedProcess(argv, 1, "", "jobs listing failed")
                run_id = int(path.split("/actions/runs/")[1].split("/")[0])
                query = path.split("?")[1] if "?" in path else ""
                params = dict(p.split("=") for p in query.split("&")) if query else {}
                page = int(params.get("page", "1"))
                jobs = self.jobs.get(run_id, [])
                start = (page - 1) * 100
                return self._json(argv, {"jobs": jobs[start:start + 100]})
            if "/actions/runs/" in path:
                run_id = int(path.rstrip("/").split("/actions/runs/")[1])
                queue = self.fetch_queues.get(run_id)
                if queue:
                    return self._json(argv, queue.pop(0))
                return self._json(argv, self.runs[run_id])
            if "/actions/jobs/" in path and path.endswith("/logs"):
                job_id = int(path.split("/actions/jobs/")[1].split("/")[0])
                if job_id in self.log_failures:
                    return subprocess.CompletedProcess(argv, 1, "", "log unavailable")
                return subprocess.CompletedProcess(argv, 0, self.logs.get(job_id, ""), "")
            return subprocess.CompletedProcess(argv, 1, "", f"unexpected gh api path: {path}")
        return subprocess.CompletedProcess(argv, 0, "", "")

    def _json(self, argv, payload):
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    def ran(self, *prefix):
        return any(c[: len(prefix)] == list(prefix) for c in self.calls)


class FakeClock:
    """Deterministic stand-in for ``time.monotonic``/``time.sleep``.

    ``sleep`` advances the clock by exactly the requested seconds, so the
    number of polls in a wait is computed from the configured
    ``rerun_wait_seconds``/``rerun_poll_seconds`` - never from wall time. The
    timing check re-runs this suite under injected clock drift; a test whose
    deadline comes from the real clock would behave differently there.
    """

    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class GuardTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = os.path.join(self.tmp.name, "test.db")
        self.clock = FakeClock()

    def guard(self, runner, **kwargs):
        kwargs.setdefault("db_path", self.db_path)
        kwargs.setdefault("rerun_wait_seconds", 0.05)
        kwargs.setdefault("rerun_poll_seconds", 0.01)
        kwargs.setdefault("clock", self.clock)
        kwargs.setdefault("sleep", self.clock.sleep)
        return guard_main("/repo", runner=runner, **kwargs)

    def flaky_events(self):
        conn = sqlite3.connect(self.db_path)
        try:
            return conn.execute(
                "SELECT event, entity_id, message FROM activity_log WHERE event = ? ORDER BY id",
                (FLAKY_MAIN_CI_EVENT,),
            ).fetchall()
        finally:
            conn.close()

    def decision(self, sha=SHA):
        conn = sqlite3.connect(self.db_path)
        try:
            return conn.execute(
                "SELECT run_id, original_tests, rerun_requested, decided, decision "
                "FROM main_guard_decisions WHERE sha = ?",
                (sha,),
            ).fetchone()
        finally:
            conn.close()


def red_run(fake, run_id=555, log=FLAKY_LOG):
    fake.add_run(run_id)
    fake.add_job(run_id, 1000 + run_id, attempt=1, conclusion="failure", log=log)


class LegacySafeguardTests(GuardTestCase):
    def test_green_main_is_left_alone(self):
        fake = GitHubFake()
        fake.add_run(555, conclusion="success")
        self.assertIsNone(self.guard(fake))
        self.assertFalse(fake.ran("git", "revert"))
        self.assertEqual(fake.rerun_calls, [])

    def test_a_human_commit_is_never_reverted(self):
        fake = GitHubFake("Human fix (#466)")
        red_run(fake)
        self.assertIsNone(self.guard(fake))
        self.assertFalse(fake.ran("git", "revert"))
        self.assertEqual(fake.rerun_calls, [])

    def test_the_revert_lands_through_a_pull_request_never_a_direct_push(self):
        fake = GitHubFake()
        red_run(fake)
        fake.rerun_conclusion = "failure"
        fake.rerun_log = FLAKY_LOG
        message = self.guard(fake)
        self.assertIn("Reverted Nexus merge abc123de", message)
        pushes = [c for c in fake.calls if c[:2] == ["git", "push"]]
        self.assertEqual(pushes, [["git", "push", "--force", "origin",
                                   "HEAD:refs/heads/nexus/revert-abc123de"]])
        self.assertTrue(fake.ran("gh", "pr", "create", "--base", "main", "--head", "nexus/revert-abc123de"))
        self.assertTrue(fake.ran("gh", "pr", "merge", "nexus/revert-abc123de", "--squash"))
        order = [c[:3] for c in fake.calls]
        self.assertLess(order.index(["gh", "pr", "create"]), order.index(["gh", "pr", "merge"]))

    def test_a_failed_pr_merge_is_reported_and_the_issue_stays_closed(self):
        fake = GitHubFake(fail_on=["gh", "pr"])
        red_run(fake)
        fake.rerun_conclusion = "failure"
        fake.rerun_log = FLAKY_LOG
        self.assertIn("automatic revert failed", self.guard(fake))
        self.assertFalse(fake.ran("gh", "issue", "reopen"))

    def test_a_failed_revert_is_reported(self):
        fake = GitHubFake(fail_on=["git", "push"])
        red_run(fake)
        fake.rerun_conclusion = "failure"
        fake.rerun_log = FLAKY_LOG
        self.assertIn("automatic revert failed", self.guard(fake))
        self.assertFalse(fake.ran("gh", "issue", "reopen"))


class RerunDecisionTests(GuardTestCase):
    def setUp(self):
        super().setUp()
        self.fake = GitHubFake()
        red_run(self.fake)

    def test_rerun_passes_keeps_the_merge_and_records_a_durable_flaky_event(self):
        self.fake.rerun_conclusion = "success"
        with self.assertLogs("modules.main_guard", level="WARNING") as logs:
            message = self.guard(self.fake)
        self.assertIsNone(message)
        self.assertFalse(self.fake.ran("git", "revert"))
        self.assertEqual(self.fake.rerun_calls, [555])
        events = self.flaky_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][1], SHA)
        self.assertIn("tests/test_concurrent.py::test_hook_once", events[0][2])
        self.assertTrue(any(FLAKY_MAIN_CI_EVENT in line for line in logs.output))
        row = self.decision()
        self.assertEqual((row[3], row[4]), (1, "flaky"))

    def test_rerun_fails_with_the_same_test_reverts_and_reopens_the_issue(self):
        self.fake.rerun_conclusion = "failure"
        self.fake.rerun_log = FLAKY_LOG
        message = self.guard(self.fake)
        self.assertIn("Reverted Nexus merge abc123de", message)
        self.assertTrue(self.fake.ran("git", "revert", "--no-edit", SHA))
        self.assertTrue(self.fake.ran("gh", "issue", "reopen", "410"))
        self.assertEqual(self.fake.rerun_calls, [555])
        self.assertEqual(self.flaky_events(), [])
        self.assertEqual(self.decision()[4], "revert_confirmed")

    def test_rerun_fails_with_a_different_test_keeps_the_merge(self):
        self.fake.rerun_conclusion = "failure"
        self.fake.rerun_log = OTHER_LOG
        message = self.guard(self.fake)
        self.assertIsNone(message)
        self.assertFalse(self.fake.ran("git", "revert"))
        self.assertEqual(self.fake.rerun_calls, [555])
        self.assertEqual(self.flaky_events(), [])

    def test_never_reruns_more_than_once_per_merge_sha_across_workflow_runs(self):
        # Two failed workflow runs for the same merge SHA, and the listing order
        # changes between ticks while the re-run is pending: only one re-run may
        # ever be requested for the merge, tracked by SHA, not by run id.
        red_run(self.fake, run_id=556)
        self.fake.rerun_behavior = "stall"
        self.assertIsNone(self.guard(self.fake))
        self.fake.run_order = [556, 555]  # the other failed run is now listed first
        self.assertIsNone(self.guard(self.fake))
        self.assertEqual(self.fake.rerun_calls, [555])
        self.fake.complete_rerun(555, conclusion="success", job_id=1002, log="")
        self.assertIsNone(self.guard(self.fake))
        self.assertEqual(self.fake.rerun_calls, [555])
        self.assertEqual(len(self.flaky_events()), 1)
        self.assertFalse(self.fake.ran("git", "revert"))

    def test_the_wait_ignores_the_original_completed_attempt(self):
        # While GitHub has not transitioned the run yet, the first poll still
        # reports the original completed attempt 1; the wait must keep polling
        # until attempt 2 completes. Accepting attempt 1 would revert here.
        self.fake.rerun_conclusion = "success"
        attempt_one = dict(self.fake.runs[555])
        self.fake.fetch_queues[555] = [attempt_one]
        message = self.guard(self.fake)
        self.assertIsNone(message)
        self.assertFalse(self.fake.ran("git", "revert"))
        self.assertEqual(len(self.flaky_events()), 1)

    def test_a_rerun_still_running_is_persisted_and_a_later_tick_logs_flaky_main_ci(self):
        # The re-run is still in progress when the bounded wait ends: no revert,
        # the pending decision (with the original test names) is persisted.
        self.fake.rerun_behavior = "stall"
        self.assertIsNone(self.guard(self.fake))
        self.assertFalse(self.fake.ran("git", "revert"))
        self.assertEqual(self.fake.rerun_calls, [555])
        row = self.decision()
        self.assertEqual((row[2], row[3]), (1, 0))  # rerun requested, undecided
        self.assertIn("tests/test_concurrent.py::test_hook_once", row[1])
        self.assertEqual(self.flaky_events(), [])
        # A later tick (after a crash or restart) sees the re-run pass and records
        # the durable flaky_main_ci event naming the original flaky test.
        self.fake.complete_rerun(555, conclusion="success", job_id=1002, log="")
        self.assertIsNone(self.guard(self.fake))
        self.assertFalse(self.fake.ran("git", "revert"))
        self.assertEqual(self.fake.rerun_calls, [555])
        events = self.flaky_events()
        self.assertEqual(len(events), 1)
        self.assertIn("tests/test_concurrent.py::test_hook_once", events[0][2])

    def test_a_pending_rerun_that_later_fails_with_the_same_test_reverts(self):
        self.fake.rerun_behavior = "stall"
        self.assertIsNone(self.guard(self.fake))
        self.assertFalse(self.fake.ran("git", "revert"))
        self.fake.complete_rerun(555, conclusion="failure", job_id=1002, log=FLAKY_LOG)
        message = self.guard(self.fake)
        self.assertIn("Reverted Nexus merge abc123de", message)
        self.assertTrue(self.fake.ran("git", "revert", "--no-edit", SHA))
        self.assertEqual(self.fake.rerun_calls, [555])

    def test_a_missing_run_id_never_reverts(self):
        del self.fake.runs[555]["id"]
        message = self.guard(self.fake)
        self.assertIn("the merge is kept", message)
        self.assertFalse(self.fake.ran("git", "revert"))
        self.assertEqual(self.fake.rerun_calls, [])

    def test_a_failed_rerun_request_never_reverts_and_is_retried_next_tick(self):
        self.fake.rerun_ok = False
        message = self.guard(self.fake)
        self.assertIn("the merge is kept", message)
        self.assertFalse(self.fake.ran("git", "revert"))
        self.assertEqual(self.fake.rerun_calls, [555])
        self.assertEqual(self.decision()[2], 0)  # not marked: the re-run never started
        self.fake.rerun_ok = True
        self.fake.rerun_conclusion = "success"
        self.assertIsNone(self.guard(self.fake))
        self.assertFalse(self.fake.ran("git", "revert"))
        self.assertEqual(self.fake.rerun_calls, [555, 555])  # retried once the request succeeds
        self.assertEqual(len(self.flaky_events()), 1)

    def test_a_lookup_error_during_the_decision_never_reverts(self):
        self.fake.fail_jobs_listing = True
        message = self.guard(self.fake)
        self.assertIn("the merge is kept", message)
        self.assertFalse(self.fake.ran("git", "revert"))

    def test_no_original_test_names_never_reverts(self):
        self.fake.logs[1555] = ""
        message = self.guard(self.fake)
        self.assertIn("the merge is kept", message)
        self.assertFalse(self.fake.ran("git", "revert"))
        self.assertEqual(self.fake.rerun_calls, [])  # no re-run without an original baseline
        self.assertEqual(self.flaky_events(), [])

    def test_an_unavailable_job_log_never_reverts(self):
        self.fake.log_failures.add(1555)
        message = self.guard(self.fake)
        self.assertIn("the merge is kept", message)
        self.assertFalse(self.fake.ran("git", "revert"))
        self.assertEqual(self.fake.rerun_calls, [])

    def test_failed_jobs_beyond_the_first_page_are_found(self):
        for i in range(100):
            self.fake.add_job(555, 2000 + i, attempt=1, conclusion="success", log="")
        self.fake.add_job(555, 2100, attempt=1, conclusion="failure", log=FLAKY_LOG)
        self.fake.rerun_conclusion = "failure"
        self.fake.rerun_log = FLAKY_LOG
        message = self.guard(self.fake)
        self.assertIn("Reverted Nexus merge abc123de", message)
        self.assertIn("tests/test_concurrent.py::test_hook_once", self.decision()[1])

    def test_an_attempt_three_run_is_compared_with_attempt_three_tests(self):
        # The run is already on attempt 3: its conclusion must be compared with
        # attempt 3's logs, not attempt 2's (which shares the original test).
        run = self.fake.runs[555]
        run["run_attempt"] = 3
        self.fake.add_job(555, 1002, attempt=2, conclusion="failure", log=FLAKY_LOG)
        self.fake.add_job(555, 1003, attempt=3, conclusion="failure", log=OTHER_LOG)
        message = self.guard(self.fake)
        self.assertIsNone(message)
        self.assertFalse(self.fake.ran("git", "revert"))
        self.assertEqual(self.fake.rerun_calls, [])  # never re-run again

    def test_an_attempt_three_run_sharing_the_original_test_reverts(self):
        run = self.fake.runs[555]
        run["run_attempt"] = 3
        self.fake.add_job(555, 1003, attempt=3, conclusion="failure", log=FLAKY_LOG)
        message = self.guard(self.fake)
        self.assertIn("Reverted Nexus merge abc123de", message)
        self.assertEqual(self.fake.rerun_calls, [])

    def test_a_merge_that_is_no_longer_the_tip_is_not_reverted(self):
        self.fake.rerun_conclusion = "failure"
        self.fake.rerun_log = FLAKY_LOG
        self.fake.tip_sha = MOVED_SHA  # main moved on while the re-run was checked
        message = self.guard(self.fake)
        self.assertIn("not reverting", message)
        self.assertFalse(self.fake.ran("git", "revert"))
        self.assertEqual(self.fake.rerun_calls, [555])

    def test_a_flaky_event_is_recorded_only_once_when_the_tick_runs_twice(self):
        self.fake.rerun_conclusion = "success"
        self.assertIsNone(self.guard(self.fake))
        self.assertIsNone(self.guard(self.fake))
        self.assertEqual(self.fake.rerun_calls, [555])
        self.assertEqual(len(self.flaky_events()), 1)
        self.assertFalse(self.fake.ran("git", "revert"))

    def test_an_unavailable_decision_store_never_reverts(self):
        blocker = os.path.join(self.tmp.name, "blocker")
        with open(blocker, "w") as handle:
            handle.write("not a directory")
        message = guard_main("/repo", runner=self.fake, db_path=os.path.join(blocker, "test.db"),
                             rerun_wait_seconds=0.05, rerun_poll_seconds=0.01)
        self.assertIsNone(message)
        self.assertFalse(self.fake.ran("git", "revert"))
        self.assertEqual(self.fake.rerun_calls, [])


if __name__ == "__main__":
    unittest.main()
