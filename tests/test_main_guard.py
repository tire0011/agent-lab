"""A Nexus merge that turned main red is reverted - only after one confirmed CI re-run (#1022).

A revert needs attempt 2 of the failed run (the single ``rerun-failed-jobs``) to
have completed and failed with at least one ``FAILED tests/...`` name of attempt 1.
The guard never waits inside the tick: each tick advances a decision persisted per
merge SHA. Unresolved paths keep the merge; a passing re-run records a durable
``flaky_main_ci`` event naming the flaky test(s).
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from unittest import mock

from modules import main_guard
from modules.github_work_tracking import failing_test_names_in_job_log
from modules.main_guard import FLAKY_MAIN_CI_EVENT, guard_main

NEXUS = "Do something (#410)\n\nCloses #410\n\nNexus-Experiment: 58cb72de"
SHA = "abc123de56"
FLAKY = "tests/test_concurrent.py::test_hook_once"
OTHER = "tests/test_other.py::test_something"


def gh_log(*tests, color=False):
    """A job log the way GitHub returns it: every line starts with a timestamp."""
    lines = ["﻿2026-12-10T12:34:50.0000000Z ##[group]Run python scripts/run_tests_ci.py",
             "2026-12-10T12:34:55.1234567Z ============ short test summary info ============"]
    for test in tests:
        text = f"FAILED {test} - assert 1 == 2"
        if color:
            text = f"\x1b[31m{text}\x1b[0m"
        lines.append(f"2026-12-10T12:34:56.1234567Z {text}")
    lines.append("2026-12-10T12:34:57.0000000Z ##[error]Process completed with exit code 1.")
    return "\n".join(lines) + "\n"


class Crash(BaseException):
    """Simulates the tick process dying mid-step (not caught by the guard)."""


class GitHubFake:
    """Scriptable fake of the gh/git commands; runs are modelled per attempt."""

    def __init__(self, message=NEXUS, sha=SHA):
        self.sha = sha
        self.tip_sha = sha
        self.message = message
        self.run_order = []
        self.attempts = {}  # run_id -> {n: {"status", "conclusion"}}
        self.jobs = {}  # (run_id, attempt) -> [job]
        self.logs = {}  # job_id -> log text
        self.log_failures = set()
        self.rerun_calls = []
        # "start": the POST starts attempt 2 (in_progress); "fail": rejected;
        # "fail_but_start": exits 1 although GitHub started attempt 2;
        # "crash_before"/"crash_after": the process dies around the POST.
        self.rerun_mode = "start"
        self.fail_on = None
        self.fail_paths = set()
        self.tip_error = False
        self.calls = []
        self._tip_calls = 0
        self._next_job = 1000

    # ---- scripting helpers
    def add_run(self, run_id, *, tests=(FLAKY,), conclusion="failure", log=None, no_id=False):
        self.run_order.append((run_id, no_id))
        self.attempts[run_id] = {1: {"status": "completed", "conclusion": conclusion}}
        self.add_job(run_id, 1, conclusion=conclusion, log=gh_log(*tests) if log is None else log)

    def add_job(self, run_id, attempt, *, conclusion, log=""):
        self._next_job += 1
        job_id = self._next_job
        self.jobs.setdefault((run_id, attempt), []).append({"id": job_id, "conclusion": conclusion})
        self.logs[job_id] = log
        return job_id

    def start_attempt(self, run_id, n=2):
        self.attempts[run_id][n] = {"status": "in_progress", "conclusion": None}

    def finish_attempt(self, run_id, n=2, *, conclusion, tests=(), log=None):
        self.attempts[run_id][n] = {"status": "completed", "conclusion": conclusion}
        self.add_job(run_id, n, conclusion="failure" if conclusion != "success" else "success",
                     log=gh_log(*tests) if log is None else log)

    def latest(self, run_id):
        n = max(self.attempts[run_id])
        return n, self.attempts[run_id][n]

    # ---- the runner
    def __call__(self, argv, **_kwargs):
        argv = list(argv)
        self.calls.append(argv)
        if self.fail_on and argv[: len(self.fail_on)] == list(self.fail_on):
            return subprocess.CompletedProcess(argv, 1, "", "forced failure")
        if argv[:3] == ["gh", "api", "-X"]:
            return self._rerun(argv)
        if argv[:2] == ["gh", "api"]:
            path = argv[2]
            if path in self.fail_paths:
                return subprocess.CompletedProcess(argv, 1, "", "HTTP 502")
            if path.endswith("commits/main"):
                self._tip_calls += 1
                if self._tip_calls > 1 and self.tip_error:
                    return subprocess.CompletedProcess(argv, 1, "", "HTTP 502")
                sha = self.sha if self._tip_calls == 1 else self.tip_sha
                return self._json(argv, {"sha": sha, "commit": {"message": self.message}})
            if "/actions/workflows/" in path:
                runs = []
                for run_id, no_id in self.run_order:
                    n, state = self.latest(run_id)
                    payload = {"head_sha": self.sha, "run_attempt": n, **state}
                    if not no_id:
                        payload["id"] = run_id
                    runs.append(payload)
                return self._json(argv, {"workflow_runs": runs})
            if "/actions/jobs/" in path and path.endswith("/logs"):
                job_id = int(path.split("/actions/jobs/")[1].split("/")[0])
                if job_id in self.log_failures:
                    return subprocess.CompletedProcess(argv, 1, "", "HTTP 404")
                return subprocess.CompletedProcess(argv, 0, self.logs.get(job_id, ""), "")
            if "/actions/runs/" in path:
                rest = path.split("/actions/runs/")[1]
                run_id = int(rest.split("/")[0].split("?")[0])
                if "/attempts/" in rest:
                    n = int(rest.split("/attempts/")[1].split("/")[0].split("?")[0])
                    if n not in self.attempts[run_id]:
                        return subprocess.CompletedProcess(argv, 1, "", "HTTP 404")
                    if "/jobs" in rest:
                        params = dict(p.split("=") for p in rest.split("?")[1].split("&"))
                        page, per_page = int(params["page"]), int(params["per_page"])
                        jobs = self.jobs.get((run_id, n), [])
                        return self._json(argv, {"total_count": len(jobs),
                                                 "jobs": jobs[(page - 1) * per_page: page * per_page]})
                    return self._json(argv, {"id": run_id, "run_attempt": n, **self.attempts[run_id][n]})
                n, state = self.latest(run_id)
                return self._json(argv, {"id": run_id, "run_attempt": n, **state})
        return subprocess.CompletedProcess(argv, 0, "", "")

    def _rerun(self, argv):
        run_id = int(argv[4].split("/actions/runs/")[1].split("/")[0])
        self.rerun_calls.append(run_id)
        n, state = self.latest(run_id)
        if state["status"] != "completed":
            return subprocess.CompletedProcess(argv, 1, "", "run is still in progress")
        if self.rerun_mode == "crash_before":
            raise Crash()
        if self.rerun_mode == "fail":
            return subprocess.CompletedProcess(argv, 1, "", "HTTP 500")
        self.start_attempt(run_id, n + 1)
        if self.rerun_mode == "crash_after":
            raise Crash()
        if self.rerun_mode == "fail_but_start":
            return subprocess.CompletedProcess(argv, 1, "", "timeout")
        return subprocess.CompletedProcess(argv, 0, "", "")

    @staticmethod
    def _json(argv, payload):
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    # ---- inspection
    def reverted(self):
        return any(c[:2] == ["git", "revert"] for c in self.calls)

    def revert_count(self):
        return sum(1 for c in self.calls if c[:2] == ["git", "revert"])

    def reopened(self):
        return any(c[:3] == ["gh", "issue", "reopen"] for c in self.calls)


class GuardTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = os.path.join(self.tmp.name, "runs.db")
        self.gh = GitHubFake()
        self.clock = 1_000_000.0

    def tick(self, gh=None):
        gh = gh or self.gh
        gh._tip_calls = 0  # each tick starts with a fresh tip lookup
        return guard_main(self.tmp.name, gh, db_path=self.db_path, now=lambda: self.clock)

    def flaky_events(self):
        conn = sqlite3.connect(self.db_path)
        try:
            return conn.execute(
                "SELECT entity_id, message FROM activity_log WHERE event = ?", (FLAKY_MAIN_CI_EVENT,)
            ).fetchall()
        finally:
            conn.close()

    def decision(self, sha=SHA):
        conn = sqlite3.connect(self.db_path)
        try:
            row = conn.execute("SELECT decision, rerun_posts, original_tests FROM main_guard_decisions "
                               "WHERE sha = ?", (sha,)).fetchone()
        finally:
            conn.close()
        return row


class ParserTests(unittest.TestCase):
    def test_timestamped_and_coloured_github_log_lines_are_parsed(self):
        log = gh_log(FLAKY, OTHER, color=True)
        self.assertEqual(failing_test_names_in_job_log(log), [FLAKY, OTHER])

    def test_a_log_without_failed_lines_has_no_names(self):
        self.assertEqual(failing_test_names_in_job_log(gh_log()), [])
        self.assertEqual(failing_test_names_in_job_log(None), [])


class LegacySafeguardTests(GuardTestCase):
    def test_green_main_is_left_alone(self):
        self.gh.add_run(1, tests=(), conclusion="success")
        self.assertIsNone(self.tick())
        self.assertEqual(self.gh.rerun_calls, [])
        self.assertFalse(self.gh.reverted())

    def test_a_human_commit_is_never_reverted(self):
        self.gh.message = "Human change"
        self.gh.add_run(1)
        self.assertIsNone(self.tick())
        self.assertEqual(self.gh.rerun_calls, [])
        self.assertFalse(self.gh.reverted())

    def test_the_revert_lands_through_a_pull_request_never_a_direct_push(self):
        self.gh.add_run(1)
        self.assertIsNone(self.tick())  # requests the re-run, does not wait
        self.gh.finish_attempt(1, conclusion="failure", tests=(FLAKY,))
        msg = self.tick()
        self.assertIn("Reverted Nexus merge", msg)
        pushes = [c for c in self.gh.calls if c[:2] == ["git", "push"]]
        self.assertEqual(len(pushes), 1)
        self.assertTrue(pushes[0][-1].startswith("HEAD:refs/heads/nexus/revert-"))
        self.assertTrue(any(c[:3] == ["gh", "pr", "create"] for c in self.gh.calls))
        self.assertTrue(any(c[:3] == ["gh", "pr", "merge"] for c in self.gh.calls))
        self.assertTrue(self.gh.reopened())
        self.assertEqual(self.decision()[0], "reverted")
        self.assertIsNone(self.tick())  # done: nothing more for this merge
        self.assertEqual(self.gh.revert_count(), 1)

    def test_a_failed_revert_is_reported_once_and_retried_on_a_later_tick(self):
        self.gh.add_run(1)
        self.tick()
        self.gh.finish_attempt(1, conclusion="failure", tests=(FLAKY,))
        self.gh.fail_on = ["gh", "pr", "merge"]
        self.assertIn("automatic revert failed", self.tick())
        self.assertFalse(self.gh.reopened())
        self.assertIsNone(self.tick())  # same failure: not reported again
        self.gh.fail_on = None
        self.assertIn("Reverted Nexus merge", self.tick())
        self.assertTrue(self.gh.reopened())


class RerunDecisionTests(GuardTestCase):
    def test_the_tick_never_waits_for_the_rerun(self):
        self.gh.add_run(1)
        with mock.patch("time.sleep", side_effect=AssertionError("the guard must not sleep")):
            self.assertIsNone(self.tick())
        self.assertEqual(self.gh.rerun_calls, [1])
        self.assertFalse(any("/attempts/2" in " ".join(c) for c in self.gh.calls))
        self.assertEqual(self.decision()[1], 1)

    def test_real_timestamped_logs_confirm_the_same_failure_and_revert(self):
        self.gh.add_run(1, log=gh_log(FLAKY, color=True))
        self.tick()
        self.assertEqual(json.loads(self.decision()[2]), [FLAKY])
        self.gh.finish_attempt(1, conclusion="failure", log=gh_log(FLAKY, OTHER))
        self.assertIn("Reverted Nexus merge", self.tick())
        self.assertTrue(self.gh.reopened())

    def test_a_passing_rerun_keeps_the_merge_and_records_a_named_flaky_event(self):
        self.gh.add_run(1, tests=(FLAKY, OTHER))
        self.tick()
        self.assertIsNone(self.tick())  # still in progress: nothing to report
        self.gh.finish_attempt(1, conclusion="success")
        msg = self.tick()
        self.assertIn(FLAKY_MAIN_CI_EVENT, msg)
        self.assertFalse(self.gh.reverted())
        events = self.flaky_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], SHA)
        self.assertIn(FLAKY, events[0][1])
        self.assertIn(OTHER, events[0][1])
        self.assertEqual(self.decision()[0], "flaky")
        # Running again records nothing twice and requests no second re-run.
        self.assertIsNone(self.tick())
        self.assertEqual(len(self.flaky_events()), 1)
        self.assertEqual(self.gh.rerun_calls, [1])

    def test_a_rerun_failing_on_different_tests_keeps_the_merge_and_reports_once(self):
        self.gh.add_run(1, tests=(FLAKY,))
        self.tick()
        self.gh.finish_attempt(1, conclusion="failure", tests=(OTHER,))
        msg = self.tick()
        self.assertIn("different tests", msg)
        self.assertFalse(self.gh.reverted())
        self.assertIsNone(self.tick())
        self.assertEqual(self.gh.rerun_calls, [1])

    def test_only_one_rerun_per_merge_sha_across_workflow_runs_and_ticks(self):
        self.gh.add_run(1)
        self.gh.add_run(2)
        self.tick()
        self.tick()
        self.gh.finish_attempt(1, conclusion="failure", tests=(OTHER,))
        self.tick()
        self.tick()
        self.assertEqual(self.gh.rerun_calls, [1])  # never run 2, never attempt 3

    def test_a_rerun_already_started_by_someone_else_is_evaluated_not_requested(self):
        self.gh.add_run(1)
        self.gh.start_attempt(1, 2)  # a human re-ran it before the guard saw it
        self.assertIsNone(self.tick())  # nothing is red right now
        self.gh.finish_attempt(1, conclusion="failure", tests=(FLAKY,))
        self.assertIn("Reverted", self.tick())
        self.assertEqual(self.gh.rerun_calls, [])  # no POST: attempt 2 already existed
        self.assertEqual(max(self.gh.attempts[1]), 2)

    def test_attempt_two_is_judged_with_its_own_logs_not_a_later_attempt(self):
        self.gh.add_run(1)
        self.tick()
        self.gh.finish_attempt(1, 2, conclusion="success")
        self.gh.finish_attempt(1, 3, conclusion="failure", tests=(FLAKY,))  # a manual re-run
        self.assertIn(FLAKY_MAIN_CI_EVENT, self.tick())
        self.assertFalse(self.gh.reverted())

    def test_failed_jobs_beyond_the_first_page_are_found(self):
        self.gh.add_run(1, tests=(), conclusion="failure", log=gh_log())
        self.gh.jobs[(1, 1)][0]["conclusion"] = "success"
        for _ in range(140):
            self.gh.add_job(1, 1, conclusion="success", log="")
        self.gh.add_job(1, 1, conclusion="failure", log=gh_log(FLAKY))
        self.tick()
        self.assertEqual(json.loads(self.decision()[2]), [FLAKY])
        pages = [c[2] for c in self.gh.calls if "/attempts/1/jobs" in " ".join(c)]
        self.assertTrue(any("page=2" in p for p in pages))


class UnresolvedPathTests(GuardTestCase):
    def test_a_missing_run_id_never_reverts(self):
        self.gh.add_run(1, no_id=True)
        self.assertIn("no id", self.tick())
        self.assertEqual(self.gh.rerun_calls, [])
        self.assertFalse(self.gh.reverted())

    def test_no_original_test_names_stays_open_and_is_retried(self):
        self.gh.add_run(1, log=gh_log())  # truncated/empty log
        self.assertIn("no FAILED test names", self.tick())
        self.assertIsNone(self.tick())  # same reason: not reported again
        self.assertEqual(self.gh.rerun_calls, [])
        self.assertIsNone(self.decision()[0])  # not final
        job_id = self.gh.jobs[(1, 1)][0]["id"]
        self.gh.logs[job_id] = gh_log(FLAKY)  # the log is complete now
        self.tick()
        self.assertEqual(self.gh.rerun_calls, [1])
        self.gh.finish_attempt(1, conclusion="failure", tests=(FLAKY,))
        self.assertIn("Reverted", self.tick())

    def test_an_unavailable_job_log_never_reverts_or_reruns(self):
        self.gh.add_run(1)
        self.gh.log_failures.add(self.gh.jobs[(1, 1)][0]["id"])
        self.assertIn("unavailable", self.tick())
        self.assertEqual(self.gh.rerun_calls, [])
        self.assertFalse(self.gh.reverted())

    def test_an_unavailable_rerun_log_never_reverts(self):
        self.gh.add_run(1)
        self.tick()
        self.gh.finish_attempt(1, conclusion="failure", tests=(FLAKY,))
        self.gh.log_failures.add(self.gh.jobs[(1, 2)][0]["id"])
        self.assertIn("unavailable", self.tick())
        self.assertFalse(self.gh.reverted())
        self.gh.log_failures.clear()
        self.assertIn("Reverted", self.tick())

    def test_a_failed_rerun_without_test_names_is_kept_and_retried(self):
        self.gh.add_run(1)
        self.tick()
        self.gh.finish_attempt(1, conclusion="failure", log=gh_log())
        self.assertIn("no FAILED test names", self.tick())
        self.assertFalse(self.gh.reverted())
        self.assertIsNone(self.decision()[0])

    def test_a_cancelled_rerun_never_reverts(self):
        self.gh.add_run(1)
        self.tick()
        self.gh.attempts[1][2] = {"status": "completed", "conclusion": "cancelled"}
        self.assertIn("cancelled", self.tick())
        self.assertFalse(self.gh.reverted())
        self.assertEqual(self.gh.rerun_calls, [1])

    def test_a_lookup_error_during_the_decision_never_reverts(self):
        self.gh.add_run(1)
        self.tick()
        self.gh.finish_attempt(1, conclusion="failure", tests=(FLAKY,))
        self.gh.fail_paths.add("repos/{owner}/{repo}/actions/runs/1/attempts/2")
        self.assertIn("kept", self.tick())
        self.assertFalse(self.gh.reverted())

    def test_an_unavailable_decision_store_never_reruns_or_reverts(self):
        self.gh.add_run(1)
        with mock.patch.object(main_guard, "init_db", side_effect=sqlite3.OperationalError("locked")):
            self.assertIsNone(self.tick())
        self.assertEqual(self.gh.rerun_calls, [])
        self.assertFalse(self.gh.reverted())


class RerunRequestFailureTests(GuardTestCase):
    def test_a_rejected_rerun_request_is_resent_only_while_no_rerun_exists(self):
        self.gh.add_run(1)
        self.gh.rerun_mode = "fail"
        self.assertIn("re-run request failed", self.tick())
        self.assertIsNone(self.tick())  # within the grace: no second POST
        self.assertEqual(self.gh.rerun_calls, [1])
        self.clock += main_guard._RERUN_RETRY_AFTER_SECONDS
        self.gh.rerun_mode = "start"
        self.tick()
        self.assertEqual(self.gh.rerun_calls, [1, 1])
        self.clock += main_guard._RERUN_RETRY_AFTER_SECONDS
        self.tick()  # attempt 2 exists now: never another POST
        self.assertEqual(self.gh.rerun_calls, [1, 1])
        self.assertEqual(max(self.gh.attempts[1]), 2)

    def test_rerun_requests_are_capped_and_then_reported(self):
        self.gh.add_run(1)
        self.gh.rerun_mode = "fail"
        for _ in range(main_guard._MAX_RERUN_POSTS):
            self.tick()
            self.clock += main_guard._RERUN_RETRY_AFTER_SECONDS
        self.assertIn("never appeared", self.tick())
        self.assertEqual(len(self.gh.rerun_calls), main_guard._MAX_RERUN_POSTS)
        self.assertFalse(self.gh.reverted())

    def test_a_failed_post_that_did_start_the_rerun_is_followed_up(self):
        self.gh.add_run(1)
        self.gh.rerun_mode = "fail_but_start"
        self.tick()
        self.clock += 10 * main_guard._RERUN_RETRY_AFTER_SECONDS
        self.assertIsNone(self.tick())  # attempt 2 in progress: no second POST
        self.gh.finish_attempt(1, conclusion="success")
        self.assertIn(FLAKY_MAIN_CI_EVENT, self.tick())
        self.assertEqual(self.gh.rerun_calls, [1])
        self.assertEqual(len(self.flaky_events()), 1)

    def test_a_crash_after_a_successful_post_never_requests_a_second_rerun(self):
        self.gh.add_run(1)
        self.gh.rerun_mode = "crash_after"
        with self.assertRaises(Crash):
            self.tick()
        self.gh.rerun_mode = "start"
        self.clock += 10 * main_guard._RERUN_RETRY_AFTER_SECONDS
        self.tick()
        self.assertEqual(self.gh.rerun_calls, [1])
        self.gh.finish_attempt(1, conclusion="success")
        self.assertIn(FLAKY_MAIN_CI_EVENT, self.tick())

    def test_a_crash_before_the_post_keeps_the_marker_and_retries_after_the_grace(self):
        self.gh.add_run(1)
        self.gh.rerun_mode = "crash_before"
        with self.assertRaises(Crash):
            self.tick()
        self.assertEqual(self.decision()[1], 1)  # the marker was claimed first
        self.gh.rerun_mode = "start"
        self.tick()
        self.assertEqual(self.gh.rerun_calls, [1])  # within the grace
        self.clock += main_guard._RERUN_RETRY_AFTER_SECONDS
        self.tick()
        self.assertEqual(self.gh.rerun_calls, [1, 1])
        self.assertEqual(max(self.gh.attempts[1]), 2)

    def test_a_concurrent_tick_that_lost_the_claim_sends_no_post(self):
        self.gh.add_run(1)
        self.gh.rerun_mode = "fail"
        self.tick()  # leaves a row with rerun_posts = 1
        conn = sqlite3.connect(self.db_path)
        try:
            stale = main_guard._load(conn, SHA)
            stale["rerun_posts"] = 0  # what a second tick read before the first claimed
            action, _ = main_guard._request_rerun(
                conn, self.gh, self.tmp.name, SHA, 1,
                {"status": "completed", "run_attempt": 1}, stale, lambda: self.clock)
        finally:
            conn.close()
        self.assertEqual(action, "none")
        self.assertEqual(self.gh.rerun_calls, [1])


class RevertSafetyTests(GuardTestCase):
    def confirm(self):
        self.gh.add_run(1)
        self.tick()
        self.gh.finish_attempt(1, conclusion="failure", tests=(FLAKY,))

    def test_a_moved_tip_is_never_reverted(self):
        self.confirm()
        self.gh.tip_sha = "fff999000111"
        msg = self.tick()
        self.assertIn("moved on", msg)
        self.assertFalse(self.gh.reverted())
        self.assertEqual(self.decision()[0], "tip_moved")
        self.gh.tip_sha = SHA
        self.assertIsNone(self.tick())
        self.assertFalse(self.gh.reverted())

    def test_a_failed_tip_recheck_keeps_the_merge_and_retries(self):
        self.confirm()
        self.gh.tip_error = True
        self.assertIn("could not be re-checked", self.tick())
        self.assertFalse(self.gh.reverted())
        self.gh.tip_error = False
        self.assertIn("Reverted", self.tick())

    def test_a_revert_in_progress_is_not_started_twice_until_its_lease_expires(self):
        self.confirm()
        with mock.patch.object(main_guard, "_revert", side_effect=Crash()):
            with self.assertRaises(Crash):
                self.tick()
        self.assertEqual(self.decision()[0], "reverting")
        self.assertIsNone(self.tick())  # another tick holds the lease
        self.assertFalse(self.gh.reverted())
        self.clock += main_guard._REVERT_LEASE_SECONDS
        self.assertIn("Reverted", self.tick())
        self.assertEqual(self.gh.revert_count(), 1)


class WeeklyReviewTests(GuardTestCase):
    def test_the_starter_pack_lists_flaky_events_and_decisions(self):
        from modules.weekly_review import starter_pack

        self.gh.add_run(1)
        self.tick()
        self.gh.finish_attempt(1, conclusion="success")
        self.tick()
        pack = starter_pack(self.db_path, self.tmp.name, datetime.now(timezone.utc))
        self.assertIn("flaky_main_ci", pack)
        self.assertIn(FLAKY, pack)
        self.assertIn("flaky", pack.split("main guard decisions")[1])


if __name__ == "__main__":
    unittest.main()
