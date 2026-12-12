"""Parser + revert decision (#1025), per-merge rerun state in SQLite (#1026),
and the pure-runner fetch/POST helpers (#1032)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import modules.run_store as run_store
from modules.main_ci_rerun import (
    claim_rerun,
    decide,
    failing_tests,
    fetch_attempt,
    mark_post_failed,
    pending,
    record_decision,
    request_rerun,
)

# Real-format Actions log excerpt: GitHub timestamp prefix, ANSI color codes
# around the verdict, and pytest's " - reason" suffix on FAILED lines.
REAL_LOG = "\n".join(
    [
        "2026-08-13T10:00:01.1234567Z Run python -m pytest tests/ -q",
        "2026-08-13T10:00:02.0000001Z \x1b[32m================ test session starts \x1b[0m",
        "2026-08-13T10:00:03.5Z \x1b[31mFAILED\x1b[0m tests/test_api.py::test_health - assert 500 == 200",
        "2026-08-13T10:00:03.6Z FAILED tests/test_mailbox.py::test_task_bridge - AssertionError: queued != running",
        "2026-08-13T10:00:03.7Z \x1b[31mFAILED\x1b[0m tests/test_api.py::test_secure_health[param] - KeyError: 'AGENT_API_KEY'",
        "2026-08-13T10:00:03.8Z \x1b[32m3 failed\x1b[0m, 120 passed in 12.34s",
        "2026-08-13T10:00:03.9Z ::error::Some tests failed",
    ]
)


class FailingTestsTests(unittest.TestCase):
    def test_parses_real_format_log(self):
        self.assertEqual(
            failing_tests(REAL_LOG),
            {
                "tests/test_api.py::test_health",
                "tests/test_mailbox.py::test_task_bridge",
                "tests/test_api.py::test_secure_health[param]",
            },
        )

    def test_ignores_non_failed_lines(self):
        log = (
            "2026-08-13T10:00:01.0Z PASSED tests/test_ok.py::test_fine\n"
            "2026-08-13T10:00:02.0Z FAILED not-a-test-id - no tests/ prefix\n"
            "random noise FAILED tests/x.py::test_y trailing\n"
        )
        self.assertEqual(failing_tests(log), set())

    def test_plain_line_without_timestamp(self):
        self.assertEqual(
            failing_tests("FAILED tests/test_a.py::test_b - boom"),
            {"tests/test_a.py::test_b"},
        )

    def test_empty_log(self):
        self.assertEqual(failing_tests(""), set())


class DecideTests(unittest.TestCase):
    FIRST = {"tests/test_a.py::test_1", "tests/test_b.py::test_2"}

    def test_wait_when_rerun_not_completed(self):
        self.assertEqual(decide(self.FIRST, None, None), "wait")
        self.assertEqual(decide(self.FIRST, "in_progress", None), "wait")
        self.assertEqual(decide(self.FIRST, "cancelled", None), "wait")

    def test_keep_flaky_when_rerun_succeeded(self):
        self.assertEqual(decide(self.FIRST, "success", set()), "keep_flaky")

    def test_revert_when_rerun_failed_with_intersection(self):
        rerun = {"tests/test_a.py::test_1", "tests/test_c.py::test_3"}
        self.assertEqual(decide(self.FIRST, "failure", rerun), "revert")

    def test_revert_when_either_set_empty(self):
        self.assertEqual(decide(set(), "failure", {"tests/test_a.py::test_1"}), "revert")
        self.assertEqual(decide(self.FIRST, "failure", set()), "revert")
        self.assertEqual(decide(self.FIRST, "failure", None), "revert")

    def test_keep_flaky_when_rerun_failed_disjoint(self):
        rerun = {"tests/test_c.py::test_3"}
        self.assertEqual(decide(self.FIRST, "failure", rerun), "keep_flaky")


class RerunStateTests(unittest.TestCase):
    """main_ci_reruns table: once-only claim, pending filter, decisions (#1026)."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = str(Path(self.temp_dir.name) / "agent.db")
        self.connections: list[sqlite3.Connection] = []

    def tearDown(self) -> None:
        for conn in self.connections:
            conn.close()

    def _init_db(self) -> sqlite3.Connection:
        conn = run_store.init_db(self.db_path)
        self.connections.append(conn)
        return conn

    def _row(self, conn: sqlite3.Connection, sha: str) -> tuple | None:
        return conn.execute(
            "SELECT merge_sha, run_id, rerun_requested_at, first_failed, state, decided_at "
            "FROM main_ci_reruns WHERE merge_sha = ?",
            (sha,),
        ).fetchone()

    def test_init_db_creates_main_ci_reruns_table(self):
        conn = self._init_db()
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        self.assertIn("main_ci_reruns", tables)

    def test_claim_twice_returns_false_the_second_time(self):
        conn = self._init_db()
        failed = {"tests/test_a.py::test_1", "tests/test_b.py::test_2"}
        self.assertTrue(claim_rerun(conn, "sha-1", 101, failed))
        # A second claim for the same merge SHA is refused, even with a
        # different run id and failure set: the first row wins.
        self.assertFalse(claim_rerun(conn, "sha-1", 102, {"tests/test_c.py::test_3"}))
        row = self._row(conn, "sha-1")
        self.assertIsNotNone(row)
        self.assertEqual(row[1], "101")
        self.assertEqual(json.loads(row[3]), sorted(failed))
        self.assertEqual(row[4], "pending")
        self.assertIsNone(row[5])

    def test_pending_lists_only_undecided_rows(self):
        conn = self._init_db()
        claim_rerun(conn, "sha-a", 1, {"tests/test_a.py::test_1"})
        claim_rerun(conn, "sha-b", 2, {"tests/test_b.py::test_2"})
        record_decision(conn, "sha-a", "reverted")
        rows = pending(conn)
        self.assertEqual([row["merge_sha"] for row in rows], ["sha-b"])
        self.assertEqual(rows[0]["run_id"], "2")
        self.assertEqual(rows[0]["first_failed"], {"tests/test_b.py::test_2"})
        self.assertTrue(rows[0]["rerun_requested_at"])
        self.assertFalse(rows[0]["post_failed"])

    def test_mark_post_failed_marks_only_a_pending_row_once(self):
        conn = self._init_db()
        claim_rerun(conn, "sha-p", 11, {"tests/test_p.py::test_1"})
        self.assertTrue(mark_post_failed(conn, "sha-p"))
        rows = pending(conn)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["post_failed"])
        # A decided row can no longer be marked, and the flag is not re-set.
        record_decision(conn, "sha-p", "reverted")
        self.assertFalse(mark_post_failed(conn, "sha-p"))
        self.assertFalse(mark_post_failed(conn, "sha-missing"))
        row = conn.execute(
            "SELECT post_failed FROM main_ci_reruns WHERE merge_sha = 'sha-p'"
        ).fetchone()
        self.assertEqual(row[0], 1)

    def test_init_db_adds_post_failed_to_an_older_table(self):
        # A database created before #1040 lacks the column; init_db must add
        # it without touching the existing rows.
        old = sqlite3.connect(self.db_path)
        self.connections.append(old)
        old.executescript(
            """
            CREATE TABLE main_ci_reruns (
                merge_sha TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                rerun_requested_at TEXT NOT NULL,
                first_failed TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'pending'
                    CHECK (state IN ('pending', 'reverted', 'kept_flaky')),
                decided_at TEXT NULL
            );
            INSERT INTO main_ci_reruns
                (merge_sha, run_id, rerun_requested_at, first_failed, state)
            VALUES ('sha-old', '5', '2026-08-13T00:00:00+00:00', '[]', 'pending');
            """
        )
        old.commit()
        old.close()
        conn = self._init_db()
        columns = {row[1] for row in conn.execute("PRAGMA table_info(main_ci_reruns)")}
        self.assertIn("post_failed", columns)
        rows = pending(conn)
        self.assertEqual(rows[0]["merge_sha"], "sha-old")
        self.assertFalse(rows[0]["post_failed"])

    def test_record_decision_persists_across_connections(self):
        conn = self._init_db()
        claim_rerun(conn, "sha-x", 7, {"tests/test_x.py::test_1"})
        conn.close()

        conn2 = self._init_db()
        self.assertTrue(record_decision(conn2, "sha-x", "kept_flaky"))
        # The decision is durable: a fresh connection sees it, the row leaves
        # pending(), and the claim stays once-only.
        conn3 = self._init_db()
        self.assertEqual(pending(conn3), [])
        self.assertFalse(claim_rerun(conn3, "sha-x", 8, set()))
        row = self._row(conn3, "sha-x")
        self.assertEqual(row[4], "kept_flaky")
        self.assertIsNotNone(row[5])

    def test_record_decision_only_applies_to_pending_rows(self):
        conn = self._init_db()
        claim_rerun(conn, "sha-y", 9, set())
        self.assertTrue(record_decision(conn, "sha-y", "reverted"))
        # Already decided: a second decision cannot overwrite the first.
        self.assertFalse(record_decision(conn, "sha-y", "kept_flaky"))
        self.assertEqual(self._row(conn, "sha-y")[4], "reverted")
        # Unknown merge SHA: nothing to decide.
        self.assertFalse(record_decision(conn, "sha-missing", "reverted"))

    def test_record_decision_rejects_unknown_state(self):
        conn = self._init_db()
        claim_rerun(conn, "sha-z", 10, set())
        with self.assertRaises(ValueError):
            record_decision(conn, "sha-z", "pending")
        self.assertEqual(self._row(conn, "sha-z")[4], "pending")

    def test_concurrent_claims_produce_exactly_one_true(self):
        self._init_db().close()  # create the schema first
        results: list[bool] = []
        errors: list[BaseException] = []
        barrier = threading.Barrier(2)

        def claim_from_own_connection() -> None:
            conn = run_store.init_db(self.db_path)
            try:
                barrier.wait(timeout=10)
                results.append(claim_rerun(conn, "sha-race", 55, {"tests/test_r.py::test_1"}))
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append(exc)
            finally:
                conn.close()

        threads = [threading.Thread(target=claim_from_own_connection) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertEqual(sum(results), 1)


# --- Pure-runner GitHub helpers: fetch_attempt / request_rerun (#1032) -----

RUN = "repos/{owner}/{repo}/actions/runs/42"
ATTEMPT = f"{RUN}/attempts/2"
JOBS = f"{ATTEMPT}/jobs?per_page=100"
def log_path(job):
    return f"repos/{{owner}}/{{repo}}/actions/jobs/{job}/logs"

ATTEMPT_IN_PROGRESS = json.dumps({"status": "in_progress", "conclusion": None})
ATTEMPT_SUCCESS = json.dumps({"status": "completed", "conclusion": "success"})
ATTEMPT_FAILURE = json.dumps({"status": "completed", "conclusion": "failure"})
JOBS_PAYLOAD = json.dumps({"total_count": 3, "jobs": [
    {"id": 1001, "name": "tests (3.11)", "status": "completed", "conclusion": "success"},
    {"id": 1002, "name": "lint", "status": "completed", "conclusion": "failure"},
    {"id": 1003, "name": "e2e", "status": "completed", "conclusion": "failure"},
]})
JOBS_OK = json.dumps({"total_count": 1, "jobs": [
    {"id": 1001, "name": "tests (3.11)", "status": "completed", "conclusion": "success"},
]})
LOG_1002 = "\n".join([
    "2026-08-13T11:00:01.0000001Z FAILED tests/test_a.py::test_1 - assert 1 == 2",
    "2026-08-13T11:00:02.0Z \x1b[31mFAILED\x1b[0m tests/test_b.py::test_2 - boom",
])
LOG_1003 = "2026-08-13T11:00:03.0Z FAILED tests/test_c.py::test_3 - nope\n"


class FakeGhRunner:
    """gh api answers keyed by exact path; a -X POST returns post_code."""

    def __init__(self, responses, post_code=0):
        self.responses = responses
        self.post_code = post_code
        self.calls = []

    def __call__(self, argv, **_kwargs):
        self.calls.append(argv)
        if argv[2] == "-X":
            code, err = self.post_code, "POST failed" if self.post_code else ""
            return subprocess.CompletedProcess(argv, code, "", err)
        if argv[2] == JOBS:
            assert argv == ["gh", "api", JOBS, "--paginate"]
        response = self.responses.get(argv[2], (404, ""))
        if isinstance(response, BaseException):
            raise response
        code, out = response
        return subprocess.CompletedProcess(argv, code, out, "" if code == 0 else "not found")


class FetchAttemptTests(unittest.TestCase):
    def fetch(self, responses):
        runner = FakeGhRunner(responses)
        return fetch_attempt(runner, "/repo", 42, 2), runner

    def test_in_progress_attempt_returns_none_none_without_fetching_jobs(self):
        (result, runner) = self.fetch({ATTEMPT: (0, ATTEMPT_IN_PROGRESS)})
        self.assertEqual(result, (None, None))
        self.assertEqual([c[2] for c in runner.calls], [ATTEMPT])

    def test_missing_attempt_returns_none_none(self):
        (result, _) = self.fetch({})  # every path 404s
        self.assertEqual(result, (None, None))

    def test_invalid_attempt_returns_none_none(self):
        for payload in ("{", '{"status":"completed","conclusion":42}'):
            with self.subTest(payload=payload):
                result, runner = self.fetch({ATTEMPT: (0, payload)})
                self.assertEqual(result, (None, None))
                self.assertEqual([call[2] for call in runner.calls], [ATTEMPT])

    def test_success_attempt_returns_empty_failed_set(self):
        (result, runner) = self.fetch({ATTEMPT: (0, ATTEMPT_SUCCESS), JOBS: (0, JOBS_OK)})
        self.assertEqual(result, ("success", set()))
        self.assertNotIn(log_path(1001), [c[2] for c in runner.calls])

    def test_failure_attempt_unions_failed_job_logs(self):
        jobs = json.loads(JOBS_PAYLOAD)["jobs"]
        pages = [json.dumps({"total_count": 3, "jobs": page}) for page in (jobs[:2], jobs[2:])]
        (result, runner) = self.fetch({
            ATTEMPT: (0, ATTEMPT_FAILURE),
            JOBS: (0, "".join(pages)),
            log_path(1002): (0, LOG_1002),
            log_path(1003): (0, LOG_1003),
        })
        self.assertEqual(result, ("failure", {
            "tests/test_a.py::test_1",
            "tests/test_b.py::test_2",
            "tests/test_c.py::test_3",
        }))
        fetched = [c[2] for c in runner.calls]
        self.assertIn(log_path(1002), fetched)
        self.assertIn(log_path(1003), fetched)
        self.assertNotIn(log_path(1001), fetched)  # only failed jobs

    def test_unreadable_failed_log_returns_none_set_and_decides_revert(self):
        (result, _) = self.fetch({
            ATTEMPT: (0, ATTEMPT_FAILURE),
            JOBS: (0, JOBS_PAYLOAD),
            log_path(1002): (0, LOG_1002),
            # log_path(1003) missing -> 404
        })
        self.assertEqual(result, ("failure", None))
        self.assertEqual(decide({"tests/test_a.py::test_1"}, *result), "revert")

    def test_runner_timeout_at_each_fetch_stage(self):
        responses = {
            ATTEMPT: (0, ATTEMPT_FAILURE), JOBS: (0, JOBS_PAYLOAD),
            log_path(1002): (0, LOG_1002), log_path(1003): (0, LOG_1003),
        }
        for path in responses:
            with self.subTest(path=path):
                timeout = subprocess.TimeoutExpired(["gh", "api", path], 120)
                result, runner = self.fetch({**responses, path: timeout})
                expected = (None, None) if path == ATTEMPT else ("failure", None)
                self.assertEqual(result, expected)
                self.assertEqual(runner.calls[-1][2], path)

    def test_incomplete_pagination_discards_partial_output(self):
        for response in ((1, JOBS_PAYLOAD), (0, JOBS_PAYLOAD + '{"jobs":')):
            with self.subTest(response=response):
                result, runner = self.fetch({ATTEMPT: (0, ATTEMPT_FAILURE), JOBS: response})
                self.assertEqual(result, ("failure", None))
                self.assertEqual([call[2] for call in runner.calls], [ATTEMPT, JOBS])

    def test_fetch_can_restart_after_interruption(self):
        runner = FakeGhRunner({
            ATTEMPT: (0, ATTEMPT_FAILURE), JOBS: (0, JOBS_PAYLOAD),
            log_path(1002): (0, LOG_1002), log_path(1003): KeyboardInterrupt(),
        })
        with self.assertRaises(KeyboardInterrupt):
            fetch_attempt(runner, "/repo", 42, 2)
        runner.responses[log_path(1003)] = (0, LOG_1003)
        runner.responses[log_path(1002)] = (0, "")
        for _ in range(2):
            self.assertEqual(
                fetch_attempt(runner, "/repo", 42, 2),
                ("failure", {"tests/test_c.py::test_3"}),
            )

    def test_jobs_request_asks_for_per_page_100(self):
        (result, runner) = self.fetch({ATTEMPT: (0, ATTEMPT_SUCCESS), JOBS: (0, JOBS_OK)})
        self.assertEqual(result, ("success", set()))
        jobs_calls = [c for c in runner.calls if c[2] == JOBS]
        self.assertEqual(jobs_calls, [["gh", "api", JOBS, "--paginate"]])
        self.assertIn("per_page=100", jobs_calls[0][2])

    def test_overall_deadline_bounds_failed_log_fetches(self):
        # Each gh call "takes" 60 s of a fake monotonic clock; with a 150 s
        # overall deadline the second failed-job log must not be fetched and
        # the per-call timeouts must shrink as the deadline approaches (#1037).
        clock = [1000.0]
        timeouts = []

        class SlowRunner(FakeGhRunner):
            def __call__(self, argv, **kwargs):
                timeouts.append(kwargs.get("timeout"))
                clock[0] += 60
                return super().__call__(argv, **kwargs)

        runner = SlowRunner({
            ATTEMPT: (0, ATTEMPT_FAILURE), JOBS: (0, JOBS_PAYLOAD),
            log_path(1002): (0, LOG_1002), log_path(1003): (0, LOG_1003),
        })
        with mock.patch("modules.main_ci_rerun.monotonic", lambda: clock[0]):
            result = fetch_attempt(runner, "/repo", 42, 2, deadline_seconds=150)
        self.assertEqual(result, ("failure", None))
        self.assertEqual([c[2] for c in runner.calls], [ATTEMPT, JOBS, log_path(1002)])
        # Per-call timeout is min(120, time until the deadline).
        self.assertEqual(timeouts, [120, 90, 30])
        self.assertEqual(decide({"tests/test_a.py::test_1"}, *result), "revert")

    def test_expired_deadline_fails_safe_without_any_runner_call(self):
        # Zero budget: _run must return None before invoking the runner, so
        # no gh child is ever started (subprocess.run would start it before
        # applying timeout=0).
        runner = FakeGhRunner({ATTEMPT: (0, ATTEMPT_FAILURE), JOBS: (0, JOBS_PAYLOAD)})
        result = fetch_attempt(runner, "/repo", 42, 2, deadline_seconds=0)
        self.assertEqual(result, (None, None))
        self.assertEqual(runner.calls, [])

    def test_deadline_crossed_during_final_log_parse_returns_none_set(self):
        # Each gh call advances the fake clock by 60 s; with a 130 s deadline
        # the last failed-job log is fetched (started at 1120 < 1130) but
        # finishes at 1180, past the deadline, so the completed set must be
        # discarded and fail safe instead.
        clock = [1000.0]

        class SlowRunner(FakeGhRunner):
            def __call__(self, argv, **kwargs):
                clock[0] += 60
                return super().__call__(argv, **kwargs)

        jobs_one_failed = json.dumps({"total_count": 1, "jobs": [
            {"id": 1002, "name": "lint", "status": "completed", "conclusion": "failure"},
        ]})
        runner = SlowRunner({
            ATTEMPT: (0, ATTEMPT_FAILURE),
            JOBS: (0, jobs_one_failed),
            log_path(1002): (0, LOG_1002),
        })
        with mock.patch("modules.main_ci_rerun.monotonic", lambda: clock[0]):
            result = fetch_attempt(runner, "/repo", 42, 2, deadline_seconds=130)
        self.assertEqual(result, ("failure", None))
        self.assertEqual(
            [c[2] for c in runner.calls], [ATTEMPT, JOBS, log_path(1002)]
        )
        self.assertEqual(decide({"tests/test_a.py::test_1"}, *result), "revert")

    def test_deadline_crossed_with_no_failed_jobs_returns_none_set(self):
        # Same crossing, but on the jobs-listing path: the listing has no
        # failed jobs, the loop never runs, and the deadline expires while
        # that listing was being fetched/parsed, so the empty completed set
        # must not be returned.
        clock = [1000.0]

        class SlowRunner(FakeGhRunner):
            def __call__(self, argv, **kwargs):
                clock[0] += 60
                return super().__call__(argv, **kwargs)

        runner = SlowRunner({ATTEMPT: (0, ATTEMPT_FAILURE), JOBS: (0, JOBS_OK)})
        with mock.patch("modules.main_ci_rerun.monotonic", lambda: clock[0]):
            result = fetch_attempt(runner, "/repo", 42, 2, deadline_seconds=100)
        self.assertEqual(result, ("failure", None))
        self.assertEqual([c[2] for c in runner.calls], [ATTEMPT, JOBS])

    def test_deadline_not_crossed_still_returns_completed_set(self):
        # Control for the two crossing tests above: the same final log fetch
        # with enough budget left must return the full set.
        clock = [1000.0]

        class SlowRunner(FakeGhRunner):
            def __call__(self, argv, **kwargs):
                clock[0] += 60
                return super().__call__(argv, **kwargs)

        jobs_one_failed = json.dumps({"total_count": 1, "jobs": [
            {"id": 1002, "name": "lint", "status": "completed", "conclusion": "failure"},
        ]})
        runner = SlowRunner({
            ATTEMPT: (0, ATTEMPT_FAILURE),
            JOBS: (0, jobs_one_failed),
            log_path(1002): (0, LOG_1002),
        })
        with mock.patch("modules.main_ci_rerun.monotonic", lambda: clock[0]):
            result = fetch_attempt(runner, "/repo", 42, 2, deadline_seconds=200)
        self.assertEqual(result, ("failure", {"tests/test_a.py::test_1", "tests/test_b.py::test_2"}))

    def test_crash_mid_fetch_fails_safe_and_retry_recovers(self):
        # A runner crash on a failed-job log fails safe with the conclusion
        # intact; a later attempt with a healthy runner completes normally.
        responses = {
            ATTEMPT: (0, ATTEMPT_FAILURE), JOBS: (0, JOBS_PAYLOAD),
            log_path(1002): (0, LOG_1002), log_path(1003): RuntimeError("runner died"),
        }
        runner = FakeGhRunner(responses)
        self.assertEqual(fetch_attempt(runner, "/repo", 42, 2), ("failure", None))
        calls_after_crash = len(runner.calls)
        runner.responses[log_path(1003)] = (0, LOG_1003)
        self.assertEqual(
            fetch_attempt(runner, "/repo", 42, 2),
            ("failure", {"tests/test_a.py::test_1", "tests/test_b.py::test_2", "tests/test_c.py::test_3"}),
        )
        self.assertGreater(len(runner.calls), calls_after_crash)

    def test_halfway_failure_then_repeated_runs_are_stable(self):
        # One log 404 halfway through: fail safe; once repaired, repeated
        # calls return the identical complete set (the fetch is pure).
        responses = {
            ATTEMPT: (0, ATTEMPT_FAILURE), JOBS: (0, JOBS_PAYLOAD),
            log_path(1002): (0, LOG_1002),  # log_path(1003) missing -> 404
        }
        runner = FakeGhRunner(responses)
        first = fetch_attempt(runner, "/repo", 42, 2)
        self.assertEqual(first, ("failure", None))
        runner.responses[log_path(1003)] = (0, LOG_1003)
        expected = ("failure", {"tests/test_a.py::test_1", "tests/test_b.py::test_2", "tests/test_c.py::test_3"})
        self.assertEqual(fetch_attempt(runner, "/repo", 42, 2), expected)
        self.assertEqual(fetch_attempt(runner, "/repo", 42, 2), expected)


class RequestRerunTests(unittest.TestCase):
    def test_posts_rerun_failed_jobs(self):
        runner = FakeGhRunner({})
        self.assertTrue(request_rerun(runner, "/repo", 42))
        self.assertEqual(runner.calls, [["gh", "api", "-X", "POST", f"{RUN}/rerun-failed-jobs"]])

    def test_nonzero_exit_returns_false(self):
        runner = FakeGhRunner({}, post_code=1)
        self.assertFalse(request_rerun(runner, "/repo", 42))

    def test_post_crash_returns_false_without_retry(self):
        calls = []

        def runner(argv, **_kwargs):
            calls.append(argv)
            raise RuntimeError("runner crashed before reporting the outcome")

        self.assertFalse(request_rerun(runner, "/repo", 42))
        self.assertEqual(len(calls), 1)

    def test_explicit_second_post_uses_its_own_result(self):
        runner = FakeGhRunner({})
        self.assertTrue(request_rerun(runner, "/repo", 42))
        runner.post_code = 1
        self.assertFalse(request_rerun(runner, "/repo", 42))
        self.assertEqual(len(runner.calls), 2)
        self.assertEqual(runner.calls[0], runner.calls[1])


if __name__ == "__main__":
    unittest.main()
