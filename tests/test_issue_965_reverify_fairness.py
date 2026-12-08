"""#965: one hanging experiment no longer starves the others in one maintenance run.

``run_parked_maintenance`` used to break after the first verdict that was not a
``skipped:`` verdict, so a single timed-out experiment consumed the whole run.
``parked_candidates`` now orders eligible experiments by last re-verification
time, oldest first (never re-verified counts as oldest), *before* its SQL
``LIMIT``, and the maintenance run performs at most
``NEXUS_REVERIFY_MAX_ATTEMPTS_PER_RUN`` real attempts per run (default 1).
``skipped:`` verdicts do not count toward the limit. A timed-out experiment
therefore goes to the back on the next run and the others get their turn.
"""

from __future__ import annotations

import fcntl
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from modules.experiment_service import ExperimentService, reverify_worker
from modules.experiment_service.reverify import _now, _record, parked_candidates

_MAIN_SHA = "f" * 40
_OLD_SHA = "a" * 40


class ReverifyFairnessTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.db = str(self.root / "runs.db")
        self.service = ExperimentService(db_path=self.db, repo_root=str(self.root))
        self.addCleanup(self.service.close)
        # created_at DESC, id DESC decides ties among equally stale candidates:
        # A is newest, then B, then C, so the raw candidate order is A, B, C.
        for experiment_id, created_at in (
            ("A", "2026-11-20T00:03:00+00:00"),
            ("B", "2026-11-20T00:02:00+00:00"),
            ("C", "2026-11-20T00:01:00+00:00"),
        ):
            self._insert_parked(experiment_id, created_at)
        # A was re-verified 10 minutes ago; B and C never were. A single
        # failed row stays below the #964 failed-cooldown threshold.
        ten_minutes_ago = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
        with self.service._conn:
            self.service._conn.execute(
                """INSERT INTO reverifications
                   (experiment_id, issue_number, main_commit_sha, verdict, created_at, finished_at)
                   VALUES ('A', 965, ?, 'still_blocked:old failure', ?, ?)""",
                (_OLD_SHA, ten_minutes_ago, ten_minutes_ago),
            )

    def _insert_parked(self, experiment_id: str, created_at: str) -> None:
        with self.service._conn:
            self.service._conn.execute(
                """INSERT INTO experiments (id, goal, status, created_at, branch_name, error)
                   VALUES (?, 'GitHub Issue #965', 'needs_review', ?, ?,
                           'timing check failed closed: original evidence')""",
                (experiment_id, created_at, f"parked-{experiment_id.lower()}"),
            )

    def _rows(self, experiment_id: str) -> list[tuple[str, str]]:
        rows = self.service._conn.execute(
            "SELECT main_commit_sha, verdict FROM reverifications WHERE experiment_id=?",
            (experiment_id,),
        ).fetchall()
        return [tuple(row) for row in rows]

    def _run(self, verdicts: dict[str, str] | None = None, env: dict[str, str] | None = None,
             *, record: bool = False, main_sha: str = _MAIN_SHA, fake=None):
        attempted: list[str] = []

        def fake_supervise(service, _db, experiment_id, sha, *, timeout):
            attempted.append(experiment_id)
            if fake is not None:
                return fake(service, experiment_id, sha)
            verdict = (verdicts or {}).get(experiment_id, "reverify_timeout")
            if record:
                # Like the real supervisor: a durable verdict for this main SHA.
                _record(service, experiment_id, 965, sha, None, None, None,
                        verdict, None, _now())
            return verdict

        if env is None:
            # An empty value parses as invalid and falls back to the default.
            env = {"NEXUS_REVERIFY_MAX_ATTEMPTS_PER_RUN": ""}
        with (
            patch.object(reverify_worker, "current_main", return_value=main_sha),
            patch.object(reverify_worker, "_supervise_attempt", side_effect=fake_supervise),
            patch.dict("os.environ", env, clear=False),
        ):
            reverify_worker.run_parked_maintenance(self.db, str(self.root))
        return attempted

    def test_default_run_tries_the_oldest_candidate_and_not_the_newest(self):
        # Default max is 1: one run tries B (never re-verified) and not A
        # (re-verified 10 minutes ago).
        self.assertEqual(self._run(), ["B"])

    def test_max_two_tries_both_never_reverified_candidates(self):
        attempted = self._run(env={"NEXUS_REVERIFY_MAX_ATTEMPTS_PER_RUN": "2"})
        self.assertEqual(attempted, ["B", "C"])

    def test_invalid_max_attempts_falls_back_to_one(self):
        for bogus in ("bogus", "0", "-3", "2.5"):
            with self.subTest(value=bogus):
                self.assertEqual(
                    self._run(env={"NEXUS_REVERIFY_MAX_ATTEMPTS_PER_RUN": bogus}), ["B"],
                )

    def test_skipped_verdicts_do_not_count_toward_the_limit(self):
        # B is skipped (closed issue); the run still performs its one real
        # attempt on C instead of stopping at the skip.
        attempted = self._run(verdicts={"B": "skipped:issue_closed"})
        self.assertEqual(attempted, ["B", "C"])

    def test_skipped_verdicts_do_not_count_with_higher_limit(self):
        attempted = self._run(
            verdicts={"B": "skipped:issue_closed", "C": "skipped:no_issue"},
            env={"NEXUS_REVERIFY_MAX_ATTEMPTS_PER_RUN": "2"},
        )
        # Both skips are free, so the run reaches A for its two real attempts.
        self.assertEqual(attempted, ["B", "C", "A"])

    def test_max_attempts_helper_parsing(self):
        with patch.dict("os.environ", {"NEXUS_REVERIFY_MAX_ATTEMPTS_PER_RUN": ""}):
            self.assertEqual(reverify_worker._max_attempts(), 1)
        with patch.dict("os.environ", {"NEXUS_REVERIFY_MAX_ATTEMPTS_PER_RUN": "5"}):
            self.assertEqual(reverify_worker._max_attempts(), 5)
        with patch.dict("os.environ", {"NEXUS_REVERIFY_MAX_ATTEMPTS_PER_RUN": "nope"}):
            self.assertEqual(reverify_worker._max_attempts(), 1)

    def test_never_verified_candidate_outside_newest_20_is_not_starved(self):
        # Review block on ce61622b: 25 newer experiments, all re-verified on an
        # older main commit, used to fill the created_at DESC LIMIT 20 window,
        # so the never-verified "Z" (oldest by creation) was never selected.
        old = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        for index in range(25):
            experiment_id = f"N{index:02d}"
            self._insert_parked(experiment_id, f"2026-11-21T00:{index:02d}:00+00:00")
            _record(self.service, experiment_id, 965, _OLD_SHA, None, None, None,
                    "still_blocked:old failure", None, old)
        # Mark B and C as re-verified too, so Z is the only never-verified one.
        for experiment_id in ("B", "C"):
            _record(self.service, experiment_id, 965, _OLD_SHA, None, None, None,
                    "still_blocked:old failure", None, old)
        self._insert_parked("Z", "2026-01-01T00:00:00+00:00")
        self.assertEqual(parked_candidates(self.service, _MAIN_SHA, limit=20)[0], "Z")
        self.assertEqual(parked_candidates(self.service, _MAIN_SHA, limit=1), ["Z"])
        self.assertEqual(self._run(), ["Z"])

    def test_candidate_order_is_oldest_reverification_first(self):
        older = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        _record(self.service, "C", 965, _OLD_SHA, None, None, None,
                "still_blocked:old failure", None, older)
        # B never re-verified, then C (2 h ago), then A (10 min ago).
        self.assertEqual(parked_candidates(self.service, _MAIN_SHA, limit=20), ["B", "C", "A"])

    def test_timed_out_experiment_goes_to_the_back_on_the_next_main_commit(self):
        self.assertEqual(self._run(record=True), ["B"])
        self.assertEqual(self._rows("B"), [(_MAIN_SHA, "reverify_timeout")])
        # On a new main commit B (just timed out) is behind C and A.
        new_main = "e" * 40
        self.assertEqual(parked_candidates(self.service, new_main, limit=20), ["C", "A", "B"])
        self.assertEqual(self._run(record=True, main_sha=new_main), ["C"])

    def test_reruns_on_the_same_commit_rotate_and_then_stop(self):
        # Running twice never repeats an attempt for the same main commit.
        self.assertEqual(self._run(record=True), ["B"])
        self.assertEqual(self._run(record=True), ["C"])
        self.assertEqual(self._run(record=True), ["A"])
        self.assertEqual(self._run(record=True), [])
        for experiment_id in ("A", "B", "C"):
            self.assertIn((_MAIN_SHA, "reverify_timeout"), self._rows(experiment_id))

    def test_supervisor_crash_is_recorded_and_does_not_block_the_others(self):
        def crash_on_b(service, experiment_id, sha):
            if experiment_id == "B":
                raise RuntimeError("could not spawn worker")
            _record(service, experiment_id, 965, sha, None, None, None,
                    "reverify_timeout", None, _now())
            return "reverify_timeout"

        # The crash counts as the one real attempt, but is durable ...
        self.assertEqual(self._run(fake=crash_on_b), ["B"])
        rows = self._rows("B")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], _MAIN_SHA)
        self.assertTrue(rows[0][1].startswith("still_blocked:reverification supervisor error"))
        # ... so the next run moves on to C instead of retrying B forever.
        self.assertEqual(self._run(fake=crash_on_b), ["C"])

    def test_supervisor_crash_with_higher_limit_continues_in_the_same_run(self):
        def crash_on_b(service, experiment_id, sha):
            if experiment_id == "B":
                raise RuntimeError("boom")
            return "reverify_timeout"

        attempted = self._run(fake=crash_on_b, env={"NEXUS_REVERIFY_MAX_ATTEMPTS_PER_RUN": "2"})
        self.assertEqual(attempted, ["B", "C"])

    def test_crash_while_recording_the_crash_still_continues(self):
        def crash(service, experiment_id, sha):
            raise RuntimeError("boom")

        with patch.object(reverify_worker, "_record", side_effect=OSError("disk full")):
            attempted = self._run(fake=crash, env={"NEXUS_REVERIFY_MAX_ATTEMPTS_PER_RUN": "3"})
        self.assertEqual(attempted, ["B", "C", "A"])

    def test_interrupted_run_releases_the_lock_and_retries_later(self):
        def interrupt(service, experiment_id, sha):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self._run(fake=interrupt)
        # Nothing durable was written for the interrupted attempt ...
        self.assertEqual(self._rows("B"), [])
        # ... the lock is free again and the next run retries B.
        with open(f"{self.db}.reverify.lock", "a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_UN)
        self.assertEqual(self._run(), ["B"])

    def test_attempt_without_verdict_still_counts(self):
        # A halfway attempt (worker exited cleanly but wrote no outcome)
        # returns None; it is a real attempt, not a free skip.
        self.assertEqual(self._run(verdicts={"B": None}), ["B"])

    def test_concurrent_run_holding_the_lock_does_nothing(self):
        with open(f"{self.db}.reverify.lock", "a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(self._run(), [])

if __name__ == "__main__":
    unittest.main()
