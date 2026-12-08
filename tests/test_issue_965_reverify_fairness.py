"""#965: one hanging experiment no longer starves the others in one maintenance run.

``run_parked_maintenance`` used to break after the first verdict that was not a
``skipped:`` verdict, so a single timed-out experiment consumed the whole run.
It now orders the parked candidates by last re-verification time, oldest first
(an experiment never re-verified counts as oldest, via
``last_reverified_at``), and performs at most
``NEXUS_REVERIFY_MAX_ATTEMPTS_PER_RUN`` real attempts per run (default 1).
``skipped:`` verdicts do not count toward the limit. A timed-out experiment
therefore goes to the back on the next run and the others get their turn.
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from modules.experiment_service import ExperimentService, reverify_worker
from modules.experiment_service.reverify import last_reverified_at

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
            with self.service._conn:
                self.service._conn.execute(
                    """INSERT INTO experiments (id, goal, status, created_at, branch_name, error)
                       VALUES (?, 'GitHub Issue #965', 'needs_review', ?, ?,
                               'timing check failed closed: original evidence')""",
                    (experiment_id, created_at, f"parked-{experiment_id.lower()}"),
                )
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

    def _run(self, verdicts: dict[str, str] | None = None, env: dict[str, str] | None = None):
        attempted: list[str] = []

        def fake_supervise(_service, _db, experiment_id, _main_sha, *, timeout):
            attempted.append(experiment_id)
            if verdicts is not None:
                return verdicts.get(experiment_id, "reverify_timeout")
            return "reverify_timeout"

        if env is None:
            # An empty value parses as invalid and falls back to the default.
            env = {"NEXUS_REVERIFY_MAX_ATTEMPTS_PER_RUN": ""}
        with (
            patch.object(reverify_worker, "current_main", return_value=_MAIN_SHA),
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

    def test_last_reverified_at_reports_only_checked_experiments(self):
        seen = last_reverified_at(self.service)
        self.assertEqual(list(seen), ["A"])
        self.assertGreater(seen["A"], "2026-01-01")


if __name__ == "__main__":
    unittest.main()
