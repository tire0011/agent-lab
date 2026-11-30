"""#897: parked ``needs_review`` experiments whose issues are closed are retired.

42 experiments sat in ``needs_review`` for months, most of them for issues
that are closed, keeping their worktrees on disk and eligible for free
re-verification. The tick now runs a retirement pass: an experiment still in
``needs_review`` whose linked issues are all closed - or that has no linked
issue and is older than 14 days - gets the final ``retired`` status, loses its
worktree, and leaves a log event. Running experiments are never touched, and
issue states cost at most one cached GitHub read per issue per TTL window.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import nexus_tick
from modules.experiment_service import (
    DEFAULT_ISSUE_STATE_CACHE_TTL_SECONDS,
    ISSUE_STATE_CACHE_TTL_ENV_VAR,
    STATUS_IMPLEMENTING,
    STATUS_NEEDS_REVIEW,
    STATUS_QUEUED,
    STATUS_RETIRED,
    STATUS_SELECTING,
    STATUS_VERIFYING,
    ExperimentService,
    issue_state_cache_ttl_seconds,
)
from modules.experiment_service.reverify import parked_candidates

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
NOW_ISO = NOW.isoformat()
OLD = (NOW - timedelta(days=30)).isoformat()
RECENT = (NOW - timedelta(days=2)).isoformat()


class RetireParkedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.worktrees = self.root / "worktrees"
        self.service = ExperimentService(
            selection_worker=MagicMock(),
            worker_factory=lambda _path: MagicMock(),
            plan_worker_factory=lambda _path: MagicMock(),
            db_path=str(self.root / "agent.db"),
            repo_root=str(self.root),
            worktrees_root=str(self.worktrees),
            experiment_log_dir=str(self.root / "logs"),
        )
        self.addCleanup(self.service.close)
        self.calls: list[int] = []

    def _reader(self, states: dict[int, str | None]):
        def reader(number: int) -> str | None:
            self.calls.append(number)
            return states.get(number)

        return reader

    def _experiment(
        self,
        goal: str,
        *,
        status: str = STATUS_NEEDS_REVIEW,
        created_at: str = NOW_ISO,
        ended_at: str | None = NOW_ISO,
        worktree: bool = True,
        source_type: str | None = None,
        source_id: str | None = None,
        error: str | None = None,
    ) -> tuple[str, Path]:
        experiment = self.service.create_experiment(
            goal, source_type=source_type, source_id=source_id
        )
        path = self.worktrees / experiment.id
        if worktree:
            path.mkdir(parents=True)
            (path / "file.txt").write_text("content")
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status = ?, created_at = ?, ended_at = ?, "
                "worktree_path = ?, branch_name = ?, error = ? WHERE id = ?",
                (
                    status, created_at, ended_at, str(path) if worktree else None,
                    f"experiment/{experiment.id}", error, experiment.id,
                ),
            )
        return experiment.id, path

    def _events(self, experiment_id: str) -> list[str]:
        return [entry["event"] for entry in self.service.list_activity(experiment_id=experiment_id)]

    def _run(self, states: dict[int, str | None] | None = None, **kwargs):
        reader = self._reader(states or {}) if states is not None else None
        return self.service.retire_orphaned_needs_review(reader, now=NOW, **kwargs)

    def test_all_linked_issues_closed_retires_removes_worktree_and_logs(self):
        exp_id, path = self._experiment("GitHub Issue #5: do something")

        result = self._run({5: "CLOSED"})

        self.assertEqual(result.retired, [exp_id])
        self.assertEqual(result.errors, {})
        self.assertEqual(self.calls, [5])
        experiment = self.service.get_experiment(exp_id)
        self.assertEqual(experiment.status, STATUS_RETIRED)
        # The row, its evidence and its branch stay; only the directory goes.
        self.assertEqual(experiment.worktree_path, str(path))
        self.assertEqual(experiment.branch_name, f"experiment/{exp_id}")
        self.assertFalse(path.exists())
        events = self._events(exp_id)
        self.assertIn("experiment_retired", events)
        self.assertIn("worktree_removed", events)
        self.assertIn("status_changed", events)

    def test_open_issue_keeps_the_parked_experiment(self):
        exp_id, path = self._experiment("GitHub Issue #5: do something")

        result = self._run({5: "OPEN"})

        self.assertEqual(result.retired, [])
        self.assertIn(exp_id, result.kept)
        self.assertIn("#5", result.kept[exp_id])
        self.assertEqual(self.service.get_experiment(exp_id).status, STATUS_NEEDS_REVIEW)
        self.assertTrue(path.exists())
        self.assertNotIn("experiment_retired", self._events(exp_id))

    def test_unknown_issue_state_never_retires(self):
        exp_id, path = self._experiment("GitHub Issue #5: do something")
        reader = MagicMock(side_effect=RuntimeError("no auth"))

        result = self.service.retire_orphaned_needs_review(reader, now=NOW)

        self.assertEqual(result.retired, [])
        self.assertIn(exp_id, result.kept)
        self.assertEqual(self.service.get_experiment(exp_id).status, STATUS_NEEDS_REVIEW)
        self.assertTrue(path.exists())
        reader.assert_called_once_with(5)

    def test_reader_none_only_the_age_rule_can_retire(self):
        linked_id, linked_path = self._experiment("GitHub Issue #5: linked")
        old_id, old_path = self._experiment("standalone goal", created_at=OLD)

        result = self.service.retire_orphaned_needs_review(None, now=NOW)

        self.assertEqual(result.retired, [old_id])
        self.assertIn(linked_id, result.kept)
        self.assertEqual(self.calls, [])
        self.assertFalse(old_path.exists())
        self.assertTrue(linked_path.exists())
        self.assertEqual(self.service.get_experiment(linked_id).status, STATUS_NEEDS_REVIEW)

    def test_no_issue_older_than_14_days_is_retired_without_a_github_read(self):
        old_id, old_path = self._experiment("standalone goal", created_at=OLD)

        result = self._run({}, cache_ttl_seconds=0)  # reader present but must not be called

        self.assertEqual(result.retired, [old_id])
        self.assertEqual(self.calls, [])
        self.assertFalse(old_path.exists())
        self.assertEqual(self.service.get_experiment(old_id).status, STATUS_RETIRED)

    def test_no_issue_within_14_days_is_kept(self):
        young_id, young_path = self._experiment("standalone goal", created_at=RECENT)
        edge_id, _ = self._experiment(
            "edge goal", created_at=(NOW - timedelta(days=14)).isoformat()
        )

        result = self._run({})

        self.assertEqual(result.retired, [])
        self.assertIn(young_id, result.kept)
        self.assertIn(edge_id, result.kept)
        self.assertTrue(young_path.exists())
        self.assertEqual(self.service.get_experiment(young_id).status, STATUS_NEEDS_REVIEW)

    def test_just_past_14_days_is_retired(self):
        exp_id, _ = self._experiment(
            "just past", created_at=(NOW - timedelta(days=14, seconds=1)).isoformat()
        )

        result = self._run({})

        self.assertEqual(result.retired, [exp_id])

    def test_multiple_issues_need_all_closed(self):
        both_id, _ = self._experiment(
            "GitHub Issue #5: part one, see also GitHub Issue #6 for context"
        )

        result = self._run({5: "closed", 6: "open"}, cache_ttl_seconds=0)
        self.assertEqual(result.retired, [])
        self.assertIn("#6", result.kept[both_id])
        self.assertEqual(self.service.get_experiment(both_id).status, STATUS_NEEDS_REVIEW)

        result = self._run({5: "closed", 6: "closed"}, cache_ttl_seconds=0)
        self.assertEqual(result.retired, [both_id])
        self.assertEqual(self.service.get_experiment(both_id).status, STATUS_RETIRED)

    def test_issue_links_from_the_work_tracking_tables_count(self):
        exp_id, path = self._experiment("goal without an issue mention")
        with self.service._conn:
            self.service._conn.execute(
                "CREATE TABLE IF NOT EXISTS github_experiment_links "
                "(experiment_id TEXT PRIMARY KEY, issue_number INTEGER NOT NULL)"
            )
            self.service._conn.execute(
                "INSERT INTO github_experiment_links (experiment_id, issue_number) VALUES (?, 9)",
                (exp_id,),
            )

        result = self._run({9: "closed"})

        self.assertEqual(result.retired, [exp_id])
        self.assertEqual(self.calls, [9])
        self.assertFalse(path.exists())

    def test_source_id_issue_link_counts(self):
        exp_id, _ = self._experiment(
            "goal text without issue", source_type="issue", source_id="12"
        )

        result = self._run({12: "closed"})

        self.assertEqual(result.retired, [exp_id])
        self.assertEqual(self.calls, [12])

    def test_running_experiments_are_never_touched(self):
        paths = {}
        states = {}
        for index, status in enumerate(
            (STATUS_QUEUED, STATUS_SELECTING, STATUS_IMPLEMENTING, STATUS_VERIFYING)
        ):
            number = 20 + index
            states[number] = "closed"
            exp_id, path = self._experiment(
                f"GitHub Issue #{number}: running", status=status, ended_at=None
            )
            paths[status] = (exp_id, path)

        result = self._run(states)

        self.assertEqual(result.retired, [])
        for status, (exp_id, path) in paths.items():
            self.assertEqual(self.service.get_experiment(exp_id).status, status)
            self.assertTrue(path.exists())

    def test_active_adoption_blocks_retirement_finished_one_does_not(self):
        blocked_id, blocked_path = self._experiment("GitHub Issue #5: blocked")
        done_id, done_path = self._experiment("GitHub Issue #6: done")
        with self.service._conn:
            self.service._conn.execute(
                "INSERT INTO experiment_adoptions (id, experiment_id, status, created_at, updated_at) "
                "VALUES ('a1', ?, 'adopting', ?, ?)",
                (blocked_id, OLD, OLD),
            )
            self.service._conn.execute(
                "INSERT INTO experiment_adoptions (id, experiment_id, status, created_at, updated_at) "
                "VALUES ('a2', ?, 'adopted', ?, ?)",
                (done_id, OLD, OLD),
            )

        result = self._run({5: "closed", 6: "closed"})

        self.assertEqual(result.retired, [done_id])
        self.assertIn("adoption", result.kept[blocked_id])
        self.assertEqual(self.service.get_experiment(blocked_id).status, STATUS_NEEDS_REVIEW)
        self.assertTrue(blocked_path.exists())
        self.assertFalse(done_path.exists())

    def test_worktree_outside_the_worktrees_root_is_not_removed(self):
        outside = self.root / "elsewhere"
        exp_id, path = self._experiment("GitHub Issue #5: outside")
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET worktree_path = ? WHERE id = ?", (str(outside), exp_id)
            )
        outside.mkdir()
        (outside / "file.txt").write_text("content")

        result = self._run({5: "closed"})

        self.assertEqual(result.retired, [exp_id])
        self.assertIn(exp_id, result.errors)
        self.assertTrue((outside / "file.txt").exists())
        self.assertIn("worktree_cleanup_failed", self._events(exp_id))
        self.assertEqual(self.service.get_experiment(exp_id).status, STATUS_RETIRED)

    def test_missing_worktree_directory_is_not_an_error(self):
        exp_id, _ = self._experiment("GitHub Issue #5: gone", worktree=False)
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET worktree_path = ? WHERE id = ?",
                (str(self.worktrees / exp_id), exp_id),
            )

        result = self._run({5: "closed"})

        self.assertEqual(result.retired, [exp_id])
        self.assertEqual(result.errors, {})

    def test_issue_states_are_cached_across_passes(self):
        first_id, _ = self._experiment("GitHub Issue #5: one")
        second_id, _ = self._experiment("GitHub Issue #5: two")

        result = self._run({5: "closed"})
        self.assertEqual(sorted(result.retired), sorted([first_id, second_id]))
        self.assertEqual(self.calls, [5])  # one read for the shared issue

        # A later pass inside the TTL window re-reads nothing.
        third_id, _ = self._experiment("GitHub Issue #8: three")
        with self.service._conn:
            self.service._conn.execute(
                "INSERT OR REPLACE INTO github_issue_state_cache (issue_number, state, fetched_at) "
                "VALUES (8, 'closed', ?)",
                (NOW_ISO,),
            )
        result = self.service.retire_orphaned_needs_review(
            self._reader({}), now=NOW + timedelta(hours=1)
        )
        self.assertEqual(result.retired, [third_id])
        self.assertEqual(self.calls, [5])  # #8 came from the cache
        self.assertEqual(result.issue_reads, 0)

        # Past the TTL the issue is read again.
        fourth_id, _ = self._experiment("GitHub Issue #8: four")
        result = self.service.retire_orphaned_needs_review(
            self._reader({8: "closed"}), now=NOW + timedelta(hours=7)
        )
        self.assertEqual(result.retired, [fourth_id])
        self.assertEqual(self.calls, [5, 8])

    def test_zero_ttl_disables_the_cache(self):
        exp_id, _ = self._experiment("GitHub Issue #5: uncached")

        self._run({5: "closed"}, cache_ttl_seconds=0)
        self.assertEqual(self.calls, [5])
        other_id, _ = self._experiment("GitHub Issue #6: uncached")
        self._run({6: "closed"}, cache_ttl_seconds=0)
        self.assertEqual(self.calls, [5, 6])
        with self.service._lock:
            rows = self.service._conn.execute(
                "SELECT issue_number FROM github_issue_state_cache"
            ).fetchall()
        self.assertEqual(rows, [])  # nothing was stored
        self.assertEqual(self.service.get_experiment(exp_id).status, STATUS_RETIRED)
        self.assertEqual(self.service.get_experiment(other_id).status, STATUS_RETIRED)

    def test_failed_reads_are_not_cached(self):
        exp_id, _ = self._experiment("GitHub Issue #5: flaky")
        reader = MagicMock(side_effect=[None, "closed"])

        first = self.service.retire_orphaned_needs_review(reader, now=NOW)
        self.assertEqual(first.retired, [])
        second = self.service.retire_orphaned_needs_review(reader, now=NOW + timedelta(minutes=5))
        self.assertEqual(second.retired, [exp_id])
        self.assertEqual(reader.call_count, 2)

    def test_retired_experiments_are_no_longer_reverify_candidates(self):
        exp_id, _ = self._experiment(
            "GitHub Issue #5: parked timing check",
            error="timing check failed closed: error: tests x fail",
        )
        self.assertIn(exp_id, parked_candidates(self.service, "main-sha", limit=10))

        result = self._run({5: "closed"})

        self.assertEqual(result.retired, [exp_id])
        self.assertNotIn(exp_id, parked_candidates(self.service, "main-sha", limit=10))

    def test_repeated_passes_are_noops(self):
        exp_id, path = self._experiment("GitHub Issue #5: once")

        first = self._run({5: "closed"})
        second = self._run({5: "closed"})

        self.assertEqual(first.retired, [exp_id])
        self.assertEqual(second.retired, [])
        self.assertEqual(second.kept, {})
        self.assertEqual(self._events(exp_id).count("experiment_retired"), 1)
        self.assertEqual(self._events(exp_id).count("worktree_removed"), 1)
        self.assertFalse(path.exists())


class RetirementConfigTests(unittest.TestCase):
    def test_ttl_parsing(self):
        self.assertEqual(
            issue_state_cache_ttl_seconds(""), DEFAULT_ISSUE_STATE_CACHE_TTL_SECONDS
        )
        self.assertEqual(issue_state_cache_ttl_seconds("60"), 60)
        self.assertEqual(issue_state_cache_ttl_seconds("0"), 0)
        for bad in ("-5", "soon", "inf", "nan"):
            self.assertEqual(
                issue_state_cache_ttl_seconds(bad), DEFAULT_ISSUE_STATE_CACHE_TTL_SECONDS, bad
            )

    def test_unset_environment_uses_default(self):
        with patch.dict("os.environ", {}, clear=False):
            import os

            os.environ.pop(ISSUE_STATE_CACHE_TTL_ENV_VAR, None)
            self.assertEqual(
                issue_state_cache_ttl_seconds(), DEFAULT_ISSUE_STATE_CACHE_TTL_SECONDS
            )


class TickRetirementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.service = ExperimentService(
            selection_worker=MagicMock(),
            worker_factory=lambda _path: MagicMock(),
            plan_worker_factory=lambda _path: MagicMock(),
            db_path=str(self.root / "agent.db"),
            repo_root=str(self.root),
            worktrees_root=str(self.root / "worktrees"),
            experiment_log_dir=str(self.root / "logs"),
        )
        self.addCleanup(self.service.close)

    def _parked(self, goal: str) -> str:
        experiment = self.service.create_experiment(goal)
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status = ?, ended_at = ? WHERE id = ?",
                (STATUS_NEEDS_REVIEW, NOW_ISO, experiment.id),
            )
        return experiment.id

    def test_issue_state_parses_the_gh_answer(self):
        def gh(stdout: str, returncode: int = 0):
            return SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")

        with patch("nexus_tick.subprocess.run", return_value=gh('{"state": "OPEN"}')):
            self.assertEqual(nexus_tick._issue_state(str(self.root), 5), "open")
        with patch("nexus_tick.subprocess.run", return_value=gh('{"state": "CLOSED"}')):
            self.assertEqual(nexus_tick._issue_state(str(self.root), 5), "closed")
        with patch("nexus_tick.subprocess.run", return_value=gh("", returncode=1)):
            self.assertIsNone(nexus_tick._issue_state(str(self.root), 5))
        with patch("nexus_tick.subprocess.run", return_value=gh("not json")):
            self.assertIsNone(nexus_tick._issue_state(str(self.root), 5))
        with patch("nexus_tick.subprocess.run", return_value=gh('{"state": "archived"}')):
            self.assertIsNone(nexus_tick._issue_state(str(self.root), 5))
        with patch("nexus_tick.subprocess.run", side_effect=OSError("no gh")):
            self.assertIsNone(nexus_tick._issue_state(str(self.root), 5))

    def test_tick_pass_retires_through_the_reader(self):
        exp_id = self._parked("GitHub Issue #5: parked")
        service = SimpleNamespace(experiment_service=self.service)

        nexus_tick._retire_parked_experiments(service, lambda number: "closed")

        self.assertEqual(self.service.get_experiment(exp_id).status, STATUS_RETIRED)

    def test_tick_pass_keeps_open_issue_and_never_fails(self):
        exp_id = self._parked("GitHub Issue #5: parked")
        service = SimpleNamespace(experiment_service=self.service)

        nexus_tick._retire_parked_experiments(service, lambda number: "open")
        self.assertEqual(self.service.get_experiment(exp_id).status, STATUS_NEEDS_REVIEW)

        # A broken service or reader must not raise into the tick.
        nexus_tick._retire_parked_experiments(SimpleNamespace(), lambda n: "closed")
        broken = MagicMock()
        broken.experiment_service.retire_orphaned_needs_review.side_effect = RuntimeError("boom")
        nexus_tick._retire_parked_experiments(broken, lambda n: (_ for _ in ()).throw(OSError()))

    def test_main_runs_the_retirement_pass(self):
        exp_id = self._parked("GitHub Issue #5: parked by main")

        class _TickService:
            controller = None

            def __init__(self, experiment_service):
                self.experiment_service = experiment_service

            def abandoned_work(self):
                return []

            def tick(self):
                return SimpleNamespace(acted=False, candidate=None, decision="idle", detail="")

            def close(self):
                pass

        service = _TickService(self.service)
        with patch.object(nexus_tick, "_build_service", return_value=service), \
                patch.object(nexus_tick, "_reconcile_stale_claims"), \
                patch("modules.main_guard.guard_main", return_value=None), \
                patch("modules.nexus_status_issue.update_for"), \
                patch.object(nexus_tick, "_issue_state", return_value="closed"), \
                patch.object(nexus_tick, "_prune_test_tmp"), \
                patch.object(nexus_tick, "_prune_old_logs"), \
                patch.object(nexus_tick, "_update_clis"):
            self.assertEqual(
                nexus_tick.main([
                    "--db-path", str(self.root / "agent.db"),
                    "--repo-root", str(self.root),
                    "--integration-only",
                ]),
                0,
            )

        self.assertEqual(self.service.get_experiment(exp_id).status, STATUS_RETIRED)
        events = [e["event"] for e in self.service.list_activity(experiment_id=exp_id)]
        self.assertIn("experiment_retired", events)

    def test_main_dry_run_changes_nothing(self):
        exp_id = self._parked("GitHub Issue #5: parked by dry run")

        class _TickService:
            controller = None
            experiment_service = None

            def abandoned_work(self):
                return []

            def busy_reason(self):
                return None

            def candidates(self, record_skips=False):
                return []

            def close(self):
                pass

        with patch.object(nexus_tick, "_build_service", return_value=_TickService()), \
                patch.object(nexus_tick, "_issue_state", return_value="closed") as reader:
            self.assertEqual(
                nexus_tick.main([
                    "--db-path", str(self.root / "agent.db"),
                    "--repo-root", str(self.root),
                    "--integration-only", "--dry-run",
                ]),
                0,
            )

        reader.assert_not_called()
        self.assertEqual(self.service.get_experiment(exp_id).status, STATUS_NEEDS_REVIEW)


if __name__ == "__main__":
    unittest.main()
