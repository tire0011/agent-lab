"""Wiring of the targeted verification subset into the VM test run (#989 part 2).

``_verify`` - and with it every parked re-verification, which routes through
``service._verify`` - passes the ``select_tests`` result as explicit test
paths to ``run_verification_test_monitored`` unless the kill switch
``NEXUS_TARGETED_VERIFICATION=0`` is set, the selection falls back, or a
custom test command is configured. Each local run logs exactly one
``verification_subset`` event with ``subset_size``, ``fallback_reason`` and
``runtime_seconds`` - also when the runner raises. The GitHub CI ``unittest``
check is the merge gate and is not touched here.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from modules import targeted_verification as tv
from modules.experiment_service import ExperimentService, STATUS_VERIFYING
from modules.experiment_service.service_parts import verification as verification_parts
from modules.experiment_service.service_parts.verification import (
    _TARGETED_UNITTEST_SOURCE,
    targeted_test_command,
)
from modules.verification_runner import VerificationRunResult, run_verification_test_monitored

RUNNER = "modules.experiment_service.service_parts.verification.run_verification_test_monitored"
FULL_COMMAND = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]


def _targeted(*paths: str) -> list[str]:
    return [sys.executable, "-c", _TARGETED_UNITTEST_SOURCE, *paths]


def _passed(total: int | None = 5) -> VerificationRunResult:
    return VerificationRunResult(0, "ok", "", False, None, 5, tests_total=total)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, text=True, capture_output=True,
    ).stdout


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class _RepoCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        _write(self.repo / "modules" / "__init__.py", "")
        _write(self.repo / "modules" / "worker.py", "VALUE = 1\n")
        _write(self.repo / "modules" / "other.py", "OTHER = 1\n")
        _write(self.repo / "modules" / "unused.py", "UNUSED = 1\n")
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n")
        _write(self.repo / "tests" / "test_other.py", "import modules.other\n")
        _write(self.repo / "live_tests" / "test_live.py", "from modules.worker import VALUE\n")
        _git(self.repo, "init", "-q")
        _git(self.repo, "config", "user.email", "test@example.com")
        _git(self.repo, "config", "user.name", "Test")
        self._commit()
        self.base = _git(self.repo, "rev-parse", "HEAD").strip()

    def _commit(self) -> None:
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-q", "-m", "commit")


class TargetedWiringTests(_RepoCase):
    def setUp(self) -> None:
        super().setUp()
        self.service = self._make_service()

    def _make_service(self, test_command: list[str] | None = None) -> ExperimentService:
        service = ExperimentService(
            db_path=str(self.root / "db.sqlite"), repo_root=str(self.repo),
            worktrees_root=str(self.root / "worktrees"), test_python_executable=sys.executable,
            experiment_log_dir=str(self.root / "logs"), max_repair_iterations=0,
            worker_factory=lambda _: None, plan_worker_factory=lambda _: None,
            test_command=test_command,
        )
        self.addCleanup(service.close)
        return service

    def _run(self, targeted: str = "1", *, runner_effect=None, base: str | None = "default",
             **verify_kwargs) -> tuple[list[dict], str]:
        """One ``_verify`` with a fake runner; ``(runner calls, experiment id)``."""
        calls: list[dict] = []

        def fake_runner(command, **kwargs):
            calls.append({"command": list(command), **kwargs})
            if runner_effect is not None:
                return runner_effect(command, **kwargs)
            return _passed()

        experiment = self.service.create_experiment("Change worker behavior")
        self.service._force_status(
            experiment.id, STATUS_VERIFYING,
            base_commit_sha=self.base if base == "default" else base,
        )
        env = {"NEXUS_TIMING_CHECK": "0", "NEXUS_TARGETED_VERIFICATION": targeted}
        with patch.dict(os.environ, env), patch(RUNNER, side_effect=fake_runner):
            try:
                self.service._verify(experiment.id, str(self.repo), **verify_kwargs)
            finally:
                self._last_id = experiment.id
        return calls, experiment.id

    def _subset_events(self, experiment_id: str) -> list[dict]:
        path = self.service.experiment_log_path(experiment_id)
        with open(path, "r", encoding="utf-8") as fh:
            events = [json.loads(line) for line in fh if line.strip()]
        return [event for event in events if event["event"] == "verification_subset"]

    def _one_event(self, experiment_id: str, size: int, reason: str) -> dict:
        events = self._subset_events(experiment_id)
        self.assertEqual(len(events), 1, events)
        event = events[0]
        for field in ("subset_size", "fallback_reason", "runtime_seconds"):
            self.assertIn(field, event)
        self.assertEqual(event["subset_size"], size)
        self.assertEqual(event["fallback_reason"], reason)
        self.assertIsInstance(event["runtime_seconds"], (int, float))
        self.assertGreaterEqual(event["runtime_seconds"], 0)
        return event

    # -- the production command ------------------------------------------------

    def test_selected_paths_are_passed_explicitly_to_the_production_runner(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")

        calls, experiment_id = self._run()

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["command"], _targeted("tests/test_worker.py"))
        event = self._one_event(experiment_id, 1, "")
        self.assertEqual(event["tests"], "tests/test_worker.py")
        self.assertEqual(event["verification_kind"], "verification")
        self.assertTrue(event["completed"])

    def test_selection_sees_committed_and_uncommitted_work_against_the_base(self) -> None:
        # Part of the implementation is already committed (a GitHub checkpoint),
        # the rest is still uncommitted: both must select their tests.
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")
        self._commit()
        _write(self.repo / "modules" / "other.py", "OTHER = 2\n")

        calls, experiment_id = self._run()

        self.assertEqual(
            calls[0]["command"], _targeted("tests/test_other.py", "tests/test_worker.py"),
        )
        self._one_event(experiment_id, 2, "")

    def test_untracked_new_test_file_is_selected(self) -> None:
        _write(self.repo / "tests" / "test_new.py", "import unittest\n")

        calls, experiment_id = self._run()

        self.assertEqual(calls[0]["command"], _targeted("tests/test_new.py"))
        self._one_event(experiment_id, 1, "")

    def test_files_outside_the_suite_are_never_selected(self) -> None:
        # live_tests/ imports the changed module too, but is not part of the
        # full ``discover -s tests`` suite, so it is not part of the subset.
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")

        calls, _ = self._run()

        self.assertNotIn("live_tests/test_live.py", calls[0]["command"])

    def test_live_test_change_alone_runs_the_full_suite(self) -> None:
        _write(self.repo / "live_tests" / "test_live.py", "VALUE = 3\n")

        calls, experiment_id = self._run()

        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        self._one_event(experiment_id, 0, tv.FALLBACK_UNMAPPED_CHANGE)

    # -- full-suite fallbacks --------------------------------------------------

    def test_fallback_runs_the_full_suite_without_paths(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")
        _write(self.repo / "tests" / "conftest.py", "# shared fixture\n")

        calls, experiment_id = self._run()

        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        self._one_event(experiment_id, 0, tv.FALLBACK_SHARED_INFRASTRUCTURE)

    def test_shared_file_in_a_directory_with_a_space_runs_the_full_suite(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")
        _write(self.repo / "some dir" / "conftest.py", "# shared\n")

        calls, experiment_id = self._run()

        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        self._one_event(experiment_id, 0, tv.FALLBACK_SHARED_INFRASTRUCTURE)

    def test_change_without_a_covering_test_runs_the_full_suite(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")
        _write(self.repo / "modules" / "unused.py", "UNUSED = 2\n")

        calls, experiment_id = self._run()

        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        self._one_event(experiment_id, 0, tv.FALLBACK_UNMAPPED_CHANGE)

    def test_kill_switch_runs_the_full_suite_and_still_logs_the_event(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")

        calls, experiment_id = self._run(targeted="0")

        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        self._one_event(experiment_id, 0, "disabled")

    def test_custom_test_command_is_never_rewritten(self) -> None:
        custom = ["{python}", "benchmarks/run.py", "discover", "--fast"]
        self.service = self._make_service(test_command=custom)
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")

        calls, experiment_id = self._run()

        self.assertEqual(calls[0]["command"], [sys.executable, "benchmarks/run.py", "discover", "--fast"])
        self._one_event(experiment_id, 0, "unsupported_command")

    def test_explicit_default_command_is_still_targeted(self) -> None:
        self.service = self._make_service(
            test_command=["{python}", "-m", "unittest", "discover", "-s", "tests", "-v"],
        )
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")

        calls, _ = self._run()

        self.assertEqual(calls[0]["command"], _targeted("tests/test_worker.py"))

    def test_missing_base_commit_runs_the_full_suite(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")

        calls, experiment_id = self._run(base=None)

        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        self._one_event(experiment_id, 0, "no_base_commit")

    def test_unreadable_diff_runs_the_full_suite(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")
        # A base that does not exist: the complete diff cannot be obtained.
        calls, experiment_id = self._run(base="0" * 40)

        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        self._one_event(experiment_id, 0, "diff_unavailable")

    def test_crashing_selector_runs_the_full_suite(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")
        with patch.object(verification_parts, "select_tests", side_effect=RuntimeError("boom")):
            calls, experiment_id = self._run()

        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        self._one_event(experiment_id, 0, "selection_error")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "needs FIFOs")
    def test_test_named_fifo_does_not_block_and_runs_the_full_suite(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")
        # Ignored by git, so staging never touches it - only the scan sees it.
        _write(self.repo / ".git" / "info" / "exclude", "tests/test_fifo.py\n")
        os.mkfifo(self.repo / "tests" / "test_fifo.py")
        outcome: dict = {}

        def run() -> None:
            outcome["result"] = self._run()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(timeout=60)
        self.assertFalse(thread.is_alive(), "the selector blocked on a FIFO")
        calls, experiment_id = outcome["result"]
        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        self._one_event(experiment_id, 0, tv.FALLBACK_UNSAFE_TREE)

    # -- interrupted, crashed and repeated runs -------------------------------

    def test_runner_exception_still_logs_exactly_one_event(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")

        def crash(_command, **_kwargs):
            raise RuntimeError("runner crashed")

        with self.assertRaises(RuntimeError):
            self._run(runner_effect=crash)

        event = self._one_event(self._last_id, 1, "")
        self.assertFalse(event["completed"])

    def test_runner_exception_on_a_full_suite_run_logs_the_fallback(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")

        def crash(_command, **_kwargs):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self._run(targeted="0", runner_effect=crash)

        event = self._one_event(self._last_id, 0, "disabled")
        self.assertFalse(event["completed"])

    def test_targeted_run_neither_uses_nor_overwrites_the_full_suite_total(self) -> None:
        self.service._remember_test_total(500)
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")

        calls, _ = self._run(runner_effect=lambda *_a, **_k: _passed(total=3))
        self.assertIsNone(calls[0]["expected_total"])
        self.assertEqual(self.service._get_expected_test_total(), 500)

        # Run again with the kill switch: the full suite still sees its own total.
        calls, _ = self._run(targeted="0", runner_effect=lambda *_a, **_k: _passed(total=900))
        self.assertEqual(calls[0]["expected_total"], 500)
        self.assertEqual(self.service._get_expected_test_total(), 900)

    def test_each_run_logs_its_own_single_event(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")

        _, first = self._run()
        _, second = self._run()

        self._one_event(first, 1, "")
        self._one_event(second, 1, "")

    def test_reverification_kind_is_logged(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")

        calls, experiment_id = self._run(verification_kind="reverification")

        self.assertEqual(calls[0]["command"], _targeted("tests/test_worker.py"))
        event = self._one_event(experiment_id, 1, "")
        self.assertEqual(event["verification_kind"], "reverification")


class SelectTestsTests(_RepoCase):
    def test_changed_paths_select_importers_and_changed_tests(self) -> None:
        selection = tv.select_tests(
            None, self.repo, changed_paths=["modules/worker.py", "tests/test_other.py"],
        )
        self.assertEqual(selection, tv.Selection(["tests/test_other.py", "tests/test_worker.py"], None))

    def test_smoke_tests_are_added_only_to_a_real_selection(self) -> None:
        _write(self.repo / "tests" / "test_suite_environment.py", "import os\n")
        selection = tv.select_tests(None, self.repo, changed_paths=["modules/worker.py"])
        self.assertEqual(selection.tests, ["tests/test_suite_environment.py", "tests/test_worker.py"])
        self.assertEqual(
            tv.select_tests(None, self.repo, changed_paths=[]).fallback_reason,
            tv.FALLBACK_EMPTY_SELECTION,
        )

    def test_deleted_test_alone_is_an_empty_selection(self) -> None:
        (self.repo / "tests" / "test_other.py").unlink()
        selection = tv.select_tests(None, self.repo, changed_paths=["tests/test_other.py"])
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_EMPTY_SELECTION)

    def test_non_test_file_in_tests_is_shared(self) -> None:
        selection = tv.select_tests(
            None, self.repo, changed_paths=["modules/worker.py", "tests/fake_server.py"],
        )
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_SHARED_INFRASTRUCTURE)

    def test_quoted_or_spaced_diff_header_is_a_parse_error(self) -> None:
        ordinary = (
            "diff --git a/modules/worker.py b/modules/worker.py\n"
            "--- a/modules/worker.py\n+++ b/modules/worker.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n"
        )
        self.assertFalse(tv.select_tests(ordinary, self.repo).is_fallback)
        for header in (
            'diff --git "a/some dir/conftest.py" "b/some dir/conftest.py"\n',
            "diff --git a/some dir/conftest.py b/some dir/conftest.py\n",
        ):
            selection = tv.select_tests(ordinary + header, self.repo)
            self.assertEqual(selection.fallback_reason, tv.FALLBACK_PARSE_ERROR, header)

    def test_invalid_supplied_paths_are_a_parse_error(self) -> None:
        for path in ("", "/etc/passwd", "../outside.py", "./modules/worker.py"):
            selection = tv.select_tests(None, self.repo, changed_paths=["modules/worker.py", path])
            self.assertEqual(selection.fallback_reason, tv.FALLBACK_PARSE_ERROR, path)

    def test_symlinked_test_file_is_unsafe(self) -> None:
        os.symlink(self.repo / "modules" / "worker.py", self.repo / "tests" / "test_link.py")
        selection = tv.select_tests(None, self.repo, changed_paths=["modules/worker.py"])
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_UNSAFE_TREE)

    def test_symlinked_tests_directory_is_unsafe(self) -> None:
        other = self.root / "elsewhere"
        (self.repo / "tests").rename(other)
        os.symlink(other, self.repo / "tests")
        selection = tv.select_tests(None, self.repo, changed_paths=["modules/worker.py"])
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_UNSAFE_TREE)

    def test_unparsable_or_oversized_test_file_is_unsafe(self) -> None:
        _write(self.repo / "tests" / "test_broken.py", "def (:\n")
        selection = tv.select_tests(None, self.repo, changed_paths=["modules/worker.py"])
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_UNSAFE_TREE)
        (self.repo / "tests" / "test_broken.py").unlink()
        with patch.object(tv, "MAX_SCAN_BYTES", 4):
            selection = tv.select_tests(None, self.repo, changed_paths=["modules/worker.py"])
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_UNSAFE_TREE)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "needs FIFOs")
    def test_fifo_is_never_opened_for_reading(self) -> None:
        os.mkfifo(self.repo / "tests" / "test_fifo.py")
        result: dict = {}
        thread = threading.Thread(
            target=lambda: result.setdefault(
                "selection", tv.select_tests(None, self.repo, changed_paths=["modules/worker.py"]),
            ),
            daemon=True,
        )
        thread.start()
        thread.join(timeout=30)
        self.assertFalse(thread.is_alive(), "select_tests blocked on a FIFO")
        self.assertEqual(result["selection"].fallback_reason, tv.FALLBACK_UNSAFE_TREE)


class TargetedCommandTests(unittest.TestCase):
    """The production targeted command against a real suite (no fakes)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        _write(self.repo / "tests" / "helper_values.py", "ANSWER = 42\n")
        _write(
            self.repo / "tests" / "test_alpha.py",
            "import unittest\nfrom helper_values import ANSWER\n\n"
            "class Alpha(unittest.TestCase):\n"
            "    def test_ok(self):\n        self.assertEqual(ANSWER, 42)\n"
            "    def test_bad(self):\n        self.assertEqual(ANSWER, 0)\n",
        )
        _write(
            self.repo / "tests" / "test_beta.py",
            "import unittest\n\nclass Beta(unittest.TestCase):\n"
            "    def test_ok(self):\n        pass\n",
        )
        _write(self.repo / "tests" / "test_empty.py", "VALUE = 1\n")

    def _monitored(self, command: list[str]):
        return run_verification_test_monitored(
            command, cwd=str(self.repo), run_id="targeted-real",
            test_log_dir=str(self.repo / "logs"), prune_logs=False,
            test_env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )

    def test_ids_and_totals_match_the_full_discover_suite(self) -> None:
        full = self._monitored(FULL_COMMAND)
        targeted = self._monitored(targeted_test_command(sys.executable, ["tests/test_alpha.py"]))

        self.assertEqual(targeted.exit_code, 1)
        self.assertEqual(targeted.tests_total, 2)
        self.assertEqual(targeted.failed_test_ids, full.failed_test_ids)
        self.assertTrue(targeted.failed_test_ids)
        self.assertTrue(set(targeted.observed_test_ids) <= set(full.observed_test_ids))

    def test_passing_subset_exits_zero(self) -> None:
        run = self._monitored(targeted_test_command(sys.executable, ["tests/test_beta.py"]))
        self.assertEqual(run.exit_code, 0)
        self.assertEqual(run.tests_total, 1)

    def test_zero_collected_tests_is_never_a_pass(self) -> None:
        run = self._monitored(targeted_test_command(sys.executable, ["tests/test_empty.py"]))
        self.assertEqual(run.exit_code, 5)

    def test_only_suite_files_are_accepted(self) -> None:
        for paths in ([], ["live_tests/test_x.py"], ["tests/helper_values.py"], ["-v"]):
            with self.assertRaises(ValueError, msg=paths):
                targeted_test_command(sys.executable, paths)


if __name__ == "__main__":
    unittest.main()
