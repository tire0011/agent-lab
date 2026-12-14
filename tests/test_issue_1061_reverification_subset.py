"""Re-verification subset on an unmapped change (#1061).

In a re-verification (``verification_kind="reverification"``) whose changed
files are partly unmapped, the VM run executes the experiment's own
changed/added test files (plus the importers of its changed modules) and the
fixed smoke set instead of the full suite. Unrelated data or docs inside
``tests/`` (``tests/data.json``, ``tests/README.md``) no longer count as
shared infrastructure there (review of experiment 6de366e6). The full suite
is kept when the change touches shared infrastructure (conftest,
verification_env, run_store schema), an executable Python helper inside
``tests/``, or when no test file changed at all. A plain verification is
unchanged. The choice is visible in the one ``verification_subset`` event of
the run (``fallback_reason`` and ``selection_basis``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modules import targeted_verification as tv
from modules.experiment_service.service_parts import verification as verification_parts
from modules.experiment_service import ExperimentService, STATUS_VERIFYING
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
        _write(self.repo / "modules" / "unused.py", "UNUSED = 1\n")
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n")
        _write(self.repo / "tests" / "test_other.py", "import unittest\n")
        _write(self.repo / "docs" / "notes.md", "# notes\n")
        _git(self.repo, "init", "-q")
        _git(self.repo, "config", "user.email", "test@example.com")
        _git(self.repo, "config", "user.name", "Test")
        self._commit()
        self.base = _git(self.repo, "rev-parse", "HEAD").strip()

    def _commit(self) -> None:
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-q", "-m", "commit")


class SelectReverificationTests(_RepoCase):
    def test_unmapped_change_runs_own_changed_tests_plus_smoke(self) -> None:
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own change\n")
        _write(self.repo / "docs" / "notes.md", "# changed doc\n")
        _write(self.repo / "tests" / "test_suite_environment.py", "import os\n")

        plain = tv.select_tests(
            None, self.repo, changed_paths=["tests/test_worker.py", "docs/notes.md"],
        )
        self.assertEqual(plain.fallback_reason, tv.FALLBACK_UNMAPPED_CHANGE)

        selection = tv.select_reverification_tests(
            None, self.repo, changed_paths=["tests/test_worker.py", "docs/notes.md"],
        )
        self.assertFalse(selection.is_fallback)
        self.assertEqual(
            selection.tests, ["tests/test_suite_environment.py", "tests/test_worker.py"],
        )

    def test_unmapped_change_without_smoke_files_runs_only_own_tests(self) -> None:
        _write(self.repo / "tests" / "test_other.py", "import unittest\n# own change\n")
        _write(self.repo / "docs" / "notes.md", "# changed doc\n")

        selection = tv.select_reverification_tests(
            None, self.repo, changed_paths=["tests/test_other.py", "docs/notes.md"],
        )
        self.assertFalse(selection.is_fallback)
        self.assertEqual(selection.tests, ["tests/test_other.py"])

    def test_unmapped_change_without_any_test_file_runs_the_full_suite(self) -> None:
        _write(self.repo / "docs" / "notes.md", "# changed doc\n")

        selection = tv.select_reverification_tests(
            None, self.repo, changed_paths=["docs/notes.md"],
        )
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_UNMAPPED_CHANGE)
        self.assertEqual(selection.tests, [])

    def test_unmapped_change_with_only_a_deleted_test_runs_the_full_suite(self) -> None:
        (self.repo / "tests" / "test_other.py").unlink()
        _write(self.repo / "docs" / "notes.md", "# changed doc\n")

        selection = tv.select_reverification_tests(
            None, self.repo, changed_paths=["tests/test_other.py", "docs/notes.md"],
        )
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_UNMAPPED_CHANGE)

    def test_shared_infrastructure_keeps_the_full_suite(self) -> None:
        _write(self.repo / "tests" / "conftest.py", "# shared fixture\n")
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")

        selection = tv.select_reverification_tests(
            None, self.repo, changed_paths=["tests/conftest.py", "tests/test_worker.py"],
        )
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_SHARED_INFRASTRUCTURE)

    def test_changed_fixture_includes_unchanged_readers_even_after_deletion(self) -> None:
        _write(self.repo / "tests/test_join.py",
               'from pathlib import Path\nDATA = Path("fixtures") / "sample.json"\n')
        _write(self.repo / "tests/test_open.py",
               'def load(): return open("tests/fixtures/sample.json")\n')
        _write(self.repo / "tests/test_other.py", 'NAME = "other.json"\n')
        fixture = self.repo / "tests/fixtures/sample.json"
        _write(fixture, "[]")
        for deleted in (False, True):
            if deleted:
                fixture.unlink()
            selection = tv.select_reverification_tests(
                None, self.repo, changed_paths=["tests/test_worker.py", "tests/fixtures/sample.json"],
            )
            self.assertEqual(selection.tests, [
                "tests/test_join.py", "tests/test_open.py", "tests/test_worker.py",
            ])

    def test_unrelated_data_and_docs_inside_tests_do_not_force_the_full_suite(self) -> None:
        # Review of 6de366e6: a discoverable test plus unrelated tests/ data
        # or docs is not shared infrastructure in a re-verification.
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")
        _write(self.repo / "tests" / "data.json", "{}\n")
        _write(self.repo / "tests" / "README.md", "# tests\n")
        _write(self.repo / "tests" / "fixtures" / "sample.json", "[]\n")
        _write(self.repo / "tests" / "test_suite_environment.py", "import os\n")
        changed = [
            "tests/test_worker.py", "tests/data.json", "tests/README.md",
            "tests/fixtures/sample.json",
        ]

        plain = tv.select_tests(None, self.repo, changed_paths=changed)
        self.assertEqual(plain.fallback_reason, tv.FALLBACK_SHARED_INFRASTRUCTURE)

        selection = tv.select_reverification_tests(None, self.repo, changed_paths=changed)
        self.assertFalse(selection.is_fallback, selection)
        self.assertEqual(
            selection.tests, ["tests/test_suite_environment.py", "tests/test_worker.py"],
        )
        self.assertEqual(selection.basis, tv.BASIS_REVERIFICATION_OWN_TESTS)

    def test_unrelated_tests_data_with_an_unmapped_doc_still_selects_own_tests(self) -> None:
        _write(self.repo / "tests" / "test_other.py", "import unittest\n# own\n")
        _write(self.repo / "tests" / "data.json", "{}\n")
        _write(self.repo / "docs" / "notes.md", "# changed doc\n")

        selection = tv.select_reverification_tests(
            None, self.repo,
            changed_paths=["tests/test_other.py", "tests/data.json", "docs/notes.md"],
        )
        self.assertEqual(selection.tests, ["tests/test_other.py"])
        self.assertIsNone(selection.fallback_reason)

    def test_only_tests_data_without_a_test_file_runs_the_full_suite(self) -> None:
        _write(self.repo / "tests" / "data.json", "{}\n")
        _write(self.repo / "tests" / "README.md", "# tests\n")

        selection = tv.select_reverification_tests(
            None, self.repo, changed_paths=["tests/data.json", "tests/README.md"],
        )
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_UNMAPPED_CHANGE)
        self.assertEqual(selection.tests, [])

    def test_mapped_modules_keep_their_importers_next_to_own_tests(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")
        _write(self.repo / "tests" / "test_other.py", "import unittest\n# own\n")
        _write(self.repo / "docs" / "notes.md", "# changed doc\n")

        selection = tv.select_reverification_tests(
            None, self.repo,
            changed_paths=["modules/worker.py", "tests/test_other.py", "docs/notes.md"],
        )
        self.assertEqual(selection.tests, ["tests/test_other.py", "tests/test_worker.py"])

    def test_core_shared_infrastructure_keeps_the_full_suite_despite_own_tests(self) -> None:
        for shared in (
            "conftest.py", "tests/conftest.py", "modules/verification_env.py",
            "modules/run_store/schema.py",
        ):
            with self.subTest(shared=shared):
                selection = tv.select_reverification_tests(
                    None, self.repo,
                    changed_paths=[shared, "tests/test_worker.py", "tests/data.json"],
                )
                self.assertEqual(selection.fallback_reason, tv.FALLBACK_SHARED_INFRASTRUCTURE)

    def test_executable_python_helper_inside_tests_keeps_the_full_suite(self) -> None:
        _write(self.repo / "tests" / "fake_server.py", "# helper\n")
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")

        selection = tv.select_reverification_tests(
            None, self.repo, changed_paths=["tests/fake_server.py", "tests/test_worker.py"],
        )
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_SHARED_INFRASTRUCTURE)

    def test_mapped_change_selects_the_same_subset_as_a_plain_verification(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")

        plain = tv.select_tests(None, self.repo, changed_paths=["modules/worker.py"])
        reverify = tv.select_reverification_tests(None, self.repo, changed_paths=["modules/worker.py"])
        self.assertFalse(plain.is_fallback)
        self.assertEqual(reverify, plain)
        self.assertEqual(reverify.basis, tv.BASIS_MAPPED)

    def test_diff_input_is_read_like_select_tests(self) -> None:
        diff = (
            "diff --git a/tests/test_other.py b/tests/test_other.py\n"
            "--- a/tests/test_other.py\n+++ b/tests/test_other.py\n"
            "diff --git a/tests/data.json b/tests/data.json\n"
            "--- a/tests/data.json\n+++ b/tests/data.json\n"
        )
        selection = tv.select_reverification_tests(diff, self.repo)
        self.assertEqual(selection.tests, ["tests/test_other.py"])
        quoted = 'diff --git "a/tests/x y.py" "b/tests/x y.py"\n'
        self.assertEqual(
            tv.select_reverification_tests(quoted, self.repo).fallback_reason,
            tv.FALLBACK_PARSE_ERROR,
        )
        self.assertEqual(
            tv.select_reverification_tests(None, self.repo).fallback_reason,
            tv.FALLBACK_PARSE_ERROR,
        )

    def test_a_one_shot_iterator_of_paths_is_read_once(self) -> None:
        changed = iter(["tests/test_other.py", "tests/data.json"])
        selection = tv.select_reverification_tests(None, self.repo, changed_paths=changed)
        self.assertEqual(selection.tests, ["tests/test_other.py"])

    def test_other_fallbacks_are_kept_unchanged(self) -> None:
        for changed, reason in (
            ([], tv.FALLBACK_EMPTY_SELECTION),
            (["/etc/passwd"], tv.FALLBACK_PARSE_ERROR),
        ):
            selection = tv.select_reverification_tests(None, self.repo, changed_paths=changed)
            self.assertEqual(selection.fallback_reason, reason, changed)

    # -- crashes, halfway failures and repeated calls -------------------------

    def test_repeated_calls_give_the_same_answer_and_leave_the_tree_untouched(self) -> None:
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")
        _write(self.repo / "tests" / "data.json", "{}\n")
        before = sorted(str(p.relative_to(self.repo)) for p in self.repo.rglob("*") if ".git" not in p.parts)
        changed = ["tests/test_worker.py", "tests/data.json"]

        first = tv.select_reverification_tests(None, self.repo, changed_paths=changed)
        second = tv.select_reverification_tests(None, self.repo, changed_paths=changed)

        self.assertEqual(first, second)
        self.assertEqual(first.basis, second.basis)
        after = sorted(str(p.relative_to(self.repo)) for p in self.repo.rglob("*") if ".git" not in p.parts)
        self.assertEqual(before, after)
        self.assertEqual(_git(self.repo, "status", "--porcelain").splitlines(),
                         [" M tests/test_worker.py", "?? tests/data.json"])

    def test_a_crash_inside_the_plain_selector_falls_back(self) -> None:
        with patch.object(tv, "select_tests", side_effect=RuntimeError("boom")):
            selection = tv.select_reverification_tests(
                None, self.repo, changed_paths=["tests/test_worker.py", "tests/data.json"],
            )
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_PARSE_ERROR)
        self.assertEqual(selection.tests, [])

    def test_a_tree_that_becomes_unsafe_halfway_falls_back(self) -> None:
        real_scan = tv.scan_test_tree
        calls = {"n": 0}

        def flaky_scan(root):
            calls["n"] += 1
            if calls["n"] == 1:
                return real_scan(root)
            raise tv.UnsafeTree("tests/ changed between scans")

        with patch.object(tv, "scan_test_tree", side_effect=flaky_scan):
            # The unmapped doc lets select_tests scan first; the second scan breaks.
            selection = tv.select_reverification_tests(
                None, self.repo, changed_paths=["tests/test_worker.py", "docs/notes.md"],
            )
        self.assertEqual(calls["n"], 2)
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_UNSAFE_TREE)

    def test_a_present_but_unscanned_own_test_is_never_guessed(self) -> None:
        real_scan = tv.scan_test_tree

        def scan_missing_own(root, **kwargs):
            tree = dict(real_scan(root, **kwargs))
            tree.pop("tests/test_worker.py", None)
            return tree

        with patch.object(tv, "scan_test_tree", side_effect=scan_missing_own):
            selection = tv.select_reverification_tests(
                None, self.repo, changed_paths=["tests/test_worker.py", "tests/data.json"],
            )
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_UNSAFE_TREE)

    def test_a_crash_while_mapping_importers_falls_back(self) -> None:
        with patch.object(tv, "_importers", side_effect=RuntimeError("boom")):
            selection = tv.select_reverification_tests(
                None, self.repo,
                changed_paths=["tests/test_worker.py", "tests/data.json", "docs/notes.md"],
            )
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_PARSE_ERROR)

    def test_plain_select_tests_still_falls_back_on_unmapped_change(self) -> None:
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")
        _write(self.repo / "docs" / "notes.md", "# changed doc\n")

        selection = tv.select_tests(
            None, self.repo, changed_paths=["tests/test_worker.py", "docs/notes.md"],
        )
        self.assertEqual(selection.fallback_reason, tv.FALLBACK_UNMAPPED_CHANGE)


class ReverificationWiringTests(_RepoCase):
    def setUp(self) -> None:
        super().setUp()
        self.service = ExperimentService(
            db_path=str(self.root / "db.sqlite"), repo_root=str(self.repo),
            worktrees_root=str(self.root / "worktrees"), test_python_executable=sys.executable,
            experiment_log_dir=str(self.root / "logs"), max_repair_iterations=0,
            worker_factory=lambda _: None, plan_worker_factory=lambda _: None,
        )
        self.addCleanup(self.service.close)

    def _run(self, runner_effect=None, **verify_kwargs) -> tuple[list[dict], str]:
        """One ``_verify`` with a fake runner; ``(runner calls, experiment id)``."""
        calls: list[dict] = []

        def fake_runner(command, **kwargs):
            calls.append({"command": list(command), **kwargs})
            if runner_effect is not None:
                return runner_effect(command, **kwargs)
            return _passed()

        experiment = self.service.create_experiment("Re-verify a change")
        self._last_id = experiment.id
        self.service._force_status(
            experiment.id, STATUS_VERIFYING, base_commit_sha=self.base,
        )
        env = {"NEXUS_TIMING_CHECK": "0", "NEXUS_TARGETED_VERIFICATION": "1"}
        with patch.dict(os.environ, env), patch(RUNNER, side_effect=fake_runner):
            self.service._verify(experiment.id, str(self.repo), **verify_kwargs)
        return calls, experiment.id

    def _one_event(self, experiment_id: str, size: int, reason: str) -> dict:
        path = self.service.experiment_log_path(experiment_id)
        with open(path, "r", encoding="utf-8") as fh:
            events = [json.loads(line) for line in fh if line.strip()]
        subset_events = [event for event in events if event["event"] == "verification_subset"]
        self.assertEqual(len(subset_events), 1, events)
        event = subset_events[0]
        self.assertEqual(event["subset_size"], size)
        self.assertEqual(event["fallback_reason"], reason)
        return event

    def test_reverification_unmapped_runs_own_tests_plus_smoke(self) -> None:
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")
        _write(self.repo / "docs" / "notes.md", "# changed doc\n")
        _write(self.repo / "tests" / "test_suite_environment.py", "import os\n")

        calls, experiment_id = self._run(verification_kind="reverification")

        self.assertEqual(
            calls[0]["command"],
            _targeted("tests/test_suite_environment.py", "tests/test_worker.py"),
        )
        event = self._one_event(experiment_id, 2, "")
        self.assertEqual(event["verification_kind"], "reverification")
        self.assertEqual(event["selection_basis"], tv.BASIS_REVERIFICATION_OWN_TESTS)
        self.assertEqual(
            event["tests"], "tests/test_suite_environment.py, tests/test_worker.py",
        )

    def test_reverification_with_unrelated_tests_data_runs_own_tests_plus_smoke(self) -> None:
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")
        _write(self.repo / "tests" / "data.json", "{}\n")
        _write(self.repo / "tests" / "README.md", "# tests\n")
        _write(self.repo / "tests" / "test_suite_environment.py", "import os\n")

        calls, experiment_id = self._run(verification_kind="reverification")

        self.assertEqual(
            calls[0]["command"],
            _targeted("tests/test_suite_environment.py", "tests/test_worker.py"),
        )
        event = self._one_event(experiment_id, 2, "")
        self.assertEqual(event["selection_basis"], tv.BASIS_REVERIFICATION_OWN_TESTS)

    def test_plain_verification_with_tests_data_still_runs_the_full_suite(self) -> None:
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")
        _write(self.repo / "tests" / "data.json", "{}\n")

        calls, experiment_id = self._run()

        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        event = self._one_event(experiment_id, 0, tv.FALLBACK_SHARED_INFRASTRUCTURE)
        self.assertEqual(event["selection_basis"], "")

    def test_mapped_reverification_logs_the_mapped_basis(self) -> None:
        _write(self.repo / "modules" / "worker.py", "VALUE = 2\n")

        calls, experiment_id = self._run(verification_kind="reverification")

        self.assertEqual(calls[0]["command"], _targeted("tests/test_worker.py"))
        event = self._one_event(experiment_id, 1, "")
        self.assertEqual(event["selection_basis"], tv.BASIS_MAPPED)

    def test_reverification_run_store_schema_change_runs_the_full_suite(self) -> None:
        _write(self.repo / "modules" / "run_store" / "schema.py", "SCHEMA = 1\n")
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")

        calls, experiment_id = self._run(verification_kind="reverification")

        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        self._one_event(experiment_id, 0, tv.FALLBACK_SHARED_INFRASTRUCTURE)

    # -- interrupted, crashed and repeated runs -------------------------------

    def test_crashing_reverification_selector_runs_the_full_suite(self) -> None:
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")
        _write(self.repo / "docs" / "notes.md", "# changed doc\n")
        with patch.object(
            verification_parts, "select_reverification_tests", side_effect=RuntimeError("boom"),
        ):
            calls, experiment_id = self._run(verification_kind="reverification")

        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        event = self._one_event(experiment_id, 0, "selection_error")
        self.assertEqual(event["selection_basis"], "")

    def test_runner_crash_still_logs_exactly_one_event_with_the_choice(self) -> None:
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")
        _write(self.repo / "tests" / "data.json", "{}\n")

        def crash(_command, **_kwargs):
            raise RuntimeError("runner crashed")

        with self.assertRaises(RuntimeError):
            self._run(runner_effect=crash, verification_kind="reverification")

        event = self._one_event(self._last_id, 1, "")
        self.assertFalse(event["completed"])
        self.assertEqual(event["selection_basis"], tv.BASIS_REVERIFICATION_OWN_TESTS)

    def test_interrupted_runner_still_logs_exactly_one_event(self) -> None:
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")
        _write(self.repo / "docs" / "notes.md", "# changed doc\n")

        def interrupt(_command, **_kwargs):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self._run(runner_effect=interrupt, verification_kind="reverification")

        event = self._one_event(self._last_id, 1, "")
        self.assertFalse(event["completed"])

    def test_repeated_reverifications_log_one_consistent_event_each(self) -> None:
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")
        _write(self.repo / "tests" / "data.json", "{}\n")

        first_calls, first = self._run(verification_kind="reverification")
        second_calls, second = self._run(verification_kind="reverification")

        self.assertEqual(first_calls[0]["command"], second_calls[0]["command"])
        self.assertEqual(
            self._one_event(first, 1, "")["tests"], self._one_event(second, 1, "")["tests"],
        )

    def test_reverification_shared_infrastructure_runs_the_full_suite(self) -> None:
        _write(self.repo / "tests" / "conftest.py", "# shared fixture\n")
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")

        calls, experiment_id = self._run(verification_kind="reverification")

        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        event = self._one_event(experiment_id, 0, tv.FALLBACK_SHARED_INFRASTRUCTURE)
        self.assertEqual(event["verification_kind"], "reverification")

    def test_reverification_without_any_changed_test_runs_the_full_suite(self) -> None:
        _write(self.repo / "docs" / "notes.md", "# changed doc\n")

        calls, experiment_id = self._run(verification_kind="reverification")

        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        self._one_event(experiment_id, 0, tv.FALLBACK_UNMAPPED_CHANGE)

    def test_plain_verification_unmapped_still_runs_the_full_suite(self) -> None:
        _write(self.repo / "tests" / "test_worker.py", "from modules.worker import VALUE\n# own\n")
        _write(self.repo / "docs" / "notes.md", "# changed doc\n")

        calls, experiment_id = self._run()

        self.assertEqual(calls[0]["command"], FULL_COMMAND)
        event = self._one_event(experiment_id, 0, tv.FALLBACK_UNMAPPED_CHANGE)
        self.assertEqual(event["verification_kind"], "verification")


if __name__ == "__main__":
    unittest.main()
