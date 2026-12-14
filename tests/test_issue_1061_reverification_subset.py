"""Re-verification subset on an unmapped change (#1061).

In a re-verification (``verification_kind="reverification"``) whose changed
files are unmapped (``select_tests`` would fall back with
``unmapped_change``), the VM run executes the experiment's own changed/added
test files plus the fixed smoke set instead of the full suite. The full
suite is kept when the change touches shared infrastructure (conftest,
verification_env, run_store schema, a non-test file inside ``tests/``) or
when no test file changed at all. A plain verification is unchanged: an
unmapped change still runs the full suite. The choice is visible in the one
``verification_subset`` event of the run.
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

    def test_non_test_file_inside_tests_keeps_the_full_suite(self) -> None:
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

    def test_other_fallbacks_are_kept_unchanged(self) -> None:
        for changed, reason in (
            ([], tv.FALLBACK_EMPTY_SELECTION),
            (["/etc/passwd"], tv.FALLBACK_PARSE_ERROR),
        ):
            selection = tv.select_reverification_tests(None, self.repo, changed_paths=changed)
            self.assertEqual(selection.fallback_reason, reason, changed)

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

    def _run(self, **verify_kwargs) -> tuple[list[dict], str]:
        """One ``_verify`` with a fake runner; ``(runner calls, experiment id)``."""
        calls: list[dict] = []

        def fake_runner(command, **kwargs):
            calls.append({"command": list(command), **kwargs})
            return _passed()

        experiment = self.service.create_experiment("Re-verify a change")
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
        self.assertEqual(
            event["tests"], "tests/test_suite_environment.py, tests/test_worker.py",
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
