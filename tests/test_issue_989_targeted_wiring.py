"""Wiring of the targeted verification subset into the VM test run (#989 part 2).

``_verify`` (and with it every re-verification, which routes through
``service._verify``) must pass the ``select_tests`` result as explicit test
selectors to ``run_verification_test_monitored`` - unless the kill switch
``NEXUS_TARGETED_VERIFICATION=0`` is set or the selection falls back - and
log exactly one ``verification_subset`` event per run with ``subset_size``,
``fallback_reason`` and ``runtime_seconds``. The GitHub CI ``unittest``
check is the merge gate and is not touched here.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

from modules.experiment_service import ExperimentService, STATUS_VERIFYING
from modules.experiment_service.service_parts.verification import _with_selected_paths
from modules.verification_runner import VerificationRunResult

# A patched name is looked up in the parts module that uses it, so the fake
# runner is installed in the verification parts module.
_SERVICE_LOOKUPS = {
    "run_verification_test_monitored": (
        "modules.experiment_service.service_parts.verification",
    ),
}

BASE_COMMAND = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
PYTEST_COMMAND = [sys.executable, "-m", "pytest", "-v"]


@contextmanager
def _patch_service(name: str, **kwargs):
    mock = MagicMock(**kwargs)
    with ExitStack() as stack:
        for module in _SERVICE_LOOKUPS[name]:
            stack.enter_context(patch(f"{module}.{name}", new=mock))
        yield mock


def _passed() -> VerificationRunResult:
    return VerificationRunResult(0, "ok", "", False, None, 5)


class TargetedWiringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.repo = root / "repo"
        (self.repo / "modules").mkdir(parents=True)
        (self.repo / "tests").mkdir()
        (self.repo / "modules" / "worker.py").write_text("VALUE = 1\n", encoding="utf-8")
        (self.repo / "tests" / "test_worker.py").write_text(
            "from modules.worker import VALUE\n", encoding="utf-8",
        )
        self._git("init", "-q")
        self._git("config", "user.email", "test@example.com")
        self._git("config", "user.name", "Test")
        self._commit()
        self.service = self._make_service(root)
        self.addCleanup(self.service.close)
        self.addCleanup(self.tmp.cleanup)

    def _make_service(self, root: Path, test_command: list[str] | None = None) -> ExperimentService:
        return ExperimentService(
            db_path=str(root / "db.sqlite"), repo_root=str(self.repo),
            worktrees_root=str(root / "worktrees"), test_python_executable=sys.executable,
            experiment_log_dir=str(root / "logs"), max_repair_iterations=0,
            worker_factory=lambda _: None, plan_worker_factory=lambda _: None,
            test_command=test_command,
        )

    def _git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=self.repo, check=True, text=True, capture_output=True,
        ).stdout

    def _commit(self) -> None:
        self._git("add", ".")
        self._git("commit", "-q", "-m", "commit")

    def _change_worker(self) -> None:
        (self.repo / "modules" / "worker.py").write_text("VALUE = 2\n", encoding="utf-8")

    def _verify(self) -> str:
        experiment = self.service.create_experiment("Change worker behavior")
        sha = self._git("rev-parse", "HEAD").strip()
        self.service._force_status(experiment.id, STATUS_VERIFYING, base_commit_sha=sha)
        self.service._verify(experiment.id, str(self.repo))
        return experiment.id

    def _events(self, experiment_id: str) -> list[dict]:
        path = self.service.experiment_log_path(experiment_id)
        with open(path, "r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def _subset_events(self, experiment_id: str) -> list[dict]:
        return [e for e in self._events(experiment_id) if e["event"] == "verification_subset"]

    def _run_with_fake_runner(self, targeted: str) -> tuple[MagicMock, str]:
        env = {"NEXUS_TIMING_CHECK": "0", "NEXUS_TARGETED_VERIFICATION": targeted}
        with patch.dict(os.environ, env):
            with _patch_service(
                "run_verification_test_monitored", side_effect=lambda *a, **k: _passed(),
            ) as runner:
                experiment_id = self._verify()
        return runner, experiment_id

    def _assert_event_fields(self, event: dict, subset_size: int, fallback_reason: str) -> None:
        for field in ("subset_size", "fallback_reason", "runtime_seconds"):
            self.assertIn(field, event)
        self.assertEqual(event["subset_size"], subset_size)
        self.assertEqual(event["fallback_reason"], fallback_reason)
        self.assertIsInstance(event["runtime_seconds"], (int, float))
        self.assertGreaterEqual(event["runtime_seconds"], 0)

    def test_selected_tests_are_passed_to_the_runner_and_event_logged(self) -> None:
        self._change_worker()

        runner, experiment_id = self._run_with_fake_runner(targeted="1")

        runner.assert_called_once()
        command = runner.call_args.args[0]
        # The default unittest-discover command cannot take trailing file
        # paths, so each selected test file is passed as a -k module selector.
        self.assertEqual(command[: len(BASE_COMMAND)], BASE_COMMAND)
        tail = command[len(BASE_COMMAND):]
        self.assertIn("-k", tail)
        self.assertIn("test_worker", tail)
        subset_size = len(tail) // 2
        self.assertGreater(subset_size, 0)

        events = self._subset_events(experiment_id)
        self.assertEqual(len(events), 1)
        self._assert_event_fields(events[0], subset_size, "")

    def test_selected_paths_are_appended_verbatim_to_a_pytest_style_command(self) -> None:
        self.service.close()
        self.service = self._make_service(
            Path(self.tmp.name), test_command=["{python}", "-m", "pytest", "-v"],
        )
        self._change_worker()

        runner, experiment_id = self._run_with_fake_runner(targeted="1")

        runner.assert_called_once()
        command = runner.call_args.args[0]
        self.assertEqual(command[: len(PYTEST_COMMAND)], PYTEST_COMMAND)
        self.assertIn("tests/test_worker.py", command[len(PYTEST_COMMAND):])

        events = self._subset_events(experiment_id)
        self.assertEqual(len(events), 1)
        self._assert_event_fields(events[0], len(command) - len(PYTEST_COMMAND), "")

    def test_fallback_runs_the_full_suite_without_paths(self) -> None:
        # conftest.py steers every test run: the selection must fall back.
        (self.repo / "tests" / "conftest.py").write_text("# shared fixture\n", encoding="utf-8")

        runner, experiment_id = self._run_with_fake_runner(targeted="1")

        runner.assert_called_once()
        command = runner.call_args.args[0]
        self.assertEqual(command, BASE_COMMAND)

        events = self._subset_events(experiment_id)
        self.assertEqual(len(events), 1)
        self._assert_event_fields(events[0], 0, "shared_infrastructure")

    def test_kill_switch_runs_the_full_suite_and_still_logs_the_event(self) -> None:
        self._change_worker()

        runner, experiment_id = self._run_with_fake_runner(targeted="0")

        runner.assert_called_once()
        command = runner.call_args.args[0]
        self.assertEqual(command, BASE_COMMAND)

        events = self._subset_events(experiment_id)
        self.assertEqual(len(events), 1)
        self._assert_event_fields(events[0], 0, "")


class SelectedPathCommandTests(unittest.TestCase):
    def test_discover_command_gets_k_selectors(self) -> None:
        command = _with_selected_paths(BASE_COMMAND, ["tests/test_worker.py", "tests/test_smoke.py"])
        self.assertEqual(
            command,
            [*BASE_COMMAND, "-k", "test_worker", "-k", "test_smoke"],
        )

    def test_pytest_command_gets_explicit_paths(self) -> None:
        command = _with_selected_paths(PYTEST_COMMAND, ["tests/test_worker.py"])
        self.assertEqual(command, [*PYTEST_COMMAND, "tests/test_worker.py"])


if __name__ == "__main__":
    unittest.main()
