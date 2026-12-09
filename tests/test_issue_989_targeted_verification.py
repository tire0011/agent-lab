"""Targeted VM verification subset (#989).

On the VM a local verification/re-verification run must execute only the
affected tests - the files the experiment changed plus the tests importing a
changed module plus a fixed smoke set - while the full suite stays the merge
gate in GitHub CI. These tests cover the subset computation, the static import
scan, the smoke set, the fallback conditions, and the command construction.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from modules.experiment_service import STATUS_VERIFYING, ExperimentService
from modules.verification_runner import VerificationRunResult
from modules.targeted_verification import (
    FALLBACK_CHANGED_FILES_UNAVAILABLE,
    FALLBACK_EMPTY_SUBSET,
    FALLBACK_SCAN_FAILED,
    FALLBACK_SHARED_INFRASTRUCTURE,
    SHARED_INFRASTRUCTURE_FILES,
    SMOKE_TEST_FILES,
    TargetedSelection,
    UNITTEST_NO_TESTS_EXIT_CODE,
    imported_module_names,
    is_shared_infrastructure,
    is_test_file,
    module_name_for_path,
    select_targeted_test_files,
    targeted_run_is_vacuous,
    targeted_test_command,
    targeted_test_env,
    test_file_module as module_of_test_file,
    test_module_in_tests_dir as module_in_tests_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_repo(root: Path, files: dict[str, str]) -> Path:
    """Create a minimal repo tree: ``tests/`` plus whatever *files* names."""
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


class _RepoFixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.repo = Path(self._tmp.name)

    def make_repo(self, files: dict[str, str]) -> Path:
        return _make_repo(self.repo, files)


class TestPathClassification(unittest.TestCase):
    def test_test_files_are_only_tests_under_tests(self):
        self.assertTrue(is_test_file("tests/test_api.py"))
        self.assertTrue(is_test_file("tests/integration/test_live_api_integration.py"))
        self.assertFalse(is_test_file("tests/conftest.py"))
        self.assertFalse(is_test_file("tests/helpers.py"))
        self.assertFalse(is_test_file("modules/test_progress.py"))
        self.assertFalse(is_test_file("README.md"))

    def test_shared_infrastructure_set(self):
        self.assertEqual(
            SHARED_INFRASTRUCTURE_FILES,
            frozenset(
                {
                    "tests/conftest.py",
                    "modules/verification_env.py",
                    "modules/run_store/schema.py",
                }
            ),
        )
        self.assertTrue(is_shared_infrastructure("tests/conftest.py"))
        self.assertTrue(is_shared_infrastructure("modules/verification_env.py"))
        self.assertTrue(is_shared_infrastructure("modules/run_store/schema.py"))
        self.assertFalse(is_shared_infrastructure("modules/run_store/__init__.py"))
        self.assertFalse(is_shared_infrastructure("tests/test_api.py"))

    def test_module_name_for_path(self):
        self.assertEqual(module_name_for_path("api.py"), "api")
        self.assertEqual(module_name_for_path("modules/a/b.py"), "modules.a.b")
        self.assertEqual(module_name_for_path("modules/a/__init__.py"), "modules.a")
        self.assertIsNone(module_name_for_path("README.md"))
        self.assertIsNone(module_name_for_path("tests"))

    def test_module_of_test_file(self):
        self.assertEqual(module_of_test_file("tests/test_api.py"), "tests.test_api")
        self.assertEqual(
            module_of_test_file("tests/integration/test_live.py"),
            "tests.integration.test_live",
        )

    def test_module_in_tests_dir_matches_discover_names(self):
        self.assertEqual(module_in_tests_dir("tests/test_api.py"), "test_api")
        self.assertEqual(
            module_in_tests_dir("tests/integration/test_live.py"),
            "integration.test_live",
        )


class TestImportScan(unittest.TestCase):
    def test_all_import_forms_are_seen(self):
        source = (
            "import modules.foo\n"
            "import modules.foo.bar\n"
            "from modules.foo import thing\n"
            "from modules.foo.bar import baz\n"
            "from api import app\n"
            "import nexus_tick\n"
        )
        names = imported_module_names(source)
        for expected in (
            "modules.foo",
            "modules.foo.bar",
            "modules.foo.thing",
            "modules.foo.bar.baz",
            "api",
            "api.app",
            "nexus_tick",
        ):
            self.assertIn(expected, names)

    def test_relative_imports_are_ignored(self):
        names = imported_module_names("from . import sibling\nfrom ..pkg import x\n")
        self.assertNotIn("sibling", names)
        self.assertNotIn("pkg", names)

    def test_unparsable_source_falls_back_to_regex(self):
        names = imported_module_names("def broken(:\n    import modules.foo\n")
        self.assertIn("modules.foo", names)


class TestSelectTargetedTestFiles(_RepoFixture):
    def test_changed_test_file_is_included_with_smoke(self):
        self.make_repo(
            {
                "tests/test_suite_environment.py": "import unittest\n",
                "tests/test_nexus_liveness_api.py": "import unittest\n",
                "tests/test_issue_356_tick_timer_setup.py": "import unittest\n",
                "tests/test_my_change.py": "import unittest\n",
                "tests/test_unrelated.py": "import unittest\n",
            }
        )
        selection = select_targeted_test_files(["tests/test_my_change.py"], self.repo)
        self.assertIsNone(selection.fallback_reason)
        self.assertFalse(selection.is_fallback)
        self.assertEqual(
            selection.test_files,
            (
                "tests/test_issue_356_tick_timer_setup.py",
                "tests/test_my_change.py",
                "tests/test_nexus_liveness_api.py",
                "tests/test_suite_environment.py",
            ),
        )

    def test_changed_module_pulls_in_only_its_importers(self):
        self.make_repo(
            {
                "modules/foo.py": "X = 1\n",
                "modules/bar.py": "Y = 1\n",
                "tests/test_suite_environment.py": "import unittest\n",
                "tests/test_nexus_liveness_api.py": "import unittest\n",
                "tests/test_issue_356_tick_timer_setup.py": "import unittest\n",
                "tests/test_uses_foo.py": "import unittest\nimport modules.foo\n",
                "tests/test_uses_foo_from.py": (
                    "import unittest\nfrom modules.foo import X\n"
                ),
                "tests/test_uses_bar.py": "import unittest\nfrom modules import bar\n",
                "tests/test_unrelated.py": "import unittest\nimport json\n",
            }
        )
        selection = select_targeted_test_files(["modules/foo.py"], self.repo)
        self.assertIsNone(selection.fallback_reason)
        self.assertIn("tests/test_uses_foo.py", selection.test_files)
        self.assertIn("tests/test_uses_foo_from.py", selection.test_files)
        self.assertNotIn("tests/test_uses_bar.py", selection.test_files)
        self.assertNotIn("tests/test_unrelated.py", selection.test_files)
        # The smoke set is always part of the subset.
        for smoke in SMOKE_TEST_FILES:
            self.assertIn(smoke, selection.test_files)

    def test_changed_test_helper_pulls_in_importers_via_tests_package(self):
        self.make_repo(
            {
                "tests/fake_helper.py": "V = True\n",
                "tests/test_suite_environment.py": "import unittest\n",
                "tests/test_nexus_liveness_api.py": "import unittest\n",
                "tests/test_issue_356_tick_timer_setup.py": "import unittest\n",
                "tests/test_uses_helper.py": (
                    "import unittest\nfrom tests.fake_helper import V\n"
                ),
            }
        )
        selection = select_targeted_test_files(["tests/fake_helper.py"], self.repo)
        self.assertIsNone(selection.fallback_reason)
        self.assertIn("tests/test_uses_helper.py", selection.test_files)

    def test_root_module_change_is_matched(self):
        self.make_repo(
            {
                "api.py": "app = None\n",
                "tests/test_suite_environment.py": "import unittest\n",
                "tests/test_nexus_liveness_api.py": "import unittest\n",
                "tests/test_issue_356_tick_timer_setup.py": "import unittest\n",
                "tests/test_api.py": "import unittest\nimport api\n",
            }
        )
        selection = select_targeted_test_files(["api.py"], self.repo)
        self.assertIsNone(selection.fallback_reason)
        self.assertIn("tests/test_api.py", selection.test_files)

    def test_missing_smoke_files_are_skipped(self):
        self.make_repo({"tests/test_only.py": "import unittest\n"})
        selection = select_targeted_test_files(["tests/test_only.py"], self.repo)
        self.assertIsNone(selection.fallback_reason)
        self.assertEqual(selection.test_files, ("tests/test_only.py",))

    def test_deleted_test_file_is_not_selected(self):
        self.make_repo({"tests/test_suite_environment.py": "import unittest\n"})
        selection = select_targeted_test_files(["tests/test_gone.py"], self.repo)
        self.assertIsNone(selection.fallback_reason)
        self.assertNotIn("tests/test_gone.py", selection.test_files)

    def test_shared_infrastructure_falls_back(self):
        self.make_repo(
            {
                "tests/conftest.py": "# conftest\n",
                "tests/test_x.py": "import unittest\n",
            }
        )
        for path in sorted(SHARED_INFRASTRUCTURE_FILES):
            with self.subTest(path=path):
                (self.repo / path).parent.mkdir(parents=True, exist_ok=True)
                (self.repo / path).write_text("# change\n", encoding="utf-8")
                selection = select_targeted_test_files([path, "tests/test_x.py"], self.repo)
                self.assertTrue(selection.is_fallback)
                self.assertEqual(selection.test_files, ())
                self.assertTrue(
                    selection.fallback_reason.startswith(FALLBACK_SHARED_INFRASTRUCTURE)
                )
                self.assertIn(path, selection.fallback_reason)

    def test_empty_subset_falls_back(self):
        self.make_repo(
            {
                "modules/lonely.py": "X = 1\n",
                "tests/test_unrelated.py": "import unittest\nimport json\n",
            }
        )
        selection = select_targeted_test_files(["modules/lonely.py"], self.repo)
        self.assertTrue(selection.is_fallback)
        self.assertEqual(selection.fallback_reason, FALLBACK_EMPTY_SUBSET)

    def test_missing_tests_dir_falls_back(self):
        self.make_repo({"modules/foo.py": "X = 1\n"})
        selection = select_targeted_test_files(["modules/foo.py"], self.repo / "nowhere")
        self.assertTrue(selection.is_fallback)
        self.assertTrue(selection.fallback_reason.startswith(FALLBACK_SCAN_FAILED))

    def test_result_is_sorted_and_deduplicated(self):
        self.make_repo(
            {
                "tests/test_suite_environment.py": "import unittest\n",
                "tests/test_b.py": "import unittest\n",
                "tests/test_a.py": "import unittest\n",
            }
        )
        selection = select_targeted_test_files(
            ["tests/test_b.py", "tests/test_a.py", "tests/test_b.py"], self.repo
        )
        self.assertEqual(
            selection.test_files,
            ("tests/test_a.py", "tests/test_b.py", "tests/test_suite_environment.py"),
        )


class TestSelectOnRealRepo(unittest.TestCase):
    """The subset computation against this repository itself."""

    def test_change_to_this_module_selects_its_test_and_smoke(self):
        selection = select_targeted_test_files(
            ["modules/targeted_verification.py"], REPO_ROOT
        )
        self.assertIsNone(selection.fallback_reason)
        self.assertIn("tests/test_issue_989_targeted_verification.py", selection.test_files)
        for smoke in SMOKE_TEST_FILES:
            self.assertIn(smoke, selection.test_files)

    def test_change_to_api_selects_api_tests(self):
        selection = select_targeted_test_files(["api.py"], REPO_ROOT)
        self.assertIsNone(selection.fallback_reason)
        self.assertIn("tests/test_api.py", selection.test_files)
        self.assertIn("tests/test_suite_environment.py", selection.test_files)

    def test_conftest_change_falls_back_to_full_suite(self):
        selection = select_targeted_test_files(["tests/conftest.py"], REPO_ROOT)
        self.assertTrue(selection.is_fallback)
        self.assertTrue(
            selection.fallback_reason.startswith(FALLBACK_SHARED_INFRASTRUCTURE)
        )


class TestTargetedTestCommand(unittest.TestCase):
    def test_command_shape_and_module_order(self):
        command = targeted_test_command(
            ["tests/test_b.py", "tests/test_a.py", "tests/integration/test_c.py"]
        )
        self.assertEqual(
            command,
            [
                "{python}",
                "-m",
                "unittest",
                "-v",
                "integration.test_c",
                "test_a",
                "test_b",
            ],
        )

    def test_python_placeholder_formats(self):
        command = targeted_test_command(["tests/test_a.py"])
        formatted = [part.format(python="/x/python") for part in command]
        self.assertEqual(formatted[0], "/x/python")

    def test_env_puts_tests_dir_on_pythonpath(self):
        env = targeted_test_env({"PYTHONPATH": "/elsewhere"}, "/wt")
        self.assertEqual(env["PYTHONPATH"], f"/wt/tests{os.pathsep}/elsewhere")
        env = targeted_test_env({}, "/wt")
        self.assertEqual(env["PYTHONPATH"], "/wt/tests")
        # The base env is copied, not mutated.
        base = {"AGENT_API_KEY": "test-key"}
        targeted_test_env(base, "/wt")
        self.assertNotIn("PYTHONPATH", base)

    def test_env_pins_mailbox_repo_path_when_missing(self):
        # api.py requires AGENT_MAILBOX_REPO_PATH at import time; under
        # `unittest discover` the full suite only gets it from conftest.py
        # (pytest) or an alphabetically early test module, neither of which a
        # targeted subset can rely on. The verification env strips the real
        # mailbox path, so the targeted env must pin an isolated one.
        env = targeted_test_env({}, "/wt")
        mailbox = env.get("AGENT_MAILBOX_REPO_PATH")
        self.assertTrue(mailbox, "targeted env must set AGENT_MAILBOX_REPO_PATH")
        self.assertNotEqual(mailbox, "/agent")
        # An explicitly provided isolated path is respected, and the base env
        # is still not mutated.
        base = {"AGENT_MAILBOX_REPO_PATH": "/tmp/isolated-mailbox"}
        env = targeted_test_env(base, "/wt")
        self.assertEqual(env["AGENT_MAILBOX_REPO_PATH"], "/tmp/isolated-mailbox")
        self.assertEqual(base, {"AGENT_MAILBOX_REPO_PATH": "/tmp/isolated-mailbox"})

    def test_fallback_reason_constant_is_stable(self):
        self.assertEqual(FALLBACK_CHANGED_FILES_UNAVAILABLE, "changed_files_unavailable")
        selection = TargetedSelection((), f"{FALLBACK_CHANGED_FILES_UNAVAILABLE}: boom")
        self.assertTrue(selection.is_fallback)
        self.assertEqual(TargetedSelection(("tests/test_a.py",), None).test_files, ("tests/test_a.py",))


class TestVacuousTargetedRun(unittest.TestCase):
    """A targeted subset that collects no test must fall back to the full
    suite, never read its exit code as a verdict (#989)."""

    def test_no_tests_exit_code_is_5(self):
        self.assertEqual(UNITTEST_NO_TESTS_EXIT_CODE, 5)

    def test_zero_tests_total_is_vacuous_on_any_python(self):
        # Python < 3.12 exits 0 after "Ran 0 tests"; >= 3.12 exits 5.
        self.assertTrue(targeted_run_is_vacuous(0, 0))
        self.assertTrue(targeted_run_is_vacuous(5, 0))
        self.assertTrue(targeted_run_is_vacuous(5, None))

    def test_real_subset_run_is_not_vacuous(self):
        self.assertFalse(targeted_run_is_vacuous(0, 12))
        self.assertFalse(targeted_run_is_vacuous(1, 12))
        self.assertFalse(targeted_run_is_vacuous(0, None))
        self.assertFalse(targeted_run_is_vacuous(None, None))


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _ok_run(tests_total: int = 3) -> VerificationRunResult:
    return VerificationRunResult(
        exit_code=0, stdout="OK", stderr=f"Ran {tests_total} tests",
        timed_out=False, exception=None, duration_ms=4321,
    )


def _vacuous_run() -> VerificationRunResult:
    return VerificationRunResult(
        exit_code=5, stdout="", stderr="Ran 0 tests",
        timed_out=False, exception=None, duration_ms=11,
    )


class TestVerifyTargetedWiring(unittest.TestCase):
    """#989 end-to-end wiring: ExperimentService._verify must run the targeted
    subset on a local (VM) run, fall back to the full suite for shared
    infrastructure or a vacuous subset, and log subset size, fallback reason
    and runtime for every run."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-q")
        _git(self.repo, "config", "user.email", "a@example.com")
        _git(self.repo, "config", "user.name", "Test")
        (self.repo / "tests").mkdir()
        (self.repo / "tests" / "test_placeholder.py").write_text(
            "import unittest\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_ok(self):\n"
            "        self.assertTrue(True)\n",
            encoding="utf-8",
        )
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-q", "-m", "init")
        self.service = ExperimentService(
            selection_worker=MagicMock(),
            worker_factory=lambda _: MagicMock(),
            plan_worker_factory=lambda _: MagicMock(),
            db_path=str(Path(self._tmp.name) / "agent.db"),
            repo_root=str(self.repo),
            worktrees_root=str(Path(self._tmp.name) / "worktrees"),
            test_python_executable=sys.executable,
        )
        self.addCleanup(self.service.close)

    def _write_uncommitted(self, rel: str, content: str) -> None:
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def _run_verify(self, runner) -> MagicMock:
        """Run _verify with the monitored test runner mocked out; return the elog."""
        experiment = self.service.create_experiment(goal="g")
        self.service._force_status(
            experiment.id, STATUS_VERIFYING, worktree_path=str(self.repo),
        )
        elog = MagicMock()
        env = {"NEXUS_TIMING_CHECK": "0"}
        with patch.dict(os.environ, env), patch(
            "modules.experiment_service.service_parts.verification"
            ".run_verification_test_monitored",
            runner,
        ):
            self.service._verify(experiment.id, str(self.repo), elog=elog)
        return elog

    @staticmethod
    def _completed_kwargs(elog: MagicMock) -> dict:
        for call in elog.log_process.call_args_list:
            if call.args[1] == "tests_completed":
                return call.kwargs
        raise AssertionError(f"no tests_completed event in {elog.log_process.call_args_list}")

    def test_local_run_executes_targeted_subset_with_smoke_free_fixture(self):
        self._write_uncommitted(
            "tests/test_new.py",
            "import unittest\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_new(self):\n"
            "        self.assertTrue(True)\n",
        )
        runner = MagicMock(return_value=_ok_run())
        elog = self._run_verify(runner)

        runner.assert_called_once()
        command = runner.call_args.args[0]
        self.assertEqual(
            command,
            [sys.executable, "-m", "unittest", "-v", "test_new"],
        )
        # The targeted env makes tests/ importable for the bare module names.
        test_env = runner.call_args.kwargs["test_env"]
        self.assertTrue(test_env["PYTHONPATH"].startswith(str(self.repo / "tests")))
        # Per-run logging: subset size and runtime, no fallback.
        kwargs = self._completed_kwargs(elog)
        self.assertEqual(kwargs["verification_mode"], "targeted")
        self.assertEqual(kwargs["subset_size"], 1)
        self.assertIsNone(kwargs["fallback_reason"])
        self.assertEqual(kwargs["duration_ms"], 4321)

    def test_shared_infrastructure_change_falls_back_to_full_suite(self):
        self._write_uncommitted("tests/conftest.py", "# changed\n")
        self._write_uncommitted(
            "tests/test_new.py", "import unittest\n\nclass T(unittest.TestCase):\n    pass\n",
        )
        runner = MagicMock(return_value=_ok_run())
        elog = self._run_verify(runner)

        runner.assert_called_once()
        command = runner.call_args.args[0]
        self.assertEqual(
            command,
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        )
        self.assertIsNone(runner.call_args.kwargs["test_env"])
        fallback_events = [
            c for c in elog.info.call_args_list if c.args[1] == "targeted_tests_fallback"
        ]
        self.assertEqual(len(fallback_events), 1)
        self.assertTrue(
            fallback_events[0].kwargs["fallback_reason"].startswith("shared_infrastructure")
        )
        kwargs = self._completed_kwargs(elog)
        self.assertEqual(kwargs["verification_mode"], "full")
        self.assertIsNone(kwargs["subset_size"])
        self.assertTrue(kwargs["fallback_reason"].startswith("shared_infrastructure"))
        self.assertIn("duration_ms", kwargs)

    def test_vacuous_targeted_run_falls_back_to_full_suite(self):
        # A pytest-style bare function: unittest collects 0 tests from it.
        self._write_uncommitted("tests/test_bare.py", "def test_bare():\n    assert True\n")
        runner = MagicMock(side_effect=[_vacuous_run(), _ok_run(tests_total=2)])
        elog = self._run_verify(runner)

        self.assertEqual(runner.call_count, 2)
        first_command = runner.call_args_list[0].args[0]
        self.assertEqual(first_command[-1], "test_bare")
        second_command = runner.call_args_list[1].args[0]
        self.assertEqual(
            second_command,
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        )
        self.assertIsNone(runner.call_args_list[1].kwargs["test_env"])
        fallback_events = [
            c for c in elog.info.call_args_list if c.args[1] == "targeted_tests_fallback"
        ]
        self.assertEqual(len(fallback_events), 1)
        self.assertIn("empty_subset", fallback_events[0].kwargs["fallback_reason"])
        kwargs = self._completed_kwargs(elog)
        self.assertEqual(kwargs["verification_mode"], "full")
        self.assertIn("empty_subset", kwargs["fallback_reason"])

    def test_custom_test_command_is_respected_unchanged(self):
        self.service.test_command = [sys.executable, "-c", "print('custom')"]
        self._write_uncommitted(
            "tests/test_new.py", "import unittest\n\nclass T(unittest.TestCase):\n    pass\n",
        )
        runner = MagicMock(return_value=_ok_run())
        self._run_verify(runner)

        runner.assert_called_once()
        self.assertEqual(runner.call_args.args[0], [sys.executable, "-c", "print('custom')"])


if __name__ == "__main__":
    unittest.main()
