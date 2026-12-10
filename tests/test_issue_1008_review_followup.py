"""Review follow-up for #1008 (claude review of #1007 / #1004).

Two points from the review, pinned here:

* ``modules/targeted_verification.py`` (and ``modules/failure_triage.py``)
  built on private helpers of ``modules/timing_check.py``. Those helpers are
  now public (``changed_paths``, ``module_names``) and the callers use the
  public names, so a refactor of ``timing_check`` cannot silently break
  targeted selection.
* ``is_shared_infrastructure`` matched any path merely containing
  ``/<prefix>`` as a substring (``requirements2/x.txt`` matched
  ``requirements``). It now matches on whole path components only and the
  exact semantics - including the deliberate subdirectory matches such as
  ``tests/conftest.py`` or ``foo/modules/run_store`` that go beyond a
  root-only prefix list - are documented and pinned.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from modules import targeted_verification as tv
from modules import timing_check


class PublicTimingCheckHelpers(unittest.TestCase):
    def test_changed_paths_is_public_and_parses_both_sides(self) -> None:
        diff = (
            "diff --git a/modules/worker.py b/modules/worker.py\n"
            "--- a/modules/worker.py\n"
            "+++ b/modules/worker.py\n"
            "diff --git a/tests/test_old.py b/tests/test_new.py\n"
            "+++ b/tests/test_new.py\n"
        )
        self.assertEqual(
            timing_check.changed_paths(diff),
            {"modules/worker.py", "tests/test_old.py", "tests/test_new.py"},
        )

    def test_module_names_is_public(self) -> None:
        self.assertEqual(timing_check.module_names("modules/worker.py"), {"modules.worker"})
        self.assertEqual(timing_check.module_names("modules/__init__.py"), {"modules"})
        self.assertEqual(timing_check.module_names("docs/readme.md"), set())

    def test_private_helpers_are_gone(self) -> None:
        # The review point: no cross-module caller may depend on a private
        # name of timing_check any more.
        self.assertFalse(hasattr(timing_check, "_changed_paths"))
        self.assertFalse(hasattr(timing_check, "_module_names"))

    def test_callers_use_the_public_names(self) -> None:
        tv_source = Path(tv.__file__).read_text(encoding="utf-8")
        self.assertIn("timing_check.module_names", tv_source)
        self.assertNotIn("timing_check._", tv_source)
        triage_path = Path(__file__).parent.parent / "modules" / "failure_triage.py"
        triage_source = triage_path.read_text(encoding="utf-8")
        self.assertIn("timing_check.module_names", triage_source)
        self.assertNotIn("timing_check._", triage_source)

    def test_affected_tests_still_works(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "modules").mkdir()
            (repo / "modules" / "worker.py").write_text("VALUE = 1\n", encoding="utf-8")
            (repo / "tests").mkdir()
            (repo / "tests" / "test_worker.py").write_text(
                "from modules.worker import VALUE\n", encoding="utf-8",
            )
            diff = (
                "diff --git a/modules/worker.py b/modules/worker.py\n"
                "--- a/modules/worker.py\n"
                "+++ b/modules/worker.py\n"
            )
            self.assertEqual(timing_check.affected_tests(diff, repo), ["tests/test_worker.py"])


class SharedInfrastructureMatching(unittest.TestCase):
    def test_root_level_prefixes(self) -> None:
        for path in (
            "conftest.py",
            "sitecustomize.py",
            "pytest.ini",
            "pyproject.toml",
            "setup.cfg",
            "requirements",
            "requirements/base.txt",
            "modules/verification_env.py",
            "modules/run_store",
            "modules/run_store/store.py",
            "modules/targeted_verification.py",
        ):
            with self.subTest(path=path):
                self.assertTrue(tv.is_shared_infrastructure(path))

    def test_subdirectory_component_matches_are_intentional(self) -> None:
        # Beyond a root-only prefix list, but only ever causes an extra
        # full-suite fallback (#1008).
        for path in (
            "tests/conftest.py",
            "live_tests/conftest.py",
            "docs/pyproject.toml",
            "foo/modules/run_store",
            "foo/modules/run_store/store.py",
            "docs/requirements/base.txt",
        ):
            with self.subTest(path=path):
                self.assertTrue(tv.is_shared_infrastructure(path))

    def test_component_boundaries_only(self) -> None:
        # A bare substring is not enough: the prefix must be a whole path
        # component.
        for path in (
            "myrequirements/x.txt",
            "requirements2/x.txt",
            "modules/requirements_backup.txt",
            "docs/pyproject.toml.bak",
            "modules/worker.py",
            "tests/test_worker.py",
        ):
            with self.subTest(path=path):
                self.assertFalse(tv.is_shared_infrastructure(path))

    def test_select_tests_still_falls_back_on_shared_infrastructure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "modules").mkdir()
            (repo / "modules" / "worker.py").write_text("VALUE = 1\n", encoding="utf-8")
            (repo / "tests").mkdir()
            (repo / "tests" / "test_worker.py").write_text(
                "from modules.worker import VALUE\n", encoding="utf-8",
            )
            for path in ("pyproject.toml", "tests/conftest.py", "foo/modules/run_store"):
                with self.subTest(path=path):
                    selection = tv.select_tests(None, repo, changed_paths=[path])
                    self.assertEqual(selection.fallback_reason, tv.FALLBACK_SHARED_INFRASTRUCTURE)


if __name__ == "__main__":
    unittest.main()
