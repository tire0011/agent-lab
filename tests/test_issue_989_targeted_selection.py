from __future__ import annotations

from pathlib import Path

import pytest

from modules.targeted_verification import (
    FALLBACK_EMPTY_SELECTION,
    FALLBACK_PARSE_FAILED,
    FALLBACK_SHARED_INFRASTRUCTURE,
    SMOKE_TESTS,
    select_tests,
)


def _diff(*paths: str) -> str:
    return "".join(
        f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n" for path in paths
    )


def _make_repo(tmp_path: Path) -> Path:
    (tmp_path / "modules").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "modules" / "worker.py").write_text("VALUE = 1\n")
    (tmp_path / "tests" / "test_worker.py").write_text("from modules.worker import VALUE\n")
    (tmp_path / "tests" / "test_other.py").write_text("import modules.other\n")
    return tmp_path


def test_changed_module_selects_its_importer_and_the_smoke_set(tmp_path: Path):
    repo = _make_repo(tmp_path)
    for smoke in SMOKE_TESTS:
        smoke_path = repo / smoke
        smoke_path.parent.mkdir(parents=True, exist_ok=True)
        smoke_path.write_text("def test_smoke(): pass\n")
    selection = select_tests(_diff("modules/worker.py"), repo)
    assert selection.fallback_reason is None
    assert not selection.is_fallback
    assert selection.tests == sorted(["tests/test_worker.py", *SMOKE_TESTS])


def test_changed_test_file_is_selected_without_smoke_files(tmp_path: Path):
    repo = _make_repo(tmp_path)
    (repo / "tests" / "test_changed.py").write_text("def test_it(): pass\n")
    selection = select_tests(_diff("tests/test_changed.py"), repo)
    assert selection.fallback_reason is None
    assert selection.tests == ["tests/test_changed.py"]


def test_smoke_set_only_added_when_present_in_tree(tmp_path: Path):
    repo = _make_repo(tmp_path)
    (repo / "tests" / "test_suite_environment.py").write_text("def test_env(): pass\n")
    selection = select_tests(_diff("modules/worker.py"), repo)
    assert selection.fallback_reason is None
    assert selection.tests == ["tests/test_suite_environment.py", "tests/test_worker.py"]


@pytest.mark.parametrize("conftest", ["conftest.py", "tests/conftest.py", "live_tests/conftest.py"])
def test_changed_conftest_falls_back_to_shared_infrastructure(tmp_path: Path, conftest: str):
    repo = _make_repo(tmp_path)
    selection = select_tests(_diff(conftest), repo)
    assert selection.fallback_reason == FALLBACK_SHARED_INFRASTRUCTURE
    assert selection.fallback_reason == "shared_infrastructure"
    assert selection.is_fallback
    assert selection.tests == []


@pytest.mark.parametrize(
    "path",
    [
        "conftest.py",
        "tests/conftest.py",
        "modules/verification_env.py",
        "modules/run_store/schema.py",
        "modules/run_store/__init__.py",
        "pytest.ini",
        "pyproject.toml",
        "requirements-test.txt",
    ],
)
def test_shared_infrastructure_prefixes_fall_back(tmp_path: Path, path: str):
    selection = select_tests(_diff(path), _make_repo(tmp_path))
    assert selection.fallback_reason == "shared_infrastructure"
    assert selection.tests == []


def test_empty_diff_falls_back_to_empty_selection(tmp_path: Path):
    repo = _make_repo(tmp_path)
    selection = select_tests("", repo)
    assert selection.fallback_reason == FALLBACK_EMPTY_SELECTION
    assert selection.fallback_reason == "empty_selection"
    assert selection.tests == []


def test_unparseable_diff_falls_back_to_parse_failed(tmp_path: Path):
    repo = _make_repo(tmp_path)
    selection = select_tests("this is not a diff\njust some prose\n", repo)
    assert selection.fallback_reason == FALLBACK_PARSE_FAILED
    assert selection.tests == []


def test_diff_without_selectable_tests_falls_back_to_empty_selection(tmp_path: Path):
    repo = _make_repo(tmp_path)
    selection = select_tests(_diff("docs/guide.md"), repo)
    assert selection.fallback_reason == "empty_selection"
    assert selection.tests == []
