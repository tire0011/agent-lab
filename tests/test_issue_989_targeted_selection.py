from __future__ import annotations

from pathlib import Path

import pytest

from modules import targeted_verification, timing_check
from modules.targeted_verification import (
    FALLBACK_EMPTY_SELECTION,
    FALLBACK_PARSE_ERROR,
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


def test_unparseable_diff_falls_back_to_parse_error(tmp_path: Path):
    repo = _make_repo(tmp_path)
    selection = select_tests("this is not a diff\njust some prose\n", repo)
    assert selection.fallback_reason == FALLBACK_PARSE_ERROR
    assert selection.tests == []


def test_diff_without_selectable_tests_falls_back_to_empty_selection(tmp_path: Path):
    repo = _make_repo(tmp_path)
    selection = select_tests(_diff("docs/guide.md"), repo)
    assert selection.fallback_reason == "empty_selection"
    assert selection.tests == []


def _add_smoke_files(repo: Path) -> None:
    for smoke in SMOKE_TESTS:
        smoke_path = repo / smoke
        smoke_path.parent.mkdir(parents=True, exist_ok=True)
        smoke_path.write_text("def test_smoke(): pass\n")


@pytest.mark.parametrize("diff", ["", "   ", "\n", "\n\t \n"])
def test_blank_diff_is_empty_selection_even_when_smoke_files_exist(tmp_path: Path, diff: str):
    # #1004 review: the smoke set must not turn a blank diff into a selection.
    repo = _make_repo(tmp_path)
    _add_smoke_files(repo)
    selection = select_tests(diff, repo)
    assert selection.fallback_reason == "empty_selection"
    assert selection.tests == []


def test_blank_diff_in_this_checkout_is_empty_selection():
    repo = Path(__file__).resolve().parents[1]
    assert any((repo / smoke).is_file() for smoke in SMOKE_TESTS)
    assert select_tests("", repo).fallback_reason == "empty_selection"
    assert select_tests(" \n", repo).fallback_reason == "empty_selection"


def test_blank_diff_never_scans_the_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("affected_tests must not run for a blank diff")

    monkeypatch.setattr(timing_check, "affected_tests", boom)
    assert select_tests("  \n", _make_repo(tmp_path)).fallback_reason == "empty_selection"


def test_smoke_set_alone_is_not_a_selection(tmp_path: Path):
    # A module nobody imports, or a docs change: only smoke tests would run,
    # which verifies nothing about the change, so run the full suite.
    repo = _make_repo(tmp_path)
    _add_smoke_files(repo)
    (repo / "modules" / "lonely.py").write_text("X = 1\n")
    for diff in (_diff("modules/lonely.py"), _diff("docs/guide.md")):
        selection = select_tests(diff, repo)
        assert selection.fallback_reason == "empty_selection"
        assert selection.tests == []


def test_deleted_test_file_is_not_selected(tmp_path: Path):
    repo = _make_repo(tmp_path)
    _add_smoke_files(repo)
    selection = select_tests(_diff("tests/test_gone.py"), repo)
    assert selection.fallback_reason == "empty_selection"


def test_non_text_diff_falls_back_to_parse_error(tmp_path: Path):
    repo = _make_repo(tmp_path)
    assert select_tests(None, repo).fallback_reason == FALLBACK_PARSE_ERROR  # type: ignore[arg-type]
    assert select_tests(b"diff", repo).fallback_reason == "parse_error"  # type: ignore[arg-type]


def test_crash_while_scanning_falls_back_to_parse_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def crash(*_args, **_kwargs):
        raise OSError("tree vanished halfway")

    monkeypatch.setattr(timing_check, "affected_tests", crash)
    selection = select_tests(_diff("modules/worker.py"), _make_repo(tmp_path))
    assert selection.fallback_reason == "parse_error"
    assert selection.tests == []


def test_interrupt_is_not_swallowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(timing_check, "affected_tests", interrupt)
    with pytest.raises(KeyboardInterrupt):
        select_tests(_diff("modules/worker.py"), _make_repo(tmp_path))


def test_unreadable_importer_is_skipped_not_fatal(tmp_path: Path):
    repo = _make_repo(tmp_path)
    (repo / "tests" / "test_broken.py").write_text("import modules.worker\ndef (:\n")
    selection = select_tests(_diff("modules/worker.py"), repo)
    assert selection.fallback_reason is None
    assert selection.tests == ["tests/test_worker.py"]


def test_running_twice_is_identical_and_leaves_repo_untouched(tmp_path: Path):
    repo = _make_repo(tmp_path)
    _add_smoke_files(repo)
    before = sorted((p.relative_to(repo).as_posix(), p.read_bytes()) for p in repo.rglob("*") if p.is_file())
    first = select_tests(_diff("modules/worker.py"), repo)
    first.tests.append("tests/mutated_by_caller.py")
    second = select_tests(_diff("modules/worker.py"), repo)
    after = sorted((p.relative_to(repo).as_posix(), p.read_bytes()) for p in repo.rglob("*") if p.is_file())
    assert second.tests == sorted(["tests/test_worker.py", *SMOKE_TESTS])
    assert before == after


def test_shared_infrastructure_wins_over_selectable_tests(tmp_path: Path):
    repo = _make_repo(tmp_path)
    selection = select_tests(_diff("modules/worker.py", "tests/conftest.py"), repo)
    assert selection.fallback_reason == "shared_infrastructure"


def test_module_does_not_touch_forbidden_modules():
    source = Path(targeted_verification.__file__).read_text()
    assert "verification_runner" not in source
    assert "experiment_service" not in source
    assert "experiment_adoption_parts" not in source
