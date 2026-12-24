"""#1209 near-miss trim: boundaries, code-enforced owner rule, e2e salvage and
restore - all with a fake local client, no model. Owner rule: no test weakens."""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from modules import review_size_stats as rss
from modules.diff_trim import apply_trim
from modules.experiment_service import ExperimentService
from modules.experiment_service.models import STATUS_NEEDS_REVIEW, STATUS_SUCCEEDED
from tests.test_experiment_service import _init_git_repo, _make_result

DOC = '"""\n' + "".join(f"Doc line {i}.\n" for i in range(20)) + '"""\n'


def _block(path, search, replacement=""):
    return f"{path}\n<<<<<<< SEARCH\n{search}=======\n{replacement}>>>>>>> REPLACE\n"


def test_boundaries(monkeypatch):
    assert rss.is_near_miss(305, 300)
    assert not rss.is_near_miss(451, 300)
    assert not rss.is_near_miss(300, 300)
    assert not rss.is_near_miss(305, 300, factor=0)
    monkeypatch.setenv(rss.NEAR_MISS_FACTOR_ENV, "0")
    assert not rss.is_near_miss(305, 300)


def test_garbage_byte_identical(tmp_path):
    f = tmp_path / "f.py"
    f.write_text('"""\nDoc.\n"""\nx = 1\n')
    before = f.read_bytes()
    assert not apply_trim(str(tmp_path), "garbage", ["f.py"])[0]
    assert f.read_bytes() == before


def test_docstring_cut_allowed_code_cut_or_add_refused(tmp_path):
    f = tmp_path / "f.py"
    content = 'def f():\n    """Doc."""\n    raise ValueError("x")\n'
    f.write_text(content)
    assert apply_trim(str(tmp_path), _block("f.py", '    """Doc."""\n'), ["f.py"])[0]
    assert f.read_text() == 'def f():\n    raise ValueError("x")\n'
    f.write_text(content)
    for search, repl in (('    raise ValueError("x")\n', ""), ('    """Doc."""\n', "    pass\n")):
        assert not apply_trim(str(tmp_path), _block("f.py", search, repl), ["f.py"])[0]
        assert f.read_text() == content


def test_unsafe_protected_empty_and_nonunique_refused(tmp_path):
    (tmp_path / "f.py").write_text("# c\n# c\n")
    (tmp_path / "outside.py").write_text("y = 2\n")
    os.symlink(tmp_path / "outside.py", tmp_path / "link.py")
    os.symlink("/etc/passwd", tmp_path / "escape.py")
    protected = ["tests/test_x.py", "test/test_y.py", "conftest.py", "pytest.ini"]
    for path in protected:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# c\n")
    eligible = ["f.py", *protected]
    for path in ("../outside.py", "/etc/passwd", ".git/config", "link.py", "escape.py",
                 "missing.py", *protected):
        assert not apply_trim(str(tmp_path), _block(path, "# c\n"), eligible)[0], path
    assert not apply_trim(str(tmp_path), _block("f.py", "", "x = 1\n"), eligible)[0]
    assert not apply_trim(str(tmp_path), _block("f.py", "# c\n"), eligible)[0]  # not unique
    assert (tmp_path / "outside.py").read_text() == "y = 2\n"
    assert (tmp_path / "f.py").read_text() == "# c\n# c\n"


@pytest.fixture
def clean_env(monkeypatch):
    for name in (rss.PRE_REVIEW_MAX_DIFF_LINES_ENV, rss.SPLIT_DIFF_LINES_ENV,
                 rss.NEAR_MISS_FACTOR_ENV, "NEXUS_TARGETED_VERIFICATION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NEXUS_TARGETED_VERIFICATION", "0")


def _run_e2e(root, outputs, doc_test=False, edit_test=False):
    repo = root / "repo"
    repo.mkdir(parents=True)
    _init_git_repo(repo)
    content = DOC + "".join(f"CONSTANT_{i} = {i}\n" for i in range(283))  # 305 lines

    def _impl(*a, **kw):
        wd = kw.get("working_dir")
        if wd:
            (Path(wd) / "feature.py").write_text(content)
            if edit_test:  # put the test file in the diff so it is trim-eligible
                with open(Path(wd) / "tests" / "test_placeholder.py", "a") as fh:
                    fh.write("# extra\n")
            if doc_test:
                (Path(wd) / "tests" / "test_feature_doc.py").write_text(
                    "import unittest, feature\nclass T(unittest.TestCase):\n"
                    "    def test_doc(self):\n"
                    "        self.assertIn('Doc line', feature.__doc__ or '')\n")
        return _make_result(final_message="implemented", sandbox="workspace-write")

    sel, plan, impl = MagicMock(), MagicMock(), MagicMock()
    sel.run.return_value = _make_result(final_message="Research summary: x")
    plan.run.return_value = _make_result()
    impl.run.side_effect = _impl
    svc = ExperimentService(
        selection_worker=sel, plan_worker_factory=lambda s: plan, worker_factory=lambda p: impl,
        db_path=str(root / "agent.db"), repo_root=str(repo), worktrees_root=str(root / "wt"))
    svc.test_python_executable = sys.executable
    exp = svc.create_experiment(goal="g")
    calls = []

    def fake_model(prompt):
        calls.append(prompt)
        item = outputs[min(len(calls), len(outputs)) - 1]
        if isinstance(item, Exception):
            raise item
        return item

    with patch.object(ExperimentService, "_call_trim_model", side_effect=fake_model):
        result = svc.run_experiment(exp.id)
    feature = (Path(svc.get_experiment(exp.id).worktree_path) / "feature.py").read_text()
    svc.close()
    return result, calls, feature


def test_save_continues_to_review(tmp_path, clean_env):
    result, calls, feature = _run_e2e(tmp_path, [_block("feature.py", DOC)])
    assert result.status == STATUS_SUCCEEDED, result.error
    assert len(calls) == 1  # the re-verify cannot trim again (bounded recursion)
    assert "Doc line" not in feature


def test_test_file_touch_rejected_although_green(tmp_path, clean_env):
    result, _, feature = _run_e2e(
        tmp_path, [_block("tests/test_placeholder.py", "import unittest\n")], edit_test=True)
    assert result.status == STATUS_NEEDS_REVIEW
    assert "(trim tried:" in result.error
    assert "Doc line" in feature  # original diff restored


def test_test_run_touching_a_test_file_is_rejected(tmp_path, clean_env):
    import modules.experiment_service.service_parts.verification as ver
    real, counter = ver.run_verification_test_monitored, {"n": 0}

    def touching(command, **kwargs):
        result = real(command, **kwargs)
        counter["n"] += 1
        with open(Path(kwargs["cwd"]) / "tests" / "test_placeholder.py", "a") as fh:
            fh.write(f"# touch {counter['n']}\n")
        return result

    with patch.object(ver, "run_verification_test_monitored", side_effect=touching):
        result, _, feature = _run_e2e(tmp_path, [_block("feature.py", DOC)])
    assert result.status == STATUS_NEEDS_REVIEW
    assert "(trim tried:" in result.error
    assert "Doc line" in feature


def test_failing_tests_restore_original(tmp_path, clean_env):
    result, calls, feature = _run_e2e(tmp_path, [_block("feature.py", DOC)], doc_test=True)
    assert result.status == STATUS_NEEDS_REVIEW
    assert "(trim tried:" in result.error
    assert len(calls) == 2
    assert "Doc line" in feature


def test_crash_then_retry_saves_persistent_crash_stops(tmp_path, clean_env):
    result, calls, feature = _run_e2e(tmp_path / "a", [RuntimeError("boom"), _block("feature.py", DOC)])
    assert result.status == STATUS_SUCCEEDED, result.error
    assert len(calls) == 2
    assert "Doc line" not in feature
    result, calls, feature = _run_e2e(tmp_path / "b", [RuntimeError("boom")])
    assert result.status == STATUS_NEEDS_REVIEW
    assert "(trim tried:" in result.error
    assert len(calls) == 2
    assert "Doc line" in feature
