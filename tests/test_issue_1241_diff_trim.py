"""#1241 (#1209 part 1): is_near_miss boundaries and the diff_trim owner rule. Model-free:
docstring trim lowers the git-baseline numstat; test files, Git metadata, unsafe paths and
garbage are refused byte-identical; failed or interrupted writes restore every touched file."""

import os
import subprocess
from pathlib import Path

import pytest

from modules import diff_trim, review_size_stats as rss
from modules.diff_trim import apply_trim, protected_fingerprint, trim_prompt
from modules.local_edit_format import EditBlock, parse_edit_blocks

BASE = '"""Module doc."""\n\n\ndef f(x):\n    # why\n    return x\n'
SRC = BASE.replace("    # why", '    """Long doc.\n\n    More doc.\n    """\n    # why')


def _block(path, search, replacement=""):
    return f"{path}\n<<<<<<< SEARCH\n{search}=======\n{replacement}>>>>>>> REPLACE\n"


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True)


def _numstat(root):
    return rss.parse_numstat_files(_git(root, "diff", "--numstat", "HEAD").stdout.decode())


def _snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
            if p.is_file() and not p.is_symlink() and ".git" not in p.parts}


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    (root / "f.py").write_text(BASE)
    (root / "g.py").write_text("y = 1\n")
    (root / "tests" / "test_x.py").write_text("def test_x():\n    assert True\n")
    (root / "conftest.py").write_text("# cfg\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
    (root / "f.py").write_text(SRC)  # the uncommitted diff under trim
    return root


def test_is_near_miss_boundaries(monkeypatch):
    monkeypatch.delenv(rss.NEAR_MISS_FACTOR_ENV, raising=False)
    assert rss.is_near_miss(305, 300) is True
    assert rss.is_near_miss(451, 300) is False
    assert rss.is_near_miss(305, 300, factor=0) is False and rss.is_near_miss(300, 300) is False
    monkeypatch.setenv(rss.NEAR_MISS_FACTOR_ENV, "0")
    assert rss.is_near_miss(305, 300) is False


def test_trim_prompt_example_carries_the_path_line():
    prompt = trim_prompt("+x = 1\n", 300, [("f.py", 290, 15)])
    assert "300-line limit" in prompt and "f.py:+290/-15" in prompt and "NEVER touch test" in prompt
    start = prompt.index("path/to/file.py")
    example = prompt[start:prompt.index(">>>>>>> REPLACE", start) + 15]
    assert parse_edit_blocks(example)[0].path == "path/to/file.py"


def test_docstring_trim_lowers_git_numstat_and_rerun_is_refused(repo):
    assert _numstat(repo) == [("f.py", 4, 0)]
    result = apply_trim(str(repo), _block("f.py", '    """Long doc.\n\n'))
    assert result.applied, result.reason
    assert result.numstat == (("f.py", 2, 0),)  # remaining diff vs the baseline
    again = apply_trim(str(repo), _block("f.py", '    """Long doc.\n\n'))
    assert not again.applied and _numstat(repo) == [("f.py", 2, 0)]
    full = apply_trim(str(repo), _block("f.py", '    More doc.\n    """\n'))
    assert full.applied, full.reason
    assert full.numstat == ()  # remaining diff vs the baseline is empty, not -4


def test_alias_paths_compose_on_one_canonical_file(repo):
    blocks = [EditBlock("./f.py", "    # why\n", "", 1),
              EditBlock("f.py", "    return x\n", "    return x + 1\n", 2)]
    result = apply_trim(str(repo), blocks)
    assert result.applied, result.reason
    text = (repo / "f.py").read_text()
    assert "# why" not in text and "return x + 1" in text and "Long doc" in text


def test_test_file_and_garbage_refused_tree_identical(repo):
    before, fp = _snapshot(repo), protected_fingerprint(str(repo))
    bad = apply_trim(str(repo), _block("tests/test_x.py", "    assert True\n", "    pass\n"))
    assert not bad.applied and bad.numstat == () and "protected" in bad.reason
    garbage = apply_trim(str(repo), "garbage, not an edit block")
    assert not garbage.applied and garbage.numstat == ()
    assert _snapshot(repo) == before and protected_fingerprint(str(repo)) == fp


def test_unsafe_and_git_paths_rejected_without_writing(repo, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 1\n")
    os.symlink(outside, repo / "link.py")
    before = _snapshot(repo)
    for path in ("../x", "/etc/x", "link.py", ".git/config", ".git"):
        result = apply_trim(str(repo), _block(path, "SECRET = 1\n", "SECRET = 2\n"))
        assert not result.applied, path
    assert outside.read_text() == "SECRET = 1\n" and _snapshot(repo) == before


def test_fingerprint_change_rolls_back(repo, monkeypatch):
    real, calls = diff_trim.protected_fingerprint, []
    def flaky(worktree):
        fp = real(worktree)
        calls.append(1)
        return {**fp, "conftest.py": "tampered"} if len(calls) > 1 else fp
    monkeypatch.setattr(diff_trim, "protected_fingerprint", flaky)
    before = _snapshot(repo)
    result = apply_trim(str(repo), _block("f.py", "    # why\n"))
    assert not result.applied and _snapshot(repo) == before


def test_failed_write_restores_all_and_reports_unrecovered(repo, monkeypatch):
    real, calls = Path.write_bytes, {"f.py": 0}
    def flaky(self, data):
        if self.name == "g.py":
            raise PermissionError("read-only")
        if self.name == "f.py":
            calls["f.py"] += 1
            if calls["f.py"] > 1:
                raise PermissionError("read-only")
        return real(self, data)
    monkeypatch.setattr(Path, "write_bytes", flaky)
    before = _snapshot(repo)
    result = apply_trim(str(repo), _block("f.py", "    # why\n") + _block("g.py", "y = 1\n", "y = 2\n"))
    assert not result.applied
    assert "UNRECOVERED" in result.reason and "f.py" in result.reason
    assert "g.py" not in result.reason  # identical to its original: restore skipped it
    assert (repo / "g.py").read_bytes() == before["g.py"]
    assert (repo / "f.py").read_bytes() != before["f.py"]  # named, not silently lost


def test_interrupted_write_restores_then_reraises(repo, monkeypatch):
    real = Path.write_bytes
    def flaky(self, data):
        if self.name == "g.py":
            raise KeyboardInterrupt
        return real(self, data)
    monkeypatch.setattr(Path, "write_bytes", flaky)
    before = _snapshot(repo)
    with pytest.raises(KeyboardInterrupt):
        apply_trim(str(repo), _block("f.py", "    # why\n") + _block("g.py", "y = 1\n", "y = 2\n"))
    assert _snapshot(repo) == before
