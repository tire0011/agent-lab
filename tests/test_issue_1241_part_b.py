"""Issue #1248 (#1241 part B): trim_prompt() and apply_trim() with rollback."""

from __future__ import annotations

import subprocess

import pytest

from modules.diff_trim import apply_trim, trim_prompt

DIRTY = b'"""doc"""\n# comment\nx = 1\ny = 2\n'
TRIM = ('modules/foo.py\n<<<<<<< SEARCH\n"""doc"""\n# comment\n'
        '=======\n>>>>>>> REPLACE\n')


def _git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def _reset(repo):
    _git(repo, "checkout", "--", ".")
    _git(repo, "clean", "-fdq")


def _snapshot(repo):
    return {p.relative_to(repo).as_posix(): p.read_bytes()
            for p in repo.rglob("*") if p.is_file() and ".git" not in p.parts}


def _numstat_lines(repo):
    out = _git(repo, "diff", "--numstat", "HEAD")
    return sum(int(a) + int(d) for a, d, _ in
               (line.split("\t") for line in out.splitlines()))


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("trim_repo")
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test")
    (root / "modules").mkdir()
    (root / "tests").mkdir()
    (root / "modules" / "foo.py").write_bytes(b"x = 1\n")
    (root / "tests" / "test_x.py").write_bytes(b"def test_x():\n    assert True\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    return root


def test_trim_prompt_states_owner_rule():
    prompt = trim_prompt("diff text", 300, [("f.py", 10, 2)])
    assert "300" in prompt and "diff text" in prompt
    assert "docstrings" in prompt and "tests" in prompt and "checks" in prompt


def test_docstring_removal_applied_and_lowers_numstat(repo):
    _reset(repo)
    foo = repo / "modules" / "foo.py"
    foo.write_bytes(DIRTY)
    before = _numstat_lines(repo)
    result = apply_trim(str(repo), TRIM)
    assert result.applied is True and result.reason == "applied"
    assert result.numstat == (("modules/foo.py", 1, 0),)
    assert 0 < _numstat_lines(repo) < before
    assert foo.read_bytes() == b"x = 1\ny = 2\n"


def test_test_file_block_rejected_tree_byte_identical(repo):
    _reset(repo)
    before = _snapshot(repo)
    block = ('tests/test_x.py\n<<<<<<< SEARCH\n    assert True\n'
             '=======\n    assert False\n>>>>>>> REPLACE\n')
    assert apply_trim(str(repo), block).applied is False
    assert _snapshot(repo) == before


def test_unsafe_paths_rejected_without_writing(repo):
    _reset(repo)
    (repo / "link.py").symlink_to(repo / "modules" / "foo.py")
    before = _snapshot(repo)
    for name in ("../x", "/etc/x", "link.py"):
        block = f"{name}\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n"
        assert apply_trim(str(repo), block).applied is False
    assert _snapshot(repo) == before


def test_garbage_input_leaves_tree_identical(repo):
    _reset(repo)
    before = _snapshot(repo)
    assert apply_trim(str(repo), "garbage").applied is False
    assert _snapshot(repo) == before
