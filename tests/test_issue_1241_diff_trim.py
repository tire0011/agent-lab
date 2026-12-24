"""#1241 (#1209 part 1): is_near_miss boundaries and the diff_trim owner rule.

A docstring trim applies and lowers the numstat; test files, unsafe paths and
garbage input are refused with the tree left byte-identical. No model, no
network, no git.
"""

from __future__ import annotations

import os

import pytest

from modules import review_size_stats as rss
from modules.diff_trim import apply_trim, protected_fingerprint, trim_prompt
from modules.local_edit_format import EditBlock

SRC = ('"""Module doc."""\n\n\ndef f(x):\n    """Long doc.\n\n    More doc.\n    """\n'
       "    # why\n    return x\n")


def _block(path, search, replacement=""):
    return f"{path}\n<<<<<<< SEARCH\n{search}=======\n{replacement}>>>>>>> REPLACE\n"


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "f.py").write_text(SRC)
    (root / "tests").mkdir()
    (root / "tests" / "test_x.py").write_text("def test_x():\n    assert True\n")
    (root / "conftest.py").write_text("# cfg\n")
    return root


def _snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*") if p.is_file() and not p.is_symlink()}


def test_is_near_miss_boundaries(monkeypatch):
    monkeypatch.delenv(rss.NEAR_MISS_FACTOR_ENV, raising=False)
    assert rss.is_near_miss(305, 300) is True
    assert rss.is_near_miss(451, 300) is False
    assert rss.is_near_miss(305, 300, factor=0) is False
    assert rss.is_near_miss(300, 300) is False
    monkeypatch.setenv(rss.NEAR_MISS_FACTOR_ENV, "0")
    assert rss.is_near_miss(305, 300) is False


def test_trim_prompt_states_limit_files_and_owner_rule():
    prompt = trim_prompt("+x = 1\n", 300, [("f.py", 290, 15)])
    assert "300-line limit" in prompt and "f.py:+290/-15" in prompt
    assert "NEVER touch test" in prompt and "SEARCH/REPLACE" in prompt
    assert prompt.endswith("+x = 1\n")


def test_docstring_trim_applies_and_lowers_numstat(repo):
    result = apply_trim(str(repo), _block("f.py", '    """Long doc.\n\n    More doc.\n    """\n'))
    assert result.applied, result.reason
    assert result.numstat == (("f.py", 0, 4),)
    text = (repo / "f.py").read_text()
    assert "Long doc" not in text and "return x" in text
    assert len(text.splitlines()) == len(SRC.splitlines()) - 4


def test_comment_trim_with_parsed_blocks(repo):
    result = apply_trim(str(repo), [EditBlock("f.py", "    # why\n", "", 1)])
    assert result.applied, result.reason
    assert result.numstat == (("f.py", 0, 1),)
    assert "# why" not in (repo / "f.py").read_text()


def test_test_file_block_rejected_tree_identical(repo):
    before, fp = _snapshot(repo), protected_fingerprint(str(repo))
    result = apply_trim(str(repo), _block("tests/test_x.py", "    assert True\n", "    pass\n"))
    assert not result.applied and result.numstat == ()
    assert "protected" in result.reason
    assert _snapshot(repo) == before
    assert protected_fingerprint(str(repo)) == fp
    (repo / "tests" / "test_x.py").write_text("def test_x():\n    assert False\n")
    assert protected_fingerprint(str(repo)) != fp


def test_unsafe_paths_rejected_without_writing(repo, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 1\n")
    os.symlink(outside, repo / "link.py")
    before = _snapshot(repo)
    for path in ("../x", "/etc/x", "link.py"):
        result = apply_trim(str(repo), _block(path, "SECRET = 1\n", "SECRET = 2\n"))
        assert not result.applied, path
    assert outside.read_text() == "SECRET = 1\n"
    assert _snapshot(repo) == before


def test_garbage_input_leaves_tree_identical(repo):
    before = _snapshot(repo)
    result = apply_trim(str(repo), "garbage, not an edit block")
    assert not result.applied and result.numstat == ()
    assert _snapshot(repo) == before
