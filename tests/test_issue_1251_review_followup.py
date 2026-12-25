import subprocess
from pathlib import Path

import pytest

from modules.diff_trim import apply_trim

DOC = b"# T\n\n```python\nx = 1\n```\n\ntail\n"
TRIMMED = b"# T\n\n\ntail\n"
BLOCK = "doc.md\n<<<<<<< SEARCH\n```python\nx = 1\n```\n=======\n>>>>>>> REPLACE\n"
DIRTY = b'"""doc"""\n# comment\nx = 1\ny = 2\n'


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_x.py").write_bytes(b"pass\n")
    (tmp_path / "doc.md").write_bytes(DOC)
    (tmp_path / "foo.py").write_bytes(DIRTY)
    (tmp_path / "other.py").write_bytes(DIRTY)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    git("add", "-A")
    baseline = git("write-tree")
    return tmp_path, baseline


def test_fences_inside_edit_content(repo):
    root, base = repo
    for text in (BLOCK, f"```text\n{BLOCK}```"):
        result = apply_trim(root, text, base)
        assert result.applied, result.reason
        assert result.numstat == (("doc.md", 0, 3),)
        assert (root / "doc.md").read_bytes() == TRIMMED
        (root / "doc.md").write_bytes(DOC)


def test_fence_wrapper_still_strict(repo):
    root, base = repo
    fenced = f"```text\n{BLOCK}```"
    for text in (fenced + "\nbroken", "junk\n" + fenced, fenced + "\n" + fenced,
                 BLOCK + "\n```", "```\n" + BLOCK, "garbage"):
        assert not apply_trim(root, text, base).applied
        assert (root / "doc.md").read_bytes() == DOC


def test_rollback_continues_after_baseexception(repo, monkeypatch):
    root, base = repo
    other = root / "other.py"
    write = Path.write_bytes

    def flaky(path, data):
        if path == other:
            if data != DIRTY:
                write(path, b"partial")
                raise OSError("crash")
            raise KeyboardInterrupt()
        return write(path, data)

    monkeypatch.setattr(Path, "write_bytes", flaky)
    blocks = ("foo.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n"
              "other.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n")
    with pytest.raises(KeyboardInterrupt) as excinfo:
        apply_trim(root, blocks, base)
    # The interrupt during other.py's restore did not abort foo.py's restore.
    assert (root / "foo.py").read_bytes() == DIRTY
    assert other.read_bytes() == b"partial"
    # The original failure is preserved as context, not swallowed.
    assert isinstance(excinfo.value.__context__, OSError)
    assert "crash" in str(excinfo.value.__context__)


def test_rollback_baseexception_with_baseexception_error(repo, monkeypatch):
    root, base = repo
    other = root / "other.py"
    write = Path.write_bytes

    def flaky(path, data):
        if path == other:
            if data != DIRTY:
                write(path, b"partial")
            raise KeyboardInterrupt()
        return write(path, data)

    monkeypatch.setattr(Path, "write_bytes", flaky)
    blocks = ("foo.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n"
              "other.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n")
    with pytest.raises(KeyboardInterrupt):
        apply_trim(root, blocks, base)
    # The original interrupt propagates; the interrupt during other.py's
    # restore did not abort foo.py's restore.
    assert other.read_bytes() == b"partial"
    assert (root / "foo.py").read_bytes() == DIRTY
