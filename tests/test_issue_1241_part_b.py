import subprocess
from pathlib import Path

import pytest

from modules.diff_trim import apply_trim, trim_prompt

DIRTY = b'"""doc"""\n# comment\nx = 1\ny = 2\n'
TRIM = 'foo.py\n<<<<<<< SEARCH\n"""doc"""\n# comment\n=======\n>>>>>>> REPLACE\n'
FENCED = f"```text\n{TRIM}```"


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_x.py").write_bytes(DIRTY)
    (tmp_path / "foo.py").write_bytes(b"x = 1\n")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    git("add", "-A")
    baseline = git("write-tree")
    (tmp_path / "foo.py").write_bytes(DIRTY)
    return tmp_path, baseline


def snapshot(root):
    return {p: p.read_bytes() for p in root.rglob("*") if ".git" not in p.parts and p.is_file()}


def test_trim_and_retry(repo):
    root, base = repo
    assert "logging" in trim_prompt("diff", 300, [])
    result = apply_trim(root, FENCED, base)
    assert result.applied and result.numstat == (("foo.py", 1, 0),)
    assert not apply_trim(root, TRIM, base).applied
    assert (root / "foo.py").read_bytes() == b"x = 1\ny = 2\n"


def test_rejections(repo):
    root, base = repo
    (root / "link").symlink_to(root / "foo.py")
    (root / ".git/x").write_bytes(DIRTY)
    before = snapshot(root)
    assert not apply_trim(root, TRIM, "missing-baseline").applied
    assert snapshot(root) == before
    for name in ("tests/test_x.py", "../x", "/etc/x", ".git/x", "link"):
        assert not apply_trim(root, TRIM.replace("foo.py", name), base).applied
        assert snapshot(root) == before and (root / ".git/x").read_bytes() == DIRTY
    for blocks in ("garbage", FENCED + "\nbroken", "junk\n" + FENCED, FENCED + "\n" + FENCED):
        assert not apply_trim(root, blocks, base).applied
        assert snapshot(root) == before


@pytest.mark.parametrize("interrupt", [False, True])
def test_partial_write(repo, monkeypatch, interrupt):
    root, base = repo
    other = root / "other.py"
    other.write_bytes(DIRTY)
    write = Path.write_bytes

    def flaky(path, data):
        if path == other:
            if data != DIRTY:
                write(path, b"partial")
                raise KeyboardInterrupt() if interrupt else OSError("crash")
            if not interrupt:
                raise OSError("restore error")
        return write(path, data)

    monkeypatch.setattr(Path, "write_bytes", flaky)
    blocks = TRIM + TRIM.replace("foo.py", "other.py")
    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            apply_trim(root, blocks, base)
        assert other.read_bytes() == DIRTY
    else:
        result = apply_trim(root, blocks, base)
        assert not result.applied and "restore error" in result.reason and "other.py" in result.reason
    assert (root / "foo.py").read_bytes() == DIRTY
