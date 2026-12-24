import subprocess
from pathlib import Path
from unittest.mock import patch
import pytest
from modules import diff_trim as trim
from modules.review_size_stats import is_near_miss

EDIT = 'f.py\n<<<<<<< SEARCH\n"""doc"""\n=======\n>>>>>>> REPLACE\n'
SOURCE = b'"""doc"""\n# comment\nx = 1\n'

def test_limits(monkeypatch):
    monkeypatch.delenv("NEXUS_NEAR_MISS_FACTOR", raising=False)
    assert is_near_miss(305, 300) and not is_near_miss(451, 300)
    monkeypatch.setenv("NEXUS_NEAR_MISS_FACTOR", "0")
    assert not is_near_miss(305, 300) and not is_near_miss(305, 300, 0)

def test_trim(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()
    git("init", "-q")
    f = tmp_path / "f.py"
    f.write_bytes(b"x = 1\n")
    git("add", "f.py")
    base = git("write-tree")
    f.write_bytes(SOURCE)
    assert git("diff", "--numstat", base) == "2\t0\tf.py"
    edits = EDIT + EDIT.replace("f.py", "./f.py").replace('"""doc"""', "# comment")
    assert trim.apply_trim(tmp_path, edits, base) == (True, (), "applied")
    assert not trim.apply_trim(tmp_path, edits, base).applied
    assert not git("diff", base)

def test_refusals(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "link").symlink_to("f.py")
    for name in ("f.py", "tests/test_x.py", ".git"):
        (tmp_path / name).write_bytes(SOURCE)
    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    before = snapshot()
    with patch.object(subprocess, "check_output", return_value=""):
        for name in ("tests/test_x.py", ".git", "../x", "/etc/x", "link", "f.py"):
            assert not trim.apply_trim(tmp_path, EDIT + EDIT.replace("f.py", name)).applied
        assert not trim.apply_trim(tmp_path, "garbage").applied
    assert snapshot() == before

def test_rollback(tmp_path):
    f, g = tmp_path / "f.py", tmp_path / "g.py"
    f.write_bytes(SOURCE)
    g.write_bytes(SOURCE)
    both = EDIT + EDIT.replace("f.py", "g.py")
    for effects in ([OSError()], [{}, {"changed": 1}], [{}, RuntimeError()]):
        with patch.object(trim, "protected_fingerprint", side_effect=effects):
            assert not trim.apply_trim(tmp_path, both).applied
        assert f.read_bytes() == g.read_bytes() == SOURCE
    write = Path.write_bytes
    def interrupt(path, data):
        if path == g and (persistent or data != SOURCE):
            write(path, b"x")
            raise OSError if persistent else KeyboardInterrupt
        return write(path, data)
    persistent = True
    with patch.object(Path, "write_bytes", interrupt):
        assert "UNRECOVERED" in trim.apply_trim(tmp_path, both).reason and f.read_bytes() == SOURCE
    persistent = False
    g.write_bytes(SOURCE)
    with patch.object(Path, "write_bytes", interrupt), pytest.raises(KeyboardInterrupt):
        trim.apply_trim(tmp_path, both)
    assert f.read_bytes() == g.read_bytes() == SOURCE
