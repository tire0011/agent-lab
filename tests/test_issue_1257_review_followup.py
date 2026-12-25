"""#1257: .git paths rejected, numstat keys normalized, restores never write through links.
#1270: entries independent and all reported, failed link/dir destinations intact, own-prefix cleanup."""
import os
from pathlib import Path

import pytest

import modules.diff_trim as dt
from modules.diff_trim import near_miss_salvage

DOC = '"""\n' + "".join(f"doc line {i}\n" for i in range(8)) + '"""\n'  # 10 lines
BODY = DOC + "".join(f"x{i} = {i}\n" for i in range(295))  # 305 lines
TRIM = f"big.py\n<<<<<<< SEARCH\n{DOC}=======\n>>>>>>> REPLACE\n"
RESIDUE = dt._RESTORE_TEMP_PREFIX + "*"

@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(dt.subprocess, "check_output", lambda *a, **k: "305\t0\tbig.py\n")
    (root := tmp_path / "wt").joinpath("tests").mkdir(parents=True)
    (root / "tests/test_x.py").write_text("import unittest\n")
    (root / "big.py").write_text(BODY)
    return root

def _fail_on(monkeypatch, names, exc=OSError("disk full")):
    real = os.replace
    def replace(src, dst):
        if Path(dst).name in names and Path(src).is_file():  # only the temp-file swap
            raise exc
        return real(src, dst)
    monkeypatch.setattr(os, "replace", replace)

def test_git_path_rejected_and_dot_slash_accepted(repo):
    (repo / ".git").mkdir()
    (repo / ".git/config").write_text("secret\n")
    for rel in (".git/config", "sub/.git/hook"):
        with pytest.raises(ValueError, match="unsafe snapshot path"):
            near_miss_salvage(str(repo), [(rel, 5, 0)], 300, lambda p: TRIM, lambda: True, lambda: 1)
    result = near_miss_salvage(str(repo), [("./big.py", 305, 0)], 300, lambda p: TRIM,
                               lambda: True, lambda: len((repo / "big.py").read_text().splitlines()))
    assert (result["outcome"], result["after"]) == ("saved", 295)

def test_link_swapped_in_after_checks_is_replaced(repo, monkeypatch):
    outside, target, real_mkdir = repo.parent / "outside.py", repo / "big.py", Path.mkdir
    outside.write_text("secret\n")
    def swapping_mkdir(self, *args, **kwargs):
        if self == repo and not target.is_symlink():
            target.unlink(); target.symlink_to(outside)
        return real_mkdir(self, *args, **kwargs)
    monkeypatch.setattr(Path, "mkdir", swapping_mkdir)
    assert dt._restore(repo, {"big.py": BODY.encode()}) == []
    assert not target.is_symlink() and target.read_bytes() == BODY.encode()
    assert outside.read_text() == "secret\n" and not list(repo.glob(RESIDUE))

def test_every_entry_attempted_reported_and_rerun_finishes(repo, monkeypatch):
    for name in ("a.py", "c.py", "new.py"):
        (repo / name).write_text("trimmed\n")
    snap = {"a.py": b"a\n", "big.py": b"big\n", "c.py": b"c\n", "new.py": None}
    _fail_on(monkeypatch, {"a.py", "c.py"})
    failures = dt._restore(repo, snap)
    assert len(failures) == 2 and "a.py" in failures[0] and "c.py" in failures[1]
    assert (repo / "big.py").read_bytes() == b"big\n" and not (repo / "new.py").exists()
    assert (repo / "a.py").read_text() == (repo / "c.py").read_text() == "trimmed\n"
    monkeypatch.undo()
    assert dt._restore(repo, snap) == [] and dt._restore(repo, snap) == []  # rerun, then no-op
    assert [(repo / n).read_bytes() for n in ("a.py", "c.py")] == [b"a\n", b"c\n"]
    assert not list(repo.glob(RESIDUE))

def test_interrupt_propagates_after_later_entries_restored(repo, monkeypatch):
    (repo / "a.py").write_text("trimmed\n")
    _fail_on(monkeypatch, {"a.py"}, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        dt._restore(repo, {"a.py": b"a\n", "big.py": b"big\n"})
    assert (repo / "big.py").read_bytes() == b"big\n" and (repo / "a.py").read_text() == "trimmed\n"
    assert not list(repo.glob(RESIDUE))

@pytest.mark.parametrize("kind", ["symlink", "hardlink", "dir"])
@pytest.mark.parametrize("fault", ["mkstemp", "write", "replace"])
def test_failed_write_keeps_link_or_dir_destination(repo, monkeypatch, kind, fault):
    other, dest = repo.parent / "other.py", repo / "big.py"
    other.write_text("other\n"); dest.unlink()
    if kind == "dir":
        dest.mkdir()
        (dest / "inner.py").write_text("inner\n")
    else:
        dest.symlink_to(other) if kind == "symlink" else os.link(other, dest)
    if fault == "replace":
        _fail_on(monkeypatch, {"big.py"})
    else:
        def crash(*args, **kwargs):  # fdopen: the fd is closed as a dying process would
            _ = fault == "write" and os.close(args[0])
            raise OSError("crash halfway")
        monkeypatch.setattr(*((dt.tempfile, "mkstemp") if fault == "mkstemp" else (os, "fdopen")), crash)
    failures = dt._restore(repo, {"big.py": BODY.encode()})
    assert len(failures) == 1 and "big.py" in failures[0]
    assert other.read_text() == "other\n" and not list(repo.glob(RESIDUE))
    kept = {"dir": lambda: (dest / "inner.py").read_text() == "inner\n", "symlink": dest.is_symlink,
            "hardlink": lambda: os.stat(dest).st_nlink == 2}
    assert kept[kind]()
    monkeypatch.undo()
    assert dt._restore(repo, {"big.py": BODY.encode()}) == []  # rerun once the fault is gone
    assert not dest.is_symlink() and dest.read_bytes() == BODY.encode()
    assert other.read_text() == "other\n" and not list(repo.glob(RESIDUE))

def test_cleanup_deletes_only_own_killed_run_temp_files(repo):
    user, own_dir = repo / ".restore-notes", repo / (dt._RESTORE_TEMP_PREFIX + "dir")
    stale = repo / (dt._RESTORE_TEMP_PREFIX + "killed1")  # killed between mkstemp and os.replace
    user.write_text("keep\n"); stale.write_text("partial\n")  # user: old ".restore-*" glob hit
    own_dir.mkdir()  # could be a staged dir of a killed run: never deleted
    assert dt._restore(repo, {"big.py": BODY.encode()}) == []
    assert user.read_text() == "keep\n" and own_dir.is_dir() and not stale.exists()
