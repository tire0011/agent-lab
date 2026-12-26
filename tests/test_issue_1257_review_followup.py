"""#1257 (review follow-up for #1253): _snapshot rejects .git paths and keys by
normalized posix relatives, and _restore writes via temp file + os.replace so a
link swapped in after the checks is replaced, never followed. #1270: entries are
independent - every entry is attempted and all failures are reported together."""
import os
from pathlib import Path

import pytest

import modules.diff_trim as dt
from modules.diff_trim import near_miss_salvage

DOC = '"""\n' + "".join(f"doc line {i}\n" for i in range(8)) + '"""\n'  # 10 lines
BODY = DOC + "".join(f"x{i} = {i}\n" for i in range(295))  # 305 lines
TRIM = f"big.py\n<<<<<<< SEARCH\n{DOC}=======\n>>>>>>> REPLACE\n"

class _FakeSubprocess:
    check_output = staticmethod(lambda *a, **k: "305\t0\tbig.py\n")

@pytest.fixture(autouse=True)
def fake_git(monkeypatch):
    monkeypatch.setattr(dt, "subprocess", _FakeSubprocess)

@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "wt"
    (root / "tests").mkdir(parents=True)
    (root / "tests/test_x.py").write_text("import unittest\n")
    (root / "big.py").write_text(BODY)
    return root

def test_git_listed_path_rejected_before_generate(repo):
    (repo / ".git").mkdir()
    (repo / ".git/config").write_text("secret\n")
    called = []
    for rel in (".git/config", "sub/.git/hook"):
        with pytest.raises(ValueError, match="unsafe snapshot path"):
            near_miss_salvage(str(repo), [(rel, 5, 0)], 300,
                              lambda p: called.append(p) or TRIM, lambda: True, lambda: 1)
    assert not called and (repo / ".git/config").read_text() == "secret\n"

def test_dot_slash_numstat_spelling_is_accepted(repo):
    # './big.py' normalizes to 'big.py', so the edit is inside the allowed set.
    result = near_miss_salvage(str(repo), [("./big.py", 305, 0)], 300, lambda p: TRIM,
                               lambda: True, lambda: len((repo / "big.py").read_text().splitlines()))
    assert (result["outcome"], result["after"]) == ("saved", 295)
    assert (repo / "big.py").read_text() == BODY.split('"""\n', 2)[2]

def test_restore_replaces_link_swapped_in_after_checks(repo, monkeypatch):
    outside = repo.parent / "outside.py"
    outside.write_text("secret\n")
    target = repo / "big.py"
    real_mkdir = Path.mkdir
    def swapping_mkdir(self, *args, **kwargs):
        # Swap a symlink in between the validation above and the write below.
        if self == repo and target.exists() and not target.is_symlink():
            target.unlink()
            target.symlink_to(outside)
        return real_mkdir(self, *args, **kwargs)
    monkeypatch.setattr(Path, "mkdir", swapping_mkdir)
    failures = dt._restore(repo, {"big.py": BODY.encode()})
    assert failures == []
    assert not os.path.islink(target) and target.read_bytes() == BODY.encode()
    assert outside.read_text() == "secret\n"
    assert not list(repo.glob(".restore-*"))  # no temp file residue

TRIMMED = BODY.split('"""\n', 2)[2]  # big.py after TRIM removed DOC

def _two_file_repo(repo):
    """big.py trimmed (pre-restore state), other.py present; snapshot of both."""
    (repo / "big.py").write_text(TRIMMED)
    (repo / "other.py").write_text("other = 1\n")
    return {"big.py": BODY.encode(), "other.py": b"other = 2\n"}

def test_restore_blocked_entry_does_not_stop_the_others(repo, monkeypatch):
    # #1270: one blocked entry must not stop the other entries from being undone.
    (repo / "big.py").write_text(TRIMMED)
    (repo / "new.py").write_text("new\n")  # created after the snapshot: data None
    (repo / "other.py").write_text("other = 1\n")
    snapshot = {"big.py": BODY.encode(), "new.py": None, "other.py": b"other = 2\n"}
    other = repo / "other.py"
    real_replace = os.replace
    def flaky_replace(src, dst):
        if Path(dst) == other:
            raise OSError("disk full")
        return real_replace(src, dst)
    monkeypatch.setattr(os, "replace", flaky_replace)
    failures = dt._restore(repo, snapshot)
    assert len(failures) == 1 and "other.py" in failures[0]
    assert (repo / "big.py").read_bytes() == BODY.encode()  # every other entry still restored
    assert not (repo / "new.py").exists()  # the deletion still happened
    assert other.read_text() == "other = 1\n"  # the failed entry is untouched
    assert not list(repo.glob(".restore-*"))
    monkeypatch.setattr(os, "replace", real_replace)
    assert dt._restore(repo, snapshot) == []  # a retry once the obstruction is gone
    assert (repo / "big.py").read_bytes() == BODY.encode()
    assert not (repo / "new.py").exists()
    assert other.read_bytes() == b"other = 2\n"

def test_restore_interrupt_propagates_after_all_entries_attempted(repo, monkeypatch):
    snapshot = _two_file_repo(repo)
    other = repo / "other.py"
    real_replace = os.replace
    def interrupting_replace(src, dst):
        if Path(dst) == other:
            raise KeyboardInterrupt
        return real_replace(src, dst)
    monkeypatch.setattr(os, "replace", interrupting_replace)
    with pytest.raises(KeyboardInterrupt):
        dt._restore(repo, snapshot)
    assert (repo / "big.py").read_bytes() == BODY.encode()  # restored before the interrupt
    assert other.read_text() == "other = 1\n"  # the failed entry is untouched
    assert not list(repo.glob(".restore-*"))

def test_restore_crash_mid_write_leaves_destination_intact(repo, monkeypatch):
    # A crash halfway through the temp-file write never half-writes the target.
    snapshot = _two_file_repo(repo)
    real_fdopen = os.fdopen
    writes = []
    def crashing_fdopen(fd, mode="r", *args, **kwargs):
        handle = real_fdopen(fd, mode, *args, **kwargs)
        if mode == "wb":
            writes.append(1)
            if len(writes) == 2:  # the second restore write crashes halfway
                class Crash:
                    def __enter__(self): return self
                    def __exit__(self, *exc): handle.close()
                    def write(self, data):
                        handle.write(data[:4])
                        raise OSError("simulated crash")
                return Crash()
        return handle
    monkeypatch.setattr(os, "fdopen", crashing_fdopen)
    failures = dt._restore(repo, snapshot)
    assert len(failures) == 1 and "other.py" in failures[0]
    assert (repo / "other.py").read_text() == "other = 1\n"  # never half-written
    assert (repo / "big.py").read_bytes() == BODY.encode()  # the earlier entry still restored
    assert not list(repo.glob(".restore-*"))  # the partial temp file is cleaned up

def test_restore_runs_twice_is_a_safe_no_op(repo):
    snapshot = {"big.py": BODY.encode()}
    assert dt._restore(repo, snapshot) == []
    assert dt._restore(repo, snapshot) == []  # second run changes nothing
    assert (repo / "big.py").read_bytes() == BODY.encode()
    assert not list(repo.glob(".restore-*"))

def test_restore_cleans_temp_residue_of_a_killed_run(repo):
    stale = repo / (dt._TMP_PREFIX + "999-killed1")
    stale.write_text("partial\n")  # left by a run killed between mkstemp and os.replace
    assert dt._restore(repo, {"big.py": BODY.encode()}) == []
    assert not stale.exists() and (repo / "big.py").read_bytes() == BODY.encode()

def test_restore_reports_all_blocked_entries(repo):
    # #1270: two permanently blocked entries are both named, not just the first.
    outside = repo.parent / "outside"
    outside.mkdir()
    snapshot = {"big.py": BODY.encode()}
    for sub in ("sub1", "sub2"):
        (repo / sub).mkdir()
        (repo / sub / "code.py").write_text("code\n")
        snapshot[f"{sub}/code.py"] = b"code\n"
        (repo / sub / "code.py").unlink()
        (repo / sub).rmdir()
        (repo / sub).symlink_to(outside)  # parent swapped for a symlink: blocked
    (repo / "big.py").write_text(TRIMMED)
    failures = dt._restore(repo, snapshot)
    assert len(failures) == 2
    assert any("sub1/code.py" in f for f in failures)
    assert any("sub2/code.py" in f for f in failures)
    assert (repo / "big.py").read_bytes() == BODY.encode()  # the unblocked entry restored
    assert not list(outside.iterdir())  # nothing written through the symlinked parents

def test_restore_cleanup_deletes_only_own_prefixed_regular_files(repo):
    # #1273: cleanup owns only this module's prefix; anything else is left alone.
    user = repo / ".restore-notes"
    user.write_text("keep\n")  # matched the old ".restore-*" glob: must survive
    stale = repo / (dt._TMP_PREFIX + "123-x")  # leftover of a run killed mid-restore
    stale.write_text("partial\n")
    prefixed_dir = repo / (dt._TMP_PREFIX + "123-d")
    prefixed_dir.mkdir()  # a directory with the prefix is never removed
    assert dt._restore(repo, {"big.py": BODY.encode()}) == []
    assert user.read_text() == "keep\n" and not stale.exists()
    assert prefixed_dir.is_dir() and (repo / "big.py").read_bytes() == BODY.encode()

@pytest.mark.parametrize("kind", ["file", "symlink"])
def test_restore_failed_replace_keeps_destination(repo, monkeypatch, kind):
    # #1272 part B: the destination is never unlinked first, so a failed
    # os.replace leaves the original file or symlink in place, unchanged.
    outside = repo.parent / "outside.py"
    outside.write_text("secret\n")
    target = repo / "big.py"
    if kind == "file":
        target.write_text(TRIMMED)
    else:
        target.unlink()
        target.symlink_to(outside)
    def failing_replace(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", failing_replace)
    failures = dt._restore(repo, {"big.py": BODY.encode()})
    assert len(failures) == 1 and "big.py" in failures[0]  # reported in the part A list
    if kind == "file":
        assert target.read_text() == TRIMMED  # the original bytes are still there
    else:
        assert target.is_symlink() and os.readlink(target) == str(outside)  # link not removed
    assert outside.read_text() == "secret\n"  # never written through the link
    assert not list(repo.glob(dt._TMP_PREFIX + "*"))  # the staged temp file is cleaned up

def test_restore_failed_replace_moves_directory_back(repo, monkeypatch):
    # #1272 part B: a directory destination is moved aside to a temp name and
    # moved back when the replace fails, so nothing is lost.
    target = repo / "big.py"
    target.unlink()
    target.mkdir()
    (target / "inner.py").write_text("inner\n")
    real_replace = os.replace
    def failing_replace(src, dst):
        if Path(dst) == target and Path(src).is_file():  # only the temp-file swap
            raise OSError("disk full")
        return real_replace(src, dst)
    monkeypatch.setattr(os, "replace", failing_replace)
    failures = dt._restore(repo, {"big.py": BODY.encode()})
    assert len(failures) == 1 and "big.py" in failures[0]
    assert (target / "inner.py").read_text() == "inner\n"  # the directory was moved back
    assert not list(repo.glob(dt._TMP_PREFIX + "*"))  # no temp file or staged dir left
