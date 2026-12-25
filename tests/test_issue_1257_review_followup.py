"""#1257 (review follow-up for #1253): _snapshot rejects .git paths and keys by
normalized posix relatives, and _restore writes via temp file + os.replace so a
link swapped in after the checks is replaced, never followed. _restore is also
all-or-nothing: backups of replaced destinations are staged and rolled back
when any later restore step fails, so a failed restore leaves the tree as it
found it (blocking review of experiment 305d2fc5)."""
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

def test_restore_rolls_back_replacements_when_a_later_step_fails(repo, monkeypatch):
    # Blocking review of 305d2fc5: a failure after a replacement must not leave
    # the original file lost - the staged backup is put back.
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
    assert (repo / "big.py").read_text() == TRIMMED  # replacement rolled back
    assert (repo / "new.py").read_text() == "new\n"  # deletion rolled back
    assert other.read_text() == "other = 1\n"  # the failed entry is untouched
    assert not list(repo.glob(".restore-*"))
    monkeypatch.setattr(os, "replace", real_replace)
    assert dt._restore(repo, snapshot) == []  # a retry once the obstruction is gone
    assert (repo / "big.py").read_bytes() == BODY.encode()
    assert not (repo / "new.py").exists()
    assert other.read_bytes() == b"other = 2\n"

def test_restore_interrupt_rolls_back_then_propagates(repo, monkeypatch):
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
    assert (repo / "big.py").read_text() == TRIMMED  # rolled back before propagating
    assert other.read_text() == "other = 1\n"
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
    assert (repo / "big.py").read_text() == TRIMMED  # earlier replacement rolled back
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

def test_restore_backup_read_never_follows_a_swapped_link(repo, monkeypatch):
    outside = repo.parent / "outside.py"
    outside.write_text("secret\n")
    target = repo / "big.py"
    real_open = os.open
    swapped = []
    def swapping_open(path, flags, *args):
        if Path(path) == target and not swapped:
            swapped.append(1)
            target.unlink()
            target.symlink_to(outside)  # link swapped in after the removal check
        return real_open(path, flags, *args)
    monkeypatch.setattr(os, "open", swapping_open)
    failures = dt._restore(repo, {"big.py": BODY.encode()})
    assert len(failures) == 1 and "big.py" in failures[0]  # O_NOFOLLOW refuses the read
    assert outside.read_text() == "secret\n"  # never read through the link
    assert not list(repo.glob(".restore-*"))
