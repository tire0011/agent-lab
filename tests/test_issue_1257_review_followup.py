"""#1257 (review follow-up for #1253): _snapshot rejects .git paths and keys by
normalized posix relatives, and _restore writes via temp file + os.replace so a
link swapped in after the checks is replaced, never followed."""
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
