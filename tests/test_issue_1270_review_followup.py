"""#1270 (review follow-up for #1257): _restore entries are independent - every
entry is attempted and reported - and temp cleanup only touches our own prefix."""
import os
from pathlib import Path

import modules.diff_trim as dt


def test_restore_attempts_every_entry_and_reports_all_failures(tmp_path, monkeypatch):
    # #1270: no early exit - later entries are tried, all failures reported, successes kept.
    snapshot = {"a.py": b"a\n", "b.py": b"b\n", "c.py": b"c\n"}
    for name in snapshot:
        (tmp_path / name).write_text("trimmed\n")
    real_replace = os.replace

    def flaky_replace(src, dst):
        if Path(dst).name != "b.py":
            raise OSError("disk full")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    failures = dt._restore(tmp_path, snapshot)
    assert len(failures) == 2 and "a.py" in failures[0] and "c.py" in failures[1]
    assert (tmp_path / "b.py").read_bytes() == b"b\n"  # restored between two failures
    assert (tmp_path / "a.py").read_text() == "trimmed\n"  # failed entries untouched
    assert (tmp_path / "c.py").read_text() == "trimmed\n"


def test_restore_cleans_only_its_own_temp_files(tmp_path):
    # #1270: cleanup only touches this module's temp prefix and only regular files.
    user = tmp_path / ".restore-notes"  # matched by the old generic ".restore-*" glob
    user.write_text("keep\n")
    stale = tmp_path / (dt._RESTORE_TEMP_PREFIX + "killed1")
    stale.write_text("partial\n")  # residue of a run killed between mkstemp and os.replace
    keep_dir = tmp_path / (dt._RESTORE_TEMP_PREFIX + "dir")
    keep_dir.mkdir()
    assert dt._restore(tmp_path, {"big.py": b"body\n"}) == []
    assert user.read_text() == "keep\n"  # not ours: never deleted
    assert keep_dir.is_dir()  # not ours: never deleted
    assert not stale.exists() and (tmp_path / "big.py").read_bytes() == b"body\n"
