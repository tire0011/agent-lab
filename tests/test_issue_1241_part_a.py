"""Issue #1247 (#1241 part A): is_near_miss() and protected_fingerprint(), pure."""

from __future__ import annotations

from modules.diff_trim import protected_fingerprint
from modules.review_size_stats import is_near_miss


def test_near_miss_default_and_disabled(monkeypatch):
    monkeypatch.delenv("NEXUS_NEAR_MISS_FACTOR", raising=False)
    assert is_near_miss(305, 300) is True
    assert is_near_miss(451, 300) is False
    assert is_near_miss(305, 300, 0) is False
    for value in ("0", "not-a-number"):
        monkeypatch.setenv("NEXUS_NEAR_MISS_FACTOR", value)
        assert is_near_miss(305, 300) is False


def test_near_miss_env_override(monkeypatch):
    monkeypatch.setenv("NEXUS_NEAR_MISS_FACTOR", "2")
    assert is_near_miss(451, 300) is True
    assert is_near_miss(601, 300) is False


def _tree(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_bytes(b"x = 1\n")
    (tmp_path / "modules").mkdir()
    (tmp_path / "modules" / "foo.py").write_bytes(b"foo = 1\n")
    (tmp_path / "pytest.ini").write_bytes(b"[pytest]\n")
    return tmp_path


def test_fingerprint_tracks_only_protected_files(tmp_path):
    root = _tree(tmp_path)
    before = protected_fingerprint(str(root))
    assert protected_fingerprint(str(root)) == before  # untouched tree
    (tmp_path / "modules" / "foo.py").write_bytes(b"foo = 2\n")
    assert protected_fingerprint(str(root)) == before  # modules/ is not protected
    (tmp_path / "tests" / "test_x.py").write_bytes(b"x = 2\n")
    assert protected_fingerprint(str(root)) != before  # tests/ is protected


def test_fingerprint_missing_files_are_fine(tmp_path):
    empty = protected_fingerprint(str(tmp_path))
    (tmp_path / "modules").mkdir()
    (tmp_path / "modules" / "foo.py").write_bytes(b"foo = 1\n")
    assert protected_fingerprint(str(tmp_path)) == empty
