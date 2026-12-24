"""#1209 part 1: near-miss boundaries, trim prompt and the code-enforced owner
rule in apply_trim (no model; blocks stand in for the local client)."""

import os
from pathlib import Path

import pytest

from modules import diff_trim
from modules import review_size_stats as rss
from modules.diff_trim import apply_trim, protected_fingerprint, trim_prompt

SRC = 'import logging\n\n\ndef f(x):\n    """Doc.\n\n    More doc.\n    """\n    # why\n' \
      '    if x < 0:\n        logging.warning("neg")\n        raise ValueError(\n' \
      '            """negative"""\n        )\n    return x\n'


def _block(path, search, replacement=""):
    return f"{path}\n<<<<<<< SEARCH\n{search}=======\n{replacement}>>>>>>> REPLACE\n"


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "f.py").write_text(SRC)
    (tmp_path / "g.py").write_text("# g\nY = 1\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_f.py").write_text("# c\ndef test_f():\n    assert True\n")
    return tmp_path


def test_boundaries(monkeypatch):
    monkeypatch.delenv(rss.NEAR_MISS_FACTOR_ENV, raising=False)
    assert rss.is_near_miss(305, 300)
    assert rss.is_near_miss(450, 300)
    assert not rss.is_near_miss(451, 300)
    assert not rss.is_near_miss(300, 300)
    assert not rss.is_near_miss(305, 300, factor=0)
    monkeypatch.setenv(rss.NEAR_MISS_FACTOR_ENV, "0")
    assert not rss.is_near_miss(305, 300)
    monkeypatch.setenv(rss.NEAR_MISS_FACTOR_ENV, "junk")
    assert rss.is_near_miss(305, 300)


def test_prompt_names_limit_files_and_rules():
    prompt = trim_prompt("+x = 1\n", 300, [("f.py", 290, 15)])
    assert "300-line limit" in prompt and "f.py:+290/-15" in prompt and "+x = 1" in prompt
    assert "NEVER touch test files" in prompt and "SEARCH/REPLACE" in prompt


def test_docstring_and_comment_cut_allowed(repo):
    out = _block("f.py", '    """Doc.\n\n    More doc.\n    """\n    # why\n') + _block("g.py", "# g\n")
    ok, detail = apply_trim(str(repo), out, ["f.py", "g.py"])
    assert ok, detail
    assert "Doc" not in (repo / "f.py").read_text() and "raise ValueError" in (repo / "f.py").read_text()
    assert (repo / "g.py").read_text() == "Y = 1\n"


@pytest.mark.parametrize("search,replacement", [
    ('        logging.warning("neg")\n', ""),                       # logging
    ("    if x < 0:\n", "    if x <= 0:\n"),                        # check weakened
    ('            """negative"""\n', ""),                          # message arg, not a docstring
    ('    """Doc.\n\n    More doc.\n    """\n', "    pass\n"),       # code added
])
def test_code_changes_refused_byte_identical(repo, search, replacement):
    before = (repo / "f.py").read_bytes()
    ok, _ = apply_trim(str(repo), _block("f.py", search, replacement), ["f.py"])
    assert not ok
    assert (repo / "f.py").read_bytes() == before


def test_test_file_trim_rejected_although_harmless(repo):
    """Owner rule: even a harmless comment cut in a test file is refused."""
    fingerprint = protected_fingerprint(str(repo))
    ok, detail = apply_trim(str(repo), _block("tests/test_f.py", "# c\n"), ["tests/test_f.py"])
    assert not ok and "protected" in detail
    assert protected_fingerprint(str(repo)) == fingerprint
    (repo / "tests" / "test_f.py").write_text("def test_f():\n    pass\n")
    assert protected_fingerprint(str(repo)) != fingerprint


def test_protected_paths():
    for path in ("tests/test_x.py", "test/helper.py", "pkg/conftest.py", "pytest.ini",
                 "pyproject.toml", "pkg/foo_test.py", "./tests/x.py",
                 "testing/x.py", "pkg/test_utils/x.py"):
        assert diff_trim.is_protected_path(path), path
    assert not diff_trim.is_protected_path("modules/contest.py")
    assert not diff_trim.is_protected_path("modules/latest.py")


def test_garbage_and_partial_invalid_write_nothing(repo):
    before = {p: (repo / p).read_bytes() for p in ("f.py", "g.py")}
    assert not apply_trim(str(repo), "garbage", ["f.py"])[0]
    mixed = _block("g.py", "# g\n") + _block("f.py", "    return x\n")
    assert not apply_trim(str(repo), mixed, ["f.py", "g.py"])[0]
    assert {p: (repo / p).read_bytes() for p in before} == before


def test_unsafe_paths_refused(repo, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "o.py").write_text("# c\nY = 2\n")
    os.symlink(outside / "o.py", repo / "link.py")
    os.symlink(outside, repo / "linkdir")
    (repo / "notes.md").write_text("# c\n")
    eligible = ["../outside/o.py", "/etc/passwd", ".git/config", "link.py",
                "linkdir/o.py", "missing.py", "notes.md", "g.py"]
    for path in eligible[:-1]:
        assert not apply_trim(str(repo), _block(path, "# c\n"), eligible)[0], path
    assert not apply_trim(str(repo), _block("g.py", "", "# x\n"), eligible)[0]  # empty SEARCH
    assert not apply_trim(str(repo), _block("f.py", "# why\n"), eligible)[0]  # not eligible
    assert (outside / "o.py").read_text() == "# c\nY = 2\n"


def test_applying_twice_is_refused_and_harmless(repo):
    out = _block("g.py", "# g\n")
    assert apply_trim(str(repo), out, ["g.py"])[0]
    assert not apply_trim(str(repo), out, ["g.py"])[0]
    assert (repo / "g.py").read_text() == "Y = 1\n"


def test_write_crash_restores_or_raises(repo, monkeypatch):
    out = _block("f.py", "    # why\n") + _block("g.py", "# g\n")
    before = {p: (repo / p).read_bytes() for p in ("f.py", "g.py")}
    real, calls = Path.write_bytes, []

    def flaky(self, data):
        calls.append(self.name)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", flaky)
    ok, detail = apply_trim(str(repo), out, ["f.py", "g.py"])
    assert not ok and "restored" in detail
    assert {p: (repo / p).read_bytes() for p in before} == before

    def broken(self, data):
        calls.append(self.name)
        if len(calls) > 3:
            raise OSError("read-only")
        return real(self, data)

    calls.clear()
    monkeypatch.setattr(Path, "write_bytes", broken)
    out3 = out + _block("f.py", "    # why\n")  # fails validation: nothing written
    assert not apply_trim(str(repo), out3, ["f.py", "g.py"])[0]
    assert not calls
    calls[:] = ["x", "x"]  # next write (f.py) succeeds, g.py fails, restore of f.py fails
    with pytest.raises(diff_trim.TrimRestoreError):
        apply_trim(str(repo), out, ["f.py", "g.py"])


def test_interrupt_mid_write_restores_and_reraises(repo, monkeypatch):
    out = _block("f.py", "    # why\n") + _block("g.py", "# g\n")
    before = {p: (repo / p).read_bytes() for p in ("f.py", "g.py")}
    real, calls = Path.write_bytes, []

    def interrupted(self, data):
        calls.append(self.name)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", interrupted)
    with pytest.raises(KeyboardInterrupt):
        apply_trim(str(repo), out, ["f.py", "g.py"])
    assert {p: (repo / p).read_bytes() for p in before} == before
