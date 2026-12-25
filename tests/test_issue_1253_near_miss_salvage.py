"""#1253: pure near_miss_salvage() in modules/diff_trim.py (fakes only)."""

import subprocess

import pytest

import modules.diff_trim as dt
from modules.diff_trim import near_miss_salvage

DOC = '"""\n' + "".join(f"doc line {i}\n" for i in range(8)) + '"""\n'  # 10 lines
BODY = DOC + "".join(f"x{i} = {i}\n" for i in range(295))  # 305 lines
TRIM = f"big.py\n<<<<<<< SEARCH\n{DOC}=======\n>>>>>>> REPLACE\n"
TRIM_TEST = "tests/test_x.py\n<<<<<<< SEARCH\nimport unittest\n=======\n>>>>>>> REPLACE\n"
NUMSTAT = [("big.py", 305, 0)]


class LocalTooSlowError(RuntimeError): pass


def _raises(exc):
    def generate(prompt):
        raise exc
    return generate


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_x.py").write_text("import unittest\n")
    (tmp_path / "big.py").write_text("x = 1\n")
    for args in (["init", "-q"], ["add", "-A"],
                 ["-c", "user.email=t@e.com", "-c", "user.name=T", "commit", "-q", "-m", "base"]):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "big.py").write_text(BODY)
    return tmp_path


def lines(root):
    return len((root / "big.py").read_text().splitlines())


def tree(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file() and ".git" not in p.parts}


def test_a_trim_under_threshold_saved(repo):
    result = near_miss_salvage(str(repo), NUMSTAT, 300, lambda prompt: TRIM,
                               lambda: True, lambda: lines(repo))
    assert set(result) == {"before", "after", "tests_ok", "outcome", "attempts", "latency_s"}
    assert result["outcome"] == "saved" and result["tests_ok"] is True
    assert result["before"] == 305 and result["after"] < 300 and result["attempts"] == 1
    assert result["latency_s"] >= 0 and lines(repo) == 295 and '"""' not in (repo / "big.py").read_text()


def test_b_red_tests_restored_identical(repo):
    before = tree(repo)
    result = near_miss_salvage(str(repo), NUMSTAT, 300, lambda prompt: TRIM,
                               lambda: False, lambda: lines(repo))
    assert (result["outcome"], result["tests_ok"]) == ("restored", False) and tree(repo) == before


def test_c_test_file_edit_restored_even_when_green(repo):
    before = tree(repo)
    result = near_miss_salvage(str(repo), NUMSTAT, 300, lambda prompt: TRIM_TEST,
                               lambda: True, lambda: 305)
    assert (result["outcome"], result["tests_ok"]) == ("restored", True) and tree(repo) == before


def test_d_generate_raises_restored_identical(repo):
    before = tree(repo)
    result = near_miss_salvage(str(repo), NUMSTAT, 300, _raises(RuntimeError("boom")),
                               lambda: True, lambda: 295)
    assert (result["outcome"], result["attempts"]) == ("restored", 1) and tree(repo) == before


def test_e_too_slow_skipped_no_apply(repo, monkeypatch):
    applied = []
    monkeypatch.setattr(dt, "apply_trim", lambda *a, **k: applied.append(a))
    before = tree(repo)
    result = near_miss_salvage(str(repo), NUMSTAT, 300,
                               _raises(LocalTooSlowError("local_too_slow: budget allows 10 tokens")),
                               lambda: True, lambda: 295)
    assert (result["outcome"], result["attempts"]) == ("skipped", 1) and not applied and tree(repo) == before


def test_restore_deletes_files_absent_before(repo):
    def run_tests():
        (repo / "new.py").write_text("new\n")
        return False

    result = near_miss_salvage(str(repo), NUMSTAT + [("new.py", 10, 0)], 300,
                               lambda prompt: TRIM, run_tests, lambda: 295)
    assert result["outcome"] == "restored"
    assert not (repo / "new.py").exists() and (repo / "big.py").read_text() == BODY
