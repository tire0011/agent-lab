"""#1253: pure near_miss_salvage() in modules/diff_trim.py (fakes only, no real Git)."""
import shutil

import pytest

import modules.diff_trim as dt
from modules.diff_trim import near_miss_salvage

DOC = '"""\n' + "".join(f"doc line {i}\n" for i in range(8)) + '"""\n'  # 10 lines
BODY = DOC + "".join(f"x{i} = {i}\n" for i in range(295))  # 305 lines
TRIM = f"big.py\n<<<<<<< SEARCH\n{DOC}=======\n>>>>>>> REPLACE\n"
TRIM_TEST = "tests/test_x.py\n<<<<<<< SEARCH\nimport unittest\n=======\n>>>>>>> REPLACE\n"
TRIM_OTHER = "other.py\n<<<<<<< SEARCH\nother = 1\n=======\nother = 2\n>>>>>>> REPLACE\n"
NUMSTAT = [("big.py", 305, 0)]
NUMSTAT_SUB = NUMSTAT + [("sub/code.py", 10, 0)]

class LocalTooSlowError(RuntimeError): pass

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
    (root / "other.py").write_text("other = 1\n")
    return root

def _raises(exc):
    def generate(prompt): raise exc
    return generate

def tree(root):
    return {str(p.relative_to(root)): p.read_bytes()
            for p in root.rglob("*") if p.is_file() and not p.is_symlink()}

def test_a_trim_under_threshold_saved(repo):
    result = near_miss_salvage(str(repo), NUMSTAT, 300, lambda p: TRIM, lambda: True,
                               lambda: len((repo / "big.py").read_text().splitlines()))
    assert set(result) == {"before", "after", "tests_ok", "outcome", "attempts", "latency_s"}
    assert (result["outcome"], result["tests_ok"], result["attempts"]) == ("saved", True, 1)
    assert (result["before"], result["after"]) == (305, 295) and result["latency_s"] >= 0

@pytest.mark.parametrize("generate,run_tests,tests_ok", [
    (lambda p: TRIM, lambda: False, False),    # (b) red tests
    (lambda p: TRIM_TEST, lambda: True, True),  # (c) test-file edit, green tests
    (_raises(RuntimeError("boom")), lambda: True, False),  # (d) generate raises
], ids=["b_red_tests", "c_test_file_edit", "d_generate_raises"])
def test_bcd_restored_identical(repo, generate, run_tests, tests_ok):
    before = tree(repo)
    result = near_miss_salvage(str(repo), NUMSTAT, 300, generate, run_tests, lambda: 295)
    assert result["outcome"] == "restored" and tree(repo) == before
    assert result["after"] == result["before"]  # lines_after matches the restored tree
    assert result["tests_ok"] is tests_ok

def test_e_too_slow_skipped_no_apply(repo, monkeypatch):
    applied = []
    monkeypatch.setattr(dt, "apply_trim", lambda *a, **k: applied.append(a))
    result = near_miss_salvage(str(repo), NUMSTAT, 300,
                               _raises(LocalTooSlowError("local_too_slow: budget 10 tokens")),
                               lambda: True, lambda: 295)
    assert (result["outcome"], result["attempts"]) == ("skipped", 1) and not applied

def test_f_out_of_list_edit_refused_before_apply(repo):
    seen = []
    def run_tests():
        seen.append((repo / "other.py").read_text())
        return False
    result = near_miss_salvage(str(repo), NUMSTAT, 300, lambda p: TRIM_OTHER, run_tests,
                               lambda: 100, attempts=1)
    assert result["outcome"] == "restored" and seen == ["other = 1\n"]  # refused before any write

def test_g_unsafe_listed_paths_rejected_before_generate(repo, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("secret\n")
    (repo / "link.py").symlink_to(outside)
    (repo / "alias.py").symlink_to(repo / "big.py")
    (repo / "hard.py").hardlink_to(outside)
    called = []
    for rel in ("link.py", "alias.py", "hard.py", "../outside.py"):
        with pytest.raises(ValueError):
            near_miss_salvage(str(repo), [(rel, 5, 0)], 300,
                              lambda p: called.append(p) or TRIM, lambda: True, lambda: 1)
    assert not called and outside.read_text() == "secret\n"

@pytest.mark.parametrize("swap", ["symlink", "hardlink"])
def test_h_restore_never_writes_through_links(repo, swap):
    outside = repo.parent / "outside.py"
    outside.write_text("secret\n")
    def run_tests():
        (repo / "big.py").unlink()
        (repo / "big.py").symlink_to(outside) if swap == "symlink" else (repo / "big.py").hardlink_to(outside)
        return False
    result = near_miss_salvage(str(repo), NUMSTAT, 300, lambda p: TRIM, run_tests, lambda: 295)
    big = repo / "big.py"
    assert result["outcome"] == "restored" and not big.is_symlink() and big.stat().st_nlink == 1
    assert big.read_text() == BODY and outside.read_text() == "secret\n"

def test_jk_restore_robustness(repo):
    (repo / "sub").mkdir()
    (repo / "sub/code.py").write_text("code\n")
    def run_tests():
        shutil.rmtree(repo / "sub")
        return False
    result = near_miss_salvage(str(repo), NUMSTAT_SUB, 300, lambda p: TRIM, run_tests, lambda: 295)
    assert result["outcome"] == "restored" and (repo / "sub/code.py").read_text() == "code\n"
    outside = repo.parent / "outside"
    outside.mkdir()
    calls = []
    def run_tests2():
        shutil.rmtree(repo / "sub")
        (repo / "sub").symlink_to(outside)
        return False
    with pytest.raises(RuntimeError, match="rollback incomplete"):
        near_miss_salvage(str(repo), NUMSTAT_SUB, 300,
                          lambda p: calls.append(p) or TRIM, run_tests2, lambda: 295)
    assert len(calls) == 1  # no retry after a failed restore
    # #1257: restores are all-or-nothing, so the failed run leaves the tree as
    # it found it (big.py still trimmed) instead of half-restored.
    assert (repo / "big.py").read_text() == BODY.split('"""\n', 2)[2]
    assert not (outside / "code.py").exists()  # nothing written through the symlink

@pytest.mark.parametrize("step", ["generate", "run_tests"])
def test_l_interrupt_restores_then_reraises(repo, step):
    def boom(*a):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        near_miss_salvage(str(repo), NUMSTAT, 300, boom if step == "generate" else lambda p: TRIM,
                          boom if step == "run_tests" else lambda: True, lambda: 295)
    assert (repo / "big.py").read_text() == BODY

@pytest.mark.parametrize("exc", [KeyboardInterrupt(), RuntimeError("boom")], ids=["interrupt", "error"])
@pytest.mark.parametrize("step", ["generate", "run_tests"])
def test_restore_failure_never_masks_original(repo, exc, step):
    (repo / "sub").mkdir()
    (repo / "sub/code.py").write_text("code\n")
    outside = repo.parent / "outside"
    outside.mkdir()
    def generate(prompt):
        if step == "generate":
            shutil.rmtree(repo / "sub")
            (repo / "sub").symlink_to(outside)
            raise exc
        return TRIM
    def run_tests():
        shutil.rmtree(repo / "sub")
        (repo / "sub").symlink_to(outside)
        raise exc
    with pytest.raises(type(exc)) as info:
        near_miss_salvage(str(repo), NUMSTAT_SUB, 300, generate,
                          run_tests if step == "run_tests" else lambda: True, lambda: 295)
    assert info.value is exc and "rollback incomplete" in str(info.value.__cause__)  # original propagates unmasked

@pytest.mark.parametrize("fail", ["generate", "measure"])
def test_after_matches_restored_tree(repo, fail):
    calls = []
    def generate(prompt):
        calls.append(1)
        if fail == "generate" and len(calls) > 1: raise RuntimeError("boom")
        return TRIM
    def measure():
        if fail == "measure" and len(calls) > 1: raise RuntimeError("boom")
        return 295
    result = near_miss_salvage(str(repo), NUMSTAT, 300, generate, lambda: False, measure)
    assert result["outcome"] == "restored" and result["after"] == result["before"] == 305

def test_m_crash_mid_step_restores(repo):
    def run_tests():
        (repo / "big.py").write_text("junk\n")
        raise RuntimeError("crash")
    result = near_miss_salvage(str(repo), NUMSTAT, 300, lambda p: TRIM, run_tests, lambda: 295)
    assert result["outcome"] == "restored" and (repo / "big.py").read_text() == BODY

def test_o_retry_only_after_full_restore(repo):
    seen = []
    def generate(prompt):
        seen.append((repo / "big.py").read_text())
        return TRIM
    result = near_miss_salvage(str(repo), NUMSTAT, 300, generate, lambda: len(seen) == 2, lambda: 295)
    assert (result["outcome"], result["attempts"]) == ("saved", 2) and seen == [BODY, BODY]
    before = tree(repo)
    for _ in range(2):  # rerunning the whole salvage leaves the tree identical
        result = near_miss_salvage(str(repo), NUMSTAT, 300, lambda p: TRIM, lambda: False, lambda: 295)
        assert result["outcome"] == "restored" and tree(repo) == before

def test_p_absent_listed_file_deleted(repo):
    def run_tests():
        (repo / "new.py").write_text("new\n")
        return False
    result = near_miss_salvage(str(repo), NUMSTAT + [("new.py", 10, 0)], 300,
                               lambda p: TRIM, run_tests, lambda: 295)
    assert result["outcome"] == "restored" and not (repo / "new.py").exists()
    assert (repo / "big.py").read_text() == BODY
