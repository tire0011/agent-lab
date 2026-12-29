"""Tests for modules/local_function_probe.py (#1343): fake client, temporary repo and db."""
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import pytest

from modules import local_function_probe as probe

CALC = ("def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n\n\n"
        "def unused(a):\n    return a\n")
TEST = ("from calc import add, sub\n\n\ndef test_add():\n    assert add(2, 3) == 5\n\n\n"
        "def test_sub():\n    assert sub(5, 3) == 2\n")
ADD = "def add(a, b):\n    return a + b\n"
SUB = "def sub(a, b):\n    return a - b\n"
WRONG_SUB = "def sub(a, b):\n    return a + b\n"


def _git(repo, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                          cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "calc.py").write_text(CALC, encoding="utf-8")
    (tmp_path / "test_calc.py").write_text(TEST, encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path, _git(tmp_path, "rev-parse", "HEAD"), str(tmp_path / "probe.db")


def _case(commit, function):
    return {"module": "calc.py", "function": function, "commit": commit, "tests": ["test_calc.py"]}

class FakeClient:
    def __init__(self, *answers, delay=0.0):
        self.answers, self.calls, self.delay = list(answers), [], delay

    def complete(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        time.sleep(self.delay)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


class TimeoutException(Exception):
    """Timeout-specific class name, like httpx.TimeoutException."""


class ReasonedError(Exception):
    """Carries a ``reason`` attribute, like LlamaCppClientError."""

    reason = "generation_too_slow"


def _rows(db):
    with sqlite3.connect(db) as conn:
        return conn.execute('SELECT function, outcome, prompt_tokens, answer_tokens, repair_round'
                            ' FROM local_function_fills').fetchall()


def _worktrees():
    return set(Path(tempfile.gettempdir()).glob(probe.WORKTREE_PREFIX + "*"))


def test_correct_answer_then_repair_round_then_next_case_then_none(repo):
    root, commit, db = repo
    cases = [_case(commit, "add"), _case(commit, "sub")]
    first = FakeClient(ADD)
    assert probe.run_next_case(db, str(root), cases, first) == "pass"
    call = first.calls[0]
    assert call["temperature"] == 0.0 and call["max_tokens"] == 400 and call["seed"] == probe.SEED
    (row,) = _rows(db)
    assert row[0] == "add" and row[1] == "pass" and row[2] > 0 and row[3] > 0 and row[4] == 0
    second = FakeClient(WRONG_SUB, SUB)
    assert probe.run_next_case(db, str(root), cases, second) == "pass"
    assert len(second.calls) == 2 and "Previous answer" in second.calls[1]["prompt"]
    assert "def sub(a, b):" in second.calls[0]["prompt"] and "def add(a, b):" not in second.calls[0]["prompt"]
    rows = _rows(db)
    assert rows[1][0] == "sub" and rows[1][1] == "pass" and rows[1][4] == 1
    assert probe.run_next_case(db, str(root), cases, FakeClient(ADD)) is None
    assert sorted(r[0] for r in rows) == ["add", "sub"]


def test_test_passing_with_the_blanked_function_is_invalid_without_model_calls(repo):
    root, commit, db = repo
    client = FakeClient(ADD)
    outcome = probe.run_next_case(db, str(root), [_case(commit, "unused")], client)
    assert outcome == "invalid_case" and client.calls == []
    (row,) = _rows(db)
    assert row[1] == "invalid_case" and row[2] == 0 and row[3] == 0 and row[4] == 0


@pytest.mark.parametrize("signal", [TimeoutError("slow"), TimeoutException("slow"),
                                    ReasonedError(), {"error": "timeout"}],
                         ids=["builtin", "timeout-class", "reason-attribute", "returned-mapping"])
def test_client_timeout_is_too_slow_and_the_worktree_is_gone(repo, signal):
    root, commit, db = repo
    client = FakeClient(signal)
    before = _worktrees()
    assert probe.run_next_case(db, str(root), [_case(commit, "add")], client) == "too_slow"
    (row,) = _rows(db)
    assert len(client.calls) == 1 and row[1] == "too_slow" and row[4] == 0
    assert _worktrees() == before and len(_git(root, "worktree", "list").splitlines()) == 1


@pytest.mark.parametrize("answers", [[RuntimeError("boom")], [WRONG_SUB, RuntimeError("boom")],
                                     [KeyboardInterrupt()]],
                         ids=["first-call", "repair-round", "crash"])
def test_failure_cleans_up_stores_nothing_and_leaves_the_case_retryable(repo, answers):
    root, commit, db = repo
    case = _case(commit, "sub")
    before = _worktrees()
    with pytest.raises(type(answers[-1])):
        probe.run_next_case(db, str(root), [case], FakeClient(*answers))
    assert _rows(db) == [] and _worktrees() == before
    assert probe.run_next_case(db, str(root), [case], FakeClient(SUB)) == "pass"


def test_concurrent_runners_record_each_case_exactly_once(repo):
    root, commit, db = repo
    cases = [_case(commit, "add")]
    barrier = threading.Barrier(2)
    outcomes, clients = [], [FakeClient(ADD, delay=1.0) for _ in range(2)]

    def worker(client):
        barrier.wait()
        outcomes.append(probe.run_next_case(db, str(root), cases, client))

    threads = [threading.Thread(target=worker, args=(c,)) for c in clients]
    for t in threads: t.start()
    for t in threads: t.join()
    assert sorted(map(str, outcomes)) == ["None", "pass"]
    assert sum(len(c.calls) for c in clients) == 1
    assert len(_rows(db)) == 1
