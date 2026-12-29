"""Tests for modules/local_function_probe.py (#1343): fake client, temporary repo and db."""

import sqlite3
import subprocess
import tempfile
from pathlib import Path

import pytest

from modules import local_function_probe as probe

CALC = ("def add(a, b):\n    return a + b\n\n\n"
        "def sub(a, b):\n    return a - b\n\n\n"
        "def unused(a):\n    return a\n")
TEST = ("from calc import add, sub\n\n\n"
        "def test_add():\n    assert add(2, 3) == 5\n\n\n"
        "def test_sub():\n    assert sub(5, 3) == 2\n")
ADD = "def add(a, b):\n    return a + b\n"
SUB = "def sub(a, b):\n    return a - b\n"


def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "calc.py").write_text(CALC, encoding="utf-8")
    (tmp_path / "test_calc.py").write_text(TEST, encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path, _git(tmp_path, "rev-parse", "HEAD")


def _case(commit, function):
    return {"module": "calc.py", "function": function, "commit": commit, "tests": ["test_calc.py"]}


class FakeClient:
    """Stands in for the local model; an answer that is an exception is raised."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def complete(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


def _rows(db_path):
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            'SELECT module, function, outcome, prompt_tokens, answer_tokens, seconds,'
            ' repair_round FROM local_function_fills').fetchall()


def test_correct_answer_passes(repo, tmp_path):
    root, commit = repo
    db = str(tmp_path / "probe.db")
    client = FakeClient(ADD)
    assert probe.run_next_case(db, str(root), [_case(commit, "add")], client) == "pass"
    call = client.calls[0]
    assert call["temperature"] == 0.0 and call["max_tokens"] == 400 and call["seed"] == probe.SEED
    (row,) = _rows(db)
    assert row[:3] == ("calc.py", "add", "pass") and row[3] > 0 and row[4] > 0 and row[6] == 0


def test_wrong_answer_then_correct_uses_the_repair_round(repo, tmp_path):
    root, commit = repo
    db = str(tmp_path / "probe.db")
    client = FakeClient("def add(a, b):\n    return a - b\n", ADD)
    assert probe.run_next_case(db, str(root), [_case(commit, "add")], client) == "pass"
    assert len(client.calls) == 2 and "Previous answer" in client.calls[1]["prompt"]
    (row,) = _rows(db)
    assert row[2] == "pass" and row[6] == 1


def test_second_call_takes_the_next_case_and_finished_cases_return_none(repo, tmp_path):
    root, commit = repo
    db = str(tmp_path / "probe.db")
    cases = [_case(commit, "add"), _case(commit, "sub")]
    first = FakeClient(ADD)
    assert probe.run_next_case(db, str(root), cases, first) == "pass"
    second = FakeClient(SUB)
    assert probe.run_next_case(db, str(root), cases, second) == "pass"
    (prompt,) = [call["prompt"] for call in second.calls]
    assert "def sub(a, b):" in prompt and "def add(a, b):" not in prompt
    assert probe.run_next_case(db, str(root), cases, FakeClient(ADD)) is None
    assert sorted(row[1] for row in _rows(db)) == ["add", "sub"]


def test_test_passing_with_the_blanked_function_is_invalid_without_model_calls(repo, tmp_path):
    root, commit = repo
    db = str(tmp_path / "probe.db")
    client = FakeClient(ADD)
    outcome = probe.run_next_case(db, str(root), [_case(commit, "unused")], client)
    assert outcome == "invalid_case" and client.calls == []
    (row,) = _rows(db)
    assert row[2] == "invalid_case" and row[3] == 0 and row[4] == 0 and row[6] == 0


def test_client_timeout_is_too_slow_and_the_worktree_is_gone(repo, tmp_path):
    root, commit = repo
    db = str(tmp_path / "probe.db")
    client = FakeClient(TimeoutError("slow"))
    before = set(Path(tempfile.gettempdir()).glob(probe.WORKTREE_PREFIX + "*"))
    assert probe.run_next_case(db, str(root), [_case(commit, "add")], client) == "too_slow"
    (row,) = _rows(db)
    assert len(client.calls) == 1 and row[2] == "too_slow" and row[6] == 0
    after = set(Path(tempfile.gettempdir()).glob(probe.WORKTREE_PREFIX + "*"))
    assert after == before and len(_git(root, "worktree", "list").splitlines()) == 1
