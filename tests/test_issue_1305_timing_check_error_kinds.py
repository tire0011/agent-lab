"""#1305: a fail-closed timing check carries a diagnosable reason code.

Every path that used to end in the bare string ``error`` now keeps the
``error`` prefix and adds a short code: ``no_failed_ids``, ``pytest_exit``
(with the rc and, for rc 2/4/5, a redacted output tail), ``canary_missing``,
``exception`` and ``observer``. Host-fault kinds (pytest_exit rc 2/4/5,
exception) block the gate preflight's paid start on the same main SHA, the
treatment a fails_without_drift verdict gets via its drift-0 run.
"""

from __future__ import annotations

import sqlite3
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from modules.gate_preflight import preflight
from modules.timing_check import _probe_status, error_kind, run_timing_check


class FakeProcess:
    """A pytest child that exits with *returncode* and prints *output*."""

    pid = 123

    def __init__(self, returncode: int, output: str = "") -> None:
        self.returncode = returncode
        self.output = output

    def communicate(self):
        return (self.output, None)

    def poll(self):
        return self.returncode


def _run_with_process(tmp_path: Path, process: FakeProcess, **kwargs) -> str:
    with patch("modules.timing_check.subprocess.Popen", return_value=process):
        return run_timing_check(tmp_path, ["tests/test_x.py::test_y"], **kwargs)


def test_rc1_without_failed_ids_carries_no_failed_ids(tmp_path: Path):
    result = _run_with_process(tmp_path, FakeProcess(1, "some output\nno summary\n"))
    assert result.startswith("error")
    assert error_kind(result) == ("no_failed_ids", 1)
    assert _probe_status(result, "tests/test_x.py::test_y") == "ERROR"


def test_rc2_carries_pytest_exit_and_a_redacted_output_tail(tmp_path: Path):
    output = "\n".join([
        "header line",
        "fill 1", "fill 2", "fill 3", "fill 4",
        "ERROR collecting tests/test_x.py",
        "api_key=supersecretvalue123",
    ])
    result = _run_with_process(tmp_path, FakeProcess(2, output))
    assert result.startswith("error: pytest_exit rc=2")
    assert error_kind(result) == ("pytest_exit", 2)
    # The last 5 non-empty lines, not the header; the credential is masked.
    assert "header line" not in result
    assert "ERROR collecting tests/test_x.py" in result
    assert "supersecretvalue123" not in result
    assert "****" in result
    assert _probe_status(result, "tests/test_x.py::test_y") == "ERROR"


def test_signal_kill_carries_pytest_exit_with_negative_rc(tmp_path: Path):
    result = _run_with_process(tmp_path, FakeProcess(-9, "killed\n"))
    assert result == "error: pytest_exit rc=-9"
    assert error_kind(result) == ("pytest_exit", -9)
    assert _probe_status(result, "tests/test_x.py::test_y") == "ERROR"


def test_missing_canary_report_carries_canary_missing(tmp_path: Path):
    result = _run_with_process(tmp_path, FakeProcess(0, ""), require_active_drift=True)
    assert result == "error: canary_missing"
    assert error_kind(result) == ("canary_missing", None)
    assert _probe_status(result, "tests/test_x.py::test_y") == "ERROR"


def test_spawn_exception_carries_exception_with_type(tmp_path: Path):
    with patch("modules.timing_check.subprocess.Popen", side_effect=OSError("spawn failed")):
        result = run_timing_check(tmp_path, ["tests/test_x.py::test_y"])
    assert result.startswith("error: exception OSError:")
    assert "spawn failed" in result
    assert error_kind(result) == ("exception", None)
    assert _probe_status(result, "tests/test_x.py::test_y") == "ERROR"


def test_failing_observer_callback_carries_observer(tmp_path: Path):
    def callback(process) -> None:
        if process is None:
            raise RuntimeError("observer gone")

    result = _run_with_process(tmp_path, FakeProcess(0, ""), on_process=callback)
    assert result == "error: observer"
    assert error_kind(result) == ("observer", None)
    assert _probe_status(result, "tests/test_x.py::test_y") == "ERROR"


def test_error_kind_ignores_verdicts_and_unknown_strings():
    assert error_kind("ok") is None
    assert error_kind("timing_sensitive: tests/test_x.py::test_y") is None
    assert error_kind("error") is None
    assert error_kind("error: these tests fail on this host without drift too") is None


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "tests").mkdir()
    (repo / "tests" / "test_x.py").write_text("def test_x():\n    pass\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "main"], cwd=repo, check=True, capture_output=True)
    return repo


@pytest.mark.parametrize("fault", [
    "error: pytest_exit rc=2 output: ERROR collecting tests/test_x.py",
    "error: pytest_exit rc=4",
    "error: pytest_exit rc=5",
    "error: exception OSError: spawn failed",
])
def test_host_fault_kinds_block_the_preflight_paid_start(tmp_path: Path, fault: str):
    repo = _repo(tmp_path)
    with patch("modules.timing_check.run_timing_check", return_value=fault):
        assert preflight("tests/test_x.py", repo).status == "blocked"


@pytest.mark.parametrize("no_verdict", [
    "error: no_failed_ids rc=1",
    "error: pytest_exit rc=1",
    "error: pytest_exit rc=-9",
    "error: canary_missing",
    "error: observer",
    "error",
])
def test_other_no_verdict_results_still_fail_open(tmp_path: Path, no_verdict: str):
    repo = _repo(tmp_path)
    with patch("modules.timing_check.run_timing_check", return_value=no_verdict):
        assert preflight("tests/test_x.py", repo).status == "skipped"


def test_reverify_still_selects_a_reason_coded_error(tmp_path: Path):
    from modules.experiment_service.reverify import parked_candidates
    from modules.run_store import init_db

    conn = init_db(str(tmp_path / "db.sqlite"))
    conn.row_factory = sqlite3.Row
    conn.execute(
        "INSERT INTO experiments (id, goal, status, created_at, error) "
        "VALUES ('exp', 'GitHub Issue #1305', 'needs_review', '2026-01-01T00:00:00+00:00', ?)",
        ("timing check failed closed: error: pytest_exit rc=2",),
    )
    conn.commit()
    service = SimpleNamespace(_conn=conn, _lock=threading.Lock(), repo_root=str(tmp_path))
    assert parked_candidates(service, "mainsha") == ["exp"]
