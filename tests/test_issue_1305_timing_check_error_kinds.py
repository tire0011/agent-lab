"""#1305: a fail-closed timing check carries a diagnosable reason code.

Every path that used to end in the bare string ``error`` now keeps the
``error`` prefix and adds a short code: ``no_failed_ids``, ``pytest_exit``
(with the rc and, for rc 2/4/5, a redacted output tail), ``canary_missing``,
``exception`` and ``observer``. Host-fault kinds (pytest_exit rc 2/4/5,
exception) block the gate preflight's paid start on the same main SHA, the
treatment a fails_without_drift verdict gets via its drift-0 run.

Review follow-up: the failed run itself is marked as a host blocker in the
initiative's retry selection - it is not counted as an attempt and the issue
gets no paid retry until main moves - and a preflight block carries its
reason into the activity log instead of discarding it.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import threading
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from modules.gate_preflight import PreflightResult, preflight
from modules.nexus_initiative import _is_host_blocker, _timing_host_fault_kind
from modules.timing_check import _probe_status, error_kind, run_timing_check
from tests.test_nexus_initiative import InitiativeFixture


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


# --- Review follow-up: the host-blocker marking in the retry selection -------

HOST_FAULT = ("timing check failed closed: error: pytest_exit rc=2"
              " output: ERROR collecting tests/test_x.py")


def test_host_fault_classification():
    for error in (HOST_FAULT,
                  "timing check failed closed: error: pytest_exit rc=4",
                  "timing check failed closed: error: pytest_exit rc=5",
                  "timing check failed closed: error: exception OSError: spawn failed"):
        assert _timing_host_fault_kind(error) is not None, error
        assert _is_host_blocker("needs_review", error), error
    for error in ("timing check failed closed: error: no_failed_ids rc=1",
                  "timing check failed closed: error: pytest_exit rc=1",
                  "timing check failed closed: error: pytest_exit rc=-9",
                  "timing check failed closed: error: canary_missing",
                  "timing check failed closed: error: observer",
                  "timing check failed closed: error",
                  "timing check failed closed: error: these tests fail on this host without drift too",
                  "timing check failed closed: timing_sensitive: tests/test_x.py::test_y",
                  ""):
        assert _timing_host_fault_kind(error) is None, error
        assert not _is_host_blocker("needs_review", error), error
    # The git host blocker keeps working unchanged.
    assert _is_host_blocker("failed", "host blocker: git fetch still fails")


def _add_row(fx: InitiativeFixture, exp_id: str, status: str, error: str, *,
             issue: int = 1305, ended: str = "2026-01-01T00:00:00+00:00") -> None:
    conn = sqlite3.connect(fx.db_path)
    conn.execute(
        "INSERT INTO experiments (id, goal, status, error, ended_at, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (exp_id, f"Goal for {exp_id}", status, error, ended, ended))
    conn.execute(
        "INSERT INTO github_experiment_links (experiment_id, issue_number) VALUES (?, ?)",
        (exp_id, issue))
    conn.commit()
    conn.close()


def _attempts(fx: InitiativeFixture, **kwargs):
    svc = fx.service(**kwargs)
    try:
        return svc._issue_attempts()
    finally:
        svc.close()


def test_host_fault_run_parks_the_issue_without_counting_an_attempt():
    fx = InitiativeFixture()
    _add_row(fx, "e1", "needs_review", HOST_FAULT)
    blocked, exhausted = _attempts(fx)
    assert 1305 in blocked
    assert exhausted[1305]["timing_host_fault"] is True
    assert exhausted[1305]["experiment_ids"] == ["e1"]
    assert "pytest_exit rc=2" in exhausted[1305]["last_reason"]
    # Read-only and idempotent: asking again changes nothing.
    assert _attempts(fx) == (blocked, exhausted)


def test_host_fault_park_lifts_only_once_main_moves():
    fx = InitiativeFixture()
    _add_row(fx, "e1", "needs_review", HOST_FAULT)
    blocked, exhausted = _attempts(
        fx, main_commit_date=lambda: "2026-01-02T00:00:00+00:00")
    assert 1305 not in blocked and 1305 not in exhausted


def test_host_fault_park_holds_while_main_has_not_moved():
    def broken() -> str:
        raise OSError("git gone")

    for probe in (lambda: "2025-12-31T00:00:00+00:00", lambda: "not-a-date", None, broken):
        fx = InitiativeFixture()
        _add_row(fx, "e1", "needs_review", HOST_FAULT)
        blocked, exhausted = _attempts(fx, main_commit_date=probe)
        assert 1305 in blocked, probe
        assert exhausted[1305]["timing_host_fault"] is True, probe
    # An unreadable end time keeps the block even when main moved past it.
    fx = InitiativeFixture()
    _add_row(fx, "e1", "needs_review", HOST_FAULT, ended="garbage")
    blocked, _ = _attempts(fx, main_commit_date=lambda: "2026-01-02T00:00:00+00:00")
    assert 1305 in blocked


def test_repeated_host_faults_park_once_without_counting_attempts():
    fx = InitiativeFixture()
    _add_row(fx, "e1", "needs_review", HOST_FAULT)
    _add_row(fx, "e2", "needs_review", HOST_FAULT.replace("rc=2", "rc=5"))
    _, exhausted = _attempts(fx)
    # Two host faults would exhaust the issue if they counted as attempts.
    assert exhausted[1305]["timing_host_fault"] is True
    assert exhausted[1305]["experiment_ids"] == ["e1", "e2"]


def test_non_host_fault_kinds_still_count_as_ordinary_attempts():
    for error in ("timing check failed closed: error: no_failed_ids rc=1",
                  "timing check failed closed: error: observer",
                  "timing check failed closed: error: pytest_exit rc=-9",
                  "timing check failed closed: error"):
        fx = InitiativeFixture()
        _add_row(fx, "e1", "needs_review", error)
        blocked, exhausted = _attempts(fx)
        assert 1305 not in blocked and 1305 not in exhausted, error
        # A second identical run exhausts the issue the ordinary way.
        _add_row(fx, "e2", "needs_review", error)
        blocked, exhausted = _attempts(fx)
        assert 1305 in blocked, error
        assert "timing_host_fault" not in exhausted[1305], error


def test_host_fault_park_next_to_ordinary_failures():
    fx = InitiativeFixture()
    _add_row(fx, "e1", "needs_review", HOST_FAULT)
    _add_row(fx, "e2", "failed", "tests failed: assertion error")
    _, exhausted = _attempts(fx)
    assert exhausted[1305]["timing_host_fault"] is True
    assert exhausted[1305]["experiment_ids"] == ["e1"]
    # Two ordinary failures exhaust the issue the ordinary way; that wins.
    fx = InitiativeFixture()
    _add_row(fx, "e1", "needs_review", HOST_FAULT)
    _add_row(fx, "e2", "failed", "tests failed: assertion error")
    _add_row(fx, "e3", "failed", "tests failed: assertion error")
    blocked, exhausted = _attempts(fx)
    assert 1305 in blocked
    assert "timing_host_fault" not in exhausted[1305]


# --- Review follow-up: a preflight block keeps its reason --------------------


def test_preflight_block_carries_the_host_fault_reason(tmp_path: Path):
    repo = _repo(tmp_path)
    fault = "error: pytest_exit rc=2 output: ERROR collecting tests/test_x.py"
    with patch("modules.timing_check.run_timing_check", return_value=fault):
        result = preflight("tests/test_x.py", repo)
    assert result.status == "blocked"
    assert result.error == fault


def test_preflight_blocked_log_record_carries_the_reason(tmp_path: Path):
    from tests.test_issue_745_gate_preflight import _initiative

    service, launcher, patches = _initiative(tmp_path)
    faults = ("error: pytest_exit rc=2 output: ERROR collecting tests/test_x.py",
              "error: pytest_exit rc=5")
    try:
        with ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            for fault in faults:
                with patch("modules.gate_preflight.preflight",
                           return_value=PreflightResult("blocked", error=fault)):
                    assert service.tick().decision == "preflight_blocked"
                launcher.handle_issue.assert_not_called()
        details = [json.loads(row["detail"]) for row in service.history()
                   if row["decision"] == "preflight_blocked"]
        # Each block keeps its own reason and distinct faults never share one
        # signature, so the saved retries stay countable from the activity log.
        assert {d["error"] for d in details} == set(faults)
        assert len({d["signature"] for d in details}) == len(faults)
        assert all(d["ids"] == [] for d in details)
    finally:
        service.close()


def test_host_fault_uses_main_sha_even_with_clock_skew_or_missing_end():
    fx = InitiativeFixture()
    _add_row(fx, "old", "needs_review", HOST_FAULT + "\nmain_sha=old")
    _add_row(fx, "same", "needs_review", HOST_FAULT + "\nmain_sha=same")
    with sqlite3.connect(fx.db_path) as db:
        db.execute("UPDATE experiments SET ended_at=NULL")
    for sha, expected in [(None, ["old", "same"]), ("same", ["same"]),
                          ("same", ["same"]), ("new", [])]:
        with patch("modules.gate_preflight.main_sha", return_value=sha):
            blocked, records = _attempts(fx, main_commit_date=lambda: "2027-01-01T00:00:00Z")
        assert (1305 in blocked) == bool(expected)
        if expected:
            assert records[1305]["experiment_ids"] == expected
            assert records[1305]["main_sha"] == sha


@pytest.mark.parametrize("failure,kind", [
    ("error: pytest_exit rc=4 output: invalid option", "pytest_exit"),
    (OSError("api_key=supersecretvalue123"), "exception"),
    (KeyboardInterrupt(), None),
])
def test_control_failure_reaches_verification_log_and_retry_selection(failure, kind):
    from unittest.mock import Mock
    from modules.experiment_service.service_parts import verification as v

    service, log = Mock(), Mock()
    service._gate_self_repair_switch_off.return_value = None
    service.get_experiment.return_value.base_commit_sha = None
    with patch("modules.gate_preflight.main_sha", return_value="same"), \
            patch.object(v, "timing_check_enabled", return_value=True), \
            patch("modules.timing_check.affected_tests", return_value=["tests/test_x.py"]), \
            patch("modules.timing_check.run_timing_check", side_effect=[
                "timing_sensitive: tests/test_x.py::test_y", failure]):
        status, error = v.VerificationMixin._run_timing_check(service, "exp", ".", "", log)
    assert status == "needs_review"
    assert log.warning.call_args.args[1:] == ("timing_check_failed_closed", error)
    assert log.warning.call_args.kwargs.get("error_kind") == kind
    assert "supersecretvalue123" not in error
    assert _is_host_blocker(status, error) == (kind is not None)
    assert error.endswith("\nmain_sha=same") == (kind is not None)
