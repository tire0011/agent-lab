"""#1305: a fail-closed timing check names its reason; host faults get no paid retry."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import threading
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from modules.gate_preflight import PreflightResult, preflight
from modules.nexus_initiative import _is_host_blocker
from modules.timing_check import _probe_status, error_kind, run_timing_check
from tests.test_nexus_initiative import InitiativeFixture

TEST = "tests/test_x.py::test_y"
CLOSED = "timing check failed closed: "
FAULT = CLOSED + "error: pytest_exit rc=2 output: ERROR collecting tests/test_x.py"


def _observer(process) -> None:
    if process is None:
        raise RuntimeError("observer gone")


@pytest.mark.parametrize("rc,output,options,expected", [
    (1, "no summary\n", {}, "error: no_failed_ids rc=1"),
    (2, "header\n\n1\n2\n3\nERROR collecting x\n\napi_key=supersecret123\n", {},
     "error: pytest_exit rc=2 output: 1 | 2 | 3 | ERROR collecting x | api_key="),
    (-9, "killed\n", {}, "error: pytest_exit rc=-9"),
    (0, "", {"require_active_drift": True}, "error: canary_missing"),
    (0, "", {"on_process": _observer}, "error: observer"),
    # A failing cleanup observer must not hide the first reason.
    (4, "", {"on_process": _observer}, "error: pytest_exit rc=4"),
    (OSError("token=supersecret123 " + "x" * 500), "", {}, "error: exception OSError: token="),
])
def test_each_fail_closed_path_names_its_reason(tmp_path, rc, output, options, expected):
    child = SimpleNamespace(
        pid=123, returncode=rc, communicate=lambda: (output, None), poll=lambda: rc)
    popen = {"side_effect": rc} if isinstance(rc, Exception) else {"return_value": child}
    with patch("modules.timing_check.subprocess.Popen", **popen):
        result = run_timing_check(tmp_path, [TEST], **options)
    assert result.startswith(expected)
    assert error_kind(result) == expected.split()[1]
    assert "supersecret123" not in result and "header" not in result and len(result) < 200
    assert _probe_status(result, TEST) == "ERROR"


@pytest.mark.parametrize("result,host", [
    *((f"error: {text}", True) for text in (
        "pytest_exit rc=2 output: ERROR", "pytest_exit rc=4", "pytest_exit rc=5", "exception OSError: x")),
    *((f"error: {text}", False) for text in (
        "pytest_exit rc=-9", "pytest_exit rc=24", "no_failed_ids rc=1", "canary_missing", "")),
])
def test_only_host_faults_block_retry_and_preflight(tmp_path, result, host):
    assert _is_host_blocker("needs_review", CLOSED + result) is host
    assert not _is_host_blocker("failed", CLOSED + result)
    (tmp_path / "test_x.py").write_text("")
    for command in (["init", "-qb", "main"], ["add", "."],
                    ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "x"]):
        subprocess.run(["git", *command], cwd=tmp_path, check=True)
    with patch("modules.timing_check.run_timing_check", return_value=result):
        verdict = preflight("test_x.py", tmp_path)
    assert (verdict.status, verdict.error) == (("blocked", result) if host else ("skipped", ""))


def test_reverify_still_selects_a_reason_coded_error(tmp_path):
    from modules.experiment_service.reverify import parked_candidates
    from modules.run_store import init_db

    conn = init_db(str(tmp_path / "db.sqlite"))
    conn.execute(
        "INSERT INTO experiments (id, goal, status, created_at, error) "
        "VALUES ('exp', 'g', 'needs_review', '2026-01-01T00:00:00+00:00', ?)",
        (CLOSED + "error: pytest_exit rc=2",))
    service = SimpleNamespace(_conn=conn, _lock=threading.Lock(), repo_root=str(tmp_path))
    assert parked_candidates(service, "mainsha") == ["exp"]


def _attempts(errors, sha, main_date="2025-01-01T00:00:00+00:00"):
    fx = InitiativeFixture()
    with sqlite3.connect(fx.db_path) as db:
        for i, error in enumerate(errors):
            # No ended_at: the run was cut off before its end was stored.
            db.execute("INSERT INTO experiments (id, goal, status, error, created_at) VALUES "
                       "(?, 'g', 'needs_review', ?, '2026-01-01T00:00:00+00:00')", (f"e{i}", error))
            db.execute("INSERT INTO github_experiment_links (experiment_id, issue_number) VALUES (?, 1305)", (f"e{i}",))
    svc = fx.service(main_commit_date=lambda: main_date)
    try:
        with patch("modules.gate_preflight.main_sha", return_value=sha):
            first = svc._issue_attempts()
            assert svc._issue_attempts() == first  # asking twice changes nothing
        return first
    finally:
        svc.close()


@pytest.mark.parametrize("markers,sha,main_date,held", [
    (["same"], "same", "2027-01-01T00:00:00+00:00", ["e0"]),  # commit date skew is ignored
    (["old", "same"], "same", "2025-01-01T00:00:00+00:00", ["e1"]),
    (["old", "older"], "new", "2025-01-01T00:00:00+00:00", []),  # neither run is an attempt
    (["same"], None, "2027-01-01T00:00:00+00:00", ["e0"]),  # main unreadable now
    (["unknown"], "new", "2025-01-01T00:00:00+00:00", ["e0"]),  # main unreadable then
    (["unknown"], "new", "2027-01-01T00:00:00+00:00", []),
])
def test_host_fault_holds_the_issue_until_main_moves(markers, sha, main_date, held):
    blocked, exhausted = _attempts([f"{FAULT}\nmain_sha={m}" for m in markers], sha, main_date)
    assert (1305 in blocked) is bool(held)
    if held:
        record = exhausted[1305]
        assert (record["experiment_ids"], record["timing_host_fault"]) == (held, True)
        assert "pytest_exit rc=2" in record["last_reason"]


def test_ordinary_check_errors_still_use_up_attempts():
    error = CLOSED + "error: observer"
    assert 1305 not in _attempts([error], "same")[0]
    assert "timing_host_fault" not in _attempts([error, error, FAULT], "same")[1][1305]


@pytest.mark.parametrize("failure,kind", [
    ("error: pytest_exit rc=4 output: invalid option", "pytest_exit"),
    (OSError("api_key=supersecret123"), "exception"),
    (KeyboardInterrupt(), None),
])
def test_control_run_fault_reaches_the_log_and_the_stored_error(failure, kind):
    from modules.experiment_service.service_parts import verification as v

    service, log = Mock(), Mock()
    service._gate_self_repair_switch_off.return_value = None
    service.get_experiment.return_value.base_commit_sha = None
    with patch("modules.gate_preflight.main_sha", return_value="same"), \
            patch.object(v, "timing_check_enabled", return_value=True), \
            patch("modules.timing_check.affected_tests", return_value=[TEST]), \
            patch("modules.timing_check.run_timing_check",
                  side_effect=[f"timing_sensitive: {TEST}", failure]):
        status, error = v.VerificationMixin._run_timing_check(service, "exp", ".", "", log)
    assert log.warning.call_args.args[1:] == ("timing_check_failed_closed", error)
    assert log.warning.call_args.kwargs["error_kind"] == kind
    assert "supersecret123" not in error
    assert _is_host_blocker(status, error) is (kind is not None)
    assert error.endswith("\nmain_sha=same") is (kind is not None)


def test_preflight_block_records_its_reason(tmp_path):
    from tests.test_issue_745_gate_preflight import _initiative

    service, launcher, patches = _initiative(tmp_path)
    faults = {"error: pytest_exit rc=2", "error: pytest_exit rc=5"}
    with ExitStack() as stack:
        stack.callback(service.close)
        for patcher in patches:
            stack.enter_context(patcher)
        for fault in faults:
            with patch("modules.gate_preflight.preflight",
                       return_value=PreflightResult("blocked", error=fault)):
                assert service.tick().decision == "preflight_blocked"
        launcher.handle_issue.assert_not_called()
        details = [json.loads(row["detail"]) for row in service.history()]
    assert {d["error"] for d in details} == faults
    assert len({d["signature"] for d in details}) == 2


def test_replay_reports_a_control_run_fault():
    from scripts import timing_check_replay as replay

    with patch.multiple(replay, _git=Mock(return_value=""), subprocess=Mock(), ensure_plugin=Mock(),
                        affected_tests=Mock(return_value=[TEST]),
                        run_timing_check=Mock(return_value=f"timing_sensitive: {TEST}"),
                        control_check=Mock(return_value="error: pytest_exit rc=2")):
        record = replay.check_commit("abc", timeout=1, drift_ms=50)
    assert (record["result"], record["verdict"]) == ("error: pytest_exit rc=2", "needs_review")
