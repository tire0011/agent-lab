"""#873 (part 3 of #727): triage wired into the fail-closed timing check.

When the timing check fails closed ("fail on this host without drift too"),
verification groups the stored tails with ``modules.failure_triage.group_failures``,
labels them with ``triage``, stores one row per (experiment, signature) in
run_store's ``failure_triage`` table and appends the top 3
``signature (count, label)`` to the needs_review reason (capped at 600 chars).
An error inside triage is logged and leaves verdict and old reason untouched;
a timing check that passes writes nothing. The read side is the
``failure_triage_list`` operation and MCP tool.
"""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI

from modules.experiment_evaluation import EvaluationResult
from modules.experiment_service import ExperimentService, STATUS_VERIFYING
from modules.experiment_service.service_parts.verification import (
    TIMING_TRIAGE_REASON_MAX_CHARS,
    TIMING_TRIAGE_TOP_GROUPS,
)
from modules.nexus_mcp_tools import READ_ONLY_TOOLS, WRITE_TOOLS
from modules.run_store import init_db, list_failure_triage, record_failure_triage

ASSERT_SIG = "AssertionError: <n> != <n>"
VALUE_SIG = "ValueError: bad input"


def assert_tail(marker: str) -> str:
    return f"# {marker}\n  File \"/home/agent/run/tests/test_x.py\", line 3\nE   AssertionError: 1 != 2\n"


def value_tail(marker: str) -> str:
    return f"# {marker}\n  File \"/home/agent/run/tests/test_y.py\", line 4\nE   ValueError: bad input\n"


# --- run_store table ---------------------------------------------------------------


class FailureTriageStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "db.sqlite")
        self.conn = init_db(self.db_path)
        self.addCleanup(self.conn.close)
        self.conn.execute(
            "INSERT INTO experiments (id, goal, status, created_at) VALUES (?, ?, ?, ?)",
            ("e1", "goal", "verifying", "2026-01-01T00:00:00Z"),
        )
        self.conn.commit()

    def test_migration_is_idempotent(self) -> None:
        columns = {row[1] for row in self.conn.execute("PRAGMA table_info(failure_triage)")}
        self.assertEqual(
            columns,
            {"id", "experiment_id", "signature", "count", "label", "why", "created_at"},
        )
        # Re-running init_db on the same file must not fail or lose rows.
        record_failure_triage(
            self.conn, experiment_id="e1", signature=ASSERT_SIG, count=3,
            label="host_blocker", why="rule", created_at="2026-01-01T00:00:01Z",
        )
        self.conn.close()
        conn2 = init_db(self.db_path)
        self.addCleanup(conn2.close)
        rows = list_failure_triage(conn2, 50)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["signature"], ASSERT_SIG)

    def test_record_and_list_roundtrip_newest_first(self) -> None:
        record_failure_triage(
            self.conn, experiment_id="e1", signature=ASSERT_SIG, count=3,
            label="host_blocker", why="rule: big group", created_at="2026-01-01T00:00:01Z",
        )
        record_failure_triage(
            self.conn, experiment_id="e1", signature=VALUE_SIG, count=1,
            label="unclear", why="model unclear", created_at="2026-01-01T00:00:02Z",
        )
        rows = list_failure_triage(self.conn, 50)
        self.assertEqual([row["signature"] for row in rows], [VALUE_SIG, ASSERT_SIG])
        self.assertEqual(
            (rows[1]["experiment_id"], rows[1]["count"], rows[1]["label"], rows[1]["why"]),
            ("e1", 3, "host_blocker", "rule: big group"),
        )
        self.assertEqual(list_failure_triage(self.conn, 0), [])
        self.assertEqual(len(list_failure_triage(self.conn, 1)), 1)

    def test_process_crash_discards_uncommitted_snapshot(self) -> None:
        record_failure_triage(
            self.conn, experiment_id="e1", signature="old", count=1,
            label="unclear", why="old reason", created_at="2026-01-01T00:00:01Z",
        )
        old = list_failure_triage(self.conn)
        self.conn.execute(
            """CREATE TRIGGER crash_second_group BEFORE INSERT ON failure_triage
               WHEN NEW.signature = 'second' BEGIN SELECT crash(); END"""
        )
        child = subprocess.run(
            [sys.executable, "-c", """
import os
import sqlite3
import sys
from modules.run_store import replace_failure_triage

conn = sqlite3.connect(sys.argv[1])
conn.create_function("crash", 0, lambda: os._exit(23))
replace_failure_triage(
    conn, "e1", [("first", 3, "unclear", "one"), ("second", 2, "unclear", "two")],
    "2026-01-01T00:00:02Z",
)
""", self.db_path],
            timeout=10,
        )
        self.assertEqual(child.returncode, 23)
        self.assertEqual(list_failure_triage(self.conn), old)

    def test_same_experiment_and_signature_is_not_duplicated(self) -> None:
        for index in range(3):
            record_failure_triage(
                self.conn, experiment_id="e1", signature=ASSERT_SIG, count=3 + index,
                label="unclear", why=f"attempt {index}",
                created_at=f"2026-01-01T00:00:0{index}Z",
            )
        rows = list_failure_triage(self.conn, 50)
        self.assertEqual(len(rows), 1)
        # The first write wins (ON CONFLICT DO NOTHING).
        self.assertEqual((rows[0]["count"], rows[0]["why"]), (3, "attempt 0"))
        # Another experiment with the same signature is its own row.
        self.conn.execute(
            "INSERT INTO experiments (id, goal, status, created_at) VALUES (?, ?, ?, ?)",
            ("e2", "goal", "verifying", "2026-01-01T00:00:00Z"),
        )
        self.conn.commit()
        record_failure_triage(
            self.conn, experiment_id="e2", signature=ASSERT_SIG, count=5,
            label="experiment_fault", why="other run", created_at="2026-01-01T00:01:00Z",
        )
        self.assertEqual(len(list_failure_triage(self.conn, 50)), 2)


# --- verification wiring -----------------------------------------------------------

TEST_IDS = (
    "tests/test_a.py::test_x",
    "tests/test_b.py::test_x",
    "tests/test_c.py::test_x",
    "tests/test_d.py::test_y",
)
HOST_FAILURE_REASON = (
    "timing check failed closed: error: these tests fail on this host without drift too, "
    "so there is no timing verdict: " + ", ".join(TEST_IDS)
)
DRIFT_TAILS = {
    TEST_IDS[0]: assert_tail("a"),
    TEST_IDS[1]: assert_tail("b"),
    TEST_IDS[2]: assert_tail("c"),
    TEST_IDS[3]: value_tail("d"),
}


def _fake_run(drift_tails: dict[str, str], control_tails: dict[str, str], control_result: str):
    def run(repo, tests, drift_ms=50, **kwargs):
        tails = kwargs.get("tails")
        if tails is not None:
            tails.update(drift_tails if drift_ms else control_tails)
        if drift_ms:
            return "timing_sensitive: " + ", ".join(drift_tails)
        return control_result
    return run


def _fail_closed_run():
    """Drift run flags all four; the control run fails them all without drift."""
    return _fake_run(DRIFT_TAILS, dict(DRIFT_TAILS), "timing_sensitive: " + ", ".join(TEST_IDS))


def _fake_triage(groups, changed_files, *, worktree_path):
    """Deterministic stand-in for modules.failure_triage.triage (order preserved)."""
    return [
        {
            "signature": group["signature"],
            "label": "host_blocker" if group["count"] >= 3 else "unclear",
            "why": f"fake label for {group['count']} test(s)",
        }
        for group in groups
    ]


@pytest.fixture
def service(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_new.py").write_text(
        "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self):\n        pass\n",
        encoding="utf-8",
    )

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, check=True, text=True, capture_output=True,
        ).stdout

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    worker = MagicMock()
    worker.run.return_value = SimpleNamespace(usage=None, timed_out=False, error=None)
    svc = ExperimentService(
        db_path=str(tmp_path / "db.sqlite"), repo_root=str(repo),
        worktrees_root=str(tmp_path / "worktrees"), test_python_executable=sys.executable,
        experiment_log_dir=str(tmp_path / "logs"), max_repair_iterations=0,
        worker_factory=lambda _: worker, plan_worker_factory=lambda _: None,
    )
    quality = patch(
        "modules.experiment_service.evaluate_implementation",
        return_value=EvaluationResult(outcome="pass", reason="ok"),
    )
    quality.start()
    try:
        yield svc, repo, git("rev-parse", "HEAD").strip()
    finally:
        quality.stop()
        svc.close()


def _events(svc, experiment_id: str, event: str) -> list[dict]:
    path = svc.get_experiment_logger(experiment_id).path
    entries = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines() if line
    ]
    return [entry for entry in entries if entry.get("event") == event]


def _verify(svc, repo: Path, base: str):
    experiment = svc.create_experiment("Add a test")
    svc._force_status(experiment.id, STATUS_VERIFYING, base_commit_sha=base)
    with patch.dict("os.environ", {"NEXUS_TIMING_CHECK": "1"}):
        return experiment.id, svc._verify(experiment.id, str(repo))


def _triage_rows(svc, experiment_id: str) -> list[dict]:
    with svc._lock:
        return [
            row for row in list_failure_triage(svc._conn, 200)
            if row["experiment_id"] == experiment_id
        ]


def test_fail_closed_reason_contains_dominant_group_and_stores_rows(service):
    svc, repo, base = service
    with patch("modules.timing_check.run_timing_check", side_effect=_fail_closed_run()), \
            patch("modules.failure_triage.triage", side_effect=_fake_triage):
        experiment_id, result = _verify(svc, repo, base)

    assert result.status == "needs_review"
    assert result.error.startswith(
        "timing check failed closed: error: these tests fail on this host without drift too"
    )
    # The dominant group (3 of 4 tests) leads the appended top groups.
    assert f"top failure groups: {ASSERT_SIG} (3, host_blocker)" in result.error
    assert f"{VALUE_SIG} (1, unclear)" in result.error
    assert len(result.error) <= TIMING_TRIAGE_REASON_MAX_CHARS
    # Both groups are stored, one row each.
    rows = {row["signature"]: row for row in _triage_rows(svc, experiment_id)}
    assert set(rows) == {ASSERT_SIG, VALUE_SIG}
    assert rows[ASSERT_SIG]["count"] == 3
    assert rows[ASSERT_SIG]["label"] == "host_blocker"
    assert rows[ASSERT_SIG]["why"] == "fake label for 3 test(s)"
    assert rows[VALUE_SIG]["count"] == 1
    assert rows[VALUE_SIG]["created_at"]
    # The triage event is logged next to the fail-closed one.
    assert _events(svc, experiment_id, "timing_check_failure_triaged")
    assert not _events(svc, experiment_id, "failure_triage_failed")


def test_reason_lists_at_most_top_three_groups(service):
    svc, repo, base = service
    many_tails = {
        **DRIFT_TAILS,
        "tests/test_e.py::test_z": assert_tail("e").replace("1 != 2", "3 != 4"),
        "tests/test_f.py::test_z": value_tail("f").replace("bad input", "other input"),
    }
    run = _fake_run(many_tails, dict(many_tails), "timing_sensitive: " + ", ".join(many_tails))
    with patch("modules.timing_check.run_timing_check", side_effect=run), \
            patch("modules.failure_triage.triage", side_effect=_fake_triage):
        experiment_id, result = _verify(svc, repo, base)

    assert result.status == "needs_review"
    appended = result.error.split("top failure groups: ", 1)[1]
    entries = appended.split("; ")
    assert len(entries) == TIMING_TRIAGE_TOP_GROUPS == 3
    # All three stored groups are in the table even though only the top 3 are named.
    assert len(_triage_rows(svc, experiment_id)) == 3


def test_timing_check_pass_changes_nothing_and_writes_no_rows(service):
    svc, repo, base = service
    triage_mock = MagicMock(side_effect=_fake_triage)

    def ok_run(repo, tests, drift_ms=50, **kwargs):
        return "ok"

    with patch("modules.timing_check.run_timing_check", side_effect=ok_run), \
            patch("modules.failure_triage.triage", triage_mock):
        experiment_id, result = _verify(svc, repo, base)

    assert result.status == "succeeded"
    assert result.error is None
    triage_mock.assert_not_called()
    assert _triage_rows(svc, experiment_id) == []
    assert not _events(svc, experiment_id, "timing_check_failure_triaged")


def test_triage_exception_leaves_verdict_and_old_reason_unchanged(service):
    svc, repo, base = service
    with patch("modules.timing_check.run_timing_check", side_effect=_fail_closed_run()), \
            patch("modules.failure_triage.triage", side_effect=RuntimeError("boom")):
        experiment_id, result = _verify(svc, repo, base)

    assert result.status == "needs_review"
    # Exactly the old fail-closed reason: no appended groups.
    assert result.error == HOST_FAILURE_REASON
    assert "top failure groups" not in result.error
    assert _triage_rows(svc, experiment_id) == []
    (event,) = _events(svc, experiment_id, "failure_triage_failed")
    assert "boom" in json.dumps(event)


def test_rerun_for_same_experiment_does_not_duplicate_rows(service):
    svc, repo, base = service
    experiment = svc.create_experiment("Add a test")
    svc._force_status(experiment.id, STATUS_VERIFYING, base_commit_sha=base)
    elog = svc.get_experiment_logger(experiment.id)
    with patch.dict("os.environ", {"NEXUS_TIMING_CHECK": "1"}), \
            patch("modules.timing_check.run_timing_check", side_effect=_fail_closed_run()), \
            patch("modules.failure_triage.triage", side_effect=_fake_triage):
        first = svc._run_timing_check(experiment.id, str(repo), "", elog)
        rows_after_first = _triage_rows(svc, experiment.id)
        second = svc._run_timing_check(experiment.id, str(repo), "", elog)
        rows_after_second = _triage_rows(svc, experiment.id)

    assert first is not None and second is not None
    assert first[0] == second[0] == "needs_review"
    assert first[1] == second[1]
    assert len(rows_after_first) == 2
    assert rows_after_second == rows_after_first
    assert {row["signature"] for row in rows_after_second} == {ASSERT_SIG, VALUE_SIG}


def test_long_reason_reserves_space_for_three_complete_group_counts_and_labels(service):
    svc, repo, base = service
    tails = {
        f"tests/test_example.py::test_case[{marker * 650}]": f"ValueError: {marker * 650}"
        for marker in "abcd"
    }
    run = _fake_run(tails, tails, "timing_sensitive: " + ", ".join(tails))
    with patch("modules.timing_check.run_timing_check", side_effect=run), \
            patch("modules.failure_triage.triage", side_effect=_fake_triage):
        experiment_id, result = _verify(svc, repo, base)

    assert result.status == "needs_review"
    assert len(result.error) == TIMING_TRIAGE_REASON_MAX_CHARS
    assert result.error.count("(1, unclear)") == 3
    assert "top failure groups: ValueError: aaa" in result.error
    assert len(_triage_rows(svc, experiment_id)) == 4


@pytest.mark.parametrize("error", [RuntimeError("crashed"), KeyboardInterrupt(), SystemExit(1)])
def test_failed_control_does_not_triage_partial_tails(service, error):
    svc, repo, base = service

    def run(repo, tests, drift_ms=50, **kwargs):
        kwargs["tails"].update(DRIFT_TAILS)
        if drift_ms:
            return "timing_sensitive: " + ", ".join(TEST_IDS)
        raise error

    with patch("modules.timing_check.run_timing_check", side_effect=run), \
            patch("modules.failure_triage.triage") as classify:
        experiment_id, result = _verify(svc, repo, base)

    assert result.status == "needs_review"
    assert "top failure groups" not in result.error
    classify.assert_not_called()
    assert _triage_rows(svc, experiment_id) == []


def test_failed_import_and_error_logging_preserve_verdict(service):
    svc, repo, base = service
    experiment = svc.create_experiment("Add a test")
    svc._force_status(experiment.id, STATUS_VERIFYING, base_commit_sha=base)
    elog = MagicMock()
    elog.error.side_effect = OSError("log file unavailable")
    original_import = builtins.__import__

    def import_module(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "modules" and fromlist and "failure_triage" in fromlist:
            raise ImportError("triage unavailable")
        return original_import(name, globals, locals, fromlist, level)

    with patch.dict("os.environ", {"NEXUS_TIMING_CHECK": "1"}), \
            patch("modules.timing_check.run_timing_check", side_effect=_fail_closed_run()), \
            patch("builtins.__import__", side_effect=import_module):
        result = svc._run_timing_check(experiment.id, str(repo), "", elog)

    assert result == ("needs_review", HOST_FAILURE_REASON)
    elog.error.assert_called_once()
    assert _triage_rows(svc, experiment.id) == []


@pytest.mark.parametrize("interruption", [KeyboardInterrupt(), SystemExit(1)])
def test_interrupted_triage_preserves_verdict(service, interruption):
    svc, repo, base = service
    with patch("modules.timing_check.run_timing_check", side_effect=_fail_closed_run()), \
            patch("modules.failure_triage.triage", side_effect=interruption):
        experiment_id, result = _verify(svc, repo, base)

    assert (result.status, result.error) == ("needs_review", HOST_FAILURE_REASON)
    assert _triage_rows(svc, experiment_id) == []


@pytest.mark.parametrize("previous_snapshot", [False, True])
def test_second_insert_failure_rolls_back_and_retry_replaces_snapshot(service, previous_snapshot):
    svc, repo, base = service
    experiment = svc.create_experiment("Add a test")
    svc._force_status(experiment.id, STATUS_VERIFYING, base_commit_sha=base)
    elog = svc.get_experiment_logger(experiment.id)
    if previous_snapshot:
        record_failure_triage(
            svc._conn, experiment_id=experiment.id, signature="old signature", count=2,
            label="unclear", why="old classification", created_at="2026-01-01T00:00:01Z",
        )
    before = _triage_rows(svc, experiment.id)
    svc._conn.execute(
        """CREATE TRIGGER reject_second_group BEFORE INSERT ON failure_triage
           WHEN NEW.signature LIKE 'ValueError:%'
           BEGIN SELECT RAISE(FAIL, 'second row rejected'); END"""
    )

    with patch.dict("os.environ", {"NEXUS_TIMING_CHECK": "1"}), \
            patch("modules.timing_check.run_timing_check", side_effect=_fail_closed_run()), \
            patch("modules.failure_triage.triage", side_effect=_fake_triage):
        assert svc._run_timing_check(experiment.id, str(repo), "", elog) == (
            "needs_review", HOST_FAILURE_REASON,
        )
        assert _triage_rows(svc, experiment.id) == before
        assert not svc._conn.in_transaction
        svc._conn.execute("DROP TRIGGER reject_second_group")
        status, reason = svc._run_timing_check(experiment.id, str(repo), "", elog)

    assert status == "needs_review"
    assert f"{ASSERT_SIG} (3, host_blocker)" in reason
    assert {row["signature"] for row in _triage_rows(svc, experiment.id)} == {ASSERT_SIG, VALUE_SIG}


def test_tails_and_model_explanations_are_redacted(service):
    svc, repo, base = service
    fake_secret = "synthetic-credential-123456"
    tails = {TEST_IDS[0]: f"ValueError: {fake_secret}"}
    run = _fake_run(tails, tails, "timing_sensitive: " + TEST_IDS[0])

    def classify(groups, changed_files, *, worktree_path):
        assert worktree_path == str(repo)
        assert groups[0]["signature"] == "ValueError: ****"
        assert groups[0]["tails"] == {TEST_IDS[0]: "ValueError: ****"}
        return [{**_fake_triage(groups, changed_files, worktree_path=worktree_path)[0],
                 "why": f"model echoed {fake_secret}"}]

    with patch.dict("os.environ", {"TRIAGE_TEST_TOKEN": fake_secret}), \
            patch("modules.timing_check.run_timing_check", side_effect=run), \
            patch("modules.failure_triage.triage", side_effect=classify):
        experiment_id, result = _verify(svc, repo, base)

    assert "ValueError: **** (1, unclear)" in result.error
    (row,) = svc._conn.execute(
        "SELECT signature, why FROM failure_triage WHERE experiment_id = ?", (experiment_id,),
    ).fetchall()
    assert tuple(row) == ("ValueError: ****", "model echoed ****")


# --- read operation and MCP tool ---------------------------------------------------


class FailureTriageListTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "db.sqlite")
        conn = init_db(self.db_path)
        self.addCleanup(conn.close)
        conn.execute(
            "INSERT INTO experiments (id, goal, status, created_at) VALUES (?, ?, ?, ?)",
            ("exp-1", "goal", "needs_review", "2026-01-01T00:00:00Z"),
        )
        record_failure_triage(
            conn, experiment_id="exp-1", signature=ASSERT_SIG, count=12,
            label="host_blocker", why="rule: 12 tests share this signature",
            created_at="2026-01-01T01:00:00Z",
        )
        conn.commit()

    def test_operation_lists_rows(self) -> None:
        from modules.operations_registry import OperationsRegistry

        registry = OperationsRegistry(experiment_service=MagicMock(), db_path=self.db_path)
        self.addCleanup(registry.close)
        specs = {spec.name: spec for spec in registry.catalog()}
        self.assertIn("failure_triage_list", specs)
        self.assertFalse(specs["failure_triage_list"].mutates_state)
        result = registry.execute("failure_triage_list", {"limit": 5})
        self.assertTrue(result.success)
        self.assertEqual(len(result.output_lines), 1)
        line = result.output_lines[0]
        self.assertIn("exp-1", line)
        self.assertIn(ASSERT_SIG, line)
        self.assertIn("x12", line)
        self.assertIn("host_blocker", line)
        self.assertIn("12 tests share this signature", line)

    def test_mcp_tool_is_read_only_and_lists_rows(self) -> None:
        mailbox = os.environ.get("AGENT_MAILBOX_REPO_PATH") or self.tmp.name
        with patch.dict("os.environ", {"AGENT_MAILBOX_REPO_PATH": mailbox}):
            os.environ.setdefault("AGENT_API_KEY", "test-key")
            import api
            import nexus_mcp

        self.assertIn("failure_triage_list", READ_ONLY_TOOLS)
        self.assertNotIn("failure_triage_list", WRITE_TOOLS)

        class FakeMcp:
            def __init__(self):
                self.tools = {}
                self.session_manager = object()

            def tool(self, **_kwargs):
                def decorate(function):
                    self.tools[function.__name__] = function
                    return function
                return decorate

            def streamable_http_app(self, **_kwargs):
                return FastAPI()

        service = ExperimentService(
            db_path=self.db_path, repo_root=self.tmp.name,
            worktrees_root=str(Path(self.tmp.name) / "wt"),
            experiment_log_dir=str(Path(self.tmp.name) / "logs"),
        )
        self.addCleanup(service.close)
        fake = FakeMcp()
        with service._conn:
            service._conn.execute(
                "UPDATE failure_triage SET why = why || ?",
                ("; token=synthetic-readback-1234",),
            )
        with patch.object(nexus_mcp, "MCPServer", return_value=fake), \
                patch.object(api, "_resolve_experiment_service", return_value=service):
            nexus_mcp._build_mount_app()
            listed = fake.tools["failure_triage_list"](limit=3)
            with self.assertRaisesRegex(ValueError, "invalid limit"):
                fake.tools["failure_triage_list"](limit=0)
        self.assertEqual(listed["count"], 1)
        row = listed["failure_triage"][0]
        self.assertEqual(
            (row["experiment_id"], row["signature"], row["count"], row["label"], row["why"]),
            ("exp-1", ASSERT_SIG, 12, "host_blocker", "rule: 12 tests share this signature; token=****"),
        )


if __name__ == "__main__":
    unittest.main()
