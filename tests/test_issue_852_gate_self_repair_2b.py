"""#852 (part 2b of #730): expose the gate self-repair switch-off status in the
API and bypass the timing check while it is active.

Covers the ``gate_self_repair`` block of ``/status`` (persisted record details,
missing/corrupt database, no path leak), the timing-check bypass in
``modules/experiment_service/service_parts/verification.py`` when the #851
switch-off state is persisted, and the fail-closed normal behavior when it is
not (including a corrupt stored value and a read error).

Temp databases and repositories only; no network, no git on the real repo, no
paid calls.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("AGENT_API_KEY", "test-key")

from fastapi.testclient import TestClient

import api
from modules import gate_self_repair as gate
from modules.experiment_evaluation import EvaluationResult
from modules.experiment_service import ExperimentService, STATUS_VERIFYING
from modules.run_store import init_db, set_setting
from modules.timing_check import TIMING_SENSITIVE_PREFIX

ROOT = Path(__file__).resolve().parents[1]

TEST_A = "tests/test_a.py::test_budget"
TEST_B = "tests/test_b.py::test_clock"
HINT = "; hint: rerun with the local repair"
NOW = "2026-11-29T12:00:00+00:00"

# Passes in the normal run; only the (patched-away) drift rerun would flag it.
DRIFT_SENSITIVE = (
    "import time\n"
    "import unittest\n"
    "class T(unittest.TestCase):\n"
    "    def test_budget(self):\n"
    "        started = time.monotonic()\n"
    "        self.assertLess(time.monotonic() - started, 0.02)\n"
)


def timing_error(*test_ids: str) -> str:
    return f"{TIMING_SENSITIVE_PREFIX}{', '.join(test_ids)}{HINT}"


def sig(*test_ids: str) -> str:
    return json.dumps(sorted(set(test_ids)), separators=(",", ":"))


def add_experiment(
    conn,
    experiment_id: str,
    status: str,
    *,
    error: str | None = None,
    created_at: str,
    ended_at: str,
) -> None:
    conn.execute(
        """INSERT INTO experiments (id, goal, status, created_at, ended_at, error)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (experiment_id, f"goal of {experiment_id}", status, created_at, ended_at, error),
    )
    conn.commit()


def persist_via_detection(db_path: str) -> dict:
    """Drive the real #851 detection: three identical timing failures switch off."""
    conn = init_db(db_path)
    try:
        for index in range(3):
            stamp = f"2026-11-29T11:0{index}:00+00:00"
            add_experiment(
                conn, f"exp-{index}", "failed", error=timing_error(TEST_A),
                created_at=stamp, ended_at=stamp,
            )
        result = gate.check_and_persist_conn(conn, now=NOW)
        assert result.switched_off and result.changed
        return gate.read_switch_off_state(conn)
    finally:
        conn.close()


class StatusBlockTests(unittest.TestCase):
    """gate_self_repair.status(): the read-only /status block (#852)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")

    def test_missing_database_is_unavailable_and_never_created(self) -> None:
        info = gate.status(self.db_path)
        self.assertEqual(info, {"switched_off": False, "available": False, "events": []})
        self.assertFalse(Path(self.db_path).exists())

    def test_fresh_database_is_available_and_not_switched_off(self) -> None:
        init_db(self.db_path)
        self.assertEqual(gate.status(self.db_path), {"switched_off": False, "available": True, "events": []})

    def test_persisted_record_details_are_reported_without_the_path(self) -> None:
        record = persist_via_detection(self.db_path)
        info = gate.status(self.db_path)
        self.assertEqual(info["switched_off"], True)
        self.assertEqual(info["available"], True)
        self.assertEqual(info["signature"], sig(TEST_A))
        self.assertEqual(info["experiment_ids"], record["experiment_ids"])
        self.assertEqual(info["detected_at"], NOW)
        self.assertNotIn(self.db_path, json.dumps(info))

    def test_corrupt_record_counts_as_not_switched_off(self) -> None:
        conn = init_db(self.db_path)
        try:
            set_setting(conn, gate.SETTING_KEY, "{not json", updated_at=NOW)
        finally:
            conn.close()
        info = gate.status(self.db_path)
        self.assertEqual(info, {"switched_off": False, "available": True, "events": []})


class StatusApiTests(unittest.TestCase):
    """GET /status carries the gate_self_repair block with the persisted record."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")
        self._old_db_env = os.environ.get("AGENT_DB_PATH")
        os.environ["AGENT_DB_PATH"] = self.db_path
        self.addCleanup(self._restore_env)
        self.client = TestClient(api.app)

    def _restore_env(self) -> None:
        if self._old_db_env is None:
            os.environ.pop("AGENT_DB_PATH", None)
        else:
            os.environ["AGENT_DB_PATH"] = self._old_db_env

    def _block(self) -> dict:
        response = self.client.get("/status")
        self.assertEqual(response.status_code, 200)
        return response.json()["gate_self_repair"]

    def test_fresh_database_reports_not_switched_off(self) -> None:
        init_db(self.db_path)
        block = self._block()
        self.assertEqual(block["switched_off"], False)
        self.assertEqual(block["available"], True)

    def test_persisted_switch_off_is_exposed_with_record_details(self) -> None:
        record = persist_via_detection(self.db_path)
        block = self._block()
        self.assertEqual(block["switched_off"], True)
        self.assertEqual(block["available"], True)
        self.assertEqual(block["signature"], sig(TEST_A))
        self.assertEqual(block["experiment_ids"], record["experiment_ids"])
        self.assertEqual(block["detected_at"], NOW)
        response = self.client.get("/status")
        self.assertNotIn(self.db_path, response.text)

    def test_missing_database_degrades_to_not_switched_off(self) -> None:
        block = self._block()
        self.assertEqual(block, {"switched_off": False, "available": False, "events": []})
        self.assertFalse(Path(self.db_path).exists())

    def test_corrupt_record_is_not_switched_off(self) -> None:
        conn = init_db(self.db_path)
        try:
            set_setting(conn, gate.SETTING_KEY, json.dumps({"switched_off": True}), updated_at=NOW)
        finally:
            conn.close()
        block = self._block()
        self.assertEqual(block["switched_off"], False)
        self.assertEqual(block["available"], True)


class TimingCheckBypassTests(unittest.TestCase):
    """_run_timing_check bypasses the slow-machine check while switched off."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.repo = root / "repo"
        (self.repo / "tests").mkdir(parents=True)
        (self.repo / "README.md").write_text("x\n", encoding="utf-8")
        self._git("init", "-q")
        self._git("config", "user.email", "test@example.com")
        self._git("config", "user.name", "Test")
        self._git("add", ".")
        self._git("commit", "-q", "-m", "base")
        self.service = ExperimentService(
            db_path=str(root / "db.sqlite"), repo_root=str(self.repo),
            worktrees_root=str(root / "worktrees"), test_python_executable=sys.executable,
            experiment_log_dir=str(root / "logs"), max_repair_iterations=1,
            worker_factory=lambda _: MagicMock(), plan_worker_factory=lambda _: None,
        )
        self.addCleanup(self.service.close)
        quality = patch(
            "modules.experiment_service.evaluate_implementation",
            return_value=EvaluationResult(outcome="pass", reason="ok"),
        )
        quality.start()
        self.addCleanup(quality.stop)
        self.experiment = self.service.create_experiment("Add a test")
        base = self._git("rev-parse", "HEAD").strip()
        self.service._force_status(self.experiment.id, STATUS_VERIFYING, base_commit_sha=base)

    def _git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=self.repo, check=True, text=True, capture_output=True,
        ).stdout

    def _switch_off(self) -> dict:
        detection = gate.BlockerDetection(
            True, sig(TEST_A), ("exp-0", "exp-1", "exp-2"),
            ("failed", "failed", "failed"),
        )
        return gate.persist_switch_off(self.service._conn, detection, now=NOW)

    def _run_timing_check(self):
        elog = self.service.get_experiment_logger(self.experiment.id)
        with patch.dict("os.environ", {"NEXUS_TIMING_CHECK": "1"}):
            return self.service._run_timing_check(
                self.experiment.id, str(self.repo), "", elog,
            )

    def _events(self, event: str) -> list[dict]:
        path = Path(self.service.get_experiment_logger(self.experiment.id).path)
        entries = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line
        ]
        return [entry for entry in entries if entry.get("event") == event]

    def test_switched_off_bypasses_the_check_and_logs_the_record(self) -> None:
        record = self._switch_off()
        with patch("modules.timing_check.run_timing_check") as check, \
                patch("modules.timing_check.affected_tests") as selection:
            result = self._run_timing_check()
        self.assertIsNone(result)
        check.assert_not_called()
        selection.assert_not_called()
        skipped = self._events("timing_check_skipped")
        self.assertEqual(len(skipped), 1)
        self.assertIn("switched off", skipped[0]["message"])
        self.assertEqual(skipped[0]["signature"], record["signature"])
        self.assertEqual(skipped[0]["experiment_ids"], ", ".join(record["experiment_ids"]))
        self.assertEqual(skipped[0]["detected_at"], NOW)
        self.assertEqual(self._events("timing_check_started"), [])

    def test_gate_active_runs_the_check_normally(self) -> None:
        with patch("modules.timing_check.run_timing_check", return_value="ok") as check:
            result = self._run_timing_check()
        self.assertIsNone(result)
        check.assert_called_once()
        self.assertEqual(len(self._events("timing_check_passed")), 1)
        self.assertEqual(self._events("timing_check_skipped"), [])

    def test_corrupt_stored_value_does_not_bypass(self) -> None:
        set_setting(self.service._conn, gate.SETTING_KEY, "garbage", updated_at=NOW)
        with patch("modules.timing_check.run_timing_check", return_value="ok") as check:
            result = self._run_timing_check()
        self.assertIsNone(result)
        check.assert_called_once()
        self.assertEqual(self._events("timing_check_skipped"), [])

    def test_read_error_fails_closed_and_runs_the_check(self) -> None:
        with patch(
            "modules.gate_self_repair.read_switch_off_state",
            side_effect=sqlite3.OperationalError("db locked"),
        ), patch("modules.timing_check.run_timing_check", return_value="ok") as check:
            result = self._run_timing_check()
        self.assertIsNone(result)
        check.assert_called_once()
        self.assertEqual(self._events("timing_check_skipped"), [])

    def test_full_verify_succeeds_without_running_the_check_when_switched_off(self) -> None:
        self._switch_off()
        (self.repo / "tests" / "test_new.py").write_text(DRIFT_SENSITIVE, encoding="utf-8")
        self._git("add", ".")
        self._git("commit", "-q", "-m", "experiment work")
        with patch.dict("os.environ", {"NEXUS_TIMING_CHECK": "1"}), \
                patch("modules.timing_check.run_timing_check",
                      side_effect=AssertionError("timing check must not run")), \
                patch("modules.timing_check.affected_tests",
                      side_effect=AssertionError("test selection must not run")):
            result = self.service._verify(self.experiment.id, str(self.repo))
        self.assertEqual(result.status, "succeeded", result.error)
        self.assertEqual(len(self._events("timing_check_skipped")), 1)

    def test_full_verify_without_switch_off_attempts_the_check(self) -> None:
        (self.repo / "tests" / "test_new.py").write_text(DRIFT_SENSITIVE, encoding="utf-8")
        self._git("add", ".")
        self._git("commit", "-q", "-m", "experiment work")
        with patch.dict("os.environ", {"NEXUS_TIMING_CHECK": "1"}), \
                patch("modules.timing_check.run_timing_check", return_value="error: boom"):
            result = self.service._verify(self.experiment.id, str(self.repo))
        # The check ran (and failed closed): a needs_review, never a bypass.
        self.assertEqual(result.status, "needs_review")
        self.assertIn("timing check failed closed", result.error)
        self.assertEqual(self._events("timing_check_skipped"), [])


if __name__ == "__main__":
    unittest.main()
