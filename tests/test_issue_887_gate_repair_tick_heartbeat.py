"""#887 (review follow-up for #885): GateRepairReconciler tick heartbeat.

The review of #886 deferred one item to post-merge: the 60 s cadence of
``GateRepairReconciler`` in the deployed API process can only be verified on
the VM from the agent-api journal. To make that measurable, every tick now
logs a ``GateRepairReconciler tick`` heartbeat
(modules/experiment_adoption_parts/gate_repair.py); OPERATIONS.md step 6 and
api.py document the exact pattern to grep for. These tests pin the heartbeat:
exactly one per tick execution, also when the tick raises, plus a completion
line on success.

In-memory mocks only; no network, no git on the real repo, no paid calls.
"""

from __future__ import annotations

import os
import time
import unittest
from unittest.mock import MagicMock

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules.experiment_adoption_parts.gate_repair import GateRepairReconciler

LOGGER_NAME = "modules.experiment_adoption_service"
HEARTBEAT = "GateRepairReconciler tick"


def _heartbeats(records) -> list:
    return [r for r in records if r.getMessage() == HEARTBEAT]


class TickHeartbeatTests(unittest.TestCase):
    """Each tick logs exactly one ``GateRepairReconciler tick`` heartbeat."""

    def test_tick_logs_heartbeat_then_completion(self) -> None:
        service = MagicMock()
        service.reconcile_pending_gate_repair.return_value = False
        worker = GateRepairReconciler(service, interval=60)
        with self.assertLogs(LOGGER_NAME, level="INFO") as cm:
            worker._tick_safely()
        service.reconcile_pending_gate_repair.assert_called_once_with()
        self.assertEqual(len(_heartbeats(cm.records)), 1)
        messages = [r.getMessage() for r in cm.records]
        self.assertTrue(
            any(m.startswith("GateRepairReconciler tick done") for m in messages),
            f"no completion line in {messages!r}",
        )

    def test_failed_tick_logs_traceback_and_allows_next_tick(self) -> None:
        service = MagicMock()
        service.reconcile_pending_gate_repair.side_effect = [RuntimeError("boom"), True]
        worker = GateRepairReconciler(service, interval=60)
        with self.assertLogs(LOGGER_NAME, level="INFO") as cm:
            worker._tick_safely()
            worker._tick_safely()
        self.assertEqual(service.reconcile_pending_gate_repair.call_count, 2)
        self.assertEqual(
            [record.getMessage() for record in cm.records],
            [
                HEARTBEAT,
                "GateRepairReconciler tick failed",
                HEARTBEAT,
                "GateRepairReconciler tick done (pending_record=True)",
            ],
        )
        self.assertIs(cm.records[1].exc_info[0], RuntimeError)

    def test_interrupted_tick_leaves_only_heartbeat(self) -> None:
        service = MagicMock()
        service.reconcile_pending_gate_repair.side_effect = [SystemExit(), False]
        worker = GateRepairReconciler(service)
        with self.assertLogs(LOGGER_NAME, level="INFO") as cm:
            with self.assertRaises(SystemExit):
                worker._tick_safely()
            worker._tick_safely()
        self.assertEqual(
            [record.getMessage() for record in cm.records],
            [HEARTBEAT, HEARTBEAT, "GateRepairReconciler tick done (pending_record=False)"],
        )

    def test_reconciler_loop_logs_one_heartbeat_per_tick(self) -> None:
        service = MagicMock()
        service.reconcile_pending_gate_repair.return_value = False
        worker = GateRepairReconciler(service, interval=0.05)
        with self.assertLogs(LOGGER_NAME, level="INFO") as cm:
            worker.start()
            try:
                deadline = time.time() + 10
                while (
                    time.time() < deadline
                    and service.reconcile_pending_gate_repair.call_count < 4
                ):
                    time.sleep(0.02)
            finally:
                worker.stop()
                worker.join(timeout=10)
        self.assertFalse(worker.is_alive())
        calls = service.reconcile_pending_gate_repair.call_count
        self.assertGreaterEqual(calls, 4)  # repeated ticks, not just one
        heartbeats = _heartbeats(cm.records)
        # Every tick logs its heartbeat before calling reconcile, so the
        # heartbeat count is at least the completed-call count (a tick whose
        # call is still in flight has logged but not yet been counted).
        self.assertGreaterEqual(len(heartbeats), calls)
        self.assertGreaterEqual(len(heartbeats), 4)


if __name__ == "__main__":
    unittest.main()
