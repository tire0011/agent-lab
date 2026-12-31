"""#1405: the free pre-review probe starts on every working tick, before planning.

``prereview_probe_scheduler.maybe_start_probe`` is replaced with a fake: no
network, no model, no thread. Paused and busy ticks return before the probe
call in ``tick()`` and start nothing.
"""

import sqlite3
import unittest
from unittest.mock import MagicMock, patch

from modules import prereview_probe_scheduler
from tests.test_nexus_initiative import InitiativeFixture


def _issue():
    return {"number": 441, "author": {"login": "tire0011"}, "title": "work", "body": ""}


class PrereviewProbeTickTests(unittest.TestCase):
    def setUp(self):
        self.fx = InitiativeFixture()
        self.addCleanup(self.fx._tmp_dir.cleanup)
        self.probe = MagicMock(return_value=True)
        patcher = patch.object(prereview_probe_scheduler, "maybe_start_probe", self.probe)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _service(self, **kwargs):
        svc = self.fx.service(**kwargs)
        self.addCleanup(svc.close)
        return svc

    def test_dispatching_tick_starts_the_probe_once(self):
        svc = self._service(issue_lister=lambda: [_issue()])

        decision = svc.tick()

        self.assertEqual(decision.decision, "dispatched")
        self.assertEqual(self.fx.controller.issues, [441])
        self.probe.assert_called_once()

    def test_budget_exhausted_tick_with_a_local_draft_starts_the_probe_once(self):
        svc = self._service(daily_budget=1)
        svc._spent_today = lambda: 1
        svc._maybe_start_local_draft = MagicMock(return_value=True)

        decision = svc.tick()

        self.assertEqual(decision.decision, "budget_exhausted")
        self.probe.assert_called_once()

    def test_paused_tick_starts_nothing(self):
        with sqlite3.connect(self.fx.db_path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS service_settings "
                         "(key TEXT PRIMARY KEY, value TEXT, updated_at TEXT)")
            conn.execute("INSERT OR REPLACE INTO service_settings VALUES ('nexus.paused', '1', 'now')")
        svc = self._service()

        self.assertEqual(svc.tick().decision, "paused")
        self.probe.assert_not_called()

    def test_busy_tick_starts_nothing(self):
        self.fx.add_experiment("e1", "implementing")
        svc = self._service()

        self.assertEqual(svc.tick().decision, "busy")
        self.probe.assert_not_called()

    def test_a_raising_probe_start_does_not_change_the_decision(self):
        self.probe.side_effect = RuntimeError("boom")
        svc = self._service(issue_lister=lambda: [_issue()])

        decision = svc.tick()

        self.assertEqual(decision.decision, "dispatched")
        self.assertEqual(self.fx.controller.issues, [441])


if __name__ == "__main__":
    unittest.main()
