"""#1406: the free local work of a tick runs one function-fill case before the
local draft and the speed probe; the first start ends the search. Fakes only:
no model, no thread, no network."""

import unittest
from unittest.mock import MagicMock, patch

from modules import function_fill_probe_scheduler
from tests.test_nexus_initiative import InitiativeFixture


class FreeLocalWorkOrderTests(unittest.TestCase):
    def setUp(self):
        self.fx = InitiativeFixture()
        self.addCleanup(self.fx._tmp_dir.cleanup)
        self.svc = self.fx.service()
        self.addCleanup(self.svc.close)
        self.case = MagicMock(return_value=False)  # False: no case started (all done)
        patcher = patch.object(function_fill_probe_scheduler, "maybe_start_case", self.case)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.svc._maybe_start_local_draft = MagicMock(return_value=False)
        self.svc._maybe_start_speed_probe = MagicMock()

    def test_an_open_case_starts_and_no_draft_is_started(self):
        self.case.return_value = True

        self.svc._maybe_start_free_local_work()

        self.case.assert_called_once()
        self.svc._maybe_start_local_draft.assert_not_called()
        self.svc._maybe_start_speed_probe.assert_not_called()

    def test_with_all_cases_finished_the_draft_starts(self):
        self.svc._maybe_start_local_draft.return_value = True

        self.svc._maybe_start_free_local_work()

        self.case.assert_called_once()  # asked first, answered "nothing to run"
        self.svc._maybe_start_local_draft.assert_called_once()
        self.svc._maybe_start_speed_probe.assert_not_called()

    def test_with_no_case_and_no_draft_the_speed_probe_is_tried(self):
        self.svc._maybe_start_free_local_work()

        self.case.assert_called_once()
        self.svc._maybe_start_local_draft.assert_called_once()
        self.svc._maybe_start_speed_probe.assert_called_once()

    def test_an_error_in_the_case_start_is_logged_and_the_draft_is_still_tried(self):
        self.case.side_effect = RuntimeError("boom")
        self.svc._maybe_start_local_draft.return_value = True

        with self.assertLogs("modules.nexus_initiative", level="WARNING") as logs:
            self.svc._maybe_start_free_local_work()

        self.assertTrue(any("function-fill" in line for line in logs.output))
        self.svc._maybe_start_local_draft.assert_called_once()
        self.svc._maybe_start_speed_probe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
