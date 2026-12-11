"""Pure parser + revert decision for the main-CI rerun flow (#1025)."""

from __future__ import annotations

import unittest

from modules.main_ci_rerun import decide, failing_tests

# Real-format Actions log excerpt: GitHub timestamp prefix, ANSI color codes
# around the verdict, and pytest's " - reason" suffix on FAILED lines.
REAL_LOG = "\n".join(
    [
        "2026-08-13T10:00:01.1234567Z Run python -m pytest tests/ -q",
        "2026-08-13T10:00:02.0000001Z \x1b[32m================ test session starts \x1b[0m",
        "2026-08-13T10:00:03.5Z \x1b[31mFAILED\x1b[0m tests/test_api.py::test_health - assert 500 == 200",
        "2026-08-13T10:00:03.6Z FAILED tests/test_mailbox.py::test_task_bridge - AssertionError: queued != running",
        "2026-08-13T10:00:03.7Z \x1b[31mFAILED\x1b[0m tests/test_api.py::test_secure_health[param] - KeyError: 'AGENT_API_KEY'",
        "2026-08-13T10:00:03.8Z \x1b[32m3 failed\x1b[0m, 120 passed in 12.34s",
        "2026-08-13T10:00:03.9Z ::error::Some tests failed",
    ]
)


class FailingTestsTests(unittest.TestCase):
    def test_parses_real_format_log(self):
        self.assertEqual(
            failing_tests(REAL_LOG),
            {
                "tests/test_api.py::test_health",
                "tests/test_mailbox.py::test_task_bridge",
                "tests/test_api.py::test_secure_health[param]",
            },
        )

    def test_ignores_non_failed_lines(self):
        log = (
            "2026-08-13T10:00:01.0Z PASSED tests/test_ok.py::test_fine\n"
            "2026-08-13T10:00:02.0Z FAILED not-a-test-id - no tests/ prefix\n"
            "random noise FAILED tests/x.py::test_y trailing\n"
        )
        self.assertEqual(failing_tests(log), set())

    def test_plain_line_without_timestamp(self):
        self.assertEqual(
            failing_tests("FAILED tests/test_a.py::test_b - boom"),
            {"tests/test_a.py::test_b"},
        )

    def test_empty_log(self):
        self.assertEqual(failing_tests(""), set())


class DecideTests(unittest.TestCase):
    FIRST = {"tests/test_a.py::test_1", "tests/test_b.py::test_2"}

    def test_wait_when_rerun_not_completed(self):
        self.assertEqual(decide(self.FIRST, None, None), "wait")
        self.assertEqual(decide(self.FIRST, "in_progress", None), "wait")
        self.assertEqual(decide(self.FIRST, "cancelled", None), "wait")

    def test_keep_flaky_when_rerun_succeeded(self):
        self.assertEqual(decide(self.FIRST, "success", set()), "keep_flaky")

    def test_revert_when_rerun_failed_with_intersection(self):
        rerun = {"tests/test_a.py::test_1", "tests/test_c.py::test_3"}
        self.assertEqual(decide(self.FIRST, "failure", rerun), "revert")

    def test_revert_when_either_set_empty(self):
        self.assertEqual(decide(set(), "failure", {"tests/test_a.py::test_1"}), "revert")
        self.assertEqual(decide(self.FIRST, "failure", set()), "revert")
        self.assertEqual(decide(self.FIRST, "failure", None), "revert")

    def test_keep_flaky_when_rerun_failed_disjoint(self):
        rerun = {"tests/test_c.py::test_3"}
        self.assertEqual(decide(self.FIRST, "failure", rerun), "keep_flaky")


if __name__ == "__main__":
    unittest.main()
