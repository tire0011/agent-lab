"""#1150: review follow-up for #1131 - a report-less week must not be consumed.

modules/weekly_review.py run() used to write ``nexus.weekly_review.last_at``
before attempting any reviewer, so a week in which every reviewer was skipped
(cooldown), failed or returned an empty report was consumed without a report
and the next review waited another 7 days. ``last_at`` is now written only
when a report is actually published. The in-memory guard also covers uri-style
DSN spellings such as ``file::memory:?cache=shared``, not just the exact
``:memory:`` string.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from modules import weekly_review

NOW = datetime(2026, 12, 27, 10, tzinfo=timezone.utc)


class LastAtSemanticsTests(unittest.TestCase):
    """#1150: last_at is written only with a published report."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db_path = str(Path(tmp.name) / "agent.db")
        self.repo = tmp.name
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS service_settings "
                         "(key TEXT PRIMARY KEY, value TEXT, updated_at TEXT)")
        # conftest.py sets NEXUS_WEEKLY_REVIEW=0; re-enable for these tests.
        env = mock.patch.dict(os.environ, {"NEXUS_WEEKLY_REVIEW": "1"})
        env.start()
        self.addCleanup(env.stop)
        self.opened = []

    def _open_issue(self, title, body):
        self.opened.append((title, body))

    def _setting(self, key):
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT value FROM service_settings WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row and row[0] is not None else None

    def _cool(self, provider, until):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO service_settings (key, value, updated_at) VALUES (?, ?, ?)",
                (f"provider_cooldown_until.{provider}", until.isoformat(), NOW.isoformat()),
            )

    def test_all_reviewers_failing_does_not_consume_the_week(self):
        def down(prompt, root):
            raise RuntimeError("limit")

        runners = {n: down for n in ("codex", "claude", "mistral", "azure")}
        line = weekly_review.run(self.db_path, self.repo, self._open_issue, now=NOW, runners=runners)
        self.assertIn("Weekly review failed", line)
        self.assertEqual(self.opened, [])
        # Nothing was written: the week is not consumed and the next tick
        # retries instead of waiting another 7 days.
        self.assertIsNone(self._setting(weekly_review.LAST_AT))
        self.assertTrue(weekly_review.due(self.db_path, NOW))
        self.assertTrue(weekly_review.due(self.db_path, NOW + timedelta(hours=1)))
        line = weekly_review.run(self.db_path, self.repo, self._open_issue,
                                 now=NOW + timedelta(hours=1),
                                 runners={"codex": lambda p, r: "Bericht"})
        self.assertIn("by codex", line)
        self.assertEqual(len(self.opened), 1)
        self.assertEqual(self._setting(weekly_review.LAST_AT), (NOW + timedelta(hours=1)).isoformat())

    def test_all_reviewers_cooled_down_does_not_consume_the_week(self):
        for provider in ("codex", "claude", "mistral"):
            self._cool(provider, NOW + timedelta(hours=4))
        runner = mock.MagicMock(return_value="report")
        # Azure is never in EXTERNAL_PROVIDERS and cannot be cooled down; it
        # is simply not available here (no runner), so every attempt is skipped.
        line = weekly_review.run(self.db_path, self.repo, self._open_issue, now=NOW,
                                 runners={"codex": runner, "claude": runner, "mistral": runner})
        runner.assert_not_called()
        self.assertIn("cooling down", line)
        self.assertEqual(self.opened, [])
        self.assertIsNone(self._setting(weekly_review.LAST_AT))
        self.assertTrue(weekly_review.due(self.db_path, NOW + timedelta(hours=1)))
        # Once the cooldown expires, the review runs without a 7-day wait.
        line = weekly_review.run(self.db_path, self.repo, self._open_issue,
                                 now=NOW + timedelta(hours=5),
                                 runners={"codex": lambda p, r: "Bericht"})
        self.assertIn("by codex", line)
        self.assertEqual(len(self.opened), 1)

    def test_empty_reports_do_not_consume_the_week(self):
        runners = {n: (lambda p, r: "   ") for n in ("codex", "claude", "mistral", "azure")}
        line = weekly_review.run(self.db_path, self.repo, self._open_issue, now=NOW, runners=runners)
        self.assertIn("empty report", line)
        self.assertEqual(self.opened, [])
        self.assertIsNone(self._setting(weekly_review.LAST_AT))
        self.assertTrue(weekly_review.due(self.db_path, NOW + timedelta(hours=1)))

    def test_no_runner_available_does_not_consume_the_week(self):
        line = weekly_review.run(self.db_path, self.repo, self._open_issue, now=NOW, runners={})
        self.assertIn("no reviewer available", line)
        self.assertIsNone(self._setting(weekly_review.LAST_AT))
        self.assertTrue(weekly_review.due(self.db_path, NOW))

    def test_last_at_is_written_only_with_the_published_report(self):
        seen_during_attempt = []

        def runner(prompt, root):
            # While the reviewer runs, last_at must not have been written yet.
            seen_during_attempt.append(self._setting(weekly_review.LAST_AT))
            return "Bericht"

        line = weekly_review.run(self.db_path, self.repo, self._open_issue,
                                 now=NOW, runners={"codex": runner})
        self.assertIn("by codex", line)
        self.assertEqual(seen_during_attempt, [None])
        self.assertEqual(len(self.opened), 1)
        self.assertEqual(self._setting(weekly_review.LAST_AT), NOW.isoformat())
        self.assertEqual(self._setting(weekly_review.LAST_MODEL), "codex")
        self.assertEqual(self._setting(weekly_review.LAST_REPORT), "Bericht")
        # The week counts from the publication.
        self.assertFalse(weekly_review.due(self.db_path, NOW + timedelta(days=6)))
        self.assertTrue(weekly_review.due(self.db_path, NOW + timedelta(days=7)))

    def test_a_failed_publication_does_not_consume_the_week(self):
        def broken_open_issue(title, body):
            raise RuntimeError("github down")

        with self.assertRaises(RuntimeError):
            weekly_review.run(self.db_path, self.repo, broken_open_issue,
                              now=NOW, runners={"codex": lambda p, r: "Bericht"})
        self.assertIsNone(self._setting(weekly_review.LAST_AT))
        self.assertIsNone(self._setting(weekly_review.LAST_MODEL))
        self.assertTrue(weekly_review.due(self.db_path, NOW + timedelta(hours=1)))


class InMemoryDsnGuardTests(unittest.TestCase):
    """#1150: the in-memory guard covers uri-style DSNs, not just ':memory:'."""

    def setUp(self):
        # conftest.py sets NEXUS_WEEKLY_REVIEW=0; re-enable so the guard
        # itself is exercised, not just the enabled() short-circuit.
        env = mock.patch.dict(os.environ, {"NEXUS_WEEKLY_REVIEW": "1"})
        env.start()
        self.addCleanup(env.stop)

    def test_spellings(self):
        for spelling in (":memory:", "file::memory:", "file::memory:?cache=shared",
                         "  :memory:  ", "file::memory:?cache=shared&mode=rw"):
            self.assertTrue(weekly_review._is_in_memory(spelling), spelling)
        for spelling in ("/var/lib/nexus/agent.db", "agent.db",
                         "file:/tmp/agent.db?mode=ro", "file:///tmp/agent.db"):
            self.assertFalse(weekly_review._is_in_memory(spelling), spelling)

    def test_run_refuses_uri_style_memory_dsns(self):
        for spelling in (":memory:", "file::memory:?cache=shared"):
            runner = mock.MagicMock(return_value="report")
            opened = []
            result = weekly_review.run(spelling, "/tmp", lambda t, b: opened.append((t, b)),
                                       runners={"codex": runner})
            self.assertIsNone(result, spelling)
            runner.assert_not_called()
            self.assertEqual(opened, [])


if __name__ == "__main__":
    unittest.main()
