"""#1130: 30-minute planner suppression after an idle decision.

The weekly review found 464 Claude planning calls in one week (up from 123),
with 471 idle decisions. Many of those calls asked the planner about the same
unchanged set of open issues. The #1130 guard suppresses paid/subscription
planner calls for 30 minutes after an idle decision, as long as the task
situation (the set of open issue numbers) is unchanged.

Covers: unchanged tasks (suppressed), changed tasks (not suppressed),
cooldown expiry (not suppressed), and crash/double-run safety.
"""

from __future__ import annotations

import json
import sqlite3
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from modules.nexus_initiative import (
    PLANNER_IDLE_SUPPRESSION,
    _PLANNER_SUPPRESSION_SETTING,
)
from tests.test_nexus_initiative import InitiativeFixture


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PlannerSuppressionTests(unittest.TestCase):
    def setUp(self):
        self.fx = InitiativeFixture()
        # The fixture does not create service_settings; add it for these tests.
        conn = sqlite3.connect(self.fx.db_path)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS service_settings "
            "(key TEXT PRIMARY KEY, value TEXT, updated_at TEXT)"
        )
        conn.commit()
        conn.close()
        self.planner_calls: list[str] = []

    def _service(self, issue_numbers: list[int], **kwargs):
        issues = [
            {"number": n, "title": f"Issue {n}", "body": "",
             "author": {"login": "tire0011"}}
            for n in issue_numbers
        ]
        planner = MagicMock()
        planner.choose = MagicMock(return_value=None)
        svc = self.fx.service(
            issue_lister=lambda: list(issues),
            planner=planner,
            **kwargs,
        )
        self.addCleanup(svc.close)
        return svc, planner

    def _store_suppression(self, signature: str, idle_at: str) -> None:
        conn = sqlite3.connect(self.fx.db_path)
        conn.execute(
            "INSERT INTO service_settings (key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            (_PLANNER_SUPPRESSION_SETTING,
             json.dumps({"signature": signature, "idle_at": idle_at}), idle_at),
        )
        conn.commit()
        conn.close()

    def _read_suppression(self) -> dict | None:
        conn = sqlite3.connect(self.fx.db_path)
        row = conn.execute(
            "SELECT value FROM service_settings WHERE key = ?",
            (_PLANNER_SUPPRESSION_SETTING,),
        ).fetchone()
        conn.close()
        return json.loads(str(row[0])) if row else None

    # --- unchanged tasks: planner is suppressed ------------------------------

    def test_unchanged_tasks_suppress_the_planner(self):
        svc, planner = self._service([1, 2, 3])
        # Simulate a recent idle decision with the same task signature.
        signature = svc._task_signature()
        self._store_suppression(signature, _now_iso())

        self.assertTrue(svc._planner_suppressed())

    def test_suppressed_planner_is_not_called_in_planned_issue(self):
        svc, planner = self._service([1, 2, 3])
        signature = svc._task_signature()
        self._store_suppression(signature, _now_iso())

        from modules.nexus_initiative import Candidate, KIND_ISSUE
        issues = [Candidate(kind=KIND_ISSUE, ref="1", title="Issue 1", reason="", payload={})]
        result = svc._planned_issue(issues)

        self.assertEqual(result, [])
        planner.choose.assert_not_called()

    # --- changed tasks: planner is not suppressed ----------------------------

    def test_changed_tasks_release_the_planner(self):
        svc, planner = self._service([1, 2, 3])
        # Store a suppression with a DIFFERENT signature (fewer issues).
        old_svc, _ = self._service([1, 2])
        old_signature = old_svc._task_signature()
        self._store_suppression(old_signature, _now_iso())

        self.assertFalse(svc._planner_suppressed())

    def test_new_issue_releases_the_planner(self):
        svc, planner = self._service([1, 2, 3, 4])
        # The stored signature was computed when only issues 1-3 were open.
        conn = sqlite3.connect(self.fx.db_path)
        conn.execute(
            "INSERT INTO service_settings (key, value, updated_at) VALUES (?, ?, ?)",
            (_PLANNER_SUPPRESSION_SETTING,
             json.dumps({"signature": "old_signature", "idle_at": _now_iso()}), _now_iso()),
        )
        conn.commit()
        conn.close()

        self.assertFalse(svc._planner_suppressed())

    def test_changed_exhausted_issues_release_the_planner(self):
        # The task signature includes the exhausted issues' state (number,
        # last_reason, guard flags). A new review finding or a revoked
        # approval changes that state and must release the planner, otherwise
        # the split-note writer and the planner never see the new findings
        # (this broke tests/test_issue_827_review_trend.py in CI).
        svc, planner = self._service([1, 2, 3])
        svc._exhausted_issues = [
            {"number": 1, "last_reason": "review findings did not shrink (5 -> 6)",
             "split_guard": True, "trend_guard": True},
        ]
        signature = svc._task_signature()
        self._store_suppression(signature, _now_iso())
        self.assertTrue(svc._planner_suppressed())

        # A new review finding changes last_reason.
        svc._exhausted_issues = [
            {"number": 1, "last_reason": "review findings did not shrink (5 -> 7)",
             "split_guard": True, "trend_guard": True},
        ]
        self.assertFalse(svc._planner_suppressed())

    def test_revoked_approval_releases_the_planner(self):
        # A revoked approval clears the split_guard/trend_guard flags on the
        # exhausted entry. The signature must change so the planner is asked
        # again (without the stale split note).
        svc, planner = self._service([1, 2, 3])
        svc._exhausted_issues = [
            {"number": 1, "last_reason": "review findings did not shrink (5 -> 6)",
             "split_guard": True, "trend_guard": True},
        ]
        signature = svc._task_signature()
        self._store_suppression(signature, _now_iso())
        self.assertTrue(svc._planner_suppressed())

        # Approval revoked: the guard flags are cleared.
        svc._exhausted_issues = [
            {"number": 1, "last_reason": "review findings did not shrink (5 -> 6)",
             "split_guard": False, "trend_guard": False},
        ]
        self.assertFalse(svc._planner_suppressed())

    # --- cooldown expiry: planner is not suppressed --------------------------

    def test_expired_cooldown_releases_the_planner(self):
        svc, planner = self._service([1, 2, 3])
        signature = svc._task_signature()
        old = (datetime.now(timezone.utc) - PLANNER_IDLE_SUPPRESSION
               - timedelta(minutes=1)).isoformat()
        self._store_suppression(signature, old)

        self.assertFalse(svc._planner_suppressed())

    def test_within_cooldown_still_suppresses(self):
        svc, planner = self._service([1, 2, 3])
        signature = svc._task_signature()
        recent = (datetime.now(timezone.utc)
                  - PLANNER_IDLE_SUPPRESSION / 2).isoformat()
        self._store_suppression(signature, recent)

        self.assertTrue(svc._planner_suppressed())

    # --- idle decision records the suppression -------------------------------

    def test_idle_decision_records_the_suppression(self):
        svc, planner = self._service([1, 2, 3])
        svc._record_idle_suppression()

        stored = self._read_suppression()
        self.assertIsNotNone(stored)
        self.assertIn("signature", stored)
        self.assertIn("idle_at", stored)

    def test_record_with_idle_decision_stores_suppression(self):
        svc, planner = self._service([1, 2, 3])
        from modules.nexus_initiative import InitiativeDecision
        svc._record(InitiativeDecision("idle", detail="no work", tick_id="test-tick"))

        stored = self._read_suppression()
        self.assertIsNotNone(stored)

    def test_record_with_non_idle_decision_does_not_store_suppression(self):
        svc, planner = self._service([1, 2, 3])
        from modules.nexus_initiative import InitiativeDecision
        svc._record(InitiativeDecision("busy", detail="busy", tick_id="test-tick"))

        stored = self._read_suppression()
        self.assertIsNone(stored)

    # --- crash / double-run safety -------------------------------------------

    def test_corrupted_suppression_data_does_not_suppress(self):
        svc, planner = self._service([1, 2, 3])
        conn = sqlite3.connect(self.fx.db_path)
        conn.execute(
            "INSERT INTO service_settings (key, value, updated_at) VALUES (?, ?, ?)",
            (_PLANNER_SUPPRESSION_SETTING, "not-json{{{", _now_iso()),
        )
        conn.commit()
        conn.close()

        self.assertFalse(svc._planner_suppressed())

    def test_missing_fields_do_not_suppress(self):
        svc, planner = self._service([1, 2, 3])
        conn = sqlite3.connect(self.fx.db_path)
        conn.execute(
            "INSERT INTO service_settings (key, value, updated_at) VALUES (?, ?, ?)",
            (_PLANNER_SUPPRESSION_SETTING, json.dumps({"foo": "bar"}), _now_iso()),
        )
        conn.commit()
        conn.close()

        self.assertFalse(svc._planner_suppressed())

    def test_double_record_is_idempotent(self):
        svc, planner = self._service([1, 2, 3])
        svc._record_idle_suppression()
        first = self._read_suppression()
        svc._record_idle_suppression()
        second = self._read_suppression()

        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        # Same signature, possibly newer timestamp - both are valid.
        self.assertEqual(first["signature"], second["signature"])

    def test_suppression_check_is_read_only(self):
        # Calling _planner_suppressed() must not write anything.
        svc, planner = self._service([1, 2, 3])
        signature = svc._task_signature()
        self._store_suppression(signature, _now_iso())
        before = self._read_suppression()

        svc._planner_suppressed()
        svc._planner_suppressed()

        after = self._read_suppression()
        self.assertEqual(before, after)

    def test_issue_lister_failure_does_not_suppress(self):
        # If the issue lister fails, the signature cannot be computed and the
        # planner must not be suppressed (fail open, not fail closed).
        def failing_lister():
            raise RuntimeError("GitHub API down")

        planner = MagicMock()
        planner.choose = MagicMock(return_value=None)
        svc = self.fx.service(
            issue_lister=failing_lister,
            planner=planner,
        )
        self.addCleanup(svc.close)

        # Store a suppression with some signature.
        self._store_suppression("any-signature", _now_iso())

        # The lister fails, so the current signature is empty and does not
        # match the stored one.
        self.assertFalse(svc._planner_suppressed())


if __name__ == "__main__":
    unittest.main()
