"""#1124 (review follow-up for #1109): SQL-side activity_log filtering.

The #1123 review found that ``_implementing_to_verifying_seconds`` loaded
every ``implementing``/``verifying`` row of ``activity_log`` into memory
and filtered in Python - fine for temp-DB tests, but a full history scan
on the production run store. The function now filters SQL-side with a
chunked ``WHERE entity_id IN (...)`` (#1124).

These tests pin the new behavior on temp SQLite fixtures only:

- the ``activity_log`` query carries the ``entity_id IN (...)`` filter and
  only the arm experiments' ids as bound parameters;
- activity rows of experiments outside the measured arms are excluded by
  the SQL filter itself (the Python-side membership check is gone);
- chunking the IN-list stays under the bound-parameter limit and never
  changes the report.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("AGENT_API_KEY", "test-key")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import modules.local_draft_impact as impact  # noqa: E402
from modules.local_draft_impact import measure  # noqa: E402
from tests.test_issue_1105_local_draft_impact import (  # noqa: E402
    SINCE,
    UNTIL,
    ImpactFixture,
    _fill_arm,
    _ts,
)


def _spy_on_activity_queries():
    """Patch ``impact._rows`` to record every ``activity_log`` query.

    Returns ``(statements, patcher)`` where *statements* fills with
    ``(sql, params)`` pairs for each activity_log query and *patcher* is
    the active :func:`unittest.mock.patch.object` context manager.
    """
    statements: list[tuple[str, tuple]] = []
    original_rows = impact._rows

    def spy(conn, sql, params=()):
        if "FROM activity_log" in sql:
            statements.append((sql, tuple(params)))
        return original_rows(conn, sql, params)

    return statements, mock.patch.object(impact, "_rows", side_effect=spy)


class SqlFilterTests(unittest.TestCase):
    """The activity_log scan is filtered SQL-side to the arm experiments."""

    def setUp(self):
        self.fx = ImpactFixture(self)

    def test_activity_query_filters_to_arm_experiment_ids(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=3)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3)
        # A paid experiment OUTSIDE the window with wildly different
        # seconds: its activity rows must neither be loaded nor counted.
        self.fx.add_experiment(
            "outside", 999, handover=True, merged=True,
            created_at=_ts(-2), started_at=_ts(-1),
            implementing_seconds=999999.0,
        )
        statements, patcher = _spy_on_activity_queries()
        with patcher:
            report = measure(self.fx.conn, SINCE, UNTIL)
        # 10 arm ids fit in one default-size chunk: exactly one query.
        self.assertEqual(len(statements), 1)
        sql, params = statements[0]
        self.assertIn("entity_id IN", sql)
        self.assertEqual(len(params), 10)
        self.assertNotIn("outside", params)
        self.assertEqual(
            set(params),
            {f"draft-{i}" for i in range(5)} | {f"nodraft-{i}" for i in range(5)},
        )
        # The out-of-window experiment's 999999s must not leak into medians.
        self.assertAlmostEqual(
            report.draft.median_implementing_to_verifying_seconds, 600.0
        )
        self.assertAlmostEqual(
            report.no_draft.median_implementing_to_verifying_seconds, 600.0
        )

    def test_seconds_function_excludes_unrequested_entity_ids(self):
        # Direct exercise of the reduced row set: activity rows exist for
        # three experiments, but only two ids are requested. The SQL filter
        # (not a Python-side check) must keep the third out of the result.
        self.fx.add_experiment("exp-a", 100, started_at=_ts(2),
                               implementing_seconds=60.0)
        self.fx.add_experiment("exp-b", 200, started_at=_ts(3),
                               implementing_seconds=120.0)
        self.fx.add_experiment("exp-c", 300, started_at=_ts(4),
                               implementing_seconds=999999.0)
        seconds = impact._implementing_to_verifying_seconds(
            self.fx.conn, {"exp-a", "exp-b"}
        )
        self.assertEqual(set(seconds), {"exp-a", "exp-b"})
        self.assertAlmostEqual(seconds["exp-a"], 60.0)
        self.assertAlmostEqual(seconds["exp-b"], 120.0)

    def test_empty_id_set_and_missing_table_return_empty(self):
        self.fx.add_experiment("exp-a", 100, started_at=_ts(2))
        self.assertEqual(
            impact._implementing_to_verifying_seconds(self.fx.conn, set()), {}
        )
        self.fx.drop_table("activity_log")
        self.assertEqual(
            impact._implementing_to_verifying_seconds(self.fx.conn, {"exp-a"}),
            {},
        )


class ChunkingTests(unittest.TestCase):
    """The IN-list is chunked under the parameter limit, results unchanged."""

    def setUp(self):
        self.fx = ImpactFixture(self)

    def _fill(self):
        _fill_arm(self.fx, "draft", 100, 7, handover=True, merged_count=4,
                  implementing_seconds=420.0)
        _fill_arm(self.fx, "nodraft", 200, 7, handover=False, merged_count=3,
                  implementing_seconds=600.0)

    def test_chunking_splits_the_in_list(self):
        self._fill()
        statements, patcher = _spy_on_activity_queries()
        # 14 arm ids with a chunk size of 3 -> 5 queries of 3,3,3,3,2 params.
        with mock.patch.object(impact, "_SQL_IN_CHUNK", 3), patcher:
            measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(len(statements), 5)
        self.assertEqual(
            [len(params) for _, params in statements], [3, 3, 3, 3, 2]
        )
        for sql, params in statements:
            self.assertIn("entity_id IN", sql)
            self.assertLessEqual(len(params), 3)
            # Placeholder count matches the bound parameter count.
            self.assertEqual(sql.count("?"), len(params))

    def test_chunked_and_single_query_reports_are_identical(self):
        self._fill()
        # Half-written history: an unparseable timestamp and a second
        # implementing->verifying pair that must not overwrite the first.
        self.fx.add_activity("draft-0", "not-a-timestamp", "verifying")
        self.fx.add_activity("draft-1", _ts(9), "implementing")
        self.fx.add_activity("draft-1", _ts(10), "verifying")
        baseline = measure(self.fx.conn, SINCE, UNTIL)
        with mock.patch.object(impact, "_SQL_IN_CHUNK", 2):
            chunked = measure(self.fx.conn, SINCE, UNTIL)
        with mock.patch.object(impact, "_SQL_IN_CHUNK", 1):
            single = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(baseline.to_dict(), chunked.to_dict())
        self.assertEqual(baseline.to_dict(), single.to_dict())
        # Spot-check the medians actually reflect the fixture.
        self.assertAlmostEqual(
            baseline.draft.median_implementing_to_verifying_seconds, 420.0
        )
        self.assertAlmostEqual(
            baseline.no_draft.median_implementing_to_verifying_seconds, 600.0
        )

    def test_default_chunk_size_stays_under_sqlite_parameter_limit(self):
        # SQLite allows 999 bound variables per statement before 3.32 and
        # 32766 after; the chunk size must stay under the older limit.
        self.assertLessEqual(impact._SQL_IN_CHUNK, 999)
        self.assertGreater(impact._SQL_IN_CHUNK, 0)


if __name__ == "__main__":
    unittest.main()
