"""#1207: a diff_too_large reason names the biggest files (path:+added/-removed)
so the planner splits along the real diff instead of blind.

Covers the per-file numstat parsing (binary entries included), the summary
sorting and its "(+N more)" tail, the reason text (prefix recognition and the
legacy text without files), and pre_review_check passing a measure hook's
per-file rows into the reason. No network, no git.
"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from modules import review_size_stats as rss

NUMSTAT = "140\t0\ttests/test_x.py\n90\t3\tscripts/y.py\n-\t-\timage.png\n71\t0\tz.py\n"


class ParseNumstatFilesTests(unittest.TestCase):
    def test_per_file_rows_with_a_binary_entry(self):
        rows = rss.parse_numstat_files(NUMSTAT)
        self.assertEqual(
            rows,
            [
                ("tests/test_x.py", 140, 0),
                ("scripts/y.py", 90, 3),
                ("image.png", 0, 0),
                ("z.py", 71, 0),
            ],
        )
        # The rows decompose parse_numstat exactly, binary entry included:
        # same file count, same summed added/removed.
        size = rss.parse_numstat(NUMSTAT)
        self.assertEqual(size.files, len(rows))
        self.assertEqual(size.added, sum(added for _, added, _ in rows))
        self.assertEqual(size.removed, sum(removed for _, _, removed in rows))

    def test_empty_and_malformed_lines_are_ignored(self):
        self.assertEqual(rss.parse_numstat_files(""), [])
        self.assertEqual(rss.parse_numstat_files("\n garbage\n2\t2\tx\n"), [("x", 2, 2)])


class TopFilesSummaryTests(unittest.TestCase):
    def test_sorted_by_changed_lines_with_a_more_tail(self):
        files = [
            ("small.py", 1, 0),
            ("big.py", 140, 0),
            ("mid.py", 90, 3),
            ("tie_b.py", 5, 5),
            ("tie_a.py", 10, 0),
            ("tail1.py", 2, 2),
            ("tail2.py", 0, 3),
        ]
        self.assertEqual(
            rss.top_files_summary(files),
            "big.py:+140/-0, mid.py:+90/-3, tie_a.py:+10/-0, tie_b.py:+5/-5, "
            "tail1.py:+2/-2, (+2 more)",
        )

    def test_no_tail_within_the_limit_and_empty_input(self):
        files = [("a.py", 1, 0), ("b.py", 2, 0)]
        self.assertEqual(rss.top_files_summary(files), "b.py:+2/-0, a.py:+1/-0")
        self.assertEqual(rss.top_files_summary(files, limit=2), "b.py:+2/-0, a.py:+1/-0")
        self.assertEqual(rss.top_files_summary([]), "")


class ReasonTests(unittest.TestCase):
    def test_reason_with_files_names_the_biggest_and_keeps_the_prefix(self):
        reason = rss.pre_review_diff_too_large_reason(
            304, 300, files=rss.parse_numstat_files(NUMSTAT),
        )
        self.assertEqual(
            reason,
            "diff_too_large: 304 lines > 300; split the issue "
            "[biggest: tests/test_x.py:+140/-0, scripts/y.py:+90/-3, z.py:+71/-0, "
            "image.png:+0/-0]",
        )
        self.assertTrue(reason.startswith(rss.PRE_REVIEW_TOO_LARGE_PREFIX))
        self.assertTrue(rss.is_pre_review_size_stop(reason))
        self.assertTrue(rss.is_pre_review_size_stop(None, reason, ""))

    def test_reason_without_files_keeps_the_legacy_text(self):
        legacy = "diff_too_large: 301 lines > 300; split the issue"
        self.assertEqual(rss.pre_review_diff_too_large_reason(301, 300), legacy)
        self.assertEqual(rss.pre_review_diff_too_large_reason(301, 300, files=None), legacy)
        self.assertEqual(rss.pre_review_diff_too_large_reason(301, 300, files=[]), legacy)
        self.assertTrue(rss.is_pre_review_size_stop(legacy))


class PreReviewCheckFilesTests(unittest.TestCase):
    def test_a_tuple_measure_gives_a_reason_naming_the_biggest_file(self):
        def measure(worktree_path, base_sha):
            return rss.parse_numstat(NUMSTAT), rss.parse_numstat_files(NUMSTAT)

        check = rss.pre_review_check(".", "base", threshold=300, measure=measure)

        self.assertFalse(check.allowed)
        self.assertEqual(check.size, rss.DiffSize(4, 301, 3))
        self.assertTrue(check.reason.startswith(rss.PRE_REVIEW_TOO_LARGE_PREFIX))
        self.assertIn(
            "[biggest: tests/test_x.py:+140/-0, scripts/y.py:+90/-3, z.py:+71/-0, "
            "image.png:+0/-0]",
            check.reason,
        )

    def test_a_plain_diff_size_measure_keeps_the_legacy_reason(self):
        check = rss.pre_review_check(
            ".", "base", threshold=300, measure=lambda *_: rss.DiffSize(1, 301, 0),
        )
        self.assertEqual(check.reason, "diff_too_large: 301 lines > 300; split the issue")

    def test_an_under_threshold_tuple_measure_is_allowed(self):
        check = rss.pre_review_check(
            ".", "base", threshold=300,
            measure=lambda *_: (rss.DiffSize(1, 300, 0), [("a.py", 300, 0)]),
        )
        self.assertTrue(check.allowed)
        self.assertIsNone(check.reason)


class PreReviewSizeProbeTests(unittest.TestCase):
    def test_window_counts_paid_reviews_over_threshold_and_stops(self):
        db = str(Path(tempfile.mkdtemp(prefix="nexus-1183-probe-")) / "agent.db")
        conn = sqlite3.connect(db)
        conn.executescript(
            """
            CREATE TABLE experiments (id TEXT PRIMARY KEY, ended_at TEXT,
                error TEXT, diff_added INTEGER, diff_removed INTEGER);
            CREATE TABLE experiment_adoptions (experiment_id TEXT, ended_at TEXT, reason TEXT);
            CREATE TABLE verification_runs (experiment_id TEXT, ended_at TEXT, error TEXT);
            CREATE TABLE nexus_pr_reviews (experiment_id TEXT, reviewer TEXT,
                verdict TEXT, created_at TEXT);
            """
        )
        # e1: 250-line diff, reviewed inside the window; e2: 400 lines, reviewed
        # inside; e3: 400 lines, reviewed before the window; e4: no size, reviewed
        # inside; e5: unreviewed placeholder (no paid call).
        rows = [
            ("e1", "2026-12-20T10:00:00+00:00", None, 200, 50),
            ("e2", "2026-12-20T10:00:00+00:00", None, 300, 100),
            ("e3", "2026-12-01T10:00:00+00:00", None, 300, 100),
            ("e4", "2026-12-20T10:00:00+00:00", None, None, None),
            ("e5", "2026-12-20T10:00:00+00:00", None, 100, 100),
            ("e6", "2026-12-21T10:00:00+00:00",
             "diff_too_large: 574 lines > 300; split the issue", 500, 74),
        ]
        conn.executemany(
            "INSERT INTO experiments (id, ended_at, error, diff_added, diff_removed) "
            "VALUES (?, ?, ?, ?, ?)", rows)
        conn.executemany(
            "INSERT INTO nexus_pr_reviews VALUES (?, 'codex', ?, ?)",
            [("e1", "approve", "2026-12-20T11:00:00+00:00"),
             ("e2", "block", "2026-12-20T12:00:00+00:00"),
             ("e3", "approve", "2026-12-01T11:00:00+00:00"),
             ("e4", "approve", "2026-12-20T13:00:00+00:00"),
             ("e5", "unreviewed", "2026-12-20T14:00:00+00:00")])
        # e6 stops at verification; e7 stops at adoption (same window).
        conn.execute("INSERT INTO verification_runs VALUES ('e6', '2026-12-21T10:00:00+00:00', ?)",
                     ("diff_too_large: 574 lines > 300; split the issue",))
        conn.execute("INSERT INTO experiment_adoptions VALUES ('e7', '2026-12-22T10:00:00+00:00', ?)",
                     ("diff_too_large: 305 lines > 300; split the issue",))
        conn.execute("INSERT INTO experiment_adoptions VALUES ('e8', '2026-12-01T10:00:00+00:00', ?)",
                     ("diff_too_large: 900 lines > 300; split the issue",))
        conn.commit()
        conn.close()

        probe = rss.pre_review_size_probe(
            db, since="2026-12-15T00:00:00+00:00", until="2026-12-25T00:00:00+00:00")
        self.assertEqual(probe["paid_review_calls"], 3)
        self.assertEqual(probe["paid_reviews_over_threshold"], 1)
        self.assertEqual(probe["paid_reviews_unsized"], 1)
        self.assertEqual(probe["diff_too_large_stops"], 2)
        # An unbounded window also takes the old review and the old stop in.
        wide = rss.pre_review_size_probe(db)
        self.assertEqual(wide["paid_review_calls"], 4)
        self.assertEqual(wide["paid_reviews_over_threshold"], 2)
        self.assertEqual(wide["diff_too_large_stops"], 3)


if __name__ == "__main__":
    unittest.main()
