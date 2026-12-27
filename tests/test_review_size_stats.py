"""#1207: a diff_too_large reason names the biggest files (path:+added/-removed)
so the planner splits along the real diff instead of blind.

Covers the per-file numstat parsing (binary entries included), the summary
sorting and its "(+N more)" tail, the reason text (prefix recognition and the
legacy text without files), and pre_review_check passing a measure hook's
per-file rows into the reason. No network, no git.
"""

from __future__ import annotations

import sqlite3
import unittest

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


class PaidReviewsBySizeTests(unittest.TestCase):
    """#1308: paid_reviews_by_size reads the experiment_logs size events."""

    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE TABLE experiment_logs (experiment_id TEXT, timestamp TEXT, "
            "event TEXT, diff_lines INTEGER)"
        )
        self.conn.executemany(
            "INSERT INTO experiment_logs VALUES (?, ?, ?, ?)",
            [
                ("e1", "2026-01-05T10:00:00+00:00", "pre_review_size_ok", 120),
                ("e2", "2026-01-05T11:00:00+00:00", "pre_review_size_ok", 340),
                ("e3", "2026-01-05T12:00:00+00:00", "pre_review_size_stop", 410),
                ("e4", "2026-01-04T23:59:59+00:00", "pre_review_size_ok", 500),
                ("e5", "2026-01-06T00:00:00+00:00", "pre_review_size_ok", 500),
                ("e6", "2026-01-05T13:00:00+00:00", "pre_review_size_ok", None),
                ("e3", "2026-01-05T13:10:00+00:00", "pre_review_size_stop", None),
                ("e3", "2026-01-05T13:20:00+00:00", "pre_review_size_stop", "bad"),
                ("e7", "2026-01-05T14:00:00+00:00", "review_completed", 999),
            ],
        )
        self.conn.commit()

    def tearDown(self):
        self.conn.close()

    def test_counts_and_half_open_window(self):
        result = rss.paid_reviews_by_size(
            self.conn, "2026-01-05T00:00:00+00:00", "2026-01-06T00:00:00+00:00",
        )
        self.assertEqual(result, {"paid_reviews_over": 1, "paid_reviews_under": 1,
                                  "size_stops": 3, "experiments": 4, "unparsed": 3})
        # since inclusive, until exclusive: e1 at since counts, e2 at until does not
        result = rss.paid_reviews_by_size(
            self.conn, "2026-01-05T10:00:00+00:00", "2026-01-05T11:00:00+00:00",
        )
        self.assertEqual(result["paid_reviews_under"], 1)
        self.assertEqual(result["paid_reviews_over"], 0)
        self.assertEqual(result["experiments"], 1)

    def test_retry_after_interrupted_read(self):
        def interrupt(cursor, row):
            if row[0] == "e2":
                raise sqlite3.OperationalError("interrupted")
            return row

        self.conn.row_factory = interrupt
        with self.assertRaisesRegex(sqlite3.OperationalError, "interrupted"):
            rss.paid_reviews_by_size(self.conn, None, None)
        self.conn.row_factory = None
        for _ in range(2):
            result = rss.paid_reviews_by_size(self.conn, None, None, threshold=340)
            self.assertEqual(result, {"paid_reviews_over": 2, "paid_reviews_under": 2,
                                      "size_stops": 3, "experiments": 6, "unparsed": 3})


if __name__ == "__main__":
    unittest.main()
