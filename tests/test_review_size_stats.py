"""#1207: a diff_too_large reason names the biggest files (path:+added/-removed)
so the planner splits along the real diff instead of blind.

Covers the per-file numstat parsing (binary entries included), the summary
sorting and its "(+N more)" tail, the reason text (prefix recognition and the
legacy text without files), and pre_review_check passing a measure hook's
per-file rows into the reason. No network, no git.
"""

from __future__ import annotations

import json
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


def _ev(exp, ts, event, message="", **extra):
    return json.dumps({"timestamp": ts, "experiment_id": exp, "event": event,
                       "message": message, **extra}) + "\n"


class PreReviewSizeEventsTests(unittest.TestCase):
    """#1183: counts come from the logged events, read-only."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="nexus-1183-"))

    def write(self, name, *lines):
        (self.dir / name).write_text("".join(lines), encoding="utf-8")

    def test_window_counts_paid_reviews_and_stops(self):
        ok_big = _ev("e2", "2026-12-24T10:00:00.000Z", "pre_review_size_ok", diff_lines=420)
        self.write("e1.jsonl",
                   _ev("e1", "2026-12-24T09:00:00.000Z", "pre_review_size_ok", diff_lines=250),
                   _ev("e1", "2026-12-24T09:01:00.000Z", "review_started"))
        # e2: one over-threshold paid review, also present in a copied rotation part.
        self.write("e2.jsonl", ok_big)
        self.write("e2-1.jsonl", ok_big)
        self.write("e3.jsonl",
                   _ev("e3", "2026-12-24T11:00:00.000Z", "pre_review_size_ok", "check is off"),
                   _ev("e3", "2026-12-24T12:00:00.000Z", "pre_review_size_stop",
                       "diff_too_large: 574 lines > 300", diff_lines=574),
                   _ev("e3", "2026-12-24T13:00:00.000Z", "pre_review_size_stop",
                       "diff_unmeasured: git failed"),
                   _ev("e3", "2026-12-24T14:00:00.000Z", "pre_review_diff_too_large",
                       "diff_too_large: 900 lines > 300", diff_lines=900),
                   _ev("e3", "2026-12-01T10:00:00.000Z", "pre_review_size_ok", diff_lines=999))
        # A crash mid-write leaves a torn last line; the rest still counts.
        self.write("e4.jsonl",
                   _ev("e4", "2026-12-24T15:00:00.000Z", "pre_review_size_ok", diff_lines=301),
                   '{"timestamp": "2026-12-24T16:00:00.000Z", "event": "pre_review_size_ok", "diff_')
        before = {p.name: p.read_bytes() for p in self.dir.iterdir()}
        args = dict(since="2026-12-23T00:37:21+00:00", until="2026-12-26T00:00:00+00:00")
        result = rss.pre_review_size_events(self.dir, **args)
        self.assertEqual(result, {
            "threshold": 300, "paid_reviews": 4, "paid_reviews_over_threshold": 2,
            "paid_reviews_unsized": 1, "diff_too_large_stops": 2, "unparsed_lines": 1,
            "over_threshold_experiments": ["e2", "e4"],
        })
        # Run twice: same numbers, log files untouched.
        self.assertEqual(rss.pre_review_size_events(self.dir, **args), result)
        self.assertEqual({p.name: p.read_bytes() for p in self.dir.iterdir()}, before)
        self.assertEqual(rss.pre_review_size_events(self.dir)["paid_reviews_over_threshold"], 3)

    def test_missing_log_dir_is_empty_but_read_errors_and_bad_bounds_raise(self):
        empty = rss.pre_review_size_events(self.dir / "absent")
        self.assertEqual((empty["paid_reviews"], empty["diff_too_large_stops"]), (0, 0))
        with self.assertRaises(ValueError):
            rss.pre_review_size_events(self.dir, since="yesterday")
        (self.dir / "broken.jsonl").mkdir()
        with self.assertRaises(OSError):
            rss.pre_review_size_events(self.dir)


class SizeVsVerdictReadErrorTests(unittest.TestCase):
    def test_only_missing_tables_read_as_empty(self):
        db = str(Path(tempfile.mkdtemp(prefix="nexus-1183-db-")) / "agent.db")
        self.assertEqual(rss.size_vs_verdict(db, 14)["sized"], 0)
        conn = sqlite3.connect(db)
        conn.execute("CREATE TABLE experiments (id TEXT)")
        conn.execute("CREATE TABLE experiment_adoptions (experiment_id TEXT)")
        conn.commit()
        with self.assertRaises(sqlite3.OperationalError):
            rss.size_vs_verdict(conn, 14)  # schema without the columns
        locker = sqlite3.connect(db)
        locker.execute("BEGIN EXCLUSIVE")
        try:
            with self.assertRaises(sqlite3.OperationalError):
                rss.size_vs_verdict(sqlite3.connect(db, timeout=0), 14)
        finally:
            locker.rollback()
            locker.close()
            conn.close()


if __name__ == "__main__":
    unittest.main()
