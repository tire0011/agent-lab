"""#1225 (part 1 of #1214): pure backtest(rows) over 4 hand-made rows.

The expected counts pin the no-leak rule: e2 would flip FN->TP if it saw its
own row (median of 100, 800 = 450 > 300), and e1 would flip TN->FP if it saw
the later e2/e4 rows (median of 800, 1000 = 900 > 300 vs real 100).
"""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest import mock

from modules import review_size_stats as rss


def _ts(day: int) -> datetime:
    return datetime(2026, 1, day, 1, tzinfo=timezone.utc)


# (experiment_id, ended_at, body, real_lines), sorted by ended_at.
ROWS = [
    ("e1", _ts(1), "Touch `modules/a.py`.\n1. item\n", 100),
    ("e2", _ts(2), "Touch `modules/a.py` again.\n1. item\n", 800),
    ("e3", _ts(3), "Add `modules/b.py`.\n1. one\n2. two\n3. three\n4. four\n5. five\n6. six\n", 350),
    ("e4", _ts(4), "Touch `modules/a.py` once more.\n1. item\n", 1000),
]


class BacktestTest(unittest.TestCase):
    def test_counts_and_no_self_or_later_history(self) -> None:
        report = rss.backtest(ROWS)
        # e1: no history -> 1 item x 60 = 60 vs 100 (TN); e2: history [e1] ->
        # median [100] = 100 vs 800 (FN); e3: no `modules/b.py` in the history
        # -> 6 items x 60 = 360 vs 350 (TP); e4: history [e1, e2, e3] -> median
        # of 100, 800 = 450 vs 1000 (TP).
        self.assertEqual((report["tp"], report["fp"], report["fn"], report["tn"]),
                         (2, 0, 1, 1))
        self.assertEqual(report["precision"], 1.0)  # 2 / (2 + 0)
        self.assertAlmostEqual(report["recall"], 2 / 3)  # 2 / (2 + 1)
        self.assertEqual(report["median_abs_error"], 295.0)  # of 40, 700, 10, 550
        # The caller's order must not matter: sorted by ended_at inside.
        self.assertEqual(rss.backtest(list(reversed(ROWS))), report)
        # Direct check: each row's history is exactly the earlier rows' lines.
        seen: list[list[int]] = []
        real = rss.forecast_diff_lines
        with mock.patch.object(rss, "forecast_diff_lines",
                               side_effect=lambda b, h: seen.append([x[1] for x in h]) or real(b, h)):
            rss.backtest(ROWS)
        self.assertEqual(seen, [[], [100], [100, 800], [100, 800, 350]])

    def test_empty_rows_have_none_ratios(self) -> None:
        report = rss.backtest([])
        self.assertEqual((report["tp"], report["fp"], report["fn"], report["tn"]),
                         (0, 0, 0, 0))
        self.assertIsNone(report["precision"])
        self.assertIsNone(report["recall"])
        self.assertIsNone(report["median_abs_error"])


if __name__ == "__main__":
    unittest.main()
