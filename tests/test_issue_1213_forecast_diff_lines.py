"""#1213 (part A of #1184): pure deterministic forecast_diff_lines(issue_body, history).

Covers feature extraction on three fixture bodies (backticked names, change
items, explicit cap), the history median for overlapping files, a cap that
lowers the forecast, and the per-item fallback on empty history. No model,
no DB, not wired in anywhere.
"""

from __future__ import annotations

import unittest

from modules import review_size_stats as rss

FIXTURE_A = (
    "Add `forecast_diff_lines` to `modules/review_size_stats.py` and keep "
    "`forecast_diff_lines` pure.\n"
    "\n"
    "1. Extract the backticked names.\n"
    "2. Count the change items.\n"
    "3. Read the history median.\n"
)
FIXTURE_B = (
    "Keep the change small:\n"
    "- add `parse_numstat_files` in `modules/review_size_stats.py`\n"
    "- cover it in `tests/test_review_size_stats.py`\n"
)
FIXTURE_C = (
    "Refactor the planner.\n"
    "The diff must stay at most 80 lines.\n"
)


class FeatureExtractionTests(unittest.TestCase):
    def test_fixture_a_numbered_items_and_distinct_names(self):
        self.assertEqual(
            rss.backticked_names(FIXTURE_A),
            ["forecast_diff_lines", "modules/review_size_stats.py"],
        )
        self.assertEqual(rss.count_change_items(FIXTURE_A), 3)
        self.assertIsNone(rss.explicit_line_cap(FIXTURE_A))

    def test_fixture_b_bulleted_items(self):
        self.assertEqual(
            rss.backticked_names(FIXTURE_B),
            ["parse_numstat_files", "modules/review_size_stats.py",
             "tests/test_review_size_stats.py"],
        )
        self.assertEqual(rss.count_change_items(FIXTURE_B), 2)
        self.assertIsNone(rss.explicit_line_cap(FIXTURE_B))

    def test_fixture_c_plain_prose_with_a_cap(self):
        self.assertEqual(rss.backticked_names(FIXTURE_C), [])
        self.assertEqual(rss.count_change_items(FIXTURE_C), 0)
        self.assertEqual(rss.explicit_line_cap(FIXTURE_C), 80)

    def test_cap_wordings(self):
        self.assertEqual(rss.explicit_line_cap("tests kept to 30 lines"), 30)
        self.assertEqual(rss.explicit_line_cap("at most 45 lines"), 45)
        self.assertEqual(rss.explicit_line_cap("a 60-line cap"), 60)
        self.assertIsNone(rss.explicit_line_cap("about 300 lines in total"))


class ForecastTests(unittest.TestCase):
    def test_history_median_of_overlapping_files_only(self):
        history = [
            (["modules/review_size_stats.py"], 100),
            (["modules/unrelated.py"], 999),
            (["modules/review_size_stats.py", "tests/test_review_size_stats.py"], 200),
            (["tests/test_review_size_stats.py"], 300),
        ]
        forecast = rss.forecast_diff_lines(FIXTURE_B, history)
        self.assertEqual(forecast.lines, 200)  # median of 100, 200, 300; 999 excluded
        self.assertIn("history median", forecast.basis)

    def test_basename_overlap_matches_history(self):
        history = [(["modules/review_size_stats.py"], 100), (["modules/other.py"], 50)]
        forecast = rss.forecast_diff_lines("Touch `review_size_stats.py` only.\n", history)
        self.assertEqual(forecast.lines, 100)
        self.assertIn("history median", forecast.basis)

    def test_explicit_cap_lowers_the_forecast(self):
        items = "".join(f"{n}. item {n}\n" for n in range(1, 6))
        self.assertEqual(rss.forecast_diff_lines(items, []).lines, 300)
        capped = rss.forecast_diff_lines(items + "at most 120 lines\n", [])
        self.assertEqual(capped.lines, 120)
        self.assertIn("explicit cap", capped.basis)
        # A cap above the estimate does not raise it.
        high = rss.forecast_diff_lines("1. item\nat most 500 lines\n", [])
        self.assertEqual(high.lines, 60)
        self.assertIn("per-item", high.basis)

    def test_empty_history_falls_back_to_a_per_item_estimate(self):
        forecast = rss.forecast_diff_lines(FIXTURE_A, [])
        self.assertEqual(forecast.lines, 3 * rss.FORECAST_LINES_PER_ITEM)
        self.assertIn("per-item estimate", forecast.basis)
        # No backticked names means no history match, even with history present.
        plain = rss.forecast_diff_lines(FIXTURE_C, [(["modules/x.py"], 10)])
        self.assertEqual(plain.lines, rss.FORECAST_LINES_PER_ITEM)
        self.assertIn("per-item estimate", plain.basis)


if __name__ == "__main__":
    unittest.main()
