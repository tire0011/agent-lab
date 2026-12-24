"""#1219 (review follow-up for #1213): span classification and median rounding.

_classify_span must not classify whitespace-free prose with a separator
(`and/or`, `input/output`) as a file path while genuine paths still classify,
and forecast_diff_lines rounds an even-count .5 median to the nearest integer
(half up) instead of truncating down.
"""

from __future__ import annotations

import unittest

from modules import review_size_stats as rss


class SpanClassificationTests(unittest.TestCase):
    def test_separator_prose_is_not_a_file_path(self):
        for span in ("and/or", "input/output", "read/write", "triage\\escalate"):
            self.assertIsNone(rss._classify_span(span), span)
        body = ("Handle `and/or` and `input/output` in "
                "`modules/review_size_stats.py`.\n")
        self.assertEqual(rss.backticked_files(body), ["modules/review_size_stats.py"])
        self.assertEqual(rss.backticked_names(body), ["modules/review_size_stats.py"])

    def test_genuine_paths_still_classify_as_files(self):
        for span in ("modules/review_size_stats.py", "tests/test_review_size_stats.py",
                     "src/core/engine.py", "./scripts/x.py", "../up.py",
                     "/abs/path.py", "~/x/y.py", "C:\\repo\\file.py",
                     "configs\\prod.yaml"):
            self.assertEqual(rss._classify_span(span), ("file", span), span)

    def test_prose_span_does_not_match_history(self):
        # Old code classified `and/or` as the file path "and/or", so a history
        # row naming it matched and drove the forecast (#1219).
        body = "Support `and/or` in the parser.\n1. item\n"
        forecast = rss.forecast_diff_lines(body, [(["and/or"], 500)])
        self.assertEqual(forecast.lines, rss.FORECAST_LINES_PER_ITEM)
        self.assertIn("per-item", forecast.basis)


class MedianRoundingTests(unittest.TestCase):
    BODY = "Touch `modules/review_size_stats.py` only.\n"

    def test_even_count_half_median_rounds_half_up(self):
        history = [(["modules/review_size_stats.py"], 100),
                   (["modules/review_size_stats.py"], 201)]
        forecast = rss.forecast_diff_lines(self.BODY, history)
        self.assertEqual(forecast.lines, 151)  # median 150.5 -> 151, not 150
        self.assertIn("history median", forecast.basis)

    def test_odd_count_median_is_unchanged(self):
        history = [(["modules/review_size_stats.py"], 100),
                   (["modules/review_size_stats.py"], 200),
                   (["modules/review_size_stats.py"], 300)]
        self.assertEqual(rss.forecast_diff_lines(self.BODY, history).lines, 200)

    def test_even_count_whole_median_is_unchanged(self):
        history = [(["modules/review_size_stats.py"], 100),
                   (["modules/review_size_stats.py"], 200)]
        self.assertEqual(rss.forecast_diff_lines(self.BODY, history).lines, 150)


if __name__ == "__main__":
    unittest.main()
