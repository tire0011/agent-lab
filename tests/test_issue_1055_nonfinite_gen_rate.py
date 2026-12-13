"""Review follow-up for #999 (#1055): non-finite generation tok/s.

The claude review of #1054 found that ``ten_percent_rule`` in
``modules/nice_knob_bench.py`` calls ``Fraction(str(v))`` on the bench
samples, which raises ValueError when a bench reports a non-finite tok/s
value (nan or inf) - the old float path would not have crashed there. The
rule now guards the means before the exact-decimal comparison: if the
baseline or candidate generation tok/s mean is non-finite, the verdict has
keep=False, gen_improvement=None and an ``unknown`` note, and the existing
10 %-boundary precision logic for finite values is unchanged.

Covered here: nan on the baseline, nan on the candidate, inf on either
side, a single non-finite run poisoning a mean, and the finite boundary
behavior still intact.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.nice_knob_bench import (  # noqa: E402
    RunSample,
    SettingSummary,
    ten_percent_rule,
)
from tests.test_issue_986_nice_measurement import bench_doc, samples  # noqa: E402


def summary_with(nice, out_tps):
    return SettingSummary.from_samples(nice, samples(nice, out_tps))


class NonFiniteGenerationRateTests(unittest.TestCase):
    def test_nan_baseline_cannot_keep(self):
        verdict = ten_percent_rule(summary_with(0, [float("nan")] * 3),
                                   summary_with(-5, [3.5] * 3))
        self.assertFalse(verdict.keep)
        self.assertIsNone(verdict.gen_improvement)
        self.assertEqual(verdict.winner_nice, 0)
        self.assertTrue(any("non-finite" in u for u in verdict.unknown))

    def test_nan_candidate_cannot_keep(self):
        verdict = ten_percent_rule(summary_with(0, [3.0] * 3),
                                   summary_with(-5, [float("nan")] * 3))
        self.assertFalse(verdict.keep)
        self.assertIsNone(verdict.gen_improvement)
        self.assertTrue(any("non-finite" in u for u in verdict.unknown))

    def test_inf_baseline_cannot_keep(self):
        verdict = ten_percent_rule(summary_with(0, [float("inf")] * 3),
                                   summary_with(-5, [3.5] * 3))
        self.assertFalse(verdict.keep)
        self.assertIsNone(verdict.gen_improvement)
        self.assertTrue(any("non-finite" in u for u in verdict.unknown))

    def test_inf_candidate_cannot_keep(self):
        verdict = ten_percent_rule(summary_with(0, [3.0] * 3),
                                   summary_with(-5, [float("inf")] * 3))
        self.assertFalse(verdict.keep)
        self.assertIsNone(verdict.gen_improvement)
        self.assertTrue(any("non-finite" in u for u in verdict.unknown))

    def test_one_non_finite_run_poisons_the_mean(self):
        verdict = ten_percent_rule(summary_with(0, [3.0] * 3),
                                   summary_with(-5, [3.5, float("nan"), 3.6]))
        self.assertFalse(verdict.keep)
        self.assertIsNone(verdict.gen_improvement)
        self.assertTrue(any("non-finite" in u for u in verdict.unknown))

    def test_negative_inf_candidate_cannot_keep(self):
        verdict = ten_percent_rule(summary_with(0, [3.0] * 3),
                                   summary_with(-5, [float("-inf")] * 3))
        self.assertFalse(verdict.keep)
        self.assertIsNone(verdict.gen_improvement)
        self.assertTrue(any("non-finite" in u for u in verdict.unknown))

    def test_finite_boundary_behavior_is_unchanged(self):
        # Exactly +10 % still reverts (strict boundary), +10 % plus a hair
        # still keeps: the Fraction precision path is preserved.
        self.assertFalse(ten_percent_rule(summary_with(0, [3.0] * 3),
                                          summary_with(-5, [3.3] * 3)).keep)
        self.assertTrue(ten_percent_rule(summary_with(0, [1.0] * 3),
                                         summary_with(-5, [1.1000000001] * 3)).keep)

    def test_missing_generation_rate_still_reports_missing_not_non_finite(self):
        base = SettingSummary.from_samples(0, [RunSample.from_bench_json({"summary": {"all": {}}})])
        verdict = ten_percent_rule(base, summary_with(-5, [3.5] * 3))
        self.assertFalse(verdict.keep)
        self.assertTrue(any("missing or zero" in u for u in verdict.unknown))
        self.assertFalse(any("non-finite" in u for u in verdict.unknown))


if __name__ == "__main__":
    unittest.main()
