"""#1230: a "reuse the code from branch X" note must not become a branch directive.

The #1225 split part named its parent's branch twice - "Reuse the logic from
branch `nexus/1214-...`" and the #1216 prior-code note "(stopped only on
size):** branch `nexus/1214-...`" - and both phrases matched
``_BRANCH_TARGET_RES``, so the part ran on the parent's branch and inherited
its whole diff. Pure parsing tests; no network, no database.
"""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules.review_size_stats import prior_code_note
from modules.work_directives import parse_work_directives

# The full body of #1225 (part 1 of #1214) that hit the bug.
_ISSUE_1225_BODY = (
    "Reuse the logic from branch `nexus/1214-1184-part-b-probe-scripts-diff-forecast-backtest` "
    "(scripts/diff_forecast_backtest.py, 227 lines). Move only the pure part into "
    "modules/review_size_stats.py as `backtest(rows, threshold=300) -> dict`. rows are "
    "(experiment_id, ended_at, body, real_lines), sorted by time. For each row it calls "
    "forecast_diff_lines with only the earlier rows as history, and returns tp/fp/fn/tn, "
    "precision, recall (None when the denominator is 0) and median_abs_error. No DB, no CLI. "
    "**Test:** one test with 4 hand-made rows checks the counts and that a row never sees its "
    "own history or later history. Keep the whole diff under 150 lines.\n"
    "\n"
    "**Earlier attempt's code (stopped only on size):** branch "
    "`nexus/1214-1184-part-b-probe-scripts-diff-forecast-backtest`, PR #1220. Start from it: "
    "`git diff origin/main...origin/nexus/1214-1184-part-b-probe-scripts-diff-forecast-backtest "
    "-- scripts/diff_forecast_backtest.py`, keep only what this part asks for, and cut the rest.\n"
    "\n"
    "---\n"
    "Part 1 of 2 of #1214, split by the Nexus planning step: Near misses at 305 and 315 lines "
    "threw away working paid code. A free local trim pass that keeps every test and check "
    "(owner rule) would save that code and the extra paid starts a split costs, and the change "
    "needs no paid call itself.\n"
    "<!-- nexus-split-depth: 2 -->"
)


class SplitPartFreshBranchTests(unittest.TestCase):
    def test_issue_1225_body_carries_no_branch_directive(self):
        self.assertIsNone(parse_work_directives(_ISSUE_1225_BODY).branch_name)

    def test_prior_code_note_carries_no_branch_directive(self):
        note = prior_code_note("nexus/1-x", 2, ["a.py"])
        self.assertIsNone(parse_work_directives(note).branch_name)

    def test_real_branch_directives_still_parse(self):
        self.assertEqual(
            parse_work_directives("use branch nexus/1-x").branch_name, "nexus/1-x"
        )
        self.assertEqual(
            parse_work_directives("branch: nexus/1-x").branch_name, "nexus/1-x"
        )
        self.assertEqual(
            parse_work_directives("continue on branch nexus/1-x").branch_name, "nexus/1-x"
        )

    def test_a_read_only_reference_does_not_hide_a_later_real_directive(self):
        directives = parse_work_directives(
            "Reuse the logic from branch `nexus/1-x`. Then continue on branch nexus/2-y."
        )
        self.assertEqual(directives.branch_name, "nexus/2-y")


if __name__ == "__main__":
    unittest.main()
