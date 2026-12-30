"""#1346 part 1: one compact table for the pure draft_skip_reason() (no wiring)."""

from datetime import date

import pytest

from modules.draft_eligibility import draft_skip_reason

TODAY = date(2026, 12, 29)
OPEN = {
    1313: "#1284 part 1: run the free pre-review replay from the idle tick",
    1317: "#1314 part 2 (probe): write the free prereview doc",
    1332: "Function-only probe: the local model writes one function body",
    1341: "#1332 part 1: pure blank_function() and insert_function()",
}
OPEN_NO_1313 = {n: t for n, t in OPEN.items() if n != 1313}


@pytest.mark.parametrize("title,body,today,open_issues,kwargs,expected", [
    # #1152: a step in ai-research-graph, not in the agent-lab worktree.
    ("ai-research-graph: attach the baseline to DISCOVERY.md",
     "Target: OpenEuroLLM/Taskboard#438.", TODAY, OPEN, {"eu_step": True}, "other_repo"),
    # #1339: a patch for lightly-train, marked as an external issue.
    ("lightly-train: enter autocast in the training step",
     "External issue (owner 2026-12-23): patch in our own checkout.",
     TODAY, OPEN, {"external": True}, "other_repo"),
    # #1338: the data is complete only on 2027-01-11.
    ("#1328 part 2 (probe, not before 2027-01-11): add the days after #1305",
     "Do not start before 2027-01-11.", TODAY, OPEN, {}, "not_before"),
    # #1317: waits for #1313, which is still open.
    ("#1314 part 2 (probe): write the free prereview doc",
     "Run this only after #1313 is merged.", TODAY, OPEN, {}, "waits_for"),
    # 'part N' resolves through the parent in the title and the open titles.
    ("#1332 part 3: resumable runner", "Run only after part 1 is merged.",
     TODAY, OPEN, {}, "waits_for"),
    # Measurement-only: no code change, deliverable under docs/measurements/.
    ("Timing error record", "No code change. Deliverable: docs/measurements/1305.md",
     TODAY, OPEN, {}, "measurement_only"),
    # #1332: split into parts; #1341 is open as '#1332 part 1: ...'.
    ("Function-only probe: the local model writes one function body",
     "Add modules/local_function_fill.py.", TODAY, OPEN,
     {"issue_number": 1332}, "split_parent"),
    # #1341: a pure function with its own test, draftable in agent-lab.
    ("#1332 part 1: pure blank_function() and insert_function()",
     "Add modules/local_function_fill.py with two pure functions.",
     TODAY, OPEN, {"issue_number": 1341}, None),
    # A date equal to today or in the past is not a skip.
    ("Probe (not before 2027-01-11): run the report",
     "Do not start before 2027-01-11.", date(2027, 1, 11), OPEN, {}, None),
    ("Probe (not before 2027-01-11): run the report",
     "Do not start before 2027-01-11.", date(2027, 1, 12), OPEN, {}, None),
    # A closed dependency (#1313 is not open) does not skip.
    ("#1314 part 2 (probe): write the free prereview doc",
     "Run this only after #1313 is merged.", TODAY, OPEN_NO_1313, {}, None),
    # An unresolvable 'part N' does not skip: the wait may be over.
    ("#1332 part 3: resumable runner", "Run only after part 2 is merged.",
     TODAY, OPEN, {}, None),
    # open_issues=None: the list rules stay quiet, the text rules still fire.
    ("ai-research-graph: attach the baseline", "Target: Taskboard#438.",
     TODAY, None, {"eu_step": True}, "other_repo"),
    ("Probe (not before 2027-01-11): run the report",
     "Do not start before 2027-01-11.", TODAY, None, {}, "not_before"),
    ("Timing error record", "No code change. Deliverable: docs/measurements/1305.md",
     TODAY, None, {}, "measurement_only"),
    ("#1314 part 2 (probe): write the free prereview doc",
     "Run this only after #1313 is merged.", TODAY, None, {}, None),
])
def test_draft_skip_reason(title, body, today, open_issues, kwargs, expected):
    assert draft_skip_reason(title, body, today, open_issues, **kwargs) == expected
