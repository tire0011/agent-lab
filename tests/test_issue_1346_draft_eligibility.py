"""#1346: draft eligibility; fixtures are shortened real issue texts (no network, no model)."""

import os
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from modules import local_draft
from modules.draft_eligibility import draft_skip_reason
from modules.nexus_initiative import Candidate, KIND_ISSUE, NexusInitiativeService

TODAY = date(2026, 12, 29)

# #1152: a change in ai-research-graph, not in the agent-lab worktree.
TITLE_1152 = ("ai-research-graph: attach the stated baseline to each reported ±% value "
              "in DISCOVERY.md (Taskboard #438)")
BODY_1152 = ("**What decision is pending.** DISCOVERY.md marks OpenEuroLLM/Taskboard#438 as a "
             "stale assignment. The metric line now shows `−14 % [c1]` and `+4 % [c2]`.")

# #1339: a patch for lightly-train, marked as an external issue.
TITLE_1339 = "lightly-train: enter autocast in the training step when precision is bf16-mixed"
BODY_1339 = ("Target: `lightly-ai/lightly-train#1040`\n\n---\nExternal issue (owner 2026-12-23): "
             "Nexus prepares a patch in its own checkout.")

# #1338: data complete only on 2027-01-11.
TITLE_1338 = ("#1328 part 2 (probe, not before 2027-01-11): add the 14 days after #1305 "
              "to the timing-error record and decide")
BODY_1338 = ("Do not start before 2027-01-11, and only after part 1 is merged. No code change "
             "and no model call.\n\n**Deliverable:** In `docs/measurements/1305_timing_errors.md`, "
             "replace the section 'After #1305'.")

# #1317: waits for #1313 (and its own part 1) and needs the production snapshot.
TITLE_1317 = ("#1314 part 2 (probe): write docs/measurements/1284_free_prereview.md "
              "from the stored replay and post the decision")
BODY_1317 = ("Run this only after part 1 and #1313 are merged and `service_settings."
             "prereview_probe_last` shows every model as `done`. If the key is missing, do not "
             "start; comment the progress on #1284 once.\n\nMake no model call.")
OPEN_1317 = [
    {"number": 1313, "title": "#1284 part 1: run the free pre-review replay from the idle tick"},
    {"number": 1317, "title": TITLE_1317},
    {"number": 1284, "title": "Outlook: Trial Mistral 5 Nano API as a low-cost reviewer"},
]

# #1332: split into part issues (#1341 is open as '#1332 part 1: ...').
TITLE_1332 = ("Function-only probe: the local model writes just one function body "
              "(no diff, no SEARCH/REPLACE) and code inserts it")
BODY_1332 = ("**Why:** My local model does not produce usable code in the current setup.\n"
             "- The last 12 local drafts (ids 126 to 137, 2026-12-28) gave 0 stored diffs.\n\n"
             "**Change (a probe, no change to drafts or paid runs):** Add "
             "`modules/local_function_fill.py` with `blank_function` and `insert_function`.")
TITLE_1341 = ("#1332 part 1: pure blank_function() and insert_function() in "
              "modules/local_function_fill.py, no model call")
OPEN_1332 = [
    {"number": 1332, "title": TITLE_1332},
    {"number": 1341, "title": TITLE_1341},
    {"number": 1352, "title": "WIP: #1332 part 3: resumable runner that does one function case"},
]

# #1341: a pure function with its own test, draftable in agent-lab.
BODY_1341 = ("**Change:** add `modules/local_function_fill.py` with two pure functions, "
             "standard library only: `blank_function(source, name)` and `insert_function(...)`.\n\n"
             "**Tests (no network, no model):** blanking keeps every byte outside the body.")


class DraftSkipReasonTests(unittest.TestCase):
    def test_other_repo_fixtures(self):
        self.assertEqual(draft_skip_reason(TITLE_1152, BODY_1152, TODAY, []), "other_repo")
        self.assertEqual(draft_skip_reason(TITLE_1339, BODY_1339, TODAY, []), "other_repo")

    def test_1338_not_before(self):
        self.assertEqual(draft_skip_reason(TITLE_1338, BODY_1338, TODAY, []), "not_before")

    def test_1317_waits_for(self):
        self.assertEqual(
            draft_skip_reason(TITLE_1317, BODY_1317, TODAY, OPEN_1317, issue_number=1317),
            "waits_for")

    def test_1332_split_parent(self):
        self.assertEqual(
            draft_skip_reason(TITLE_1332, BODY_1332, TODAY, OPEN_1332, issue_number=1332),
            "split_parent")

    def test_split_parent_by_unique_title_only(self):
        self.assertEqual(draft_skip_reason(TITLE_1332, BODY_1332, TODAY, OPEN_1332),
                         "split_parent")
        ambiguous = OPEN_1332 + [{"number": 99, "title": TITLE_1332}]
        self.assertIsNone(draft_skip_reason(TITLE_1332, BODY_1332, TODAY, ambiguous))

    def test_part_resolution_requires_exact_number_and_parent(self):
        body = "Only after part 1 is merged."
        title = "#1332 part 3: runner"
        self.assertEqual(draft_skip_reason(title, body, TODAY, OPEN_1332), "waits_for")
        others = [{"number": 41, "title": "#1332 part 10: unrelated"},
                  {"number": 42, "title": "#123 part 1: unrelated"}]
        self.assertIsNone(draft_skip_reason(title, body, TODAY, others))
        self.assertIsNone(draft_skip_reason(title, "Only after #1313 closes.", TODAY, others))

    def test_measurement_only_and_mixed_outputs(self):
        body = "Make no model call. Write docs/measurements/report.md"
        self.assertEqual(draft_skip_reason("", body, TODAY, []), "measurement_only")
        self.assertIsNone(draft_skip_reason("", body + " and modules/report.py", TODAY, []))
        self.assertEqual(draft_skip_reason(TITLE_1338, BODY_1338, date(2027, 1, 11), []),
                         "measurement_only")

    def test_date_window_and_multiple_dates(self):
        future = "not before 2027-01-11"
        self.assertIsNone(draft_skip_reason("", " " * 600 + future, TODAY, []))
        self.assertEqual(draft_skip_reason("not before 2026-02-31", future, TODAY, []),
                         "not_before")

    def test_1341_returns_none(self):
        self.assertIsNone(
            draft_skip_reason(TITLE_1341, BODY_1341, TODAY, OPEN_1332, issue_number=1341))

    def test_not_before_date_equal_or_past_returns_none(self):
        title = "Probe (not before 2027-01-11): run the timing error report for the window"
        body = "Do not start before 2027-01-11. If this is picked earlier, stop."
        self.assertEqual(draft_skip_reason(title, body, date(2027, 1, 10), []), "not_before")
        self.assertIsNone(draft_skip_reason(title, body, date(2027, 1, 11), []))
        self.assertIsNone(draft_skip_reason(title, body, date(2027, 1, 12), []))

    def test_waits_for_unresolved_part_returns_none(self):
        # 'part 2' cannot be resolved through the open titles: no skip.
        title = "#1332 part 3: resumable runner that does one function case per call"
        body = "Run this only after part 2 is merged. If part 2 is not merged, stop."
        open_issues = [{"number": 1343, "title": title}, {"number": 1332, "title": TITLE_1332}]
        self.assertIsNone(draft_skip_reason(title, body, TODAY, open_issues, issue_number=1343))


class MaybeStartLocalDraftTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="nexus-draft-eligibility-")
        self.addCleanup(self._tmp.cleanup)
        self.db_path = str(Path(self._tmp.name) / "agent.db")

    def _run(self, candidates, issues, env=None):
        svc = NexusInitiativeService(db_path=self.db_path,
                                     experiment_service=SimpleNamespace(),
                                     issue_lister=None if issues is None else lambda: issues)
        self.addCleanup(svc.close)
        with patch.object(svc, "_issue_candidates", return_value=candidates), \
                patch.object(local_draft, "enabled", return_value=True), \
                patch.object(local_draft, "has_draft", return_value=False), \
                patch.object(local_draft, "draft_next", return_value=True) as draft_next, \
                patch("modules.gate_preflight.main_sha", return_value="abcdef123456"), \
                patch("modules.nexus_initiative._utcnow",
                      return_value=datetime(2026, 12, 29, tzinfo=timezone.utc)), \
                patch.dict(os.environ, env or {}):
            started = svc._maybe_start_local_draft()
        return started, draft_next

    def _pair(self):
        candidates = [
            Candidate(KIND_ISSUE, "1338", TITLE_1338, "r", payload={"body": BODY_1338}),
            Candidate(KIND_ISSUE, "1341", TITLE_1341, "r", payload={"body": BODY_1341}),
        ]
        issues = [{"number": 1338, "title": TITLE_1338}, {"number": 1341, "title": TITLE_1341}]
        return candidates, issues

    def test_skip_goes_on_to_the_next_candidate(self):
        started, draft_next = self._run(*self._pair())
        self.assertTrue(started)
        # draft_next is the only writer of local_drafts rows: the skipped
        # issue never gets one, the next candidate gets the tick.
        draft_next.assert_called_once()
        self.assertEqual(draft_next.call_args[0][0].ref, "1341")
        # No candidate left: False, and no draft (no local_drafts row) at all.
        candidates, issues = self._pair()
        candidates[1] = Candidate(KIND_ISSUE, "1152", TITLE_1152, "r", payload={"body": BODY_1152})
        issues[1] = {"number": 1152, "title": TITLE_1152}
        started, draft_next = self._run(candidates, issues)
        self.assertFalse(started)
        draft_next.assert_not_called()

    def test_env_flag_turns_the_filter_off(self):
        started, draft_next = self._run(*self._pair(), env={"NEXUS_DRAFT_ELIGIBILITY": "0"})
        self.assertTrue(started)
        draft_next.assert_called_once()
        self.assertEqual(draft_next.call_args[0][0].ref, "1338")

    def test_exception_in_the_filter_counts_as_no_reason(self):
        with patch("modules.draft_eligibility.draft_skip_reason",
                   side_effect=RuntimeError("boom")):
            started, draft_next = self._run(*self._pair())
        self.assertTrue(started)
        draft_next.assert_called_once()

    def test_no_lister_still_filters_all_text_rules_on_repeated_ticks(self):
        candidates, _ = self._pair()
        candidates.insert(0, Candidate(KIND_ISSUE, "1152", TITLE_1152, "r"))
        candidates.insert(1, Candidate(KIND_ISSUE, "77", "Report", "r", payload={
            "body": "No code change. Deliverable: docs/measurements/report.md"}))
        for _ in range(2):
            with self.assertLogs("modules.nexus_initiative", level="INFO") as logs:
                started, draft = self._run(candidates, None)
            self.assertTrue(started)
            draft.assert_called_once()
            self.assertEqual(draft.call_args.args[0].ref, "1341")
            skips = [line.split("issue #")[-1] for line in logs.output if "skipped:" in line]
            self.assertEqual(skips, ["1152 skipped: other_repo", "77 skipped: measurement_only",
                                     "1338 skipped: not_before"])
        started, draft = self._run(candidates[:-1], None)
        self.assertFalse(started)
        draft.assert_not_called()

    def test_interrupted_listing_discards_partial_dependencies_then_recovers(self):
        def interrupted():
            yield OPEN_1317[0]
            raise InterruptedError("listing interrupted")

        candidates, _ = self._pair()
        candidates.insert(1, Candidate(KIND_ISSUE, "1317", TITLE_1317, "r",
                                       payload={"body": BODY_1317}))
        for issues, expected in [(interrupted(), "1317"), (OPEN_1317, "1341")]:
            started, draft = self._run(candidates, issues)
            self.assertTrue(started)
            draft.assert_called_once()
            self.assertEqual(draft.call_args.args[0].ref, expected)

    def test_filter_failure_after_skip_only_affects_current_candidate(self):
        with patch("modules.draft_eligibility.draft_skip_reason",
                   side_effect=["not_before", RuntimeError("boom")]):
            started, draft = self._run(self._pair()[0], None)
        self.assertTrue(started)
        draft.assert_called_once()
        self.assertEqual(draft.call_args.args[0].ref, "1341")
