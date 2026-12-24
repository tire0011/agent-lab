"""#1202: the paid worker learns the pre-review diff budget before it starts.

- the worker task prompt renders the live ``pre_review_max_diff_lines()``
  limit (default and env override) and the SPLIT_NEEDED instruction;
- ``parse_split_needed`` purely parses the worker's SPLIT_NEEDED line;
- an oversized attempt whose final message carries SPLIT_NEEDED stores the
  part titles on the ``pre_review_diff_too_large`` log event, so the
  planner's split step can reuse them instead of guessing.

No network.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from modules import review_size_stats as rss
from modules.experiment_service import ExperimentService
from modules.experiment_service.models import STATUS_NEEDS_REVIEW
from modules.experiment_service.prompts import (
    _build_direct_implementation_prompt,
    _build_repair_implementation_prompt,
)
from modules.experiment_service.service_parts.verification import parse_split_needed
from tests.test_experiment_service import _init_git_repo, _make_result


def _sized_content(line_count: int) -> str:
    return "".join(f"CONSTANT_{i} = {i}\n" for i in range(line_count))


def _write_sized_file_side_effect(line_count: int, final_message: str):
    """An ``implementation_worker.run`` side effect that writes a new file
    with exactly *line_count* lines and answers *final_message*."""

    def _run(*args, **kwargs):
        working_dir = kwargs.get("working_dir")
        if working_dir:
            target = Path(working_dir) / "sized_change.py"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(_sized_content(line_count))
        return _make_result(final_message=final_message, sandbox="workspace-write")

    return _run


class _EnvIsolation(unittest.TestCase):
    def setUp(self):
        for name in (rss.PRE_REVIEW_MAX_DIFF_LINES_ENV, rss.SPLIT_DIFF_LINES_ENV):
            patcher = patch.dict(os.environ)
            patcher.start()
            self.addCleanup(patcher.stop)
            os.environ.pop(name, None)


class WorkerPromptBudgetTests(_EnvIsolation):
    """(a) The rendered worker prompt carries the live diff budget."""

    def test_direct_prompt_renders_the_default_limit(self):
        prompt = _build_direct_implementation_prompt("Fix the thing.")
        limit = rss.pre_review_max_diff_lines()
        self.assertEqual(limit, 300)
        self.assertIn(f"at or under {limit} lines", prompt)
        self.assertIn("git diff --numstat", prompt)
        self.assertIn("SPLIT_NEEDED:", prompt)
        self.assertNotIn("{diff_budget_rule}", prompt)

    def test_direct_prompt_renders_the_env_override(self):
        os.environ[rss.PRE_REVIEW_MAX_DIFF_LINES_ENV] = "150"
        prompt = _build_direct_implementation_prompt("Fix the thing.")
        self.assertIn("at or under 150 lines", prompt)
        self.assertNotIn("at or under 300 lines", prompt)

    def test_repair_prompt_renders_the_same_rule(self):
        os.environ[rss.PRE_REVIEW_MAX_DIFF_LINES_ENV] = "150"
        prompt = _build_repair_implementation_prompt("Fix the thing.", "tests failed")
        self.assertIn("at or under 150 lines", prompt)
        self.assertIn("SPLIT_NEEDED:", prompt)

    def test_disabled_guard_omits_the_rule(self):
        os.environ[rss.PRE_REVIEW_MAX_DIFF_LINES_ENV] = "0"
        prompt = _build_direct_implementation_prompt("Fix the thing.")
        self.assertNotIn("at or under", prompt)


class ParseSplitNeededTests(unittest.TestCase):
    """(b) Pure parsing of the worker's SPLIT_NEEDED line."""

    def test_missing_marker_returns_empty(self):
        self.assertEqual(parse_split_needed("implemented everything"), [])
        self.assertEqual(parse_split_needed(""), [])
        self.assertEqual(parse_split_needed(None), [])

    def test_titles_after_the_marker(self):
        text = "I cannot fit this.\nSPLIT_NEEDED: part one, part two\nThanks."
        self.assertEqual(parse_split_needed(text), ["part one", "part two"])

    def test_separator_variants_and_blank_entries(self):
        self.assertEqual(parse_split_needed("SPLIT_NEEDED: a; b | c"), ["a", "b", "c"])
        self.assertEqual(parse_split_needed("SPLIT_NEEDED: a,, b"), ["a", "b"])

    def test_marker_without_titles_returns_empty(self):
        self.assertEqual(parse_split_needed("SPLIT_NEEDED:"), [])
        self.assertEqual(parse_split_needed("SPLIT_NEEDED:   "), [])


class OversizedAttemptEventTests(_EnvIsolation):
    """(c) A fake oversized attempt logs the SPLIT_NEEDED titles on the event."""

    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.repo_root = root / "repo"
        self.repo_root.mkdir()
        _init_git_repo(self.repo_root)
        self.db_path = str(root / "agent.db")
        self.worktrees_root = str(root / "worktrees")
        self.log_dir = str(root / "logs")

    def _run_experiment(self, line_count: int, final_message: str):
        selection_worker = MagicMock()
        selection_worker.run.return_value = _make_result(final_message="Research summary: x")
        plan_worker = MagicMock()
        plan_worker.run.return_value = _make_result()
        implementation_worker = MagicMock()
        implementation_worker.run.side_effect = _write_sized_file_side_effect(
            line_count, final_message
        )
        service = ExperimentService(
            selection_worker=selection_worker,
            plan_worker_factory=lambda scratch: plan_worker,
            worker_factory=lambda path: implementation_worker,
            db_path=self.db_path,
            repo_root=str(self.repo_root),
            worktrees_root=self.worktrees_root,
            experiment_log_dir=self.log_dir,
        )
        service.test_python_executable = sys.executable
        self.addCleanup(service.close)
        exp = service.create_experiment(goal="g")
        result = service.run_experiment(exp.id)
        return service, exp, result

    def _size_stop_event(self, service: ExperimentService, experiment_id: str) -> dict:
        path = service.experiment_log_path(experiment_id)
        with open(path, "r", encoding="utf-8") as fh:
            entries = [json.loads(line) for line in fh if line.strip()]
        events = [e for e in entries if e.get("event") == "pre_review_diff_too_large"]
        self.assertEqual(len(events), 1, f"expected one size-stop event in {entries!r}")
        return events[0]

    def test_split_needed_titles_ride_on_the_event(self):
        service, exp, result = self._run_experiment(
            301, "Too big for one diff.\nSPLIT_NEEDED: part one, part two"
        )
        self.assertEqual(result.status, STATUS_NEEDS_REVIEW)
        self.assertTrue(
            result.error.startswith("diff_too_large: 301 lines > 300; split the issue"),
            result.error,
        )

        event = self._size_stop_event(service, exp.id)
        self.assertEqual(event["diff_lines"], 301)
        self.assertEqual(event["threshold"], 300)
        self.assertEqual(
            json.loads(event["split_parts_json"]), ["part one", "part two"]
        )

    def test_no_marker_means_no_titles_on_the_event(self):
        service, exp, result = self._run_experiment(301, "implemented")
        self.assertEqual(result.status, STATUS_NEEDS_REVIEW)

        event = self._size_stop_event(service, exp.id)
        self.assertNotIn("split_parts_json", event)


if __name__ == "__main__":
    unittest.main()
