"""#908 (part 1): the pure no-changes cause classifier and its read-only CLI."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from modules.no_changes_cause import (
    ALREADY_ON_MAIN,
    ANSWERED_WITHOUT_EDIT,
    EDIT_FORMAT,
    LIMIT_OR_TIMEOUT,
    OTHER,
    OUTSIDE_WORKTREE,
    classify,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NO_PUBLISHABLE = "implementation produced no publishable source/test/documentation changes"
EDIT_EVENT = {"event": "tool_call", "message": "applied edit to src/a.py", "tool_name": "edit"}


class ClassifyTests(unittest.TestCase):
    def test_outside_worktree_event(self) -> None:
        events = [{"event": "agent_wrote_outside_worktree", "message": "wrote outside"}]
        self.assertEqual(OUTSIDE_WORKTREE, classify(NO_PUBLISHABLE, events))

    def test_limit_or_timeout(self) -> None:
        error = "http_402; GitHub checkpoint failed: " + NO_PUBLISHABLE
        self.assertEqual(LIMIT_OR_TIMEOUT, classify(error, []))

    def test_edit_format(self) -> None:
        self.assertEqual(EDIT_FORMAT, classify(NO_PUBLISHABLE + ": EditFormatError: no blocks", []))
        events = [{"event": "mistral_patch_rejected", "message": "patch rejected (no_diff): x"}]
        self.assertEqual(EDIT_FORMAT, classify(NO_PUBLISHABLE, events))

    def test_already_on_main(self) -> None:
        events = [EDIT_EVENT, {"event": "final_answer", "message": "Already on main, nothing to change."}]
        self.assertEqual(ALREADY_ON_MAIN, classify(NO_PUBLISHABLE, events))

    def test_answered_without_edit(self) -> None:
        events = [{"event": "final_answer", "message": "I inspected the code and stopped."}]
        self.assertEqual(ANSWERED_WITHOUT_EDIT, classify(NO_PUBLISHABLE, events))

    def test_other_when_an_edit_happened(self) -> None:
        events = [EDIT_EVENT, {"event": "final_answer", "message": "Done."}]
        self.assertEqual(OTHER, classify(NO_PUBLISHABLE, events))

    def test_precedence_outside_worktree_beats_timeout(self) -> None:
        events = [{"event": "agent_wrote_outside_worktree", "message": "wrote outside"}]
        self.assertEqual(OUTSIDE_WORKTREE, classify("implementation phase timed out", events))


class CliTests(unittest.TestCase):
    def test_counts_on_temp_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "agent.db"
            log_dir = root / "experiment-logs"
            log_dir.mkdir()
            with sqlite3.connect(db) as conn:
                conn.execute(
                    "CREATE TABLE experiments (id TEXT PRIMARY KEY, goal TEXT, status TEXT, "
                    "created_at TEXT, error TEXT)"
                )
                rows = [
                    ("e1", "2026-12-01T00:00:00", NO_PUBLISHABLE),  # answered_without_edit
                    ("e2", "2026-12-02T00:00:00", "http_429; " + NO_PUBLISHABLE),  # limit_or_timeout
                    ("e3", "2026-12-03T00:00:00", NO_PUBLISHABLE),  # other (has an edit event)
                    ("e4", "2026-12-04T00:00:00", "tests failed (exit code 1)"),  # not matched
                ]
                conn.executemany(
                    "INSERT INTO experiments (id, goal, status, created_at, error) "
                    "VALUES (?, 'g', 'failed', ?, ?)", rows,
                )
            (log_dir / "e3.jsonl").write_text(
                json.dumps({"event": "tool_call", "message": "edit applied", "tool_name": "edit"}) + "\n",
                encoding="utf-8",
            )
            done = subprocess.run(
                [sys.executable, "scripts/no_changes_causes.py",
                 "--last", "20", "--db", str(db), "--log-dir", str(log_dir)],
                cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(0, done.returncode, done.stderr)
            self.assertIn("e1\tanswered_without_edit", done.stdout)
            self.assertIn("e2\tlimit_or_timeout", done.stdout)
            self.assertIn("e3\tother", done.stdout)
            self.assertNotIn("e4", done.stdout)
            self.assertIn("  limit_or_timeout: 1\n  answered_without_edit: 1\n  other: 1", done.stdout)


if __name__ == "__main__":
    unittest.main()
