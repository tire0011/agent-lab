"""#1104 (#1102 part 1): record which paid experiment got a local draft handed over.

A temporary git repository holds a ``main`` branch; a temporary SQLite database
holds the ``local_drafts`` and ``local_draft_handovers`` tables. Draft rows are
inserted directly (no worker run needed): the handover lookup only reads the
table and the stored diff artifact.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules import local_draft
from modules.run_store import init_db


def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _write(root, rel, text):
    path = Path(root) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class HandoverFixture:
    """A temp git repo on ``main`` plus a temp run_store database."""

    def __init__(self, case: unittest.TestCase):
        tmp = tempfile.TemporaryDirectory(prefix="nexus-handovers-")
        case.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = str(self.root / "repo")
        self.db_path = str(self.root / "agent.db")
        Path(self.repo).mkdir(parents=True)
        _git(self.repo, "init", "-b", "main")
        _write(self.repo, "pkg/calc.py", "VERSION = 1\n\n\ndef add(a, b):\n    return 0\n")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-m", "base")
        self.main_sha = _git(self.repo, "rev-parse", "main")
        init_db(self.db_path)
        # A stored diff artifact the handover section can read.
        diffs = local_draft.diffs_dir(self.db_path)
        diffs.mkdir(parents=True, exist_ok=True)
        self.diff_path = str(diffs / f"issue-815-{self.main_sha[:12]}.diff")
        Path(self.diff_path).write_text(
            "diff --git a/pkg/calc.py b/pkg/calc.py\n"
            "--- a/pkg/calc.py\n+++ b/pkg/calc.py\n"
            "@@ -1,3 +1,3 @@\n VERSION = 1\n+VERSION = 2\n\n",
            encoding="utf-8",
        )

    def insert_draft(self, issue, outcome, *, diff_path=None, main_sha=None):
        """Insert a local_drafts row directly; returns its id."""
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.execute(
                "INSERT INTO local_drafts (issue, main_sha, outcome, changed_files_json, "
                "seconds, test_ids_json, diff_path, created_at, finished_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (issue, main_sha or self.main_sha, outcome, '["pkg/calc.py"]', 5.0, "[]",
                 diff_path, datetime.now(timezone.utc).isoformat(),
                 datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
            return cur.lastrowid
        finally:
            conn.close()

    def handover_rows(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute(
                "SELECT * FROM local_draft_handovers").fetchall()]

    def experiment(self, number=815, experiment_id="e815"):
        return SimpleNamespace(
            id=experiment_id, source_type="issue", source_id=str(number),
            goal=f"Implement GitHub Issue #{number}: calculator",
            base_commit_sha=self.main_sha,
        )


class HandoverRecordingTests(unittest.TestCase):
    def setUp(self):
        self.fx = HandoverFixture(self)

    def test_applied_tests_pass_handover_writes_one_row(self):
        draft_id = self.fx.insert_draft(815, "applied_tests_pass", diff_path=self.fx.diff_path)
        section = local_draft.handover_for_experiment(
            self.fx.experiment(), db_path=self.fx.db_path, repo_root=self.fx.repo,
        )
        self.assertIn("Local draft (model-written, unverified)", section)
        rows = self.fx.handover_rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["experiment_id"], "e815")
        self.assertEqual(row["issue"], 815)
        self.assertEqual(row["draft_id"], draft_id)
        self.assertEqual(row["draft_outcome"], "applied_tests_pass")
        self.assertEqual(row["main_sha"], self.fx.main_sha)
        self.assertTrue(row["created_at"])

    def test_no_qualifying_draft_writes_no_row(self):
        # no_diff is not a handover outcome: the section stays empty, no row.
        self.fx.insert_draft(815, "no_diff", diff_path=None)
        section = local_draft.handover_for_experiment(
            self.fx.experiment(), db_path=self.fx.db_path, repo_root=self.fx.repo,
        )
        self.assertEqual(section, "")
        self.assertEqual(self.fx.handover_rows(), [])

    def test_calling_twice_writes_one_row(self):
        self.fx.insert_draft(815, "applied_tests_pass", diff_path=self.fx.diff_path)
        for _ in range(2):
            section = local_draft.handover_for_experiment(
                self.fx.experiment(), db_path=self.fx.db_path, repo_root=self.fx.repo,
            )
            self.assertIn("Local draft (model-written, unverified)", section)
        rows = self.fx.handover_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["experiment_id"], "e815")

    def test_broken_database_still_returns_section_and_does_not_raise(self):
        self.fx.insert_draft(815, "applied_tests_pass", diff_path=self.fx.diff_path)
        # The lookup path (sqlite3.connect in _rows_for_issue) keeps working;
        # only the recording connection (_connect_write) is broken.
        with patch.object(
            local_draft, "_connect_write",
            side_effect=sqlite3.OperationalError("unable to open database file"),
        ):
            section = local_draft.handover_for_experiment(
                self.fx.experiment(), db_path=self.fx.db_path, repo_root=self.fx.repo,
            )
        self.assertIn("Local draft (model-written, unverified)", section)
        self.assertIn("applied_tests_pass", section)
        # Nothing was recorded, but the run did not fail.
        self.assertEqual(self.fx.handover_rows(), [])

    def test_record_handover_directly_is_idempotent(self):
        draft_id = self.fx.insert_draft(815, "applied_tests_pass", diff_path=self.fx.diff_path)
        row = {"id": draft_id, "issue": 815, "outcome": "applied_tests_pass",
               "main_sha": self.fx.main_sha}
        experiment = self.fx.experiment()
        local_draft.record_handover(self.fx.db_path, experiment, row)
        local_draft.record_handover(self.fx.db_path, experiment, row)
        rows = self.fx.handover_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["draft_id"], draft_id)

    def test_record_handover_with_broken_db_does_not_raise(self):
        row = {"id": 1, "issue": 815, "outcome": "applied_tests_pass",
               "main_sha": self.fx.main_sha}
        with patch.object(
            local_draft, "_connect_write",
            side_effect=sqlite3.OperationalError("unable to open database file"),
        ):
            # Must not raise.
            local_draft.record_handover(
                self.fx.db_path, self.fx.experiment(), row,
            )


if __name__ == "__main__":
    unittest.main()
