"""#1216: split parts reuse the code a size-stopped attempt left behind.
Temp databases only; the origin probe is stubbed, so no network.
"""

from __future__ import annotations

import os
import sqlite3
import unittest
from types import SimpleNamespace

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules import review_size_stats as rss
from tests.test_nexus_initiative import InitiativeFixture, approve_issue

REASON = ("diff_too_large: 305 lines > 300; split the issue "
          "[biggest: modules/a.py:+200/-0, modules/b.py:+105/-0]")
REVIEW_BLOCK = "Review by codex blocked the merge: edge case"


class PriorCodeNoteTests(unittest.TestCase):
    def test_formats_branch_pr_and_files(self):
        note = rss.prior_code_note("nexus/1200-x", 1205, ["modules/a.py", "modules/b.py"])
        self.assertTrue(note.startswith("**Earlier attempt's code (size stop only), read-only ref"))
        self.assertIn("read-only ref `nexus/1200-x`, PR #1205.", note)
        self.assertIn("Work on a fresh branch from main; copy only the needed hunks.", note)
        self.assertIn("`git diff origin/main...origin/nexus/1200-x -- modules/a.py modules/b.py`", note)

    def test_no_branch_gives_an_empty_note(self):
        self.assertEqual(rss.prior_code_note("", 1205, ["a.py"]), "")
        self.assertEqual(rss.prior_code_note(None, None, []), "")
        note = rss.prior_code_note("nexus/x", None, [])  # unknown PR and files
        self.assertIn("read-only ref `nexus/x`.", note)
        self.assertIn("`git diff origin/main...origin/nexus/x`", note)
        self.assertNotIn("PR #", note)

    def test_stop_reason_files_reads_the_biggest_list(self):
        self.assertEqual(rss.stop_reason_files(REASON), ["modules/a.py", "modules/b.py"])
        self.assertEqual(rss.stop_reason_files("diff_too_large: 305 lines > 300"), [])

    def test_files_mentioned_in_selects_or_keeps_all(self):
        files = ["modules/a.py", "modules/b.py"]
        self.assertEqual(rss.files_mentioned_in(files, "Part A: modules/a.py", "x"), ["modules/a.py"])
        self.assertEqual(rss.files_mentioned_in(files, "Part A", "x"), files)
        self.assertEqual(rss.files_mentioned_in(files, "a.py", ""), ["modules/a.py"])


class SplitPriorCodeNoteTests(unittest.TestCase):
    """Split parts carry the note only after a pre-review size stop (#1216)."""

    ISSUE = {"number": 232, "author": {"login": "tire0011"}, "title": "Wide issue", "body": ""}

    def setUp(self):
        self.fx = InitiativeFixture()
        with sqlite3.connect(self.fx.db_path) as conn:
            for ddl in ("ALTER TABLE experiments ADD COLUMN branch_name TEXT",
                        "ALTER TABLE experiments ADD COLUMN diff_files INTEGER",
                        "ALTER TABLE experiments ADD COLUMN diff_added INTEGER",
                        "ALTER TABLE experiments ADD COLUMN diff_removed INTEGER",
                        "ALTER TABLE github_experiment_links ADD COLUMN branch_name TEXT",
                        "ALTER TABLE github_experiment_links ADD COLUMN pr_number INTEGER"):
                conn.execute(ddl)
        os.environ.pop(rss.SPLIT_DIFF_LINES_ENV, None)
        approve_issue(self.fx.db_path, self.ISSUE)
        self.fx.adoption.assess_failure = lambda _id: SimpleNamespace(retryable=False)
        self.created: list[tuple[str, str]] = []

    def _service(self, probe):
        def create(title, body):
            self.created.append((title, body))
            return 300 + len(self.created)
        svc = self.fx.service(issue_lister=lambda: [dict(self.ISSUE)],
                             issue_creator=create, origin_branch_probe=probe)
        self.addCleanup(svc.close)
        return svc

    def _seed(self, exp_id, *, status="needs_review", adoption=None, error="", reason="",
              lines=10, ended="2026-10-02T00:00:00+00:00"):
        self.fx.add_experiment(exp_id, status, adoption=adoption, ended=ended)
        with sqlite3.connect(self.fx.db_path) as conn:
            conn.execute("UPDATE experiments SET error = ?, diff_files = 3, diff_added = ?, "
                         "diff_removed = 10 WHERE id = ?", (error, lines - 10, exp_id))
            if reason:
                conn.execute("UPDATE experiment_adoptions SET reason = ? WHERE experiment_id = ?",
                             (reason, exp_id))
            conn.execute("INSERT INTO github_experiment_links "
                         "(experiment_id, issue_number, branch_name, pr_number) "
                         "VALUES (?, 232, 'nexus/232-wide', 1205)", (exp_id,))

    def _split(self, svc, parts):
        svc._issue_candidates()  # populates the exhausted entry (approval valid)
        svc._split_issue(232, parts, "too large", [])
        return [body for _title, body in self.created]

    def test_size_stop_gives_each_part_the_note_with_its_files(self):
        self._seed("e1", error=REASON)
        bodies = self._split(self._service(lambda _branch: True),
                             [("Part A: modules/a.py", "do a"), ("Part B", "do b")])
        self.assertEqual(len(bodies), 2)
        head, _sep, footer = bodies[0].partition("\n---\n")
        self.assertIn("read-only ref `nexus/232-wide`, PR #1205", head)
        self.assertIn("-- modules/a.py`", head)
        self.assertNotIn("modules/b.py", head)
        self.assertIn("Part 1 of 2 of #232", footer)
        self.assertIn("-- modules/a.py modules/b.py`", bodies[1])

    def test_a_review_block_gives_no_note(self):
        self._seed("e1", status="succeeded", adoption="failed", reason=REVIEW_BLOCK,
                   lines=450, ended="2026-10-01T00:00:00+00:00")
        self._seed("e2", status="succeeded", adoption="failed", reason=REVIEW_BLOCK, lines=301)
        bodies = self._split(self._service(lambda _branch: True), [("Part A", "do a")])
        self.assertEqual(len(bodies), 1)
        self.assertNotIn("Earlier attempt's code", bodies[0])

    def test_no_recorded_branch_gives_no_note(self):
        self._seed("e1", error=REASON)
        with sqlite3.connect(self.fx.db_path) as conn:
            conn.execute("UPDATE github_experiment_links SET branch_name = NULL, pr_number = NULL")
        bodies = self._split(self._service(lambda _branch: True), [("Part A", "do a")])
        self.assertNotIn("Earlier attempt's code", bodies[0])

    def test_a_branch_gone_from_origin_gives_no_note(self):
        self._seed("e1", error=REASON)
        bodies = self._split(self._service(lambda _branch: False), [("Part A", "do a")])
        self.assertNotIn("Earlier attempt's code", bodies[0])
