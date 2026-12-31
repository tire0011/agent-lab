"""#1284: Mistral 5 Nano as a shadow reviewer next to Azure gpt-5.1.

The shadow pass runs after the primary verdict, never blocks, and stores its
own row under ``mistral-5-nano`` - outside :data:`REVIEWERS`, so it never takes
a turn. The price row makes its audited ``runs`` cost real.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from modules import model_registry
from modules.nexus_reviewer import REVIEWERS, SHADOW_REVIEWER, NexusReviewer, _run_mistral_nano
from modules.run_store import DEFAULT_MODEL_PRICES, get_effective_price, init_db

APPROVE = json.dumps({"verdict": "approve", "summary": "Adds the cleanup."})


class ShadowReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = str(Path(tmp.name) / "agent.db")
        import modules.nexus_reviewer as nexus_reviewer
        patcher = mock.patch.object(nexus_reviewer, "_diff", return_value="diff --git a/x b/x")
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, shadow, **env):
        for key, value in env.items():
            os.environ[key] = value
            self.addCleanup(os.environ.pop, key, None)
        reviewer = NexusReviewer(db_path=self.db, runners={
            "azure": lambda p, r: APPROVE, SHADOW_REVIEWER: shadow})
        return reviewer.review(experiment_id="e", goal="g", worktree_path=".", base_sha="")

    def _rows(self):
        with sqlite3.connect(self.db) as conn:
            return conn.execute("SELECT reviewer, verdict FROM nexus_pr_reviews "
                                "ORDER BY id").fetchall()

    def test_the_shadow_answer_is_stored_next_to_the_untouched_primary(self):
        prompts = []
        result = self._run(lambda p, r: prompts.append(p) or APPROVE)
        self.assertEqual((result.reviewer, result.verdict), ("azure", "approve"))
        self.assertEqual(self._rows(), [("azure", "approve"), (SHADOW_REVIEWER, "approve")])
        self.assertIn("review a change", prompts[0])  # the same review prompt

    def test_a_broken_or_unparsable_shadow_run_never_blocks(self):
        def fail(p, r):
            raise RuntimeError("nano down")
        self.assertEqual(self._run(fail).verdict, "approve")
        self.assertEqual(self._run(lambda p, r: "not json").verdict, "approve")
        self.assertEqual(self._rows(), [("azure", "approve"), ("azure", "approve")])

    def test_a_follow_up_shadow_checks_the_earlier_findings_like_the_primary(self):
        prompts = []
        reviewer = NexusReviewer(db_path=self.db, runners={
            "azure": lambda p, r: APPROVE,
            SHADOW_REVIEWER: lambda p, r: prompts.append(p) or APPROVE})
        reviewer.review(experiment_id="e", goal="g", worktree_path=".", base_sha="",
                        earlier_review=("azure", "fix the timeout handling in _retry_units"))
        self.assertIn("FOLLOW-UP REVIEW", prompts[0])  # the same follow-up prompt
        self.assertIn("_retry_units", prompts[0])

    def test_off_env_and_shadow_rows_do_not_disturb_the_merge_or_rotation(self):
        self._run(lambda p, r: APPROVE, NEXUS_SHADOW_REVIEW="off")
        self.assertEqual(self._rows(), [("azure", "approve")])
        reviewer = NexusReviewer(db_path=self.db, runners={
            name: (lambda p, r: APPROVE) for name in (*REVIEWERS, SHADOW_REVIEWER)})
        names = [reviewer.review(experiment_id="e", goal="g", worktree_path=".",
                                 base_sha="").reviewer for _ in REVIEWERS]
        self.assertEqual(names, list(REVIEWERS))  # the shadow never takes a turn

    def test_production_runner_passes_worktree_and_db_path_to_the_nano_call(self):
        """Review fix 1: the default runner must bind (prompt, worktree_path, db_path),
        so audit_run records tokens and cost instead of writing no runs row."""
        import modules.nexus_reviewer as nr
        calls = []

        def fake_nano(prompt, worktree_path, db_path=None, **kw):
            calls.append((worktree_path, db_path))
            return APPROVE

        with mock.patch.object(nr, "_run_mistral_nano", fake_nano), \
                mock.patch.object(nr, "_run_claude", lambda p, r, db=None: APPROVE), \
                mock.patch.object(nr, "_run_codex", lambda p, r, db=None: APPROVE), \
                mock.patch.object(nr, "_run_mistral", lambda p, r, db=None: APPROVE), \
                mock.patch.object(nr, "_run_azure", lambda p, r, db=None: APPROVE):
            reviewer = NexusReviewer(db_path=self.db)  # production runners, none injected
            reviewer.review(experiment_id="e", goal="g", worktree_path="/wt", base_sha="")
        self.assertEqual(calls, [("/wt", self.db)])

    def _link(self, issue, experiment_id):
        with sqlite3.connect(self.db) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS github_experiment_links "
                         "(issue_number INTEGER, experiment_id TEXT)")
            conn.execute("INSERT INTO github_experiment_links VALUES (?, ?)", (issue, experiment_id))

    def _insert_review(self, experiment_id, reviewer, verdict, summary):
        with sqlite3.connect(self.db) as conn:
            conn.execute(
                "INSERT INTO nexus_pr_reviews (experiment_id, reviewer, verdict, summary, created_at) "
                "VALUES (?, ?, ?, ?, ?)", (experiment_id, reviewer, verdict, summary, "2026-01-01"))

    def test_earlier_block_ignores_shadow_rows_when_the_shadow_is_newest(self):
        """Review fix 2a: latest block must find the primary block even when a
        shadow block row is newer (LIMIT 1 used to pick the shadow row -> None)."""
        reviewer = NexusReviewer(db_path=self.db, runners={})
        self._link(511, "old")
        self._link(511, "new")
        self._insert_review("old", "azure", "block", "real primary findings")
        self._insert_review("old", SHADOW_REVIEWER, "block", "shadow findings")
        self.assertEqual(reviewer._earlier_block("new"), ("azure", "real primary findings"))

    def test_earlier_block_ignores_shadow_rows_when_the_shadow_is_oldest(self):
        """Review fix 2b: first block must skip a shadow row that is the oldest
        block row (ASC LIMIT 1 used to pick it -> None, losing the follow-up)."""
        reviewer = NexusReviewer(db_path=self.db, runners={})
        self._link(511, "old")
        self._link(511, "new")
        self._insert_review("old", SHADOW_REVIEWER, "block", "shadow findings")
        self._insert_review("old", "azure", "block", "real primary findings")
        self.assertEqual(reviewer._earlier_block("new", first=True), ("azure", "real primary findings"))

    def test_shadow_insert_failure_keeps_the_primary_verdict(self):
        """Review fix 3: a sqlite error on the shadow-row INSERT must not escape
        review() and turn a primary BLOCK into no_verdict at the caller."""
        block = json.dumps({"verdict": "block", "summary": "s", "problems": ["p"]})
        reviewer = NexusReviewer(db_path=self.db, runners={
            "azure": lambda p, r: block, SHADOW_REVIEWER: lambda p, r: APPROVE})
        real_connect = reviewer._connect

        class FailShadowInsert:
            def __init__(self, conn):
                self._conn = conn

            def execute(self, sql, params=()):
                if sql.strip().upper().startswith("INSERT") and SHADOW_REVIEWER in params:
                    raise sqlite3.OperationalError("database is locked")
                return self._conn.execute(sql, params)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, *args):
                if exc_type is None:
                    self._conn.commit()
                else:
                    self._conn.rollback()
                self._conn.close()

        with mock.patch.object(reviewer, "_connect", lambda: FailShadowInsert(real_connect())):
            result = reviewer.review(experiment_id="e", goal="g", worktree_path=".", base_sha="")
        self.assertTrue(result.blocks)  # the primary BLOCK survives
        self.assertEqual(result.reviewer, "azure")
        self.assertEqual(self._rows(), [("azure", "block")])  # primary row persisted, shadow missing

    def test_repeated_runs_with_shadow_rows_stay_consistent(self):
        """Running review() twice: shadow rows accumulate but never disturb
        rotation or _earlier_block; a retry still sees the primary block."""
        block = json.dumps({"verdict": "block", "summary": "s", "problems": ["p"]})
        reviewer = NexusReviewer(db_path=self.db, runners={
            "azure": lambda p, r: block, SHADOW_REVIEWER: lambda p, r: APPROVE})
        self._link(511, "e1")
        self._link(511, "e2")
        reviewer.review(experiment_id="e1", goal="g", worktree_path=".", base_sha="")
        reviewer.review(experiment_id="e1", goal="g", worktree_path=".", base_sha="")
        rows = self._rows()
        self.assertEqual(len(rows), 4)  # 2 primary + 2 shadow, none lost
        self.assertEqual([r for r in rows if r[0] == SHADOW_REVIEWER],
                         [(SHADOW_REVIEWER, "approve")] * 2)
        earlier = reviewer._earlier_block("e2")
        self.assertIsNotNone(earlier)
        self.assertEqual(earlier[0], "azure")  # the primary blocker, not a shadow row


class NanoRunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = str(Path(tmp.name) / "agent.db")
        init_db(self.db)

    def test_the_registry_entry_and_price_row_exist(self):
        spec = next((m for m in model_registry.load_models() if m.id == "mistral-5-nano"), None)
        self.assertEqual((spec.api_key_env, spec.cost, spec.model, spec.roles),
                         ("MISTRAL_API_KEY", "paid", "mistral-5-nano", ("review",)))
        self.assertIn(("mistral", "mistral-5-nano", 0.105, 0.3, "USD", "2026-12-17T00:00:00Z",
                       "builtin: La Plateforme mistral-5-nano public preview list price"),
                      DEFAULT_MODEL_PRICES)
        with sqlite3.connect(self.db) as conn:
            price = get_effective_price(conn, "mistral", "mistral-5-nano", "2026-12-20T00:00:00Z")
            before = get_effective_price(conn, "mistral", "mistral-5-nano", "2026-12-16T00:00:00Z")
        self.assertEqual((price["input_price_per_million_tokens"],
                          price["output_price_per_million_tokens"]), (0.105, 0.3))
        self.assertIsNone(before)  # not priced before the preview date

    def test_a_call_is_audited_with_its_token_cost(self):
        import httpx

        def transport(url, headers, body):
            self.assertEqual(body["model"], "mistral-5-nano")
            return httpx.Response(200, json={
                "choices": [{"message": {"content": APPROVE}}],
                "usage": {"prompt_tokens": 100_000, "completion_tokens": 10_000}})
        with mock.patch.dict(os.environ, {"MISTRAL_API_KEY": "test-key"}):
            self.assertEqual(json.loads(_run_mistral_nano("p", "", self.db,
                                                          transport=transport))["verdict"], "approve")
        with sqlite3.connect(self.db) as conn:
            row = conn.execute("SELECT provider, model, input_tokens, output_tokens, "
                               "estimated_cost, cost_status FROM runs").fetchone()
        self.assertEqual(row[:4], ("mistral", "mistral-5-nano", 100_000, 10_000))
        self.assertAlmostEqual(row[4], 0.0105 + 0.003)  # 100k in + 10k out at the row's rates
        self.assertEqual(row[5], "estimated")

    def test_without_the_key_the_runner_raises(self):
        with self.assertRaises(RuntimeError):
            _run_mistral_nano("p", "", self.db)


if __name__ == "__main__":
    unittest.main()
