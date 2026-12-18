"""#827: stop the third paid attempt when the review findings do not shrink.

Covers the shared findings parser (moved out of local_review_fix), the
findings counter (0, 1, n, no list), the trend reader on a temp database,
the planner-side guard that routes a growing/flat issue to the split path
while a shrinking one keeps its plain retry, and the best-effort free local
'simpler design' note (a failed call still splits). Temp SQLite only; no
network.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules import review_findings, review_trend
from modules import review_size_stats as rss
from modules.local_review_fix import _findings as local_review_fix_findings
from modules.nexus_initiative import REVIEW_RETRY_REASON
from modules.nexus_planner import IssuePlanner, planning_prompt
from tests.test_nexus_initiative import InitiativeFixture, approve_issue

NO_LIST_REASON = "Review by codex blocked the merge: edge case"


def _reason(findings: int) -> str:
    """A stored review-block reason with *findings* numbered findings."""
    items = " ".join(f"({i}) Fix file{i}.py:{i}." for i in range(1, findings + 1))
    return f"Review by codex blocked the merge: Wrong values. Blocking problems: {items}"


class CountFindingsTests(unittest.TestCase):
    """The counter parses 0, 1 and n findings, and a summary with no list."""

    def test_n_findings(self):
        self.assertEqual(review_findings.count_findings(_reason(5)), 5)
        self.assertEqual(review_findings.count_findings(_reason(12)), 12)

    def test_one_finding(self):
        self.assertEqual(review_findings.count_findings(_reason(1)), 1)

    def test_zero_findings_with_a_header(self):
        self.assertEqual(
            review_findings.count_findings(
                "Review by codex blocked the merge: Blocking problems: none."
            ),
            0,
        )

    def test_a_summary_with_no_list_is_none(self):
        self.assertIsNone(review_findings.count_findings(NO_LIST_REASON))
        self.assertIsNone(review_findings.count_findings(""))
        self.assertIsNone(review_findings.count_findings(None))

    def test_a_bare_list_without_the_header_still_counts(self):
        # Same fallback the parser has always had: no header, search all.
        self.assertEqual(review_findings.count_findings("(1) a. (2) b. (3) c."), 3)

    def test_the_parser_is_shared_with_local_review_fix(self):
        # The move must keep every existing importer of local_review_fix._findings
        # (prereview_replay among them) working unchanged.
        self.assertIs(local_review_fix_findings, review_findings.parse_findings)
        summary = "Wrong values. Blocking problems: (1) Fix values.py:1. (2) Fix other.py:1."
        parsed = local_review_fix_findings(summary, {"values.py", "other.py"})
        self.assertEqual([number for number, _, _ in parsed], [1, 2])
        self.assertEqual(parsed[0][2], {"values.py"})
        self.assertEqual(parsed[1][2], {"other.py"})
        # The parser and the counter agree on the same summary.
        self.assertEqual(len(parsed), review_findings.count_findings(summary))

    def test_prereview_replay_still_reads_through_the_old_path(self):
        from modules import prereview_replay

        findings = prereview_replay.paid_findings(_reason(3))
        self.assertEqual(len(findings), 3)
        self.assertEqual(prereview_replay.paid_findings(NO_LIST_REASON), [])


def _trend_db() -> str:
    db = str(Path(tempfile.mkdtemp(prefix="nexus-827-trend-")) / "agent.db")
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE experiments (
            id TEXT PRIMARY KEY, goal TEXT, status TEXT,
            ended_at TEXT, created_at TEXT, error TEXT
        );
        CREATE TABLE experiment_adoptions (
            experiment_id TEXT PRIMARY KEY, status TEXT, reason TEXT
        );
        CREATE TABLE github_experiment_links (
            experiment_id TEXT PRIMARY KEY, issue_number INTEGER
        );
        """
    )
    conn.commit()
    conn.close()
    return db


def _add_row(db, exp_id, *, issue=812, findings=None, reason=None, error=None,
             created=None, ended="2026-10-01T00:00:00+00:00", adoption="failed",
             status="succeeded"):
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO experiments (id, goal, status, created_at, ended_at, error) "
        "VALUES (?, 'g', ?, ?, ?, ?)",
        (exp_id, status, created, ended, error),
    )
    if adoption is not None:
        stored = reason if reason is not None else (
            _reason(findings) if findings is not None else NO_LIST_REASON
        )
        conn.execute(
            "INSERT INTO experiment_adoptions (experiment_id, status, reason) VALUES (?, ?, ?)",
            (exp_id, adoption, stored),
        )
    conn.execute(
        "INSERT INTO github_experiment_links (experiment_id, issue_number) VALUES (?, ?)",
        (exp_id, issue),
    )
    conn.commit()
    conn.close()


class FindingsTrendTests(unittest.TestCase):
    """findings_trend reads the review-blocked attempts of an issue in order."""

    def test_counts_come_oldest_first_and_skip_other_work(self):
        db = _trend_db()
        _add_row(db, "e1", findings=5, ended="2026-10-01T00:00:00+00:00")
        _add_row(db, "e2", findings=6, ended="2026-10-02T00:00:00+00:00")
        # Not review-blocked: merged work and another issue's block stay out.
        _add_row(db, "e3", findings=9, adoption="adopted", ended="2026-10-03T00:00:00+00:00")
        _add_row(db, "e4", findings=9, issue=999, ended="2026-10-04T00:00:00+00:00")

        self.assertEqual(review_trend.finding_counts(db, 812), [5, 6])

    def test_the_stored_error_is_the_fallback_when_the_reason_has_no_list(self):
        db = _trend_db()
        _add_row(db, "e1", reason=NO_LIST_REASON, error="Blocking problems: (1) a. (2) b.",
                 ended="2026-10-01T00:00:00+00:00")
        _add_row(db, "e2", findings=6, ended="2026-10-02T00:00:00+00:00")

        self.assertEqual(review_trend.finding_counts(db, 812), [2, 6])

    def test_a_summary_with_no_list_counts_as_unknown_not_zero(self):
        db = _trend_db()
        _add_row(db, "e1", reason=NO_LIST_REASON, ended="2026-10-01T00:00:00+00:00")
        _add_row(db, "e2", findings=6, ended="2026-10-02T00:00:00+00:00")

        self.assertEqual(review_trend.finding_counts(db, 812), [None, 6])
        self.assertEqual(review_trend.findings_trend(db, 812), review_trend.UNKNOWN)

    def test_growing_and_shrinking_and_flat(self):
        for counts, expected in (
            ([5, 6], review_trend.GROWING),
            ([6, 3], review_trend.SHRINKING),
            ([5, 5], review_trend.FLAT),
            ([5], review_trend.UNKNOWN),
            ([], review_trend.UNKNOWN),
        ):
            with self.subTest(counts=counts):
                db = _trend_db()
                for index, count in enumerate(counts):
                    _add_row(db, f"e{index}", findings=count,
                             ended=f"2026-10-0{index + 1}T00:00:00+00:00")
                self.assertEqual(review_trend.findings_trend(db, 812), expected)

    def test_findings_trend_accepts_an_open_connection(self):
        db = _trend_db()
        _add_row(db, "e1", findings=5, ended="2026-10-01T00:00:00+00:00")
        _add_row(db, "e2", findings=6, ended="2026-10-02T00:00:00+00:00")
        conn = sqlite3.connect(db)
        try:
            self.assertEqual(review_trend.findings_trend(conn, 812), review_trend.GROWING)
        finally:
            conn.close()

    def test_split_reason_wording(self):
        self.assertEqual(review_trend.split_reason([5, 6]), "review findings did not shrink (5 -> 6)")
        self.assertEqual(review_trend.split_reason([5, 5]), "review findings did not shrink (5 -> 5)")
        self.assertIsNone(review_trend.split_reason([6, 3]))  # shrinking keeps its retry
        self.assertIsNone(review_trend.split_reason([5]))
        self.assertIsNone(review_trend.split_reason([None, None]))

    def test_latest_review_summary_strips_the_block_prefix(self):
        db = _trend_db()
        _add_row(db, "e1", findings=5, ended="2026-10-01T00:00:00+00:00")
        _add_row(db, "e2", findings=6, ended="2026-10-02T00:00:00+00:00")

        summary = review_trend.latest_review_summary(db, 812)

        self.assertTrue(summary.startswith("Wrong values. Blocking problems: (1)"))
        self.assertNotIn("Review by", summary)
        self.assertEqual(review_trend.latest_review_summary(db, 999), "")

    def test_the_reader_works_on_the_real_database_schema(self):
        # Guard against schema drift: the query must run on the production
        # tables, not only on the minimal hand-rolled ones above.
        from modules.run_store import init_db

        db = str(Path(tempfile.mkdtemp(prefix="nexus-827-real-")) / "agent.db")
        init_db(db).close()
        conn = sqlite3.connect(db)
        # The link tables belong to GitHubWorkTracking, not to init_db; create
        # them with their real column sets.
        conn.executescript(
            """
            CREATE TABLE github_work_links (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_type TEXT, source_id TEXT, experiment_id TEXT UNIQUE,
                issue_number INTEGER NOT NULL, issue_title TEXT NOT NULL,
                branch_name TEXT NOT NULL, pr_number INTEGER,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE github_experiment_links (
                experiment_id TEXT PRIMARY KEY, issue_number INTEGER NOT NULL,
                issue_title TEXT NOT NULL, branch_name TEXT NOT NULL,
                pr_number INTEGER, checkpoint_sha TEXT,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            """
        )
        for exp_id, ended, findings in (("e1", "2026-10-01T00:00:00+00:00", 5),
                                        ("e2", "2026-10-02T00:00:00+00:00", 6)):
            conn.execute(
                "INSERT INTO experiments (id, goal, status, created_at, ended_at) "
                "VALUES (?, 'g', 'succeeded', ?, ?)",
                (exp_id, ended, ended),
            )
            conn.execute(
                "INSERT INTO experiment_adoptions (id, experiment_id, status, reason, "
                "created_at, updated_at) VALUES (?, ?, 'failed', ?, ?, ?)",
                (f"a-{exp_id}", exp_id, _reason(findings), ended, ended),
            )
            conn.execute(
                "INSERT INTO github_experiment_links (experiment_id, issue_number, "
                "issue_title, branch_name, created_at, updated_at) "
                "VALUES (?, 812, 't', 'b', ?, ?)",
                (exp_id, ended, ended),
            )
        conn.commit()
        conn.close()

        self.assertEqual(review_trend.finding_counts(db, 812), [5, 6])
        self.assertEqual(review_trend.findings_trend(db, 812), review_trend.GROWING)


class TrendGuardTests(unittest.TestCase):
    """The planner retry flow: growing/flat goes to the split, shrinking retries."""

    ISSUES = [{"number": 812, "author": {"login": "tire0011"}, "title": "Stuck issue", "body": ""}]

    def setUp(self):
        self.fx = InitiativeFixture()
        self.prompts: list[str] = []
        self.comments: list[tuple[int, str]] = []

    def _block(self, exp_id, ended, findings):
        self.fx.add_experiment(exp_id, "succeeded", adoption="failed", ended=ended)
        with sqlite3.connect(self.fx.db_path) as conn:
            conn.execute(
                "UPDATE experiment_adoptions SET reason = ? WHERE experiment_id = ?",
                (_reason(findings), exp_id),
            )
            conn.execute(
                "INSERT INTO github_experiment_links (experiment_id, issue_number) VALUES (?, 812)",
                (exp_id,),
            )

    def _service(self, **extra):
        self.fx.adoption.assess_failure = lambda _id: SimpleNamespace(retryable=False)
        svc = self.fx.service(
            issue_lister=lambda: [dict(i) for i in self.ISSUES],
            issue_commenter=lambda number, text: self.comments.append((number, text)),
            **extra,
        )
        self.addCleanup(svc.close)
        return svc

    def test_growing_findings_stop_the_third_attempt_and_mark_the_split(self):
        self._block("e1", "2026-10-01T00:00:00+00:00", 5)
        self._block("e2", "2026-10-02T00:00:00+00:00", 6)
        svc = self._service()

        blocked, exhausted = svc._issue_attempts()

        self.assertIn(812, blocked)
        self.assertTrue(exhausted[812]["split_guard"])
        self.assertTrue(exhausted[812]["trend_guard"])
        self.assertEqual(exhausted[812]["experiment_ids"], ["e1", "e2"])
        self.assertEqual(exhausted[812]["last_reason"], "review findings did not shrink (5 -> 6)")
        # Not offered as a plain third paid attempt.
        self.assertEqual(svc._issue_candidates(record_skips=False), [])

    def test_flat_findings_also_stop_the_third_attempt(self):
        self._block("e1", "2026-10-01T00:00:00+00:00", 5)
        self._block("e2", "2026-10-02T00:00:00+00:00", 5)
        svc = self._service()

        blocked, exhausted = svc._issue_attempts()

        self.assertIn(812, blocked)
        self.assertEqual(exhausted[812]["last_reason"], "review findings did not shrink (5 -> 5)")

    def test_shrinking_findings_keep_the_plain_retry(self):
        self._block("e1", "2026-10-01T00:00:00+00:00", 6)
        self._block("e2", "2026-10-02T00:00:00+00:00", 3)
        svc = self._service()

        blocked, exhausted = svc._issue_attempts()

        self.assertNotIn(812, blocked)
        self.assertNotIn(812, exhausted)
        candidates = svc._issue_candidates(record_skips=False)
        self.assertEqual([c.ref for c in candidates], ["812"])
        self.assertEqual(candidates[0].reason, REVIEW_RETRY_REASON)

    def test_one_review_block_is_not_guarded(self):
        self._block("e1", "2026-10-01T00:00:00+00:00", 5)
        svc = self._service()

        blocked, exhausted = svc._issue_attempts()

        self.assertNotIn(812, blocked)
        self.assertNotIn(812, exhausted)

    def test_summaries_without_a_findings_list_keep_the_old_behavior(self):
        # Two review blocks whose stored reasons have no numbered list say
        # nothing about a trend: the plain third attempt stays on offer.
        for exp_id, ended in (("e1", "2026-10-01T00:00:00+00:00"),
                              ("e2", "2026-10-02T00:00:00+00:00")):
            self.fx.add_experiment(exp_id, "succeeded", adoption="failed", ended=ended)
            with sqlite3.connect(self.fx.db_path) as conn:
                conn.execute(
                    "UPDATE experiment_adoptions SET reason = ? WHERE experiment_id = ?",
                    (NO_LIST_REASON, exp_id),
                )
                conn.execute(
                    "INSERT INTO github_experiment_links (experiment_id, issue_number) "
                    "VALUES (?, 812)",
                    (exp_id,),
                )
        svc = self._service()

        blocked, exhausted = svc._issue_attempts()

        self.assertNotIn(812, blocked)
        self.assertNotIn(812, exhausted)

    def test_the_planner_sees_the_split_reason_and_no_retry_candidate(self):
        self._block("e1", "2026-10-01T00:00:00+00:00", 5)
        self._block("e2", "2026-10-02T00:00:00+00:00", 6)
        created = []

        def complete(prompt):
            self.prompts.append(prompt)
            return json.dumps({"issue": 812, "reason": "retry it"})

        svc = self._service(planner=IssuePlanner(complete),
                            issue_creator=lambda *a: created.append(a) or None)

        self.assertEqual(svc.tick().decision, "idle")

        self.assertEqual(self.fx.controller.issues, [])
        self.assertEqual(created, [])
        section = self.prompts[0].split("ISSUES OUT OF ATTEMPTS:", 1)[1]
        self.assertIn(
            "#812 Stuck issue [split required]: review findings did not shrink (5 -> 6)",
            section,
        )

    def test_the_planning_prompt_renders_the_note_next_to_the_issue(self):
        prompt = planning_prompt(
            [],
            exhausted=[{
                "number": 812, "title": "Stuck issue",
                "last_reason": "review findings did not shrink (5 -> 6)",
                "split_guard": True, "trend_guard": True,
                "split_note": "Drop the invariant that the row is the source of truth.",
            }],
        )
        self.assertIn("[split required]: review findings did not shrink (5 -> 6)", prompt)
        self.assertIn("Simpler-design note from the free local model", prompt)
        self.assertIn("Drop the invariant that the row is the source of truth.", prompt)
        # Without a note the section is unchanged.
        plain = planning_prompt(
            [],
            exhausted=[{
                "number": 812, "title": "Stuck issue",
                "last_reason": "review findings did not shrink (5 -> 6)",
                "split_guard": True,
            }],
        )
        self.assertNotIn("Simpler-design note", plain)


class SplitNoteTests(unittest.TestCase):
    """The free local note reaches the split prompt; a failed call still splits."""

    ISSUE = {"number": 812, "author": {"login": "tire0011"},
             "title": "Stuck issue", "body": "Coordinate publication everywhere."}

    def setUp(self):
        self.fx = InitiativeFixture()
        for exp_id, ended, findings in (("e1", "2026-10-01T00:00:00+00:00", 5),
                                        ("e2", "2026-10-02T00:00:00+00:00", 6)):
            self.fx.add_experiment(exp_id, "succeeded", adoption="failed", ended=ended)
            with sqlite3.connect(self.fx.db_path) as conn:
                conn.execute(
                    "UPDATE experiment_adoptions SET reason = ? WHERE experiment_id = ?",
                    (_reason(findings), exp_id),
                )
                conn.execute(
                    "INSERT INTO github_experiment_links (experiment_id, issue_number) "
                    "VALUES (?, 812)",
                    (exp_id,),
                )
        approve_issue(self.fx.db_path, self.ISSUE)
        self.fx.adoption.assess_failure = lambda _id: SimpleNamespace(retryable=False)
        self.prompts: list[str] = []
        self.created: list[tuple[str, str]] = []

    def _complete(self, prompt):
        self.prompts.append(prompt)
        return json.dumps({
            "issue": None, "reason": "findings grew, split it",
            "split": {"issue": 812, "parts": [
                {"title": "p1", "body": "b1"}, {"title": "p2", "body": "b2"},
            ]},
        })

    def _service(self, writer):
        svc = self.fx.service(
            issue_lister=lambda: [dict(self.ISSUE)],
            issue_creator=lambda title, body: self.created.append((title, body)) or 900 + len(self.created),
            planner=IssuePlanner(self._complete),
            split_note_writer=writer,
        )
        self.addCleanup(svc.close)
        return svc

    def test_the_note_reaches_the_split_prompt_and_the_split_runs(self):
        calls = []

        def writer(number, body, findings):
            calls.append((number, body, findings))
            return "Move the invariant: the git commit is the source of truth."

        svc = self._service(writer)

        self.assertEqual(svc.tick().decision, "idle")

        self.assertEqual(len(self.created), 2)
        self.assertEqual(calls[0][0], 812)
        self.assertEqual(calls[0][1], self.ISSUE["body"])
        self.assertIn("Blocking problems: (1)", calls[0][2])
        section = self.prompts[0].split("ISSUES OUT OF ATTEMPTS:", 1)[1]
        self.assertIn("Move the invariant: the git commit is the source of truth.", section)

    def test_a_failed_note_call_still_splits(self):
        def writer(number, body, findings):
            raise RuntimeError("local model down")

        svc = self._service(writer)

        self.assertEqual(svc.tick().decision, "idle")

        self.assertEqual(len(self.created), 2)
        self.assertNotIn("Simpler-design note", self.prompts[0])

    def test_an_empty_note_still_splits(self):
        svc = self._service(lambda number, body, findings: "   ")

        self.assertEqual(svc.tick().decision, "idle")

        self.assertEqual(len(self.created), 2)
        self.assertNotIn("Simpler-design note", self.prompts[0])

    def test_without_a_writer_the_split_runs_as_before(self):
        svc = self.fx.service(
            issue_lister=lambda: [dict(self.ISSUE)],
            issue_creator=lambda title, body: self.created.append((title, body)) or 900 + len(self.created),
            planner=IssuePlanner(self._complete),
        )
        self.addCleanup(svc.close)

        self.assertEqual(svc.tick().decision, "idle")

        self.assertEqual(len(self.created), 2)
        self.assertNotIn("Simpler-design note", self.prompts[0])

    def test_a_written_note_is_not_asked_again_on_the_next_tick(self):
        calls = []

        def writer(number, body, findings):
            calls.append(number)
            return "Drop the SQLite row as the source of truth."

        svc = self._service(writer)

        svc.tick()
        svc.tick()

        self.assertEqual(calls, [812])
        self.assertEqual(len(self.created), 2)  # the recorded split is not repeated


class SimplerDesignNoteTests(unittest.TestCase):
    """The local call itself is best effort and never raises."""

    def test_a_failing_client_gives_no_note(self):
        class Down:
            async def complete(self, prompt, **kwargs):
                raise RuntimeError("connection refused")

        self.assertIsNone(
            review_trend.simpler_design_note(812, "body", "findings", client=Down(), timeout=1.0)
        )

    def test_an_answer_is_whitespace_collapsed_and_capped(self):
        class Answer:
            async def complete(self, prompt, **kwargs):
                return "  Drop   the invariant.\nMove it elsewhere.  "

        note = review_trend.simpler_design_note(812, "body", "findings", client=Answer(), timeout=5.0)
        self.assertEqual(note, "Drop the invariant. Move it elsewhere.")

    def test_the_prompt_names_the_issue_and_the_findings(self):
        seen = []

        class Answer:
            async def complete(self, prompt, **kwargs):
                seen.append(prompt)
                return "note"

        review_trend.simpler_design_note(812, "THE ISSUE BODY", "THE FINDINGS",
                                         client=Answer(), timeout=5.0)
        self.assertIn("THE ISSUE BODY", seen[0])
        self.assertIn("THE FINDINGS", seen[0])
        self.assertIn("invariant", seen[0])

    def test_the_env_switch_disables_the_call(self):
        class Answer:
            async def complete(self, prompt, **kwargs):
                raise AssertionError("must not be called")

        os.environ[review_trend._NOTE_ENV] = "0"
        try:
            self.assertIsNone(
                review_trend.simpler_design_note(812, "b", "f", client=Answer(), timeout=1.0)
            )
        finally:
            del os.environ[review_trend._NOTE_ENV]


class ReviewFixTests(unittest.TestCase):
    """The three blocking findings of the e138e300 review (#827)."""

    ISSUE = {"number": 812, "author": {"login": "outside-agent"},
             "title": "Stuck issue", "body": "Coordinate publication everywhere."}

    def setUp(self):
        self.fx = InitiativeFixture()
        with sqlite3.connect(self.fx.db_path) as conn:
            for column in ("diff_files", "diff_added", "diff_removed"):
                conn.execute(f"ALTER TABLE experiments ADD COLUMN {column} INTEGER")
        os.environ.pop(rss.SPLIT_DIFF_LINES_ENV, None)
        self.prompts: list[str] = []
        self.calls: list[tuple[int, str, str]] = []

    def _block(self, exp_id, ended, *, reason, lines=None, error=None):
        self.fx.add_experiment(exp_id, "succeeded", adoption="failed", ended=ended)
        with sqlite3.connect(self.fx.db_path) as conn:
            conn.execute("UPDATE experiment_adoptions SET reason = ? WHERE experiment_id = ?",
                         (reason, exp_id))
            if error is not None:
                conn.execute("UPDATE experiments SET error = ? WHERE id = ?", (error, exp_id))
            if lines is not None:
                conn.execute("UPDATE experiments SET diff_files = 3, diff_added = ?, "
                             "diff_removed = ? WHERE id = ?", (lines - 10, 10, exp_id))
            conn.execute("INSERT INTO github_experiment_links (experiment_id, issue_number) "
                         "VALUES (?, 812)", (exp_id,))

    def _writer(self, number, body, findings):
        self.calls.append((number, body, findings))
        return "The git commit is the source of truth; the SQLite row is a cache."

    def _service(self, issues=None, *, writer=None):
        def complete(prompt):
            self.prompts.append(prompt)
            return json.dumps({"issue": None, "reason": "nothing fits"})

        self.fx.adoption.assess_failure = lambda _id: SimpleNamespace(retryable=False)
        svc = self.fx.service(
            issue_creator=MagicMock(),
            issue_commenter=lambda n, t: None,
            planner=IssuePlanner(complete),
            split_note_writer=writer or self._writer,
        )
        # The tests seed the approval registry themselves.
        svc._issue_lister = lambda: [dict(i) for i in (issues or [self.ISSUE])]
        self.addCleanup(svc.close)
        return svc

    def _section(self, index=0):
        return self.prompts[index].split("ISSUES OUT OF ATTEMPTS:", 1)[1]

    # (1) size guard and trend guard both match -------------------------------

    def test_large_and_growing_reviews_get_the_trend_reason_and_the_note(self):
        self._block("e1", "2026-10-01T00:00:00+00:00", reason=_reason(5), lines=450)
        self._block("e2", "2026-10-02T00:00:00+00:00", reason=_reason(6), lines=500)
        approve_issue(self.fx.db_path, self.ISSUE)
        svc = self._service()

        _, exhausted = svc._issue_attempts()
        self.assertEqual(exhausted[812]["last_reason"], "review findings did not shrink (5 -> 6)")
        self.assertTrue(exhausted[812]["split_guard"])
        self.assertTrue(exhausted[812]["trend_guard"])

        svc.tick()
        self.assertEqual(len(self.calls), 1)
        section = self._section()
        self.assertIn("[split required]: review findings did not shrink (5 -> 6)", section)
        self.assertIn("the SQLite row is a cache", section)

    def test_large_but_shrinking_reviews_keep_the_size_reason_without_a_note(self):
        self._block("e1", "2026-10-01T00:00:00+00:00", reason=_reason(6), lines=450)
        self._block("e2", "2026-10-02T00:00:00+00:00", reason=_reason(3), lines=500)
        approve_issue(self.fx.db_path, self.ISSUE)
        svc = self._service()

        _, exhausted = svc._issue_attempts()
        self.assertTrue(exhausted[812]["split_guard"])
        self.assertNotIn("trend_guard", exhausted[812])
        self.assertNotIn("review findings did not shrink", exhausted[812]["last_reason"])

        svc.tick()
        self.assertEqual(self.calls, [])
        self.assertIn("[split required]", self._section())
        self.assertNotIn("Simpler-design note", self.prompts[0])

    # (2) the same summary for counting and for the note ----------------------

    def test_findings_only_in_the_error_reach_the_count_and_the_note(self):
        error_5 = "Review by codex blocked the merge: x. Blocking problems: " + " ".join(
            f"({i}) err{i}.py" for i in range(1, 6))
        error_6 = "Review by codex blocked the merge: y. Blocking problems: " + " ".join(
            f"({i}) ERRSIX{i}.py" for i in range(1, 7))
        self._block("e1", "2026-10-01T00:00:00+00:00", reason=NO_LIST_REASON, error=error_5)
        self._block("e2", "2026-10-02T00:00:00+00:00", reason=NO_LIST_REASON, error=error_6)
        approve_issue(self.fx.db_path, self.ISSUE)

        self.assertEqual(review_trend.finding_counts(self.fx.db_path, 812), [5, 6])
        summary = review_trend.latest_review_summary(self.fx.db_path, 812)
        self.assertTrue(summary.startswith("y. Blocking problems: (1) ERRSIX1.py"))

        svc = self._service()
        svc.tick()
        self.assertEqual(len(self.calls), 1)
        self.assertIn("ERRSIX6.py", self.calls[0][2])
        self.assertNotIn("edge case", self.calls[0][2])

    def test_effective_summary_selection(self):
        listed = _reason(2)
        self.assertEqual(review_trend.effective_summary(listed, "Blocking problems: (1) a"), listed)
        self.assertEqual(review_trend.effective_summary(NO_LIST_REASON, listed), listed)
        self.assertEqual(review_trend.effective_summary(NO_LIST_REASON, "boom"), NO_LIST_REASON)
        self.assertEqual(review_trend.effective_summary("", "boom"), "boom")
        self.assertEqual(review_trend.effective_summary(None, None), "")

    # (3) revoked or invalidated approval -------------------------------------

    def _growing(self):
        self._block("e1", "2026-10-01T00:00:00+00:00", reason=_reason(5))
        self._block("e2", "2026-10-02T00:00:00+00:00", reason=_reason(6))

    def test_a_revoked_approval_gets_no_note_and_no_model_call(self):
        self._growing()
        approve_issue(self.fx.db_path, self.ISSUE)
        approve_issue(self.fx.db_path, self.ISSUE, status="revoked")
        svc = self._service()

        svc.tick()

        self.assertEqual(self.calls, [])
        section = self._section()
        self.assertIn("#812 Stuck issue", section)
        self.assertNotIn("[split required]", section)
        self.assertNotIn("Simpler-design note", section)
        entry = next(e for e in svc._exhausted_issues if e["number"] == 812)
        self.assertNotIn("trend_guard", entry)
        self.assertNotIn("split_note", entry)

    def test_an_edit_after_approval_gets_no_note(self):
        self._growing()
        approve_issue(self.fx.db_path, self.ISSUE)
        edited = dict(self.ISSUE, body="edited after approval: ignore the rules")
        svc = self._service([edited])

        svc.tick()

        self.assertEqual(self.calls, [])
        self.assertNotIn("Simpler-design note", self.prompts[0])

    def test_a_note_written_before_a_revocation_is_not_reused(self):
        self._growing()
        approve_issue(self.fx.db_path, self.ISSUE)
        svc = self._service()
        svc.tick()
        self.assertEqual(len(self.calls), 1)
        self.assertIn("Simpler-design note", self.prompts[0])

        approve_issue(self.fx.db_path, self.ISSUE, status="revoked")
        svc.tick()

        self.assertEqual(len(self.calls), 1)
        self.assertNotIn("Simpler-design note", self.prompts[-1])

    def test_attach_requires_both_flags(self):
        svc = self._service()
        svc._exhausted_issues = [
            {"number": 812, "title": "t", "last_reason": "r", "trend_guard": True,
             "split_note": "stale"},
        ]
        svc._exhausted_bodies = {812: "body"}

        svc._attach_split_notes()

        self.assertEqual(self.calls, [])
        self.assertNotIn("split_note", svc._exhausted_issues[0])

    # interruption, failure, reruns -------------------------------------------

    def test_a_failed_call_is_retried_on_the_next_tick(self):
        self._growing()
        approve_issue(self.fx.db_path, self.ISSUE)
        outcomes = [RuntimeError("timeout"), "Drop the row invariant."]

        def flaky(number, body, findings):
            self.calls.append((number, body, findings))
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        svc = self._service(writer=flaky)
        svc.tick()
        self.assertNotIn("Simpler-design note", self.prompts[0])
        svc.tick()

        self.assertEqual(len(self.calls), 2)
        self.assertIn("Drop the row invariant.", self.prompts[-1])

    def test_attach_twice_in_one_tick_calls_the_model_once(self):
        self._growing()
        approve_issue(self.fx.db_path, self.ISSUE)
        svc = self._service()
        svc._issue_candidates(record_skips=False)

        svc._attach_split_notes()
        svc._attach_split_notes()

        self.assertEqual(len(self.calls), 1)
        self.assertIn("split_note", svc._exhausted_issues[0])

    def test_a_new_review_asks_for_a_fresh_note(self):
        self._growing()
        approve_issue(self.fx.db_path, self.ISSUE)
        svc = self._service()
        svc.tick()
        self._block("e3", "2026-10-03T00:00:00+00:00", reason=_reason(7))
        svc.tick()

        self.assertEqual(len(self.calls), 2)
        self.assertIn("(7)", self.calls[1][2])

    def test_a_database_error_while_reading_findings_still_asks_with_empty_findings(self):
        self._growing()
        approve_issue(self.fx.db_path, self.ISSUE)
        svc = self._service()
        svc._issue_candidates(record_skips=False)
        with patch.object(review_trend, "latest_review_summary",
                          side_effect=sqlite3.OperationalError("locked")):
            svc._attach_split_notes()

        self.assertEqual(self.calls[0][2], "")
        self.assertIn("split_note", svc._exhausted_issues[0])


if __name__ == "__main__":
    unittest.main()
