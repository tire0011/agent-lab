"""#1114: review follow-up for #827 — the empty-header edge in effective_summary.

A review-blocked attempt whose adoption reason carries a ``Blocking problems: ``
header with zero numbered items used to outrank an experiment error that does
list findings: ``count_findings`` returns 0 (not ``None``) for an empty header,
so the reason was treated as authoritative and the error findings were neither
counted nor shown to the note model. :func:`modules.review_trend.effective_summary`
now prefers the error findings when the reason count is 0 and the error count is
positive, so counting and the note input reflect the same non-empty findings.
Temp SQLite only; no network.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules import review_trend

EMPTY_HEADER_REASON = "Review by codex blocked the merge: Wrong values. Blocking problems: none."
NO_LIST_REASON = "Review by codex blocked the merge: edge case"


def _error(findings: int) -> str:
    """A stored experiment error with *findings* numbered findings."""
    items = " ".join(f"({i}) Fix err{i}.py:{i}." for i in range(1, findings + 1))
    return f"Blocking problems: {items}"


def _reason(findings: int) -> str:
    items = " ".join(f"({i}) Fix file{i}.py:{i}." for i in range(1, findings + 1))
    return f"Review by codex blocked the merge: Wrong values. Blocking problems: {items}"


class EffectiveSummaryEdgeTests(unittest.TestCase):
    """The empty-header reason no longer outranks an error with findings."""

    def test_empty_header_reason_yields_to_an_error_with_findings(self):
        # The #1114 edge: reason count 0, error count 3 -> the error wins.
        self.assertEqual(
            review_trend.effective_summary(EMPTY_HEADER_REASON, _error(3)),
            _error(3),
        )

    def test_empty_header_reason_still_wins_when_the_error_has_no_list(self):
        self.assertEqual(
            review_trend.effective_summary(EMPTY_HEADER_REASON, "boom"),
            EMPTY_HEADER_REASON,
        )
        self.assertEqual(review_trend.effective_summary(EMPTY_HEADER_REASON, ""), EMPTY_HEADER_REASON)

    def test_empty_header_reason_wins_over_an_empty_header_error(self):
        # Both count 0: the reason stays authoritative, as before.
        self.assertEqual(
            review_trend.effective_summary(EMPTY_HEADER_REASON, "Blocking problems: none."),
            EMPTY_HEADER_REASON,
        )

    def test_a_reason_with_findings_still_wins(self):
        self.assertEqual(
            review_trend.effective_summary(_reason(2), _error(3)),
            _reason(2),
        )

    def test_a_reason_without_any_list_still_yields_to_the_error(self):
        self.assertEqual(
            review_trend.effective_summary(NO_LIST_REASON, _error(2)),
            _error(2),
        )

    def test_neither_summary_has_a_list(self):
        self.assertEqual(review_trend.effective_summary(NO_LIST_REASON, "boom"), NO_LIST_REASON)
        self.assertEqual(review_trend.effective_summary("", "boom"), "boom")
        self.assertEqual(review_trend.effective_summary(None, None), "")


def _trend_db() -> str:
    db = str(Path(tempfile.mkdtemp(prefix="nexus-1114-trend-")) / "agent.db")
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


def _add_row(db, exp_id, *, issue=812, reason, error=None, ended):
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO experiments (id, goal, status, created_at, ended_at, error) "
        "VALUES (?, 'g', 'succeeded', ?, ?, ?)",
        (exp_id, ended, ended, error),
    )
    conn.execute(
        "INSERT INTO experiment_adoptions (experiment_id, status, reason) VALUES (?, 'failed', ?)",
        (exp_id, reason),
    )
    conn.execute(
        "INSERT INTO github_experiment_links (experiment_id, issue_number) VALUES (?, ?)",
        (exp_id, issue),
    )
    conn.commit()
    conn.close()


class CountingAndNoteConsistencyTests(unittest.TestCase):
    """The counted findings and the note input come from the same summary."""

    def test_the_error_findings_are_counted_and_quoted(self):
        db = _trend_db()
        _add_row(db, "e1", reason=EMPTY_HEADER_REASON, error=_error(3),
                 ended="2026-10-01T00:00:00+00:00")
        _add_row(db, "e2", reason=_reason(4),
                 ended="2026-10-02T00:00:00+00:00")

        # The empty-header row counts its error's 3 findings, not 0.
        self.assertEqual(review_trend.finding_counts(db, 812), [3, 4])
        self.assertEqual(review_trend.findings_trend(db, 812), review_trend.GROWING)

        # The note input quotes the same error findings that were counted.
        summary = review_trend.latest_review_summary(db, 812)
        self.assertTrue(summary.startswith("Wrong values. Blocking problems: (1)"))
        self.assertIn("(4)", summary)

    def test_the_newest_row_is_the_empty_header_one(self):
        db = _trend_db()
        _add_row(db, "e1", reason=_reason(5),
                 ended="2026-10-01T00:00:00+00:00")
        _add_row(db, "e2", reason=EMPTY_HEADER_REASON, error=_error(2),
                 ended="2026-10-02T00:00:00+00:00")

        self.assertEqual(review_trend.finding_counts(db, 812), [5, 2])
        summary = review_trend.latest_review_summary(db, 812)
        # The block prefix is stripped from the error text that won.
        self.assertEqual(summary, _error(2))
        self.assertNotIn("none.", summary)

    def test_an_empty_header_row_without_error_findings_still_counts_zero(self):
        db = _trend_db()
        _add_row(db, "e1", reason=EMPTY_HEADER_REASON,
                 ended="2026-10-01T00:00:00+00:00")
        _add_row(db, "e2", reason=_reason(4),
                 ended="2026-10-02T00:00:00+00:00")

        # Unchanged behavior: a header with no items and no error list counts 0.
        self.assertEqual(review_trend.finding_counts(db, 812), [0, 4])


if __name__ == "__main__":
    unittest.main()
