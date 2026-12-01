"""#889 (review follow-up for #887): robust GateRepairReconciler tick counting.

The review of #888 found that OPERATIONS.md counted heartbeats with the
end-of-line-anchored pattern ``grep -c "GateRepairReconciler tick$"``, which
returns 0 as soon as the API log formatter appends anything after the
message (trailing fields). The fix: OPERATIONS.md now uses a broader
no-anchor pattern and points at ``scripts/verify_gate_repair_ticks.py``,
which counts occurrences of ``GateRepairReconciler tick`` regardless of
trailing content and reports the heartbeat cadence for post-deploy
verification. These tests pin the classifier (heartbeat vs. the
``tick done (...)`` / ``tick failed`` outcome lines, with and without
trailing fields), the cadence summary, the CLI, and the doc consistency.

In-memory only; no network, no journalctl, no paid calls.
"""

from __future__ import annotations

import io
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from scripts.verify_gate_repair_ticks import (
    DONE,
    FAILED,
    HEARTBEAT,
    classify_line,
    main,
    parse_timestamp,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]


def _journal_line(app_ts: str, message: str, journal_ts: str | None = None) -> str:
    if journal_ts is None:
        stamp = datetime.strptime(app_ts[:19], "%Y-%m-%d %H:%M:%S")
        journal_ts = f"{stamp.strftime('%b')} {stamp.day} {stamp.strftime('%H:%M:%S')}"
    return (
        f"{journal_ts} agent-lab-vm agent-api[4242]: {app_ts} INFO "
        f"modules.experiment_adoption_service: {message}"
    )


class ClassifyLineTests(unittest.TestCase):
    """Heartbeats are matched without an end-of-line anchor (#889)."""

    def test_plain_heartbeat(self) -> None:
        line = _journal_line("2026-11-19 12:00:00,001", "GateRepairReconciler tick")
        self.assertEqual(classify_line(line), HEARTBEAT)

    def test_heartbeat_with_trailing_fields_still_counts(self) -> None:
        # The #889 regression: a "tick$" grep returns 0 for this line.
        line = _journal_line(
            "2026-11-19 12:00:00,001",
            "GateRepairReconciler tick trace_id=abc level=INFO",
        )
        self.assertEqual(classify_line(line), HEARTBEAT)

    def test_outcome_lines_are_not_heartbeats(self) -> None:
        done = _journal_line(
            "2026-11-19 12:01:00,003",
            "GateRepairReconciler tick done (pending_record=True)",
        )
        failed = _journal_line(
            "2026-11-19 12:01:00,004",
            "GateRepairReconciler tick failed",
        )
        self.assertEqual(classify_line(done), DONE)
        self.assertEqual(classify_line(failed), FAILED)

    def test_outcome_lines_with_trailing_fields_are_not_heartbeats(self) -> None:
        done = _journal_line(
            "2026-11-19 12:01:00,003",
            "GateRepairReconciler tick done (pending_record=False) extra=1",
        )
        failed = _journal_line(
            "2026-11-19 12:01:00,004",
            "GateRepairReconciler tick failed traceback=...",
        )
        self.assertEqual(classify_line(done), DONE)
        self.assertEqual(classify_line(failed), FAILED)

    def test_unrelated_lines(self) -> None:
        self.assertIsNone(
            classify_line(
                _journal_line(
                    "2026-11-19 12:00:00,000",
                    "GateRepairReconciler started (interval=60s)",
                )
            )
        )
        self.assertIsNone(classify_line("some other log line"))


class ParseTimestampTests(unittest.TestCase):
    def test_syslog_prefix_and_asctime_prefix(self) -> None:
        line = _journal_line(
            "2026-11-19 12:34:56,789",
            "GateRepairReconciler tick",
            journal_ts="Nov 19 12:00:00",
        )
        # The journal "short" prefix comes first in the line.
        self.assertEqual(
            parse_timestamp(line, default_year=2026), datetime(2026, 11, 19, 12, 0, 0)
        )

    def test_iso_short_output(self) -> None:
        line = "2026-11-19T12:34:56.789012+01:00 agent-lab-vm agent-api[4242]: GateRepairReconciler tick"
        self.assertEqual(parse_timestamp(line), datetime(2026, 11, 19, 12, 34, 56, 789012))

    def test_no_timestamp(self) -> None:
        self.assertIsNone(parse_timestamp("no timestamp here"))


class SummarizeTests(unittest.TestCase):
    def test_counts_and_cadence_over_30_min_window(self) -> None:
        lines = []
        base = datetime(2026, 11, 19, 12, 0, 0)
        for i in range(30):
            stamp = base + timedelta(seconds=60 * i)
            journal_ts = f"{stamp.strftime('%b')} {stamp.day} {stamp.strftime('%H:%M:%S')}"
            app_ts = stamp.strftime("%Y-%m-%d %H:%M:%S") + ",000"
            lines.append(_journal_line(app_ts, "GateRepairReconciler tick", journal_ts))
            lines.append(
                _journal_line(
                    app_ts,
                    f"GateRepairReconciler tick done (pending_record={i % 2 == 0}) extra=1",
                    journal_ts,
                )
            )
        summary = summarize(lines, default_year=2026)
        self.assertEqual(summary.heartbeats, 30)
        self.assertEqual(summary.done, 30)
        self.assertEqual(summary.failed, 0)
        self.assertEqual(summary.tick_lines, 60)
        self.assertEqual(len(summary.heartbeat_times), 30)
        self.assertAlmostEqual(summary.span_seconds, 60 * 29)
        self.assertAlmostEqual(summary.mean_interval_seconds, 60.0)
        self.assertAlmostEqual(summary.expected_heartbeats(60), 30.0)

    def test_heartbeats_with_trailing_fields_feed_cadence(self) -> None:
        lines = [
            "2026-11-19T12:00:00+00:00 h u[1]: GateRepairReconciler tick trace_id=a",
            "2026-11-19T12:01:00+00:00 h u[1]: GateRepairReconciler tick trace_id=b",
            "2026-11-19T12:02:00+00:00 h u[1]: GateRepairReconciler tick done (pending_record=True) x=1",
        ]
        summary = summarize(lines)
        self.assertEqual(summary.heartbeats, 2)
        self.assertEqual(summary.done, 1)
        self.assertAlmostEqual(summary.mean_interval_seconds, 60.0)


class MainTests(unittest.TestCase):
    def _write_log(self, lines: list[str]) -> str:
        tmp = tempfile.NamedTemporaryFile(
            "w", suffix=".log", delete=False, encoding="utf-8"
        )
        with tmp:
            tmp.write("\n".join(lines) + "\n")
        self.addCleanup(Path(tmp.name).unlink)
        return tmp.name

    def test_main_counts_heartbeats_from_file(self) -> None:
        path = self._write_log(
            [
                _journal_line("2026-11-19 12:00:00,000", "GateRepairReconciler tick"),
                _journal_line("2026-11-19 12:01:00,000", "GateRepairReconciler tick extra=1"),
                _journal_line("2026-11-19 12:01:00,001", "GateRepairReconciler tick done (pending_record=True)"),
                _journal_line("2026-11-19 12:02:00,000", "GateRepairReconciler tick failed"),
            ]
        )
        out = io.StringIO()
        with patch("sys.stdout", out):
            rc = main([path, "--year", "2026"])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("heartbeats=2 done=1 failed=1", text)
        self.assertIn("heartbeat_mean_interval_seconds=60.0", text)
        self.assertIn("verdict=OK heartbeats=2", text)

    def test_main_reads_stdin_by_default(self) -> None:
        lines = "\n".join(
            _journal_line("2026-11-19 12:00:00,000", "GateRepairReconciler tick")
            for _ in range(3)
        )
        out = io.StringIO()
        with patch("sys.stdin", io.StringIO(lines + "\n")), patch("sys.stdout", out):
            rc = main([])
        self.assertEqual(rc, 0)
        self.assertIn("heartbeats=3", out.getvalue())

    def test_main_min_heartbeats_gate(self) -> None:
        path = self._write_log(
            [_journal_line("2026-11-19 12:00:00,000", "GateRepairReconciler tick")]
        )
        out = io.StringIO()
        with patch("sys.stdout", out):
            rc = main([path, "--min-heartbeats", "30"])
        self.assertEqual(rc, 1)
        self.assertIn("verdict=FAIL", out.getvalue())


class DocConsistencyTests(unittest.TestCase):
    """OPERATIONS.md and api.py must not keep the brittle anchored pattern."""

    def test_operations_step6_uses_robust_pattern_and_script(self) -> None:
        text = (ROOT / "OPERATIONS.md").read_text(encoding="utf-8")
        self.assertNotIn('GateRepairReconciler tick$"', text)
        self.assertIn('GateRepairReconciler tick(?! (?:done|failed)', text)
        self.assertIn("scripts/verify_gate_repair_ticks.py", text)
        self.assertIn("#889", text)

    def test_api_comment_points_at_robust_pattern(self) -> None:
        text = (ROOT / "api.py").read_text(encoding="utf-8")
        self.assertNotIn('ending in "GateRepairReconciler tick"', text)
        self.assertIn("verify_gate_repair_ticks.py", text)


if __name__ == "__main__":
    unittest.main()
