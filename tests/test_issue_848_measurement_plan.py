"""#848 (review follow-up for #715 / PR #847): the measurement plan document.

The mistral review of PR #847 deferred the issue's own measure - repeat rate
of the same failure reason per 20 experiments before vs after, and
prompt-size-within-budget on live runs - because it needs production data
post-merge. The deliverable is docs/measurements/715_followup.md: metric
definitions, data sources, collection workflow, data quality checks, required
telemetry fields, retention, scheduling, acceptance criteria, owners, and a
placeholder verification script.

These tests pin the document: every required section is present, the embedded
placeholder script is syntactically valid Python and actually works end-to-end
against a synthetic snapshot database (before/after recurrence windows split at
the PR #847 merge boundary, M2 budget check, live-DB refusal, insufficient
data), and the constants the doc cites match the code they describe.

In-memory/tmp only; no production database, no network, no paid calls.
"""

from __future__ import annotations

import inspect
import io
import json
import re
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path

from modules import experiment_lessons
from modules.experiment_lessons import failure_recurrence_stats
from modules.run_store import init_db

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "measurements" / "715_followup.md"
MERGE_COMMIT = "178a1c23b45aba8b291d57bee6641264866e08b0"

REQUIRED_SECTIONS = [
    "metric definitions",
    "data sources",
    "data collection workflow",
    "data quality checks",
    "required telemetry fields",
    "data retention",
    "scheduling",
    "acceptance criteria",
    "owners",
    "verification script placeholder",
    "results log",
]

# 20 distinct non-stopword reasons (NATO alphabet) for the after-window.
AFTER_REASONS = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    "quebec", "romeo", "sierra", "tango",
]
BEFORE_ERROR = "recurring failure: monotonic budget delta in the timing check"


def _load_placeholder() -> dict:
    """Extract and exec the single python block embedded in the plan doc."""
    text = DOC.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    assert len(blocks) == 1, f"expected exactly one python block in {DOC}, found {len(blocks)}"
    code = blocks[0]
    compiled = compile(code, "715_followup_placeholder.py", "exec")
    namespace: dict = {"__name__": "issue848_placeholder"}
    exec(compiled, namespace)
    return namespace


def _add_experiment(conn: sqlite3.Connection, exp_id: str, created_at: str, error: str) -> None:
    conn.execute(
        """INSERT INTO experiments
           (id, goal, status, created_at, source_type, source_id, error)
           VALUES (?, ?, 'failed', ?, 'issue', '900', ?)""",
        (exp_id, "GitHub Issue #900: synthetic measurement fixture", created_at, error),
    )


def _build_snapshot_db(path: Path, *, before_n: int = 20, after_n: int = 20) -> str:
    """Synthetic snapshot: *before_n* repeating failures before the PR #847
    merge boundary plus one older distinct one, *after_n* distinct failures
    after it."""
    conn = init_db(str(path))
    try:
        # One extra, older experiment with a distinct reason: the before window
        # must be the *newest* 20, so this row must not enter the window.
        _add_experiment(conn, "old-0", "2026-11-01T00:00:00+00:00",
                        "ancient unique failure: quasar drift")
        before_base = datetime(2026, 11, 20, tzinfo=timezone.utc)
        after_base = datetime(2026, 11, 28, tzinfo=timezone.utc)
        for i in range(before_n):
            created = (before_base + timedelta(hours=i)).isoformat()
            _add_experiment(conn, f"before-{i:02d}", created, BEFORE_ERROR)
        for i in range(after_n):
            created = (after_base + timedelta(hours=i)).isoformat()
            _add_experiment(conn, f"after-{i:02d}", created,
                            f"distinct failure reason {AFTER_REASONS[i % len(AFTER_REASONS)]}")
        # M2 telemetry that exists today: injections and worker-audit runs.
        for i in range(3):
            conn.execute(
                "INSERT INTO experiment_lesson_injections (lesson_id, experiment_id, injected_at)"
                " VALUES (?, ?, ?)",
                (f"lesson-{i}", f"after-{i:02d}", "2026-11-28T01:00:00+00:00"),
            )
        for kind, tokens in (("implementation", 42000), ("implementation_repair", 51000)):
            conn.execute(
                """INSERT INTO runs
                   (timestamp, provider, model, input_description, input_tokens,
                    output_tokens, total_tokens, runtime_ms, estimated_cost,
                    actual_cost, cost_status, success, error, run_kind)
                   VALUES (?, 'codex', 'codex', 'task[:500]', ?, 100, ?, 1000,
                           NULL, NULL, 'estimated', 1, NULL, ?)""",
                ("2026-11-28T00:30:00+00:00", tokens, tokens + 100, kind),
            )
        conn.commit()
    finally:
        conn.close()
    return str(path)


class MeasurementPlanDocTests(unittest.TestCase):
    def test_doc_exists_and_covers_every_required_section(self):
        self.assertTrue(DOC.is_file(), f"missing plan document {DOC}")
        text = DOC.read_text(encoding="utf-8")
        for section in REQUIRED_SECTIONS:
            pattern = rf"^#{{1,4}}\s.*{re.escape(section)}"
            self.assertRegex(
                text, re.compile(pattern, re.M | re.I),
                f"{DOC.name} is missing a section on '{section}'",
            )

    def test_doc_names_the_measure_boundary_and_sources(self):
        text = DOC.read_text(encoding="utf-8")
        for needle in (
            "failure_recurrence_stats",
            "178a1c2",                      # merge commit of PR #847 / #715
            "2026-11-27T20:31:58+00:00",    # its UTC timestamp
            "NEXUS_PROD_DB_SNAPSHOT",
            "LESSONS_SECTION_MAX_CHARS",
            "experiment_lesson_injections",
            "runs.input_tokens",
            "docs/evidence/issue-848",
            "issue #848",
        ):
            self.assertIn(needle, text, f"{DOC.name} should mention {needle!r}")

    def test_doc_constants_match_the_code(self):
        ns = _load_placeholder()
        self.assertEqual(ns["LESSONS_SECTION_MAX_CHARS"],
                         experiment_lessons.LESSONS_SECTION_MAX_CHARS)
        self.assertEqual(ns["WINDOW"], 20)
        self.assertEqual(
            inspect.signature(failure_recurrence_stats).parameters["window"].default, 20
        )
        # The boundary default must be the merge commit's UTC timestamp.
        boundary = ns["_parse_ts"](ns["DEFAULT_BOUNDARY"])
        self.assertEqual(boundary, datetime(2026, 11, 27, 20, 31, 58, tzinfo=timezone.utc))
        git = shutil.which("git")
        if git is None:
            self.skipTest("git not available to cross-check the merge commit")
        probe = subprocess.run(
            [git, "-C", str(ROOT), "cat-file", "-e", MERGE_COMMIT],
            capture_output=True,
        )
        if probe.returncode != 0:
            self.skipTest(f"commit {MERGE_COMMIT} not present in this clone")
        stamp = subprocess.run(
            [git, "-C", str(ROOT), "show", "-s", "--format=%cI", MERGE_COMMIT],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        commit_utc = datetime.fromisoformat(stamp).astimezone(timezone.utc)
        self.assertEqual(boundary, commit_utc,
                         "DEFAULT_BOUNDARY in the placeholder must equal the "
                         "merge commit timestamp in UTC")


class PlaceholderScriptTests(unittest.TestCase):
    def setUp(self):
        self.ns = _load_placeholder()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = _build_snapshot_db(Path(self.tmp.name) / "snapshot.db")

    def test_placeholder_block_compiles_and_exposes_the_api(self):
        for name in ("recurrence_before_after", "prompt_size_within_budget",
                     "evaluate", "main", "_window_ids", "_window_copy", "_parse_ts"):
            self.assertIn(name, self.ns)

    def test_end_to_end_before_after_recurrence_and_budget(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = self.ns["main"](["--db", self.db])
        self.assertEqual(code, 0, "happy-path measurement must pass AC1 and AC2")
        payload = json.loads(out.getvalue())

        rec = payload["recurrence"]
        self.assertEqual(rec["before_window_size"], 20)
        self.assertEqual(rec["after_window_size"], 20)
        # Before: 20 identical failure reasons on one source -> 19 repeats.
        self.assertEqual(rec["before"]["failure_events"], 20)
        self.assertEqual(rec["before"]["repeated"], 19)
        self.assertEqual(rec["before"]["repeat_rate"], 0.95)
        # After: 20 distinct reasons -> no repeats.
        self.assertEqual(rec["after"]["failure_events"], 20)
        self.assertEqual(rec["after"]["repeated"], 0)
        self.assertEqual(rec["after"]["repeat_rate"], 0.0)
        self.assertEqual(rec["repeat_rate_delta"], -0.95)
        self.assertTrue(rec["sufficient_data"])

        prompt = payload["prompt_size"]
        self.assertEqual(prompt["lesson_injections"], 3)
        self.assertFalse(prompt["section_chars_telemetry_available"])  # gap G2
        self.assertTrue(prompt["within_budget"])
        self.assertEqual(
            prompt["max_input_tokens_by_run_kind"]["implementation"]["max_input_tokens"],
            42000,
        )

        verdict = payload["verdict"]
        self.assertTrue(verdict["ac1_repeat_rate_after_lower_than_before"])
        self.assertTrue(verdict["ac2_prompt_size_within_budget"])
        self.assertTrue(verdict["passed"])

    def test_window_split_uses_newest_20_per_side(self):
        ns = self.ns
        edge = ns["_parse_ts"](ns["DEFAULT_BOUNDARY"])
        before_ids = ns["_window_ids"](self.db, edge, after=False, window=20)
        after_ids = ns["_window_ids"](self.db, edge, after=True, window=20)
        self.assertEqual(len(before_ids), 20)
        self.assertEqual(len(after_ids), 20)
        # The extra older experiment must be outside the before window.
        self.assertNotIn("old-0", before_ids)
        self.assertTrue(all(i.startswith("before-") for i in before_ids))
        self.assertTrue(all(i.startswith("after-") for i in after_ids))

    def test_over_budget_section_fails_ac2(self):
        conn = sqlite3.connect(self.db)
        try:
            conn.execute("ALTER TABLE experiments ADD COLUMN lessons_section_chars INTEGER")
            conn.execute("UPDATE experiments SET lessons_section_chars=800 WHERE id='after-00'")
            conn.execute("UPDATE experiments SET lessons_section_chars=2000 WHERE id='after-01'")
            conn.commit()
        finally:
            conn.close()
        prompt = self.ns["prompt_size_within_budget"](self.db)
        self.assertTrue(prompt["section_chars_telemetry_available"])
        self.assertEqual(prompt["section_max_chars"], 2000)
        self.assertEqual(prompt["over_budget_sections"], 1)
        self.assertFalse(prompt["within_budget"])
        rec = self.ns["recurrence_before_after"](self.db)
        verdict = self.ns["evaluate"](rec, prompt)
        self.assertTrue(verdict["ac1_repeat_rate_after_lower_than_before"])
        self.assertFalse(verdict["ac2_prompt_size_within_budget"])
        self.assertFalse(verdict["passed"])

    def test_insufficient_data_yields_no_verdict(self):
        db = _build_snapshot_db(Path(self.tmp.name) / "small.db", after_n=5)
        out = io.StringIO()
        with redirect_stdout(out):
            code = self.ns["main"](["--db", db])
        self.assertEqual(code, 1)
        verdict = json.loads(out.getvalue())["verdict"]
        self.assertIsNone(verdict["ac1_repeat_rate_after_lower_than_before"])
        self.assertFalse(verdict["passed"])
        self.assertIn("insufficient data", verdict["reason"])

    def test_repeated_failure_after_merge_fails_ac1(self):
        # Same failure reason repeating in the after window -> AC1 fails.
        conn = sqlite3.connect(self.db)
        try:
            conn.execute("UPDATE experiments SET error=? WHERE id LIKE 'after-%'",
                         (BEFORE_ERROR,))
            conn.commit()
        finally:
            conn.close()
        rec = self.ns["recurrence_before_after"](self.db)
        self.assertEqual(rec["after"]["repeat_rate"], 0.95)
        verdict = self.ns["evaluate"](rec, self.ns["prompt_size_within_budget"](self.db))
        self.assertFalse(verdict["ac1_repeat_rate_after_lower_than_before"])
        self.assertFalse(verdict["passed"])

    def test_refuses_the_live_database(self):
        err = io.StringIO()
        with redirect_stderr(err):
            code = self.ns["main"](["--db", "/var/lib/nexus/agent.db"])
        self.assertEqual(code, 2)
        self.assertIn("snapshot", err.getvalue())

    def test_parse_ts_handles_z_naive_and_garbage(self):
        parse = self.ns["_parse_ts"]
        self.assertEqual(parse("2026-11-27T20:31:58Z"),
                         datetime(2026, 11, 27, 20, 31, 58, tzinfo=timezone.utc))
        self.assertEqual(parse("2026-11-27T20:31:58"),
                         datetime(2026, 11, 27, 20, 31, 58, tzinfo=timezone.utc))
        self.assertEqual(parse("not a timestamp"),
                         datetime.fromtimestamp(0, tz=timezone.utc))


if __name__ == "__main__":
    unittest.main()
