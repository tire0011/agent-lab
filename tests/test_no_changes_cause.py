"""#908 (part 1): the pure no-changes cause classifier and its read-only CLI."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
from types import SimpleNamespace

import re

from modules.no_changes_cause import (
    _COMPLETED_EVENTS,
    _EDIT_EVENTS,
    _EDIT_TOOLS,
    _FAILED_EVENTS,
    _START_EVENTS,
    _is_edit,
    _worker_completion,
    ALREADY_ON_MAIN,
    ANSWERED_WITHOUT_EDIT,
    EDIT_FORMAT,
    LIMIT_OR_TIMEOUT,
    OTHER,
    OUTSIDE_WORKTREE,
    classify,
    has_worker_failure_tokens,
)
from scripts.no_changes_causes import cause_from_error_token, collect, no_changes_share, read_events
from modules.central_logging import ExperimentLogger, read_log_entries
from modules.codex_worker import CodexResult
from modules.experiment_service import STATUS_NEEDS_REVIEW, ExperimentService
from modules.github_work_tracking import GitHubWorkTrackingError

REPO_ROOT = Path(__file__).resolve().parent.parent
NO_PUBLISHABLE = "implementation produced no publishable source/test/documentation changes"
EDIT_EVENT = {"event": "tool_call", "message": "applied edit to src/a.py", "tool_name": "edit"}


def _worker_result(**overrides) -> CodexResult:
    defaults = dict(
        success=True,
        exit_code=0,
        stdout="",
        stderr="",
        runtime_ms=10,
        timed_out=False,
        stdout_truncated=False,
        stderr_truncated=False,
        thread_id="tid-1",
        final_message="done",
        usage={"input_tokens": 100, "output_tokens": 20},
        task="task",
        working_dir="/agent",
        sandbox="read-only",
        error=None,
    )
    defaults.update(overrides)
    return CodexResult(**defaults)


class WorkerFailureTokenTests(unittest.TestCase):
    """#920: has_worker_failure_tokens also recognizes the #753 usage limits."""

    def test_existing_limit_and_format_tokens(self) -> None:
        for text in ("http_402", "http_429", "timed out", "step limit", "budget",
                     "EditFormatError", "patch rejected", "patch_rejected"):
            self.assertTrue(has_worker_failure_tokens(text), text)

    def test_usage_limit_texts_from_753(self) -> None:
        for text in (
            "You've hit your weekly limit · resets 12pm (UTC)",
            "You've hit your limit · resets 3pm (UTC)",
            "You've hit your session limit · resets 9:30am (UTC)",
            "You've hit your 5-hour limit · resets 5am (UTC)",
            "You've hit your daily limit · resets in 3h",
            "You've hit your usage limit. Try again in 3 hours.",
            "Claude AI usage limit reached|1762300800",
            "Claude usage limit reached",
            "quota exceeded",
            "insufficient_quota",
            "out of credits",
        ):
            self.assertTrue(has_worker_failure_tokens(text), text)

    def test_usage_limit_with_no_publishable_suffix(self) -> None:
        error = "You've hit your weekly limit · resets 12pm (UTC): " + NO_PUBLISHABLE
        self.assertTrue(has_worker_failure_tokens(error))

    def test_plain_empty_diff_text_is_not_a_worker_failure(self) -> None:
        self.assertFalse(has_worker_failure_tokens(NO_PUBLISHABLE))
        self.assertFalse(has_worker_failure_tokens("checkpoint stopped: " + NO_PUBLISHABLE))
        self.assertFalse(has_worker_failure_tokens(None))
        self.assertFalse(has_worker_failure_tokens(""))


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
        events = [
            EDIT_EVENT,
            {"event": "final_answer", "answer": "Already on main, nothing to change."},
            {"event": "tool_result", "message": "Cleanup complete."},
        ]
        self.assertEqual(ALREADY_ON_MAIN, classify(NO_PUBLISHABLE, events))

    def test_answered_without_edit(self) -> None:
        events = [
            {"event": "local_prompt_budget", "level": "INFO"},
            {"event": "tool_call", "tool": "Read"},
            {"event": "tool_call", "tool_name": "Grep"},
            {"event": "tool_call", "tool": "Bash"},
            {"event": "final_answer", "answer": "I inspected the code and stopped."},
            {"event": "tool_result", "message": "Already cached."},
        ]
        self.assertEqual(ANSWERED_WITHOUT_EDIT, classify(NO_PUBLISHABLE, events))

    def test_other_when_an_edit_happened(self) -> None:
        events = [EDIT_EVENT, {"event": "final_answer", "answer": "Done."}]
        self.assertEqual(OTHER, classify(NO_PUBLISHABLE, events))

    def test_precedence_outside_worktree_beats_timeout(self) -> None:
        events = [{"event": "agent_wrote_outside_worktree", "message": "wrote outside"}]
        self.assertEqual(OUTSIDE_WORKTREE, classify("implementation phase timed out", events))

    def test_interrupted_and_retried_attempts(self) -> None:
        started = {"event": "agent_started"}
        answer = {"event": "final_answer", "answer": "Inspected the code."}
        for events, expected in (
            ([], OTHER),
            ([started], OTHER),
            ([started, EDIT_EVENT, {"event": "worker_crashed"}], OTHER),
            ([started, answer, {"event": "worker_crashed"}], OTHER),
            ([started, answer, started], OTHER),
            ([started, EDIT_EVENT, started, answer], ANSWERED_WITHOUT_EDIT),
            ([started, answer, started, answer], ANSWERED_WITHOUT_EDIT),
        ):
            with self.subTest(events=events):
                self.assertEqual(expected, classify(NO_PUBLISHABLE, events))

    def test_completed_codex_transcript_and_partial_rerun(self) -> None:
        records = [
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Nothing to change."}},
            {"type": "item.completed", "item": {"type": "command_execution", "output": "cleanup"}},
            {"type": "turn.completed"},
        ]
        for tail, expected in (([], ALREADY_ON_MAIN), ([{"type": "turn.started"}], OTHER)):
            event = {"event": "codex_call_completed", "stdout": "\n".join(map(json.dumps, records + tail))}
            self.assertEqual(expected, classify(NO_PUBLISHABLE, [event]))

    def test_claude_tool_edits(self) -> None:
        for tool, expected in (("Write", OTHER), ("Read", ANSWERED_WITHOUT_EDIT)):
            records = [
                {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": tool}]}},
                {"type": "result", "result": "Finished."},
            ]
            event = {"event": "claude_call_completed", "stdout": "\n".join(map(json.dumps, records))}
            self.assertEqual(expected, classify(NO_PUBLISHABLE, [event]))

    def test_vibe_call_completed_journal(self) -> None:
        # vibe 3.x --output streaming: one journal entry per line; the tool
        # name of an effect entry lives in detail.toolName (#912).
        entries = [
            {"type": "message", "role": "user", "content": [{"type": "text", "text": "task"}]},
            {"type": "reasoning", "text": "simple"},
            {"type": "effect", "effect": "tool_call_finished",
             "detail": {"toolName": "write_file", "args": {"path": "a.py"}}},
            {"type": "message", "role": "assistant", "content": [
                {"type": "text", "text": "Already"}, {"type": "text", "text": " on main, nothing to change."}
            ]},
        ]
        stdout = "\n".join(map(json.dumps, entries))
        self.assertEqual(ALREADY_ON_MAIN, classify(NO_PUBLISHABLE, [{"event": "vibe_call_completed", "stdout": stdout}]))
        # An edit effect turns a plain answer into other; without it the same
        # answer means answered_without_edit.
        entries[-1]["content"] = [{"type": "text", "text": "Finished inspecting."}]
        stdout = "\n".join(map(json.dumps, entries))
        self.assertEqual(OTHER, classify(NO_PUBLISHABLE, [{"event": "vibe_call_completed", "stdout": stdout}]))
        entries[2] = {"type": "effect", "effect": "something_else", "detail": {"toolName": "read_file"}}
        stdout = "\n".join(map(json.dumps, entries))
        self.assertEqual(ANSWERED_WITHOUT_EDIT, classify(NO_PUBLISHABLE, [{"event": "vibe_call_completed", "stdout": stdout}]))
        entries[2] = {"type": "effect"}
        stdout = "\n".join(map(json.dumps, entries))
        self.assertEqual(ANSWERED_WITHOUT_EDIT, classify(NO_PUBLISHABLE, [{"event": "vibe_call_completed", "stdout": stdout}]))

    def test_single_object_json_stdout(self) -> None:
        # claude's non-stream --output-format json may print one pretty-printed
        # result object over several lines; line parsing alone finds nothing.
        stdout = json.dumps({"type": "result", "result": "Nothing to change.", "is_error": False}, indent=2)
        event = {"event": "claude_call_completed", "stdout": stdout}
        self.assertEqual(ALREADY_ON_MAIN, classify(NO_PUBLISHABLE, [event]))

    def test_worker_timeout_and_failure_events_reset_answer(self) -> None:
        records = [{"type": "result", "result": "Inspected the code."}]
        completed = {"event": "codex_call_completed", "stdout": json.dumps(records[0])}
        for failed in (
            {"event": "codex_call_timeout"},
            {"event": "claude_call_timeout"},
            {"event": "vibe_call_failed"},
            {"event": "mistral_call_failed"},
        ):
            with self.subTest(failed=failed):
                self.assertEqual(OTHER, classify(NO_PUBLISHABLE, [completed, failed]))

    def test_vibe_effect_detail_tool_name(self) -> None:
        # The installed vibe journal schema puts the tool name in
        # detail.toolName: an edit effect plus a plain final answer must not
        # be classified answered_without_edit (#912).
        answer = {"type": "message", "role": "assistant",
                  "content": [{"type": "text", "text": "Finished inspecting."}]}
        edit_effect = {"type": "effect", "effect": "tool_call_finished",
                       "detail": {"toolName": "write_file"}}
        read_effect = {"type": "effect", "effect": "tool_call_finished",
                       "detail": {"toolName": "grep"}}
        for effect, expected in ((edit_effect, OTHER), (read_effect, ANSWERED_WITHOUT_EDIT)):
            entries = [effect, answer]
            stdout = "\n".join(map(json.dumps, entries))
            with self.subTest(effect=effect):
                self.assertEqual(
                    expected,
                    classify(NO_PUBLISHABLE, [{"event": "vibe_call_completed", "stdout": stdout}]),
                )

    def test_vibe_new_edit_tool_name_still_counts_as_edit(self) -> None:
        # Workspace-write mode enables the default tool set: a tool name the
        # classifier has never seen, outside the worker-owned read-only set,
        # is an edit, so the run cannot silently become answered_without_edit.
        import modules.vibe_worker as vibe_worker

        entries = [
            {"type": "effect", "effect": "tool_call_finished",
             "detail": {"toolName": "brand_new_edit_tool"}},
            {"type": "message", "role": "assistant",
             "content": [{"type": "text", "text": "Done."}]},
        ]
        stdout = "\n".join(map(json.dumps, entries))
        self.assertNotIn("brand_new_edit_tool", vibe_worker._READ_ONLY_TOOLS)
        self.assertEqual(OTHER, classify(NO_PUBLISHABLE, [{"event": "vibe_call_completed", "stdout": stdout}]))

    def test_clipped_transcript_is_not_answered_without_edit(self) -> None:
        # central_logging clips stdout to 4,000 chars and flags the entry
        # truncated; clipping can drop the answer or the edit evidence, so a
        # clipped historical transcript is insufficient evidence (#912).
        records = [{"type": "result", "result": "I inspected the code and stopped."}]
        clipped = {"event": "codex_call_completed", "stdout": json.dumps(records[0]), "truncated": True}
        self.assertEqual(OTHER, classify(NO_PUBLISHABLE, [clipped]))
        # An affirmative answer still classifies as already_on_main.
        clipped_main = {
            "event": "vibe_call_completed", "truncated": True,
            "stdout": json.dumps({"type": "result", "result": "Already on main, nothing to change."}),
        }
        self.assertEqual(ALREADY_ON_MAIN, classify(NO_PUBLISHABLE, [clipped_main]))
        # Edit evidence surviving in the clipped transcript still wins.
        clipped_edit = {
            "event": "vibe_call_completed", "truncated": True,
            "stdout": "\n".join(map(json.dumps, [
                {"type": "effect", "detail": {"toolName": "write_file"}},
                {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "Done."}]},
            ])),
        }
        self.assertEqual(OTHER, classify(NO_PUBLISHABLE, [clipped_edit]))

    def test_persisted_summary_survives_clipping(self) -> None:
        # Future runs persist a bounded final_message/edit_tools summary on the
        # call event before central_logging clips stdout; that summary is
        # complete evidence even when the stored transcript was clipped.
        base = {"event": "vibe_call_completed", "truncated": True, "stdout": "…[TRUNCATED]…"}
        no_edit = dict(base, final_message="I inspected the code and stopped.", edit_tools="")
        self.assertEqual(ANSWERED_WITHOUT_EDIT, classify(NO_PUBLISHABLE, [no_edit]))
        with_edit = dict(base, final_message="Done.", edit_tools="write_file")
        self.assertEqual(OTHER, classify(NO_PUBLISHABLE, [with_edit]))
        # Without the persisted summary the clipped transcript stays other.
        self.assertEqual(OTHER, classify(NO_PUBLISHABLE, [dict(base)]))

    def test_vibe_start_resets_a_retried_attempt(self) -> None:
        # vibe_call_start is a start event: a prior vibe attempt's edit
        # evidence must not suppress answered_without_edit on a clean retry.
        first = {
            "event": "vibe_call_completed",
            "stdout": "\n".join(map(json.dumps, [
                {"type": "effect", "detail": {"toolName": "write_file"}},
                {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "edited"}]},
            ])),
        }
        retry = {
            "event": "vibe_call_completed",
            "stdout": json.dumps({"type": "message", "role": "assistant",
                                  "content": [{"type": "text", "text": "Inspected the code."}]}),
        }
        start = {"event": "vibe_call_start"}
        self.assertEqual(OTHER, classify(NO_PUBLISHABLE, [start, first]))
        self.assertEqual(
            ANSWERED_WITHOUT_EDIT, classify(NO_PUBLISHABLE, [start, first, start, retry])
        )

    def test_malformed_text_part_does_not_abort_classification(self) -> None:
        # A text part with a null/non-string value must not raise TypeError and
        # abort the whole report; later records are still classified (#912).
        entries = [
            {"type": "message", "role": "assistant",
             "content": [{"type": "text", "text": None}, {"type": "text", "text": 42}]},
            {"type": "message", "role": "assistant",
             "content": [{"type": "text", "text": "Inspected the code."}]},
        ]
        stdout = "\n".join(map(json.dumps, entries))
        self.assertEqual(
            ANSWERED_WITHOUT_EDIT,
            classify(NO_PUBLISHABLE, [{"event": "vibe_call_completed", "stdout": stdout}]),
        )
        # A malformed line between valid ones is skipped, later ones still count.
        stdout = "\n".join([
            json.dumps({"type": "effect", "detail": {"toolName": "write_file"}}),
            '{"type": "message", "content": [{"type": "text", "text": null',
            json.dumps({"type": "message", "role": "assistant",
                        "content": [{"type": "text", "text": "Done."}]}),
        ])
        self.assertEqual(OTHER, classify(NO_PUBLISHABLE, [{"event": "vibe_call_completed", "stdout": stdout}]))

    def test_interrupted_crashed_half_run_and_duplicate_steps(self) -> None:
        started = {"event": "codex_call_start"}
        answer = {"event": "final_answer", "answer": "Inspected the code."}
        edit_completed = {
            "event": "codex_call_completed",
            "stdout": json.dumps({"type": "item.completed", "item": {"type": "file_change"}}),
        }
        answer_completed = {
            "event": "codex_call_completed",
            "stdout": "\n".join(map(json.dumps, [
                {"type": "item.completed",
                 "item": {"type": "agent_message", "text": "Inspected the code."}},
                {"type": "turn.completed"},
            ])),
        }
        half_run = {"event": "vibe_call_completed", "stdout": json.dumps({"type": "effect"})}
        for events, expected in (
            ([started, half_run], OTHER),  # interrupted mid-run, no answer
            ([answer_completed, {"event": "worker_crashed"}], OTHER),  # crashed after answering
            ([started, answer_completed, answer_completed], ANSWERED_WITHOUT_EDIT),  # ran twice
            ([started, edit_completed, answer_completed], OTHER),  # first attempt edited
            ([answer_completed, answer_completed], ANSWERED_WITHOUT_EDIT),  # duplicate step
            ([answer, answer], ANSWERED_WITHOUT_EDIT),  # duplicated final_answer
            ([], OTHER),  # nothing happened at all
        ):
            with self.subTest(events=events):
                self.assertEqual(expected, classify(NO_PUBLISHABLE, events))


class CliTests(unittest.TestCase):
    def test_absent_or_unreadable_log(self) -> None:
        log_dir = Path("experiment-logs")
        with patch.object(Path, "is_file", return_value=False):
            self.assertEqual([], read_events(log_dir, "e1"))
        with patch.object(Path, "is_file", return_value=True):
            for error in (PermissionError, FileNotFoundError, OSError):
                with self.subTest(error=error), patch.object(Path, "read_bytes", side_effect=error):
                    self.assertEqual([], read_events(log_dir, "e1"))

    def test_counts_on_temp_db(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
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
            (log_dir / "e1.jsonl").write_bytes(
                b'not JSON\n"not an event"\n\xff\n'
                b'{"event": "final_answer", "answer": "Inspected the code."}\n'
                b'{"event": "final_ans'
            )
            (log_dir / "e3.jsonl").write_text(
                json.dumps({"event": "tool_call", "message": "edit applied", "tool_name": "edit"}) + "\n",
                encoding="utf-8",
            )
            command = [
                sys.executable, "scripts/no_changes_causes.py",
                "--last", "20", "--db", str(db), "--log-dir", str(log_dir),
            ]
            db_before = db.read_bytes()
            expected = (
                "e3\tother\ne2\tlimit_or_timeout\ne1\tanswered_without_edit\n"
                "counts:\n  outside_worktree: 0\n  limit_or_timeout: 1\n  edit_format: 0\n"
                "  already_on_main: 0\n  answered_without_edit: 1\n  other: 1\n"
            )
            for _ in range(2):
                done = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
                self.assertEqual(0, done.returncode, done.stderr)
                self.assertEqual(expected, done.stdout)
                self.assertEqual(db_before, db.read_bytes())


class NoChangesShareTests(unittest.TestCase):
    """#923: share of 'no publishable changes' among experiments finished
    (ended_at) inside a window, counted by one conditional-aggregation SQL."""

    def _db(self, root: Path, rows: list[tuple]) -> Path:
        db = root / "agent.db"
        with sqlite3.connect(db) as conn:
            conn.execute(
                "CREATE TABLE experiments (id TEXT PRIMARY KEY, goal TEXT, status TEXT, "
                "created_at TEXT, error TEXT, ended_at TEXT)"
            )
            conn.executemany(
                "INSERT INTO experiments (id, goal, status, created_at, error, ended_at) "
                "VALUES (?, 'g', 'failed', ?, ?, ?)",
                rows,
            )
        return db

    def test_counts_by_ended_at_not_created_at(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
            db = self._db(Path(tmp), [
                # created before the window, finished inside: counted
                ("e1", "2026-07-31T23:00:00", NO_PUBLISHABLE, "2026-08-05T10:00:00"),
                # created inside the window, finished after it: not counted
                ("e2", "2026-08-02T10:00:00", NO_PUBLISHABLE, "2026-08-20T10:00:00"),
                # finished inside but not a no-changes failure: denominator only
                ("e3", "2026-08-03T10:00:00", "tests failed (exit code 1)", "2026-08-06T10:00:00"),
                # never finished: excluded entirely
                ("e4", "2026-08-04T10:00:00", NO_PUBLISHABLE, None),
            ])
            self.assertEqual(
                (1, 2), no_changes_share(db, "2026-08-01T00:00:00", "2026-08-13T00:00:00"),
            )

    def test_window_is_start_inclusive_end_exclusive(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
            db = self._db(Path(tmp), [
                ("at_start", "2026-07-01T00:00:00", NO_PUBLISHABLE, "2026-08-01T00:00:00"),
                ("at_end", "2026-07-01T00:00:00", NO_PUBLISHABLE, "2026-08-13T00:00:00"),
                ("inside", "2026-07-01T00:00:00", "ok", "2026-08-06T00:00:00"),
            ])
            self.assertEqual(
                (1, 2), no_changes_share(db, "2026-08-01T00:00:00", "2026-08-13T00:00:00"),
            )

    def test_empty_window_is_none(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
            db = self._db(Path(tmp), [
                ("e1", "2026-08-02T10:00:00", NO_PUBLISHABLE, "2026-08-20T10:00:00"),
            ])
            self.assertIsNone(
                no_changes_share(db, "2026-08-01T00:00:00", "2026-08-13T00:00:00"),
            )

    def test_single_sql_statement(self) -> None:
        import scripts.no_changes_causes as ncc

        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
            db = self._db(Path(tmp), [
                ("e1", "2026-08-02T10:00:00", NO_PUBLISHABLE, "2026-08-05T10:00:00"),
            ])
            statements: list[str] = []
            real_connect = sqlite3.connect

            def tracing_connect(*args, **kwargs):
                conn = real_connect(*args, **kwargs)
                conn.set_trace_callback(statements.append)
                return conn

            with patch.object(ncc.sqlite3, "connect", side_effect=tracing_connect):
                result = no_changes_share(db, "2026-08-01T00:00:00", "2026-08-13T00:00:00")
            self.assertEqual((1, 1), result)
            self.assertEqual(1, len(statements))

    def test_cli_share_option(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
            root = Path(tmp)
            db = self._db(root, [
                ("e1", "2026-07-31T23:00:00", NO_PUBLISHABLE, "2026-08-05T10:00:00"),
                ("e2", "2026-08-03T10:00:00", "tests failed (exit code 1)", "2026-08-06T10:00:00"),
            ])
            log_dir = root / "experiment-logs"
            log_dir.mkdir()
            command = [
                sys.executable, "scripts/no_changes_causes.py",
                "--db", str(db), "--log-dir", str(log_dir),
                "--share", "2026-08-01T00:00:00:2026-08-13T00:00:00",
                "--share", "2026-09-01:2026-09-13",
            ]
            db_before = db.read_bytes()
            for _ in range(2):
                done = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
                self.assertEqual(0, done.returncode, done.stderr)
                self.assertIn("share 2026-08-01T00:00:00..2026-08-13T00:00:00: 1/2 (50.0%)", done.stdout)
                self.assertIn("share 2026-09-01..2026-09-13: n/a", done.stdout)
                self.assertEqual(db_before, db.read_bytes())


class WorkerSyncTests(unittest.TestCase):
    """#912: the classifier's edit/start signals are derived from - and kept
    in sync with - the worker modules, so a newly added worker edit tool or
    call event cannot silently turn a run into ``answered_without_edit``."""

    def test_completed_and_failed_events_cover_every_worker(self) -> None:
        # Derive the event names from the worker modules themselves instead of
        # trusting the classifier's lists.
        emitted: set[str] = set()
        for path in (REPO_ROOT / "modules").glob("*_worker.py"):
            emitted.update(re.findall(r'"(\w+_call_(?:completed|failed|timeout))"', path.read_text(encoding="utf-8")))
        self.assertIn("vibe_call_completed", emitted)  # the guard must see the workers
        self.assertIn("codex_call_completed", emitted)
        for name in emitted:
            if name.endswith("_call_completed"):
                self.assertIn(name, _COMPLETED_EVENTS, f"{name} missing from _COMPLETED_EVENTS")
            else:
                self.assertIn(name, _FAILED_EVENTS, f"{name} missing from _FAILED_EVENTS")

    def test_start_events_cover_every_worker_call_start(self) -> None:
        # vibe_call_start was missing, so a prior vibe attempt's edit evidence
        # survived into a later attempt (#912).
        started: set[str] = set()
        for path in (REPO_ROOT / "modules").glob("*_worker.py"):
            started.update(re.findall(r'"(\w+_call_start)"', path.read_text(encoding="utf-8")))
        self.assertIn("vibe_call_start", started)
        for name in started:
            self.assertIn(name, _START_EVENTS, f"{name} missing from _START_EVENTS")

    def test_edit_tools_derived_from_claude_worker(self) -> None:
        import modules.claude_worker as claude_worker

        # The classifier derives the claude edit tools from the worker-owned
        # EDIT_TOOLS set, which itself is derived from the sandbox tool lists.
        self.assertEqual({"edit", "write"}, set(claude_worker.EDIT_TOOLS))
        self.assertLessEqual(set(claude_worker.EDIT_TOOLS), _EDIT_TOOLS)
        # A newly added workspace-write tool shows up without a classifier edit.
        write = {t.strip().lower() for t in claude_worker._WORKSPACE_WRITE_TOOLS.split(",") if t.strip()}
        read_only = {t.strip().lower() for t in claude_worker._READ_ONLY_TOOLS.split(",") if t.strip()}
        web = {t.strip().lower() for t in claude_worker._WEB_TOOLS.split(",") if t.strip()}
        self.assertLessEqual(write - read_only - web - {"bash", "todowrite"}, _EDIT_TOOLS)

    def test_vibe_edit_detection_covers_the_default_tool_set(self) -> None:
        # Workspace-write mode enables the CLI's default tool set, not just
        # the read-only tools: edit detection for vibe journal effects is
        # "any tool outside the worker-owned read-only set" (#912).
        import modules.vibe_worker as vibe_worker
        from modules.no_changes_cause import _VIBE_READ_ONLY_TOOLS, _is_edit_tool_name

        read_only = {tool.lower() for tool in vibe_worker._READ_ONLY_TOOLS}
        self.assertTrue(read_only)
        self.assertEqual(read_only, set(_VIBE_READ_ONLY_TOOLS))
        for tool in read_only:
            self.assertFalse(_is_edit_tool_name(tool), f"{tool} must not count as an edit")
        for tool in ("write_file", "edit", "bash", "a_future_vibe_tool"):
            self.assertTrue(_is_edit_tool_name(tool), f"{tool} must count as an edit")

    def test_codex_edit_signal_is_worker_owned(self) -> None:
        import modules.codex_worker as codex_worker

        # The file_change item type lives in the worker module, not only in
        # the classifier's literal list.
        self.assertIn(codex_worker.FILE_CHANGE_ITEM_TYPE, _EDIT_EVENTS)
        answer, edited = _worker_completion({
            "stdout": json.dumps({"type": "item.completed", "item": {"type": codex_worker.FILE_CHANGE_ITEM_TYPE}})
        })
        self.assertTrue(edited)
        self.assertIsNone(answer)
        self.assertEqual([codex_worker.FILE_CHANGE_ITEM_TYPE],
                         codex_worker.edit_item_types(
                             json.dumps({"type": "item.completed",
                                         "item": {"type": codex_worker.FILE_CHANGE_ITEM_TYPE}})))

    def test_local_edit_signal_is_worker_owned(self) -> None:
        # The local worker emits local_patch_round with outcome "applied"; both
        # literals must come from the worker module, and the classifier must
        # handle them.
        local_worker = (REPO_ROOT / "modules" / "local_coding_worker.py").read_text(encoding="utf-8")
        self.assertIn('"local_patch_round"', local_worker)
        self.assertIn('"applied"', local_worker)
        self.assertTrue(_is_edit({"event": "local_patch_round", "outcome": "applied"}))
        self.assertFalse(_is_edit({"event": "local_patch_round", "outcome": "tests_failed"}))

    def test_workers_persist_pre_clip_summary(self) -> None:
        # Every worker logs a bounded final_message/edit_tools summary on its
        # call events, before central_logging clips stdout to 4,000 chars.
        for module_name in ("vibe_worker", "codex_worker", "claude_worker"):
            source = (REPO_ROOT / "modules" / f"{module_name}.py").read_text(encoding="utf-8")
            with self.subTest(module=module_name):
                self.assertIn("edit_tools=", source)
                self.assertIn("final_message=result.final_message", source)


class NoChangesCauseRecordingTests(unittest.TestCase):
    """#909 (part 2): the experiment service records the classified cause on
    every new 'no publishable changes' run - as a ``no_changes_cause=<cause>``
    token in the stored error plus exactly one ``no_changes_cause`` JSONL
    event - and never fails the run because of it."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.repo_root = root / "repo"
        self.repo_root.mkdir()
        subprocess.run(["git", "init", "-q", str(self.repo_root)], check=True)
        subprocess.run(["git", "-C", str(self.repo_root), "config", "user.email", "a@example.com"], check=True)
        subprocess.run(["git", "-C", str(self.repo_root), "config", "user.name", "Test"], check=True)
        (self.repo_root / "IDEAS.md").write_text("# IDEAS\n")
        subprocess.run(["git", "-C", str(self.repo_root), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.repo_root), "commit", "-q", "-m", "init"], check=True)
        self.log_dir = root / "experiment-logs"
        self.log_dir.mkdir()
        self.service = ExperimentService(
            selection_worker=MagicMock(),
            plan_worker_factory=lambda scratch_dir: MagicMock(),
            worker_factory=lambda worktree_path: MagicMock(),
            db_path=str(root / "agent.db"),
            repo_root=str(self.repo_root),
            worktrees_root=str(root / "worktrees"),
            experiment_log_dir=str(self.log_dir),
        )
        self.addCleanup(self.service.close)

    def _no_changes_github(self) -> MagicMock:
        github = MagicMock()
        github.checkpoint_experiment.side_effect = GitHubWorkTrackingError(
            "implementation produced no publishable source/test/documentation changes"
        )
        return github

    def _log_events(self, experiment_id: str) -> list[dict]:
        path = self.log_dir / f"{experiment_id}.jsonl"
        if not path.is_file():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def _cause_events(self, experiment_id: str) -> list[dict]:
        return [
            event for event in self._log_events(experiment_id)
            if event.get("event") == "no_changes_cause"
        ]

    def _verify_no_changes_run(self, experiment_id: str, github: MagicMock):
        worktree = Path(self.tmp.name) / f"worktree-{experiment_id[:8]}"
        worktree.mkdir(exist_ok=True)
        return self.service._verify(
            experiment_id, str(worktree), github_work_tracking=github
        )

    def test_no_changes_run_records_outside_worktree_cause(self) -> None:
        experiment = self.service.create_experiment(goal="Change something small.")
        self.service.get_experiment_logger(experiment.id).warning(
            "implementation", "agent_wrote_outside_worktree",
            "Worker wrote outside the worktree",
        )
        result = self._verify_no_changes_run(experiment.id, self._no_changes_github())

        self.assertEqual(STATUS_NEEDS_REVIEW, result.status)
        self.assertIn(NO_PUBLISHABLE, result.error)
        self.assertIn("no_changes_cause=outside_worktree", result.error)
        events = self._cause_events(experiment.id)
        self.assertEqual(1, len(events))
        self.assertEqual(OUTSIDE_WORKTREE, events[0].get("cause"))

    def test_classify_exception_records_other_and_run_ends_normally(self) -> None:
        experiment = self.service.create_experiment(goal="Change something small.")
        with patch(
            "modules.experiment_service.service_parts.records.classify",
            side_effect=RuntimeError("classifier exploded"),
        ):
            result = self._verify_no_changes_run(experiment.id, self._no_changes_github())

        self.assertEqual(STATUS_NEEDS_REVIEW, result.status)
        self.assertIn(NO_PUBLISHABLE, result.error)
        self.assertIn("no_changes_cause=other", result.error)
        events = self._cause_events(experiment.id)
        self.assertEqual(1, len(events))
        self.assertEqual(OTHER, events[0].get("cause"))

    def test_run_with_changes_gets_no_token(self) -> None:
        plan = json.dumps(
            {
                "title": "Add a stub module",
                "motivation": "Small change.",
                "affected_files": ["stub.py"],
                "expected_changes": "Add stub.py.",
                "success_criteria": "Tests pass.",
                "planned_tests": "tests/test_placeholder.py",
                "risks": "None significant.",
                "estimated_scope": "5 minutes",
            }
        )
        selection_worker = MagicMock()
        selection_worker.run.return_value = _worker_result(
            final_message="Research summary: small change."
        )
        plan_worker = MagicMock()
        plan_worker.run.return_value = _worker_result(final_message=plan)
        implementation_worker = MagicMock()

        def implement(*args, **kwargs):
            working_dir = kwargs.get("working_dir")
            if working_dir:
                (Path(working_dir) / "stub.py").write_text('"""Stub."""\n')
            return _worker_result(final_message="implemented", sandbox="workspace-write")

        implementation_worker.run.side_effect = implement
        self.service.selection_worker = selection_worker
        self.service.plan_worker_factory = lambda scratch_dir: plan_worker
        self.service.worker_factory = lambda worktree_path: implementation_worker

        github = MagicMock()
        github.experiment_base_sha.return_value = subprocess.run(
            ["git", "-C", str(self.repo_root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        github.checkpoint_experiment.return_value = SimpleNamespace(
            branch_name="nexus/issue-909", checkpoint_sha="checkpoint-sha",
        )
        github.wait_for_ci.return_value = SimpleNamespace(
            status="unavailable", commit_sha="checkpoint-sha", conclusion=None,
            run_id=None, url=None, reason="no matching workflow run",
        )
        experiment = self.service.create_experiment(goal="Change something small.")
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        github.checkpoint_experiment.assert_called_once()
        self.assertNotIn("no_changes_cause=", result.error or "")
        self.assertEqual([], self._cause_events(experiment.id))

    def test_already_tagged_error_is_not_reclassified(self) -> None:
        # #916: an already-tagged error is not re-classified, but the missing
        # event is retried from the token, so the recorded cause also exists
        # as exactly one log event.
        experiment = self.service.create_experiment(goal="Change something small.")
        tagged = NO_PUBLISHABLE + " no_changes_cause=outside_worktree"
        with patch(
            "modules.experiment_service.service_parts.records.classify",
            side_effect=AssertionError("must not be called for a tagged error"),
        ) as classify_mock:
            self.service._force_status(
                experiment.id, STATUS_NEEDS_REVIEW, error=tagged
            )
        classify_mock.assert_not_called()
        self.assertEqual(tagged, self.service.get_experiment(experiment.id).error)
        events = self._cause_events(experiment.id)
        self.assertEqual(1, len(events))
        self.assertEqual(OUTSIDE_WORKTREE, events[0].get("cause"))

    def test_retry_with_untagged_error_does_not_duplicate_event(self) -> None:
        # Running the same terminal update twice (retry after a crash) must
        # still leave exactly one no_changes_cause event.
        experiment = self.service.create_experiment(goal="Change something small.")
        self.service.get_experiment_logger(experiment.id).warning(
            "implementation", "agent_wrote_outside_worktree",
            "Worker wrote outside the worktree",
        )
        raw_error = f"GitHub checkpoint failed before verification: {NO_PUBLISHABLE}"
        self.service._force_status(experiment.id, STATUS_NEEDS_REVIEW, error=raw_error)
        self.service._force_status(experiment.id, STATUS_NEEDS_REVIEW, error=raw_error)

        stored = self.service.get_experiment(experiment.id)
        self.assertIn("no_changes_cause=outside_worktree", stored.error)
        events = self._cause_events(experiment.id)
        self.assertEqual(1, len(events))
        self.assertEqual(OUTSIDE_WORKTREE, events[0].get("cause"))

    def test_db_failure_after_event_write_then_retry_keeps_one_event(self) -> None:
        # The event is written before the database update; if that update
        # fails, the retried _force_status with the original untagged error
        # must adopt the recorded event, not emit a second one.
        experiment = self.service.create_experiment(goal="Change something small.")
        self.service.get_experiment_logger(experiment.id).warning(
            "implementation", "agent_wrote_outside_worktree",
            "Worker wrote outside the worktree",
        )
        raw_error = f"GitHub checkpoint failed before verification: {NO_PUBLISHABLE}"
        real_conn = self.service._conn

        class FlakyConn:
            def __init__(self) -> None:
                self.calls = 0

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return real_conn.__exit__(*exc)

            def execute(self, *args, **kwargs):
                self.calls += 1
                if self.calls == 2:  # the UPDATE, after the SELECT and the annotation
                    raise sqlite3.OperationalError("simulated database failure")
                return real_conn.execute(*args, **kwargs)

        with patch.object(self.service, "_conn", FlakyConn()):
            with self.assertRaises(sqlite3.OperationalError):
                self.service._force_status(experiment.id, STATUS_NEEDS_REVIEW, error=raw_error)
        # The event was written before the failed update...
        self.assertEqual(1, len(self._cause_events(experiment.id)))
        # ...and the retry reuses it instead of writing a second one.
        self.service._force_status(experiment.id, STATUS_NEEDS_REVIEW, error=raw_error)
        stored = self.service.get_experiment(experiment.id)
        self.assertIn("no_changes_cause=outside_worktree", stored.error)
        self.assertEqual(1, len(self._cause_events(experiment.id)))

    def test_event_write_failure_does_not_fail_run_and_recovers_on_retry(self) -> None:
        # A failing event write must not fail the run: the token is still
        # recorded, no event exists yet, and a later retry records it once.
        experiment = self.service.create_experiment(goal="Change something small.")
        raw_error = f"GitHub checkpoint failed before verification: {NO_PUBLISHABLE}"
        with patch(
            "modules.experiment_service.service_parts.records.ExperimentLogger"
        ) as logger_cls:
            logger_cls.return_value.info.side_effect = OSError("disk full")
            self.service._force_status(experiment.id, STATUS_NEEDS_REVIEW, error=raw_error)
        stored = self.service.get_experiment(experiment.id)
        self.assertIn(NO_PUBLISHABLE, stored.error)
        self.assertIn("no_changes_cause=other", stored.error)
        self.assertEqual([], self._cause_events(experiment.id))

        self.service._force_status(experiment.id, STATUS_NEEDS_REVIEW, error=raw_error)
        self.assertEqual(1, len(self._cause_events(experiment.id)))
        self.assertIn(
            "no_changes_cause=other", self.service.get_experiment(experiment.id).error
        )

    def test_partial_log_line_is_terminated_before_event_write(self) -> None:
        # A crash mid-write leaves a line without trailing newline; the next
        # event must not be concatenated onto it, and readers must see
        # exactly one valid no_changes_cause event.
        experiment = self.service.create_experiment(goal="Change something small.")
        log_path = self.log_dir / f"{experiment.id}.jsonl"
        partial = '{"event": "no_changes_cause", "cause": "outside_wor'
        log_path.write_text(partial, encoding="utf-8")
        raw_error = f"GitHub checkpoint failed before verification: {NO_PUBLISHABLE}"
        self.service._force_status(experiment.id, STATUS_NEEDS_REVIEW, error=raw_error)

        self.assertIn(
            "no_changes_cause=other", self.service.get_experiment(experiment.id).error
        )
        cause_events = [
            event for event in read_log_entries(log_path)
            if event.get("event") == "no_changes_cause"
        ]
        self.assertEqual(1, len(cause_events))
        raw_lines = [
            line for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(partial, raw_lines[0])

    def test_tagged_error_retries_missing_event_on_later_force_status(self) -> None:
        # #916: when both event writes fail (e.g. the log hit its size limit
        # and ExperimentLogger dropped the entries), the run still stores the
        # cause token with no event. A later _force_status carrying the stored
        # tagged error must retry the event from the token instead of treating
        # the cause as fully recorded.
        experiment = self.service.create_experiment(goal="Change something small.")
        raw_error = f"GitHub checkpoint failed before verification: {NO_PUBLISHABLE}"
        with patch(
            "modules.experiment_service.service_parts.records.ExperimentLogger"
        ) as logger_cls:
            logger_cls.return_value.info.side_effect = OSError("disk full")
            self.service._force_status(experiment.id, STATUS_NEEDS_REVIEW, error=raw_error)
        stored = self.service.get_experiment(experiment.id)
        self.assertIn("no_changes_cause=other", stored.error)
        self.assertEqual([], self._cause_events(experiment.id))

        # A later call reusing the stored (already tagged) error retries the event.
        self.service._force_status(experiment.id, STATUS_NEEDS_REVIEW, error=stored.error)
        events = self._cause_events(experiment.id)
        self.assertEqual(1, len(events))
        self.assertEqual(OTHER, events[0].get("cause"))
        # The error text itself is left untouched...
        self.assertEqual(stored.error, self.service.get_experiment(experiment.id).error)
        # ...and the retry is idempotent: no second event on the next call.
        self.service._force_status(experiment.id, STATUS_NEEDS_REVIEW, error=stored.error)
        self.assertEqual(1, len(self._cause_events(experiment.id)))

    def test_recorded_cause_in_rotated_log_is_reused_without_duplicate(self) -> None:
        # #916: if the log rotates between the event write and a retry, the
        # event lives in <id>-1.jsonl; the retry must see it there (not only in
        # the active file) and must not write a second event.
        experiment = self.service.create_experiment(goal="Change something small.")
        self.service.get_experiment_logger(experiment.id).warning(
            "implementation", "agent_wrote_outside_worktree",
            "Worker wrote outside the worktree",
        )
        raw_error = f"GitHub checkpoint failed before verification: {NO_PUBLISHABLE}"
        self.service._force_status(experiment.id, STATUS_NEEDS_REVIEW, error=raw_error)
        self.assertEqual(1, len(self._cause_events(experiment.id)))

        # Simulate rotation moving the event out of the active file.
        active = self.log_dir / f"{experiment.id}.jsonl"
        rotated = self.log_dir / f"{experiment.id}-1.jsonl"
        rotated.write_text(active.read_text(encoding="utf-8"), encoding="utf-8")
        active.write_text("", encoding="utf-8")

        self.service._force_status(experiment.id, STATUS_NEEDS_REVIEW, error=raw_error)
        stored = self.service.get_experiment(experiment.id)
        self.assertIn("no_changes_cause=outside_worktree", stored.error)
        all_events = read_log_entries(active) + read_log_entries(rotated)
        cause_events = [
            event for event in all_events if event.get("event") == "no_changes_cause"
        ]
        self.assertEqual(1, len(cause_events))
        self.assertEqual(OUTSIDE_WORKTREE, cause_events[0].get("cause"))

    def test_size_limit_notice_written_once_across_write_attempts(self) -> None:
        # #916: _write_no_changes_cause_event reuses one ExperimentLogger for
        # both attempts, so a log at its size limit gains exactly one
        # log_size_limit_reached notice, not one per attempt.
        experiment = self.service.create_experiment(goal="Change something small.")
        log_path = self.log_dir / f"{experiment.id}.jsonl"
        log_path.write_text('{"event": "filler", "message": "pad"}\n', encoding="utf-8")

        real_logger = ExperimentLogger

        def tiny_logger(experiment_id, log_dir=None, **kwargs):
            return real_logger(
                experiment_id,
                log_dir=log_dir if log_dir is not None else self.log_dir,
                max_bytes=10,
                _rotate_backups=0,
            )

        with patch(
            "modules.experiment_service.service_parts.records.ExperimentLogger",
            side_effect=tiny_logger,
        ):
            self.service._write_no_changes_cause_event(experiment.id, OTHER)

        entries = read_log_entries(log_path)
        notices = [
            event for event in entries if event.get("event") == "log_size_limit_reached"
        ]
        self.assertEqual(1, len(notices))
        # The event itself was suppressed by the size limit, so both attempts
        # failed and no no_changes_cause event exists.
        cause_events = [
            event for event in entries if event.get("event") == "no_changes_cause"
        ]
        self.assertEqual([], cause_events)


class CliTokenPreferenceTests(unittest.TestCase):
    """#909 (part 2): the CLI prefers the recorded error token over re-classifying."""

    def test_cause_from_error_token(self) -> None:
        self.assertEqual(
            OUTSIDE_WORKTREE,
            cause_from_error_token(f"GitHub checkpoint failed: {NO_PUBLISHABLE} no_changes_cause=outside_worktree"),
        )
        self.assertIsNone(cause_from_error_token(NO_PUBLISHABLE))
        self.assertIsNone(cause_from_error_token(NO_PUBLISHABLE + " no_changes_cause=bogus"))

    def test_collect_prefers_token_without_classifying(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
            root = Path(tmp)
            db = root / "agent.db"
            log_dir = root / "experiment-logs"
            log_dir.mkdir()
            with sqlite3.connect(db) as conn:
                conn.execute(
                    "CREATE TABLE experiments (id TEXT PRIMARY KEY, goal TEXT, status TEXT, "
                    "created_at TEXT, error TEXT)"
                )
                conn.execute(
                    "INSERT INTO experiments (id, goal, status, created_at, error) "
                    "VALUES ('e1', 'g', 'needs_review', '2026-12-05T00:00:00', ?)",
                    (NO_PUBLISHABLE + " no_changes_cause=outside_worktree",),
                )
            with patch(
                "scripts.no_changes_causes.classify",
                side_effect=AssertionError("token must be preferred over classify"),
            ):
                self.assertEqual(
                    [("e1", OUTSIDE_WORKTREE)], collect(db, log_dir, 20)
                )


if __name__ == "__main__":
    unittest.main()
