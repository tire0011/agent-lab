"""#908 (part 1): the pure no-changes cause classifier and its read-only CLI."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import re

from modules.no_changes_cause import (
    _COMPLETED_EVENTS,
    _EDIT_EVENTS,
    _EDIT_TOOLS,
    _FAILED_EVENTS,
    _is_edit,
    _worker_completion,
    ALREADY_ON_MAIN,
    ANSWERED_WITHOUT_EDIT,
    EDIT_FORMAT,
    LIMIT_OR_TIMEOUT,
    OTHER,
    OUTSIDE_WORKTREE,
    classify,
)
from scripts.no_changes_causes import read_events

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
        # vibe 3.x --output streaming: one journal entry per line (#912).
        entries = [
            {"type": "message", "role": "user", "content": [{"type": "text", "text": "task"}]},
            {"type": "reasoning", "text": "simple"},
            {"type": "effect", "name": "write_file"},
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


class WorkerSyncTests(unittest.TestCase):
    """#912: keep the classifier's hand-maintained lists in sync with the
    worker modules, so a newly added worker edit tool/event cannot silently
    turn a run into ``answered_without_edit``/``other``."""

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

    def test_edit_tools_cover_claude_workspace_write_tools(self) -> None:
        import modules.claude_worker as claude_worker

        def names(csv: str) -> set[str]:
            return {tool.strip().lower() for tool in csv.split(",") if tool.strip()}

        write = names(claude_worker._WORKSPACE_WRITE_TOOLS)
        not_file_tools = names(claude_worker._READ_ONLY_TOOLS) | names(claude_worker._WEB_TOOLS)
        not_file_tools |= {"bash", "todowrite"}  # shell/todo are not file edits
        expected = write - not_file_tools
        self.assertEqual({"edit", "write"}, expected)
        self.assertLessEqual(expected, _EDIT_TOOLS)

    def test_edit_tools_exclude_vibe_read_only_tools(self) -> None:
        import modules.vibe_worker as vibe_worker

        read_only = {tool.lower() for tool in vibe_worker._READ_ONLY_TOOLS}
        self.assertTrue(read_only)
        self.assertEqual(set(), read_only & _EDIT_TOOLS)

    def test_emitted_edit_signals_are_handled(self) -> None:
        # codex transcripts mark edits as file_change items; the local worker
        # logs local_patch_round with outcome "applied". Both must count.
        answer, edited = _worker_completion({
            "stdout": json.dumps({"type": "item.completed", "item": {"type": "file_change"}})
        })
        self.assertTrue(edited)
        self.assertIsNone(answer)
        self.assertTrue(_is_edit({"event": "local_patch_round", "outcome": "applied"}))
        self.assertIn("file_change", _EDIT_EVENTS)
        local_worker = (REPO_ROOT / "modules" / "local_coding_worker.py").read_text(encoding="utf-8")
        self.assertIn('"local_patch_round"', local_worker)


if __name__ == "__main__":
    unittest.main()
