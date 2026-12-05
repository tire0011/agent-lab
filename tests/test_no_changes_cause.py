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


if __name__ == "__main__":
    unittest.main()
