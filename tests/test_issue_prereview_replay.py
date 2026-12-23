"""#1076: local pre-review replay - parser, matcher, prompt cap and the CLI.

``modules/prereview_replay.py`` is the pure half of the measurement: it
parses the paid review-block reasons, matches a local answer against them
and renders the byte-capped review prompt. ``scripts/local_prereview_replay.py``
reads the run store read-only, rebuilds the diffs of the last review-blocked
and merged-without-block experiments and asks the local model through
``home_gpu_batch_lane.run_prompt(kind='review_draft')``.

The parser fixtures are the real stored review-block reasons of PR #1020
(experiment 2584e63f, issue #1017: the retry path bypasses MAX_UNIT_ATTEMPTS)
and PR #861 (experiment 1fab9e6e, issue #857: mailbox reply text run as
Python on the VM). The script tests use a fake ``run_prompt`` and a temporary
git repo, so no model call happens. ``FreeArmTest`` (#1187) covers the
``--via free --model ID`` provider arm with a fake chat transport, also
without any network.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import httpx

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules import model_registry as mr  # noqa: E402
from modules import prereview_replay as prereview  # noqa: E402
from modules.run_store import init_db  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/local_prereview_replay.py"
SPEC = importlib.util.spec_from_file_location("local_prereview_replay_1076", SCRIPT)
assert SPEC and SPEC.loader
replay_cli = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = replay_cli
SPEC.loader.exec_module(replay_cli)

# Real stored review-block reason of PR #1020 (experiment 2584e63fa726464b989ee99f59822152).
REASON_1020 = (
    "Review by codex blocked the merge: The three original findings are fixed: resume retries "
    "unfinished units, seeds isolate stored rows and reach the model client, and the runner "
    "targets one unit and reports its own status. The new retry path bypasses the existing "
    "per-unit attempt limit. Blocking problems: (1) In modules/local_shadow_replay_hunks.py, "
    "_claim_unit applies MAX_UNIT_ATTEMPTS only when retry_unscored is false. Every targeted "
    "replay enables retry_unscored, so repeated --resume runs can keep retrying an interrupted "
    "unit past the existing attempt cap."
)

# Real stored review-block reason of PR #861 (experiment 1fab9e6e8f16405abb729ed1f223775f).
REASON_861 = (
    "Review by codex blocked the merge: The reduced-unit scoring blocker is fixed. Both hosts "
    "compare the answer against the exact starting text supplied to the worker, but collection "
    "introduces a new path for mailbox replies to execute Python on the VM. Blocking problems: "
    "(1) In scripts/local_model_bakeoff.py, --collect passes mailbox reply text to "
    "score_home_gpu_answer, which splices it into a worktree and runs pytest with the VM "
    "account's permissions. modules/home_gpu/collect.py matches replies by job ID without "
    "authenticating the sender. The recorded SHA-256 verifies the stored bytes, so it provides "
    "no sender authentication, and the worktree and timeout provide no filesystem or network "
    "isolation. (2) The existing local_model_bakeoffs_list operation in "
    "modules/operations_registry.py now displays both hosts' rows in the same output and omits "
    "the host field, making VM and PC results indistinguishable in that view. (3) In "
    "scripts/local_model_bakeoff.py, submission checks for an in-flight case and inserts its "
    "reservation in separate transactions. Concurrent --via home-gpu runs can both reserve and "
    "dispatch the same case under different job IDs."
)


class PaidFindingsTest(unittest.TestCase):
    def test_pr_1020_reason(self):
        findings = prereview.paid_findings(REASON_1020)
        self.assertEqual(1, len(findings))
        self.assertEqual("modules/local_shadow_replay_hunks.py", findings[0].path)
        self.assertIn("_claim_unit", findings[0].text)
        self.assertIn("MAX_UNIT_ATTEMPTS", findings[0].text)

    def test_pr_861_reason(self):
        findings = prereview.paid_findings(REASON_861)
        self.assertEqual(3, len(findings))
        self.assertEqual("scripts/local_model_bakeoff.py", findings[0].path)
        self.assertIn("score_home_gpu_answer", findings[0].text)
        self.assertEqual("modules/operations_registry.py", findings[1].path)
        self.assertEqual("scripts/local_model_bakeoff.py", findings[2].path)

    def test_empty_reason(self):
        self.assertEqual([], prereview.paid_findings(""))
        self.assertEqual([], prereview.paid_findings("Review by codex blocked the merge: no list"))


class MatchTest(unittest.TestCase):
    def test_hit_on_1020_answer(self):
        answer = (
            "(1) modules/local_shadow_replay_hunks.py: _claim_unit applies MAX_UNIT_ATTEMPTS "
            "only when retry_unscored is false, so --resume retries past the cap."
        )
        result = prereview.match(answer, prereview.paid_findings(REASON_1020))
        self.assertEqual(1.0, result.recall)
        self.assertEqual(frozenset({"modules/local_shadow_replay_hunks.py"}), result.hit_paths)
        self.assertEqual(1, len(result.hit_findings))

    def test_partial_hit_on_861_answer(self):
        answer = (
            "(1) scripts/local_model_bakeoff.py: --collect passes mailbox reply text to "
            "score_home_gpu_answer, which runs pytest on reply-derived code."
        )
        result = prereview.match(answer, prereview.paid_findings(REASON_861))
        self.assertAlmostEqual(1 / 3, result.recall)
        self.assertEqual(["scripts/local_model_bakeoff.py"], sorted(result.hit_paths))

    def test_miss_when_file_not_named(self):
        answer = "(1) modules/other.py: _claim_unit ignores MAX_UNIT_ATTEMPTS when retrying."
        result = prereview.match(answer, prereview.paid_findings(REASON_1020))
        self.assertEqual(0.0, result.recall)
        self.assertEqual(0, len(result.hit_findings))

    def test_miss_when_fewer_than_two_identifiers_shared(self):
        answer = "(1) modules/local_shadow_replay_hunks.py: this change looks wrong."
        result = prereview.match(answer, prereview.paid_findings(REASON_1020))
        self.assertEqual(0.0, result.recall)

    def test_empty_findings(self):
        result = prereview.match("(1) x.py: anything", [])
        self.assertEqual(0.0, result.recall)


class PromptTest(unittest.TestCase):
    def test_600_line_diff_under_byte_cap(self):
        lines = ["diff --git a/pkg/mod.py b/pkg/mod.py\n", "--- a/pkg/mod.py\n", "+++ b/pkg/mod.py\n"]
        for i in range(600):
            lines.append(f"+    value_{i} = compute(a, b)  # line {i}\n")
        diff = "".join(lines)
        text = prereview.prompt(diff, "GitHub Issue #1076: some title")
        self.assertLessEqual(len(text.encode("utf-8")), prereview.PROMPT_BYTE_CAP)
        self.assertIn("at most 3 blocking problems", text)
        self.assertIn("(N) <file path>: <problem>", text)
        self.assertIn("GitHub Issue #1076: some title", text)
        self.assertIn("+    value_599 = compute(a, b)", text)

    def test_huge_diff_truncated_under_cap(self):
        diff = "+" + "x = some_long_line_of_code()\n" * 20000
        text = prereview.prompt(diff, "t")
        self.assertLessEqual(len(text.encode("utf-8")), prereview.PROMPT_BYTE_CAP)
        self.assertIn("truncated", text)

    def test_env_cap_override(self):
        diff = "+" + "x = some_long_line_of_code()\n" * 500
        with unittest.mock.patch.dict(os.environ, {"NEXUS_PREREVIEW_PROMPT_BYTES": "2000"}):
            self.assertEqual(2000, prereview.prompt_byte_cap())
            text = prereview.prompt(diff, "t")
        self.assertLessEqual(len(text.encode("utf-8")), 2000)
        self.assertIn("truncated", text)
        with unittest.mock.patch.dict(os.environ, {"NEXUS_PREREVIEW_PROMPT_BYTES": "bogus"}):
            self.assertEqual(prereview.PROMPT_BYTE_CAP, prereview.prompt_byte_cap())


class ResumeHelpersTest(unittest.TestCase):
    """#1100: load_done_ids and append_case for resumable JSONL output."""

    def test_load_done_ids_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "nonexistent.jsonl")
            self.assertEqual(set(), prereview.load_done_ids(path))

    def test_load_done_ids_reads_stored_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "out.jsonl")
            prereview.append_case(path, {"experiment_id": "exp-a", "answer": "NONE"})
            prereview.append_case(path, {"experiment_id": "exp-b", "skipped": True})
            prereview.append_case(path, {"experiment_id": "exp-c", "error": "boom"})
            self.assertEqual({"exp-a", "exp-b"}, prereview.load_done_ids(path))

    def test_load_done_ids_ignores_malformed_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            path.write_text(
                '{"experiment_id": "exp-a", "answer": "NONE"}\n'
                'not json at all\n'
                '\n'
                '{"no_id": true}\n'
                '{"experiment_id": "exp-b", "answer": "NONE"}\n',
                encoding="utf-8",
            )
            self.assertEqual({"exp-a", "exp-b"}, prereview.load_done_ids(str(path)))

    def test_append_case_creates_parent_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "nested" / "dir" / "out.jsonl")
            prereview.append_case(path, {"experiment_id": "exp-a", "answer": "NONE"})
            self.assertTrue(Path(path).is_file())
            self.assertEqual({"exp-a"}, prereview.load_done_ids(path))

    def test_append_case_roundtrip_preserves_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "out.jsonl")
            record = {
                "experiment_id": "exp-x", "issue": "1076", "blocked": True,
                "host": "home-gpu", "tok_per_s": 42.5, "answer": "NONE",
                "findings": 3, "hits": 1, "hit_paths": ["modules/foo.py"],
            }
            prereview.append_case(path, record)
            lines = Path(path).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(1, len(lines))
            loaded = json.loads(lines[0])
            self.assertEqual(record, loaded)


class SummarizeTest(unittest.TestCase):
    """#1199 (#1188 part B): pure per-model summarize(rows) over stored rows."""

    def test_two_models_recall_false_alarm_share_and_median(self):
        rows = [
            {"model": "gemini-3.8-flash", "blocked": True, "hits": 1, "findings": 3,
             "latency_s": 2.0},
            {"model": "gemini-3.8-flash", "blocked": True, "hits": 2, "findings": 2,
             "latency_s": 4.0},
            {"model": "gemini-3.8-flash", "blocked": False, "false_alarm": True,
             "latency_s": 6.0},
            {"model": "gemini-3.8-flash", "blocked": False, "false_alarm": False,
             "latency_s": 8.0},
            {"model": "mistral-5-flash", "blocked": True, "hits": 0, "findings": 2,
             "latency_s": 1.0},
            {"model": "mistral-5-flash", "blocked": False, "false_alarm": False,
             "latency_s": 3.0},
        ]
        summary = prereview.summarize(rows)
        self.assertEqual({"gemini-3.8-flash", "mistral-5-flash"}, set(summary))
        flash = summary["gemini-3.8-flash"]
        self.assertEqual(4, flash["n"])
        self.assertEqual(4, flash["scored"])
        self.assertEqual(0, flash["unscored"])
        self.assertAlmostEqual(3 / 5, flash["recall"])
        self.assertAlmostEqual(0.5, flash["false_alarm_share"])
        self.assertAlmostEqual(5.0, flash["median_latency_s"])
        mistral = summary["mistral-5-flash"]
        self.assertEqual(2, mistral["n"])
        self.assertEqual(2, mistral["scored"])
        self.assertEqual(0, mistral["unscored"])
        self.assertEqual(0.0, mistral["recall"])
        self.assertEqual(0.0, mistral["false_alarm_share"])
        self.assertAlmostEqual(2.0, mistral["median_latency_s"])

    def test_legacy_seconds_only_rows_group_under_local(self):
        """Pre-#1198 rows carry ``seconds`` but no ``latency_s`` and no ``model``."""
        rows = [
            {"experiment_id": "exp-old-b", "blocked": True, "hits": 1, "findings": 1,
             "seconds": 7.5, "answer": "NONE"},
            {"experiment_id": "exp-old-c", "blocked": False, "false_alarm": True,
             "seconds": 3.0, "answer": "(1) pkg/mod.py: broken"},
        ]
        summary = prereview.summarize(rows)
        self.assertEqual({"local"}, set(summary))
        local = summary["local"]
        self.assertEqual(2, local["n"])
        self.assertEqual(2, local["scored"])
        self.assertEqual(0, local["unscored"])
        self.assertAlmostEqual(1.0, local["recall"])
        self.assertAlmostEqual(1.0, local["false_alarm_share"])
        self.assertAlmostEqual(5.25, local["median_latency_s"])

    def test_latency_s_wins_over_seconds(self):
        rows = [{"blocked": False, "false_alarm": False, "latency_s": 2.0, "seconds": 99.0}]
        group = prereview.summarize(rows)["local"]
        self.assertAlmostEqual(2.0, group["median_latency_s"])

    def test_missing_blocked_or_false_alarm_are_unscored_not_clean(self):
        """PR #1193 block: incomplete legacy rows must not lower false_alarm_share."""
        rows = [
            # The one explicitly scored clean row: a false alarm.
            {"model": "m", "blocked": False, "false_alarm": True, "latency_s": 1.0},
            # Legacy checkpoint with only an answer: no blocked, no false_alarm.
            {"model": "m", "answer": "NONE", "latency_s": 2.0},
            # Clean row without a recorded false_alarm.
            {"model": "m", "blocked": False, "answer": "NONE", "latency_s": 3.0},
            # Blocked row without hits/findings.
            {"model": "m", "blocked": True, "answer": "(1) pkg/mod.py: broken",
             "latency_s": 4.0},
            # blocked must be the boolean, not a truthy stand-in.
            {"model": "m", "blocked": 1, "hits": 1, "findings": 1, "latency_s": 5.0},
        ]
        group = prereview.summarize(rows)["m"]
        self.assertEqual(5, group["n"])
        self.assertEqual(1, group["scored"])
        self.assertEqual(4, group["unscored"])
        # Guessing the incomplete rows as clean would give 1/3 or 1/4 here.
        self.assertAlmostEqual(1.0, group["false_alarm_share"])
        self.assertIsNone(group["recall"])
        self.assertAlmostEqual(3.0, group["median_latency_s"])

    def test_blocked_row_without_hits_findings_does_not_change_recall(self):
        rows = [
            {"model": "m", "blocked": True, "hits": 1, "findings": 2, "latency_s": 1.0},
            {"model": "m", "blocked": True, "answer": "(1) pkg/mod.py: broken"},
        ]
        group = prereview.summarize(rows)["m"]
        self.assertEqual(2, group["n"])
        self.assertEqual(1, group["scored"])
        self.assertEqual(1, group["unscored"])
        self.assertAlmostEqual(0.5, group["recall"])

    def test_empty_input_and_empty_denominators(self):
        self.assertEqual({}, prereview.summarize([]))
        group = prereview.summarize([{"blocked": True, "hits": 0, "findings": 0}])["local"]
        self.assertEqual(1, group["n"])
        self.assertEqual(1, group["scored"])
        self.assertEqual(0, group["unscored"])
        self.assertIsNone(group["recall"])  # no findings, not 0.0
        self.assertIsNone(group["false_alarm_share"])
        self.assertIsNone(group["median_latency_s"])


class SummaryMarkdownTest(unittest.TestCase):
    """#1200 (#1188 part C): summary_markdown renders a header plus one row per model."""

    def test_header_and_one_row_per_model(self):
        rows = [
            {"model": "gemini-3.8-flash", "blocked": True, "hits": 1, "findings": 3,
             "latency_s": 2.0},
            {"model": "gemini-3.8-flash", "blocked": False, "false_alarm": True,
             "latency_s": 4.0},
            {"model": "mistral-5-flash", "blocked": True, "hits": 2, "findings": 2,
             "latency_s": 1.0},
        ]
        lines = prereview.summary_markdown(prereview.summarize(rows)).splitlines()
        # Header, separator, then exactly one row per model (sorted by name).
        self.assertEqual(4, len(lines))
        for column in ("model", "n", "scored", "unscored", "recall",
                       "false_alarm_share", "median_latency_s"):
            self.assertIn(column, lines[0])
        self.assertTrue(all(cell == "---" for cell in
                            [c.strip() for c in lines[1].split("|") if c.strip()]))
        self.assertEqual(
            "| gemini-3.8-flash | 2 | 2 | 0 | 0.333 | 1.000 | 3.000 |", lines[2])
        self.assertEqual(
            "| mistral-5-flash | 1 | 1 | 0 | 1.000 | - | 1.000 |", lines[3])

    def test_none_metrics_render_as_dash(self):
        table = prereview.summary_markdown(prereview.summarize(
            [{"model": "m", "blocked": True, "hits": 0, "findings": 0}]))
        self.assertEqual("| m | 1 | 1 | 0 | - | - | - |", table.splitlines()[2])

    def test_empty_summary_is_header_only(self):
        lines = prereview.summary_markdown({}).splitlines()
        self.assertEqual(2, len(lines))
        self.assertIn("model", lines[0])


class SummarizeFlagTest(unittest.TestCase):
    """#1200: ``--summarize PATH...`` prints the table and never builds a client.

    Regression tests for the e84fd44e review blocks: records must not merge
    by ``experiment_id`` alone (two models replayed over the same cases share
    that id, so the later file used to overwrite the earlier model's rows),
    and a missing path must be an error on stderr, not a silently empty table.
    """

    def _write_jsonl(self, path, records):
        with open(path, "w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record) + "\n")

    def _run_summarize(self, argv):
        """main(argv) with every client/prompt entry point patched to fail."""
        out, err = io.StringIO(), io.StringIO()
        with unittest.mock.patch.object(replay_cli, "make_run_prompt") as make_mock, \
                unittest.mock.patch.object(replay_cli, "run_prompt") as lane_mock, \
                unittest.mock.patch.object(replay_cli, "run_local") as local_mock, \
                unittest.mock.patch.object(mr, "chat") as chat_mock, \
                unittest.mock.patch.object(replay_cli, "load_cases") as cases_mock, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = replay_cli.main(argv)
        for mock in (make_mock, lane_mock, local_mock, chat_mock, cases_mock):
            mock.assert_not_called()
        return code, out.getvalue(), err.getvalue()

    def test_main_summarize_prints_both_models_without_any_client(self):
        """Two models over the SAME case ids: neither file may overwrite the other."""
        with tempfile.TemporaryDirectory() as tmp:
            f1 = str(Path(tmp) / "a.jsonl")
            f2 = str(Path(tmp) / "b.jsonl")
            self._write_jsonl(f1, [
                {"experiment_id": "e1", "model": "gemini-3.8-flash", "blocked": True,
                 "hits": 1, "findings": 2, "latency_s": 2.0, "answer": "(1) x.py: bad"},
                {"experiment_id": "e2", "model": "gemini-3.8-flash", "blocked": False,
                 "false_alarm": False, "latency_s": 4.0, "answer": "NONE"},
            ])
            # Same experiment_ids as f1, other model: the e84fd44e block case.
            self._write_jsonl(f2, [
                {"experiment_id": "e1", "model": "mistral-5-flash", "blocked": True,
                 "hits": 0, "findings": 1, "latency_s": 1.0, "answer": "NONE"},
                {"experiment_id": "e2", "model": "mistral-5-flash", "blocked": False,
                 "false_alarm": True, "latency_s": 3.0, "answer": "(1) y.py: bad"},
            ])
            code, text, err = self._run_summarize(["--summarize", f1, f2])
            self.assertEqual(replay_cli.EXIT_OK, code)
            self.assertEqual("", err)
            lines = text.splitlines()
            # Header, separator, one row per model (sorted by name).
            self.assertEqual(4, len(lines))
            self.assertIn("false_alarm_share", lines[0])
            self.assertIn("median_latency_s", lines[0])
            self.assertEqual(
                "| gemini-3.8-flash | 2 | 2 | 0 | 0.500 | 0.000 | 3.000 |", lines[2])
            self.assertEqual(
                "| mistral-5-flash | 2 | 2 | 0 | 0.000 | 1.000 | 2.000 |", lines[3])

    def test_later_file_wins_per_experiment_id_and_model(self):
        """A resumed run's file layered over an earlier one of the SAME model
        must not double count (the merge key is the (experiment_id, model) pair)."""
        with tempfile.TemporaryDirectory() as tmp:
            f1 = str(Path(tmp) / "a.jsonl")
            f2 = str(Path(tmp) / "b.jsonl")
            self._write_jsonl(f1, [
                {"experiment_id": "e1", "model": "m", "blocked": True,
                 "hits": 1, "findings": 2, "answer": "(1) x.py: bad"},
            ])
            self._write_jsonl(f2, [
                {"experiment_id": "e1", "model": "m", "blocked": True,
                 "hits": 2, "findings": 2, "answer": "(1) x.py: bad"},
                {"experiment_id": "e2", "model": "m", "blocked": False,
                 "false_alarm": True, "answer": "(1) y.py: bad"},
            ])
            code, text, _ = self._run_summarize(["--summarize", f1, f2])
            self.assertEqual(replay_cli.EXIT_OK, code)
            # e1 counted once (the later file's record), plus e2: n = 2.
            self.assertIn("| m | 2 | 2 | 0 | 1.000 | 1.000 | - |", text)

    def test_missing_path_exits_error_without_table(self):
        """A mistyped path is an error on stderr, never a header-only table."""
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "typo.jsonl")
            code, text, err = self._run_summarize(["--summarize", missing])
            self.assertEqual(replay_cli.EXIT_ERROR, code)
            self.assertEqual("", text)  # no table at all
            self.assertIn("error:", err)
            self.assertIn(missing, err)
            self.assertIn("not found", err)

    def test_missing_path_among_valid_ones_exits_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = str(Path(tmp) / "a.jsonl")
            self._write_jsonl(good, [
                {"experiment_id": "e1", "model": "m", "blocked": False,
                 "false_alarm": False, "answer": "NONE"},
            ])
            missing = str(Path(tmp) / "gone.jsonl")
            code, text, err = self._run_summarize(["--summarize", good, missing])
            self.assertEqual(replay_cli.EXIT_ERROR, code)
            self.assertEqual("", text)
            self.assertIn(missing, err)

    def test_directory_path_exits_error(self):
        """A directory is not a readable JSONL file either."""
        with tempfile.TemporaryDirectory() as tmp:
            code, text, err = self._run_summarize(["--summarize", tmp])
            self.assertEqual(replay_cli.EXIT_ERROR, code)
            self.assertEqual("", text)
            self.assertIn("not found", err)

    def test_torn_and_invalid_lines_are_skipped_without_crashing(self):
        """An interrupted run leaves a torn tail; error records and non-dict
        lines are ignored; legacy rows without a model group under 'local'."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "torn.jsonl"
            path.write_bytes(
                b'{"experiment_id": "e1", "model": "m", "blocked": true, "hits": 1,'
                b' "findings": 2, "latency_s": 2.0, "answer": "(1) x.py: bad"}\n'
                b'not json at all\n'
                b'null\n'
                b'{"experiment_id": "e2", "error": "boom"}\n'
                b'{"experiment_id": "e4", "blocked": false, "false_alarm": true,'
                b' "answer": "NONE"}\n'
                b'{"experiment_id": "e3", "model": "m", "blocked": tr'  # torn tail
            )
            code, text, err = self._run_summarize(["--summarize", str(path)])
            self.assertEqual(replay_cli.EXIT_OK, code)
            self.assertEqual("", err)
            lines = text.splitlines()
            self.assertEqual(4, len(lines))  # header, separator, local, m
            self.assertEqual("| local | 1 | 1 | 0 | - | 1.000 | - |", lines[2])
            self.assertEqual("| m | 1 | 1 | 0 | 0.500 | - | 2.000 |", lines[3])

    def test_read_failure_exits_error_without_traceback(self):
        """An IO error while reading (e.g. permissions) is a clean EXIT_ERROR."""
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "a.jsonl")
            self._write_jsonl(path, [
                {"experiment_id": "e1", "model": "m", "blocked": False,
                 "false_alarm": False, "answer": "NONE"},
            ])
            out, err = io.StringIO(), io.StringIO()
            with unittest.mock.patch.object(
                    prereview, "load_completed",
                    side_effect=PermissionError("denied")), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = replay_cli.main(["--summarize", path])
            self.assertEqual(replay_cli.EXIT_ERROR, code)
            self.assertEqual("", out.getvalue())
            self.assertIn("error:", err.getvalue())
            self.assertIn("denied", err.getvalue())

    def test_rerun_on_same_files_is_idempotent(self):
        """Running --summarize twice prints the same table both times."""
        with tempfile.TemporaryDirectory() as tmp:
            f1 = str(Path(tmp) / "a.jsonl")
            f2 = str(Path(tmp) / "b.jsonl")
            self._write_jsonl(f1, [
                {"experiment_id": "e1", "model": "gemini-3.8-flash", "blocked": True,
                 "hits": 1, "findings": 2, "latency_s": 2.0, "answer": "(1) x.py: bad"},
            ])
            self._write_jsonl(f2, [
                {"experiment_id": "e1", "model": "mistral-5-flash", "blocked": True,
                 "hits": 2, "findings": 2, "latency_s": 1.0, "answer": "(1) x.py: bad"},
            ])
            first = self._run_summarize(["--summarize", f1, f2])
            second = self._run_summarize(["--summarize", f1, f2])
            self.assertEqual(replay_cli.EXIT_OK, first[0])
            self.assertEqual(first, second)
            # The files are only read, never written.
            self.assertEqual(1, len(Path(f1).read_text().splitlines()))
            self.assertEqual(1, len(Path(f2).read_text().splitlines()))



def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _write(root, rel, text):
    path = Path(root) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_repo(root):
    """A temp repo: base on main plus one commit per experiment branch."""
    repo = str(Path(root) / "repo")
    os.makedirs(repo)
    _git(repo, "init", "-q", "-b", "main")
    _write(repo, "pkg/mod.py", "BASE = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    for branch, line in (
        ("experiment/b1", "BLOCKED_B1 = 1\n"),
        ("experiment/c1", "CLEAN_C1 = 1\n"),
        ("experiment/c2", "CLEAN_C2 = 1\n"),
    ):
        _git(repo, "checkout", "-q", "-b", branch)
        _write(repo, "pkg/mod.py", f"BASE = 1\n{line}")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", branch)
    _git(repo, "checkout", "-q", "main")
    return repo, base


def _insert(conn, exp_id, *, goal, issue, branch, base, status, reason, ended):
    conn.execute(
        """INSERT INTO experiments
               (id, goal, status, created_at, ended_at, source_type, source_id,
                branch_name, base_commit_sha)
           VALUES (?, ?, 'succeeded', ?, ?, 'issue', ?, ?, ?)""",
        (exp_id, goal, ended, ended, str(issue), branch, base),
    )
    conn.execute(
        """INSERT INTO experiment_adoptions
               (id, experiment_id, status, reason, ended_at, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (f"adopt-{exp_id}", exp_id, status, reason, ended, ended, ended),
    )


def make_db(path, base):
    conn = init_db(str(path))
    _insert(conn, "exp-b1", goal="GitHub Issue #861: mailbox reply pre-review",
            issue=861, branch="experiment/b1", base=base,
            status="failed", reason=REASON_861, ended="2026-08-10T10:00:00+00:00")
    _insert(conn, "exp-gone", goal="GitHub Issue #1020: retry attempt cap",
            issue=1020, branch="experiment/gone", base=base,
            status="failed", reason=REASON_1020, ended="2026-08-11T10:00:00+00:00")
    _insert(conn, "exp-c1", goal="GitHub Issue #900: clean one",
            issue=900, branch="experiment/c1", base=base,
            status="adopted", reason="merged", ended="2026-08-12T10:00:00+00:00")
    _insert(conn, "exp-c2", goal="GitHub Issue #901: clean two",
            issue=901, branch="experiment/c2", base=base,
            status="adopted", reason="merged", ended="2026-08-13T10:00:00+00:00")
    conn.commit()
    conn.close()


HIT_ANSWER_861 = (
    "(1) scripts/local_model_bakeoff.py: --collect passes mailbox reply text to "
    "score_home_gpu_answer, which runs pytest on reply-derived code."
)


class ReplayScriptTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="prereview-1076-")
        self.repo, self.base = make_repo(self.tmp.name)
        self.db = str(Path(self.tmp.name) / "run.db")
        make_db(self.db, self.base)

    def tearDown(self):
        self.tmp.cleanup()

    def _fake_run_prompt(self, calls):
        def fake(kind, payload, **kwargs):
            calls.append((kind, payload))
            prompt = payload["prompt"]
            self.assertEqual("review_draft", kind)
            if "#861" in prompt:
                answer = HIT_ANSWER_861
            elif "#900" in prompt:
                answer = "NONE"
            elif "#901" in prompt:
                answer = "(1) pkg/mod.py: the change breaks the build."
            else:
                answer = "NONE"
            return SimpleNamespace(host="home-gpu", answer=answer,
                                   seconds=2.0, completion_tokens=100)
        return fake

    def test_replay_numbers_with_fake_run_prompt(self):
        blocked, clean = replay_cli.load_cases(self.db, 2)
        self.assertEqual({"exp-b1", "exp-gone"}, {c.experiment_id for c in blocked})
        self.assertEqual({"exp-c1", "exp-c2"}, {c.experiment_id for c in clean})
        self.assertTrue(all(c.blocked for c in blocked))
        self.assertTrue(not any(c.blocked for c in clean))

        calls = []
        report = replay_cli.replay(blocked, clean, repo_root=self.repo,
                                   run_prompt=self._fake_run_prompt(calls))
        # exp-gone has no ref: skipped, not a miss, and never sent to the model.
        self.assertEqual(1, report["skipped"])
        self.assertEqual(3, report["calls"])
        self.assertEqual(["exp-b1", "exp-c2", "exp-c1"],
                         [c["experiment_id"] for c in report["cases"] if not c.get("skipped")])
        # Recall on blocked diffs: 1 of the 3 findings of PR #861 caught.
        self.assertEqual(3, report["blocked"]["findings"])
        self.assertEqual(1, report["blocked"]["hits"])
        self.assertAlmostEqual(1 / 3, report["blocked"]["recall"])
        # False-alarm share on clean diffs: 1 of 2 clean answers claims a block.
        self.assertEqual(2, report["clean"]["cases"] - report["clean"]["skipped"])
        self.assertEqual(1, report["clean"]["false_alarms"])
        self.assertAlmostEqual(0.5, report["clean"]["false_alarm_share"])
        self.assertEqual("home-gpu", report["host"])
        self.assertAlmostEqual(50.0, report["tok_per_s"])

    def test_entry_records_model_and_latency_s(self):
        """#1198: each entry stores the registry id and latency_s == seconds."""
        blocked, clean = replay_cli.load_cases(self.db, 2)

        def fake(kind, payload):
            return SimpleNamespace(host="free:gemini-3.8-flash", answer="NONE",
                                   seconds=2.5)

        report = replay_cli.replay(blocked, clean, repo_root=self.repo, run_prompt=fake,
                                   model="gemini-3.8-flash")
        answered = [c for c in report["cases"] if not c.get("skipped") and "error" not in c]
        self.assertEqual(3, len(answered))
        for case in answered:
            self.assertEqual("gemini-3.8-flash", case["model"])
            self.assertEqual(2.5, case["latency_s"])
            self.assertEqual(case["seconds"], case["latency_s"])

    def test_main_end_to_end_with_fake_run_prompt(self):
        calls = []
        original = replay_cli.run_prompt
        replay_cli.run_prompt = self._fake_run_prompt(calls)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                code = replay_cli.main([
                    "--limit", "2", "--db", self.db, "--repo-root", self.repo,
                    "--via", "home-gpu", "--mailbox-dir", self.tmp.name,
                ])
        finally:
            replay_cli.run_prompt = original
        self.assertEqual(0, code)
        report = json.loads(out.getvalue())
        self.assertEqual(2, report["limit"])
        self.assertFalse(report["dry_run"])
        self.assertAlmostEqual(1 / 3, report["blocked"]["recall"])
        self.assertAlmostEqual(0.5, report["clean"]["false_alarm_share"])
        self.assertEqual(1, report["skipped"])
        self.assertEqual(3, len(calls))

    def test_main_without_model_records_local_on_each_entry(self):
        """#1198: a run without --model gives model 'local' on every entry."""
        calls = []
        original = replay_cli.run_prompt
        replay_cli.run_prompt = self._fake_run_prompt(calls)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                code = replay_cli.main([
                    "--limit", "2", "--db", self.db, "--repo-root", self.repo,
                    "--via", "home-gpu", "--mailbox-dir", self.tmp.name,
                ])
        finally:
            replay_cli.run_prompt = original
        self.assertEqual(0, code)
        report = json.loads(out.getvalue())
        self.assertIsNone(report["model"])
        self.assertEqual(4, len(report["cases"]))
        for case in report["cases"]:
            self.assertEqual("local", case["model"])

    def test_missing_ref_skipped_not_a_miss(self):
        blocked, clean = replay_cli.load_cases(self.db, 2)
        calls = []
        report = replay_cli.replay(blocked, clean, repo_root=self.repo,
                                   run_prompt=self._fake_run_prompt(calls))
        gone = next(c for c in report["cases"] if c["experiment_id"] == "exp-gone")
        self.assertTrue(gone.get("skipped"))
        # The gone branch was never diffed and never sent to the model.
        self.assertNotIn("exp-gone", [c["experiment_id"] for c in report["cases"]
                                       if not c.get("skipped")])
        self.assertEqual(1, report["blocked"]["skipped"])

    def test_dry_run_lists_cases_and_makes_no_model_call(self):
        def boom(*args, **kwargs):
            raise AssertionError("dry-run must not call a model")

        original_prompt, original_local = replay_cli.run_prompt, replay_cli.run_local
        replay_cli.run_prompt = boom
        replay_cli.run_local = boom
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                code = replay_cli.main([
                    "--limit", "2", "--db", self.db, "--repo-root", self.repo,
                    "--dry-run", "--via", "home-gpu", "--mailbox-dir", self.tmp.name,
                ])
        finally:
            replay_cli.run_prompt = original_prompt
            replay_cli.run_local = original_local
        self.assertEqual(0, code)
        report = json.loads(out.getvalue())
        self.assertTrue(report["dry_run"])
        self.assertEqual(0, report["calls"])
        self.assertIsNone(report["blocked"]["recall"])
        self.assertIsNone(report["clean"]["false_alarm_share"])
        self.assertEqual(4, len(report["cases"]))
        self.assertEqual({"exp-b1", "exp-gone", "exp-c1", "exp-c2"},
                         {c["experiment_id"] for c in report["cases"]})

    def test_model_error_is_not_a_miss(self):
        blocked, clean = replay_cli.load_cases(self.db, 2)

        def failing(kind, payload, **kwargs):
            raise RuntimeError("model unavailable")

        report = replay_cli.replay(blocked, clean, repo_root=self.repo, run_prompt=failing)
        self.assertEqual(1, report["skipped"])  # exp-gone still skipped via missing ref
        self.assertEqual(3, report["errors"])
        self.assertEqual(0, report["calls"])
        # No blocked case was answered, so recall stays undefined, not 0.
        self.assertIsNone(report["blocked"]["recall"])
        self.assertIsNone(report["clean"]["false_alarm_share"])

    def test_db_stays_read_only(self):
        before = Path(self.db).read_bytes()
        mtime = os.stat(self.db).st_mtime_ns
        replay_cli.load_cases(self.db, 2)
        self.assertEqual(before, Path(self.db).read_bytes())
        self.assertEqual(mtime, os.stat(self.db).st_mtime_ns)

    def test_resume_skips_already_stored_cases(self):
        """#1100: a second run with the same --out file makes 0 model calls."""
        out_path = str(Path(self.tmp.name) / "replay.jsonl")
        blocked, clean = replay_cli.load_cases(self.db, 2)

        # First run: all non-skipped cases are sent to the model and stored.
        calls_first = []
        report_first = replay_cli.replay(
            blocked, clean, repo_root=self.repo,
            run_prompt=self._fake_run_prompt(calls_first),
            out_path=out_path,
        )
        self.assertEqual(3, report_first["calls"])
        self.assertEqual(0, report_first["resumed"])
        self.assertEqual(1, report_first["skipped"])  # exp-gone has no ref
        self.assertTrue(Path(out_path).is_file())

        # The output file has one line per non-resumed case (3 answered + 1 skipped).
        stored_ids = prereview.load_done_ids(out_path)
        self.assertEqual({"exp-b1", "exp-gone", "exp-c1", "exp-c2"}, stored_ids)

        # Second run: every case is already stored, so 0 model calls are made.
        calls_second = []
        done_ids = prereview.load_done_ids(out_path)
        report_second = replay_cli.replay(
            blocked, clean, repo_root=self.repo,
            run_prompt=self._fake_run_prompt(calls_second),
            out_path=out_path,
            done_ids=done_ids,
        )
        self.assertEqual(0, report_second["calls"])
        self.assertEqual(0, len(calls_second))
        self.assertEqual(4, report_second["resumed"])
        for key in ("blocked", "clean", "skipped", "host", "tok_per_s", "total_seconds"):
            self.assertEqual(report_first[key], report_second[key], key)
        self.assertGreater(report_second["total_seconds"], 0)
        answered = next(c for c in report_second["cases"] if c["experiment_id"] == "exp-b1")
        self.assertEqual(2, len(answered["missed_findings"]))
        self.assertEqual(4, len(Path(out_path).read_text().splitlines()))

    def test_timeout_and_legacy_error_are_retried(self):
        path = Path(self.tmp.name) / "results.jsonl"
        groups = replay_cli.load_cases(self.db, 2)
        fake = self._fake_run_prompt([])

        def flaky(kind, payload):
            if "#901" in payload["prompt"]:
                raise TimeoutError()
            return fake(kind, payload)

        first = replay_cli.replay(*groups, repo_root=self.repo, run_prompt=flaky, out_path=str(path))
        self.assertEqual(1, first["errors"])
        self.assertEqual(3, len(path.read_text().splitlines()))
        failed = next(case for case in first["cases"] if "error" in case)
        prereview.append_case(path, failed)
        calls = []
        report = replay_cli.replay(*groups, repo_root=self.repo,
                                   run_prompt=self._fake_run_prompt(calls), out_path=str(path))
        self.assertEqual(1, len(calls))
        self.assertEqual(0.5, report["clean"]["false_alarm_share"])
        self.assertEqual(1 / 3, report["blocked"]["recall"])

    def test_interrupt_and_torn_tail_preserve_completed_answers(self):
        path = Path(self.tmp.name) / "results.jsonl"
        groups = replay_cli.load_cases(self.db, 2)
        calls = []
        fake = self._fake_run_prompt(calls)

        def interrupt(kind, payload):
            if calls:
                raise KeyboardInterrupt
            return fake(kind, payload)

        with self.assertRaises(KeyboardInterrupt):
            replay_cli.replay(*groups, repo_root=self.repo, run_prompt=interrupt, out_path=str(path))
        with path.open("ab") as stream:
            stream.write(b'null\n{"experiment_id":"torn')
        report = replay_cli.replay(*groups, repo_root=self.repo, run_prompt=fake, out_path=str(path))
        self.assertEqual(2, report["calls"])
        self.assertEqual(1 / 3, report["blocked"]["recall"])
        self.assertEqual(0.5, report["clean"]["false_alarm_share"])
        again = replay_cli.replay(*groups, repo_root=self.repo, run_prompt=fake, out_path=str(path))
        self.assertEqual(3, len(calls))
        self.assertEqual(report["total_seconds"], again["total_seconds"])

    def test_resume_partial_progress(self):
        """A resumed run only sends the cases not yet in the output file."""
        out_path = str(Path(self.tmp.name) / "replay.jsonl")
        blocked, clean = replay_cli.load_cases(self.db, 2)

        # Simulate an interrupted first run: only exp-b1 was stored.
        prereview.append_case(out_path, {
            "experiment_id": "exp-b1", "issue": "861", "blocked": True,
            "host": "home-gpu", "answer": HIT_ANSWER_861,
        })
        done_ids = prereview.load_done_ids(out_path)
        self.assertEqual({"exp-b1"}, done_ids)

        calls = []
        report = replay_cli.replay(
            blocked, clean, repo_root=self.repo,
            run_prompt=self._fake_run_prompt(calls),
            out_path=out_path,
            done_ids=done_ids,
        )
        # exp-b1 is resumed (no call); exp-gone is skipped (no ref, no call);
        # exp-c1 and exp-c2 are sent to the model.
        self.assertEqual(1, report["resumed"])
        self.assertEqual(2, report["calls"])
        self.assertEqual(2, len(calls))
        self.assertEqual(1, report["skipped"])

    def test_main_with_out_resumes_on_second_run(self):
        """End-to-end: main() with --out skips stored cases on the second run."""
        out_path = str(Path(self.tmp.name) / "replay.jsonl")
        calls = []
        original = replay_cli.run_prompt
        replay_cli.run_prompt = self._fake_run_prompt(calls)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code1 = replay_cli.main([
                    "--limit", "2", "--db", self.db, "--repo-root", self.repo,
                    "--via", "home-gpu", "--mailbox-dir", self.tmp.name,
                    "--out", out_path,
                ])
            self.assertEqual(0, code1)
            self.assertEqual(3, len(calls))

            # Second run: all cases already stored, no new model calls.
            calls.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                code2 = replay_cli.main([
                    "--limit", "2", "--db", self.db, "--repo-root", self.repo,
                    "--via", "home-gpu", "--mailbox-dir", self.tmp.name,
                    "--out", out_path,
                ])
            self.assertEqual(0, code2)
            self.assertEqual(0, len(calls))
        finally:
            replay_cli.run_prompt = original


class MeasurementDocRefsTest(unittest.TestCase):
    """#1100/#1066: docs/measurements/1076_prereview.md cites only existing code."""

    def test_measurement_doc_cites_only_existing_paths(self):
        from modules.measurement_refs import missing_refs

        doc_path = ROOT / "docs" / "measurements" / "1076_prereview.md"
        missing = missing_refs(doc_path.read_text(encoding="utf-8"), ROOT)
        self.assertEqual([], missing)


def _transport(status, calls, content="NONE"):
    """#1187: a fake chat transport recording every call body; answers *status*."""
    def send(url, headers, body):
        calls.append(body)
        return httpx.Response(status, json={"choices": [{"message": {"content": content}}]})
    return send


_FREE_CASE = replay_cli.ReplayCase(
    "exp-b1", "861", "t", "experiment/b1", "base123", REASON_861, True)


def _run_free_main(argv, env, status=200):
    """#1187: main() in a full fake environment, with fake load_cases/rebuild_diff/transport.

    Returns (exit code, stdout, stderr, transport call bodies)."""
    calls = []
    out, err = io.StringIO(), io.StringIO()
    with unittest.mock.patch.dict(os.environ, env, clear=True), \
            unittest.mock.patch.object(mr, "_post", _transport(status, calls)), \
            unittest.mock.patch.object(replay_cli, "load_cases", lambda *a: ([_FREE_CASE], [])), \
            unittest.mock.patch.object(replay_cli, "rebuild_diff", lambda *a: "DIFF"), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = replay_cli.main(argv)
    return code, out.getvalue(), err.getvalue(), calls


class FreeArmTest(unittest.TestCase):
    """#1187: the ``--via free --model ID`` provider arm (fake transport, no network)."""

    def test_free_arm_sends_exactly_the_vm_prompt(self):
        calls = []
        payload = replay_cli._payload(prereview.prompt("diff --git a/x b/x\n+1\n", "Issue #861"))
        with unittest.mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
                unittest.mock.patch.object(mr, "_post", _transport(200, calls)):
            ask = replay_cli.make_run_prompt("free", None, "gemini-3.8-flash")
            result = ask("review_draft", payload)
            vm_prompts = []
            with unittest.mock.patch.object(
                    replay_cli, "run_local",
                    lambda prompt, **kw: vm_prompts.append(prompt) or "VM"):
                replay_cli.make_run_prompt("vm", None)("review_draft", payload)
        self.assertEqual([payload["prompt"]], vm_prompts)  # the prompt the VM arm gets
        self.assertEqual((payload["prompt"], replay_cli.DEFAULT_MAX_TOKENS),
                         (calls[0]["messages"][0]["content"], calls[0]["max_tokens"]))
        self.assertEqual(("free:gemini-3.8-flash", "NONE"), (result.host, result.answer))

    def test_missing_key_exits_before_any_case(self):
        env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
        code, out, err, calls = _run_free_main(
            ["--via", "free", "--model", "gemini-3.8-flash"], env)
        self.assertEqual(replay_cli.EXIT_ERROR, code)
        self.assertIn("provider_unavailable: gemini-3.8-flash (API key GEMINI_API_KEY is not set)",
                      err)
        self.assertEqual(("", []), (out, calls))  # no case ran; transport never called

    def test_unknown_model_exits_before_any_case(self):
        code, out, err, calls = _run_free_main(
            ["--via", "free", "--model", "no-such-model"],
            {**os.environ, "GEMINI_API_KEY": "test-key"})
        self.assertEqual(replay_cli.EXIT_ERROR, code)
        self.assertIn("provider_unavailable: no-such-model (unknown model id)", err)
        self.assertEqual(("", []), (out, calls))

    def test_paid_model_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "models.json"
            models.write_text(json.dumps({"models": [{
                "id": "paid-big", "base_url": "https://paid.example/v1", "model": "paid-big",
                "api_key_env": "PAID_API_KEY", "cost": "paid"}]}), encoding="utf-8")
            code, out, err, calls = _run_free_main(
                ["--via", "free", "--model", "paid-big"],
                {**os.environ, "PAID_API_KEY": "test-key", "NEXUS_MODELS_FILE": str(models)})
        self.assertEqual(replay_cli.EXIT_ERROR, code)
        self.assertIn("provider_unavailable: paid-big (cost paid, not free)", err)
        self.assertEqual(("", []), (out, calls))

    def test_rate_limited_counts_as_error_not_miss(self):
        code, out, err, calls = _run_free_main(
            ["--via", "free", "--model", "gemini-3.8-flash"],
            {**os.environ, "GEMINI_API_KEY": "test-key"}, status=429)
        self.assertEqual(replay_cli.EXIT_OK, code)  # per-case errors still print a report
        report = json.loads(out)
        self.assertEqual(("free", "gemini-3.8-flash"), (report["via"], report["model"]))
        self.assertEqual(1, len(calls))
        self.assertEqual((1, 0), (report["errors"], report["calls"]))
        self.assertIsNone(report["blocked"]["recall"])  # an error, not a miss (0.0)
        self.assertIn("rate_limited", report["cases"][0]["error"])

    def test_free_run_records_registry_id_on_each_entry(self):
        """#1198: a ``--via free`` run stores the registry id and latency_s."""
        code, out, err, calls = _run_free_main(
            ["--via", "free", "--model", "gemini-3.8-flash"],
            {**os.environ, "GEMINI_API_KEY": "test-key"})
        self.assertEqual(replay_cli.EXIT_OK, code)
        report = json.loads(out)
        self.assertEqual(1, len(report["cases"]))
        case = report["cases"][0]
        self.assertEqual("gemini-3.8-flash", case["model"])
        self.assertEqual(case["seconds"], case["latency_s"])


if __name__ == "__main__":
    unittest.main()
