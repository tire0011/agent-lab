"""Tests for scripts/verify_issue_1012_followup.py (#1012).

The claude review of PR #1011 (#1008) asked how often the
``parse_changed_paths`` disagreement fallback (timing_check regex vs strict
header/+++ parse, including CRLF diffs) would fire in production verification
runs. These tests pin the classification the measurement script performs, the
per-stored-diff replay accounting, the cohort/exit-code rules, the safe
``--out`` handling, and the interrupted/crashed/halfway/rerun behavior of the
report write; the real measurement on the production snapshot is recorded in
docs/measurements/1012_followup.md.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import stat
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_issue_1012_followup.py"
_spec = importlib.util.spec_from_file_location("verify_issue_1012_followup", SCRIPT)
verify = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verify)

_LF_DIFF = (
    "diff --git a/modules/worker.py b/modules/worker.py\n"
    "--- a/modules/worker.py\n"
    "+++ b/modules/worker.py\n"
    "@@ -1 +1 @@\n"
    "-VALUE = 1\n"
    "+VALUE = 2\n"
)

_RENAME_DIFF = (
    "diff --git a/modules/old.py b/modules/new.py\n"
    "--- a/modules/old.py\n"
    "+++ b/modules/new.py\n"
)

_PLAIN_UNIFIED = "--- a/modules/gone.py\n+++ /dev/null\n"

_QUOTED_HEADER_DIFF = (
    'diff --git a/"docs/my file.md" b/"docs/my file.md"\n'
    '--- a/"docs/my file.md"\n'
    '+++ b/"docs/my file.md"\n'
)

# A vertical tab is a splitlines() boundary but not a re.MULTILINE one, and
# \S excludes it: the strict per-line parse sees both lines, the regex does
# not - a disagreement without any carriage return.
_VTAB_DIFF = "diff --git a/modules/worker.py b/modules/worker.py\v+++ b/modules/worker.py\n"

# A carriage return inside a content line: splitlines() splits there but no
# header/file line is affected, so both parsers still agree - a carriage
# return alone is not a disagreement.
_CR_IN_CONTENT_DIFF = _LF_DIFF.replace("-VALUE = 1", "-VALUE = 1\rJUNK")

# A header-less unified diff with CRLF endings: the regex cannot match the
# \r-terminated +++ line, the strict parse can - a disagreement whose old
# side (--- a/old_only.py) the historical guard excluded from its comparison.
_PLAIN_UNIFIED_CRLF = "--- a/old_only.py\r\n+++ b/new_only.py\r\n"


def _printed_json(stream_mock) -> dict:
    """Reassemble the JSON object a mocked print() wrote in several chunks."""
    return json.loads("".join(call.args[0] for call in stream_mock.write.call_args_list))


def _make_db(path: Path, experiments: list[tuple[str, str | None]], runs: list[str]) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE experiments (id TEXT PRIMARY KEY, diff_text TEXT)")
        conn.execute("CREATE TABLE verification_runs (id INTEGER PRIMARY KEY, experiment_id TEXT)")
        conn.executemany("INSERT INTO experiments (id, diff_text) VALUES (?, ?)", experiments)
        conn.executemany(
            "INSERT INTO verification_runs (experiment_id) VALUES (?)", [(r,) for r in runs]
        )


class ClassifyDiffTests(unittest.TestCase):
    def test_plain_lf_diff_agrees(self) -> None:
        result = verify.classify_diff(_LF_DIFF)
        self.assertEqual(result["outcome"], verify.AGREE)
        self.assertFalse(result["has_carriage_return"])
        self.assertEqual(result["regex_paths"], {"modules/worker.py"})
        self.assertEqual(result["compare_paths"], {"modules/worker.py"})

    def test_rename_keeps_both_sides_and_agrees(self) -> None:
        result = verify.classify_diff(_RENAME_DIFF)
        self.assertEqual(result["outcome"], verify.AGREE)
        self.assertEqual(result["regex_paths"], {"modules/old.py", "modules/new.py"})

    def test_plain_unified_deletion_agrees_via_old_side(self) -> None:
        # The regex reads no "---" line, but the #1008 comparison only covers
        # header and +++ paths; the old side is added afterwards.
        result = verify.classify_diff(_PLAIN_UNIFIED)
        self.assertEqual(result["outcome"], verify.AGREE)
        self.assertEqual(result["old_side"], {"modules/gone.py"})
        self.assertEqual(result["compare_paths"], set())

    def test_crlf_diff_is_a_disagreement_with_carriage_return(self) -> None:
        result = verify.classify_diff(_LF_DIFF.replace("\n", "\r\n"))
        self.assertEqual(result["outcome"], verify.DISAGREEMENT)
        self.assertTrue(result["has_carriage_return"])
        # \r is whitespace for \S, so the MULTILINE regex cannot match a CRLF
        # line at all, while splitlines() strips the \r for the strict parse.
        self.assertEqual(result["regex_paths"], set())
        self.assertEqual(result["compare_paths"], {"modules/worker.py"})

    def test_vtab_split_is_a_non_cr_disagreement(self) -> None:
        result = verify.classify_diff(_VTAB_DIFF)
        self.assertEqual(result["outcome"], verify.DISAGREEMENT)
        self.assertFalse(result["has_carriage_return"])

    def test_carriage_return_in_content_is_not_a_disagreement(self) -> None:
        # A \r anywhere is flagged, but it does not by itself make the parsers
        # disagree - the category is "contains a carriage return", not "CRLF".
        result = verify.classify_diff(_CR_IN_CONTENT_DIFF)
        self.assertEqual(result["outcome"], verify.AGREE)
        self.assertTrue(result["has_carriage_return"])

    def test_old_side_is_excluded_from_the_comparison(self) -> None:
        # Header-less CRLF unified diff: the disagreement is between the regex
        # (nothing) and the strict +++ path; the --- old side must not appear
        # in the strict comparison set.
        result = verify.classify_diff(_PLAIN_UNIFIED_CRLF)
        self.assertEqual(result["outcome"], verify.DISAGREEMENT)
        self.assertTrue(result["has_carriage_return"])
        self.assertEqual(result["regex_paths"], set())
        self.assertEqual(result["compare_paths"], {"new_only.py"})
        self.assertEqual(result["old_side"], {"old_only.py"})

    def test_quoted_header_is_a_strict_error_not_a_disagreement(self) -> None:
        result = verify.classify_diff(_QUOTED_HEADER_DIFF)
        self.assertEqual(result["outcome"], verify.STRICT_ERROR)

    def test_empty_diff_is_empty(self) -> None:
        self.assertEqual(verify.classify_diff("")["outcome"], verify.EMPTY)

    def test_regex_side_matches_timing_check(self) -> None:
        from modules import timing_check

        for diff in (_LF_DIFF, _RENAME_DIFF, _LF_DIFF.replace("\n", "\r\n"), _VTAB_DIFF):
            with self.subTest(diff=diff[:40]):
                self.assertEqual(verify.regex_paths(diff), set(timing_check._changed_paths(diff)))


class MeasureTests(unittest.TestCase):
    def _snapshot(self, tmp: str) -> Path:
        db = Path(tmp) / "snapshot.db"
        _make_db(
            db,
            experiments=[
                ("exp-lf", _LF_DIFF),
                # Same stored diff as exp-lf: replayed once, counted per diff.
                ("exp-lf-duplicate", _LF_DIFF),
                ("exp-crlf", _LF_DIFF.replace("\n", "\r\n")),
                ("exp-vtab", _VTAB_DIFF),
                ("exp-quoted", _QUOTED_HEADER_DIFF),
                ("exp-none", None),
                ("exp-empty", ""),
                ("exp-no-runs", _LF_DIFF),
            ],
            # exp-lf has two runs (a retry) and exp-lf-duplicate shares its
            # diff: the run count is reported separately from the replayed
            # diffs, and the shared diff is replayed only once.
            runs=["exp-lf", "exp-lf-duplicate", "exp-crlf", "exp-vtab", "exp-lf"],
        )
        return db

    def test_measure_replays_per_stored_diff_and_splits_run_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = verify.measure(self._snapshot(tmp), max_examples=5)
        verification = report["cohorts"]["verification"]
        # 4 verification-linked experiments, but only 3 distinct stored diffs
        # (exp-lf and exp-lf-duplicate share one); 5 run rows in total.
        self.assertEqual(verification["experiments"], 4)
        self.assertEqual(verification["replayed_diffs"], 3)
        self.assertEqual(verification["verification_runs"], 5)
        self.assertEqual(verification["agree"], 1)
        self.assertEqual(verification["disagreement"], 2)
        self.assertEqual(verification["disagreement_cr"], 1)
        self.assertEqual(verification["disagreement_other"], 1)
        self.assertEqual(verification["disagreement_pct"], 66.667)
        self.assertEqual(verification["strict_error"], 0)
        all_experiments = report["cohorts"]["all_experiments"]
        self.assertEqual(all_experiments["experiments"], 6)
        # _LF_DIFF is shared by three of the six experiments: 4 distinct diffs.
        self.assertEqual(all_experiments["replayed_diffs"], 4)
        self.assertEqual(all_experiments["strict_error"], 1)
        self.assertEqual(all_experiments["disagreement"], 2)
        # Examples are capped and keyed by the experiments sharing the diff.
        self.assertEqual(len(verification["examples"]), 2)
        by_ids = {tuple(sorted(ex["experiment_ids"])): ex for ex in verification["examples"]}
        self.assertIn(("exp-crlf",), by_ids)
        self.assertIn(("exp-vtab",), by_ids)

    def test_measure_examples_exclude_old_side_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "snapshot.db"
            _make_db(db, experiments=[("exp-plain-crlf", _PLAIN_UNIFIED_CRLF)], runs=["exp-plain-crlf"])
            report = verify.measure(db, max_examples=5)
        example = report["cohorts"]["verification"]["examples"][0]
        self.assertEqual(example["strict_only"], ["new_only.py"])
        self.assertEqual(example["regex_only"], [])
        self.assertNotIn("old_only.py", example["strict_only"] + example["regex_only"])
        self.assertTrue(example["has_carriage_return"])

    def test_measure_reports_the_caveats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = verify.measure(self._snapshot(tmp))
        caveats = " ".join(report["caveats"])
        self.assertIn("replayed_diffs", caveats)
        self.assertIn("truncated or updated", caveats)
        self.assertIn("reverted by #1013", caveats)
        self.assertIn("carriage return", caveats)

    def test_measure_opens_the_snapshot_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = self._snapshot(tmp)
            db.chmod(stat.S_IRUSR)  # mode=ro must not need write access
            with mock.patch.object(verify.sqlite3, "connect", wraps=sqlite3.connect) as spy:
                report = verify.measure(db)
            self.assertEqual(report["cohorts"]["verification"]["replayed_diffs"], 3)
            self.assertIn("mode=ro", spy.call_args.args[0])
            self.assertTrue(spy.call_args.kwargs.get("uri"))


class MainExitCodeTests(unittest.TestCase):
    def _snapshot(self, tmp: str) -> Path:
        db = Path(tmp) / "snapshot.db"
        _make_db(
            db,
            experiments=[("exp-lf", _LF_DIFF), ("exp-crlf", _LF_DIFF.replace("\n", "\r\n"))],
            runs=["exp-lf", "exp-crlf"],
        )
        return db

    def test_missing_snapshot_argument_is_incomplete_not_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {}, clear=True):
                with mock.patch("sys.stdout") as stdout:
                    code = verify.main([])
            self.assertEqual(code, 2)  # documented incomplete status
            report = _printed_json(stdout)
            self.assertEqual(report["outcome"], "incomplete")
            self.assertIn(verify.PROD_DB_SNAPSHOT_ENV, report["reason"])

    def test_missing_snapshot_file_is_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("sys.stderr") as stderr:
                code = verify.main(["--db", str(Path(tmp) / "missing.db")])
            self.assertEqual(code, 1)
            self.assertEqual(_printed_json(stderr)["outcome"], "failed")

    def test_empty_verification_cohort_is_incomplete_even_with_context(self) -> None:
        # all_experiments has data but nothing is linked to verification_runs:
        # the contextual cohort alone must not make the run succeed.
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "snapshot.db"
            _make_db(db, experiments=[("exp-no-runs", _LF_DIFF)], runs=[])
            with mock.patch("sys.stdout") as stdout:
                code = verify.main(["--db", str(db)])
            self.assertEqual(code, 2)
            report = _printed_json(stdout)
            self.assertEqual(report["outcome"], "incomplete")
            self.assertEqual(report["cohorts"]["verification"]["replayed_diffs"], 0)
            self.assertGreater(report["cohorts"]["all_experiments"]["replayed_diffs"], 0)

    def test_nonempty_verification_cohort_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("sys.stdout"):
                self.assertEqual(verify.main(["--db", str(self._snapshot(tmp))]), 0)

    def test_main_writes_out_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = self._snapshot(tmp)
            out = Path(tmp) / "report.json"
            with mock.patch("sys.stdout"):
                code = verify.main(["--db", str(db), "--out", str(out)])
            self.assertEqual(code, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["outcome"], "passed")
            self.assertEqual(report["cohorts"]["verification"]["disagreement"], 1)


class OutputSafetyTests(unittest.TestCase):
    """--out must never clobber the input, and the write must be atomic:
    interrupted, crashed, half-finished, or repeated runs leave either the
    old report intact or the new one complete, never a truncated file."""

    def _snapshot(self, tmp: str) -> Path:
        db = Path(tmp) / "snapshot.db"
        _make_db(db, experiments=[("exp-lf", _LF_DIFF)], runs=["exp-lf"])
        return db

    def test_out_rejects_the_input_path_itself(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = self._snapshot(tmp)
            before = db.read_bytes()
            with mock.patch("sys.stderr"):
                code = verify.main(["--db", str(db), "--out", str(db)])
            self.assertEqual(code, 1)
            self.assertEqual(db.read_bytes(), before)

    def test_out_rejects_a_hard_link_to_the_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = self._snapshot(tmp)
            alias = Path(tmp) / "alias.json"
            os.link(db, alias)
            before = db.read_bytes()
            with mock.patch("sys.stderr"):
                code = verify.main(["--db", str(db), "--out", str(alias)])
            self.assertEqual(code, 1)
            self.assertEqual(db.read_bytes(), before)
            self.assertEqual(alias.read_bytes(), before)

    def test_out_rejects_a_symlink_alias_of_the_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = self._snapshot(tmp)
            alias = Path(tmp) / "link.json"
            alias.symlink_to(db)
            before = db.read_bytes()
            with mock.patch("sys.stderr"):
                code = verify.main(["--db", str(db), "--out", str(alias)])
            self.assertEqual(code, 1)
            self.assertEqual(db.read_bytes(), before)
            self.assertTrue(alias.is_symlink())

    def test_failed_write_keeps_the_existing_report_and_leaves_no_temp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = self._snapshot(tmp)
            out = Path(tmp) / "report.json"
            out.write_text('{"old": true}\n', encoding="utf-8")
            with mock.patch("sys.stderr"):
                with mock.patch.object(verify.os, "replace", side_effect=OSError("disk full")):
                    code = verify.main(["--db", str(db), "--out", str(out)])
            self.assertEqual(code, 1)
            self.assertEqual(out.read_text(encoding="utf-8"), '{"old": true}\n')
            self.assertEqual(list(Path(tmp).glob("report.json.*.tmp")), [])

    def test_interrupted_write_keeps_the_existing_report_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = self._snapshot(tmp)
            out = Path(tmp) / "report.json"
            out.write_text('{"old": true}\n', encoding="utf-8")
            with mock.patch.object(verify.os, "fdopen", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    verify.main(["--db", str(db), "--out", str(out)])
            self.assertEqual(out.read_text(encoding="utf-8"), '{"old": true}\n')
            self.assertEqual(list(Path(tmp).glob("report.json.*.tmp")), [])

    def test_write_report_atomic_failure_on_a_fresh_path_creates_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            with mock.patch.object(verify.os, "replace", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    verify.write_report_atomic(out, "{}")
            self.assertFalse(out.exists())
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])

    def test_rerunning_is_idempotent_and_replaces_the_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = self._snapshot(tmp)
            out = Path(tmp) / "report.json"
            # measured_at is the only wall-clock field; pin it so byte equality
            # tests the rerun, not whether a second boundary was crossed (#1372).
            frozen = mock.patch.object(verify, "datetime", **{
                "now.return_value": datetime(2026, 12, 31, tzinfo=timezone.utc)})
            with mock.patch("sys.stdout"), frozen:
                self.assertEqual(verify.main(["--db", str(db), "--out", str(out)]), 0)
                first = out.read_bytes()
                self.assertEqual(verify.main(["--db", str(db), "--out", str(out)]), 0)
                second = out.read_bytes()
            self.assertEqual(first, second)
            self.assertEqual(json.loads(second)["outcome"], "passed")
            self.assertEqual(list(Path(tmp).glob("report.json.*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
