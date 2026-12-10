"""Tests for scripts/verify_issue_1012_followup.py (#1012).

The claude review of PR #1011 (#1008) asked how often the
``parse_changed_paths`` disagreement fallback (timing_check regex vs strict
header parse, including CRLF diffs) would fire in production verification
runs. These tests pin the classification the measurement script performs and
its end-to-end report on a synthetic snapshot; the real measurement on the
production snapshot is recorded in docs/measurements/1012_followup.md.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import stat
import tempfile
import unittest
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
# not - a disagreement that is not CRLF.
_VTAB_DIFF = "diff --git a/modules/worker.py b/modules/worker.py\v+++ b/modules/worker.py\n"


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
        self.assertFalse(result["crlf"])
        self.assertEqual(result["regex_paths"], {"modules/worker.py"})
        self.assertEqual(result["strict_paths"], {"modules/worker.py"})

    def test_rename_keeps_both_sides_and_agrees(self) -> None:
        result = verify.classify_diff(_RENAME_DIFF)
        self.assertEqual(result["outcome"], verify.AGREE)
        self.assertEqual(result["regex_paths"], {"modules/old.py", "modules/new.py"})

    def test_plain_unified_deletion_agrees_via_old_side(self) -> None:
        # The regex reads no "---" line, but the #1008 comparison only covers
        # header and +++ paths; the old side is added afterwards.
        result = verify.classify_diff(_PLAIN_UNIFIED)
        self.assertEqual(result["outcome"], verify.AGREE)
        self.assertEqual(result["strict_paths"], {"modules/gone.py"})

    def test_crlf_diff_is_a_disagreement(self) -> None:
        result = verify.classify_diff(_LF_DIFF.replace("\n", "\r\n"))
        self.assertEqual(result["outcome"], verify.DISAGREEMENT)
        self.assertTrue(result["crlf"])
        # \r is whitespace for \S, so the MULTILINE regex cannot match a CRLF
        # line at all, while splitlines() strips the \r for the strict parse.
        self.assertEqual(result["regex_paths"], set())
        self.assertEqual(result["strict_paths"], {"modules/worker.py"})

    def test_vtab_split_is_a_non_crlf_disagreement(self) -> None:
        result = verify.classify_diff(_VTAB_DIFF)
        self.assertEqual(result["outcome"], verify.DISAGREEMENT)
        self.assertFalse(result["crlf"])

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
                ("exp-crlf", _LF_DIFF.replace("\n", "\r\n")),
                ("exp-vtab", _VTAB_DIFF),
                ("exp-quoted", _QUOTED_HEADER_DIFF),
                ("exp-none", None),
                ("exp-empty", ""),
                ("exp-no-runs", _LF_DIFF),
            ],
            runs=["exp-lf", "exp-crlf", "exp-vtab", "exp-lf"],
        )
        return db

    def test_measure_classifies_both_cohorts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = verify.measure(self._snapshot(tmp), max_examples=5)
        verification = report["cohorts"]["verification"]
        self.assertEqual(verification["experiments"], 3)
        self.assertEqual(verification["verification_runs"], 4)
        self.assertEqual(verification["agree"], 1)
        self.assertEqual(verification["disagreement"], 2)
        self.assertEqual(verification["disagreement_crlf"], 1)
        self.assertEqual(verification["disagreement_other"], 1)
        self.assertEqual(verification["disagreement_pct"], 66.667)
        self.assertEqual(verification["strict_error"], 0)
        all_experiments = report["cohorts"]["all_experiments"]
        self.assertEqual(all_experiments["experiments"], 5)
        self.assertEqual(all_experiments["strict_error"], 1)
        self.assertEqual(all_experiments["disagreement"], 2)
        # Examples are capped and carry only repo-relative paths.
        self.assertEqual(len(verification["examples"]), 2)
        for example in verification["examples"]:
            self.assertIn(example["experiment_id"], {"exp-crlf", "exp-vtab"})

    def test_measure_opens_the_snapshot_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = self._snapshot(tmp)
            db.chmod(stat.S_IRUSR)  # mode=ro must not need write access
            with mock.patch.object(verify.sqlite3, "connect", wraps=sqlite3.connect) as spy:
                report = verify.measure(db)
            self.assertEqual(report["cohorts"]["verification"]["experiments"], 3)
            self.assertIn("mode=ro", spy.call_args.args[0])
            self.assertTrue(spy.call_args.kwargs.get("uri"))

    def test_main_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = self._snapshot(tmp)
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(verify.main([]), 1)  # no --db, no env
            self.assertEqual(verify.main(["--db", str(db)]), 0)
            empty = Path(tmp) / "empty.db"
            _make_db(empty, experiments=[("exp-none", None)], runs=[])
            self.assertEqual(verify.main(["--db", str(empty)]), 2)
            self.assertEqual(verify.main(["--db", str(Path(tmp) / "missing.db")]), 1)

    def test_main_writes_out_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = self._snapshot(tmp)
            out = Path(tmp) / "report.json"
            with mock.patch("sys.stdout") as stdout:
                code = verify.main(["--db", str(db), "--out", str(out)])
            self.assertEqual(code, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["outcome"], "passed")
            self.assertEqual(report["cohorts"]["verification"]["disagreement"], 2)


if __name__ == "__main__":
    unittest.main()
