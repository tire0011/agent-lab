#!/usr/bin/env python3
"""Measure, on production verification-run diffs, how often the #1008
``parse_changed_paths`` disagreement fallback would fire (issue #1012).

The claude review of PR #1011 (#1008) noted that the then-new guard - return
``None`` (full-suite fallback) whenever the ``timing_check.changed_paths``
regex and the strict ``diff --git``/``+++`` header parse disagree, which
includes CRLF diffs - is safe but may cause more full-suite fallbacks than
before. This script quantifies that on real Nexus data: every stored
experiment diff of an experiment that has production ``verification_runs``
rows is replayed through both parsers and classified:

* ``agree`` - both parsers extract the same paths; no fallback from parsing,
* ``disagreement`` - the regex and the strict parse differ, so the #1008
  guard would newly return ``None`` (split into ``crlf`` when the diff
  contains a carriage return, ``other`` otherwise),
* ``strict_error`` - a header line fails the strict parse already, so the
  result was ``None`` before #1008 as well,
* ``empty`` - both parsers find no paths, ``None`` either way.

Real Nexus data is read only through the NEXUS_PROD_DB_SNAPSHOT copy, opened
read-only (``mode=ro``); the live database is never opened.

Exit code 0 = report produced, 1 = failed, 2 = incomplete (no snapshot or an
empty cohort). The report is one JSON object on stdout (and ``--out``).
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules import targeted_verification as tv  # noqa: E402
from modules import timing_check  # noqa: E402

PROD_DB_SNAPSHOT_ENV = "NEXUS_PROD_DB_SNAPSHOT"

# Cohorts measured: diffs of experiments that actually ran production
# verification, and (for context) every stored experiment diff.
COHORTS = ("verification", "all_experiments")

# Classification outcomes, stable strings for the report and the tests.
AGREE = "agree"
DISAGREEMENT = "disagreement"
STRICT_ERROR = "strict_error"
EMPTY = "empty"


def open_snapshot(path: str | os.PathLike[str]) -> sqlite3.Connection:
    """Open the snapshot with ``mode=ro``: never created, never written."""
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=10)


def strict_parse(diff: str) -> tuple[set[str], set[str], bool]:
    """The strict per-line parse of #1008: ``(header_paths, old_side, ok)``.

    ``header_paths`` collects both sides of every ``diff --git`` header and
    the ``+++`` side of every ``---``/``+++`` line; ``old_side`` the ``---``
    side. ``ok`` is False as soon as a header or file line fails the strict
    regex, which alone already makes the result ``None``.
    """
    header_paths: set[str] = set()
    old_side: set[str] = set()
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            match = tv._STRICT_HEADER.match(line)
            if match is None:
                return header_paths, old_side, False
            header_paths.update(match.groups())
        elif line.startswith(("--- ", "+++ ")):
            match = tv._FILE_LINE.match(line)
            if match is None:
                return header_paths, old_side, False
            if match.group(1):
                (old_side if line.startswith("---") else header_paths).add(match.group(1))
    return header_paths, old_side, True


def regex_paths(diff: str) -> set[str]:
    """What ``timing_check.changed_paths`` (the #1008 public name of
    ``_changed_paths``) extracts: ``diff --git`` headers and ``+++`` lines
    via one MULTILINE regex over the whole diff."""
    return set(timing_check._changed_paths(diff))


def classify_diff(diff: str) -> dict[str, Any]:
    """Classify one diff the way the #1008 guard would see it."""
    header_paths, old_side, ok = strict_parse(diff)
    regex = regex_paths(diff)
    if not ok:
        outcome = STRICT_ERROR
    elif regex != header_paths:
        outcome = DISAGREEMENT
    elif not (regex | old_side):
        outcome = EMPTY
    else:
        outcome = AGREE
    return {
        "outcome": outcome,
        "crlf": "\r" in diff,
        "regex_paths": regex,
        "strict_paths": header_paths | old_side,
    }


def load_cohort(conn: sqlite3.Connection, cohort: str) -> list[tuple[str, str]]:
    """``[(experiment_id, diff_text)]`` for one cohort, diffs non-empty."""
    if cohort == "verification":
        query = (
            "SELECT DISTINCT e.id, e.diff_text FROM experiments e "
            "WHERE e.diff_text IS NOT NULL AND length(e.diff_text) > 0 "
            "AND EXISTS (SELECT 1 FROM verification_runs v WHERE v.experiment_id = e.id) "
            "ORDER BY e.id"
        )
    elif cohort == "all_experiments":
        query = (
            "SELECT e.id, e.diff_text FROM experiments e "
            "WHERE e.diff_text IS NOT NULL AND length(e.diff_text) > 0 "
            "ORDER BY e.id"
        )
    else:
        raise ValueError(f"unknown cohort {cohort!r}")
    return [(row[0], row[1]) for row in conn.execute(query)]


def verification_run_count(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT count(*) FROM verification_runs").fetchone()[0])


def measure_cohort(rows: list[tuple[str, str]], max_examples: int) -> dict[str, Any]:
    """Classify every diff of one cohort and summarize the outcomes."""
    counts = {AGREE: 0, DISAGREEMENT: 0, STRICT_ERROR: 0, EMPTY: 0}
    crlf = 0
    examples: list[dict[str, Any]] = []
    for experiment_id, diff in rows:
        result = classify_diff(diff)
        counts[result["outcome"]] += 1
        if result["outcome"] == DISAGREEMENT:
            if result["crlf"]:
                crlf += 1
            if len(examples) < max_examples:
                examples.append({
                    "experiment_id": experiment_id,
                    "crlf": result["crlf"],
                    "regex_only": sorted(result["regex_paths"] - result["strict_paths"]),
                    "strict_only": sorted(result["strict_paths"] - result["regex_paths"]),
                })
    total = len(rows)
    return {
        "experiments": total,
        "agree": counts[AGREE],
        "disagreement": counts[DISAGREEMENT],
        "disagreement_crlf": crlf,
        "disagreement_other": counts[DISAGREEMENT] - crlf,
        "disagreement_pct": round(100.0 * counts[DISAGREEMENT] / total, 3) if total else None,
        "strict_error": counts[STRICT_ERROR],
        "empty": counts[EMPTY],
        "examples": examples,
    }


def measure(db_path: str | os.PathLike[str], max_examples: int = 10) -> dict[str, Any]:
    """Full report: both cohorts classified, read-only, as one dict."""
    with closing(open_snapshot(db_path)) as conn:
        runs = verification_run_count(conn)
        cohorts = {
            name: measure_cohort(load_cohort(conn, name), max_examples)
            for name in COHORTS
        }
    cohorts["verification"]["verification_runs"] = runs
    return {
        "issue": 1012,
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "db": str(db_path),
        "note": (
            "Replay of stored experiment diffs through the timing_check regex and "
            "the strict header parse; 'disagreement' is the extra full-suite "
            "fallback the #1008 guard would add (#1012)."
        ),
        "cohorts": cohorts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.environ.get(PROD_DB_SNAPSHOT_ENV),
                        help="offline snapshot (default: $NEXUS_PROD_DB_SNAPSHOT)")
    parser.add_argument("--out", help="also write the JSON report to this file")
    parser.add_argument("--max-examples", type=int, default=10,
                        help="disagreement examples kept per cohort (default: 10)")
    args = parser.parse_args(argv)
    try:
        if not args.db:
            raise ValueError(f"provide --db or ${PROD_DB_SNAPSHOT_ENV}")
        snapshot = Path(args.db)
        if not snapshot.is_file():
            raise ValueError("snapshot file is missing")
        report = measure(snapshot, max_examples=max(0, args.max_examples))
        if not any(report["cohorts"][name]["experiments"] for name in COHORTS):
            report["outcome"] = "incomplete"
        else:
            report["outcome"] = "passed"
        text = json.dumps(report, indent=2, sort_keys=True)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if report["outcome"] == "passed" else 2
    except Exception as exc:  # noqa: BLE001 - a failed measurement is exit 1
        print(json.dumps({"outcome": "failed", "error": f"{type(exc).__name__}: {exc}"}),
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
