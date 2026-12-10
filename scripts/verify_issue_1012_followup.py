#!/usr/bin/env python3
"""Measure, on stored production verification-run diffs, how often the #1008
``parse_changed_paths`` disagreement fallback would have fired (issue #1012).

The claude review of PR #1011 (#1008) noted that the then-new guard - return
``None`` (full-suite fallback) whenever the ``timing_check.changed_paths``
regex and the strict ``diff --git``/``+++`` header parse disagree, which
includes CRLF diffs - is safe but may cause more full-suite fallbacks than
before. This script quantifies that on real Nexus data. #1008 was later
reverted by #1013, so this is a replay of the historical guard, not of the
current code.

Every distinct stored ``experiments.diff_text`` of an experiment that has
production ``verification_runs`` rows is replayed once through both parsers
and classified:

* ``agree`` - both parsers extract the same header/``+++`` paths; no fallback
  from parsing,
* ``disagreement`` - the regex and the strict parse differ, so the #1008
  guard would newly return ``None`` (split into ``disagreement_cr`` when the
  diff contains a carriage return anywhere - not proven to be CRLF line
  endings - and ``disagreement_other`` otherwise),
* ``strict_error`` - a header line fails the strict parse already, so the
  result was ``None`` before #1008 as well,
* ``empty`` - both parsers find no paths, ``None`` either way.

Caveats baked into the report: the total ``verification_runs`` row count is
reported separately from the number of replayed stored diffs, because
retries of one experiment can verify different diffs and a stored
``diff_text`` can be truncated or updated after a repair - the zero (or
non-zero) disagreement count therefore applies only to the stored text, not
to every historical run input.

Real Nexus data is read only through the NEXUS_PROD_DB_SNAPSHOT copy, opened
read-only (``mode=ro``); the live database is never opened.

Exit code 0 = report produced with a non-empty verification cohort,
1 = failed, 2 = incomplete (snapshot omitted, or the verification cohort has
no stored diffs to replay). The report is one JSON object on stdout (and
``--out``; the ``--out`` write is atomic and never targets the input file).
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules import targeted_verification as tv  # noqa: E402
from modules import timing_check  # noqa: E402

PROD_DB_SNAPSHOT_ENV = "NEXUS_PROD_DB_SNAPSHOT"

# Cohorts measured: distinct stored diffs of experiments that actually ran
# production verification, and (for context) every stored experiment diff.
COHORTS = ("verification", "all_experiments")

# Classification outcomes, stable strings for the report and the tests.
AGREE = "agree"
DISAGREEMENT = "disagreement"
STRICT_ERROR = "strict_error"
EMPTY = "empty"

# Report-level caveats, stable strings so the tests can pin them.
CAVEATS = (
    "Counts apply only to the stored experiments.diff_text values; a "
    "verification run may have verified a different diff, and retries of one "
    "experiment can verify different diffs, so the cohort does not cover "
    "every run input - 'verification_runs' is the total row count, "
    "'replayed_diffs' the distinct stored diffs actually replayed.",
    "A stored diff_text can be truncated or updated after a repair, so the "
    "zero-disagreement result is limited to the stored text.",
    "#1008 was reverted by #1013; this replays the historical guard, and the "
    "snapshot cannot establish why no stored diff contains a carriage return.",
    "'disagreement_cr' counts diffs containing a carriage return anywhere; it "
    "is not proven that CRLF line endings caused the mismatch.",
)


def open_snapshot(path: str | os.PathLike[str]) -> sqlite3.Connection:
    """Open the snapshot with ``mode=ro``: never created, never written."""
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=10)


def strict_parse(diff: str) -> tuple[set[str], set[str], bool]:
    """The strict per-line parse of #1008: ``(compare_paths, old_side, ok)``.

    ``compare_paths`` is exactly the set the historical #1008 guard compared
    against ``timing_check.changed_paths``: both sides of every
    ``diff --git`` header plus the ``+++`` side of every ``---``/``+++``
    line. ``old_side`` collects the ``---`` side, which the guard excluded
    from its comparison (it only added it to the returned paths). ``ok`` is
    False as soon as a header or file line fails the strict regex, which
    alone already makes the result ``None``.
    """
    compare_paths: set[str] = set()
    old_side: set[str] = set()
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            match = tv._STRICT_HEADER.match(line)
            if match is None:
                return compare_paths, old_side, False
            compare_paths.update(match.groups())
        elif line.startswith(("--- ", "+++ ")):
            match = tv._FILE_LINE.match(line)
            if match is None:
                return compare_paths, old_side, False
            if match.group(1):
                (old_side if line.startswith("---") else compare_paths).add(match.group(1))
    return compare_paths, old_side, True


def regex_paths(diff: str) -> set[str]:
    """What ``timing_check.changed_paths`` (the #1008 public name of
    ``_changed_paths``) extracts: ``diff --git`` headers and ``+++`` lines
    via one MULTILINE regex over the whole diff."""
    return set(timing_check._changed_paths(diff))


def classify_diff(diff: str) -> dict[str, Any]:
    """Classify one stored diff the way the #1008 guard would have seen it."""
    compare_paths, old_side, ok = strict_parse(diff)
    regex = regex_paths(diff)
    if not ok:
        outcome = STRICT_ERROR
    elif regex != compare_paths:
        outcome = DISAGREEMENT
    elif not (regex | old_side):
        outcome = EMPTY
    else:
        outcome = AGREE
    return {
        "outcome": outcome,
        # A carriage return anywhere in the diff - not proof of CRLF endings.
        "has_carriage_return": "\r" in diff,
        "regex_paths": regex,
        "compare_paths": compare_paths,
        "old_side": old_side,
    }


def load_cohort(conn: sqlite3.Connection, cohort: str) -> list[tuple[str, list[str]]]:
    """``[(diff_text, [experiment_id, ...])]`` - one entry per distinct stored
    diff of the cohort, so disagreements are counted per stored diff, not
    once per experiment."""
    if cohort == "verification":
        query = (
            "SELECT e.diff_text, e.id FROM experiments e "
            "WHERE e.diff_text IS NOT NULL AND length(e.diff_text) > 0 "
            "AND EXISTS (SELECT 1 FROM verification_runs v WHERE v.experiment_id = e.id) "
            "ORDER BY e.id"
        )
    elif cohort == "all_experiments":
        query = (
            "SELECT e.diff_text, e.id FROM experiments e "
            "WHERE e.diff_text IS NOT NULL AND length(e.diff_text) > 0 "
            "ORDER BY e.id"
        )
    else:
        raise ValueError(f"unknown cohort {cohort!r}")
    groups: dict[str, list[str]] = {}
    order: list[str] = []
    for diff, experiment_id in conn.execute(query):
        if diff not in groups:
            groups[diff] = []
            order.append(diff)
        groups[diff].append(experiment_id)
    return [(diff, groups[diff]) for diff in order]


def cohort_experiment_count(conn: sqlite3.Connection, cohort: str) -> int:
    """Distinct experiments with a non-empty stored diff in one cohort."""
    if cohort == "verification":
        query = (
            "SELECT count(DISTINCT e.id) FROM experiments e "
            "WHERE e.diff_text IS NOT NULL AND length(e.diff_text) > 0 "
            "AND EXISTS (SELECT 1 FROM verification_runs v WHERE v.experiment_id = e.id)"
        )
    elif cohort == "all_experiments":
        query = (
            "SELECT count(DISTINCT e.id) FROM experiments e "
            "WHERE e.diff_text IS NOT NULL AND length(e.diff_text) > 0"
        )
    else:
        raise ValueError(f"unknown cohort {cohort!r}")
    return int(conn.execute(query).fetchone()[0])


def verification_run_count(conn: sqlite3.Connection) -> int:
    """Total ``verification_runs`` rows - run inputs, not replayed diffs."""
    return int(conn.execute("SELECT count(*) FROM verification_runs").fetchone()[0])


def measure_cohort(rows: list[tuple[str, list[str]]], max_examples: int) -> dict[str, Any]:
    """Classify every distinct stored diff of one cohort and summarize."""
    counts = {AGREE: 0, DISAGREEMENT: 0, STRICT_ERROR: 0, EMPTY: 0}
    cr = 0
    examples: list[dict[str, Any]] = []
    for diff, experiment_ids in rows:
        result = classify_diff(diff)
        counts[result["outcome"]] += 1
        if result["outcome"] == DISAGREEMENT:
            if result["has_carriage_return"]:
                cr += 1
            if len(examples) < max_examples:
                # Compared against the strict header and +++ set only; the
                # old side (---) that the historical guard excluded from its
                # comparison is not part of the path differences.
                examples.append({
                    "experiment_ids": experiment_ids,
                    "has_carriage_return": result["has_carriage_return"],
                    "regex_only": sorted(result["regex_paths"] - result["compare_paths"]),
                    "strict_only": sorted(result["compare_paths"] - result["regex_paths"]),
                })
    total = len(rows)
    return {
        "replayed_diffs": total,
        "agree": counts[AGREE],
        "disagreement": counts[DISAGREEMENT],
        "disagreement_cr": cr,
        "disagreement_other": counts[DISAGREEMENT] - cr,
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
        for name in COHORTS:
            cohorts[name]["experiments"] = cohort_experiment_count(conn, name)
    cohorts["verification"]["verification_runs"] = runs
    return {
        "issue": 1012,
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "db": str(db_path),
        "note": (
            "Replay of the stored experiment diffs through the timing_check regex and "
            "the strict header/+++ parse; 'disagreement' is the extra full-suite "
            "fallback the #1008 guard would have added (#1012). The production subset "
            "planner uses 'git diff --name-only -z' and bypasses the parser, so this "
            "estimates what the historical guard would have flagged on the stored "
            "diffs."
        ),
        "caveats": list(CAVEATS),
        "cohorts": cohorts,
    }


def _same_file(a: Path, b: Path) -> bool:
    """True when both paths exist and share device and inode (hard links)."""
    try:
        sa = os.stat(a)
        sb = os.stat(b)
    except OSError:
        return False
    return (sa.st_dev, sa.st_ino) == (sb.st_dev, sb.st_ino)


def ensure_distinct_output(out: str | os.PathLike[str], db: str | os.PathLike[str]) -> None:
    """Reject an ``--out`` destination that resolves to the input snapshot.

    Covers the destination being the snapshot itself, a symlink alias of it,
    or a hard link to it (same device and inode), so the read-only measurement
    can never overwrite its own input.
    """
    out_path = Path(out)
    db_path = Path(db)
    if os.path.realpath(out_path) == os.path.realpath(db_path) or _same_file(out_path, db_path):
        raise ValueError(
            f"--out {out} resolves to the input snapshot {db}; refusing to overwrite it"
        )


def write_report_atomic(dest: str | os.PathLike[str], text: str) -> None:
    """Write *text* to *dest* via a temporary file plus atomic replacement.

    A crash, interruption, or failure halfway through leaves any existing
    report untouched and removes the temporary file; re-running simply
    replaces the report again with the same content.
    """
    dest_path = Path(dest)
    fd, tmp = tempfile.mkstemp(dir=str(dest_path.parent), prefix=dest_path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, dest_path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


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
            # Documented incomplete status: no snapshot was provided at all.
            report = {
                "issue": 1012,
                "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "outcome": "incomplete",
                "reason": f"no snapshot provided: pass --db or set ${PROD_DB_SNAPSHOT_ENV}",
            }
            print(json.dumps(report, indent=2, sort_keys=True))
            return 2
        snapshot = Path(args.db)
        if not snapshot.is_file():
            raise ValueError("snapshot file is missing")
        if args.out:
            ensure_distinct_output(args.out, snapshot)
        report = measure(snapshot, max_examples=max(0, args.max_examples))
        # Success requires a non-empty verification cohort; the contextual
        # all_experiments cohort alone is not enough.
        if report["cohorts"]["verification"]["replayed_diffs"] > 0:
            report["outcome"] = "passed"
        else:
            report["outcome"] = "incomplete"
            report["reason"] = "verification cohort has no stored diffs to replay"
        text = json.dumps(report, indent=2, sort_keys=True)
        if args.out:
            write_report_atomic(args.out, text)
        print(text)
        return 0 if report["outcome"] == "passed" else 2
    except Exception as exc:  # noqa: BLE001 - a failed measurement is exit 1
        print(json.dumps({"outcome": "failed", "error": f"{type(exc).__name__}: {exc}"}),
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
