#!/usr/bin/env python3
"""Post-merge measurement for issue #1372 (review follow-up for #1368).

The mistral review of PR #1371 deferred #1346 part 2's Measure step so the
change could merge: three days later, report on #1346 how many local drafts
were started, how many were for issues that cannot be drafted in agent-lab
(target 0), and how many of the 10 function-fill cases have a result. This
script computes those numbers over ``[merge of #1368, now)`` on
``local_drafts.created_at``; posting the comment stays with the tick.

``undraftable_drafts`` replays the exact tick call (``draft_skip_reason``
with ``eu_step``/``external`` worked out the same way) on an open-issues
export passed as ``--issues-json``, because the snapshot stores issue
numbers, not issue text. Without an export the value is ``null``, never 0:
a missing export must not read as "target met".

Reads the NEXUS_PROD_DB_SNAPSHOT copy read-only only; the live database is
never opened and the live llama-server is never touched (#987). Exit 0 =
report computed, 2 = usage error, 1 = database error; the report is one
JSON object on stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.draft_eligibility import draft_skip_reason  # noqa: E402
from modules.function_fill_probe_scheduler import CASES as FF_CASES  # noqa: E402
from modules.nexus_initiative import EXTERNAL_ISSUE_MARK, is_eu_step  # noqa: E402

EXIT_ERROR, EXIT_USAGE = 1, 2
MERGE_AT = "2026-12-30T14:00:16+00:00"  # #1368 merged on main (e42aae2)


def connect_read_only(db_path: str) -> sqlite3.Connection:
    """Open the run_store with ``mode=ro``: never created, never written."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {db_path}")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def _exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                        (table,)).fetchone() is not None


def measure(conn: sqlite3.Connection, since: str, until: str,
            issues: list[dict[str, Any]] | None) -> dict[str, Any]:
    """The three Measure-step numbers; a missing table counts as empty."""
    drafted: list[tuple] = []
    if _exists(conn, "local_drafts"):
        drafted = conn.execute(
            "SELECT issue, outcome FROM local_drafts WHERE created_at >= ? AND created_at < ?",
            (since, until)).fetchall()
    undraftable: dict[str, int] | None = None
    if issues is not None:
        by_number = {int(i["number"]): i for i in issues
                     if isinstance(i, dict) and i.get("number") is not None}
        titles = {n: str(i.get("title") or "") for n, i in by_number.items()} or None
        undraftable = {}
        for issue_number, _ in drafted:
            issue = by_number.get(int(issue_number))
            if issue is None:  # drafted for an issue now closed: nothing to replay
                continue
            body = str(issue.get("body") or "")
            reason = draft_skip_reason(
                str(issue.get("title") or ""), body, datetime.now(timezone.utc).date(),
                titles, issue_number=int(issue_number),
                eu_step=is_eu_step(issue.get("title"), body),
                external=EXTERNAL_ISSUE_MARK in body)
            if reason:
                undraftable[reason] = undraftable.get(reason, 0) + 1
    fills: dict[str, int] = {}
    if _exists(conn, "local_function_fills"):
        keys = {(c["module"], c["function"], c["commit"]) for c in FF_CASES}
        fills = dict(Counter(str(r[3]) for r in conn.execute(
            'SELECT module, function, "commit", outcome FROM local_function_fills')
            if (r[0], r[1], r[2]) in keys))
    return {
        "since": since, "until": until,
        "drafts_started": len(drafted),
        "draft_outcomes": dict(Counter(str(r[1]) for r in drafted)),
        "undraftable_drafts": None if undraftable is None else sum(undraftable.values()),
        "undraftable_by_reason": undraftable,
        # False = no --issues-json: the count is unknown, not zero.
        "undraftable_checked": issues is not None,
        "function_fill_with_result": sum(fills.values()),
        "function_fill_total": len(FF_CASES),
        "function_fill_outcomes": fills,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="verify_issue_1372_followup.py",
        description="Measure the #1368 Measure-step numbers on the run_store "
                    "(read-only; #1372).")
    parser.add_argument("--db", help="run_store SQLite path (default: "
                        "$NEXUS_PROD_DB_SNAPSHOT or $AGENT_DB_PATH)")
    parser.add_argument("--issues-json",
                        help="JSON list of open-issue dicts, to replay the tick's "
                             "draft_skip_reason call on every drafted issue")
    args = parser.parse_args(argv)
    db_path = (args.db or os.environ.get("NEXUS_PROD_DB_SNAPSHOT")
               or os.environ.get("AGENT_DB_PATH"))
    if not db_path:
        print("error: no database path: pass --db or set NEXUS_PROD_DB_SNAPSHOT "
              "or AGENT_DB_PATH", file=sys.stderr)
        return EXIT_USAGE
    issues: list[dict[str, Any]] | None = None
    if args.issues_json:
        try:
            loaded = json.loads(Path(args.issues_json).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"error: cannot read {args.issues_json}: {exc}", file=sys.stderr)
            return EXIT_USAGE
        if not isinstance(loaded, list):
            print(f"error: {args.issues_json}: expected a JSON list", file=sys.stderr)
            return EXIT_USAGE
        issues = loaded
    try:
        conn = connect_read_only(db_path)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except sqlite3.Error as exc:
        print(f"error: cannot open {db_path}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    try:
        report = measure(conn, MERGE_AT, datetime.now(timezone.utc).isoformat(), issues)
    except sqlite3.Error as exc:
        print(f"error: cannot read {db_path}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        conn.close()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
