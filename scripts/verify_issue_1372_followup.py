#!/usr/bin/env python3
"""Post-merge measurement for issue #1372 (review follow-up for #1368).

The Measure step #1346 deferred in the review of #1371: how many local drafts
were started since #1368 merged, how many were for issues that cannot be
drafted in agent-lab (target 0), and how many of the 10 function-fill cases
have a result. The numbers cover ``[merge, now)`` on ``local_drafts.created_at``.

Each draft is replayed at its own ``created_at`` (UTC date) against the issues
the ``--issues-json`` export can prove were open then (entries carrying a
``closed_at`` date); without that history "draftable" verdicts are reported as
unreliable, never as target met. Drafts missing from the export make the count
unknown (``undraftable_missing`` lists them). Function-fill coverage counts
distinct case identities with a valid measurement; ``error``/``invalid_case``
outcomes are retained separately. Reads the snapshot read-only only (#987).
Exit 0 = computed, 2 = usage error, 1 = database error.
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
# draft_skip_reason classifications that depend on which issues were OPEN when
# the draft started; a current open-issues export cannot reconstruct that set.
HISTORY_REASONS = ("waits_for", "split_parent")
# function_fill_probe_scheduler.summary_markdown: these outcomes store no measurement.
NO_MEASUREMENT = ("invalid_case", "error")


def connect_read_only(db_path: str) -> sqlite3.Connection:
    """Open the run_store with ``mode=ro``: never created, never written."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {db_path}")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def _exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                        (table,)).fetchone() is not None


def _parse_ts(value: Any) -> datetime | None:
    """An ISO timestamp as an aware UTC datetime, or None when unusable."""
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _open_at(entry: dict, started: datetime) -> bool | None:
    """Whether the entry was an open issue at ``started``; None when unknown."""
    if entry.get("closed_at"):
        when = _parse_ts(entry["closed_at"])
        return None if when is None else when > started
    if str(entry.get("state") or "").lower() == "closed":
        return None
    return True


def measure(conn: sqlite3.Connection, since: str, until: str,
            issues: list[dict[str, Any]] | None) -> dict[str, Any]:
    """The three Measure-step numbers; a missing table counts as empty.

    The undraftable count is None - unknown, never 0 - unless every draft was
    found in the export and evaluated at its own start, so an incomplete check
    cannot read as "target met".
    """
    drafted: list[tuple] = []
    if _exists(conn, "local_drafts"):
        drafted = conn.execute(
            "SELECT issue, outcome, created_at FROM local_drafts"
            " WHERE created_at >= ? AND created_at < ?",
            (since, until)).fetchall()
    by_number: dict[int, dict] = {}
    historical = False
    for i in issues or []:
        if not isinstance(i, dict) or i.get("number") is None:
            continue
        try:
            by_number[int(i["number"])] = i
        except (TypeError, ValueError):
            continue  # unreadable number: drafts for it stay missing
        historical = historical or bool(i.get("closed_at"))
    missing: list[Any] = []
    unreliable: set[str] = set()
    by_reason: dict[str, int] | None = None
    if issues is not None:
        by_reason = {}
        for issue_number, _, created_at in drafted:
            started = _parse_ts(created_at)
            try:
                number = int(issue_number)
            except (TypeError, ValueError):
                number = None
            issue = by_number.get(number) if number is not None else None
            if issue is None or started is None:
                missing.append(number if number is not None else str(issue_number))
                continue
            titles: dict[int, str] = {}
            complete = historical
            for n, entry in by_number.items():
                open_at = _open_at(entry, started)
                if open_at is None:
                    complete = False
                elif open_at:
                    titles[n] = str(entry.get("title") or "")
            body = str(issue.get("body") or "")
            reason = draft_skip_reason(
                str(issue.get("title") or ""), body, started.date(), titles,
                issue_number=number, eu_step=is_eu_step(issue.get("title"), body),
                external=EXTERNAL_ISSUE_MARK in body)
            if reason:
                by_reason[reason] = by_reason.get(reason, 0) + 1
            elif not complete:
                # "Draftable" on an open set that cannot be reconstructed at the
                # draft's start may hide a waits_for/split_parent violation.
                unreliable.update(HISTORY_REASONS)
    checked = issues is not None and not missing and not unreliable
    fills: dict[tuple, set] = {}
    if _exists(conn, "local_function_fills"):
        keys = {(c["module"], c["function"], c["commit"]) for c in FF_CASES}
        for r in conn.execute(
                'SELECT module, function, "commit", outcome FROM local_function_fills'):
            if (r[0], r[1], r[2]) in keys:
                fills.setdefault((r[0], r[1], r[2]), set()).add(str(r[3]))
    valid = {k for k, v in fills.items() if set(v) - set(NO_MEASUREMENT)}
    fill_outcomes = Counter(o for k in valid for o in fills[k] if o not in NO_MEASUREMENT)
    fill_bad = Counter(o for v in fills.values() for o in v if o in NO_MEASUREMENT)
    return {
        "since": since, "until": until,
        "drafts_started": len(drafted),
        "draft_outcomes": dict(Counter(str(r[1]) for r in drafted)),
        "undraftable_drafts": sum(by_reason.values()) if checked else None,
        "undraftable_by_reason": by_reason,
        "undraftable_checked": checked,
        "undraftable_missing": sorted(missing, key=str),
        "undraftable_unreliable": sorted(unreliable),
        "function_fill_with_result": len(valid),
        "function_fill_total": len(FF_CASES),
        "function_fill_outcomes": dict(fill_outcomes),
        "function_fill_unsuccessful": dict(fill_bad),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="verify_issue_1372_followup.py", description=__doc__.splitlines()[0])
    parser.add_argument("--db", help="run_store SQLite path (default: "
                        "$NEXUS_PROD_DB_SNAPSHOT or $AGENT_DB_PATH)")
    parser.add_argument("--issues-json",
                        help="JSON list of issue dicts (number, title, body, optional "
                             "state/closed_at to reconstruct which issues were open when "
                             "each draft started), to replay the tick's draft_skip_reason "
                             "call on every drafted issue")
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
        return EXIT_ERROR
    except sqlite3.Error as exc:
        print(f"error: cannot open {db_path}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    try:
        report = measure(conn, MERGE_AT, datetime.now(timezone.utc).isoformat(), issues)
    except Exception as exc:  # noqa: BLE001 - a clean error exit, never a traceback
        print(f"error: cannot measure {db_path}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        conn.close()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
