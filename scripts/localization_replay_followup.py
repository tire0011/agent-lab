#!/usr/bin/env python3
"""Preview or apply the reviewed GitHub follow-up for the #721 VM replay."""

from __future__ import annotations

import argparse
from contextlib import closing
import fcntl
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.github_work_tracking import GitHubWorkTrackingError, GitHubWorkTrackingService
from scripts.localization_replay import metrics, summarize_rows

REPOSITORY = "tire0011/agent-lab"
EVIDENCE = "docs/evidence/issue-850-localization-replay.json"
COMMENT_ISSUES = (696, 637)
CLOSE_ISSUE = 696


def followup_body(evidence: dict) -> str:
    rows = evidence["rows"]
    if len(rows) != 20 or len({row["commit_sha"] for row in rows}) != 20:
        raise ValueError("Expected 20 distinct scored commits for #721")
    for row in rows:
        if (
            not re.fullmatch("[0-9a-f]{40}", row["commit_sha"])
            or metrics(row["predicted"], row["actual"])
            != (row["recall_at_5"], row["precision_at_5"])
            or not math.isfinite(row["seconds"])
            or row["seconds"] < 0
        ):
            raise ValueError(f"Invalid measured row for {row['commit_sha']}")
    summary = summarize_rows(rows)
    if summary != evidence["summary"] or summary["misses"] != ["recall_at_5"]:
        raise ValueError("The stored summary must match the measured recall-only failure")

    return (
        "<!-- nexus-issue-850-localization-replay -->\n"
        "The #721 VM replay scored 20 commits with the 7B localizer.\n\n"
        f"- Mean recall@5: {summary['mean_recall_at_5']:.6f}\n"
        f"- Mean precision@5: {summary['mean_precision_at_5']:.6f}\n"
        f"- Median elapsed time: {summary['median_seconds']:.2f} s\n"
        f"- p90 elapsed time: {summary['p90_seconds']:.2f} s\n\n"
        "Recall missed the 0.60 threshold. The median passed the 60 s limit. "
        "Keep `NEXUS_LOCAL_LOCALIZE` off by default and close #696 on the recall result.\n\n"
        f"Measured rows and summary: `{EVIDENCE}` (tracked in #850)."
    )


def apply_followup(tracker: GitHubWorkTrackingService, body: str) -> None:
    """Reconcile each remote action before writing. Stop on ambiguous results."""
    if tracker.repository != REPOSITORY:
        raise ValueError("Unexpected repository for the #850 follow-up")
    for issue in COMMENT_ISSUES:
        if not tracker.issue_comment_contains(issue, body):
            tracker.comment(issue, body)
            if not tracker.issue_comment_contains(issue, body):
                raise GitHubWorkTrackingError(f"Replay comment on #{issue} is not visible yet")
    state = tracker.get_issue(CLOSE_ISSUE)["state"]
    if state == "open":
        tracker.close_issue(CLOSE_ISSUE, state_reason="completed")
    elif state != "closed":
        raise GitHubWorkTrackingError(f"Unexpected state for #{CLOSE_ISSUE}: {state!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true",
                        help="apply the reviewed comments and closure to GitHub")
    args = parser.parse_args()
    try:
        body = followup_body(json.loads((ROOT / EVIDENCE).read_text(encoding="utf-8")))
        if args.apply:
            # Serialize runs of this checkout, including a retry after process death.
            with Path(__file__).open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with closing(GitHubWorkTrackingService(
                    db_path=":memory:", repo_root=str(ROOT), repository=REPOSITORY,
                )) as tracker:
                    tracker.require_lifecycle_ready()
                    apply_followup(tracker, body)
            print("GitHub follow-up complete.")
        else:
            print(json.dumps({
                "repository": REPOSITORY,
                "actions": [
                    *({"comment_on": issue, "body": body} for issue in COMMENT_ISSUES),
                    {"close_issue": CLOSE_ISSUE, "state_reason": "completed"},
                ],
            }, indent=2))
    except (GitHubWorkTrackingError, OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Localization follow-up failed: {exc}\n")


if __name__ == "__main__":
    main()
