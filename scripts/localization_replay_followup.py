#!/usr/bin/env python3
"""Preview or apply the reviewed GitHub follow-up for a localization replay.

The measured rows and summary live in a tracked evidence JSON file. Expected
row count, thresholds and missed gates are derived from that evidence, so any
replay can be followed up without editing this script.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import fcntl
import hashlib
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


def rows_digest(rows: list) -> str:
    """SHA-256 over the canonical JSON of the measured rows (evidence pin)."""
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_rows(rows: list, summary_expected: dict) -> None:
    if not rows:
        raise ValueError("The evidence must contain at least one measured row")
    if len({row["commit_sha"] for row in rows}) != len(rows):
        raise ValueError("Replay rows must have distinct commit SHAs")
    if summary_expected.get("rows") != len(rows):
        raise ValueError(
            f"The stored summary expects {summary_expected.get('rows')!r} rows, "
            f"but the evidence has {len(rows)}"
        )
    for row in rows:
        if (
            not re.fullmatch("[0-9a-f]{40}", row["commit_sha"])
            or metrics(row["predicted"], row["actual"])
            != (row["recall_at_5"], row["precision_at_5"])
            or not math.isfinite(row["seconds"])
            or row["seconds"] < 0
        ):
            raise ValueError(f"Invalid measured row for {row['commit_sha']}")


def followup_body(evidence: dict, *, evidence_ref: str = EVIDENCE) -> str:
    """Validate the replay evidence and render the follow-up comment.

    The row count, the thresholds and which gates missed all come from the
    evidence's own summary, so this works for any replay measurement, not
    just one hard-coded 20-row recall-only failure.
    """
    rows = evidence["rows"]
    context = evidence.get("context") or {}
    if "issue" not in context or "model" not in context:
        raise ValueError("The evidence 'context' must name the replay 'issue' and 'model'")
    _validate_rows(rows, evidence["summary"])
    summary = summarize_rows(rows)
    if summary != evidence["summary"]:
        raise ValueError("The stored summary must match the summary recomputed from the rows")
    expected_digest = (evidence.get("verification") or {}).get("rows_sha256")
    if expected_digest is not None and expected_digest != rows_digest(rows):
        raise ValueError("The measured rows do not match the evidence verification rows_sha256")

    misses = summary["misses"]
    recall_verdict = (
        f"Recall missed the {summary['recall_at_5_target']:.2f} threshold"
        if "recall_at_5" in misses
        else f"Recall met the {summary['recall_at_5_target']:.2f} threshold"
    )
    median_verdict = (
        f"The median missed the {summary['median_seconds_limit']:.0f} s limit"
        if "median_seconds" in misses
        else f"The median passed the {summary['median_seconds_limit']:.0f} s limit"
    )
    if misses:
        decision = "Keep `NEXUS_LOCAL_LOCALIZE` off by default"
        if "recall_at_5" in misses:
            decision += f" and close #{CLOSE_ISSUE} on the recall result"
        decision += "."
    else:
        decision = "Enable `NEXUS_LOCAL_LOCALIZE` by default."
    ref_issue = re.search(r"issue-(\d+)", evidence_ref)
    tracking_issue = int(ref_issue.group(1)) if ref_issue else None
    marker = f"nexus-issue-{tracking_issue}-localization-replay" if tracking_issue else "localization-replay"
    tracked = f" (tracked in #{tracking_issue})" if tracking_issue else ""

    return (
        f"<!-- {marker} -->\n"
        f"The #{context['issue']} VM replay scored {len(rows)} commits with the {context['model']}.\n\n"
        f"- Mean recall@5: {summary['mean_recall_at_5']:.6f}\n"
        f"- Mean precision@5: {summary['mean_precision_at_5']:.6f}\n"
        f"- Median elapsed time: {summary['median_seconds']:.2f} s\n"
        f"- p90 elapsed time: {summary['p90_seconds']:.2f} s\n\n"
        f"{recall_verdict}. {median_verdict}. {decision}\n\n"
        f"Measured rows and summary: `{evidence_ref}`{tracked}."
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
    parser.add_argument("--evidence", default=EVIDENCE,
                        help="replay evidence JSON to validate (absolute path, or relative to the repo root)")
    args = parser.parse_args()
    evidence_path = Path(args.evidence)
    if not evidence_path.is_absolute():
        evidence_path = ROOT / evidence_path
    try:
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        body = followup_body(evidence, evidence_ref=args.evidence)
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
