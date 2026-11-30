#!/usr/bin/env python3
"""Preview or apply the reviewed GitHub follow-up for a localization replay.

The measured rows and summary live in a tracked evidence JSON file. Row count,
thresholds and missed gates are derived from that evidence, so any replay can
be validated without editing this script (#894).

GitHub actions are a different matter: they are only ever taken for an entry
in ``REVIEWED_REPLAYS``. That entry pins the evidence path, the row digest,
the thresholds, the replay context and the target issues, so the preview and
``--apply`` render exactly the same reviewed action plan, and a rerun after an
interruption looks for exactly the same comment text. Any other ``--evidence``
file is validation-only: the preview shows the rendered comment with an empty
action list and ``--apply`` refuses it.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.github_work_tracking import GitHubWorkTrackingError, GitHubWorkTrackingService
from scripts.localization_replay import (
    MEDIAN_SECONDS_LIMIT,
    RECALL_AT_5_TARGET,
    metrics,
    summarize_rows,
)

REPOSITORY = "tire0011/agent-lab"
EVIDENCE = "docs/evidence/issue-850-localization-replay.json"


@dataclass(frozen=True)
class ReviewedReplay:
    """A replay whose GitHub follow-up was reviewed in a pull request.

    Adding a future replay means adding one entry here (and its evidence
    file); the validation and rendering code stays unchanged.
    """

    tracking_issue: int
    replay_issue: int
    model: str
    rows_sha256: str
    comment_on: tuple[int, ...]
    # Closed only when the evidence misses the recall gate; a passing or
    # time-only-failing replay never closes it.
    close_on_recall_miss: int | None = None
    recall_at_5_target: float = RECALL_AT_5_TARGET
    median_seconds_limit: float = MEDIAN_SECONDS_LIMIT


REVIEWED_REPLAYS: dict[str, ReviewedReplay] = {
    EVIDENCE: ReviewedReplay(
        tracking_issue=850,
        replay_issue=721,
        model="7B localizer",
        rows_sha256="87c2db34a3ad38d29ab3b9ceb9683641889126334ad028200c6ecf46326342f4",
        comment_on=(696, 637),
        close_on_recall_miss=696,
    ),
}


def rows_digest(rows: list) -> str:
    """SHA-256 over the canonical JSON of the measured rows (evidence pin)."""
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _validate_rows(rows: Any, summary_expected: dict) -> None:
    if not isinstance(rows, list) or not rows:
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
            not isinstance(row["commit_sha"], str)
            or not re.fullmatch("[0-9a-f]{40}", row["commit_sha"])
            or metrics(row["predicted"], row["actual"])
            != (row["recall_at_5"], row["precision_at_5"])
            or _number(row["seconds"], "seconds") < 0
        ):
            raise ValueError(f"Invalid measured row for {row['commit_sha']}")


def _thresholds(summary: dict) -> tuple[float, float]:
    recall_target = _number(summary.get("recall_at_5_target"), "summary.recall_at_5_target")
    median_limit = _number(summary.get("median_seconds_limit"), "summary.median_seconds_limit")
    if not 0 < recall_target <= 1:
        raise ValueError("summary.recall_at_5_target must be in (0, 1]")
    if median_limit <= 0:
        raise ValueError("summary.median_seconds_limit must be positive")
    return recall_target, median_limit


def validate_evidence(evidence: dict, reviewed: ReviewedReplay | None = None) -> dict:
    """Check the evidence and return the summary recomputed from its rows.

    The checksum compares the committed row payload with the digest recorded
    next to it (and, for a reviewed replay, with the digest pinned in this
    script). It cannot show that the rows match the original VM database:
    that database is gone, so nothing here can establish such a match.
    """
    if not isinstance(evidence, dict):
        raise ValueError("The evidence must be a JSON object")
    context = evidence.get("context")
    if not isinstance(context, dict) or "issue" not in context or "model" not in context:
        raise ValueError("The evidence 'context' must name the replay 'issue' and 'model'")
    stored = evidence.get("summary")
    if not isinstance(stored, dict):
        raise ValueError("The evidence must contain a stored 'summary'")
    rows = evidence.get("rows")
    _validate_rows(rows, stored)
    recall_target, median_limit = _thresholds(stored)
    summary = summarize_rows(
        rows, recall_at_5_target=recall_target, median_seconds_limit=median_limit,
    )
    if summary != stored:
        raise ValueError("The stored summary must match the summary recomputed from the rows")

    verification = evidence.get("verification")
    if verification is not None and not isinstance(verification, dict):
        raise ValueError("The evidence 'verification' must be an object")
    verification = verification or {}
    digest = rows_digest(rows)
    if reviewed is not None:
        # A reviewed replay must carry its pin; removing or nulling it is an error.
        if verification.get("rows_sha256") != reviewed.rows_sha256:
            raise ValueError(
                "Reviewed evidence must record verification.rows_sha256 equal to the reviewed pin"
            )
        if digest != reviewed.rows_sha256:
            raise ValueError("The measured rows do not match the reviewed verification rows_sha256")
        if (context["issue"], context["model"]) != (reviewed.replay_issue, reviewed.model):
            raise ValueError("The evidence context differs from the reviewed replay")
        if (recall_target, median_limit) != (
            reviewed.recall_at_5_target, reviewed.median_seconds_limit,
        ):
            raise ValueError("The evidence thresholds differ from the reviewed replay")
    elif "rows_sha256" in verification and verification["rows_sha256"] != digest:
        raise ValueError("The measured rows do not match the evidence verification rows_sha256")
    return summary


def _render_body(evidence: dict, summary: dict, *, evidence_ref: str,
                 tracking_issue: int | None, close_issue: int | None) -> str:
    context = evidence["context"]
    rows = evidence["rows"]
    misses = summary["misses"]
    recall_verdict = (
        f"Recall missed the {summary['recall_at_5_target']:.2f} threshold"
        if "recall_at_5" in misses
        else f"Recall met the {summary['recall_at_5_target']:.2f} threshold"
    )
    median_verdict = (
        f"The median missed the {summary['median_seconds_limit']:g} s limit"
        if "median_seconds" in misses
        else f"The median passed the {summary['median_seconds_limit']:g} s limit"
    )
    if misses:
        decision = "Keep `NEXUS_LOCAL_LOCALIZE` off by default"
        if close_issue is not None:
            decision += f" and close #{close_issue} on the recall result"
        decision += "."
    else:
        decision = "Enable `NEXUS_LOCAL_LOCALIZE` by default."
    if tracking_issue is not None:
        marker = f"nexus-issue-{tracking_issue}-localization-replay"
        tracked = f" (tracked in #{tracking_issue})"
    else:
        marker, tracked = "localization-replay-validation-only", ""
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


def reviewed_key(evidence_path: str | Path) -> str | None:
    """Repository-relative key of *evidence_path* if it is a reviewed replay."""
    path = Path(evidence_path)
    if not path.is_absolute():
        path = ROOT / path
    try:
        key = path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return None
    return key if key in REVIEWED_REPLAYS else None


def build_plan(evidence: dict, evidence_path: str | Path = EVIDENCE) -> dict:
    """Validate the evidence and return the one plan both preview and apply use."""
    key = reviewed_key(evidence_path)
    reviewed = REVIEWED_REPLAYS.get(key) if key else None
    summary = validate_evidence(evidence, reviewed)
    if reviewed is None:
        body = _render_body(evidence, summary, evidence_ref=str(evidence_path),
                            tracking_issue=None, close_issue=None)
        return {
            "repository": REPOSITORY,
            "evidence": str(evidence_path),
            "validation_only": True,
            "note": "Not a reviewed replay: no GitHub action is taken for this evidence.",
            "body": body,
            "actions": [],
        }
    close_issue = (
        reviewed.close_on_recall_miss if "recall_at_5" in summary["misses"] else None
    )
    body = _render_body(evidence, summary, evidence_ref=key,
                        tracking_issue=reviewed.tracking_issue, close_issue=close_issue)
    actions: list[dict] = [{"comment_on": issue, "body": body} for issue in reviewed.comment_on]
    if close_issue is not None:
        actions.append({"close_issue": close_issue, "state_reason": "completed"})
    return {
        "repository": REPOSITORY,
        "evidence": key,
        "validation_only": False,
        "marker": f"nexus-issue-{reviewed.tracking_issue}-localization-replay",
        "body": body,
        "actions": actions,
    }


def followup_body(evidence: dict, *, evidence_ref: str = EVIDENCE) -> str:
    """Validate the evidence and render its follow-up comment."""
    return build_plan(evidence, evidence_ref)["body"]


def apply_plan(tracker: GitHubWorkTrackingService, plan: dict) -> None:
    """Execute a reviewed plan, reconciling each action before writing.

    Safe to rerun after an interruption at any point: an exact comment that is
    already visible is not posted again, a different comment with the same
    marker stops the run instead of adding a second one, and a closed issue is
    left alone. Comments are confirmed before any issue is closed.
    """
    if plan.get("validation_only") or not plan.get("actions"):
        raise ValueError("This evidence is validation-only; there is no reviewed GitHub action")
    if tracker.repository != plan["repository"]:
        raise ValueError(f"Unexpected repository for the follow-up: {tracker.repository!r}")
    marker = f"<!-- {plan['marker']} -->"
    for action in plan["actions"]:
        if "comment_on" in action:
            issue, body = action["comment_on"], action["body"]
            if tracker.issue_comment_contains(issue, body):
                continue
            if tracker.issue_comment_contains(issue, marker):
                raise GitHubWorkTrackingError(
                    f"#{issue} already has a different {plan['marker']} comment; "
                    "not posting a second one"
                )
            tracker.comment(issue, body)
            if not tracker.issue_comment_contains(issue, body):
                raise GitHubWorkTrackingError(f"Replay comment on #{issue} is not visible yet")
        else:
            issue = action["close_issue"]
            state = tracker.get_issue(issue)["state"]
            if state == "open":
                tracker.close_issue(issue, state_reason=action["state_reason"])
            elif state != "closed":
                raise GitHubWorkTrackingError(f"Unexpected state for #{issue}: {state!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true",
                        help="apply the reviewed comments and closure to GitHub")
    parser.add_argument("--evidence", default=EVIDENCE,
                        help="replay evidence JSON (absolute, or relative to the repo root); "
                             "only reviewed evidence has GitHub actions")
    args = parser.parse_args()
    evidence_path = Path(args.evidence)
    if not evidence_path.is_absolute():
        evidence_path = ROOT / evidence_path
    try:
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        plan = build_plan(evidence, args.evidence)
        if not args.apply:
            print(json.dumps(plan, indent=2))
            return
        if plan["validation_only"]:
            raise ValueError(
                f"{args.evidence} is not a reviewed replay; --apply only runs reviewed plans"
            )
        # Serialize runs of this checkout, including a retry after process death.
        with Path(__file__).open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with closing(GitHubWorkTrackingService(
                db_path=":memory:", repo_root=str(ROOT), repository=REPOSITORY,
            )) as tracker:
                tracker.require_lifecycle_ready()
                apply_plan(tracker, plan)
        print("GitHub follow-up complete.")
    except (GitHubWorkTrackingError, OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Localization follow-up failed: {exc}\n")


if __name__ == "__main__":
    main()
