"""Exercise the reviewed follow-up against simulated GitHub state."""

import json
import subprocess
import sys

import pytest

from modules.github_work_tracking import GitHubWorkTrackingError, GitHubWorkTrackingService
from scripts.localization_replay_followup import EVIDENCE, REPOSITORY, ROOT, apply_followup, followup_body


@pytest.fixture
def evidence():
    return json.loads((ROOT / EVIDENCE).read_text(encoding="utf-8"))


def test_preview_contains_measured_results_and_ordered_actions(evidence):
    body = followup_body(evidence)
    assert len(evidence["rows"]) == 20
    assert "Mean recall@5: 0.033333" in body
    assert "Mean precision@5: 0.050000" in body
    assert "Median elapsed time: 53.60 s" in body
    assert "p90 elapsed time: 71.32 s" in body
    assert "Keep `NEXUS_LOCAL_LOCALIZE` off" in body
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/localization_replay_followup.py")],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(result.stdout) == {
        "repository": REPOSITORY,
        "actions": [
            {"comment_on": 696, "body": body},
            {"comment_on": 637, "body": body},
            {"close_issue": 696, "state_reason": "completed"},
        ],
    }


@pytest.mark.parametrize("damage", ["short", "duplicate", "incorrect_score", "wrong_summary", "nan"])
def test_refuses_invalid_evidence(evidence, damage):
    rows = evidence["rows"]
    if damage == "short":
        rows.pop()
    elif damage == "duplicate":
        rows[1] = rows[0]
    elif damage == "incorrect_score":
        rows[0]["recall_at_5"] = 1.0
    elif damage == "wrong_summary":
        evidence["summary"]["median_seconds"] = 0.0
    else:
        rows[0]["seconds"] = float("nan")
    with pytest.raises(ValueError):
        followup_body(evidence)


@pytest.mark.parametrize("failure", [KeyboardInterrupt, SystemExit, GitHubWorkTrackingError])
@pytest.mark.parametrize("action", [("POST", 696), ("POST", 637), ("PATCH", 696)])
@pytest.mark.parametrize("after_write", [False, True])
def test_retry_after_interruption_at_each_write(evidence, failure, action, after_write):
    body = followup_body(evidence)
    comments = {696: [], 637: []}
    writes = []
    state = "open"
    pending_failure = action

    def transport(method, path, payload):
        nonlocal state, pending_failure
        issue = int(path.split("/")[5])
        if method == "GET":
            return comments[issue] if "/comments?" in path else {"state": state}

        fail_this_write = (method, issue) == pending_failure
        if fail_this_write:
            pending_failure = None
            if not after_write:
                raise failure("before GitHub accepted the write")

        writes.append((method, issue))
        if method == "POST":
            comments[issue].append(payload)
        else:
            assert comments == {696: [{"body": body}], 637: [{"body": body}]}
            assert payload == {"state": "closed", "state_reason": "completed"}
            state = "closed"
        if fail_this_write:
            raise failure("after GitHub accepted the write")

    def run():
        tracker = GitHubWorkTrackingService(
            db_path=":memory:", repo_root=str(ROOT), repository=REPOSITORY, transport=transport,
        )
        try:
            apply_followup(tracker, body)
        finally:
            tracker.close()

    # The existing close helper reconciles an ambiguous successful PATCH in place.
    if action == ("PATCH", 696) and after_write and failure is GitHubWorkTrackingError:
        run()
    else:
        with pytest.raises(failure):
            run()
        assert (state == "closed") == (action == ("PATCH", 696) and after_write)
    run()
    run()
    assert state == "closed"
    assert comments == {696: [{"body": body}], 637: [{"body": body}]}
    assert writes == [("POST", 696), ("POST", 637), ("PATCH", 696)]


def test_stops_until_posted_comment_is_visible(evidence):
    body = followup_body(evidence)
    comments = []

    def transport(method, path, payload):
        if method == "GET" and "/issues/696/comments?" in path:
            return []
        if method == "POST" and path.endswith("/issues/696/comments"):
            comments.append(payload)
            return {}
        pytest.fail(f"Unexpected request while reconciling the first comment: {method} {path}")

    tracker = GitHubWorkTrackingService(
        db_path=":memory:", repo_root=str(ROOT), repository=REPOSITORY, transport=transport,
    )
    try:
        with pytest.raises(GitHubWorkTrackingError, match="not visible yet"):
            apply_followup(tracker, body)
        assert comments == [{"body": body}]
    finally:
        tracker.close()
