"""Exercise the reviewed follow-up: evidence validation, rendering, simulated GitHub state."""

import copy
import json
import subprocess
import sys

import pytest

from modules.github_work_tracking import GitHubWorkTrackingError, GitHubWorkTrackingService
from scripts.localization_replay import metrics, summarize_rows
from scripts.localization_replay_followup import (
    EVIDENCE,
    REPOSITORY,
    ROOT,
    apply_followup,
    followup_body,
    rows_digest,
)


@pytest.fixture
def evidence():
    return json.loads((ROOT / EVIDENCE).read_text(encoding="utf-8"))


def test_preview_contains_measured_results_and_ordered_actions(evidence):
    body = followup_body(evidence)
    assert len(evidence["rows"]) == evidence["summary"]["rows"] == 20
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


@pytest.mark.parametrize("damage", [
    "short", "duplicate", "incorrect_score", "wrong_summary", "nan",
    "wrong_row_count", "empty_rows", "missing_context", "digest_mismatch",
])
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
    elif damage == "nan":
        rows[0]["seconds"] = float("nan")
    elif damage == "wrong_row_count":
        evidence["summary"]["rows"] = len(rows) + 1
    elif damage == "empty_rows":
        evidence["rows"] = []
    elif damage == "missing_context":
        del evidence["context"]
    else:  # digest_mismatch: internally consistent, but not the pinned payload
        rows[0]["created_at"] = "tampered"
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


def _row(seq: int, predicted: list[str], actual: list[str], seconds: float) -> dict:
    recall, precision = metrics(predicted, actual)
    return {
        "id": seq,
        "created_at": "2026-12-01T00:00:00+00:00",
        "commit_sha": f"{seq:040x}",
        "issue_number": None,
        "predicted": predicted,
        "actual": actual,
        "recall_at_5": recall,
        "precision_at_5": precision,
        "seconds": seconds,
    }


def _replay_evidence(rows: list[dict], *, issue: int, model: str, pin: bool = False) -> dict:
    evidence = {
        "context": {"issue": issue, "model": model},
        "rows": rows,
        "summary": summarize_rows(rows),
    }
    if pin:
        evidence["verification"] = {"rows_sha256": rows_digest(rows)}
    return evidence


def test_body_expectations_come_from_the_evidence_not_from_literals():
    # A 3-row replay that only misses the time gate: no hard-coded 20 rows and
    # no hard-coded recall-only miss.
    rows = [
        _row(1, ["a.py"], ["a.py"], 70.0),
        _row(2, ["b.py"], ["b.py"], 80.0),
        _row(3, ["c.py"], ["c.py"], 90.0),
    ]
    evidence = _replay_evidence(rows, issue=999, model="9B localizer")
    body = followup_body(evidence, evidence_ref="docs/evidence/issue-999-localization-replay.json")
    assert body.startswith("<!-- nexus-issue-999-localization-replay -->")
    assert "The #999 VM replay scored 3 commits with the 9B localizer." in body
    assert "Recall met the 0.60 threshold." in body
    assert "The median missed the 60 s limit." in body
    assert "Keep `NEXUS_LOCAL_LOCALIZE` off by default." in body
    assert "close #696" not in body
    assert body.endswith("`docs/evidence/issue-999-localization-replay.json` (tracked in #999).")

    # A passing replay enables the flag instead of keeping it off.
    passing = _replay_evidence([
        _row(1, ["a.py"], ["a.py"], 10.0),
        _row(2, ["b.py", "x.py"], ["b.py", "y.py"], 20.0),
    ], issue=1000, model="9B localizer")
    body = followup_body(passing)
    assert "The #1000 VM replay scored 2 commits with the 9B localizer." in body
    assert "Recall met the 0.60 threshold." in body
    assert "The median passed the 60 s limit." in body
    assert "Enable `NEXUS_LOCAL_LOCALIZE` by default." in body
    assert "close #696" not in body

    # A double miss names both gates and keeps the recall-driven close.
    double = _replay_evidence([
        _row(1, ["x.py"], ["a.py"], 70.0),
        _row(2, ["y.py"], ["b.py"], 80.0),
    ], issue=1001, model="9B localizer")
    body = followup_body(double)
    assert "Recall missed the 0.60 threshold." in body
    assert "The median missed the 60 s limit." in body
    assert "and close #696 on the recall result." in body

    # A pinned synthetic replay validates, and the pin rejects any row edit.
    pinned = _replay_evidence([_row(1, ["a.py"], ["a.py"], 5.0)], issue=1002, model="m", pin=True)
    followup_body(pinned)
    pinned["rows"][0]["created_at"] = "tampered"
    with pytest.raises(ValueError, match="rows_sha256"):
        followup_body(pinned)


def test_committed_evidence_carries_durable_verification_provenance(evidence):
    assert evidence["context"]["issue"] == 721
    assert evidence["context"]["model"] == "7B localizer"
    verification = evidence["verification"]
    assert verification["original_database_available"] is False
    assert "/tmp" in verification["original_database_note"]
    assert "never committed" in verification["original_database_note"]
    assert "experiment 5df5ea8cbdbe4bba9fea07cc4daace2a" in evidence["source"]
    assert verification["rows_sha256"] == rows_digest(evidence["rows"])
    assert "summarize_rows" in verification["method"]
    # The pin detects edits the consistency checks alone would miss.
    tampered = copy.deepcopy(evidence)
    tampered["rows"][0]["created_at"] = "tampered"
    with pytest.raises(ValueError, match="rows_sha256"):
        followup_body(tampered)


def test_preview_cli_accepts_an_alternative_evidence_file(tmp_path):
    rows = [
        _row(1, ["a.py"], ["a.py"], 70.0),
        _row(2, ["b.py"], ["b.py"], 80.0),
        _row(3, ["c.py"], ["c.py"], 90.0),
    ]
    path = tmp_path / "issue-999-localization-replay.json"
    path.write_text(
        json.dumps(_replay_evidence(rows, issue=999, model="9B localizer")), encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/localization_replay_followup.py"),
         "--evidence", str(path)],
        check=True, capture_output=True, text=True,
    )
    preview = json.loads(result.stdout)
    assert preview["repository"] == REPOSITORY
    body = preview["actions"][0]["body"]
    assert body.startswith("<!-- nexus-issue-999-localization-replay -->")
    assert "The #999 VM replay scored 3 commits with the 9B localizer." in body
    assert "The median missed the 60 s limit." in body
    assert f"`{path}` (tracked in #999)." in body
    assert [action["comment_on"] for action in preview["actions"][:2]] == [696, 637]
    assert preview["actions"][2] == {"close_issue": 696, "state_reason": "completed"}
