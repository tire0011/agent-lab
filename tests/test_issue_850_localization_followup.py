"""Reviewed localization follow-up (#850, #894): evidence validation, action plan, GitHub retries."""

import json
import os
import subprocess
import sys

import pytest

from modules.github_work_tracking import GitHubWorkTrackingError, GitHubWorkTrackingService
from scripts.localization_replay import (
    MEDIAN_SECONDS_LIMIT,
    RECALL_AT_5_TARGET,
    metrics,
    summarize_rows,
)
from scripts.localization_replay_followup import (
    EVIDENCE,
    REPOSITORY,
    REVIEWED_REPLAYS,
    ROOT,
    ReviewedReplay,
    apply_plan,
    build_plan,
    followup_body,
    rows_digest,
    validate_evidence,
)

SCRIPT = str(ROOT / "scripts/localization_replay_followup.py")

# The comment text merged with #850. A rerun must recognise a comment that
# was already posted with it, so the rendering must not drift.
ORIGINAL_850_BODY = (
    "<!-- nexus-issue-850-localization-replay -->\n"
    "The #721 VM replay scored 20 commits with the 7B localizer.\n\n"
    "- Mean recall@5: 0.033333\n"
    "- Mean precision@5: 0.050000\n"
    "- Median elapsed time: 53.60 s\n"
    "- p90 elapsed time: 71.32 s\n\n"
    "Recall missed the 0.60 threshold. The median passed the 60 s limit. "
    "Keep `NEXUS_LOCAL_LOCALIZE` off by default and close #696 on the recall result.\n\n"
    "Measured rows and summary: `docs/evidence/issue-850-localization-replay.json` (tracked in #850)."
)


@pytest.fixture
def evidence():
    return json.loads((ROOT / EVIDENCE).read_text(encoding="utf-8"))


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


def _replay_evidence(rows, *, issue=999, model="9B localizer", pin=False, **thresholds) -> dict:
    evidence = {
        "context": {"issue": issue, "model": model},
        "rows": rows,
        "summary": summarize_rows(rows, **thresholds),
    }
    if pin:
        evidence["verification"] = {"rows_sha256": rows_digest(rows)}
    return evidence


PASSING = [_row(1, ["a.py"], ["a.py"], 10.0), _row(2, ["b.py", "x.py"], ["b.py", "y.py"], 20.0)]
TIME_ONLY = [_row(1, ["a.py"], ["a.py"], 70.0), _row(2, ["b.py"], ["b.py"], 80.0),
             _row(3, ["c.py"], ["c.py"], 90.0)]
RECALL_MISS = [_row(1, ["x.py"], ["a.py"], 10.0), _row(2, ["y.py"], ["b.py"], 20.0)]


class FakeGitHub:
    """In-memory GitHub issues API with optional one-shot failure injection."""

    def __init__(self, *, comments=None, state="open", fail=None, after_write=False,
                 failure=GitHubWorkTrackingError):
        self.comments = comments or {696: [], 637: []}
        self.state = state
        self.fail = fail
        self.after_write = after_write
        self.failure = failure
        self.writes = []

    def __call__(self, method, path, payload):
        issue = int(path.split("/")[5])
        if method == "GET":
            return list(self.comments[issue]) if "/comments?" in path else {"state": self.state}
        fail_now = (method, issue) == self.fail
        if fail_now:
            self.fail = None
            if not self.after_write:
                raise self.failure("before GitHub accepted the write")
        self.writes.append((method, issue))
        if method == "POST":
            self.comments[issue].append(payload)
        else:
            assert payload == {"state": "closed", "state_reason": "completed"}
            self.state = "closed"
        if fail_now:
            raise self.failure("after GitHub accepted the write")
        return {}

    def run(self, plan):
        tracker = GitHubWorkTrackingService(
            db_path=":memory:", repo_root=str(ROOT), repository=REPOSITORY, transport=self,
        )
        try:
            apply_plan(tracker, plan)
        finally:
            tracker.close()


def _cli(*args, without_token=False):
    # Keep the real environment (user site-packages such as httpx live under
    # HOME); only blank the GitHub credentials so no request can be made.
    env = dict(os.environ)
    if without_token:
        env.update(GITHUB_TOKEN="", GH_TOKEN="")
    return subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True, env=env)


# --- Reviewed #850 plan: preview and apply are the same plan --------------------------------


def test_reviewed_plan_keeps_the_merged_850_comment_and_preview_prints_it(evidence):
    plan = build_plan(evidence)
    assert plan["body"] == followup_body(evidence) == ORIGINAL_850_BODY
    assert plan["validation_only"] is False
    assert plan["actions"] == [
        {"comment_on": 696, "body": ORIGINAL_850_BODY},
        {"comment_on": 637, "body": ORIGINAL_850_BODY},
        {"close_issue": 696, "state_reason": "completed"},
    ]
    result = _cli()
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == plan
    # Other spellings of the same tracked path resolve to the same reviewed plan.
    assert build_plan(evidence, "./docs/evidence/../evidence/issue-850-localization-replay.json") == plan
    assert build_plan(evidence, ROOT / EVIDENCE) == plan


def test_apply_performs_exactly_the_previewed_actions(evidence):
    preview = json.loads(_cli().stdout)
    github = FakeGitHub()
    github.run(preview)
    expected = []
    for action in preview["actions"]:
        if "comment_on" in action:
            expected.append(("POST", action["comment_on"]))
        else:
            expected.append(("PATCH", action["close_issue"]))
    assert github.writes == expected == [("POST", 696), ("POST", 637), ("PATCH", 696)]
    assert github.comments == {696: [{"body": ORIGINAL_850_BODY}], 637: [{"body": ORIGINAL_850_BODY}]}
    assert github.state == "closed"


# --- Blocker 1: alternate evidence is validation-only ---------------------------------------


@pytest.mark.parametrize("rows", [PASSING, TIME_ONLY, RECALL_MISS], ids=["pass", "time_only", "recall_miss"])
def test_alternate_evidence_never_produces_github_actions(rows, tmp_path):
    evidence = _replay_evidence(rows)
    path = tmp_path / "issue-999-localization-replay.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    plan = build_plan(evidence, path)
    assert plan["validation_only"] is True
    assert plan["actions"] == []
    assert "close #" not in plan["body"]
    assert "nexus-issue-" not in plan["body"]

    github = FakeGitHub()
    with pytest.raises(ValueError, match="validation-only"):
        github.run(plan)
    assert github.writes == []

    preview = _cli("--evidence", str(path))
    assert preview.returncode == 0, preview.stderr
    assert json.loads(preview.stdout) == plan
    # --apply refuses before any tracker is built, so no token is even needed.
    applied = _cli("--evidence", str(path), "--apply", without_token=True)
    assert applied.returncode == 1
    assert "not a reviewed replay" in applied.stderr


def test_a_copy_of_the_reviewed_evidence_elsewhere_is_validation_only(evidence, tmp_path):
    path = tmp_path / "issue-850-localization-replay.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    plan = build_plan(evidence, path)
    assert plan["validation_only"] is True and plan["actions"] == []


@pytest.mark.parametrize("rows,closes", [(PASSING, False), (TIME_ONLY, False), (RECALL_MISS, True)],
                         ids=["pass", "time_only", "recall_miss"])
def test_reviewed_replay_only_closes_on_a_recall_miss(monkeypatch, rows, closes):
    key = "docs/evidence/issue-999-localization-replay.json"
    monkeypatch.setitem(REVIEWED_REPLAYS, key, ReviewedReplay(
        tracking_issue=999, replay_issue=998, model="9B localizer",
        rows_sha256=rows_digest(rows), comment_on=(637,), close_on_recall_miss=696,
    ))
    plan = build_plan(_replay_evidence(rows, issue=998, pin=True), key)
    assert plan["validation_only"] is False
    assert [a.get("comment_on") for a in plan["actions"] if "comment_on" in a] == [637]
    has_close = {"close_issue": 696, "state_reason": "completed"} in plan["actions"]
    assert has_close is closes
    assert ("close #696 on the recall result" in plan["body"]) is closes
    github = FakeGitHub()
    github.run(plan)
    assert github.state == ("closed" if closes else "open")


# --- Blocker 2: evidence thresholds drive the summary ---------------------------------------


def test_summarize_rows_keeps_the_721_defaults():
    rows = [_row(1, ["a.py"], ["a.py", "b.py"], 59.0)]
    summary = summarize_rows(rows)
    assert summary["recall_at_5_target"] == RECALL_AT_5_TARGET == 0.6
    assert summary["median_seconds_limit"] == MEDIAN_SECONDS_LIMIT == 60.0
    assert summary["misses"] == ["recall_at_5"]


def test_replay_with_different_thresholds_validates_against_its_own_gates():
    # Mean recall 0.5, median 75 s: misses both #721 gates, passes 0.4 / 90 s.
    rows = [_row(1, ["a.py"], ["a.py", "b.py"], 70.0), _row(2, ["c.py"], ["c.py", "d.py"], 80.0)]
    evidence = _replay_evidence(rows, recall_at_5_target=0.4, median_seconds_limit=90.0)
    assert evidence["summary"]["misses"] == []
    summary = validate_evidence(evidence)
    assert summary["recall_at_5_target"] == 0.4
    assert summary["median_seconds_limit"] == 90.0
    body = followup_body(evidence, evidence_ref="other.json")
    assert "Recall met the 0.40 threshold." in body
    assert "The median passed the 90 s limit." in body
    assert "Enable `NEXUS_LOCAL_LOCALIZE` by default." in body
    # Same rows under the #721 defaults miss both gates.
    defaults = _replay_evidence(rows)
    assert validate_evidence(defaults)["misses"] == ["recall_at_5", "median_seconds"]
    # A stored verdict that disagrees with its own thresholds is rejected.
    evidence["summary"]["misses"] = ["recall_at_5"]
    with pytest.raises(ValueError, match="recomputed"):
        validate_evidence(evidence)


@pytest.mark.parametrize("target,limit", [(0, 60.0), (1.5, 60.0), (0.6, 0), (0.6, -1.0),
                                          (float("nan"), 60.0), (True, 60.0), ("0.6", 60.0), (None, 60.0)])
def test_invalid_thresholds_are_rejected(target, limit):
    evidence = _replay_evidence(PASSING)
    evidence["summary"]["recall_at_5_target"] = target
    evidence["summary"]["median_seconds_limit"] = limit
    with pytest.raises(ValueError):
        validate_evidence(evidence)


# --- Blocker 3: the #850 checksum is mandatory ----------------------------------------------


@pytest.mark.parametrize("damage", [
    "verification_removed", "verification_null", "digest_removed", "digest_null", "digest_wrong",
    "rows_edited", "rows_and_digest_repinned", "context_changed", "thresholds_changed",
])
def test_tracked_850_evidence_requires_its_pinned_checksum(evidence, damage):
    if damage == "verification_removed":
        del evidence["verification"]
    elif damage == "verification_null":
        evidence["verification"] = None
    elif damage == "digest_removed":
        del evidence["verification"]["rows_sha256"]
    elif damage == "digest_null":
        evidence["verification"]["rows_sha256"] = None
    elif damage == "digest_wrong":
        evidence["verification"]["rows_sha256"] = "0" * 64
    elif damage == "rows_edited":  # internally consistent, but not the pinned payload
        evidence["rows"][0]["created_at"] = "tampered"
    elif damage == "rows_and_digest_repinned":  # file edited consistently, code pin still differs
        evidence["rows"][0]["created_at"] = "tampered"
        evidence["verification"]["rows_sha256"] = rows_digest(evidence["rows"])
    elif damage == "context_changed":
        evidence["context"]["model"] = "other model"
    else:  # consistent summary under looser gates would turn the reviewed verdict around
        evidence["summary"] = summarize_rows(evidence["rows"], recall_at_5_target=0.01)
    with pytest.raises(ValueError):
        build_plan(evidence)
    with pytest.raises(ValueError):
        followup_body(evidence)


@pytest.mark.parametrize("damage", [
    "short", "duplicate", "incorrect_score", "wrong_summary", "nan", "negative",
    "wrong_row_count", "empty_rows", "missing_context", "missing_summary",
])
def test_refuses_inconsistent_evidence(evidence, damage):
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
    elif damage == "negative":
        rows[0]["seconds"] = -1.0
    elif damage == "wrong_row_count":
        evidence["summary"]["rows"] = len(rows) + 1
    elif damage == "empty_rows":
        evidence["rows"] = []
    elif damage == "missing_context":
        del evidence["context"]
    else:
        del evidence["summary"]
    with pytest.raises(ValueError):
        validate_evidence(evidence, REVIEWED_REPLAYS[EVIDENCE])
    with pytest.raises(ValueError):
        build_plan(evidence, "elsewhere.json")


def test_unreviewed_evidence_checks_an_optional_digest():
    pinned = _replay_evidence([_row(1, ["a.py"], ["a.py"], 5.0)], pin=True)
    validate_evidence(pinned)
    pinned["rows"][0]["created_at"] = "tampered"
    with pytest.raises(ValueError, match="rows_sha256"):
        validate_evidence(pinned)
    pinned["verification"]["rows_sha256"] = None
    with pytest.raises(ValueError, match="rows_sha256"):
        validate_evidence(pinned)


def test_committed_evidence_carries_durable_provenance(evidence):
    assert evidence["context"]["issue"] == 721
    assert evidence["context"]["model"] == "7B localizer"
    assert "experiment 5df5ea8cbdbe4bba9fea07cc4daace2a" in evidence["source"]
    verification = evidence["verification"]
    assert verification["original_database_available"] is False
    assert "/tmp" in verification["original_database_note"]
    assert "never committed" in verification["original_database_note"]
    assert "can establish that the rows match the original VM database" in verification["method"]
    assert "original" in verification["cannot_verify"]
    assert verification["rows_sha256"] == rows_digest(evidence["rows"])
    assert verification["rows_sha256"] == REVIEWED_REPLAYS[EVIDENCE].rows_sha256
    doc = (ROOT / "docs/evidence/issue-850-localization-replay.md").read_text(encoding="utf-8")
    assert "What it cannot show" in doc and "validation-only" in doc


# --- Interruption, crash, partial failure, rerun --------------------------------------------


@pytest.mark.parametrize("failure", [KeyboardInterrupt, SystemExit, GitHubWorkTrackingError])
@pytest.mark.parametrize("action", [("POST", 696), ("POST", 637), ("PATCH", 696)])
@pytest.mark.parametrize("after_write", [False, True])
def test_retry_after_interruption_at_each_write(evidence, failure, action, after_write):
    plan = build_plan(evidence)
    github = FakeGitHub(fail=action, after_write=after_write, failure=failure)
    # The existing close helper reconciles an ambiguous successful PATCH in place.
    if action == ("PATCH", 696) and after_write and failure is GitHubWorkTrackingError:
        github.run(plan)
    else:
        with pytest.raises(failure):
            github.run(plan)
        assert (github.state == "closed") == (action == ("PATCH", 696) and after_write)
        if action != ("PATCH", 696):
            assert github.state == "open"  # never closed before both comments exist
    github.run(plan)
    github.run(plan)
    assert github.state == "closed"
    assert github.comments == {696: [{"body": ORIGINAL_850_BODY}], 637: [{"body": ORIGINAL_850_BODY}]}
    assert github.writes == [("POST", 696), ("POST", 637), ("PATCH", 696)]


def test_rerun_after_success_writes_nothing(evidence):
    plan = build_plan(evidence)
    github = FakeGitHub()
    github.run(plan)
    github.writes.clear()
    github.run(plan)
    assert github.writes == []


def test_already_closed_issue_is_not_patched(evidence):
    plan = build_plan(evidence)
    github = FakeGitHub(state="closed")
    github.run(plan)
    assert github.writes == [("POST", 696), ("POST", 637)]


def test_a_different_marked_comment_stops_without_a_duplicate(evidence):
    plan = build_plan(evidence)
    stale = {"body": "<!-- nexus-issue-850-localization-replay -->\nolder text"}
    github = FakeGitHub(comments={696: [], 637: [stale]})
    with pytest.raises(GitHubWorkTrackingError, match="different"):
        github.run(plan)
    # #696 got its comment, #637 kept only the old one, and nothing was closed.
    assert github.writes == [("POST", 696)]
    assert github.comments[637] == [stale]
    assert github.state == "open"


def test_unexpected_issue_state_stops(evidence):
    github = FakeGitHub(state="locked")
    with pytest.raises(GitHubWorkTrackingError, match="Unexpected state"):
        github.run(build_plan(evidence))
    assert github.writes == [("POST", 696), ("POST", 637)]


def test_wrong_repository_is_refused_before_any_request(evidence):
    calls = []
    tracker = GitHubWorkTrackingService(
        db_path=":memory:", repo_root=str(ROOT), repository="someone/else",
        transport=lambda *a: calls.append(a),
    )
    try:
        with pytest.raises(ValueError, match="repository"):
            apply_plan(tracker, build_plan(evidence))
    finally:
        tracker.close()
    assert calls == []


def test_stops_until_posted_comment_is_visible(evidence):
    plan = build_plan(evidence)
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
            apply_plan(tracker, plan)
        assert comments == [{"body": ORIGINAL_850_BODY}]
    finally:
        tracker.close()


def test_apply_without_credentials_fails_before_any_write():
    result = _cli("--apply", without_token=True)
    assert result.returncode == 1
    assert "Localization follow-up failed" in result.stderr
    assert "GITHUB_TOKEN" in result.stderr

