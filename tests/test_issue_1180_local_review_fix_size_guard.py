"""#1180: the local review fix guards the paid follow-up review by diff size.

``try_local_review_fix`` used to dispatch ``adoption.reviewer.review()`` on the
repaired candidate tree without any size check, so a repair patch that grew the
diff over the review-size threshold still spent a paid review. The candidate is
now measured with the #1178 pre-review rule before anything is published: over
the threshold - or unmeasurable while the guard is on - no push and no paid
review, and the stop is recorded with the ``diff_too_large:`` /
``diff_size_unmeasured:`` reason so the initiative treats it like the pipeline
guard's stop (a too-large stop marks the issue for a split, an unmeasured stop
is an ordinary failed attempt).
"""

from __future__ import annotations

import sqlite3
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from modules import local_review_fix
from modules import review_size_stats as rss
from tests.test_issue_748_local_review_fix import OTHER, PATCH, event, git, retry  # noqa: F401
from tests.test_nexus_initiative import InitiativeFixture


def _big_patch(extra_lines: int) -> str:
    """A repair patch that fixes both findings and grows values.py.

    The repaired candidate diff against the original base is
    ``4 + extra_lines`` changed lines (the blocked branch itself only
    changed 4), so a small threshold proves the guard measures the
    repaired candidate, not the already-reviewed branch diff.
    """
    added = "".join(f"+EXTRA_{i} = {i}\n" for i in range(extra_lines))
    return (
        "--- a/values.py\n"
        "+++ b/values.py\n"
        f"@@ -1 +1,{extra_lines + 1} @@\n"
        "-VALUE = 1\n"
        "+VALUE = 2\n"
        f"{added}"
        + OTHER
    )


@pytest.fixture(autouse=True)
def _env_isolation(monkeypatch):
    monkeypatch.delenv(rss.PRE_REVIEW_MAX_DIFF_LINES_ENV, raising=False)
    monkeypatch.delenv(rss.SPLIT_DIFF_LINES_ENV, raising=False)


# ---------------------------------------------------------------------------
# try_local_review_fix: the guard before the paid follow-up review
# ---------------------------------------------------------------------------


def test_repair_over_the_threshold_never_reaches_the_paid_review(retry, monkeypatch):
    monkeypatch.setenv(rss.PRE_REVIEW_MAX_DIFF_LINES_ENV, "10")
    retry.llama.answers = [_big_patch(20)]  # 24 changed lines > 10

    assert retry.initiative._dispatch(retry.candidate)  # handled: no paid fallback

    retry.controller.handle_issue.assert_not_called()
    retry.paid_review.assert_not_called()
    retry.other_reviewer.assert_not_called()
    retry.tracking.publish_final_tree.assert_not_called()
    retry.tracking.merge_and_complete.assert_not_called()
    # Nothing was pushed: the branch keeps the reviewed head.
    assert git(retry.root, "rev-parse", "issue-748") == retry.head
    # The stop is recorded with the #1178 reason on the failed adoption.
    retry.adoption._set_status.assert_called_once()
    args, kwargs = retry.adoption._set_status.call_args
    assert args == ("blocked", "failed")
    assert kwargs["reason"] == "diff_too_large: 24 lines > 10; split the issue"
    retry.adoption._report_issue_progress.assert_called_once()
    assert event(retry)["outcome"] == "size_stop"
    assert not event(retry)["review_requested"]
    assert not event(retry)["reviewer_accepted"]


def test_default_threshold_is_300_lines(retry):
    # No env override: the guard shares the split threshold (300).
    retry.llama.answers = [_big_patch(310)]  # 314 changed lines > 300

    assert retry.initiative._dispatch(retry.candidate)

    retry.paid_review.assert_not_called()
    retry.tracking.publish_final_tree.assert_not_called()
    _args, kwargs = retry.adoption._set_status.call_args
    assert kwargs["reason"] == "diff_too_large: 314 lines > 300; split the issue"
    assert event(retry)["outcome"] == "size_stop"


def test_repair_within_the_threshold_keeps_the_current_flow(retry, monkeypatch):
    monkeypatch.setenv(rss.PRE_REVIEW_MAX_DIFF_LINES_ENV, "10")
    retry.llama.answers = [PATCH.format(value=2) + OTHER]  # 4 changed lines <= 10

    assert retry.initiative._dispatch(retry.candidate)

    retry.paid_review.assert_called_once()
    retry.controller.handle_issue.assert_not_called()
    assert event(retry)["outcome"] == "merged"
    assert event(retry)["review_requested"]
    # The guard ran on the repaired candidate and passed it (4 lines).
    ok = [c for c in retry.elog.info.call_args_list if c.args[1] == "pre_review_size_ok"]
    assert ok, retry.elog.info.call_args_list
    assert ok[0].kwargs["diff_lines"] == 4
    assert ok[0].kwargs["threshold"] == 10


def test_guard_disabled_keeps_the_old_behavior(retry, monkeypatch):
    monkeypatch.setenv(rss.PRE_REVIEW_MAX_DIFF_LINES_ENV, "0")
    retry.llama.answers = [_big_patch(20)]

    assert retry.initiative._dispatch(retry.candidate)

    retry.paid_review.assert_called_once()
    assert event(retry)["outcome"] == "merged"
    off = [c for c in retry.elog.info.call_args_list if c.args[1] == "pre_review_size_ok"]
    assert off and off[0].kwargs["threshold"] == 0


def test_unmeasurable_candidate_fails_closed(retry, monkeypatch):
    real_check = rss.pre_review_check
    calls = {"n": 0}

    def broken_measure(worktree_path, base_sha):
        calls["n"] += 1
        raise subprocess.CalledProcessError(128, ["git"], stderr="fatal: bad object")

    def check_with_broken_measure(*args, **kwargs):
        kwargs["measure"] = broken_measure
        return real_check(*args, **kwargs)

    monkeypatch.setattr(rss, "pre_review_check", check_with_broken_measure)
    retry.llama.answers = [PATCH.format(value=2) + OTHER]

    assert retry.initiative._dispatch(retry.candidate)  # handled: no paid fallback

    assert calls["n"] == rss.PRE_REVIEW_MEASURE_ATTEMPTS
    retry.paid_review.assert_not_called()
    retry.tracking.publish_final_tree.assert_not_called()
    retry.controller.handle_issue.assert_not_called()
    _args, kwargs = retry.adoption._set_status.call_args
    assert kwargs["reason"].startswith(rss.PRE_REVIEW_UNMEASURED_PREFIX)
    assert rss.PRE_REVIEW_MAX_DIFF_LINES_ENV in kwargs["reason"]
    assert event(retry)["outcome"] == "size_stop"
    assert not event(retry)["review_requested"]


# ---------------------------------------------------------------------------
# _pre_review_size_check: unit level
# ---------------------------------------------------------------------------


def _candidate_repo(tmp_path):
    """A repo whose HEAD diff is small but whose candidate tree is large."""
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "t@example.com")
    git(root, "config", "user.name", "T")
    (root / "a.py").write_text("A = 0\n")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "base")
    base = git(root, "rev-parse", "HEAD")
    (root / "a.py").write_text("A = 1\n")
    git(root, "commit", "-q", "-am", "head")
    head = git(root, "rev-parse", "HEAD")
    (root / "a.py").write_text("A = 2\n" + "".join(f"B{i} = {i}\n" for i in range(50)))
    git(root, "add", ".")
    candidate = git(root, "write-tree")
    git(root, "reset", "--hard", "-q", head)
    return root, base, head, candidate


def test_the_counted_diff_is_the_repaired_candidate(tmp_path, monkeypatch):
    monkeypatch.setenv(rss.PRE_REVIEW_MAX_DIFF_LINES_ENV, "100")
    root, base, _head, candidate = _candidate_repo(tmp_path)

    check = local_review_fix._pre_review_size_check(root, base, candidate, "exp-1", None)

    assert check.allowed
    # base..candidate is 52 lines; base..HEAD would be only 2 - the guard
    # must count the repaired candidate tree, not the reviewed branch head.
    assert check.size == rss.DiffSize(files=1, added=51, removed=1)
    assert check.size.lines == 52


def test_the_counted_diff_over_the_threshold_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(rss.PRE_REVIEW_MAX_DIFF_LINES_ENV, "10")
    root, base, _head, candidate = _candidate_repo(tmp_path)

    check = local_review_fix._pre_review_size_check(root, base, candidate, "exp-1", None)

    assert not check.allowed
    assert check.reason == "diff_too_large: 52 lines > 10; split the issue"


def test_a_crash_inside_the_guard_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(rss, "pre_review_check", Mock(side_effect=RuntimeError("git exploded")))
    elog = Mock()

    check = local_review_fix._pre_review_size_check(tmp_path, "base", "cand", "exp-1", elog)

    assert not check.allowed
    assert check.reason.startswith(rss.PRE_REVIEW_UNMEASURED_PREFIX)
    assert "RuntimeError" in check.reason
    elog.warning.assert_called_once()


# ---------------------------------------------------------------------------
# The recorded reason feeds the #1178 split guard
# ---------------------------------------------------------------------------


def test_the_recorded_reason_marks_the_issue_for_a_split():
    # The fixture's TemporaryDirectory removes itself once garbage-collected (#807).
    fx = InitiativeFixture()
    fx.add_experiment("e1", "succeeded", adoption="failed")
    with sqlite3.connect(fx.db_path) as conn:
        conn.execute(
            "UPDATE experiment_adoptions SET reason = ? WHERE experiment_id = 'e1'",
            ("diff_too_large: 314 lines > 300; split the issue",),
        )
        conn.execute(
            "INSERT INTO github_experiment_links (experiment_id, issue_number) "
            "VALUES ('e1', 1180)"
        )
    fx.adoption.assess_failure = lambda _id: SimpleNamespace(retryable=False)
    svc = fx.service(
        issue_lister=lambda: [
            {"number": 1180, "author": {"login": "tire0011"}, "title": "Wide", "body": ""}
        ],
        issue_commenter=lambda *_: None,
    )
    try:
        blocked, exhausted = svc._issue_attempts()
    finally:
        svc.close()

    assert 1180 in blocked
    assert exhausted[1180]["split_guard"]
    assert "diff_too_large" in exhausted[1180]["last_reason"]
