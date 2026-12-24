"""The #1182 pre-review size guard in the local review fix (#1180 part 1).

Reuses the retry fixture of tests/test_issue_748_local_review_fix.py: a real
Git worktree repair whose candidate tree is measured against the review-size
threshold before anything is published or a paid review starts.
"""

from tests.test_issue_748_local_review_fix import OTHER, PATCH, event, git, retry

# A repair whose <base>..<candidate> numstat is 14 changed lines (7 per file:
# 1 removed + 6 added against the 1-line base file) - over a threshold of 10.
BIG_VALUES = """--- a/values.py
+++ b/values.py
@@ -1 +1,6 @@
-VALUE = 1
+# local fix c1
+# local fix c2
+# local fix c3
+# local fix c4
+# local fix c5
+VALUE = {value}
"""
BIG_OTHER = BIG_VALUES.replace("values.py", "other.py")


def test_over_threshold_repair_stops_before_publish_and_paid_review(retry, monkeypatch):
    monkeypatch.setenv("NEXUS_PRE_REVIEW_MAX_DIFF_LINES", "10")
    retry.llama.answers = [BIG_VALUES.format(value=2) + BIG_OTHER]
    assert retry.initiative._dispatch(retry.candidate)
    retry.controller.handle_issue.assert_not_called()
    retry.tracking.publish_final_tree.assert_not_called()
    retry.paid_review.assert_not_called()
    retry.other_reviewer.assert_not_called()
    retry.adoption._set_status.assert_called_once()
    call = retry.adoption._set_status.call_args
    assert call.args[1] == "failed"
    assert call.kwargs["reason"].startswith("diff_too_large:")
    # #1207: the reason names the biggest files so the planner splits along them.
    assert "[biggest: other.py:+6/-1, values.py:+6/-1]" in call.kwargs["reason"]
    progress = retry.adoption._report_issue_progress.call_args
    assert progress.args[1] == "needs_review"
    assert "diff_too_large:" in progress.args[2]
    assert event(retry)["outcome"] == "size_stop"
    assert not event(retry)["review_requested"]
    assert git(retry.root, "rev-parse", "issue-748") == retry.head


def test_within_threshold_repair_goes_through_the_review(retry, monkeypatch):
    monkeypatch.setenv("NEXUS_PRE_REVIEW_MAX_DIFF_LINES", "10")
    retry.llama.answers = [PATCH.format(value=2) + OTHER]
    assert retry.initiative._dispatch(retry.candidate)
    retry.controller.handle_issue.assert_not_called()
    retry.tracking.publish_final_tree.assert_called_once()
    retry.paid_review.assert_called_once()
    assert event(retry)["outcome"] == "merged"


def test_disabled_guard_keeps_the_old_behaviour(retry, monkeypatch):
    # Threshold 0 turns the check off; the split default of 1 would stop the
    # 14-line repair if the override were ignored.
    monkeypatch.setenv("NEXUS_PRE_REVIEW_MAX_DIFF_LINES", "0")
    monkeypatch.setenv("NEXUS_SPLIT_DIFF_LINES", "1")
    retry.llama.answers = [BIG_VALUES.format(value=2) + BIG_OTHER]
    assert retry.initiative._dispatch(retry.candidate)
    retry.controller.handle_issue.assert_not_called()
    retry.tracking.publish_final_tree.assert_called_once()
    retry.paid_review.assert_called_once()
    assert event(retry)["outcome"] == "merged"
