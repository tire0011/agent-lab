"""GitHub pull-request flow: readiness, review and merge state of :class:`ExperimentAdoptionService`."""

from __future__ import annotations

import logging

from modules.experiment_adoption_parts.core import (
    REVIEW_BLOCKER_GITHUB_LIFECYCLE,
)

logger = logging.getLogger("modules.experiment_adoption_service")

FOLLOW_UP_TITLE_PREFIX = "Review follow-up for "
CHAIN_RECORD_KINDS = ("edge_case", "follow_up")


def split_chain_findings(source_title, deferred):
    """On a follow-up issue (#1389) the kinds that only ever produce another
    link in the chain are recorded, not scheduled: no issue off a follow-up.
    Everything else still opens one."""
    if not str(source_title or "").startswith(FOLLOW_UP_TITLE_PREFIX):
        return list(deferred), []
    record = [(k, t) for k, t in deferred if k in CHAIN_RECORD_KINDS]
    opened = [(k, t) for k, t in deferred if k not in CHAIN_RECORD_KINDS]
    return opened, record


class GitHubPrMixin:
    """GitHub pull-request flow: readiness, review and merge state of :class:`ExperimentAdoptionService`."""

    def _merge_refusal_for(self, experiment_id: str) -> str | None:
        """The no-merge constraint on an experiment's existing pull request."""
        work_ref = self.github_work_tracking.for_experiment(experiment_id)
        if work_ref is None or work_ref.pr_number is None:
            return None
        return self.github_work_tracking.merge_refusal(work_ref)


    def _merged_sha_for(self, experiment_id: str) -> str | None:
        try:
            work_ref = self.github_work_tracking.for_experiment(experiment_id)
            if work_ref is None:
                return None
            return self.github_work_tracking.merged_commit_sha(work_ref)
        except Exception:
            logger.warning(
                "could not determine merge state for %s during recovery", experiment_id
            )
            return None


    def _lifecycle_readiness_blocker(self) -> str | None:
        """``REVIEW_BLOCKER_GITHUB_LIFECYCLE`` iff the lifecycle is unconfigured now.
        Recorded from the service's own current readiness verdict, not from the
        exception text - a ``GitHubWorkTrackingError`` can also mean the API
        rejected a request, which is not re-evaluable.
        """
        try:
            return (
                REVIEW_BLOCKER_GITHUB_LIFECYCLE
                if self.github_work_tracking.readiness_error()
                else None
            )
        except Exception:  # noqa: BLE001 - classification must never fail the review
            logger.warning("could not classify GitHub lifecycle readiness", exc_info=True)
            return None


    def _open_review_follow_ups(self, work_ref, result, elog) -> None:
        """Deferred review findings do not vanish: edge cases become one issue
        Nexus can work on, work outside this repo one question to the owner.
        On a follow-up issue (#1389) the rare-case kinds are recorded in a
        comment instead, so no chain of follow-up issues grows."""
        issue = getattr(work_ref, "issue_number", None)
        source = f"#{issue}" if issue else f"PR #{work_ref.pr_number}"
        deferred = list(getattr(result, "deferred", None) or [])
        title = ""
        if deferred and issue:
            try:
                title = str(self.github_work_tracking.get_issue(issue).get("title") or "")
            except Exception:  # noqa: BLE001 - keep today's behaviour
                title = ""
        open_items, record_items = split_chain_findings(title, deferred)
        if record_items and not self._record_chain_findings(work_ref, result, issue, record_items, source, elog):
            open_items = deferred  # the comment failed: no finding may be lost
        groups = {
            "edge_case": [t for k, t in open_items if k != "elsewhere"],
            "elsewhere": [t for k, t in open_items if k == "elsewhere"],
        }
        for kind, items in groups.items():
            if not items:
                continue
            body = (f"Found by the {result.reviewer} review of PR #{work_ref.pr_number} ({source}) "
                    "and deferred so the change could merge:\n\n"
                    + "\n".join(f"- {text}" for text in items))
            try:
                if kind == "elsewhere":
                    opened = self.github_work_tracking.open_need_issue(
                        f"decision or outside change from review of {source}", body)
                else:
                    opened = self.github_work_tracking.open_issue(
                        f"Review follow-up for {source}", body)
                if elog is not None:
                    elog.info("adoption", "review_follow_up_opened",
                              f"Deferred review findings ({kind}) -> issue #{opened.get('number')}",
                              kind=kind, count=len(items),
                              kinds=(",".join(sorted({k for k, _t in open_items if k != "elsewhere"}))
                                     if kind != "elsewhere" else "elsewhere"))
            except Exception as exc:  # noqa: BLE001 - the merge must not fail on this
                logger.warning("could not open review follow-up for %s: %s", source, exc)

    def _record_chain_findings(self, work_ref, result, issue, record_items, source, elog) -> bool:
        """Post the recorded findings as one comment on the source issue;
        ``False`` means the comment failed and they must open an issue."""
        kinds = ", ".join(sorted({k for k, _t in record_items}))
        body = (f"Findings from the {result.reviewer} review of PR #{work_ref.pr_number} "
                f"({source}) recorded on this follow-up issue instead of scheduling "
                "a new one:\n\n"
                + "\n".join(f"- [{k}] {t}" for k, t in record_items)
                + "\n\nRecorded, not scheduled.")
        try:
            self.github_work_tracking.comment(issue, body)
        except Exception as exc:  # noqa: BLE001 - the merge must not fail on this
            logger.warning("could not record review findings on %s: %s", source, exc)
            return False
        if elog is not None:
            elog.info("adoption", "review_follow_up_recorded",
                      f"Recorded review findings ({kinds}) on {source}",
                      count=len(record_items), kinds=kinds)
        return True


    def _review_blocks(
        self, experiment_id, goal, work_ref, integration_path, elog, *, gate_findings: str = "",
        model_written_tests: str = "", base_sha: str | None = None,
    ) -> str | None:
        """Review the change before the merge (#396); the reason if it is blocked.
        The result goes on the PR either way; a review that cannot run does not
        block (tests and the quality gate already passed). With quality-gate
        findings (#519) only a real verdict may merge - no verdict means no merge.
        """
        no_verdict = (
            f"Qualitäts-Gate-Befund ohne Reviewer-Urteil: {gate_findings}" if gate_findings else None
        )
        if self.reviewer is None:
            return no_verdict
        kwargs = {"gate_findings": gate_findings} if gate_findings else {}
        if model_written_tests:
            # #636: the reviewer sees the generated tests the coder was offered.
            kwargs["model_written_tests"] = model_written_tests
        try:
            result = self.reviewer.review(
                experiment_id=experiment_id,
                goal=str(goal or ""),
                worktree_path=str(integration_path),
                # #1178: the base the pre-review size guard measured against,
                # so the reviewed diff is exactly the counted one.
                base_sha=self._integration_base_sha() if base_sha is None else base_sha,
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - a broken review must not block
            logger.warning("adoption review failed for %s: %s", experiment_id, exc)
            return no_verdict
        from modules.nexus_reviewer import review_comment

        if elog is not None:
            elog.info("adoption", "review_completed", f"{result.reviewer}: {result.verdict}")
        try:
            self.github_work_tracking.comment(work_ref.pr_number, review_comment(result))
        except Exception as exc:  # noqa: BLE001 - the comment is informational
            logger.warning("could not post the review on PR #%s: %s", work_ref.pr_number, exc)
        if result.blocks:
            return f"Review by {result.reviewer} blocked the merge: {result.summary}"
        if getattr(result, "deferred", None):
            self._open_review_follow_ups(work_ref, result, elog)
        if gate_findings and result.verdict != "approve":
            return no_verdict
        return None


    def _pre_review_size_check(self, experiment_id, integration_path, elog):
        """The pre-review diff-size guard (#1178) on the final integrated tree.

        Counts ``<integration base>...HEAD`` of *integration_path* - the diff
        :meth:`_review_blocks` sends to the paid reviewer - with the
        :mod:`modules.review_size_stats` rule. Returns the check; its
        ``reason`` is ``None`` when the review may start. Never raises: an
        unexpected error is a refusal with an actionable reason.
        """
        from modules import review_size_stats

        base_sha = ""
        try:
            base_sha = self._integration_base_sha()
            check = review_size_stats.pre_review_check(str(integration_path), base_sha)
        except Exception as exc:  # noqa: BLE001 - the guard fails closed
            logger.warning("pre-review size check failed for %s: %s", experiment_id, exc)
            check = review_size_stats.PreReviewCheck(
                threshold=-1, size=None,
                reason=(
                    f"{review_size_stats.PRE_REVIEW_UNMEASURED_PREFIX} the pre-review size "
                    f"check crashed ({type(exc).__name__}: {str(exc)[:200]}); no paid review "
                    f"was started. Set {review_size_stats.PRE_REVIEW_MAX_DIFF_LINES_ENV}=0 "
                    "to turn the check off"
                ),
                error=str(exc),
            )
        if elog is not None:
            fields = {"threshold": check.threshold, "base_sha": base_sha}
            if check.size is not None:
                fields.update(diff_files=check.size.files, diff_added=check.size.added,
                              diff_removed=check.size.removed, diff_lines=check.size.lines)
            if check.allowed:
                elog.info("adoption", "pre_review_size_ok",
                          "Pre-review diff-size check passed" if check.threshold > 0
                          else "Pre-review diff-size check is off", **fields)
            else:
                elog.warning("adoption", "pre_review_size_stop", check.reason, **fields)
        return check, base_sha
