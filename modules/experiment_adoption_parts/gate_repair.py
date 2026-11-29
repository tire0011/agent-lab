"""#731 (part 3 of the gate self-repair): switch the gate back on when its repair
issue is merged - verified once on the new main, never in a loop.

While the persisted switch-off state (#851/#852) is active, the timing check
is bypassed in experiment verification. The state may name a ``repair_issue``
- the GitHub issue whose merge is expected to repair the host blocker. When
the adoption path merges the experiment whose issue number equals that stored
repair issue, this mixin runs the timing check exactly once on the new ``main``
(the stored test ids, in the verification drift environment):

- pass: the gate is switched on (:func:`modules.gate_self_repair.switch_on`,
  which logs ``gate_switched_on``), the repair issue is closed with the result,
  and the state is cleared - so no later merge can trigger another run;
- failure: the gate stays off, exactly one comment with the failure tails is
  posted for the owner on the repair issue, and the state is marked
  ``needs_owner`` *before* the comment is posted, so no further automatic
  switch-on (and no second comment) is tried for that issue.

Merges of any other issue - and every run without a persisted switch-off
state - do nothing here.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from modules import gate_self_repair, timing_check
from modules.experiment_adoption_parts.core import _DEFAULT_TARGET_BRANCH
from modules.redaction import redact_outbound

logger = logging.getLogger("modules.experiment_adoption_service")


class GateRepairMixin:
    """The gate self-repair re-check after a merge (#731)."""

    def _gate_self_repair_after_merge(
        self, work_ref: Any, experiment_id: str, merged_sha: str | None, elog: Any
    ) -> None:
        """Re-check the gate once when *work_ref*'s issue is the stored repair issue.

        Never raises: a gate self-repair problem must not break the adoption it
        runs in. With no persisted switch-off state, with ``needs_owner`` set,
        or when the merged issue is not the stored repair issue, this is a
        no-op.
        """
        try:
            try:
                record = gate_self_repair.read_switch_off_state(self._conn)
            except Exception:  # noqa: BLE001 - an unreadable gate is no state
                logger.warning(
                    "gate self-repair state unreadable; skipping the repair check for %s",
                    experiment_id, exc_info=True,
                )
                return
            if record is None:
                return  # no gate off: nothing happens
            if record.get("needs_owner"):
                return  # already failed once for this issue: no automatic switch-on
            repair_issue = record.get("repair_issue")
            issue_number = getattr(work_ref, "issue_number", None)
            if not gate_self_repair.is_valid_repair_issue(repair_issue):
                return
            if issue_number != repair_issue:
                return  # merges of other issues do nothing
            test_ids = gate_self_repair.stored_test_ids(record)
            commit_ref = (merged_sha or "").strip() or f"origin/{_DEFAULT_TARGET_BRANCH}"
            elog.info(
                "adoption", "gate_repair_check_started",
                f"Repair issue #{repair_issue} merged; running the timing check once on the new "
                f"{_DEFAULT_TARGET_BRANCH}",
                issue_number=repair_issue, test_ids=test_ids, commit=commit_ref,
            )
            result, tails = self._run_gate_repair_main_check(
                experiment_id, test_ids, commit_ref, elog
            )
            if result == "ok":
                gate_self_repair.switch_on(self._conn, repair_issue=repair_issue)
                elog.info(
                    "adoption", "gate_switched_on",
                    f"Timing check passed on the new {_DEFAULT_TARGET_BRANCH} after "
                    f"#{repair_issue} merged; the gate self-repair is switched on",
                    issue_number=repair_issue, test_ids=test_ids, commit=commit_ref,
                )
                self._gate_repair_report(
                    repair_issue,
                    self._gate_repair_result_body(repair_issue, commit_ref, result, tails, passed=True),
                    close=True,
                )
            else:
                # Persist needs_owner first: exactly one owner comment, and no
                # further automatic switch-on for this issue even if the
                # comment below fails or the process restarts in between.
                gate_self_repair.mark_needs_owner(self._conn)
                elog.warning(
                    "adoption", "gate_repair_check_failed",
                    f"Timing check on the new {_DEFAULT_TARGET_BRANCH} after #{repair_issue} "
                    f"merged did not pass; the gate stays off and the owner is informed once",
                    issue_number=repair_issue, result=result, tails=tails,
                )
                self._gate_repair_report(
                    repair_issue,
                    self._gate_repair_result_body(repair_issue, commit_ref, result, tails, passed=False),
                    close=False,
                )
        except Exception:  # noqa: BLE001 - gate self-repair must never break adoption
            logger.exception(
                "gate self-repair check after the merge of %s failed", experiment_id
            )

    def _run_gate_repair_main_check(
        self, experiment_id: str, test_ids: list[str], commit_ref: str, elog: Any
    ) -> tuple[str, dict[str, str]]:
        """Run the timing check once on the new main; ``(result, tails)``.

        The check runs in a temporary detached worktree at *commit_ref* (the
        merge commit on main, else ``origin/main``), with the stored test ids
        and the verification drift environment (``timing_check.drift_env()``,
        built on the isolated verification env). *result* is ``"ok"`` only when
        every stored test id passes there; anything else - a timing flag, a
        check error, a crash - is a failure, never a pass. *tails* receives the
        per-test failure text of the run (#737).
        """
        tails: dict[str, str] = {}
        if not test_ids:
            return "error: the stored switch-off state carries no test ids", tails
        parent = Path(tempfile.mkdtemp(prefix="nexus-gate-repair-main-"))
        worktree = parent / "main"
        added = False
        try:
            add = subprocess.run(
                ["git", "worktree", "add", "--detach", str(worktree), commit_ref],
                cwd=str(self.repo_root), capture_output=True, text=True, timeout=120,
            )
            if add.returncode != 0:
                return "error: could not check out the new main for the repair check", tails
            added = True
            watchdog = self.experiment_service._get_test_watchdog_config()
            result = timing_check.run_timing_check(
                worktree, test_ids, env=timing_check.drift_env(), tails=tails,
                python=self.experiment_service.test_python_executable,
                watchdog=watchdog, run_id=f"{experiment_id}-gate-repair-main",
            )
            return result, tails
        except Exception as exc:  # noqa: BLE001 - a crashed check is no verdict
            return f"error: {type(exc).__name__}: {str(exc)[:300]}", tails
        finally:
            if added:
                subprocess.run(
                    ["git", "worktree", "remove", "--force", str(worktree)],
                    cwd=str(self.repo_root), capture_output=True, text=True, timeout=120,
                )
            subprocess.run(
                ["git", "worktree", "prune"],
                cwd=str(self.repo_root), capture_output=True, text=True, timeout=60,
            )
            shutil.rmtree(parent, ignore_errors=True)

    def _gate_repair_result_body(
        self, repair_issue: int, commit_ref: str, result: str,
        tails: dict[str, str], *, passed: bool,
    ) -> str:
        """The Markdown body posted on the repair issue with the check result."""
        if passed:
            return "\n".join([
                f"Gate self-repair (#731): the timing check passed once on the new "
                f"`{_DEFAULT_TARGET_BRANCH}` after #{repair_issue} merged.",
                "",
                f"- commit: `{commit_ref}`",
                f"- result: `{result}`",
                "",
                "The gate is switched back on (`gate_switched_on`) and this issue is "
                "closed with the result; the switch-off state is cleared.",
            ])
        lines = [
            f"Gate self-repair (#731): the timing check on the new `{_DEFAULT_TARGET_BRANCH}` "
            f"after #{repair_issue} merged did **not** pass, so the gate stays off.",
            "",
            f"- commit: `{commit_ref}`",
            f"- result: `{result}`",
            "",
            "Failure tails per test id:",
        ]
        if tails:
            for node_id, text in tails.items():
                # A tail can itself contain a fence; four backticks keep the comment valid.
                lines.extend(["", f"`{node_id}`", "", "````text", redact_outbound(text), "````"])
        else:
            lines.extend(["", "_None._"])
        lines.extend([
            "",
            "The state is marked `needs_owner`: no further automatic switch-on is "
            "tried for this issue.",
        ])
        return "\n".join(lines)

    def _gate_repair_report(self, issue_number: int, body: str, *, close: bool) -> None:
        """Post the result comment (and close, on pass) on the repair issue.

        Best-effort: the persisted state already decided the outcome, so a
        GitHub failure here is logged, never retried into a loop.
        """
        try:
            self.github_work_tracking.comment(issue_number, body)
        except Exception as exc:  # noqa: BLE001 - reporting is informational
            logger.warning("could not comment the gate self-repair result on #%s: %s", issue_number, exc)
        if close:
            try:
                self.github_work_tracking.close_issue(issue_number)
            except Exception as exc:  # noqa: BLE001 - already closed is fine
                logger.warning("could not close the repair issue #%s: %s", issue_number, exc)
