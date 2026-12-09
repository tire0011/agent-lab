"""Failure handling and stale-failure assessment of :class:`ExperimentAdoptionService`."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading

from pathlib import Path
from typing import Any, Iterator

from modules.central_logging import (
    DEFAULT_LOG_BACKUP_COUNT,
    DEFAULT_MAX_LOG_FILE_BYTES,
    parse_log_line,
)
from modules.experiment_service import (
    _truncate_text,
    _utcnow_iso,
)
from modules.github_work_tracking import LIFECYCLE_READINESS_MESSAGE
from modules.redaction import sanitized_reason

# A blocking review lists every problem (#611); the retry needs all of them.
_REASON_CHARS = 4000

# Read-side bound of one #966 fallback/read-back lookup (#971): the normal
# retained log set (active file + DEFAULT_LOG_BACKUP_COUNT rotated files, each
# capped by the writer at DEFAULT_MAX_LOG_FILE_BYTES) plus slack for the
# writer's one limit notice line. The writer's cap governs future appends
# only, so the reader enforces its own bound: a file that is already larger
# (written before rotation existed, or by hand) is never read past it.
_ASSESSMENT_LOG_SCAN_BUDGET_BYTES = (
    (DEFAULT_LOG_BACKUP_COUNT + 1) * DEFAULT_MAX_LOG_FILE_BYTES + 64 * 1024
)
# The files are read backwards in blocks of this size.
_ASSESSMENT_LOG_SCAN_CHUNK_BYTES = 64 * 1024
# A lookup that raced a rotation is repeated at most this often in total.
_ASSESSMENT_LOG_SCAN_ATTEMPTS = 3
_ASSESSMENT_EVENT = b"stale_adoption_assessment"
# Every logged entry starts with this key (ExperimentLogger builds it first).
# Inside a JSON string value the quotes are escaped, so these raw bytes only
# ever mark the start of a record.
_RECORD_START = b'{"timestamp": '


class _LogScanRaced(Exception):
    """The retained log set changed (rotated) while it was being scanned."""


class _LogScanBudgetExhausted(Exception):
    """The read-side byte budget ran out before a decision was possible."""


def _file_identity(path: Path) -> tuple[int, int] | None:
    """(device, inode) of *path*, or ``None`` when it does not exist."""
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        return None
    return (stat.st_dev, stat.st_ino)


def _lines_backward(handle: Any, size: int, budget: list[int]) -> Iterator[bytes]:
    """Yield the non-empty raw lines of the first *size* bytes, newest first.

    Reads blocks from the end and charges every byte read to ``budget[0]``;
    when the budget is spent before the start of the file is reached,
    :class:`_LogScanBudgetExhausted` is raised, since an older line might
    still hold the answer. Lines are split on raw ``\\n`` bytes before any
    decoding, so a block boundary never cuts a character. A line spanning
    several blocks is collected as a list of pieces (no quadratic copying).
    A file that shrank under the reader raises :class:`_LogScanRaced`.
    """
    position = size
    pending: list[bytes] = []  # pieces of the current line, newest piece first
    while position > 0:
        if budget[0] <= 0:
            raise _LogScanBudgetExhausted()
        step = min(_ASSESSMENT_LOG_SCAN_CHUNK_BYTES, position, budget[0])
        position -= step
        handle.seek(position)
        block = handle.read(step)
        if len(block) != step:
            raise _LogScanRaced()
        budget[0] -= step
        if b"\n" not in block:
            pending.append(block)
            continue
        parts = block.split(b"\n")
        newest = parts[-1] + b"".join(reversed(pending))
        if newest:
            yield newest
        for part in reversed(parts[1:-1]):
            if part:
                yield part
        pending = [parts[0]]
    first = b"".join(reversed(pending))
    if first:
        yield first

from modules.experiment_adoption_parts.core import (
    ExperimentAdoption,
    REVIEW_BLOCKER_GITHUB_LIFECYCLE,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_NEEDS_REVIEW,
    StaleFailureAssessment,
    _MAX_STALE_RETRIES,
    _safe_list,
)

logger = logging.getLogger("modules.experiment_adoption_service")

class FailureMixin:
    """Failure handling and stale-failure assessment of :class:`ExperimentAdoptionService`."""

    def _report_issue_progress(self, experiment_id: str, state: str, detail: str | None = None) -> None:
        """Best-effort Issue progress reporting for adoption outcomes."""
        post = getattr(self.github_work_tracking, "post_progress", None)
        if post is None:
            return
        try:
            post(experiment_id, state, detail=detail)
        except Exception:  # noqa: BLE001 - lifecycle reporting is informational
            return

    def assess_failure(self, experiment_id: str) -> StaleFailureAssessment:
        """Decide whether a persisted adoption failure still stands.

        ``needs_review`` rows are assessed too (#171, :meth:`_assess_needs_review`):
        retryable only when the row names a re-evaluable blocker that no longer
        holds. For ``failed``/``interrupted`` the rule is narrow and evidence-based,
        never a keyword match: a non-zero ``test_exit_code`` is a verdict about the
        change and stays terminal; an unset one means no verdict was reached, and
        such a failure is superseded only by green authoritative CI for the exact
        verified checkpoint now (#136, #134). A genuinely broken implementation is
        never retried - its CI is red or missing. The outcome is logged here as
        ``stale_adoption_assessment`` (#141) - except a terminal ``manual_review``
        verdict, which comes from stored state alone and consults no live evidence,
        so re-logging it on every poll only filled the logs (#807). An unchanged
        verdict is not re-logged either: the last logged ``(category, detail,
        retryable)`` tuple is kept per experiment (``stale_assessment_log_state``,
        with the experiment log as fallback) and the event is written only when
        that tuple changed (#966). The state is stored only after the event is
        verifiably in the log, so a failed write is retried, never lost; across
        processes a crash at the wrong moment can at worst repeat one line.
        """
        elog = self._elog(experiment_id)
        assessment = self._assess_failure(experiment_id, elog)
        if assessment.category == "manual_review":
            return assessment
        fingerprint = self._assessment_fingerprint(
            assessment.category, assessment.detail, assessment.retryable
        )
        # One poller at a time per service: check, write and remember belong
        # together, or two threads could both see "changed" and both log.
        with self._assessment_log_lock():
            if self._assessment_already_logged(experiment_id, fingerprint):
                return assessment
            self._write_assessment_event(elog, experiment_id, assessment, fingerprint)
            # The state is stored only once the event is verifiably in the log.
            # ExperimentLogger swallows its own write errors, so "no exception"
            # does not prove the line exists; reading it back does. A failed or
            # half-written line (unparseable, skipped by the reader) leaves the
            # state untouched and the next poll logs the verdict again: a
            # duplicate line is preferred over a lost one.
            if self._last_logged_fingerprint_from_log(experiment_id) == fingerprint:
                self._remember_logged_fingerprint(experiment_id, fingerprint)
                self._remember_logged_assessment(experiment_id, fingerprint)
        return assessment

    def _assessment_log_lock(self) -> threading.Lock:
        """The per-service lock around check/write/remember of an assessment (#966).

        Separate from ``self._lock``, which :meth:`get` takes and which is not
        reentrant. ``dict.setdefault`` is atomic, so lazy creation is race-free
        and also works for service objects built without ``__init__``.
        """
        return self.__dict__.setdefault("_stale_assessment_log_lock", threading.Lock())

    @staticmethod
    def _assessment_fingerprint(category: Any, detail: Any, retryable: Any) -> str:
        """The identity of a logged verdict: category, detail and retryable (#966).

        A short hex digest, so it survives the logger's redaction and length
        bounds unchanged and can be compared against the logged event.
        """
        payload = json.dumps(
            {"category": category, "detail": detail, "retryable": bool(retryable)},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    def _assessment_already_logged(self, experiment_id: str, fingerprint: str) -> bool:
        """Whether *fingerprint* is the last verdict logged for this experiment.

        The DB state is checked first, then the last ``stale_adoption_assessment``
        event of the experiment log decides, and a match repairs both stores.
        Only when neither shared source can answer - no DB row and an empty or
        unreadable log scan, e.g. a store that failed under load plus a
        transiently failing scan - does the in-process record decide: once
        this process verifiably wrote and read back a verdict, concurrent
        pollers of the same service must not each log it again. The in-memory
        record alone never suppresses a *changed* verdict: when the DB or the
        log shows a newer one, that evidence wins and the change is logged.
        """
        stored = self._stored_assessment_fingerprint(experiment_id)
        if stored == fingerprint:
            return True
        logged = self._last_logged_fingerprint_from_log(experiment_id)
        if logged == fingerprint:
            self._remember_logged_fingerprint(experiment_id, fingerprint)
            self._remember_logged_assessment(experiment_id, fingerprint)
            return True
        if (stored is None and logged is None
                and self._in_memory_assessment_fingerprint(experiment_id) == fingerprint):
            return True
        return False

    def _in_memory_assessment_fingerprint(self, experiment_id: str) -> str | None:
        """The last verdict this process verifiably logged for the experiment.

        Only ever touched under the per-service assessment lock, so a plain
        dict needs no further synchronization. ``dict.setdefault`` is atomic,
        so lazy creation is race-free and also works for service objects built
        without ``__init__``.
        """
        return self.__dict__.setdefault("_stale_assessment_logged", {}).get(experiment_id)

    def _remember_logged_fingerprint(self, experiment_id: str, fingerprint: str) -> None:
        """Record the verifiably logged verdict for this process (#966)."""
        self.__dict__.setdefault("_stale_assessment_logged", {})[experiment_id] = fingerprint

    def _write_assessment_event(
        self,
        elog: Any,
        experiment_id: str,
        assessment: StaleFailureAssessment,
        fingerprint: str,
    ) -> None:
        """Write the event; a failure is reported and never breaks the assessment."""
        level = "info" if assessment.retryable else "warning"
        try:
            getattr(elog, level)(
                "assessment",
                "stale_adoption_assessment",
                "Assessed whether the recorded adoption failure still stands",
                retryable=assessment.retryable,
                category=assessment.category,
                detail=assessment.detail,
                previous_reason=assessment.previous_reason,
                evidence_commit_sha=assessment.evidence_commit_sha,
                evidence_run_id=assessment.evidence_run_id,
                stale_retry_attempts=self.get(experiment_id).stale_retry_attempts,
                max_stale_retries=_MAX_STALE_RETRIES,
                assessment_fingerprint=fingerprint,
            )
        except Exception:  # noqa: BLE001 - logging is never worth a lifecycle failure
            logger.warning(
                "could not log the stale assessment of %s", experiment_id, exc_info=True
            )

    def _stored_assessment_fingerprint(self, experiment_id: str) -> str | None:
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT fingerprint FROM stale_assessment_log_state WHERE experiment_id = ?",
                    (experiment_id,),
                ).fetchone()
        except Exception:  # noqa: BLE001 - the log fallback covers an unreadable state
            logger.warning(
                "could not read the stale assessment state of %s", experiment_id, exc_info=True
            )
            return None
        return row[0] if row is not None else None

    def _remember_logged_assessment(self, experiment_id: str, fingerprint: str) -> None:
        """Upsert the last logged verdict; works with or without an adoption row.

        A failure is only reported: the event is already in the log, so the
        log fallback still suppresses the next identical verdict.
        """
        try:
            with self._lock, self._conn:
                self._conn.execute(
                    """
                    INSERT INTO stale_assessment_log_state (experiment_id, fingerprint, logged_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(experiment_id) DO UPDATE SET
                        fingerprint = excluded.fingerprint,
                        logged_at = excluded.logged_at
                    """,
                    (experiment_id, fingerprint, _utcnow_iso()),
                )
        except Exception:  # noqa: BLE001 - see docstring
            logger.warning(
                "could not store the stale assessment state of %s", experiment_id, exc_info=True
            )

    def _last_logged_fingerprint_from_log(self, experiment_id: str) -> str | None:
        """The fingerprint of the newest ``stale_adoption_assessment`` event (#966, #971).

        Scans the experiment's retained log newest first - the active file,
        then its rotated predecessors (``<id>-1.jsonl`` ...) - each from its
        end backwards, and stops at the first assessment found. A tail-only
        scan of the active file missed events after a rotation or behind a
        noisy experiment (#971). Bounded and tolerant:

        * at most ``_ASSESSMENT_LOG_SCAN_BUDGET_BYTES`` per attempt (the
          normal retained set), and only lines that contain the event name
          are decoded and parsed;
        * lines are decoded one by one with replacement, so a partial
          multibyte character or a half-written record is skipped instead of
          making the whole file unreadable, and a record that a crash glued
          to the end of a half line is still found (:meth:`_assessment_entry_from`);
        * a file that disappears is skipped; when the active file was
          rotated during the scan the whole lookup is repeated (at most
          ``_ASSESSMENT_LOG_SCAN_ATTEMPTS`` times).

        Whenever no answer can be trusted - an unreadable file, an exhausted
        budget, a rotation on every attempt - the result is ``None``: the
        caller then logs the verdict again (fallback) or does not store the
        state (read-back), so the cost is at most one duplicate line, never a
        lost one. Events written before #966 carry no fingerprint; theirs is
        rebuilt from the logged fields.
        """
        try:
            active_path = Path(self.experiment_service.experiment_log_path(experiment_id))
            paths = [active_path]
            paths.extend(
                active_path.parent / f"{active_path.stem}-{index}{active_path.suffix}"
                for index in range(1, DEFAULT_LOG_BACKUP_COUNT + 1)
            )
            for _attempt in range(_ASSESSMENT_LOG_SCAN_ATTEMPTS):
                try:
                    return self._scan_for_last_assessment(paths)
                except _LogScanRaced:
                    continue
            logger.warning(
                "the experiment log of %s kept rotating during the assessment lookup",
                experiment_id,
            )
            return None
        except _LogScanBudgetExhausted:
            logger.warning(
                "no stale assessment of %s within the %d byte log scan budget",
                experiment_id, _ASSESSMENT_LOG_SCAN_BUDGET_BYTES,
            )
            return None
        except Exception:  # noqa: BLE001 - the log fallback must never break the assessment
            logger.warning(
                "could not read the experiment log of %s", experiment_id, exc_info=True
            )
            return None

    def _scan_for_last_assessment(self, paths: list[Path]) -> str | None:
        """One attempt of the lookup over *paths* (active file first).

        Rotation is time-monotonic (the whole active file moves to ``-1``), so
        the first file holding an assessment holds the newest one. A rotation
        while scanning is detected two ways and raises :class:`_LogScanRaced`:
        the active file's identity (device, inode) differs before and after
        the scan, or one file is met twice under two names. An open file
        stays readable after a rename, so only the choice of files can go
        stale, never the bytes read.
        """
        before = _file_identity(paths[0])
        budget = [_ASSESSMENT_LOG_SCAN_BUDGET_BYTES]
        seen: set[tuple[int, int]] = set()
        result: str | None = None
        for path in paths:
            try:
                handle = open(path, "rb")
            except FileNotFoundError:
                # Never created, or moved away right now; the identity check
                # below tells the two apart.
                continue
            with handle:
                stat = os.fstat(handle.fileno())
                identity = (stat.st_dev, stat.st_ino)
                if identity in seen:
                    raise _LogScanRaced()
                seen.add(identity)
                result = self._last_assessment_fingerprint_in(handle, stat.st_size, budget)
            if result is not None:
                break
        if _file_identity(paths[0]) != before:
            raise _LogScanRaced()
        return result

    def _last_assessment_fingerprint_in(
        self, handle: Any, size: int, budget: list[int]
    ) -> str | None:
        """The newest ``stale_adoption_assessment`` fingerprint in one open file."""
        for line in _lines_backward(handle, size, budget):
            if _ASSESSMENT_EVENT not in line:
                continue
            entry = self._assessment_entry_from(line)
            if entry is None:
                continue
            logged = entry.get("assessment_fingerprint")
            if isinstance(logged, str) and logged:
                return logged
            return self._assessment_fingerprint(
                entry.get("category"), entry.get("detail"), entry.get("retryable")
            )
        return None

    @staticmethod
    def _assessment_entry_from(line: bytes) -> dict[str, Any] | None:
        """The assessment entry in one raw line, or ``None`` for anything else.

        A crash mid-write leaves a line without its newline; the next write
        is then appended to it and the physical line is no valid JSON. Its
        last record is still intact, so it is parsed on its own.
        """
        entry = parse_log_line(line)
        if entry is None:
            start = line.rfind(_RECORD_START)
            if start > 0:
                entry = parse_log_line(line[start:])
        if entry is None:
            return None
        if entry.get("phase") != "assessment":
            return None
        if entry.get("event") != "stale_adoption_assessment":
            return None
        return entry

    def _assess_failure(self, experiment_id: str, elog: Any) -> StaleFailureAssessment:
        """The decision itself; :meth:`assess_failure` logs its outcome."""
        record = self.get(experiment_id)
        if record.status not in {STATUS_FAILED, STATUS_INTERRUPTED, STATUS_NEEDS_REVIEW}:
            return StaleFailureAssessment(
                False, "not_failed", f"adoption status is {record.status}"
            )

        previous_reason = record.reason
        if record.test_exit_code is not None and record.test_exit_code != 0:
            return StaleFailureAssessment(
                False,
                "test_verdict",
                "the recorded failure is a test verdict about the change "
                f"(exit code {record.test_exit_code}) and stays terminal",
                previous_reason=previous_reason,
            )

        if record.stale_retry_attempts >= _MAX_STALE_RETRIES:
            return StaleFailureAssessment(
                False,
                "budget_exhausted",
                f"the adoption was already retried {record.stale_retry_attempts} time(s) "
                "on fresh evidence and kept failing; manual review required",
                previous_reason=previous_reason,
            )

        if record.status == STATUS_NEEDS_REVIEW:
            return self._assess_needs_review(record)

        try:
            evidence = self._exact_commit_ci(
                experiment_id, phase="assessment", elog=elog
            )
        except Exception as exc:  # noqa: BLE001 - missing evidence must not raise into the caller
            logger.warning(
                "could not read authoritative CI evidence for %s", experiment_id, exc_info=True
            )
            elog.error(
                "assessment",
                "ci_evidence_lookup_failed",
                "Authoritative CI evidence could not be read at all",
                exc=exc,
            )
            return StaleFailureAssessment(
                False,
                "evidence_unavailable",
                "authoritative CI evidence could not be read",
                previous_reason=previous_reason,
            )

        ci = evidence.verification
        if not evidence.passed:
            # Why the evidence does not support a retry was already named by
            # `_exact_commit_ci`; repeating it here would log one decision twice.
            return StaleFailureAssessment(
                False,
                "no_ci_evidence",
                "no successful authoritative CI for the exact verified checkpoint "
                f"(status={ci.status}; reason={ci.reason or 'none'})",
                previous_reason=previous_reason,
            )

        return StaleFailureAssessment(
            True,
            "superseded_local_verification",
            "the recorded failure never produced a test verdict and authoritative "
            f"GitHub Actions passed for the exact checkpoint {evidence.checkpoint_sha}"
            f" (run_id={ci.run_id})",
            previous_reason=previous_reason,
            evidence_commit_sha=evidence.checkpoint_sha,
            evidence_run_id=ci.run_id,
        )


    def _assess_needs_review(self, record: ExperimentAdoption) -> StaleFailureAssessment:
        """Decide whether a persisted ``needs_review`` may be resumed (#171).

        Some needs_review rows record an external condition (e.g. the GitHub
        lifecycle was unconfigured, #115/#116); those are re-checkable, and the
        re-check asks the *live* dependency, never the recorded text, and only
        for a blocker the row actually names. Anything else (file mismatch,
        denied path, failed merge, manual review) stays terminal.
        """
        blocker = self._review_blocker_of(record)
        previous_reason = record.reason
        if blocker is None:
            return StaleFailureAssessment(
                False,
                "manual_review",
                "the recorded needs_review is not tied to a re-evaluable "
                "condition and stays terminal",
                previous_reason=previous_reason,
            )

        if blocker == REVIEW_BLOCKER_GITHUB_LIFECYCLE:
            try:
                self.github_work_tracking.require_lifecycle_ready()
            except Exception as exc:  # noqa: BLE001 - a blocker that still holds is not an error
                return StaleFailureAssessment(
                    False,
                    "review_blocker_persists",
                    f"the recorded needs_review blocker {blocker} still applies: {exc}",
                    previous_reason=previous_reason,
                )
            return StaleFailureAssessment(
                True,
                "review_blocker_cleared",
                f"the recorded needs_review blocker {blocker} no longer applies; "
                "the GitHub lifecycle is ready now",
                previous_reason=previous_reason,
            )

        return StaleFailureAssessment(
            False,
            "manual_review",
            f"the recorded needs_review blocker {blocker} cannot be re-evaluated",
            previous_reason=previous_reason,
        )


    @staticmethod
    def _review_blocker_of(record: ExperimentAdoption) -> str | None:
        """The row's named blocker, recognizing rows written before #171 via the
        producer's own exported marker (``LIFECYCLE_READINESS_MESSAGE``) rather
        than guessed keywords."""
        blocker = (record.review_blocker or "").strip()
        if blocker:
            return blocker
        if LIFECYCLE_READINESS_MESSAGE in (record.reason or ""):
            return REVIEW_BLOCKER_GITHUB_LIFECYCLE
        return None


    def _finish_failure(
        self,
        experiment_id: str,
        *,
        reason: str,
        actual_files: list[str] | None = None,
        expected_files: list[str] | None = None,
        test_exit_code: int | None = None,
        test_output: str | None = None,
        experiment_commit_sha: str | None = None,
        integrated_commit_sha: str | None = None,
        diagnostic_worktree_path: str | None = None,
        elog=None,
    ) -> ExperimentAdoption:
        if elog is not None:
            elog.warning("adoption", "adoption_failed", reason)
        self._set_status(
            experiment_id,
            STATUS_FAILED,
            ended_at=_utcnow_iso(),
            experiment_commit_sha=experiment_commit_sha,
            integrated_commit_sha=integrated_commit_sha,
            expected_files_json=json.dumps(_safe_list(expected_files)),
            actual_files_json=json.dumps(_safe_list(actual_files)),
            test_exit_code=test_exit_code,
            test_output=_truncate_text(test_output, 32 * 1024, label="test output"),
            reason=sanitized_reason(reason, max_chars=_REASON_CHARS),
            diagnostic_worktree_path=diagnostic_worktree_path,
            updated_at=_utcnow_iso(),
        )
        self._report_issue_progress(
            experiment_id, "failed", f"Reason: {sanitized_reason(reason, max_chars=_REASON_CHARS)}"
        )
        return self.get(experiment_id)


    def _finish_review(
        self,
        experiment_id: str,
        *,
        reason: str,
        actual_files: list[str] | None = None,
        expected_files: list[str] | None = None,
        test_exit_code: int | None = None,
        test_output: str | None = None,
        experiment_commit_sha: str | None = None,
        integrated_commit_sha: str | None = None,
        diagnostic_worktree_path: str | None = None,
        review_blocker: str | None = None,
        status: str = STATUS_NEEDS_REVIEW,
        elog=None,
    ) -> ExperimentAdoption:
        """Park the adoption for review. ``review_blocker`` names a re-evaluable
        external condition when there is one (#171) - deliberately not derived
        from ``reason``, which is the human explanation; ``None`` keeps the
        review terminal, the default for judgements about the change itself."""
        if elog is not None:
            elog.warning(
                "adoption",
                "adoption_needs_review",
                reason,
                review_blocker=review_blocker,
            )
        self._set_status(
            experiment_id,
            status,
            review_blocker=review_blocker,
            ended_at=_utcnow_iso(),
            experiment_commit_sha=experiment_commit_sha,
            integrated_commit_sha=integrated_commit_sha,
            expected_files_json=json.dumps(_safe_list(expected_files)),
            actual_files_json=json.dumps(_safe_list(actual_files)),
            test_exit_code=test_exit_code,
            test_output=_truncate_text(test_output, 32 * 1024, label="test output"),
            reason=sanitized_reason(reason, max_chars=_REASON_CHARS),
            diagnostic_worktree_path=diagnostic_worktree_path,
            updated_at=_utcnow_iso(),
        )
        self._report_issue_progress(
            experiment_id, "needs_review", f"Reason: {sanitized_reason(reason, max_chars=_REASON_CHARS)}"
        )
        return self.get(experiment_id)
