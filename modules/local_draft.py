"""Free local drafts of open issues on budget-exhausted ticks (#815).

When a tick records ``budget_exhausted`` (or ``providers_cooling_down``) no paid
start is left, so the local model is idle. This module lets it spend that time
for free: :func:`draft_next` takes the top open issue that has no draft for the
current ``main`` SHA yet and, in a background thread guarded by a single-flight
lock (never more than one llama job), runs test-first
(:func:`modules.local_test_first.generate_failing_tests`, via
:class:`modules.local_coding_worker.LocalCodingWorker` with ``test_first=True``)
plus the :class:`~modules.local_coding_worker.LocalCodingWorker` itself in a
temporary worktree on the branch ``nexus-draft/<issue>``. Nothing goes to
GitHub and nothing counts against the daily budget.

Each run stores one row in the run_store table ``local_drafts`` (created by
:func:`modules.run_store.schema._migrate_local_drafts`) with the outcome
(``applied_tests_pass`` / ``applied_tests_fail`` / ``edit_format`` /
``too_slow`` / ``no_diff``), the changed files, the seconds it took, the
generated test ids and the path of the stored unified diff. The ``UNIQUE(issue,
main_sha)`` constraint plus the ``running`` row written before the work starts
make sure the same issue and SHA is never drafted twice.

When a paid experiment for that issue starts later, :func:`handover_for_experiment`
finds a draft with ``applied_tests_pass`` or ``applied_tests_fail`` for the same
``main`` SHA - or one whose diff still applies cleanly to the current ``main``
(a draft on an old SHA that does not rebase is dropped and logged) - and
returns a ``Local draft (model-written, unverified)`` section with the diff and
the test result, so the paid coder fixes or finishes the draft instead of
starting from zero.

Everything is behind the flag ``NEXUS_LOCAL_DRAFTS`` (``0`` disables all of
it); the per-run seconds budget comes from ``NEXUS_LOCAL_DRAFT_SECONDS`` and
defaults to :data:`DEFAULT_DRAFT_SECONDS` (the per-call budgets inside the
worker already come from the measured rates in
:mod:`modules.local_model_rates`).
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ENV_ENABLED = "NEXUS_LOCAL_DRAFTS"
ENV_DRAFT_SECONDS = "NEXUS_LOCAL_DRAFT_SECONDS"
DEFAULT_DRAFT_SECONDS = 1800.0
DRAFT_BRANCH_PREFIX = "nexus-draft/"
LOCAL_DRAFT_HEADING = "Local draft (model-written, unverified)"
# Cap for the diff inside the handover section; the full diff stays on disk.
MAX_DRAFT_SECTION_DIFF_CHARS = 40000
DRAFTS_DIR_NAME = "local-drafts"
_GIT_TIMEOUT = 120.0
_TEST_TIMEOUT = 600.0

OUTCOME_RUNNING = "running"
OUTCOME_APPLIED_TESTS_PASS = "applied_tests_pass"
OUTCOME_APPLIED_TESTS_FAIL = "applied_tests_fail"
OUTCOME_EDIT_FORMAT = "edit_format"
OUTCOME_TOO_SLOW = "too_slow"
OUTCOME_NO_DIFF = "no_diff"
OUTCOME_ERROR = "error"
# Only these outcomes are worth handing to a paid start: a draft that produced a
# diff and a test verdict the paid coder can build on.
HANDOVER_OUTCOMES = (OUTCOME_APPLIED_TESTS_PASS, OUTCOME_APPLIED_TESTS_FAIL)

# Single-flight: never more than one llama job from drafts at a time.
_draft_lock = threading.Lock()
_draft_thread: threading.Thread | None = None


def enabled() -> bool:
    """Whether local drafts are on; ``NEXUS_LOCAL_DRAFTS=0`` turns them off."""
    return (os.environ.get(ENV_ENABLED) or "").strip().lower() not in {"0", "false", "off", "no"}


def draft_seconds_budget() -> float:
    """Seconds budget for one draft run (``NEXUS_LOCAL_DRAFT_SECONDS``, default 1800)."""
    raw = (os.environ.get(ENV_DRAFT_SECONDS) or "").strip()
    if raw:
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return DEFAULT_DRAFT_SECONDS


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _connect(db: Any) -> sqlite3.Connection:
    """A connection to *db* (a path or an existing connection).

    A path gets a fresh connection (the draft runs on its own thread); an
    existing connection is reused as-is.
    """
    if isinstance(db, sqlite3.Connection):
        return db
    return sqlite3.connect(str(db), check_same_thread=False)


def _db_path(db: Any) -> str:
    if isinstance(db, (str, Path)):
        return str(db)
    if isinstance(db, sqlite3.Connection):
        for row in db.execute("PRAGMA database_list").fetchall():
            if row[1] == "main" and row[2] and row[2] != ":memory:":
                return str(row[2])
    return ""


def _ensure_table(conn: sqlite3.Connection) -> None:
    from modules.run_store.schema import _migrate_local_drafts

    _migrate_local_drafts(conn)


def diffs_dir(db_path: str) -> Path:
    """Where draft diffs live: next to the database, never inside the repo."""
    return Path(db_path).parent / DRAFTS_DIR_NAME


def has_draft(issue: int, main_sha: str, db: Any) -> bool:
    """Whether any draft row (running or finished) exists for (issue, main_sha)."""
    try:
        conn = _connect(db)
        try:
            _ensure_table(conn)
            row = conn.execute(
                "SELECT 1 FROM local_drafts WHERE issue = ? AND main_sha = ? LIMIT 1",
                (int(issue), str(main_sha)),
            ).fetchone()
            return row is not None
        finally:
            if conn is not db:
                conn.close()
    except sqlite3.Error:
        return False


def _load_json_list(raw: Any) -> list[str]:
    if not raw:
        return []
    try:
        value = json.loads(str(raw))
    except (TypeError, ValueError):
        return []
    return [str(item) for item in value] if isinstance(value, list) else []


def list_drafts(limit: int = 20, *, db_path: str) -> list[dict[str, Any]]:
    """Up to *limit* draft rows, newest first; a missing table means none."""
    if limit <= 0:
        return []
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        _ensure_table(conn)
        rows = conn.execute(
            "SELECT * FROM local_drafts ORDER BY created_at DESC, id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()
    result: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["changed_files"] = _load_json_list(item.pop("changed_files_json", None))
        item["test_ids"] = _load_json_list(item.pop("test_ids_json", None))
        result.append(item)
    return result


def _git(repo: str, args: list[str], *, check: bool = True, timeout: float = _GIT_TIMEOUT) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True,
        timeout=timeout, check=check,
    )


def _create_worktree(repo_root: str, branch: str, main_sha: str) -> str:
    """A temporary worktree on ``branch`` at *main_sha*; the caller removes it."""
    path = tempfile.mkdtemp(prefix="nexus-draft-")
    _git(repo_root, ["branch", "-D", branch], check=False)
    _git(repo_root, ["worktree", "add", "--force", "-b", branch, path, main_sha])
    return path


def _remove_worktree(repo_root: str, branch: str, path: str) -> None:
    """Remove the throwaway worktree and its draft branch; never raises."""
    try:
        _git(repo_root, ["worktree", "remove", "--force", "--force", path], check=False)
        _git(repo_root, ["branch", "-D", branch], check=False)
        _git(repo_root, ["worktree", "prune"], check=False)
    except (OSError, subprocess.SubprocessError):
        logger.warning("local_draft: could not remove worktree %s", path, exc_info=True)


def _changed_paths(worktree: str) -> list[str]:
    out = _git(worktree, ["status", "--porcelain=v1", "-z", "--untracked-files=all"]).stdout
    paths: list[str] = []
    for entry in out.split("\0"):
        if entry:
            paths.append(entry[3:])
    return sorted(dict.fromkeys(paths))


def _worktree_diff(worktree: str) -> str:
    _git(worktree, ["add", "-A"])
    return _git(worktree, ["diff", "--cached", "HEAD"]).stdout


def _run_draft_tests(worktree: str, test_ids: tuple[str, ...], timeout: float) -> str | None:
    """Run the generated tests (or, without any, the repo suite) in *worktree*.

    Returns ``None`` when everything passed, else a short failure description.
    """
    from modules.local_coding_worker import run_named_tests_detail

    if test_ids:
        error, _failures = run_named_tests_detail(worktree, list(test_ids), min(timeout, _TEST_TIMEOUT))
        return error
    limit = min(timeout, _TEST_TIMEOUT)
    try:
        done = subprocess.run(
            ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
            cwd=worktree, capture_output=True, text=True, timeout=max(1.0, limit),
        )
    except subprocess.TimeoutExpired:
        return f"test suite timed out after {limit:g}s"
    if done.returncode == 0:
        return None
    return f"test suite exited {done.returncode}:\n{(done.stdout + done.stderr).strip()[-1500:]}"


def _no_free_tier(_prompt: str) -> None:
    """Planner fallback that never calls a model: the draft is local-only."""
    return None


def _default_worker_factory(client: Any) -> Any:
    from modules.local_coding_worker import LocalCodingWorker

    return LocalCodingWorker(
        client=client, split_tasks=False, planner=_no_free_tier, test_first=True, samples=1,
    )


class _DraftLogger:
    """An experiment logger that only writes log lines (no DB)."""

    def _record(self, _phase: str, event: str, message: str = "", **fields: Any) -> None:
        logger.info("local_draft: %s %s %s", event, message, fields or "")

    info = warning = error = _record


def _classify_outcome(result: Any, worker: Any, changed: list[str]) -> tuple[str, tuple[str, ...]]:
    """Map a finished worker run to a terminal outcome and the test ids.

    An empty outcome means the test run decides between ``applied_tests_pass``
    and ``applied_tests_fail``.
    """
    from modules.local_coding_worker import local_not_called_reason
    from modules.no_changes_cause import EDIT_FORMAT, classify

    error = None if getattr(result, "success", False) else str(
        getattr(result, "error", None) or "local worker did not succeed"
    )
    tests = tuple(getattr(worker, "generated_tests", ()) or ())
    if local_not_called_reason(error) or getattr(result, "timed_out", False):
        return OUTCOME_TOO_SLOW, tests
    if error and classify(error, []) == EDIT_FORMAT:
        return OUTCOME_EDIT_FORMAT, tests
    if not changed:
        return OUTCOME_NO_DIFF, tests
    return "", tests


def _run_draft(*, issue: int, title: str, body: str, main_sha: str, db_path: str,
               repo_root: str, client: Any, worker_factory: Any) -> None:
    from modules.experiment_service.prompts import _build_direct_implementation_prompt

    branch = f"{DRAFT_BRANCH_PREFIX}{issue}"
    conn = sqlite3.connect(db_path, check_same_thread=False)
    started = time.monotonic()
    worktree: str | None = None
    root = str(repo_root or os.getcwd())
    try:
        _ensure_table(conn)
        if conn.execute(
            "SELECT 1 FROM local_drafts WHERE issue = ? AND main_sha = ? LIMIT 1",
            (issue, main_sha),
        ).fetchone():
            logger.info("local_draft: issue #%s already has a draft for %s", issue, main_sha[:12])
            return
        with conn:
            conn.execute(
                "INSERT INTO local_drafts (issue, main_sha, outcome, created_at) VALUES (?, ?, ?, ?)",
                (issue, main_sha, OUTCOME_RUNNING, _utcnow().isoformat()),
            )
        worktree = _create_worktree(root, branch, main_sha)
        task = _build_direct_implementation_prompt(f"GitHub Issue #{issue}: {title}\n\n{body}")
        worker = (worker_factory or _default_worker_factory)(client)
        budget = draft_seconds_budget()
        logger.info("local_draft: drafting issue #%s on %s (budget %.0fs, worktree %s)",
                    issue, main_sha[:12], budget, worktree)
        result = worker.run(
            task=task, working_dir=worktree, sandbox="workspace-write",
            timeout_seconds=budget, experiment_logger=_DraftLogger(), phase="local_draft",
        )
        changed = _changed_paths(worktree)
        outcome, tests = _classify_outcome(result, worker, changed)
        diff_path: str | None = None
        if outcome == "":
            error = _run_draft_tests(worktree, tests, max(1.0, budget - (time.monotonic() - started)))
            outcome = OUTCOME_APPLIED_TESTS_PASS if error is None else OUTCOME_APPLIED_TESTS_FAIL
        if changed and outcome in (OUTCOME_APPLIED_TESTS_PASS, OUTCOME_APPLIED_TESTS_FAIL):
            diff = _worktree_diff(worktree)
            if diff.strip():
                target = diffs_dir(db_path)
                target.mkdir(parents=True, exist_ok=True)
                diff_path = str(target / f"issue-{issue}-{main_sha[:12]}.diff")
                Path(diff_path).write_text(diff, encoding="utf-8")
            else:
                outcome = OUTCOME_NO_DIFF
        seconds = time.monotonic() - started
        with conn:
            conn.execute(
                "UPDATE local_drafts SET outcome = ?, changed_files_json = ?, seconds = ?, "
                "test_ids_json = ?, diff_path = ?, finished_at = ? WHERE issue = ? AND main_sha = ?",
                (outcome, json.dumps(changed), seconds, json.dumps(list(tests)), diff_path,
                 _utcnow().isoformat(), issue, main_sha),
            )
        logger.info(
            "local_draft: issue #%s on %s ended %s in %.0fs (%d file(s), %d test(s))",
            issue, main_sha[:12], outcome, seconds, len(changed), len(tests),
        )
    except Exception as exc:  # noqa: BLE001 - a failed draft is data, not a crash
        logger.exception("local_draft: draft for issue #%s failed: %s", issue, exc)
        try:
            with conn:
                conn.execute(
                    "UPDATE local_drafts SET outcome = ?, finished_at = ? WHERE issue = ? AND main_sha = ?",
                    (OUTCOME_ERROR, _utcnow().isoformat(), issue, main_sha),
                )
        except sqlite3.Error:
            pass
    finally:
        if worktree:
            _remove_worktree(root, branch, worktree)
        conn.close()


def _run_draft_guarded(**kwargs: Any) -> None:
    try:
        _run_draft(**kwargs)
    finally:
        _draft_lock.release()


def draft_next(candidate: Any, main_sha: str, db: Any, *, repo_root: str | None = None,
               client: Any = None, worker_factory: Any = None) -> bool:
    """Start a background local draft of *candidate* on *main_sha*, if allowed.

    Returns ``True`` when a draft was started. Never starts a second draft while
    one runs (single-flight lock), never drafts the same (issue, main_sha) twice
    and does nothing at all when ``NEXUS_LOCAL_DRAFTS=0``. Nothing is sent to
    GitHub and nothing counts against the budget.
    """
    global _draft_thread
    if not enabled():
        return False
    if not main_sha:
        return False
    try:
        issue = int(str(getattr(candidate, "ref", "")))
    except (TypeError, ValueError):
        return False
    if issue <= 0:
        return False
    db_path = _db_path(db)
    if not db_path:
        return False
    if has_draft(issue, str(main_sha), db_path):
        return False
    if not _draft_lock.acquire(blocking=False):
        logger.info("local_draft: a draft is already running; skipping issue #%s", issue)
        return False
    if client is None:
        from modules.llama_cpp_client import LlamaCppClient

        client = LlamaCppClient()
    body = str((getattr(candidate, "payload", None) or {}).get("body") or "")
    title = str(getattr(candidate, "title", "") or f"Issue #{issue}")
    thread = threading.Thread(
        target=_run_draft_guarded,
        kwargs={
            "issue": issue, "title": title, "body": body, "main_sha": str(main_sha),
            "db_path": db_path, "repo_root": str(repo_root or os.getcwd()),
            "client": client, "worker_factory": worker_factory,
        },
        daemon=True, name=f"nexus-draft-{issue}",
    )
    _draft_thread = thread
    thread.start()
    return True


def wait_idle(timeout: float | None = None) -> None:
    """Wait for the running draft thread (test helper); the lock is the real guard."""
    thread = _draft_thread
    if thread is not None:
        thread.join(timeout)


def _rebases_cleanly(diff_path: str, main_sha: str, repo_root: str) -> bool:
    """Whether the stored diff still applies to *main_sha* (``git apply --check``)."""
    path = Path(diff_path)
    if not path.is_file():
        return False
    worktree: str | None = None
    try:
        worktree = tempfile.mkdtemp(prefix="nexus-draft-check-")
        _git(repo_root, ["worktree", "add", "--detach", worktree, main_sha])
        done = _git(worktree, ["apply", "--check", str(path)], check=False)
        return done.returncode == 0
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("local_draft: rebase check failed for %s: %s", diff_path, exc)
        return False
    finally:
        if worktree:
            try:
                _git(repo_root, ["worktree", "remove", "--force", "--force", worktree], check=False)
                _git(repo_root, ["worktree", "prune"], check=False)
            except (OSError, subprocess.SubprocessError):
                pass


def draft_for_handover(issue: int, main_sha: str, *, db_path: str, repo_root: str | None = None) -> dict[str, Any] | None:
    """The newest usable draft row for *issue*: same *main_sha*, or one that rebases.

    A draft on an older SHA whose diff no longer applies cleanly to *main_sha*
    is dropped and logged. Only ``applied_tests_pass`` / ``applied_tests_fail``
    rows qualify.
    """
    try:
        rows = list_drafts(100, db_path=db_path)
    except sqlite3.Error:
        return None
    candidates = [
        row for row in rows
        if int(row["issue"]) == int(issue) and row["outcome"] in HANDOVER_OUTCOMES
    ]
    for row in candidates:  # newest first
        if str(row["main_sha"]) == str(main_sha):
            return row
        diff_path = str(row.get("diff_path") or "")
        if diff_path and _rebases_cleanly(diff_path, main_sha, str(repo_root or os.getcwd())):
            marked = dict(row)
            marked["rebased"] = True
            return marked
        logger.info(
            "local_draft: dropping draft of issue #%s from %s: does not rebase onto %s",
            issue, str(row["main_sha"])[:12], str(main_sha)[:12],
        )
    return None


def local_draft_section(row: dict[str, Any]) -> str:
    """The ``Local draft (model-written, unverified)`` handover section for *row*."""
    diff = ""
    diff_path = str(row.get("diff_path") or "")
    if diff_path:
        try:
            diff = Path(diff_path).read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            diff = ""
    if len(diff) > MAX_DRAFT_SECTION_DIFF_CHARS:
        diff = diff[: MAX_DRAFT_SECTION_DIFF_CHARS - 3] + "\n..."
    tests = "\n".join(f"- {test_id}" for test_id in row.get("test_ids") or [])
    rebased = " (rebased cleanly onto the current main)" if row.get("rebased") else ""
    return (
        f"{LOCAL_DRAFT_HEADING}\n"
        f"On a budget-exhausted tick the local model drafted this issue on main "
        f"`{str(row['main_sha'])[:12]}`{rebased}: outcome `{row['outcome']}`, "
        f"{float(row.get('seconds') or 0):.0f}s, {len(row.get('changed_files') or [])} file(s) changed. "
        "The draft is NOT in the working tree and is unverified: fix or finish it "
        "instead of starting from zero."
        + (f"\nGenerated tests that failed on the base tree:\n{tests}" if tests else "")
        + (f"\n\n```diff\n{diff}\n```" if diff else "")
    )


def with_local_draft(task: str, section: str | None) -> str:
    """*task* followed by the draft section, unchanged when there is none."""
    return f"{task}\n\n{section}" if section else task


def handover_for_experiment(experiment: Any, *, db_path: str, repo_root: str | None = None) -> str:
    """The draft handover section for a paid experiment start; ``""`` when none.

    The issue comes from ``source_type == 'issue'`` / ``source_id`` (or a
    ``GitHub Issue #N`` mark in the goal); the main SHA from the local ``main``
    ref, falling back to the experiment's base commit.
    """
    if not enabled():
        return ""
    issue: int | None = None
    if str(getattr(experiment, "source_type", "") or "") == "issue" and str(
        getattr(experiment, "source_id", "") or ""
    ).isdigit():
        issue = int(str(experiment.source_id))
    else:
        match = re.search(r"GitHub Issue #(\d+)", str(getattr(experiment, "goal", "") or ""))
        if match:
            issue = int(match.group(1))
    if issue is None:
        return ""
    root = str(repo_root or os.getcwd())
    main_sha = None
    try:
        from modules.gate_preflight import main_sha as _main_sha

        main_sha = _main_sha(root)
    except Exception:  # noqa: BLE001 - the base commit is the fallback
        main_sha = None
    if not main_sha:
        main_sha = str(getattr(experiment, "base_commit_sha", "") or "")
    if not main_sha:
        return ""
    row = draft_for_handover(issue, main_sha, db_path=db_path, repo_root=root)
    if row is None:
        return ""
    return local_draft_section(row)
