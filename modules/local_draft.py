"""Free local drafts of open issues on budget-exhausted ticks (#815).

When a tick records ``budget_exhausted`` (or ``providers_cooling_down``) no paid
start is left, so the local model is idle. This module lets it spend that time
for free: :func:`draft_next` takes the top open issue that has no draft for the
current ``main`` SHA yet and runs test-first plus
:class:`~modules.local_coding_worker.LocalCodingWorker` (``test_first=True``)
in a throwaway worktree on the branch ``nexus-draft/<issue>``. Nothing goes to
GitHub and nothing counts against the daily budget.

Durable lifecycle: the claim is a ``running`` row in the run_store table
``local_drafts`` written inside one ``BEGIN IMMEDIATE`` transaction, carrying a
``claim_token`` plus the owner's host/pid/process-start-ticks and a lease
deadline. That row is the cross-process single-flight lock (never more than one
llama job from drafts) and the dedup record (``UNIQUE(issue, main_sha)``) at the
same time; only the attempt holding the token may update the row. The oneshot
tick waits for the draft thread in ``nexus_tick._wait_for_experiments``, so the
deployed tick does not exit mid-draft; if the process is killed anyway,
:func:`recover_interrupted_drafts` (called at tick start) marks the orphaned
``running`` row ``interrupted`` and removes its recorded worktree.

Each run stores one row with the outcome (``applied_tests_pass`` /
``applied_tests_fail`` / ``edit_format`` / ``too_slow`` / ``no_diff``), the
changed files, the seconds it took, the generated test ids and the path of the
stored unified diff. The seconds budget is derived from the measured rates in
:mod:`modules.local_model_rates` (default 1800 s, ``NEXUS_LOCAL_DRAFT_SECONDS``
overrides) and enforced as one deadline across the whole draft - worker and
test run alike; a run that crosses it is recorded as ``too_slow``.

The draft worker runs behind the same protections as experiment workers:
:class:`~modules.checkout_guard.GuardedWorker` (prompt hint plus before/after
checkout check) and ``restrict_experiment_worker`` subprocess restrictions, and
the generated tests execute in a subprocess with a scrubbed verification
environment that never inherits service credentials.

When a paid experiment for that issue starts later,
:func:`handover_for_experiment` finds a draft with ``applied_tests_pass`` or
``applied_tests_fail`` for the same ``main`` SHA - or one whose diff still
applies cleanly to the current ``main`` (a draft on an old SHA that does not
rebase is dropped and logged) - and returns a
``Local draft (model-written, unverified)`` section with the diff and the test
result, so the paid coder fixes or finishes the draft instead of starting from
zero.

Home-GPU fallback for refused drafts (#1138): when the local model was never
called (admission refusal ``local_too_slow`` / ``context_too_small``, stored in
the nullable ``reason`` column; a deadline overrun stores ``deadline``) and the
home-GPU worker counts as active, the same draft prompt is queued as a
``code_draft`` job through :mod:`modules.home_gpu_batch_lane` and the row
becomes ``queued_home_gpu`` with the job id. A later tick collects the answer
via :func:`collect_home_gpu_drafts`: the diff is applied in a fresh worktree on
the same ``main_sha``, the generated tests run, and the row ends
``applied_tests_pass`` / ``applied_tests_fail`` / ``no_diff``. An answer whose
affected files have moved on on ``main`` is dropped, and when no answer
arrives within six hours (or the PC counts as off) the row falls back to
``too_slow`` with its reason - the (issue, main_sha) pair is never retried.
Only repository code goes to the PC: the lane's payload checks apply unchanged.

Everything is behind the flag ``NEXUS_LOCAL_DRAFTS`` (``0`` disables all of
it).
"""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ENV_ENABLED = "NEXUS_LOCAL_DRAFTS"
ENV_DRAFT_SECONDS = "NEXUS_LOCAL_DRAFT_SECONDS"
DEFAULT_DRAFT_SECONDS = 1800.0
# Lower bound for a rate-derived budget: below this a draft cannot even finish one
# patch round, so the default is used instead of a meaningless few seconds.
MIN_DRAFT_SECONDS = 300.0
# Rough output volume a draft is expected to generate (a few patch rounds at
# max_tokens); divided by the measured generation rate it gives the budget.
DRAFT_EXPECTED_OUTPUT_TOKENS = 6 * 4096
DRAFT_BRANCH_PREFIX = "nexus-draft/"
DRAFT_THREAD_PREFIX = "nexus-draft-"
WORKTREE_PREFIX = "nexus-draft-wt-"
LOCAL_DRAFT_HEADING = "Local draft (model-written, unverified)"
# Cap for the diff inside the handover section; the full diff stays on disk.
MAX_DRAFT_SECTION_DIFF_CHARS = 40000
DRAFTS_DIR_NAME = "local-drafts"
_GIT_TIMEOUT = 120.0
_TEST_TIMEOUT = 600.0
# Slack on top of the run budget before a running row's lease is considered stale.
_LEASE_SLACK_SECONDS = _TEST_TIMEOUT + 900.0
_BUSY_TIMEOUT_MS = 30000

OUTCOME_RUNNING = "running"
OUTCOME_INTERRUPTED = "interrupted"
OUTCOME_APPLIED_TESTS_PASS = "applied_tests_pass"
OUTCOME_APPLIED_TESTS_FAIL = "applied_tests_fail"
OUTCOME_EDIT_FORMAT = "edit_format"
OUTCOME_TOO_SLOW = "too_slow"
OUTCOME_NO_DIFF = "no_diff"
OUTCOME_ERROR = "error"
OUTCOME_QUEUED_HOME_GPU = "queued_home_gpu"
# Only these outcomes are worth handing to a paid start: a draft that produced a
# diff and a test verdict the paid coder can build on.
HANDOVER_OUTCOMES = (OUTCOME_APPLIED_TESTS_PASS, OUTCOME_APPLIED_TESTS_FAIL)

# Why the local model never produced a draft (#1138), stored in ``reason``.
REASON_LOCAL_TOO_SLOW = "local_too_slow"
REASON_CONTEXT_TOO_SMALL = "context_too_small"
REASON_DEADLINE = "deadline"

# Home-GPU fallback lane (#1138): the refused draft prompt goes to the PC as a
# ``code_draft`` job; the answer is collected on a later tick.
HOME_GPU_DRAFT_KIND = "code_draft"
HOME_GPU_MAX_TOKENS = 4096
# How long a queued draft waits for the PC's answer before falling back to
# ``too_slow``; matches the lane job deadline (``home_gpu_jobs.DEFAULT_DEADLINE_S``).
HOME_GPU_ANSWER_WINDOW_S = 6 * 3600

# Process-local fast path on top of the database claim: never more than one
# llama job from drafts in this process, even before the claim round-trip.
_draft_lock = threading.Lock()
_draft_thread: threading.Thread | None = None


def enabled() -> bool:
    """Whether local drafts are on; ``NEXUS_LOCAL_DRAFTS=0`` turns them off."""
    return (os.environ.get(ENV_ENABLED) or "").strip().lower() not in {"0", "false", "off", "no"}


def draft_seconds_budget(rates_path: str | Path | None = None) -> float:
    """Seconds budget for one whole draft run.

    ``NEXUS_LOCAL_DRAFT_SECONDS`` wins when set; otherwise the budget is
    derived from the measured generation rate in :mod:`modules.local_model_rates`
    (expected output tokens / tokens-per-second, clamped to
    [``MIN_DRAFT_SECONDS``, ``DEFAULT_DRAFT_SECONDS``]); without a measured rate
    the default 1800 s applies.
    """
    raw = (os.environ.get(ENV_DRAFT_SECONDS) or "").strip()
    if raw:
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    generation_tps = None
    try:
        from modules.local_model_rates import LocalModelRates

        generation_tps = LocalModelRates(rates_path).medians()[1]
    except Exception:  # noqa: BLE001 - a missing rates file means the default
        generation_tps = None
    if generation_tps and generation_tps > 0:
        derived = DRAFT_EXPECTED_OUTPUT_TOKENS / float(generation_tps)
        return max(MIN_DRAFT_SECONDS, min(DEFAULT_DRAFT_SECONDS, derived))
    return DEFAULT_DRAFT_SECONDS


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.isoformat()


def _connect(db: Any) -> sqlite3.Connection:
    """A connection to *db* (a path or an existing connection).

    A path gets a fresh connection (the draft runs on its own thread); an
    existing connection is reused as-is.
    """
    if isinstance(db, sqlite3.Connection):
        return db
    return sqlite3.connect(str(db), check_same_thread=False)


def _connect_write(db_path: str) -> sqlite3.Connection:
    """A connection for claims/updates: autocommit, row access by name, busy-tolerant."""
    conn = sqlite3.connect(str(db_path), timeout=_BUSY_TIMEOUT_MS / 1000)
    conn.isolation_level = None
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
    return conn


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


def _ensure_handovers_table(conn: sqlite3.Connection) -> None:
    from modules.run_store.schema import _migrate_local_draft_handovers

    _migrate_local_draft_handovers(conn)


def record_handover(db_path: str, experiment_id: str, issue: int, row: dict[str, Any]) -> bool:
    """Record that experiment *experiment_id* got the local draft *row* (#1104).

    Opens its own write connection and runs the ``INSERT OR IGNORE`` inside
    ``with conn:``, so the row is committed on success and rolled back on
    error - a connection opened afterwards must see it (the #1116 blocker was
    a handover row that was never committed). Idempotent:
    ``UNIQUE(experiment_id, draft_id)`` makes a repeated handover of the same
    draft to the same experiment write nothing. Returns ``True`` when a row
    was written; every sqlite error (missing directory, locked or corrupt
    database) is logged and returns ``False`` - recording must never fail a
    run. Called by :func:`handover_for_experiment` for every non-empty
    section (#1104 part b).
    """
    conn: sqlite3.Connection | None = None
    try:
        conn = _connect_write(db_path)
        _ensure_handovers_table(conn)
        with conn:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO local_draft_handovers "
                "(experiment_id, issue, draft_id, draft_outcome, main_sha, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    str(experiment_id),
                    int(issue),
                    int(row["id"]),
                    str(row.get("outcome") or ""),
                    str(row.get("main_sha") or ""),
                    _iso(_utcnow()),
                ),
            )
        return cursor.rowcount > 0
    except sqlite3.Error:
        logger.warning(
            "local_draft: failed to record handover of draft %s to experiment %s",
            row.get("id") if isinstance(row, dict) else "?", experiment_id, exc_info=True,
        )
        return False
    finally:
        if conn is not None:
            conn.close()


def diffs_dir(db_path: str) -> Path:
    """Where draft diffs live: next to the database, never inside the repo."""
    return Path(db_path).resolve().parent / DRAFTS_DIR_NAME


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


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["changed_files"] = _load_json_list(item.pop("changed_files_json", None))
    item["test_ids"] = _load_json_list(item.pop("test_ids_json", None))
    return item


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
    return [_row_to_dict(row) for row in rows]


def _git(repo: str, args: list[str], *, check: bool = True, timeout: float = _GIT_TIMEOUT) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True,
        timeout=timeout, check=check,
    )


def _create_worktree(repo_root: str, branch: str, main_sha: str) -> str:
    """A temporary worktree on ``branch`` at *main_sha*; the caller removes it."""
    path = tempfile.mkdtemp(prefix=WORKTREE_PREFIX)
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


# ---- bounded, scrubbed test execution ----------------------------------------


def _draft_test_env(tmp: str) -> dict[str, str]:
    """Environment for the draft's test subprocess: the verification env, which
    strips every secret-shaped variable (no service credentials reach model-
    written test code) and points the database at a throwaway file."""
    from modules.verification_env import build_verification_test_env

    env = build_verification_test_env()
    # The tests must never write the production database.
    env["AGENT_DB_PATH"] = str(Path(tmp) / "agent.db")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_bounded(cmd: list[str], cwd: str, env: dict[str, str], timeout: float) -> tuple[int | None, str]:
    """``(returncode, output)``; ``returncode`` is ``None`` after a timeout (group killed)."""
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=timeout)
        return proc.returncode, out or ""
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        out, _ = proc.communicate()
        return None, out or ""


def _run_draft_tests(worktree: str, test_ids: tuple[str, ...], timeout: float) -> tuple[str | None, bool]:
    """Run the generated tests (or, without any, the repo suite) in *worktree*.

    Returns ``(error, timed_out)``: ``error`` is ``None`` when everything passed.
    The subprocess runs under ``restrict_experiment_worker`` (no-new-privs) with
    the scrubbed :func:`_draft_test_env`, so model-written test code never sees
    service credentials.
    """
    from modules.coding_worker import restrict_experiment_worker, worker_command

    if timeout <= 0:
        return "draft deadline already reached before the test run", True
    with tempfile.TemporaryDirectory(prefix="nexus-draft-tests-") as tmp:
        env = _draft_test_env(tmp)
        pytest_tests = [t for t in test_ids if "::" in t or t.endswith(".py")]
        unittest_tests = [t for t in test_ids if t not in pytest_tests]
        commands: list[list[str]] = []
        if pytest_tests:
            commands.append([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *pytest_tests])
        if unittest_tests:
            commands.append([sys.executable, "-B", "-m", "unittest", "-q", *unittest_tests])
        if not commands:
            commands.append([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"])
        limit = min(timeout, _TEST_TIMEOUT)
        with restrict_experiment_worker():
            for command in commands:
                code, output = _run_bounded(worker_command(command), worktree, env, limit)
                if code is None:
                    return f"tests timed out after {limit:g}s", True
                if code != 0:
                    return f"test runner exited {code}:\n{output.strip()[-1500:]}", False
        return None, False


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


def _classify_outcome(result: Any, worker: Any, changed: list[str], *,
                      deadline_exceeded: bool = False) -> tuple[str, tuple[str, ...], str | None]:
    """Map a finished worker run to a terminal outcome, the test ids and the reason.

    An empty outcome means the test run decides between ``applied_tests_pass``
    and ``applied_tests_fail``. Only changes outside the generated test file
    count as an applied implementation: the worker installs its test-first file
    before coding and rolls back rejected patches, so an exhausted attempt can
    leave only the generated test behind - that is ``no_diff``, not a failing
    patch. The reason is set only for ``too_slow``: ``deadline`` when the run
    crossed its budget (or timed out), otherwise the admission refusal
    (``local_too_slow`` / ``context_too_small``) that kept the local model from
    being called at all (#1138).
    """
    from modules.local_coding_worker import local_not_called_reason
    from modules.no_changes_cause import EDIT_FORMAT, classify

    error = None if getattr(result, "success", False) else str(
        getattr(result, "error", None) or "local worker did not succeed"
    )
    tests = tuple(getattr(worker, "generated_tests", ()) or ())
    generated_file = getattr(worker, "generated_test_file", None)
    generated = {str(generated_file)} if generated_file else set()
    implementation_changed = [path for path in changed if path not in generated]
    if deadline_exceeded or getattr(result, "timed_out", False):
        return OUTCOME_TOO_SLOW, tests, REASON_DEADLINE
    not_called = local_not_called_reason(error)
    if not_called:
        return OUTCOME_TOO_SLOW, tests, not_called
    if error and classify(error, []) == EDIT_FORMAT:
        return OUTCOME_EDIT_FORMAT, tests, None
    if not implementation_changed:
        return OUTCOME_NO_DIFF, tests, None
    return "", tests, None


# ---- atomic claim / single-flight ---------------------------------------------


def _mark_interrupted(conn: sqlite3.Connection, claim_token: Any) -> None:
    """Mark a running row whose owner is provably dead as ``interrupted``."""
    now = _iso(_utcnow())
    try:
        conn.execute(
            "UPDATE local_drafts SET outcome = ?, finished_at = ? "
            "WHERE claim_token = ? AND outcome = ?",
            (OUTCOME_INTERRUPTED, now, claim_token, OUTCOME_RUNNING),
        )
    except sqlite3.IntegrityError:
        # A table created before 'interrupted' existed rejects the new value.
        conn.execute(
            "UPDATE local_drafts SET outcome = ?, finished_at = ? "
            "WHERE claim_token = ? AND outcome = ?",
            (OUTCOME_ERROR, now, claim_token, OUTCOME_RUNNING),
        )


def _claim_draft(conn: sqlite3.Connection, *, issue: int, main_sha: str,
                 lease_seconds: float) -> tuple[str, list[tuple[str, str]]] | None:
    """Atomically claim the single draft slot for (issue, main_sha).

    Returns ``(claim_token, orphans)`` - *orphans* pairs ``(branch, worktree)``
    of stale running rows this claim reclaimed - or ``None`` when the (issue,
    main_sha) already has a row (never drafted twice) or another draft holds a
    live slot (never more than one llama job). ``BEGIN IMMEDIATE`` takes the
    write lock before reading, so two processes can never both claim.
    """
    from modules.local_shadow_replay import _owner_is_dead, _process_started

    token = _new_token()
    host, pid = socket.gethostname(), os.getpid()
    started = _process_started(pid)
    now = _utcnow()
    deadline = _iso(now + timedelta(seconds=lease_seconds))
    conn.execute("BEGIN IMMEDIATE")
    try:
        if conn.execute(
            "SELECT 1 FROM local_drafts WHERE issue = ? AND main_sha = ? LIMIT 1",
            (issue, main_sha),
        ).fetchone():
            conn.execute("COMMIT")
            return None
        orphans: list[tuple[str, str]] = []
        rows = conn.execute(
            "SELECT issue, claim_token, owner_host, owner_pid, owner_started, "
            "lease_expires_at, worktree_path FROM local_drafts WHERE outcome = ?",
            (OUTCOME_RUNNING,),
        ).fetchall()
        for row in rows:
            lease = str(row["lease_expires_at"] or "")
            expired = not lease or lease <= _iso(now)
            if started is None:
                dead = expired
            else:
                dead = _owner_is_dead(
                    str(row["owner_host"] or ""), int(row["owner_pid"] or 0),
                    str(row["owner_started"] or ""),
                )
            if expired and dead:
                _mark_interrupted(conn, row["claim_token"])
                if row["worktree_path"]:
                    orphans.append((f"{DRAFT_BRANCH_PREFIX}{row['issue']}", str(row["worktree_path"])))
            else:
                # A live slot (unexpired lease or a provably alive owner).
                conn.execute("COMMIT")
                return None
        conn.execute(
            "INSERT INTO local_drafts (issue, main_sha, outcome, created_at, claim_token, "
            "owner_host, owner_pid, owner_started, lease_expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (issue, main_sha, OUTCOME_RUNNING, _iso(now), token, host, pid, started or "", deadline),
        )
        conn.execute("COMMIT")
        return token, orphans
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _new_token() -> str:
    import uuid

    return uuid.uuid4().hex


def _abort_claim(db_path: str, issue: int, main_sha: str, token: str) -> None:
    """Remove a claim whose startup failed, so a later attempt can start."""
    conn = _connect_write(db_path)
    try:
        _ensure_table(conn)
        conn.execute(
            "DELETE FROM local_drafts WHERE issue = ? AND main_sha = ? AND claim_token = ? "
            "AND outcome = ?",
            (issue, main_sha, token, OUTCOME_RUNNING),
        )
    finally:
        conn.close()


def recover_interrupted_drafts(db_path: str, repo_root: str | None = None) -> list[dict[str, Any]]:
    """Mark ``running`` rows of provably dead owners ``interrupted`` and remove
    their recorded worktrees; returns the reaped ``{issue, main_sha}`` entries.

    Called at tick start, so a tick killed mid-draft (or a crashed worker) never
    leaves a permanent ``running`` row or a leaked worktree behind.
    """
    if not enabled():
        return []
    from modules.local_shadow_replay import _owner_is_dead, _process_started

    started = _process_started(os.getpid())
    now = _utcnow()
    conn = _connect_write(db_path)
    reaped: list[dict[str, Any]] = []
    try:
        _ensure_table(conn)
        rows = conn.execute(
            "SELECT issue, main_sha, claim_token, owner_host, owner_pid, owner_started, "
            "lease_expires_at, worktree_path FROM local_drafts WHERE outcome = ?",
            (OUTCOME_RUNNING,),
        ).fetchall()
        for row in rows:
            lease = str(row["lease_expires_at"] or "")
            expired = not lease or lease <= _iso(now)
            dead = expired if started is None else _owner_is_dead(
                str(row["owner_host"] or ""), int(row["owner_pid"] or 0),
                str(row["owner_started"] or ""),
            )
            if expired and dead:
                _mark_interrupted(conn, row["claim_token"])
                reaped.append({
                    "issue": int(row["issue"]), "main_sha": str(row["main_sha"]),
                    "worktree_path": str(row["worktree_path"]) if row["worktree_path"] else None,
                })
    except sqlite3.Error:
        logger.warning("local_draft: could not scan for interrupted drafts", exc_info=True)
        return []
    finally:
        conn.close()
    root = str(repo_root or os.getcwd())
    for entry in reaped:
        worktree = entry.get("worktree_path")
        branch = f"{DRAFT_BRANCH_PREFIX}{entry['issue']}"
        if worktree:
            # Only ever remove a path this subsystem created.
            if Path(worktree).name.startswith(WORKTREE_PREFIX):
                _remove_worktree(root, branch, worktree)
            else:
                logger.warning("local_draft: refusing to remove unrecognized worktree %s", worktree)
        else:
            _git(root, ["branch", "-D", branch], check=False)
        logger.warning(
            "local_draft: draft of issue #%s @ %s was interrupted (owner dead); marked %s",
            entry["issue"], str(entry["main_sha"])[:12], OUTCOME_INTERRUPTED,
        )
    return reaped


# ---- collecting home-GPU answers on a later tick (#1138) -----------------------


def _parse_iso(value: Any) -> datetime | None:
    """Parse a stored ISO timestamp; ``None`` when missing or malformed."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def collect_home_gpu_drafts(db_path: str, *, repo_root: str | None = None,
                            mailbox_dir: str | None = None,
                            now: datetime | None = None) -> list[dict[str, Any]]:
    """Collect home-GPU answers for ``queued_home_gpu`` draft rows (#1138).

    Called on a later tick. For every queued row: when the PC's answer has
    arrived, its diff is applied in a fresh worktree on the row's ``main_sha``
    and the generated tests run - the row ends ``applied_tests_pass`` /
    ``applied_tests_fail`` / ``no_diff``. An answer whose affected files have
    moved on on ``main`` is dropped and the row falls back to ``too_slow`` with
    its reason. Without an answer the row keeps waiting until six hours have
    passed or the PC counts as off, then falls back to ``too_slow`` with its
    reason; the (issue, main_sha) pair is never retried - the row stays as the
    dedup record. Returns one entry per row that changed state. Never raises.
    """
    if not enabled():
        return []
    now = now or _utcnow()
    root = str(repo_root or os.getcwd())
    mailbox = mailbox_dir if mailbox_dir is not None else _home_gpu_mailbox_dir()
    try:
        conn = _connect_write(db_path)
    except sqlite3.Error:
        logger.warning("local_draft: could not open the run store for home-GPU collection",
                       exc_info=True)
        return []
    try:
        _ensure_table(conn)
        rows = conn.execute(
            "SELECT * FROM local_drafts WHERE outcome = ? ORDER BY created_at, id",
            (OUTCOME_QUEUED_HOME_GPU,),
        ).fetchall()
    except sqlite3.Error:
        logger.warning("local_draft: could not scan for queued home-GPU drafts", exc_info=True)
        return []
    finally:
        conn.close()
    results: list[dict[str, Any]] = []
    for row in rows:
        try:
            conn = _connect_write(db_path)
        except sqlite3.Error:
            logger.warning("local_draft: could not open the run store for issue #%s",
                           row["issue"], exc_info=True)
            continue
        try:
            entry = _collect_one_home_gpu_draft(
                conn, row, root=root, mailbox_dir=mailbox, now=now, db_path=db_path,
            )
            if entry is not None:
                results.append(entry)
        except Exception as exc:  # noqa: BLE001 - one bad row must not stop the others
            logger.warning(
                "local_draft: could not collect the home-GPU draft of issue #%s: %s",
                row["issue"], exc,
            )
        finally:
            conn.close()
    return results


def _collect_one_home_gpu_draft(conn: sqlite3.Connection, row: sqlite3.Row, *,
                                 root: str, mailbox_dir: str | None,
                                 now: datetime, db_path: str) -> dict[str, Any] | None:
    """Collect one queued row; see :func:`collect_home_gpu_drafts`."""
    from modules import home_gpu_batch_lane as lane

    issue = int(row["issue"])
    main_sha = str(row["main_sha"])
    job_id = str(row["home_gpu_job_id"] or "")
    reason = str(row["reason"] or "") or None
    entry: dict[str, Any] = {"issue": issue, "main_sha": main_sha, "job_id": job_id}

    def retire(outcome: str, *, changed: list[str] | None = None,
               seconds: float | None = None, diff_path: str | None = None,
               note: str = "") -> dict[str, Any] | None:
        """Write the terminal state, only while the row is still queued."""
        cursor = conn.execute(
            "UPDATE local_drafts SET outcome = ?, finished_at = ?, "
            "changed_files_json = COALESCE(?, changed_files_json), "
            "seconds = COALESCE(?, seconds), diff_path = COALESCE(?, diff_path) "
            "WHERE issue = ? AND main_sha = ? AND outcome = ?",
            (outcome, _iso(now),
             json.dumps(changed) if changed is not None else None,
             seconds, diff_path, issue, main_sha, OUTCOME_QUEUED_HOME_GPU),
        )
        if cursor.rowcount != 1:
            return None  # another collector finished the row first
        logger.info(
            "local_draft: home-GPU draft issue #%s @ %s -> %s%s (reason %s)",
            issue, main_sha[:12], outcome, f" ({note})" if note else "", reason or "?",
        )
        entry["outcome"] = outcome
        return entry

    if not job_id:
        return retire(OUTCOME_TOO_SLOW, note="has no job id")
    answer = None
    if mailbox_dir:
        try:
            answer = lane.find_answer(mailbox_dir, job_id)
        except Exception as exc:  # noqa: BLE001 - an unreadable outbox keeps waiting
            logger.warning("local_draft: could not read the home-GPU outbox for %s: %s", job_id, exc)
    if answer is None:
        queued_at = _parse_iso(row["home_gpu_queued_at"]) or _parse_iso(row["created_at"])
        waited = ((now - queued_at).total_seconds() if queued_at is not None
                  else float(HOME_GPU_ANSWER_WINDOW_S))
        if waited >= HOME_GPU_ANSWER_WINDOW_S:
            return retire(
                OUTCOME_TOO_SLOW,
                note=f"got no answer within {HOME_GPU_ANSWER_WINDOW_S // 3600}h",
            )
        if not mailbox_dir or not _home_gpu_worker_active(db_path, mailbox_dir, now):
            return retire(OUTCOME_TOO_SLOW, note="found the home-GPU lane inactive")
        return None  # still inside the window: a later tick collects the answer
    outcome, changed, seconds, diff_path, note = _apply_home_gpu_answer(
        row, answer, root=root, db_path=db_path,
    )
    return retire(outcome, changed=changed, seconds=seconds, diff_path=diff_path, note=note)


def _apply_home_gpu_answer(row: sqlite3.Row, answer: Any, *,
                           root: str, db_path: str
                           ) -> tuple[str, list[str] | None, float | None, str | None, str]:
    """Apply one collected answer in a fresh worktree on the row's ``main_sha``.

    Returns ``(outcome, changed, seconds, diff_path, note)``; ``changed``,
    ``seconds`` and ``diff_path`` are ``None`` when the row's stored values
    should be kept. The worktree is always removed before returning.
    """
    from modules.local_coding_worker import _response_patch
    from modules.local_edit_format import EditFormatError

    issue = int(row["issue"])
    main_sha = str(row["main_sha"])
    branch = f"{DRAFT_BRANCH_PREFIX}{issue}"
    worktree: str | None = None
    try:
        worktree = _create_worktree(root, branch, main_sha)
        try:
            patch = str(_response_patch(answer.answer, worktree, 30.0, None))
        except EditFormatError as exc:
            logger.info(
                "local_draft: home-GPU answer for issue #%s is not an applicable edit: %s",
                issue, exc,
            )
            return OUTCOME_NO_DIFF, None, None, None, "returned no applicable diff"
        if not patch.strip():
            return OUTCOME_NO_DIFF, None, None, None, "returned an empty diff"
        with tempfile.NamedTemporaryFile(
            "w", suffix=".diff", delete=False, encoding="utf-8",
        ) as handle:
            handle.write(patch)
            patch_path = handle.name
        try:
            applied = _git(worktree, ["apply", "--whitespace=nowarn", patch_path], check=False)
        finally:
            try:
                os.unlink(patch_path)
            except OSError:
                pass
        if applied.returncode != 0:
            logger.info(
                "local_draft: home-GPU diff for issue #%s does not apply on %s: %s",
                issue, main_sha[:12], applied.stderr.strip()[:200],
            )
            return OUTCOME_NO_DIFF, None, None, None, "returned a diff that does not apply"
        changed = _changed_paths(worktree)
        if not changed:
            return OUTCOME_NO_DIFF, None, None, None, "returned a diff without changes"
        # Stale-main protection: drop the answer when main moved on in the files
        # it touches; the row keeps its refusal reason and is never retried.
        current: str | None = None
        try:
            from modules.gate_preflight import main_sha as _current_main_sha

            current = _current_main_sha(root)
        except Exception:  # noqa: BLE001 - an unreadable main keeps the row's own sha
            current = None
        if current and current != main_sha:
            moved = _git(
                root, ["diff", "--name-only", main_sha, current, "--", *changed], check=False,
            ).stdout.split()
            if moved:
                logger.info(
                    "local_draft: dropping the home-GPU answer for issue #%s: main moved in %s",
                    issue, ", ".join(moved[:5]),
                )
                return OUTCOME_TOO_SLOW, None, None, None, "dropped: main moved in its files"
        tests = tuple(_load_json_list(row["test_ids_json"]))
        error, timed_out = _run_draft_tests(worktree, tests, _TEST_TIMEOUT)
        outcome = (OUTCOME_APPLIED_TESTS_FAIL if error is not None or timed_out
                   else OUTCOME_APPLIED_TESTS_PASS)
        diff_path: str | None = None
        if outcome in HANDOVER_OUTCOMES:
            diff = _worktree_diff(worktree)
            if diff.strip():
                target = diffs_dir(db_path)
                target.mkdir(parents=True, exist_ok=True)
                diff_path = str((target / f"issue-{issue}-{main_sha[:12]}.diff").resolve())
                Path(diff_path).write_text(diff, encoding="utf-8")
            else:
                outcome = OUTCOME_NO_DIFF
        seconds = float(row["seconds"] or 0) + float(getattr(answer, "seconds", 0) or 0)
        return outcome, changed, seconds, diff_path, ""
    finally:
        if worktree:
            _remove_worktree(root, branch, worktree)


def _set_worktree(conn: sqlite3.Connection, issue: int, main_sha: str, token: str, path: str) -> None:
    updated = conn.execute(
        "UPDATE local_drafts SET worktree_path = ? WHERE issue = ? AND main_sha = ? "
        "AND claim_token = ? AND outcome = ?",
        (path, issue, main_sha, token, OUTCOME_RUNNING),
    ).rowcount
    if updated != 1:
        raise RuntimeError("local draft claim was lost before the worktree was recorded")


def _finalize(conn: sqlite3.Connection, *, issue: int, main_sha: str, token: str,
              outcome: str, changed: list[str], seconds: float, tests: tuple[str, ...],
              diff_path: str | None, reason: str | None = None,
              home_gpu_job_id: str | None = None,
              home_gpu_queued_at: str | None = None) -> None:
    """Write the terminal outcome - only on the row this attempt owns."""
    conn.execute(
        "UPDATE local_drafts SET outcome = ?, changed_files_json = ?, seconds = ?, "
        "test_ids_json = ?, diff_path = ?, reason = ?, home_gpu_job_id = ?, "
        "home_gpu_queued_at = ?, finished_at = ?, claim_token = NULL, "
        "lease_expires_at = NULL, worktree_path = NULL "
        "WHERE issue = ? AND main_sha = ? AND claim_token = ?",
        (outcome, json.dumps(changed), seconds, json.dumps(list(tests)), diff_path,
         reason, home_gpu_job_id, home_gpu_queued_at,
         _iso(_utcnow()), issue, main_sha, token),
    )


# ---- home-GPU fallback for refused drafts (#1138) -----------------------------


def _home_gpu_mailbox_dir() -> str | None:
    """The mailbox working copy the home-GPU lane publishes to; None when unconfigured."""
    try:
        from modules.mailbox.config import MailboxConfig

        return str(MailboxConfig.from_env().mailbox_repo_path)
    except Exception:  # noqa: BLE001 - unconfigured means the lane is unavailable
        return None


def _home_gpu_worker_active(db_path: str, mailbox_dir: str,
                            now: datetime | None = None) -> bool:
    """Whether the home-GPU worker counts as active: flag on, mailbox present, PC not off.

    Fail-safe: an unreadable probe means the draft stays local (``too_slow``).
    """
    from modules.home_gpu import fallback as home_gpu_fallback
    from modules.home_gpu import jobs as home_gpu_jobs

    if not home_gpu_jobs.home_gpu_enabled():
        return False
    if not Path(mailbox_dir).is_dir():
        return False
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(db_path))
        return not home_gpu_fallback.pc_is_off(conn, now or _utcnow())
    except sqlite3.Error:
        return False
    finally:
        if conn is not None:
            conn.close()


def _queue_home_gpu_draft(*, issue: int, prompt: str, db_path: str,
                          now: datetime | None = None) -> str | None:
    """Queue the refused draft prompt as a home-GPU ``code_draft`` job (#1138).

    Returns the job id, or ``None`` when the lane is not active or the
    submission failed - the caller then keeps ``too_slow`` with its reason.
    Only repository code leaves the VM: the lane's payload checks run unchanged.
    """
    from modules import home_gpu_batch_lane as lane

    now = now or _utcnow()
    mailbox_dir = _home_gpu_mailbox_dir()
    if mailbox_dir is None:
        return None
    if not _home_gpu_worker_active(db_path, mailbox_dir, now):
        return None
    try:
        return lane.submit_job(
            HOME_GPU_DRAFT_KIND,
            {"prompt": prompt, "max_tokens": HOME_GPU_MAX_TOKENS},
            mailbox_dir=mailbox_dir,
            deadline_s=HOME_GPU_ANSWER_WINDOW_S,
            commit=True,
            now=now,
        )
    except Exception as exc:  # noqa: BLE001 - a failed queue keeps too_slow
        logger.warning(
            "local_draft: could not queue issue #%s on the home-GPU lane: %s", issue, exc,
        )
        return None


def _run_draft(*, issue: int, title: str, body: str, main_sha: str, db_path: str,
               repo_root: str, client: Any, worker_factory: Any,
               claim_token: str, budget_seconds: float) -> None:
    from modules.checkout_guard import GuardedWorker
    from modules.experiment_service.prompts import _build_direct_implementation_prompt

    branch = f"{DRAFT_BRANCH_PREFIX}{issue}"
    conn = _connect_write(db_path)
    started = time.monotonic()
    # One deadline across the complete draft: worker run and test run alike.
    deadline = started + max(1.0, float(budget_seconds))
    worktree: str | None = None
    root = str(repo_root or os.getcwd())
    try:
        _ensure_table(conn)
        task = _build_direct_implementation_prompt(f"GitHub Issue #{issue}: {title}\n\n{body}")
        worktree = _create_worktree(root, branch, main_sha)
        _set_worktree(conn, issue, main_sha, claim_token, worktree)
        # Same protections as an experiment worker: the checkout guard (prompt
        # hint plus before/after ``git status`` check on the deployed checkout)
        # wraps the worker, and its run executes under restrict_experiment_worker.
        raw_worker = (worker_factory or _default_worker_factory)(client)
        worker = GuardedWorker(raw_worker, root)
        logger.info("local_draft: drafting issue #%s on %s (budget %.0fs, worktree %s)",
                    issue, main_sha[:12], budget_seconds, worktree)
        result = worker.run(
            task=task, working_dir=worktree, sandbox="workspace-write",
            timeout_seconds=max(1.0, deadline - time.monotonic()),
            experiment_logger=_DraftLogger(), phase="local_draft",
        )
        changed = _changed_paths(worktree)
        remaining = deadline - time.monotonic()
        outcome, tests, reason = _classify_outcome(
            result, worker, changed, deadline_exceeded=remaining <= 0,
        )
        diff_path: str | None = None
        home_gpu_job_id: str | None = None
        home_gpu_queued_at: str | None = None
        if outcome == "":
            error, timed_out = _run_draft_tests(worktree, tests, remaining)
            if timed_out or deadline - time.monotonic() <= 0:
                outcome = OUTCOME_TOO_SLOW
                reason = REASON_DEADLINE
            else:
                outcome = OUTCOME_APPLIED_TESTS_PASS if error is None else OUTCOME_APPLIED_TESTS_FAIL
        if outcome == OUTCOME_TOO_SLOW and reason != REASON_DEADLINE:
            # The local model was never called (admission refusal): offer the same
            # prompt to the home-GPU lane instead of recording a bare too_slow (#1138).
            queued_at = _utcnow()
            job_id = _queue_home_gpu_draft(
                issue=issue, prompt=task, db_path=db_path, now=queued_at,
            )
            if job_id is not None:
                outcome = OUTCOME_QUEUED_HOME_GPU
                home_gpu_job_id = job_id
                home_gpu_queued_at = _iso(queued_at)
                logger.info(
                    "local_draft: issue #%s refused locally (%s); queued on the home-GPU lane as %s",
                    issue, reason, job_id,
                )
        if outcome in HANDOVER_OUTCOMES:
            diff = _worktree_diff(worktree)
            if diff.strip():
                target = diffs_dir(db_path)
                target.mkdir(parents=True, exist_ok=True)
                diff_path = str((target / f"issue-{issue}-{main_sha[:12]}.diff").resolve())
                Path(diff_path).write_text(diff, encoding="utf-8")
            else:
                outcome = OUTCOME_NO_DIFF
        seconds = time.monotonic() - started
        _finalize(conn, issue=issue, main_sha=main_sha, token=claim_token, outcome=outcome,
                  changed=changed, seconds=seconds, tests=tests, diff_path=diff_path,
                  reason=reason, home_gpu_job_id=home_gpu_job_id,
                  home_gpu_queued_at=home_gpu_queued_at)
        logger.info(
            "local_draft: issue #%s on %s ended %s in %.0fs (%d file(s), %d test(s))",
            issue, main_sha[:12], outcome, seconds, len(changed), len(tests),
        )
    except Exception as exc:  # noqa: BLE001 - a failed draft is data, not a crash
        logger.exception("local_draft: draft for issue #%s failed: %s", issue, exc)
        try:
            _finalize(conn, issue=issue, main_sha=main_sha, token=claim_token,
                      outcome=OUTCOME_ERROR, changed=[], seconds=time.monotonic() - started,
                      tests=(), diff_path=None)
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
    one runs (process-local lock plus the atomic database claim), never drafts
    the same (issue, main_sha) twice and does nothing at all when
    ``NEXUS_LOCAL_DRAFTS=0``. Nothing is sent to GitHub and nothing counts
    against the budget. The lock is released on every startup failure, so a
    later attempt can start.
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
    started = False
    token: str | None = None
    try:
        if client is None:
            from modules.llama_cpp_client import LlamaCppClient

            client = LlamaCppClient()
        budget = draft_seconds_budget()
        conn = _connect_write(db_path)
        try:
            _ensure_table(conn)
            claim = _claim_draft(
                conn, issue=issue, main_sha=str(main_sha),
                lease_seconds=budget + _LEASE_SLACK_SECONDS,
            )
        finally:
            conn.close()
        if claim is None:
            return False
        token, orphans = claim
        root = str(repo_root or os.getcwd())
        for orphan_branch, orphan_path in orphans:
            if Path(orphan_path).name.startswith(WORKTREE_PREFIX):
                _remove_worktree(root, orphan_branch, orphan_path)
        body = str((getattr(candidate, "payload", None) or {}).get("body") or "")
        title = str(getattr(candidate, "title", "") or f"Issue #{issue}")
        thread = threading.Thread(
            target=_run_draft_guarded,
            kwargs={
                "issue": issue, "title": title, "body": body, "main_sha": str(main_sha),
                "db_path": db_path, "repo_root": root, "client": client,
                "worker_factory": worker_factory, "claim_token": token,
                "budget_seconds": budget,
            },
            daemon=True, name=f"{DRAFT_THREAD_PREFIX}{issue}",
        )
        _draft_thread = thread
        thread.start()
        started = True
        return True
    except Exception as exc:  # noqa: BLE001 - a failed start must not wedge the lock
        logger.warning("local_draft: could not start a draft for issue #%s: %s", issue, exc)
        if token is not None:
            try:
                _abort_claim(db_path, issue, str(main_sha), token)
            except sqlite3.Error:
                logger.warning("local_draft: could not abort claim for issue #%s", issue)
        return False
    finally:
        if not started:
            _draft_lock.release()


def wait_idle(timeout: float | None = None) -> None:
    """Wait for the running draft thread (test helper); the lock is the real guard."""
    thread = _draft_thread
    if thread is not None:
        thread.join(timeout)


def _resolve_diff_path(diff_path: str) -> Path:
    """The stored diff path as an absolute path, resolved before ``git apply``
    runs from another worktree."""
    path = Path(diff_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _rebases_cleanly(diff_path: str, main_sha: str, repo_root: str) -> bool:
    """Whether the stored diff still applies to *main_sha* (``git apply --check``)."""
    path = _resolve_diff_path(diff_path)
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


def _rows_for_issue(issue: int, db_path: str) -> list[dict[str, Any]]:
    """Eligible handover rows for *issue* only, newest first - never a scan of
    unrelated issues' rows."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        _ensure_table(conn)
        rows = conn.execute(
            "SELECT * FROM local_drafts WHERE issue = ? AND outcome IN (?, ?) "
            "ORDER BY created_at DESC, id DESC",
            (int(issue), *HANDOVER_OUTCOMES),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()
    return [_row_to_dict(row) for row in rows]


def draft_for_handover(issue: int, main_sha: str, *, db_path: str, repo_root: str | None = None) -> dict[str, Any] | None:
    """The newest usable draft row for *issue*: same *main_sha*, or one that rebases.

    A draft on an older SHA whose diff no longer applies cleanly to *main_sha*
    is dropped and logged, as is a row whose stored diff artifact is missing or
    unreadable - a handover must never claim a draft it cannot supply. Only
    ``applied_tests_pass`` / ``applied_tests_fail`` rows qualify.
    """
    root = str(repo_root or os.getcwd())
    rows = _rows_for_issue(issue, db_path)
    for row in rows:  # exact main SHA first, newest first
        if str(row["main_sha"]) == str(main_sha):
            if not _resolve_diff_path(str(row.get("diff_path") or "")).is_file():
                logger.warning(
                    "local_draft: draft of issue #%s @ %s has no readable diff artifact; skipped",
                    issue, str(main_sha)[:12],
                )
                continue
            return row
    for row in rows:  # then older SHAs whose diff still applies cleanly
        diff_path = str(row.get("diff_path") or "")
        if not diff_path:
            continue
        if not _resolve_diff_path(diff_path).is_file():
            logger.warning(
                "local_draft: draft of issue #%s @ %s has no readable diff artifact; skipped",
                issue, str(row["main_sha"])[:12],
            )
            continue
        if _rebases_cleanly(diff_path, main_sha, root):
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
            diff = _resolve_diff_path(diff_path).read_text(encoding="utf-8", errors="replace").strip()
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
    ref, falling back to the experiment's base commit. When a usable draft row
    exists and its section is non-empty, the handover is recorded via
    :func:`record_handover` (#1104 part b); a recording failure is logged and
    swallowed so the section is returned in every case.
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
    section = local_draft_section(row)
    if section:
        try:
            record_handover(
                db_path, str(getattr(experiment, "id", "") or ""), issue, row,
            )
        except Exception:  # noqa: BLE001 - recording must never fail the run (#1104)
            logger.warning(
                "local_draft: failed to record handover of draft %s to experiment %s",
                row.get("id"), getattr(experiment, "id", "?"), exc_info=True,
            )
    return section
