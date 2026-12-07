"""Collect home-GPU replies from the shared mailbox outbox (#813, part 2b).

The home GPU's worker answers a ``batch_job`` (#759) by writing a reply file
into the mailbox outbox in the ``mailbox_client`` reply format::

    ---
    reply_to: <job_id>
    status: done
    model: <model>
    prompt_tokens: <int>
    completion_tokens: <int>
    seconds: <float>
    ---
    <answer text>

``reply_to`` carries the job id; ``in_reply_to`` is not used. ``collect_replies``
matches each reply to its ``queued`` ``home_gpu_jobs`` row and, in one
transaction, claims the row (``answered`` with the answer hash, absolute path
and the reply's numbers), writes the answer atomically to
``<state_dir>/home_gpu/<job_id>.txt`` (temp file plus rename) and marks the
reply seen.

Unknown job ids, a repeated reply for an already answered row and answers over
256 KB are ignored; each such file is logged once, and the set of seen files is
kept in the ``service_settings`` table so a later copy of the same file is
skipped silently.

Failure handling across the file/transaction boundary (#854): an answer file is
only ever published while the publishing connection holds the database write
lock - the claiming UPDATE runs *before* the file write, the commit after it.
A failure in between removes the file before the rollback, still under the
lock. What a unit cannot clean up itself - a hard crash between the rename and
the commit, an interrupted temp-file write, or a caller rolling back an outer
transaction that contained a successful collection - is removed by
:func:`sweep_orphan_answers`, which runs at the start of every collection. The
sweep takes the same write lock (``BEGIN IMMEDIATE``) across its reference read
and its unlinks, so it can never delete an answer another connection is about
to commit, and it is deferred while the caller has a transaction open, so an
uncommitted view never justifies a deletion. References are matched by the
canonical ``<job_id>.txt`` name, never by resolving a stored relative path
against the working directory. All database work runs inside savepoints, and
schema initialization never commits, so a caller's open transaction on the
shared connection is preserved end to end.

Everything here is off unless the tick calls it, and the tick only calls it
when ``NEXUS_HOME_GPU=1`` (``modules.home_gpu.jobs.home_gpu_enabled``).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from modules.mailbox import core as mailbox_core

logger = logging.getLogger(__name__)

#: Answers larger than this are ignored (the 300 KB case in #813).
MAX_ANSWER_BYTES = 256 * 1024

#: Upper bound for the seen-file set kept in ``service_settings``; the oldest
#: names are dropped so a long-lived database cannot grow it without limit.
MAX_SEEN_FILES = 4096

#: ``service_settings`` key holding the JSON list of already handled reply files.
SEEN_FILES_SETTING = "home_gpu.collect.seen_reply_files"

#: Job ids are generated as ``hg-<timestamp>-<hex>`` (#759); anything else in
#: ``reply_to`` cannot name a row and must never become a file name.
_JOB_ID = re.compile(r"[A-Za-z0-9-]+\Z")

#: Temp file of ``mailbox_core._atomic_write`` (``<name>.tmp-<hex>``); one that
#: survives was left by a write that was interrupted before its rename.
_TMP_ARTIFACT = re.compile(r"\.txt\.tmp-[0-9a-f]+\Z")

# ``CREATE TABLE IF NOT EXISTS`` mirrors the #812 migration so this module also
# works against a database whose schema predates it; the columns are identical.
# The statements are kept as individual strings on purpose: ``executescript``
# would COMMIT any pending transaction first, which would commit unrelated
# caller work on the shared connection, so it is never used here.
_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS service_settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS home_gpu_jobs (
        job_id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'queued',
        submitted_at TEXT NOT NULL,
        deadline TEXT NOT NULL,
        answered_at TEXT NULL,
        model TEXT NULL,
        prompt_tokens INTEGER NULL,
        completion_tokens INTEGER NULL,
        seconds REAL NULL,
        input_sha256 TEXT NOT NULL,
        answer_sha256 TEXT NULL,
        answer_path TEXT NULL,
        host TEXT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_home_gpu_jobs_status ON home_gpu_jobs(status)",
    """
    CREATE INDEX IF NOT EXISTS idx_home_gpu_jobs_submitted_at
        ON home_gpu_jobs(submitted_at DESC)
    """,
)

#: Every schema object this module needs; all four present means "skip DDL".
_EXPECTED_SCHEMA_OBJECTS = (
    "service_settings",
    "home_gpu_jobs",
    "idx_home_gpu_jobs_status",
    "idx_home_gpu_jobs_submitted_at",
)


class _NotClaimed(Exception):
    """The guarded UPDATE did not claim the row (answered concurrently)."""


def _ensure_schema(db: sqlite3.Connection) -> None:
    """Create the home-GPU tables only when they are missing.

    The ``sqlite_master`` probe is a plain read: it neither starts nor commits
    a transaction, so calling this on every collection is free and never
    disturbs a pending transaction on the caller's connection. Only when an
    object is missing are the ``CREATE IF NOT EXISTS`` statements executed, as
    ordinary statements: with no transaction open they autocommit on their own,
    with a caller's transaction open they join it and are left for the caller
    to commit or roll back. This function never commits anything itself.
    """
    placeholders = ",".join("?" for _ in _EXPECTED_SCHEMA_OBJECTS)
    found = db.execute(
        f"SELECT COUNT(*) FROM sqlite_master WHERE name IN ({placeholders})",
        _EXPECTED_SCHEMA_OBJECTS,
    ).fetchone()[0]
    if found == len(_EXPECTED_SCHEMA_OBJECTS):
        return
    for statement in _SCHEMA_STATEMENTS:
        db.execute(statement)


_SAVEPOINT_SEQ = itertools.count(1)


@contextmanager
def _tx(db: sqlite3.Connection, name: str | None = None) -> Iterator[None]:
    """One unit of database work that never commits a caller's transaction.

    A SAVEPOINT is used instead of ``with db:``: with no transaction open the
    RELEASE commits exactly this unit; with a caller's transaction already
    open the savepoint nests inside it, so RELEASE / ROLLBACK TO touch only
    this unit and the caller's transaction stays open and uncommitted. The
    savepoint name is unique per call, so units that nest (the fallback
    wrapper runs inside its own savepoint) each roll back exactly their own
    work.
    """
    point = name or f"home_gpu_{next(_SAVEPOINT_SEQ)}"
    db.execute(f"SAVEPOINT {point}")
    try:
        yield
    except BaseException:
        db.execute(f"ROLLBACK TO {point}")
        db.execute(f"RELEASE {point}")
        raise
    db.execute(f"RELEASE {point}")


def _load_seen(db: sqlite3.Connection) -> list[str]:
    """The seen reply file names, oldest first."""
    row = db.execute(
        "SELECT value FROM service_settings WHERE key = ?", (SEEN_FILES_SETTING,)
    ).fetchone()
    if row is None:
        return []
    try:
        data = json.loads(row[0])
    except (TypeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [str(item) for item in data]


def _save_seen(db: sqlite3.Connection, seen: list[str]) -> None:
    """Persist the seen set; must run inside the caller's transaction."""
    db.execute(
        """
        INSERT INTO service_settings (key, value, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
        """,
        (SEEN_FILES_SETTING, json.dumps(seen[-MAX_SEEN_FILES:]), mailbox_core._now_iso()),
    )


def _ignore(
    db: sqlite3.Connection,
    seen: list[str],
    seen_set: set[str],
    name: str,
    reason: str,
    job_id: str,
) -> None:
    """Log one warning for *name* (it is not in the seen set yet) and mark it
    seen in its own transaction, so the warning is never repeated."""
    logger.warning(
        "Ignoring home-GPU reply file=%s reason=%s job_id=%s", name, reason, job_id or "-"
    )
    seen.append(name)
    seen_set.add(name)
    with _tx(db):
        _save_seen(db, seen)


def _discard_own_answer(answer_path: Path, digest: str, job_id: str) -> None:
    """Remove the answer file this collector just wrote, before its claim rolls back.

    Called only while the claiming savepoint is still open, i.e. while this
    connection still holds the database write lock and its claim is not
    committed. Every answer file is published only under that lock (the
    claiming UPDATE runs *before* the file write), so no other connection can
    have written or committed an answer for this path in the meantime: the file
    is ours and no committed row refers to it. The content hash is checked as a
    second guard, so a file with different bytes is never deleted. A missing
    file is a no-op.
    """
    try:
        data = answer_path.read_bytes()
    except OSError:
        return
    if hashlib.sha256(data).hexdigest() != digest:
        return
    try:
        answer_path.unlink()
        logger.info("Removed uncommitted answer file=%s job_id=%s", answer_path.name, job_id)
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning(
            "Could not remove uncommitted answer file=%s job_id=%s", answer_path.name, job_id
        )


def _answers_dir(state_dir: Path | str) -> Path:
    """The absolute ``<state_dir>/home_gpu`` directory.

    Made absolute once, at call time, so the ``answer_path`` stored in a row
    never depends on the working directory of a later reader.
    """
    return Path(os.path.abspath(Path(state_dir) / "home_gpu"))


def _same_dir(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except (OSError, RuntimeError):
        return False


def _referenced_names(rows: list[tuple[Any, Any]], answers_dir: Path) -> set[str]:
    """File names in *answers_dir* that a committed answer may still need.

    The collector always names an answer ``<job_id>.txt``, so the canonical
    name of every answered row is protected by its job id alone - this keeps a
    legacy *relative* ``answer_path`` (stored before #854) valid no matter
    which directory a later sweep runs from: such a path is never resolved
    against the current working directory. An *absolute* stored path inside
    *answers_dir* additionally protects its own file name.
    """
    names: set[str] = set()
    for job_id, stored in rows:
        if job_id:
            names.add(f"{job_id}.txt")
        if not stored:
            continue
        stored_path = Path(str(stored))
        if stored_path.is_absolute() and _same_dir(stored_path.parent, answers_dir):
            names.add(stored_path.name)
    return names


def _is_answer_artifact(name: str) -> bool:
    """An answer file (``*.txt``) or a temp file left by an interrupted write."""
    return name.endswith(".txt") or _TMP_ARTIFACT.search(name) is not None


def sweep_orphan_answers(db: sqlite3.Connection, state_dir: Path | str) -> int:
    """Remove answer files that no committed ``home_gpu_jobs`` answer references.

    Covers what ``collect_replies`` cannot clean up itself: a file left by a
    hard crash between the file rename and the commit, a temp file of an
    interrupted write, and a file whose row update was rolled back together
    with a caller's transaction - even when that job never gets another reply.
    Returns the number of files removed.

    Safety against concurrent collectors: answer files are only ever published
    while the publishing connection holds the database write lock (the claim
    UPDATE runs before the file write, the commit or rollback after it). The
    sweep takes that same lock with ``BEGIN IMMEDIATE`` and keeps it across both
    the reference read and every unlink, so it can neither see a half-published
    answer nor race a publication that starts after its snapshot. When the
    lock is held elsewhere the sweep is deferred (``busy_timeout`` 0, so it
    never stalls the tick) and the next collection tries again.

    Safety against the caller's own transaction: when *db* already has a
    transaction open, its view may contain uncommitted deletes or path changes
    that a later rollback undoes, so the destructive sweep is deferred
    entirely - nothing is deleted on the strength of an uncommitted view.

    Referenced files are matched by their canonical ``<job_id>.txt`` name (see
    :func:`_referenced_names`), never by resolving a stored relative path
    against the working directory. A missing directory, a missing
    ``home_gpu_jobs`` table or a database error is not an error for the
    caller: the sweep deletes nothing and returns 0.
    """
    answers_dir = _answers_dir(state_dir)
    if not answers_dir.is_dir():
        return 0
    if db.in_transaction:
        logger.debug("Deferring home-GPU orphan sweep: caller transaction open")
        return 0
    try:
        exists = db.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'home_gpu_jobs'"
        ).fetchone()[0]
        previous_timeout = int(db.execute("PRAGMA busy_timeout").fetchone()[0])
    except sqlite3.Error:
        return 0
    if not exists:
        # Nothing can be proven orphaned without the table.
        return 0
    removed = 0
    try:
        db.execute("PRAGMA busy_timeout = 0")
        try:
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError:
            logger.debug("Deferring home-GPU orphan sweep: database write lock busy")
            return 0
        try:
            rows = db.execute(
                "SELECT job_id, answer_path FROM home_gpu_jobs "
                "WHERE status = 'answered' OR answer_path IS NOT NULL"
            ).fetchall()
            referenced = _referenced_names(rows, answers_dir)
            for path in sorted(answers_dir.iterdir()):
                if not _is_answer_artifact(path.name) or path.name in referenced:
                    continue
                if path.is_symlink() or not path.is_file():
                    continue
                try:
                    path.unlink()
                except FileNotFoundError:
                    continue
                except OSError:
                    logger.warning("Could not sweep orphaned answer file=%s", path.name)
                    continue
                removed += 1
                logger.info("Swept orphaned answer file=%s", path.name)
        finally:
            # Read-only transaction: ending it only releases the write lock.
            db.execute("ROLLBACK")
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Home-GPU orphan sweep failed type=%s", type(exc).__name__)
    finally:
        try:
            db.execute(f"PRAGMA busy_timeout = {previous_timeout}")
        except sqlite3.Error:
            pass
    return removed


def _parse_iso(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp (``Z`` or offset); ``None`` when unparseable."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _metrics(meta: dict[str, str]) -> tuple[int, int, float]:
    """Parse and validate ``prompt_tokens`` / ``completion_tokens`` / ``seconds``."""
    try:
        prompt = int(meta["prompt_tokens"])
        completion = int(meta["completion_tokens"])
        seconds = float(meta["seconds"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("missing or non-numeric reply metrics") from None
    if prompt < 0 or completion < 0:
        raise ValueError("negative token count")
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid duration")
    return prompt, completion, seconds


def _claim_and_publish(
    db: sqlite3.Connection,
    *,
    job_id: str,
    meta: dict[str, str],
    metrics: tuple[int, int, float],
    digest: str,
    answers_dir: Path,
    answer_path: Path,
    answer: str,
    seen: list[str],
) -> None:
    """Claim the queued row, publish its answer file and mark the reply seen.

    Order matters for every concurrent reader of ``<state_dir>/home_gpu``:

    1. ``SAVEPOINT`` + the guarded ``UPDATE`` claim the row. The UPDATE takes
       the database write lock, so from here on no other connection can claim,
       publish or sweep until this unit commits or rolls back.
    2. The answer file is written atomically (temp file plus rename); a
       leftover orphan at the same path is safely replaced.
    3. The seen-mark is saved and ``RELEASE`` commits (or, inside a caller's
       transaction, folds into it).

    A failure after step 2 removes the file *before* the rollback, while the
    lock is still held, so the cleanup can never delete an answer another
    connection published. If the commit itself failed and SQLite already ended
    the transaction, the outcome cannot be proven here: the file is kept and
    :func:`sweep_orphan_answers` decides later against committed state. A hard
    crash between steps 2 and 3 leaves the row queued and the file orphaned;
    the next collection's sweep (or a retry of the same reply) handles it.
    Raises :class:`_NotClaimed` when the row was answered concurrently; no
    file is written in that case.
    """
    prompt, completion, seconds = metrics
    point = f"home_gpu_{next(_SAVEPOINT_SEQ)}"
    db.execute(f"SAVEPOINT {point}")
    written = False
    try:
        updated = db.execute(
            """
            UPDATE home_gpu_jobs
            SET status = 'answered',
                answered_at = ?,
                model = ?,
                prompt_tokens = ?,
                completion_tokens = ?,
                seconds = ?,
                answer_sha256 = ?,
                answer_path = ?
            WHERE job_id = ? AND status = 'queued'
            """,
            (
                mailbox_core._now_iso(),
                meta["model"],
                prompt,
                completion,
                seconds,
                digest,
                str(answer_path),
                job_id,
            ),
        )
        if updated.rowcount != 1:
            raise _NotClaimed(job_id)
        answers_dir.mkdir(parents=True, exist_ok=True)
        mailbox_core._atomic_write(answer_path, answer)
        written = True
        _save_seen(db, seen)
        db.execute(f"RELEASE {point}")
    except BaseException:
        # Still inside the savepoint (a failed RELEASE that SQLite did not
        # roll back itself leaves the transaction open): the write lock is
        # ours and nothing is committed, so our own file can go first.
        still_open = db.in_transaction
        if written and still_open:
            _discard_own_answer(answer_path, digest, job_id)
        if still_open:
            try:
                db.execute(f"ROLLBACK TO {point}")
                db.execute(f"RELEASE {point}")
            except sqlite3.Error:
                # The savepoint is already gone (SQLite rolled back on its
                # own); the original error below is what matters.
                pass
        raise


def collect_replies(
    mailbox_dir: Path | str,
    db: sqlite3.Connection,
    state_dir: Path | str,
) -> int:
    """Match outbox reply files to queued ``home_gpu_jobs`` rows and collect them.

    ``mailbox_dir`` is the mailbox working copy (replies are read from its
    ``outbox/``), ``db`` the run-store connection and ``state_dir`` the state
    root whose ``home_gpu/<job_id>.txt`` receives each answer. Returns the number
    of newly answered jobs. Files already in the seen set (kept in the
    ``service_settings`` table) are skipped silently, which makes repeated runs
    over the same outbox idempotent.

    ``db`` is never committed wholesale: each unit of work runs in a savepoint
    and schema setup never commits, so a transaction the caller already has
    open on the shared connection is preserved. If a unit fails after its
    answer file was written, the file is removed again before the rollback
    (see :func:`_claim_and_publish`); the next run retries the reply from
    scratch.

    Every call first runs :func:`sweep_orphan_answers`, which removes answer
    files no committed answer references - including one left behind when a
    caller's transaction that contained a successful collection was later
    rolled back, and hard-crash orphans of jobs that never get another reply.
    The sweep is deferred while *db* has a transaction open and while another
    connection holds the write lock; a later collection catches up.
    """
    _ensure_schema(db)
    sweep_orphan_answers(db, state_dir)
    outbox = Path(mailbox_dir) / "outbox"
    if not outbox.is_dir():
        return 0

    seen = _load_seen(db)
    seen_set = set(seen)
    answers_dir = _answers_dir(state_dir)
    collected = 0

    for path in sorted(outbox.iterdir()):
        if path.name in seen_set:
            continue
        if path.is_symlink() or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            _ignore(db, seen, seen_set, path.name, f"unreadable ({type(exc).__name__})", "")
            continue
        try:
            meta, body = mailbox_core.parse_front_matter(text)
        except ValueError:
            # No parseable front matter: not a mailbox_client reply (Nexus' own
            # outbox entries land here too) - skip without logging.
            continue

        job_id = (meta.get("reply_to") or "").strip()
        if not job_id:
            # ``in_reply_to`` is not used: a reply without ``reply_to`` is not ours.
            continue
        if not _JOB_ID.fullmatch(job_id):
            _ignore(db, seen, seen_set, path.name, "unknown job id", job_id)
            continue
        try:
            if not meta.get("status") or not meta.get("model"):
                raise ValueError("missing status or model")
            prompt, completion, seconds = _metrics(meta)
        except ValueError as exc:
            _ignore(db, seen, seen_set, path.name, f"malformed reply ({exc})", job_id)
            continue

        answer = body
        answer_bytes = answer.encode("utf-8")
        if len(answer_bytes) > MAX_ANSWER_BYTES:
            _ignore(db, seen, seen_set, path.name, "answer over 256 KB", job_id)
            continue

        row = db.execute(
            "SELECT status, deadline FROM home_gpu_jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
        if row is None:
            _ignore(db, seen, seen_set, path.name, "unknown job", job_id)
            continue
        if row[0] != "queued":
            _ignore(db, seen, seen_set, path.name, "job already answered", job_id)
            continue
        # A reply for a job whose deadline has passed is never claimed: the row
        # becomes ``expired`` here (the poll also expires it, this covers a
        # reply that lands in the same window) and the reply is ignored.
        deadline = _parse_iso(row[1])
        if deadline is not None and deadline <= datetime.now(timezone.utc):
            with _tx(db):
                db.execute(
                    "UPDATE home_gpu_jobs SET status = 'expired' "
                    "WHERE job_id = ? AND status = 'queued'",
                    (job_id,),
                )
            _ignore(db, seen, seen_set, path.name, "deadline passed", job_id)
            logger.info(
                "Expired home-GPU job at reply collection job_id=%s deadline=%s",
                job_id,
                row[1],
            )
            continue

        digest = hashlib.sha256(answer_bytes).hexdigest()
        answer_path = answers_dir / f"{job_id}.txt"
        try:
            _claim_and_publish(
                db,
                job_id=job_id,
                meta=meta,
                metrics=(prompt, completion, seconds),
                digest=digest,
                answers_dir=answers_dir,
                answer_path=answer_path,
                answer=answer,
                seen=[*seen, path.name],
            )
        except _NotClaimed:
            _ignore(db, seen, seen_set, path.name, "job already answered", job_id)
            continue
        seen.append(path.name)
        seen_set.add(path.name)
        collected += 1
        logger.info(
            "Collected home-GPU reply file=%s job_id=%s model=%s bytes=%d",
            path.name,
            job_id,
            meta["model"],
            len(answer_bytes),
        )

    return collected


#: Bounds for :func:`list_jobs` - the read side of ``home_gpu_jobs`` (#814):
#: *limit* is clamped into this range, never rejected.
LIST_MIN_LIMIT = 1
LIST_MAX_LIMIT = 200
LIST_DEFAULT_LIMIT = 20

#: The columns :func:`list_jobs` returns, in SELECT order. The answer text is
#: never read: only the answer's hash and path leave the database.
_LIST_COLUMNS = (
    "job_id, kind, status, submitted_at, deadline, answered_at, model, "
    "prompt_tokens, completion_tokens, seconds, input_sha256, "
    "answer_sha256, answer_path, host"
)


def _read_only_uri(db_path: Path | str) -> str:
    """A ``mode=ro`` SQLite URI for *db_path* that survives ``?`` and ``#``.

    ``Path.as_uri()`` percent-encodes the path, so a database file whose name
    contains URI metacharacters still opens as one path; a plain
    ``f"file:{db_path}?mode=ro"`` would cut the name at the first ``?`` or
    ``#`` and fail to open.
    """
    return Path(db_path).resolve().as_uri() + "?mode=ro"


def list_jobs(db_path: Path | str, limit: int = LIST_DEFAULT_LIMIT) -> list[dict[str, Any]]:
    """The ``home_gpu_jobs`` rows, newest first, as plain dicts (#814).

    Read-only: the database is opened with ``mode=ro`` and never created, so a
    missing database file or a missing ``home_gpu_jobs`` table both read as an
    empty list. Only row metadata is returned - the answer itself stays in its
    file; a row exposes just the answer's hash and path, never its text.
    *limit* is clamped to ``LIST_MIN_LIMIT``..``LIST_MAX_LIMIT``.
    """
    if isinstance(limit, bool) or not isinstance(limit, int):
        limit = LIST_DEFAULT_LIMIT
    limit = max(LIST_MIN_LIMIT, min(LIST_MAX_LIMIT, limit))
    try:
        conn = sqlite3.connect(_read_only_uri(db_path), uri=True)
    except sqlite3.Error:
        return []
    try:
        exists = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'home_gpu_jobs'"
        ).fetchone()[0]
        if not exists:
            return []
        rows = conn.execute(
            f"""
            SELECT {_LIST_COLUMNS}
            FROM home_gpu_jobs
            ORDER BY submitted_at DESC, job_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    keys = [column.strip() for column in _LIST_COLUMNS.split(",")]
    return [dict(zip(keys, row)) for row in rows]


__all__ = [
    "LIST_DEFAULT_LIMIT",
    "LIST_MAX_LIMIT",
    "LIST_MIN_LIMIT",
    "MAX_ANSWER_BYTES",
    "MAX_SEEN_FILES",
    "SEEN_FILES_SETTING",
    "collect_replies",
    "list_jobs",
    "sweep_orphan_answers",
]
