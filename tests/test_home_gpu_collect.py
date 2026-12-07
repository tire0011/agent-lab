"""Issue #813 part 2b: collect_replies matches reply_to outbox files to queued jobs."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import modules.experiment_service as experiment_service_module
import modules.mailbox as mailbox_module
import modules.mailbox.poll_runner as poll_runner_module
import modules.operation_chain_publisher as operation_chain_publisher_module
import modules.operation_chain_service as operation_chain_service_module
import modules.operations_registry as operations_registry_module
import modules.outbox_pr_notifier as outbox_pr_notifier_module
import modules.outbox_publisher as outbox_publisher_module
from modules.home_gpu.collect import (
    MAX_ANSWER_BYTES,
    SEEN_FILES_SETTING,
    _ensure_schema,
    _discard_own_answer,
    _read_only_uri,
    collect_replies,
    sweep_orphan_answers,
)
from modules.mailbox.config import MailboxConfig
from modules.mailbox.poll_runner import run_mailbox_poll_once
from modules.run_store import init_db

JOB_ID = "hg-20260101T000000Z-0123456789ab"
COLLECT_LOGGER = "modules.home_gpu.collect"


def _reply(job_id: str, answer: str = "The home GPU says hi.") -> str:
    """A mailbox_client reply in the exact format: front matter with reply_to,
    status, model, prompt_tokens, completion_tokens, seconds; answer in the body."""
    return (
        "---\n"
        f"reply_to: {job_id}\n"
        "status: done\n"
        "model: local-model\n"
        "prompt_tokens: 17\n"
        "completion_tokens: 5\n"
        "seconds: 1.25\n"
        "---\n"
        f"{answer}\n"
    )


def _queue_job(
    db: sqlite3.Connection,
    job_id: str = JOB_ID,
    *,
    deadline: str | None = None,
    submitted_at: str = "2026-01-01T00:00:00Z",
) -> None:
    """Queue a row whose deadline is in the future by default: a reply for a
    row past its deadline is expired at claim time, not collected (#761)."""
    if deadline is None:
        deadline = (
            datetime.now(timezone.utc) + timedelta(hours=6)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
    _ensure_schema(db)
    db.execute(
        """
        INSERT INTO home_gpu_jobs
            (job_id, kind, status, submitted_at, deadline, input_sha256)
        VALUES (?, 'chat_completion', 'queued', ?, ?, '0' * 64)
        """,
        (job_id, submitted_at, deadline),
    )
    db.commit()


def _job_row(db: sqlite3.Connection, job_id: str = JOB_ID):
    columns = (
        "status, answered_at, model, prompt_tokens, completion_tokens, "
        "seconds, answer_sha256, answer_path"
    )
    return db.execute(
        f"SELECT {columns} FROM home_gpu_jobs WHERE job_id = ?", (job_id,)
    ).fetchone()


def _seen(db: sqlite3.Connection) -> list[str]:
    row = db.execute(
        "SELECT value FROM service_settings WHERE key = ?", (SEEN_FILES_SETTING,)
    ).fetchone()
    if row is None:
        return []
    return json.loads(row[0])


@pytest.fixture
def mailbox(tmp_path):
    repo = tmp_path / "mailbox"
    (repo / "inbox").mkdir(parents=True)
    (repo / "outbox").mkdir()
    return repo


@pytest.fixture
def state_dir(tmp_path):
    d = tmp_path / "state"
    d.mkdir()
    return d


@pytest.fixture
def db(tmp_path):
    conn = init_db(str(tmp_path / "agent.db"))
    yield conn
    conn.close()


# --- collect_replies ---------------------------------------------------------


def test_fixture_reply_makes_row_answered_with_its_numbers(mailbox, db, state_dir):
    _queue_job(db)
    answer = "The home GPU says hi."
    (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID, answer), encoding="utf-8")

    assert collect_replies(mailbox, db, state_dir) == 1

    row = _job_row(db)
    assert row[0] == "answered"
    assert row[1]  # answered_at
    assert row[2] == "local-model"
    assert row[3] == 17
    assert row[4] == 5
    assert row[5] == 1.25
    assert row[6] == hashlib.sha256(answer.encode("utf-8")).hexdigest()
    expected_path = state_dir / "home_gpu" / f"{JOB_ID}.txt"
    assert row[7] == str(expected_path)
    assert expected_path.read_text(encoding="utf-8") == answer
    assert _seen(db) == ["reply-1.md"]


def test_second_copy_changes_nothing_and_logs_nothing_new(mailbox, db, state_dir, caplog):
    _queue_job(db)
    (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")
    caplog.set_level(logging.WARNING)

    assert collect_replies(mailbox, db, state_dir) == 1
    before = _job_row(db)

    caplog.clear()
    assert collect_replies(mailbox, db, state_dir) == 0
    assert _job_row(db) == before
    assert [r for r in caplog.records if r.name == COLLECT_LOGGER] == []


def test_repeated_reply_for_answered_row_is_ignored_and_logged_once_per_file(
    mailbox, db, state_dir, caplog
):
    _queue_job(db)
    (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")
    assert collect_replies(mailbox, db, state_dir) == 1
    before = _job_row(db)

    caplog.set_level(logging.WARNING)
    (mailbox / "outbox" / "reply-2.md").write_text(_reply(JOB_ID), encoding="utf-8")
    assert collect_replies(mailbox, db, state_dir) == 0
    assert caplog.text.count("job already answered") == 1
    assert _job_row(db) == before

    caplog.clear()
    assert collect_replies(mailbox, db, state_dir) == 0
    assert "job already answered" not in caplog.text
    assert _seen(db) == ["reply-1.md", "reply-2.md"]


def test_unknown_id_is_ignored_and_logged_once(mailbox, db, state_dir, caplog):
    _queue_job(db)
    (mailbox / "outbox" / "unknown.md").write_text(
        _reply("hg-20260101T000000Z-ffffffffffff"), encoding="utf-8"
    )
    (mailbox / "outbox" / "escape.md").write_text(
        _reply("../escape"), encoding="utf-8"
    )
    caplog.set_level(logging.WARNING)

    assert collect_replies(mailbox, db, state_dir) == 0
    assert _job_row(db)[0] == "queued"
    assert not (state_dir / "home_gpu").exists()
    messages = [r.getMessage() for r in caplog.records if r.name == COLLECT_LOGGER]
    assert sum("reason=unknown job job_id" in m for m in messages) == 1
    assert sum("reason=unknown job id" in m for m in messages) == 1

    caplog.clear()
    assert collect_replies(mailbox, db, state_dir) == 0
    assert [r for r in caplog.records if r.name == COLLECT_LOGGER] == []


def test_oversized_body_is_ignored_and_logged_once(mailbox, db, state_dir, caplog):
    _queue_job(db)
    big = "x" * (300 * 1024)  # over the 256 KB cap
    assert len(big.encode("utf-8")) > MAX_ANSWER_BYTES
    (mailbox / "outbox" / "big.md").write_text(_reply(JOB_ID, big), encoding="utf-8")
    caplog.set_level(logging.WARNING)

    assert collect_replies(mailbox, db, state_dir) == 0
    assert _job_row(db)[0] == "queued"
    assert not (state_dir / "home_gpu").exists()
    assert caplog.text.count("over 256 KB") == 1

    caplog.clear()
    assert collect_replies(mailbox, db, state_dir) == 0
    assert "over 256 KB" not in caplog.text


def test_in_reply_to_is_not_used(mailbox, db, state_dir):
    _queue_job(db)
    text = _reply(JOB_ID).replace("reply_to:", "in_reply_to:")
    (mailbox / "outbox" / "legacy.md").write_text(text, encoding="utf-8")

    assert collect_replies(mailbox, db, state_dir) == 0
    assert _job_row(db)[0] == "queued"
    assert not (state_dir / "home_gpu").exists()


def test_echoed_kind_in_reply_is_ignored(mailbox, db, state_dir):
    """The reply has no ``kind`` of its own (#870): matching is by ``reply_to``
    alone, so an echoed - even invalid - ``kind`` front-matter key is ignored
    and the reply is still collected."""
    _queue_job(db)
    text = _reply(JOB_ID).replace("status: done\n", "status: done\nkind: not_a_real_kind\n")
    (mailbox / "outbox" / "echo.md").write_text(text, encoding="utf-8")

    assert collect_replies(mailbox, db, state_dir) == 1
    assert _job_row(db)[0] == "answered"
    assert (state_dir / "home_gpu" / f"{JOB_ID}.txt").is_file()


def test_missing_outbox_is_a_no_op(tmp_path, db, state_dir):
    assert collect_replies(tmp_path / "nowhere", db, state_dir) == 0


def test_failed_answer_write_leaves_row_queued_for_retry(mailbox, db, state_dir, monkeypatch):
    import modules.mailbox.core as mailbox_core

    _queue_job(db)
    (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")

    def boom(_path, _content):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(mailbox_core, "_atomic_write", boom)
        with pytest.raises(OSError, match="disk full"):
            collect_replies(mailbox, db, state_dir)
    # The transaction rolled back: still queued, no answer columns, not seen.
    row = _job_row(db)
    assert row[0] == "queued"
    assert row[7] is None
    assert _seen(db) == []

    assert collect_replies(mailbox, db, state_dir) == 1
    assert _job_row(db)[0] == "answered"


# --- failure paths and transaction boundaries (review fixes for #813) --------


def test_db_failure_after_answer_write_removes_orphan_and_retry_succeeds(
    mailbox, db, state_dir, monkeypatch
):
    import modules.home_gpu.collect as collect_module

    _queue_job(db)
    answer = "The home GPU says hi."
    (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID, answer), encoding="utf-8")
    answer_path = state_dir / "home_gpu" / f"{JOB_ID}.txt"

    real_save_seen = collect_module._save_seen

    def boom(*args, **kwargs):
        # The row UPDATE succeeded and the answer file is already on disk;
        # only the commit-time write fails.
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(collect_module, "_save_seen", boom)
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        collect_replies(mailbox, db, state_dir)

    # The transaction rolled back and the orphaned answer file was removed:
    # no file is left on disk that no row represents.
    row = _job_row(db)
    assert row[0] == "queued"
    assert row[7] is None
    assert not answer_path.exists()
    assert _seen(db) == []

    monkeypatch.setattr(collect_module, "_save_seen", real_save_seen)
    assert collect_replies(mailbox, db, state_dir) == 1
    assert _job_row(db)[0] == "answered"
    assert answer_path.read_text(encoding="utf-8") == answer


def test_crash_between_write_and_commit_is_safely_replaced_on_retry(
    mailbox, db, state_dir
):
    _queue_job(db)
    answer = "Fresh answer after the crash."
    (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID, answer), encoding="utf-8")
    # Simulate a crash after the answer file landed but before the row update
    # committed: an orphan sits at the target path while the row is queued.
    orphan = state_dir / "home_gpu" / f"{JOB_ID}.txt"
    orphan.parent.mkdir(parents=True)
    orphan.write_text("stale bytes from the interrupted attempt", encoding="utf-8")

    assert collect_replies(mailbox, db, state_dir) == 1
    assert _job_row(db)[0] == "answered"
    # The orphan was safely replaced by the atomic tmp-plus-rename write.
    assert orphan.read_text(encoding="utf-8") == answer
    assert not list(orphan.parent.glob("*.tmp-*"))


def test_answer_write_leaves_no_tmp_files(mailbox, db, state_dir):
    _queue_job(db)
    (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")

    assert collect_replies(mailbox, db, state_dir) == 1
    assert sorted(p.name for p in (state_dir / "home_gpu").iterdir()) == [
        f"{JOB_ID}.txt"
    ]


def test_discard_own_answer_removes_only_the_bytes_it_wrote(state_dir):
    answer_path = state_dir / "home_gpu" / f"{JOB_ID}.txt"
    answer_path.parent.mkdir(parents=True)
    digest = hashlib.sha256(b"mine").hexdigest()

    answer_path.write_bytes(b"mine")
    _discard_own_answer(answer_path, digest, JOB_ID)
    assert not answer_path.exists()

    # Different content is never ours -> kept.
    answer_path.write_bytes(b"theirs")
    _discard_own_answer(answer_path, digest, JOB_ID)
    assert answer_path.read_bytes() == b"theirs"

    # A missing file is a no-op, and running it twice is harmless.
    answer_path.unlink()
    _discard_own_answer(answer_path, digest, JOB_ID)
    _discard_own_answer(answer_path, digest, JOB_ID)
    assert not answer_path.exists()


def test_row_answered_between_check_and_update_is_ignored_once(
    mailbox, tmp_path, state_dir, monkeypatch, caplog
):
    import modules.mailbox.core as mailbox_core

    db_path = tmp_path / "race.db"
    db = init_db(str(db_path))
    try:
        _queue_job(db)
        (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")
        answer_path = state_dir / "home_gpu" / f"{JOB_ID}.txt"
        import modules.home_gpu.collect as collect_module

        real_parse_iso = collect_module._parse_iso
        writes: list[Path] = []
        real_write = mailbox_core._atomic_write

        def lose_the_race(value):
            # A concurrent collector claims the row, publishes its file and
            # commits after our status check but before our guarded UPDATE.
            other = sqlite3.connect(str(db_path))
            other.execute(
                "UPDATE home_gpu_jobs SET status = 'answered', answer_sha256 = ?, "
                "answer_path = ? WHERE job_id = ? AND status = 'queued'",
                ("f" * 64, str(answer_path), JOB_ID),
            )
            answer_path.parent.mkdir(parents=True, exist_ok=True)
            answer_path.write_text("the winner's answer", encoding="utf-8")
            other.commit()
            other.close()
            return real_parse_iso(value)

        def recording_write(path, content):
            writes.append(path)
            real_write(path, content)

        monkeypatch.setattr(collect_module, "_parse_iso", lose_the_race)
        monkeypatch.setattr(mailbox_core, "_atomic_write", recording_write)
        caplog.set_level(logging.WARNING)

        assert collect_replies(mailbox, db, state_dir) == 0
        monkeypatch.setattr(collect_module, "_parse_iso", real_parse_iso)
        assert caplog.text.count("job already answered") == 1
        row = _job_row(db)
        assert row[0] == "answered"
        assert row[6] == "f" * 64  # the winner's values, not ours
        # The claim failed before any file write: the winner's file is untouched.
        assert writes == []
        assert answer_path.read_text(encoding="utf-8") == "the winner's answer"
        assert _seen(db) == ["reply-1.md"]

        caplog.clear()
        assert collect_replies(mailbox, db, state_dir) == 0
        assert "job already answered" not in caplog.text
    finally:
        db.close()


def test_collect_replies_preserves_caller_open_transaction(tmp_path, mailbox, state_dir):
    db_path = tmp_path / "tx.db"
    db = init_db(str(db_path))
    try:
        _queue_job(db)  # commits schema + job row
        (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")
        # The caller has an open, uncommitted transaction on the same connection.
        db.execute(
            "INSERT INTO service_settings (key, value, updated_at) VALUES "
            "('caller.marker', 'x', '2026-01-01T00:00:00Z')"
        )
        assert db.in_transaction

        other = sqlite3.connect(str(db_path))
        try:
            assert collect_replies(mailbox, db, state_dir) == 1
            # Our work is visible on this connection ...
            assert _job_row(db)[0] == "answered"
            assert _seen(db) == ["reply-1.md"]
            # ... but nothing was committed: the caller's transaction is still
            # open and a second connection sees neither our work nor the
            # caller's pending insert.
            assert db.in_transaction
            assert (
                other.execute(
                    "SELECT status FROM home_gpu_jobs WHERE job_id = ?", (JOB_ID,)
                ).fetchone()[0]
                == "queued"
            )
            assert (
                other.execute(
                    "SELECT COUNT(*) FROM service_settings WHERE key = 'caller.marker'"
                ).fetchone()[0]
                == 0
            )
            assert (
                other.execute(
                    "SELECT COUNT(*) FROM service_settings WHERE key = ?",
                    (SEEN_FILES_SETTING,),
                ).fetchone()[0]
                == 0
            )
        finally:
            other.close()
        db.rollback()
        # Our update rolled back together with the caller's transaction.
        assert _job_row(db)[0] == "queued"
    finally:
        db.close()


def test_ensure_schema_never_commits_a_pending_transaction(tmp_path):
    db_path = tmp_path / "schema.db"
    db = init_db(str(db_path))  # has service_settings, not home_gpu_jobs
    try:
        db.execute(
            "INSERT INTO service_settings (key, value, updated_at) VALUES "
            "('caller.marker', 'x', '2026-01-01T00:00:00Z')"
        )
        assert db.in_transaction
        _ensure_schema(db)
        # The schema was created (visible on this connection) ...
        assert (
            db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE name = 'home_gpu_jobs'"
            ).fetchone()[0]
            == 1
        )
        # ... but the caller's transaction was NOT committed.
        assert db.in_transaction
        other = sqlite3.connect(str(db_path))
        try:
            assert (
                other.execute(
                    "SELECT COUNT(*) FROM service_settings WHERE key = 'caller.marker'"
                ).fetchone()[0]
                == 0
            )
            assert (
                other.execute(
                    "SELECT COUNT(*) FROM sqlite_master WHERE name = 'home_gpu_jobs'"
                ).fetchone()[0]
                == 0
            )
        finally:
            other.close()
        db.rollback()

        # With no transaction open the DDL autocommits and persists on its own,
        # and a repeated call is a read-only probe that starts no transaction.
        assert not db.in_transaction
        _ensure_schema(db)
        _ensure_schema(db)
        assert not db.in_transaction
        assert (
            db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE name = 'home_gpu_jobs'"
            ).fetchone()[0]
            == 1
        )
        other2 = sqlite3.connect(str(db_path))
        try:
            assert (
                other2.execute(
                    "SELECT COUNT(*) FROM sqlite_master WHERE name = 'home_gpu_jobs'"
                ).fetchone()[0]
                == 1
            )
        finally:
            other2.close()
    finally:
        db.close()


# --- orphan sweep and caller-transaction rollback cleanup (#854) --------------


def test_hard_crash_orphan_without_another_reply_is_swept(mailbox, db, state_dir):
    _queue_job(db)
    # Crash between the file rename and the commit: the file is on disk, the
    # row is still queued, and no reply ever arrives for this job again.
    orphan = state_dir / "home_gpu" / f"{JOB_ID}.txt"
    orphan.parent.mkdir(parents=True)
    orphan.write_text("bytes from the killed process", encoding="utf-8")

    assert collect_replies(mailbox, db, state_dir) == 0
    assert not orphan.exists()
    assert _job_row(db)[0] == "queued"


def test_sweep_keeps_answered_files_and_removes_unreferenced_ones(mailbox, db, state_dir):
    _queue_job(db)
    (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")
    assert collect_replies(mailbox, db, state_dir) == 1
    kept = state_dir / "home_gpu" / f"{JOB_ID}.txt"
    assert kept.exists()

    orphan = state_dir / "home_gpu" / "hg-20260101T000000Z-deadbeefcafe.txt"
    orphan.write_text("orphan from a hard crash", encoding="utf-8")
    # Not an answer file: outside the *.txt glob, left alone.
    (state_dir / "home_gpu" / "notes.md").write_text("not an answer", encoding="utf-8")

    assert sweep_orphan_answers(db, state_dir) == 1
    assert kept.exists()
    assert not orphan.exists()
    assert (state_dir / "home_gpu" / "notes.md").exists()

    # collect_replies runs the sweep itself: a new orphan disappears on the
    # next collection even though the outbox has nothing new (reply-1.md is
    # already in the seen set).
    orphan.write_text("orphan again", encoding="utf-8")
    assert collect_replies(mailbox, db, state_dir) == 0
    assert not orphan.exists()
    assert kept.exists()


def test_sweep_is_safe_with_missing_directory_or_missing_table(tmp_path, db, state_dir):
    # No home_gpu directory at all: nothing to sweep, no error.
    assert sweep_orphan_answers(db, tmp_path / "no-such-dir") == 0

    # A fresh run-store database has no home_gpu_jobs table yet; the sweep
    # must not fail and must not delete anything it cannot prove is orphaned.
    answers = state_dir / "home_gpu"
    answers.mkdir()
    orphan = answers / "orphan.txt"
    orphan.write_text("x", encoding="utf-8")
    assert sweep_orphan_answers(db, state_dir) == 0
    assert orphan.exists()


def test_caller_rollback_orphan_is_swept_on_the_next_collection(tmp_path, mailbox, state_dir):
    db_path = tmp_path / "tx.db"
    db = init_db(str(db_path))
    try:
        _queue_job(db)
        answer = "Answered inside the caller's transaction."
        (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID, answer), encoding="utf-8")
        answer_path = state_dir / "home_gpu" / f"{JOB_ID}.txt"

        db.execute(
            "INSERT INTO service_settings (key, value, updated_at) VALUES "
            "('caller.marker', 'x', '2026-01-01T00:00:00Z')"
        )
        assert db.in_transaction
        assert collect_replies(mailbox, db, state_dir) == 1
        assert _job_row(db)[0] == "answered"
        assert answer_path.read_text(encoding="utf-8") == answer

        # The caller rolls back: the row and the seen entry revert, but the
        # answer file stayed on disk as an orphan.
        db.rollback()
        assert _job_row(db)[0] == "queued"
        assert _seen(db) == []
        assert answer_path.exists()

        # The job never gets another reply (the outbox file is gone): the next
        # collection sweeps the orphan instead of leaving it behind forever.
        (mailbox / "outbox" / "reply-1.md").unlink()
        assert collect_replies(mailbox, db, state_dir) == 0
        assert not answer_path.exists()
        assert _job_row(db)[0] == "queued"
    finally:
        db.close()


def test_caller_rollback_then_retry_recollects_the_same_reply(tmp_path, mailbox, state_dir):
    db_path = tmp_path / "tx.db"
    db = init_db(str(db_path))
    try:
        _queue_job(db)
        answer = "Recollected after the caller rolled back."
        (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID, answer), encoding="utf-8")
        answer_path = state_dir / "home_gpu" / f"{JOB_ID}.txt"

        db.execute(
            "INSERT INTO service_settings (key, value, updated_at) VALUES "
            "('caller.marker', 'x', '2026-01-01T00:00:00Z')"
        )
        assert collect_replies(mailbox, db, state_dir) == 1
        db.rollback()
        assert _job_row(db)[0] == "queued"
        assert answer_path.exists()  # orphan until the next collection

        # The seen entry was rolled back too, so the retry sees the reply file
        # again: the sweep clears the orphan and the atomic write replaces it,
        # and this time the row is answered for real.
        assert collect_replies(mailbox, db, state_dir) == 1
        assert _job_row(db)[0] == "answered"
        assert answer_path.read_text(encoding="utf-8") == answer
        assert _seen(db) == ["reply-1.md"]
    finally:
        db.close()


# --- mailbox tick integration -------------------------------------------------


class _FakeLock:
    def __init__(self, _path):
        pass

    def acquire(self) -> bool:
        return True

    def release(self) -> None:
        pass


class _FakeService:
    def __init__(self, **_kwargs):
        pass

    def publish_pending(self) -> None:
        pass

    def close(self) -> None:
        pass


class _FakeProcessor:
    def __init__(self, conn):
        self.conn = conn

    def retry_pending_git_commits(self) -> None:
        pass

    def prune_old_messages(self) -> None:
        pass

    def list_inbox_files(self) -> list[Path]:
        return []

    def process_inbox(self, files=None) -> list[dict]:
        return []

    def close(self) -> None:
        pass


def _patch_tick(monkeypatch, processor) -> None:
    monkeypatch.setattr(mailbox_module, "MailboxLock", _FakeLock)
    monkeypatch.setattr(mailbox_module, "MailboxProcessor", lambda **_kw: processor)
    monkeypatch.setattr(experiment_service_module, "ExperimentService", _FakeService)
    monkeypatch.setattr(operations_registry_module, "OperationsRegistry", _FakeService)
    monkeypatch.setattr(operation_chain_service_module, "OperationChainService", _FakeService)
    monkeypatch.setattr(operation_chain_publisher_module, "OperationChainPublisher", _FakeService)
    monkeypatch.setattr(outbox_publisher_module, "TaskApprovalOutboxPublisher", _FakeService)
    monkeypatch.setattr(outbox_publisher_module, "FailureAnalysisOutboxPublisher", _FakeService)
    monkeypatch.setattr(outbox_pr_notifier_module, "notifier_from_env", lambda **_kw: None)
    monkeypatch.setattr(
        poll_runner_module, "_worktree_safe_for_mailbox_sync", lambda *a, **kw: True
    )
    monkeypatch.setattr(poll_runner_module, "_sync_mailbox_repo", lambda *a, **kw: True)


def _tick_setup(tmp_path):
    code_repo = tmp_path / "code"
    (code_repo / "state").mkdir(parents=True)
    mailbox_repo = tmp_path / "mailbox"
    (mailbox_repo / "inbox").mkdir(parents=True)
    (mailbox_repo / "outbox").mkdir()
    db_path = tmp_path / "agent.db"
    return code_repo, mailbox_repo, db_path


def test_tick_with_flag_off_never_reads_outbox(tmp_path, monkeypatch):
    monkeypatch.delenv("NEXUS_HOME_GPU", raising=False)
    code_repo, mailbox_repo, db_path = _tick_setup(tmp_path)
    db = init_db(str(db_path))
    _queue_job(db)
    (mailbox_repo / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")
    _patch_tick(monkeypatch, _FakeProcessor(db))

    import modules.home_gpu.collect as collect_module

    calls: list[tuple] = []

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("collect_replies called with the flag off")

    monkeypatch.setattr(collect_module, "collect_replies", spy)

    real_iterdir = Path.iterdir

    def guarded_iterdir(self, *args, **kwargs):
        if self == mailbox_repo / "outbox":
            raise AssertionError("tick read outbox/ with the flag off")
        return real_iterdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "iterdir", guarded_iterdir)

    cfg = MailboxConfig.from_paths(code_repo, mailbox_repo)
    result = run_mailbox_poll_once(
        db_path=str(db_path),
        mailbox_config=cfg,
        lock_path=tmp_path / "mailbox.lock",
        dry_run=False,
    )
    assert result.status == "processed"
    assert calls == []
    assert _job_row(db)[0] == "queued"
    assert not (code_repo / "state" / "home_gpu").exists()
    db.close()


def test_tick_with_flag_on_collects_replies(tmp_path, monkeypatch):
    monkeypatch.setenv("NEXUS_HOME_GPU", "1")
    code_repo, mailbox_repo, db_path = _tick_setup(tmp_path)
    db = init_db(str(db_path))
    _queue_job(db)
    answer = "Collected by the tick."
    (mailbox_repo / "outbox" / "reply-1.md").write_text(
        _reply(JOB_ID, answer), encoding="utf-8"
    )
    _patch_tick(monkeypatch, _FakeProcessor(db))

    cfg = MailboxConfig.from_paths(code_repo, mailbox_repo)
    result = run_mailbox_poll_once(
        db_path=str(db_path),
        mailbox_config=cfg,
        lock_path=tmp_path / "mailbox.lock",
        dry_run=False,
    )
    assert result.status == "processed"
    row = _job_row(db)
    assert row[0] == "answered"
    assert row[2] == "local-model"
    assert row[3] == 17
    assert row[4] == 5
    assert row[5] == 1.25
    expected = code_repo / "state" / "home_gpu" / f"{JOB_ID}.txt"
    assert row[7] == str(expected)
    assert expected.read_text(encoding="utf-8") == answer
    db.close()


# --- deadline enforcement at claim time and during the poll (#761) ---------------


def test_reply_for_a_job_past_its_deadline_is_expired_not_claimed(mailbox, db, state_dir, caplog):
    past = (datetime.now(timezone.utc) - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    _queue_job(db, deadline=past)
    (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger=COLLECT_LOGGER):
        assert collect_replies(mailbox, db, state_dir) == 0

    # The row became expired at claim time; no answer file, reply marked seen.
    assert _job_row(db)[0] == "expired"
    assert not (state_dir / "home_gpu").exists()
    assert "reply-1.md" in _seen(db)
    assert any("deadline passed" in rec.message for rec in caplog.records)
    # A repeated run over the same outbox is idempotent and silent on this file.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=COLLECT_LOGGER):
        assert collect_replies(mailbox, db, state_dir) == 0
    assert not any("deadline passed" in rec.message for rec in caplog.records)


def test_reply_for_a_job_inside_its_deadline_is_claimed(mailbox, db, state_dir):
    future = (datetime.now(timezone.utc) + timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
    _queue_job(db, deadline=future)
    (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")

    assert collect_replies(mailbox, db, state_dir) == 1
    assert _job_row(db)[0] == "answered"


def test_tick_with_flag_on_expires_past_deadline_jobs_before_collecting(tmp_path, monkeypatch):
    """Expiry runs during normal mailbox polling, not only on submission: a
    queued row past its deadline is expired by the tick and its late reply is
    never claimed."""
    monkeypatch.setenv("NEXUS_HOME_GPU", "1")
    code_repo, mailbox_repo, db_path = _tick_setup(tmp_path)
    db = init_db(str(db_path))
    past = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    _queue_job(db, deadline=past)
    (mailbox_repo / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")
    _patch_tick(monkeypatch, _FakeProcessor(db))

    cfg = MailboxConfig.from_paths(code_repo, mailbox_repo)
    result = run_mailbox_poll_once(
        db_path=str(db_path),
        mailbox_config=cfg,
        lock_path=tmp_path / "mailbox.lock",
        dry_run=False,
    )
    assert result.status == "processed"
    assert _job_row(db)[0] == "expired"
    assert not (code_repo / "state" / "home_gpu").exists()
    db.close()


def test_tick_with_flag_on_collects_a_reply_inside_its_deadline(tmp_path, monkeypatch):
    monkeypatch.setenv("NEXUS_HOME_GPU", "1")
    code_repo, mailbox_repo, db_path = _tick_setup(tmp_path)
    db = init_db(str(db_path))
    _queue_job(db)  # future deadline by default
    (mailbox_repo / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")
    _patch_tick(monkeypatch, _FakeProcessor(db))

    cfg = MailboxConfig.from_paths(code_repo, mailbox_repo)
    result = run_mailbox_poll_once(
        db_path=str(db_path),
        mailbox_config=cfg,
        lock_path=tmp_path / "mailbox.lock",
        dry_run=False,
    )
    assert result.status == "processed"
    assert _job_row(db)[0] == "answered"
    db.close()


def test_tick_collection_failure_warning_includes_the_error_details(
    tmp_path, monkeypatch, caplog
):
    """A failing collection must log the exception's message, not only its
    type, so the repeating per-poll warning is diagnosable (#854)."""
    monkeypatch.setenv("NEXUS_HOME_GPU", "1")
    code_repo, mailbox_repo, db_path = _tick_setup(tmp_path)
    db = init_db(str(db_path))
    _patch_tick(monkeypatch, _FakeProcessor(db))

    import modules.home_gpu.collect as collect_module

    def boom(*args, **kwargs):
        raise RuntimeError("reply parse exploded: weird outbox state")

    monkeypatch.setattr(collect_module, "collect_replies", boom)
    caplog.set_level(logging.WARNING)

    cfg = MailboxConfig.from_paths(code_repo, mailbox_repo)
    result = run_mailbox_poll_once(
        db_path=str(db_path),
        mailbox_config=cfg,
        lock_path=tmp_path / "mailbox.lock",
        dry_run=False,
    )
    # The failure is logged with its details and does not fail the poll.
    assert result.status == "processed"
    warnings = [
        rec.getMessage()
        for rec in caplog.records
        if rec.name == "modules.mailbox.poll_runner" and rec.levelno == logging.WARNING
    ]
    assert any(
        "Home-GPU reply collection failed" in message
        and "RuntimeError" in message
        and "reply parse exploded: weird outbox state" in message
        for message in warnings
    ), warnings
    db.close()


# --- review fixes for the orphan sweep (#854, second attempt) ------------------


def _two_connections(tmp_path):
    """The collector's connection and an independent second one (another
    process in production) on the same WAL database."""
    db_path = tmp_path / "shared.db"
    writer = init_db(str(db_path))
    other = sqlite3.connect(str(db_path))
    return db_path, writer, other


def test_sweep_on_another_connection_never_deletes_a_half_published_answer(
    tmp_path, mailbox, state_dir, monkeypatch
):
    """Finding 1: the writer renamed the file but has not committed yet. A
    sweep on a second connection must not read the row as queued and unlink
    the file - it is deferred because the writer holds the write lock."""
    import modules.mailbox.core as mailbox_core

    db_path, writer, other = _two_connections(tmp_path)
    try:
        _queue_job(writer)
        answer = "Published under the write lock."
        (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID, answer), encoding="utf-8")
        answer_path = state_dir / "home_gpu" / f"{JOB_ID}.txt"
        real_write = mailbox_core._atomic_write
        observed: dict = {}

        def write_then_sweep_elsewhere(path, content):
            real_write(path, content)
            # File renamed into place, claim not committed yet.
            observed["committed_status"] = other.execute(
                "SELECT status FROM home_gpu_jobs WHERE job_id = ?", (JOB_ID,)
            ).fetchone()[0]
            observed["swept"] = sweep_orphan_answers(other, state_dir)
            observed["file_after_sweep"] = path.exists()

        monkeypatch.setattr(mailbox_core, "_atomic_write", write_then_sweep_elsewhere)
        assert collect_replies(mailbox, writer, state_dir) == 1

        assert observed == {
            "committed_status": "queued",  # what a naive sweep would have acted on
            "swept": 0,
            "file_after_sweep": True,
        }
        assert other.execute(
            "SELECT status FROM home_gpu_jobs WHERE job_id = ?", (JOB_ID,)
        ).fetchone()[0] == "answered"
        assert answer_path.read_text(encoding="utf-8") == answer
        # Once committed, a sweep from either connection keeps the file.
        assert sweep_orphan_answers(other, state_dir) == 0
        assert sweep_orphan_answers(writer, state_dir) == 0
        assert answer_path.exists()
        # The deferred sweep restored the connection's busy timeout.
        assert other.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    finally:
        other.close()
        writer.close()


def test_publication_after_the_sweep_snapshot_waits_for_the_sweep(
    tmp_path, mailbox, state_dir, monkeypatch
):
    """Finding 1, second interleaving: a writer that starts publishing after
    the sweep read its reference snapshot cannot write its file until the
    sweep has finished unlinking, so the sweep can never delete it."""
    import modules.home_gpu.collect as collect_module

    db_path, writer, other = _two_connections(tmp_path)
    try:
        _queue_job(writer)
        (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")
        answer_path = state_dir / "home_gpu" / f"{JOB_ID}.txt"
        stale = state_dir / "home_gpu" / "hg-20260101T000000Z-deadbeefcafe.txt"
        stale.parent.mkdir(parents=True)
        stale.write_text("hard-crash orphan", encoding="utf-8")
        writer.execute("PRAGMA busy_timeout = 0")  # fail fast instead of waiting

        real_referenced = collect_module._referenced_names
        observed: dict = {}

        def publish_during_the_sweep(rows, answers_dir):
            referenced = real_referenced(rows, answers_dir)
            # The sweep holds the write lock between its snapshot and its
            # unlinks: the writer's claim cannot start, so no file appears.
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                collect_replies(mailbox, writer, state_dir)
            observed["file_during_sweep"] = answer_path.exists()
            return referenced

        monkeypatch.setattr(collect_module, "_referenced_names", publish_during_the_sweep)
        assert sweep_orphan_answers(other, state_dir) == 1
        monkeypatch.setattr(collect_module, "_referenced_names", real_referenced)

        assert observed == {"file_during_sweep": False}
        assert not stale.exists()
        assert _job_row(writer)[0] == "queued"
        assert _seen(writer) == []
        assert not writer.in_transaction  # the failed claim left nothing open

        # The interrupted publication is simply retried on the next tick.
        assert collect_replies(mailbox, writer, state_dir) == 1
        assert _job_row(writer)[0] == "answered"
        assert answer_path.exists()
    finally:
        other.close()
        writer.close()


def test_failed_publication_is_cleaned_up_under_the_lock(
    tmp_path, mailbox, state_dir, monkeypatch
):
    """A failure after the file write removes the file before the rollback
    releases the lock; a second connection sees no answered row and no file."""
    import modules.home_gpu.collect as collect_module

    db_path, writer, other = _two_connections(tmp_path)
    try:
        _queue_job(writer)
        (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")
        answer_path = state_dir / "home_gpu" / f"{JOB_ID}.txt"
        observed: dict = {}

        def boom(*_args, **_kwargs):
            observed["file_before_failure"] = answer_path.exists()
            observed["other_sweep"] = sweep_orphan_answers(other, state_dir)
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(collect_module, "_save_seen", boom)
        with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
            collect_replies(mailbox, writer, state_dir)

        assert observed == {"file_before_failure": True, "other_sweep": 0}
        assert not answer_path.exists()
        assert not writer.in_transaction
        assert other.execute(
            "SELECT status, answer_path FROM home_gpu_jobs WHERE job_id = ?", (JOB_ID,)
        ).fetchone() == ("queued", None)
    finally:
        other.close()
        writer.close()


def test_sweep_is_deferred_while_the_caller_transaction_is_open(tmp_path, mailbox, state_dir):
    """Finding 2: an uncommitted delete or path change in the caller's
    transaction must never justify a deletion that a rollback would undo."""
    db_path = tmp_path / "tx.db"
    db = init_db(str(db_path))
    try:
        _queue_job(db)
        (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")
        assert collect_replies(mailbox, db, state_dir) == 1
        answer_path = state_dir / "home_gpu" / f"{JOB_ID}.txt"
        orphan = state_dir / "home_gpu" / "hg-20260101T000000Z-deadbeefcafe.txt"
        orphan.write_text("orphan", encoding="utf-8")

        # The caller temporarily deletes the answered row ...
        db.execute("DELETE FROM home_gpu_jobs WHERE job_id = ?", (JOB_ID,))
        assert db.in_transaction
        assert sweep_orphan_answers(db, state_dir) == 0
        assert collect_replies(mailbox, db, state_dir) == 0  # runs the sweep too
        assert answer_path.exists()
        assert orphan.exists()  # even real orphans wait for a committed view
        assert db.in_transaction  # the sweep never touched the caller's work
        db.rollback()
        assert _job_row(db)[0] == "answered"
        assert answer_path.exists()

        # ... or changes the row's path / status inside the open transaction.
        db.execute(
            "UPDATE home_gpu_jobs SET status = 'queued', answer_path = NULL WHERE job_id = ?",
            (JOB_ID,),
        )
        assert sweep_orphan_answers(db, state_dir) == 0
        db.rollback()
        assert answer_path.exists()

        # With no transaction open the sweep runs and keeps the referenced file.
        assert sweep_orphan_answers(db, state_dir) == 1
        assert answer_path.exists()
        assert not orphan.exists()
    finally:
        db.close()


def test_new_answer_paths_are_stored_absolute(tmp_path, mailbox, monkeypatch):
    """Finding 3: a relative state_dir still yields a cwd-independent path."""
    db = init_db(str(tmp_path / "agent.db"))
    try:
        monkeypatch.chdir(tmp_path)
        _queue_job(db)
        (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")
        assert collect_replies(mailbox, db, Path("state")) == 1
        stored = Path(_job_row(db)[7])
        assert stored.is_absolute()
        assert stored == tmp_path / "state" / "home_gpu" / f"{JOB_ID}.txt"

        # A sweep from another working directory, given the same state dir
        # by absolute path, keeps the answer.
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        assert sweep_orphan_answers(db, tmp_path / "state") == 0
        assert stored.exists()
    finally:
        db.close()


def test_legacy_relative_reference_survives_a_sweep_from_another_cwd(
    tmp_path, db, state_dir, monkeypatch
):
    """Finding 3: a relative answer_path stored before the fix is matched by
    its job id and canonical file name, never resolved against the cwd."""
    second = "hg-20260102T000000Z-abcdefabcdef"
    _queue_job(db)
    _queue_job(db, second)
    answers = state_dir / "home_gpu"
    answers.mkdir()
    for job_id, stored in (
        (JOB_ID, f"state/home_gpu/{JOB_ID}.txt"),  # relative to the old cwd
        (second, f"{second}.txt"),  # bare relative name
    ):
        (answers / f"{job_id}.txt").write_text("legacy answer", encoding="utf-8")
        db.execute(
            "UPDATE home_gpu_jobs SET status = 'answered', answer_path = ? WHERE job_id = ?",
            (stored, job_id),
        )
    db.commit()
    orphan = answers / "hg-20260101T000000Z-deadbeefcafe.txt"
    orphan.write_text("orphan", encoding="utf-8")

    # A cwd where the relative paths resolve to nothing at all.
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)
    assert sweep_orphan_answers(db, state_dir) == 1
    assert (answers / f"{JOB_ID}.txt").exists()
    assert (answers / f"{second}.txt").exists()
    assert not orphan.exists()


def test_interrupted_write_tmp_file_is_swept_and_the_reply_retried(
    mailbox, db, state_dir, monkeypatch
):
    """Interrupted mid-write (KeyboardInterrupt after the temp file landed,
    before its rename): row stays queued, the temp file is swept on the next
    collection and the reply is collected normally."""
    import modules.mailbox.core as mailbox_core

    _queue_job(db)
    answer = "Answer after the interruption."
    (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID, answer), encoding="utf-8")
    answer_path = state_dir / "home_gpu" / f"{JOB_ID}.txt"

    def interrupted(path, content):
        path.with_name(f"{path.name}.tmp-abc123").write_text(content[:5], encoding="utf-8")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(mailbox_core, "_atomic_write", interrupted)
        with pytest.raises(KeyboardInterrupt):
            collect_replies(mailbox, db, state_dir)
    assert _job_row(db)[0] == "queued"
    assert not db.in_transaction
    assert not answer_path.exists()
    assert list(answer_path.parent.glob("*.tmp-*"))

    assert collect_replies(mailbox, db, state_dir) == 1
    assert answer_path.read_text(encoding="utf-8") == answer
    assert sorted(p.name for p in answer_path.parent.iterdir()) == [f"{JOB_ID}.txt"]


class _FailingReleaseConnection(sqlite3.Connection):
    """A connection whose next claim commit (``RELEASE home_gpu_*``) fails."""

    mode: str | None = None

    def execute(self, sql, *args):  # type: ignore[override]
        if self.mode and sql.startswith("RELEASE home_gpu_") and self.in_transaction:
            mode, self.mode = self.mode, None
            if mode == "auto_rollback":
                # SQLite already ended the transaction on its own.
                super().execute("ROLLBACK")
            raise sqlite3.OperationalError("simulated commit failure")
        return super().execute(sql, *args)


@pytest.mark.parametrize("mode", ["still_open", "auto_rollback"])
def test_failed_commit_never_leaves_an_answered_row_without_its_file(
    tmp_path, mailbox, state_dir, mode
):
    """The commit itself fails. While the transaction is still open, the file
    is removed under the lock before the rollback; when SQLite already ended
    the transaction the outcome is unknown, so the file is kept and the next
    collection's lock-protected sweep decides against committed state."""
    db_path = tmp_path / "commit.db"
    init_db(str(db_path)).close()
    db = sqlite3.connect(str(db_path), factory=_FailingReleaseConnection)
    try:
        _queue_job(db)
        (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")
        answer_path = state_dir / "home_gpu" / f"{JOB_ID}.txt"
        db.mode = mode
        with pytest.raises(sqlite3.OperationalError, match="simulated commit failure"):
            collect_replies(mailbox, db, state_dir)
        assert not db.in_transaction
        assert _job_row(db)[0] == "queued"
        assert answer_path.exists() is (mode == "auto_rollback")

        # Next tick: the sweep clears any orphan, the reply is collected once.
        (mailbox / "outbox" / "reply-1.md").unlink()
        assert collect_replies(mailbox, db, state_dir) == 0
        assert not answer_path.exists()
        (mailbox / "outbox" / "reply-1.md").write_text(_reply(JOB_ID), encoding="utf-8")
        assert collect_replies(mailbox, db, state_dir) == 1
        assert collect_replies(mailbox, db, state_dir) == 0  # rerun is idempotent
        assert _job_row(db)[0] == "answered"
        assert answer_path.exists()
    finally:
        db.close()


def test_sweep_twice_is_idempotent_and_restores_busy_timeout(db, state_dir):
    _queue_job(db)
    answers = state_dir / "home_gpu"
    answers.mkdir()
    (answers / "hg-20260101T000000Z-deadbeefcafe.txt").write_text("x", encoding="utf-8")
    db.execute("PRAGMA busy_timeout = 1234")
    assert sweep_orphan_answers(db, state_dir) == 1
    assert sweep_orphan_answers(db, state_dir) == 0
    assert db.execute("PRAGMA busy_timeout").fetchone()[0] == 1234
    assert not db.in_transaction


def test_tick_collection_failure_warning_redacts_and_bounds_the_error(
    tmp_path, monkeypatch, caplog
):
    """Finding 4: configured filesystem paths and credentials never reach the
    log; the message stays bounded and single-line but keeps its diagnosis."""
    monkeypatch.setenv("NEXUS_HOME_GPU", "1")
    code_repo, mailbox_repo, db_path = _tick_setup(tmp_path)
    db = init_db(str(db_path))
    _patch_tick(monkeypatch, _FakeProcessor(db))

    import modules.home_gpu.collect as collect_module
    import modules.home_gpu.fallback as fallback_module

    secret_dir = "/srv/private-mailbox/state/home_gpu"

    def collect_boom(*args, **kwargs):
        raise PermissionError(13, "Permission denied", secret_dir)

    def expire_boom(*args, **kwargs):
        raise RuntimeError("expiry\nfailed token=supersecretvalue123 " + "y" * 2000)

    monkeypatch.setattr(collect_module, "collect_replies", collect_boom)
    monkeypatch.setattr(fallback_module, "expire_jobs", expire_boom)
    caplog.set_level(logging.WARNING)

    cfg = MailboxConfig.from_paths(code_repo, mailbox_repo)
    result = run_mailbox_poll_once(
        db_path=str(db_path),
        mailbox_config=cfg,
        lock_path=tmp_path / "mailbox.lock",
        dry_run=False,
    )
    assert result.status == "processed"
    warnings = [
        rec.getMessage()
        for rec in caplog.records
        if rec.name == "modules.mailbox.poll_runner" and rec.levelno == logging.WARNING
    ]
    collect_msg = next(m for m in warnings if "Home-GPU reply collection failed" in m)
    assert "PermissionError" in collect_msg
    assert "Permission denied" in collect_msg
    assert "[PATH]" in collect_msg
    assert "private-mailbox" not in collect_msg

    expiry_msg = next(m for m in warnings if "Home-GPU job expiry failed" in m)
    assert "RuntimeError" in expiry_msg
    assert "expiry failed" in expiry_msg  # newline collapsed, diagnosis kept
    assert "supersecretvalue123" not in expiry_msg
    assert "\n" not in expiry_msg
    detail = expiry_msg.split("error=", 1)[1]
    assert len(detail) <= poll_runner_module._MAX_ERROR_DETAIL_CHARS
    assert detail.endswith("...")
    db.close()


def test_read_only_uri_percent_encodes_path_metacharacters(tmp_path):
    # A database path containing '?' or '#' must not break the mode=ro URI:
    # as_uri() percent-encodes them so only the trailing "?mode=ro" is a query.
    weird = tmp_path / "agent#2?.db"
    uri = _read_only_uri(weird)
    assert uri == weird.resolve().as_uri() + "?mode=ro"
    assert "%23" in uri and "%3F" in uri
    assert uri.endswith("?mode=ro")
