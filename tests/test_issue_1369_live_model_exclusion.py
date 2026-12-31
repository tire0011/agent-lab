"""Issue #1369: never probe the live model a second time; skipped_memory is not a failure.

``live_model_path`` reads the live server's ``--model``/``-m`` value from a
fake /proc tree (read-only, #987): ``--model X``, ``--model=X`` and ``-m X``
are found, ``--model-draft`` and an unrelated program on the same port are
ignored, an empty tree yields None. The scheduler drops the live model before
the fingerprint and passes the same filtered list to the probe; with no
candidate left it returns False (the tick can run a function-fill case, #1344)
and the draft lock stays free; an unknown live model passes every file on.
Health leaves ``skipped_memory`` out of the bake-off query like ``not_run``:
8 skips read ``ok``; five equal ``error`` rows with skips between them are
still ``stuck``. No server, no signal, no network.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from modules import local_draft, measurement_health, speed_probe_scheduler
from modules.run_store import init_db
from scripts import speed_admission_probe as probe

NOW = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
LLAMA_EXE = "/usr/local/bin/llama-server"


def _add_process(root: Path, pid: int, cmdline: bytes, exe: str | None = LLAMA_EXE) -> None:
    """One fake ``/proc/<pid>``; a dangling exe symlink is fine (readlink only)."""
    entry = root / str(pid)
    entry.mkdir(parents=True)
    (entry / "cmdline").write_bytes(cmdline)
    if exe is not None:
        (entry / "exe").symlink_to(exe)


def test_live_model_path_flag_forms(tmp_path):
    _add_process(tmp_path / "p1", 100, b"llama-server\x00--model\x00/a.gguf\x00--port\x008080\x00")
    assert probe.live_model_path(tmp_path / "p1") == Path("/a.gguf")
    _add_process(tmp_path / "p2", 100, b"llama-server\x00--model=/b.gguf\x00--port=8080\x00")
    assert probe.live_model_path(tmp_path / "p2") == Path("/b.gguf")
    _add_process(tmp_path / "p3", 100, b"llama-server\x00-m\x00/c.gguf\x00--port\x008080\x00")
    assert probe.live_model_path(tmp_path / "p3") == Path("/c.gguf")


def test_live_model_path_ignores_draft_and_unrelated_programs(tmp_path):
    root = tmp_path / "proc"
    # Another program on the same port is never the live server (#1174 review).
    _add_process(root, 100, b"app\x00--model\x00/evil.gguf\x00--port\x008080\x00", exe="/usr/bin/app")
    # A draft model is not the loaded model; the scan continues past a
    # matching server without a --model argument.
    _add_process(root, 200, b"llama-server\x00--model-draft\x00/d.gguf\x00--port\x008080\x00")
    assert probe.live_model_path(root) is None
    _add_process(root, 300,
                 b"llama-server\x00--model-draft\x00/d.gguf\x00--model\x00/e.gguf\x00--port\x008080\x00")
    assert probe.live_model_path(root) == Path("/e.gguf")


def test_live_model_path_empty_or_missing_tree(tmp_path):
    assert probe.live_model_path(tmp_path) is None
    assert probe.live_model_path(tmp_path / "missing") is None


class _Sched:
    """tmp model dir + db + fake probe; start() patches the live-model lookup."""

    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        self.dir = tmp_path / "models"
        self.dir.mkdir()
        self.db = str(tmp_path / "agent.db")
        init_db(self.db)
        monkeypatch.setenv("NEXUS_SPEED_PROBE_AUTO", "1")
        self.calls: list[list[str]] = []

    def gguf(self, name: str, directory: Path | None = None) -> Path:
        path = (directory or self.dir) / name
        path.write_bytes(b"fake")
        return path

    def start(self, live: Path | None, **kwargs) -> bool:
        def fake_probe(models, *, db_path, **kw):
            self.calls.append([p.name for p in models])
            return []

        kwargs.setdefault("model_dir", self.dir)
        kwargs.setdefault("run_probe", fake_probe)
        with patch.object(probe, "live_model_path", return_value=live):
            return speed_probe_scheduler.maybe_start_probe(self.db, **kwargs)

    def fingerprint_names(self) -> list[str] | None:
        with sqlite3.connect(self.db) as conn:
            row = conn.execute(
                "SELECT value FROM service_settings WHERE key = 'speed_probe_last'").fetchone()
        return [e[0] for e in json.loads(row[0])["fingerprint"]] if row else None


@pytest.fixture
def sched(tmp_path, monkeypatch):
    yield _Sched(tmp_path, monkeypatch)
    speed_probe_scheduler.wait_idle(30)


def test_only_live_model_means_no_start_and_draft_lock_stays_free(sched):
    live = sched.gguf("live.gguf")
    assert sched.start(live) is False
    assert sched.calls == []
    # False lets the same idle tick run a function-fill case (#1344); the
    # draft lock was never taken.
    assert local_draft._draft_lock.acquire(blocking=False)
    local_draft._draft_lock.release()


def test_live_model_excluded_before_fingerprint_and_probe(sched):
    live = sched.gguf("live.gguf")
    sched.gguf("candidate.gguf")
    assert sched.start(live) is True
    speed_probe_scheduler.wait_idle(30)
    assert sched.calls == [["candidate.gguf"]]
    assert sched.fingerprint_names() == ["candidate.gguf"]


def test_unknown_live_model_passes_every_file_on(sched):
    sched.gguf("a.gguf")
    sched.gguf("b.gguf")
    assert sched.start(None) is True
    speed_probe_scheduler.wait_idle(30)
    assert sched.calls == [["a.gguf", "b.gguf"]]


@pytest.fixture
def db():
    conn = init_db(":memory:")
    yield conn
    conn.close()


def _bakeoff(db, status: str, error: str, age_seconds: int) -> None:
    db.execute(
        "INSERT INTO local_model_bakeoffs (run_id, created_at, model, status, error) "
        "VALUES ('run', ?, 'model', ?, ?)",
        ((NOW - timedelta(seconds=age_seconds)).isoformat(), status, error))


def _bakeoff_health(db) -> dict:
    return measurement_health.check_pipelines(db, NOW)["local_model_bakeoffs"]


def test_skipped_memory_rows_read_ok(db):
    for i in range(8):
        _bakeoff(db, "skipped_memory", "MemAvailable does not cover the model", i)
    result = _bakeoff_health(db)
    assert result["status"] == "ok"
    assert "count" not in result


def test_error_streak_survives_skipped_memory_rows_between(db):
    for i in range(5):
        _bakeoff(db, "error", "llama-server exited with code 1", 2 * i)
        if i < 4:
            _bakeoff(db, "skipped_memory", "MemAvailable does not cover the model", 2 * i + 1)
    result = _bakeoff_health(db)
    assert result["status"] == "stuck"
    assert result["outcome"] == "error"
    assert result["count"] == 5
