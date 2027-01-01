"""#1324: scripts/verify_issue_1324_followup.py - temporary SQLite DB, no network."""
import json, os, subprocess, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.run_store import init_db  # noqa: E402

SCRIPT = ROOT / "scripts" / "verify_issue_1324_followup.py"
CLOSED = "timing check failed closed: "
FAULT = CLOSED + "error: pytest_exit rc=2 output: boom"
SINCE, UNTIL = "2026-08-01T00:00:00+00:00", "2026-08-15T00:00:00+00:00"


def _ts(d):
    return f"2026-08-{d:02d}T00:00:00+00:00"


def build_db(path):
    conn = init_db(str(path))
    conn.execute("CREATE TABLE github_experiment_links (experiment_id TEXT PRIMARY KEY, issue_number INTEGER NOT NULL)")
    conn.execute("CREATE TABLE nexus_initiative_log (tick_id TEXT PRIMARY KEY, created_at TEXT, decision TEXT, source_kind TEXT, source_ref TEXT, detail TEXT)")
    rows = [
        ("e-bare", 1301, "needs_review", CLOSED + "error", _ts(2)),
        ("e-fault", 1303, "needs_review", FAULT + "\nmain_sha=aaa111", _ts(4)),
        ("e-kind", 1302, "needs_review", CLOSED + "error: no_failed_ids rc=1", _ts(3)),
        ("e-ok", 1304, "succeeded", "", _ts(5)),
        ("e-old", 1309, "needs_review", CLOSED + "error", "2026-07-01T00:00:00+00:00"),
    ]
    conn.executemany("INSERT INTO experiments (id, goal, status, created_at, error) VALUES (?, 'g', ?, ?, ?)",
                     [(r[0], r[2], r[4], r[3]) for r in rows])
    conn.executemany("INSERT INTO github_experiment_links VALUES (?, ?)", [(r[0], r[1]) for r in rows])
    # Preflight blocks: one host-fault block (error set), one regular block (error empty).
    hf = json.dumps({"error": "error: pytest_exit rc=2 output: boom", "signature": "sigHF", "main_sha": "m1"})
    reg = json.dumps({"error": "", "ids": ["tests/test_x.py::test_y"], "signature": "sigReg", "main_sha": "m2"})
    conn.executemany(
        "INSERT INTO nexus_initiative_log (tick_id, created_at, decision, source_kind, source_ref, detail) VALUES (?, ?, ?, 'open_issue', '1311', ?)",
        [("t1", _ts(11), "preflight_blocked", hf), ("t2", _ts(12), "preflight_blocked", reg),
         ("t3", _ts(12), "dispatched", None)])
    conn.commit()
    conn.close()


def run_cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=ROOT, timeout=120, env=os.environ.copy())


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "agent.db"
    build_db(path)
    return path


def report(db, since=SINCE, until=UNTIL):
    r = run_cli("--db", str(db), "--since", since, "--until", until, "--json")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_paid_retries_saved_counts(db):
    r = report(db)
    assert r["bare_error"] == 1
    saved = r["paid_retries_saved"]
    assert saved["host_faults"] == 1
    assert saved["preflight_host_fault_blocks"] == 1
    assert saved["total"] == 2


def test_paid_retries_saved_zero_when_no_host_faults(db):
    # Window with only a bare error and a regular preflight block: no host faults.
    r = report(db, "2026-08-01T00:00:00+00:00", "2026-08-03T00:00:00+00:00")
    assert r["bare_error"] == 1
    assert r["paid_retries_saved"]["total"] == 0


def test_markdown_output(db):
    out = run_cli("--db", str(db), "--since", SINCE, "--until", UNTIL).stdout
    assert "| bare_error | 1 |" in out
    assert "| paid_retries_saved.total | 2 |" in out
    assert "| paid_retries_saved.host_faults | 1 |" in out
    assert "| paid_retries_saved.preflight_host_fault_blocks | 1 |" in out


def test_missing_db_and_utc_validation(db, tmp_path):
    missing = run_cli("--db", str(tmp_path / "missing.db"), "--since", SINCE, "--until", UNTIL)
    assert missing.returncode == 2 and "database not found" in missing.stderr
    assert not (tmp_path / "missing.db").exists()
    for bad in ("2026-08-01T00:00:00", "2026-08-01T00:00:00+02:00", "not-a-date"):
        r = run_cli("--db", str(db), "--since", bad, "--until", UNTIL)
        assert r.returncode == 2 and "UTC" in r.stderr


def test_db_default_from_env(db, monkeypatch):
    monkeypatch.setenv("NEXUS_PROD_DB_SNAPSHOT", str(db))
    assert run_cli("--since", SINCE, "--until", UNTIL, "--json").returncode == 0


def test_count_host_fault_preflight_blocks_pure():
    from scripts.verify_issue_1324_followup import count_host_fault_preflight_blocks
    rows = [
        {"detail": json.dumps({"error": "error: pytest_exit rc=2 output: x"})},
        {"detail": json.dumps({"error": "error: exception OSError: y"})},
        {"detail": json.dumps({"error": ""})},
        {"detail": json.dumps({"error": "error: no_failed_ids rc=1"})},
        {"detail": "not json"},
        {"detail": json.dumps("just a string")},
        {"detail": None},
    ]
    assert count_host_fault_preflight_blocks(rows) == 2


def test_read_only(db):
    before = db.read_bytes()
    run_cli("--db", str(db), "--since", SINCE, "--until", UNTIL, "--json")
    assert db.read_bytes() == before
