"""#1327: scripts/timing_error_report.py - temporary SQLite DB, no network."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.run_store import init_db  # noqa: E402

SCRIPT = ROOT / "scripts" / "timing_error_report.py"
CLOSED = "timing check failed closed: "
FAULT = CLOSED + "error: pytest_exit rc=2 output: boom"
SINCE, UNTIL = "2026-08-01T00:00:00+00:00", "2026-08-15T00:00:00+00:00"
LINKS_DDL = ("CREATE TABLE github_experiment_links (experiment_id TEXT PRIMARY KEY, issue_number INTEGER NOT NULL)")

def _ts(day): return f"2026-08-{day:02d}T00:00:00+00:00"

def build_db(path):
    conn = init_db(str(path))
    conn.execute(LINKS_DDL)
    conn.execute("CREATE TABLE nexus_initiative_log (tick_id TEXT PRIMARY KEY,"
                 " created_at TEXT, decision TEXT, source_kind TEXT, source_ref TEXT,"
                 " detail TEXT)")
    rows = [
        ("e-bare", 1301, "needs_review", CLOSED + "error", _ts(2)),
        ("e-kind", 1302, "needs_review", CLOSED + "error: no_failed_ids rc=1", _ts(3)),
        ("e-fault", 1303, "needs_review", FAULT + "\nmain_sha=aaa111", _ts(4)),
        ("e-other", 1304, "needs_review", "unrelated review error", _ts(4)),
        ("e-r1", 1305, "needs_review", FAULT + "\nmain_sha=bbb222", _ts(5)),
        ("e-r2", 1305, "needs_review", FAULT + "\nmain_sha=bbb222", _ts(6)),
        ("e-d1", 1306, "needs_review", FAULT + "\nmain_sha=ccc333", _ts(7)),
        ("e-d2", 1306, "needs_review", FAULT + "\nmain_sha=ddd444", _ts(8)),
        ("e-u1", 1307, "needs_review", FAULT, _ts(9)),
        ("e-u2", 1308, "needs_review",
         CLOSED + "error: exception OSError: y\nmain_sha=unknown", _ts(10)),
        ("e-old", 1309, "needs_review", CLOSED + "error", "2026-07-01T00:00:00+00:00"),
        ("e-new", 1310, "needs_review", FAULT + "\nmain_sha=eee555",
         "2026-09-01T00:00:00+00:00"),
    ]
    conn.executemany("INSERT INTO experiments (id, goal, status, created_at, error)"
                     " VALUES (?, 'g', ?, ?, ?)",
                     [(r[0], r[2], r[4], r[3]) for r in rows])
    conn.executemany("INSERT INTO github_experiment_links VALUES (?, ?)",
                     [(r[0], r[1]) for r in rows])

    def detail(sha, sig="sig123"):
        return json.dumps({"ids": ["tests/test_x.py::test_y"], "signature": sig, "main_sha": sha})

    conn.executemany(
        "INSERT INTO nexus_initiative_log (tick_id, created_at, decision, source_kind,"
        " source_ref, detail) VALUES (?, ?, ?, 'open_issue', '1311', ?)",
        [("t1", _ts(11), "preflight_blocked", detail("mainsha1")),
         ("t2", _ts(12), "preflight_blocked", detail("mainsha2")),
         ("t0", "2026-07-01T00:00:00+00:00", "preflight_blocked",
          detail("mainsha0", "sigOLD")),
         ("t3", _ts(12), "dispatched", None)])
    conn.commit()
    conn.close()

def run_cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True,
                          cwd=ROOT, timeout=120, env=os.environ.copy())

@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "agent.db"
    build_db(path)
    return path

def report(db, since=SINCE, until=UNTIL):
    result = run_cli("--db", str(db), "--since", since, "--until", until, "--json")
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)

def test_counts(db):
    r = report(db)
    # One fixture row each: bare error, known reason code, host fault, unrelated
    # needs_review error (e-other counts nowhere); e-old lies outside the window.
    assert r["bare_error"] == 1
    assert r["by_kind"] == {"exception": 1, "no_failed_ids": 1, "pytest_exit": 6}
    assert r["host_faults"] == {"count": 7,
                                "issues": [1303, 1305, 1305, 1306, 1306, 1307, 1308]}
    # Same main: e-r1 followed by e-r2; different mains (e-d1/e-d2): no repeat.
    # Missing/"unknown" marker (e-u1/e-u2) -> unknown_main.
    assert r["repeated_on_same_main"] == {"count": 1, "issues": [1305]}
    assert r["unknown_main"] == {"count": 2, "issues": [1307, 1308]}
    # Two preflight rows, one signature, two mains -> one group, count 2 (t0/sigOLD
    # is outside the window, t3 is not preflight_blocked).
    assert r["preflight_blocks"] == [{
        "signature": "sig123", "count": 2, "issues": [1311], "mains": 2,
        "first_test": "tests/test_x.py::test_y"}]
    out = run_cli("--db", str(db), "--since", SINCE, "--until", UNTIL).stdout
    assert "| bare_error | 1 | - |" in out  # Markdown table
    assert "| repeated_on_same_main | 1 | #1305 |" in out
    assert "| sig123 | 2 | #1311 | 2 | tests/test_x.py::test_y |" in out
    # Rows outside the window are ignored: the wide window adds e-old, e-new, t0.
    wide = report(db, "2026-01-01T00:00:00+00:00", "2027-01-01T00:00:00+00:00")
    assert wide["bare_error"] == 2 and wide["host_faults"]["count"] == 8
    assert [b["signature"] for b in wide["preflight_blocks"]] == ["sig123", "sigOLD"]

def test_missing_database_or_table_exits_nonzero(tmp_path):
    missing = run_cli("--db", str(tmp_path / "missing.db"),
                      "--since", SINCE, "--until", UNTIL)
    assert missing.returncode != 0 and "database not found" in missing.stderr
    assert not (tmp_path / "missing.db").exists()  # read-only open never creates it
    bare = tmp_path / "bare.db"
    conn = init_db(str(bare))
    conn.execute(LINKS_DDL)
    conn.commit()
    conn.close()  # still no nexus_initiative_log table
    no_table = run_cli("--db", str(bare), "--since", SINCE, "--until", UNTIL)
    assert no_table.returncode != 0 and "nexus_initiative_log" in no_table.stderr

def test_pure_function_and_db_default(db, monkeypatch):
    from scripts.timing_error_report import count_timing_errors
    rows = [{"id": x, "issue": 1, "status": "needs_review", "created_at": _ts(d), "error": e}
            for x, d, e in (("a", 2, CLOSED + "error"), ("b", 3, FAULT + "\nmain_sha=s1"),
                            ("c", 4, FAULT + "\nmain_sha=s1"))]
    r = count_timing_errors(rows, [])
    assert r["bare_error"] == 1 and r["repeated_on_same_main"]["count"] == 1  # b -> c
    assert r["preflight_blocks"] == []
    monkeypatch.setenv("NEXUS_PROD_DB_SNAPSHOT", str(db))
    assert run_cli("--since", SINCE, "--until", UNTIL, "--json").returncode == 0
