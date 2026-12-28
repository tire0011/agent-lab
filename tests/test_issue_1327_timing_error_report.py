"""#1327: scripts/timing_error_report.py - temporary SQLite DB, no network."""
import json, os, subprocess, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.run_store import init_db  # noqa: E402

SCRIPT = ROOT / "scripts" / "timing_error_report.py"
CLOSED = "timing check failed closed: "
FAULT = CLOSED + "error: pytest_exit rc=2 output: boom"
SINCE, UNTIL = "2026-08-01T00:00:00+00:00", "2026-08-15T00:00:00+00:00"
def _ts(d): return f"2026-08-{d:02d}T00:00:00+00:00"
def build_db(path):
    conn = init_db(str(path))
    conn.execute("CREATE TABLE github_experiment_links (experiment_id TEXT PRIMARY KEY, issue_number INTEGER NOT NULL)")
    conn.execute("CREATE TABLE nexus_initiative_log (tick_id TEXT PRIMARY KEY, created_at TEXT, decision TEXT, source_kind TEXT, source_ref TEXT, detail TEXT)")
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
        ("e-u2", 1308, "needs_review", CLOSED + "error: exception OSError: y\nmain_sha=unknown", _ts(10)),
        ("e-old", 1309, "needs_review", CLOSED + "error", "2026-07-01T00:00:00+00:00"),
        ("e-new", 1310, "needs_review", FAULT + "\nmain_sha=eee555", "2026-09-01T00:00:00+00:00"),
    ]
    conn.executemany("INSERT INTO experiments (id, goal, status, created_at, error) VALUES (?, 'g', ?, ?, ?)",
                     [(r[0], r[2], r[4], r[3]) for r in rows])
    conn.executemany("INSERT INTO github_experiment_links VALUES (?, ?)", [(r[0], r[1]) for r in rows])
    d = lambda sha, sig="sig123": json.dumps({"ids": ["tests/test_x.py::test_y"], "signature": sig, "main_sha": sha})
    conn.executemany(
        "INSERT INTO nexus_initiative_log (tick_id, created_at, decision, source_kind, source_ref, detail) VALUES (?, ?, ?, 'open_issue', '1311', ?)",
        [("t1", _ts(11), "preflight_blocked", d("mainsha1")), ("t2", _ts(12), "preflight_blocked", d("mainsha2")),
         ("t0", "2026-07-01T00:00:00+00:00", "preflight_blocked", d("mainsha0", "sigOLD")), ("t3", _ts(12), "dispatched", None)])
    conn.commit(); conn.close()
def run_cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=ROOT, timeout=120, env=os.environ.copy())
@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "agent.db"; build_db(path); return path
def report(db, since=SINCE, until=UNTIL):
    r = run_cli("--db", str(db), "--since", since, "--until", until, "--json")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)
def test_counts_and_markdown(db):
    r = report(db)
    assert r["bare_error"] == 1
    assert r["by_kind"] == {"exception": 1, "no_failed_ids": 1, "pytest_exit": 6}
    assert r["host_faults"] == {"count": 7, "issues": [1303, 1305, 1305, 1306, 1306, 1307, 1308]}
    assert r["repeated_on_same_main"] == {"count": 1, "issues": [1305]}
    assert r["unknown_main"] == {"count": 2, "issues": [1307, 1308]}
    assert r["preflight_blocks"] == [{"signature": "sig123", "count": 2, "issues": [1311], "mains": 2, "first_test": "tests/test_x.py::test_y"}]
    out = run_cli("--db", str(db), "--since", SINCE, "--until", UNTIL).stdout
    assert "| bare_error | 1 | - |" in out and "| repeated_on_same_main | 1 | #1305 |" in out
    assert "| sig123 | 2 | #1311 | 2 | tests/test_x.py::test_y |" in out
    wide = report(db, "2026-01-01T00:00:00+00:00", "2027-01-01T00:00:00+00:00")
    assert wide["bare_error"] == 2 and wide["host_faults"]["count"] == 8
    assert [b["signature"] for b in wide["preflight_blocks"]] == ["sig123", "sigOLD"]
def test_missing_db_table_and_utc_validation(db, tmp_path):
    missing = run_cli("--db", str(tmp_path / "missing.db"), "--since", SINCE, "--until", UNTIL)
    assert missing.returncode != 0 and "database not found" in missing.stderr
    assert not (tmp_path / "missing.db").exists()
    bare = tmp_path / "bare.db"
    conn = init_db(str(bare))
    conn.execute("CREATE TABLE github_experiment_links (experiment_id TEXT PRIMARY KEY, issue_number INTEGER NOT NULL)")
    conn.commit(); conn.close()
    no_table = run_cli("--db", str(bare), "--since", SINCE, "--until", UNTIL)
    assert no_table.returncode != 0 and "nexus_initiative_log" in no_table.stderr
    for bad in ("2026-08-01T00:00:00", "2026-08-01T00:00:00+02:00", "not-a-date"):
        r = run_cli("--db", str(db), "--since", bad, "--until", UNTIL)
        assert r.returncode != 0 and "UTC" in r.stderr
    assert run_cli("--db", str(db), "--since", "2026-08-01T00:00:00Z", "--until", UNTIL, "--json").returncode == 0
def test_pure_function_and_db_default(db, monkeypatch):
    from scripts.timing_error_report import count_timing_errors
    rows = [{"id": x, "issue": 1, "status": "needs_review", "created_at": _ts(d), "error": e}
            for x, d, e in (("a", 2, CLOSED + "error"), ("b", 3, FAULT + "\nmain_sha=s1"), ("c", 4, FAULT + "\nmain_sha=s1"))]
    r = count_timing_errors(rows, [])
    assert r["bare_error"] == 1 and r["repeated_on_same_main"]["count"] == 1
    assert r["preflight_blocks"] == []
    monkeypatch.setenv("NEXUS_PROD_DB_SNAPSHOT", str(db))
    assert run_cli("--since", SINCE, "--until", UNTIL, "--json").returncode == 0

def test_utc_normalization_forms():
    # #1334: UTC forms fromisoformat accepts (3.11+ directly; _utc normalizes
    # them on older Pythons) that SQLite julianday() cannot parse raw.
    from scripts.timing_error_report import _utc
    for raw in ("2026-08-01T00:00:00+00:00", "2026-08-01T00:00:00+0000",
                "20260801T000000Z", "2026-08-01T00:00:00Z",
                "2026-08-01T00:00:00+00:00:00", "20260801T000000+0000"):
        dt = _utc(raw)
        assert dt is not None and dt.isoformat() == "2026-08-01T00:00:00+00:00", raw
    for bad in ("2026-08-01T00:00:00", "2026-08-01T00:00:00+02:00",
                "2026-08-01T00:00:00+0200", "not-a-date"):
        assert _utc(bad) is None, bad

def test_nonstandard_bounds_normalized_in_queries(db):
    # Raw strings above make julianday() return NULL (silent zeros); the
    # normalized isoformat bounds must give the same report as the plain forms.
    base = report(db)
    assert base["host_faults"]["count"] > 0
    for since, until in [("2026-08-01T00:00:00+0000", "2026-08-15T00:00:00+0000"),
                         ("20260801T000000Z", "20260815T000000Z"),
                         ("2026-08-01T00:00:00+00:00:00", "2026-08-15T00:00:00+00:00:00")]:
        assert report(db, since, until) == base

def test_repeated_on_same_main_lower_bound(db):
    from scripts.timing_error_report import count_timing_errors
    assert "lower bound" in (count_timing_errors.__doc__ or "")
    out = run_cli("--db", str(db), "--since", SINCE, "--until", UNTIL).stdout
    assert "lower bound" in out
    # A later paid retry that succeeded or failed without a main_sha marker is
    # not counted, so repeated_on_same_main stays a lower bound.
    rows = [
        {"id": "a", "issue": 1, "status": "needs_review", "created_at": _ts(2), "error": FAULT + "\nmain_sha=s1"},
        {"id": "b", "issue": 1, "status": "succeeded", "created_at": _ts(3), "error": ""},
        {"id": "c", "issue": 1, "status": "needs_review", "created_at": _ts(4), "error": "unrelated review error"},
    ]
    r = count_timing_errors(rows, [])
    assert r["host_faults"] == {"count": 1, "issues": [1]}
    assert r["repeated_on_same_main"] == {"count": 0, "issues": []}


@pytest.mark.parametrize("failure", ["KeyboardInterrupt", "RuntimeError", "sqlite3.OperationalError"])
def test_restart_after_second_query_failure(db, failure):
    args = ("--db", str(db), "--since", SINCE, "--until", UNTIL)
    before = db.read_bytes()
    code = f"""
import runpy, sqlite3, sys
connect = sqlite3.connect
class Broken(sqlite3.Connection):
    def execute(self, sql, *args):
        if 'nexus_initiative_log' in sql:
            raise {failure}('second query failed')
        return super().execute(sql, *args)
sqlite3.connect = lambda *a, **kw: connect(*a, factory=Broken, **kw)
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    result = subprocess.run([sys.executable, "-c", code, SCRIPT, *args], capture_output=True, text=True)
    assert result.returncode and "second query failed" in result.stderr and not result.stdout
    first, second = run_cli(*args), run_cli(*args)
    assert first.returncode == second.returncode == 0 and first.stdout == second.stdout
    assert db.read_bytes() == before
