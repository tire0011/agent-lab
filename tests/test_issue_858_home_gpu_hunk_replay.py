"""Issue #858: home-gpu part 4b - hunk replay --via home-gpu / --collect.

``--via home-gpu`` submits one ``hunk_replay`` job per hunk case through
``modules.home_gpu.submit_job``; the payload is the micro-task prompt plus the
base commit id only. It writes no replay rows. ``--collect`` applies each
answered SEARCH/REPLACE edit with the existing SR applier in a temporary
worktree at the base commit, runs the case's merged tests and writes the normal
``local_replay_units`` row with ``host='home-gpu'``; summaries in
``local_replays_list`` group by host.

The real-git tests build a throwaway repo (base + merged commit) and real
experiment rows; the merged tests run for real with pytest in a worktree.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import subprocess
from pathlib import Path

import pytest

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules import home_gpu
from modules import local_shadow_replay as lsr
from modules import local_shadow_replay_hunks as lsh
from modules.mailbox import core as mailbox_core
from modules.run_store import init_db

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("hunk_replay_script_858",
                                              ROOT / "scripts/hunk_replay.py")
assert SPEC and SPEC.loader
hunk_replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hunk_replay)

SHAPES = "pkg/shapes.py"
BASE_SHAPES = "import math\n\n\ndef area(r):\n    return 0\n\n\ndef perimeter(r):\n    return 0\n"
MERGED_SHAPES = (
    "import math\n\n\ndef area(r):\n    return math.pi * r * r\n\n\n"
    "def perimeter(r):\n    return 2 * math.pi * r\n"
)
TEST_SHAPES = (
    "import math\n\nfrom pkg import shapes\n\n\n"
    "def test_area():\n    assert shapes.area(1) == math.pi\n\n\n"
    "def test_perimeter():\n    assert shapes.perimeter(1) == 2 * math.pi\n"
)
GOAL = "GitHub Issue #42: shapes compute real values"

# A valid SR answer for the shapes case: both functions fixed, so the case's
# merged tests (pytest -k shapes) pass.
SR_ANSWER = (
    f"{SHAPES}\n"
    "<<<<<<< SEARCH\n"
    "def area(r):\n"
    "    return 0\n"
    "=======\n"
    "def area(r):\n"
    "    return math.pi * r * r\n"
    ">>>>>>> REPLACE\n"
    f"{SHAPES}\n"
    "<<<<<<< SEARCH\n"
    "def perimeter(r):\n"
    "    return 0\n"
    "=======\n"
    "def perimeter(r):\n"
    "    return 2 * math.pi * r\n"
    ">>>>>>> REPLACE\n"
)
MALFORMED_ANSWER = "I would change area to return math.pi * r * r, but here is prose."


def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _write(root, rel, text):
    path = Path(root) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_repo(root):
    repo = str(Path(root) / "repo")
    os.makedirs(repo)
    _git(repo, "init", "-q", "-b", "main")
    _write(repo, "pkg/__init__.py", "")
    _write(repo, SHAPES, BASE_SHAPES)
    _write(repo, "README.md", "base\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    _write(repo, SHAPES, MERGED_SHAPES)
    _write(repo, "tests/test_shapes.py", TEST_SHAPES)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "merged shapes (#42)")
    return repo, base, _git(repo, "rev-parse", "HEAD")


def add_experiment(db_path, experiment_id, *, merged, base,
                   ended_at="2026-11-01T00:00:00+00:00"):
    conn = sqlite3.connect(db_path)
    with conn:
        conn.execute(
            "INSERT INTO experiments (id, goal, status, created_at, implementation_provider, "
            "base_commit_sha) VALUES (?, ?, 'succeeded', ?, 'codex', ?)",
            (experiment_id, GOAL, ended_at, base),
        )
        conn.execute(
            "INSERT INTO experiment_adoptions (id, experiment_id, status, ended_at, "
            "integrated_commit_sha, created_at, updated_at) VALUES (?, ?, 'adopted', ?, ?, ?, ?)",
            (f"ad-{experiment_id}", experiment_id, ended_at, merged, ended_at, ended_at),
        )
    conn.close()


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("NEXUS_HOME_GPU", "1")
    monkeypatch.setenv(lsr.ENV_WORKTREE_DIR, str(tmp_path / "worktrees"))
    db_path = str(tmp_path / "agent.db")
    init_db(db_path).close()
    repo, base, merged = make_repo(tmp_path)
    add_experiment(db_path, "exp-1", merged=merged, base=base)
    mailbox = tmp_path / "mailbox"
    (mailbox / "inbox").mkdir(parents=True)
    return {"tmp": tmp_path, "db": db_path, "repo": repo, "base": base, "merged": merged,
            "mailbox": mailbox}


def _inbox(mailbox) -> list[tuple[dict, dict]]:
    out = []
    for path in sorted((Path(mailbox) / "inbox").glob("*.md")):
        meta, body = mailbox_core.parse_front_matter(path.read_text(encoding="utf-8"))
        out.append((meta, json.loads(body)))
    return out


def _rows(db_path, sql, args=()):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, args)]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def _unit_rows(db_path, host=None):
    sql = "SELECT * FROM local_replay_units"
    if host is not None:
        sql += " WHERE host=?"
        return _rows(db_path, sql, (host,))
    return _rows(db_path, sql)


def _write_reply(mailbox, job_id, answer, *, model="pc-9b", prompt=100, completion=50,
                 seconds=10.0):
    outbox = Path(mailbox) / "outbox"
    outbox.mkdir(exist_ok=True)
    (outbox / f"reply-{job_id}.md").write_text(
        "---\n"
        f"reply_to: {job_id}\nstatus: done\nmodel: {model}\nprompt_tokens: {prompt}\n"
        f"completion_tokens: {completion}\nseconds: {seconds}\n"
        "---\n"
        f"{answer}",
        encoding="utf-8",
    )


def _submit(ws, experiment_ids=("exp-1",), **kwargs):
    return hunk_replay.submit_home_gpu_hunks(
        list(experiment_ids), db_path=ws["db"], repo_root=ws["repo"],
        mailbox_dir=ws["mailbox"], commit=False, **kwargs)


def _collect(ws, **kwargs):
    return hunk_replay.collect_home_gpu_hunks(
        db_path=ws["db"], repo_root=ws["repo"], mailbox_dir=ws["mailbox"], **kwargs)


def _job_ids(ws):
    return [r["job_id"] for r in _rows(ws["db"], "SELECT job_id FROM home_gpu_jobs WHERE kind=?",
                                      (hunk_replay.KIND,))]


# ---- --via home-gpu: N cases give N inbox files and no rows -------------------


def test_n_cases_give_n_inbox_files_and_no_rows(workspace):
    report = _submit(workspace)
    # The shapes merge has two units (area, perimeter): two cases, two jobs.
    assert report["submitted"] == 2 and report["fallback"] == 0
    inbox = _inbox(workspace["mailbox"])
    assert len(inbox) == 2
    assert {meta["kind"] for meta, _ in inbox} == {"hunk_replay"}
    assert {meta["to"] for meta, _ in inbox} == {"home-gpu"}
    for meta, payload in inbox:
        # The prompt plus the base commit id only: no repo data beyond what the
        # VM path already sends to the local model.
        assert set(payload) == {"prompt", "base_commit"}
        assert payload["base_commit"] == workspace["base"]
        assert SHAPES in payload["prompt"]
        assert BASE_SHAPES not in payload["prompt"]  # no file content leaves the VM
    # Submission writes no replay rows.
    assert _unit_rows(workspace["db"]) == []
    assert _unit_rows(workspace["db"], host="home-gpu") == []


def test_submit_requires_the_home_gpu_flag(workspace, monkeypatch):
    monkeypatch.delenv("NEXUS_HOME_GPU")
    with pytest.raises(home_gpu.HomeGpuDisabled):
        _submit(workspace)
    assert _inbox(workspace["mailbox"]) == []


def test_resubmitting_does_not_double_the_jobs(workspace):
    first = _submit(workspace)
    second = _submit(workspace)
    assert first["submitted"] == 2
    assert second["skipped"] == 2 and second["submitted"] == 0
    assert len(_inbox(workspace["mailbox"])) == 2


# ---- --collect -----------------------------------------------------------------


def test_valid_sr_reply_passing_the_case_test_writes_a_passing_home_gpu_row(workspace):
    _submit(workspace)
    for job_id in _job_ids(workspace):
        _write_reply(workspace["mailbox"], job_id, SR_ANSWER)
    report = _collect(workspace)
    assert report["written"] == 2 and report["waiting"] == []
    rows = _unit_rows(workspace["db"], host="home-gpu")
    assert len(rows) == 2
    for row in rows:
        assert row["host"] == "home-gpu"
        assert row["status"] == "scored"
        assert row["applied"] == 1 and row["compiled"] == 1
        assert row["has_tests"] == 1
        assert row["tests_passed"] == 1 and row["tests_ok"] == 2 and row["tests_total"] == 2
        assert row["error"] is None
        assert row["model"] == "pc-9b"
        assert row["prompt_tokens"] == 100
        assert row["seconds"] == 10.0
    # The VM rows are untouched: no vm row exists for these units.
    assert _unit_rows(workspace["db"], host="vm") == []


def test_malformed_reply_writes_a_format_failure_row(workspace):
    _submit(workspace)
    for job_id in _job_ids(workspace):
        _write_reply(workspace["mailbox"], job_id, MALFORMED_ANSWER)
    report = _collect(workspace)
    assert report["written"] == 2
    rows = _unit_rows(workspace["db"], host="home-gpu")
    assert len(rows) == 2
    for row in rows:
        assert row["host"] == "home-gpu"
        assert row["status"] == "error"
        assert row["applied"] == 0 and row["tests_passed"] == 0
        assert row["format_rounds"] == 1
        assert "SEARCH/REPLACE" in row["error"]


def test_unanswered_jobs_write_no_row(workspace):
    _submit(workspace)
    report = _collect(workspace)  # nothing in the outbox
    assert report["written"] == 0
    assert len(report["waiting"]) == 2
    assert all(w["status"] == "queued" for w in report["waiting"])
    assert _unit_rows(workspace["db"]) == []
    # A later collect picks the answered job up.
    for job_id in _job_ids(workspace):
        _write_reply(workspace["mailbox"], job_id, SR_ANSWER)
    again = _collect(workspace)
    assert again["written"] == 2
    assert len(_unit_rows(workspace["db"], host="home-gpu")) == 2


def test_repeated_collect_does_not_write_a_case_twice(workspace):
    _submit(workspace)
    for job_id in _job_ids(workspace):
        _write_reply(workspace["mailbox"], job_id, SR_ANSWER)
    assert _collect(workspace)["written"] == 2
    again = _collect(workspace)
    assert again["written"] == 0 and len(again["skipped"]) == 0
    assert len(_unit_rows(workspace["db"], host="home-gpu")) == 2


# ---- summaries in local_replays_list group by host ------------------------------


def test_unit_variant_summary_groups_by_host(workspace):
    # One VM row for the same unit, then the home-GPU row for it.
    from tests.test_issue_649_hunk_replay import FakeClient, FakeWorker

    lsr.replay("exp-1", repo_root=workspace["repo"], db_path=workspace["db"], variant="v1",
               client=FakeClient(), worker_factory=lambda _c: FakeWorker({SHAPES: MERGED_SHAPES}),
               unit="hunk")
    _submit(workspace, variant="v1")
    for job_id in _job_ids(workspace):
        _write_reply(workspace["mailbox"], job_id, SR_ANSWER)
    _collect(workspace)
    stats = lsh.unit_variant_summary(db_path=workspace["db"])
    by_host = {(s["prompt_variant"], s["host"]): s for s in stats}
    assert set(by_host) == {("v1", "vm"), ("v1", "home-gpu")}
    assert by_host[("v1", "vm")]["tests_passed"] == 2
    assert by_host[("v1", "home-gpu")]["tests_passed"] == 2
    # The home-GPU rows coexist with the VM rows of the same units.
    assert len(_unit_rows(workspace["db"], host="vm")) == 2
    assert len(_unit_rows(workspace["db"], host="home-gpu")) == 2


def test_old_units_table_is_rebuilt_with_host_in_the_unique_key(tmp_path):
    """A pre-#858 ``local_replay_units`` table must allow a home-GPU row next to
    the VM row of the same unit."""
    path = str(tmp_path / "old.db")
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE local_replay_units (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "experiment_id TEXT NOT NULL, file TEXT NOT NULL, symbol TEXT NOT NULL, "
        "prompt_variant TEXT NOT NULL, model TEXT NOT NULL DEFAULT '', "
        "applied INTEGER NOT NULL DEFAULT 0, compiled INTEGER NOT NULL DEFAULT 0, "
        "tests_passed INTEGER NOT NULL DEFAULT 0, overlap REAL NOT NULL DEFAULT 0, "
        "seconds REAL NOT NULL DEFAULT 0, prompt_tokens INTEGER NOT NULL DEFAULT 0, "
        "cached_tokens INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, "
        "UNIQUE(experiment_id, file, symbol, prompt_variant))")
    conn.execute(
        "INSERT INTO local_replay_units (experiment_id, file, symbol, prompt_variant, "
        "created_at) VALUES ('exp-1', 'pkg/shapes.py', 'area', 'v1', '2026-11-01T00:00:00Z')")
    conn.commit()
    conn.close()
    init_db(path).close()
    init_db(path).close()  # idempotent
    conn = sqlite3.connect(path)
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(local_replay_units)")}
        assert "host" in columns
        # The old VM row reads as host='vm' and a home-GPU row coexists with it.
        assert conn.execute(
            "SELECT host FROM local_replay_units WHERE experiment_id='exp-1'").fetchone()[0] == "vm"
        conn.execute(
            "INSERT INTO local_replay_units (experiment_id, file, symbol, prompt_variant, host, "
            "created_at) VALUES ('exp-1', 'pkg/shapes.py', 'area', 'v1', 'home-gpu', "
            "'2026-11-02T00:00:00Z')")
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM local_replay_units").fetchone()[0] == 2
    finally:
        conn.close()


def test_local_replays_list_groups_unit_summaries_by_host(workspace):
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    import api
    from modules.operations_registry import OperationsRegistry

    _submit(workspace, variant="v1")
    for job_id in _job_ids(workspace):
        _write_reply(workspace["mailbox"], job_id, SR_ANSWER)
    _collect(workspace)

    service = MagicMock()
    service.db_path = workspace["db"]
    mailbox = MagicMock()
    mailbox.recover_after_restart.return_value = None
    api.app.dependency_overrides[api.get_experiment_service] = lambda: service
    api.app.dependency_overrides[api.get_codex_service] = lambda: MagicMock()
    api.app.dependency_overrides[api.get_mailbox_task_service] = lambda: mailbox
    try:
        response = TestClient(api.app).get("/local-replays", headers={"x-api-key": "test-key"})
        assert response.status_code == 200, response.text
        hosts = {s["host"] for s in response.json()["unit_variants"]}
        assert hosts == {"home-gpu"}
    finally:
        api.app.dependency_overrides.clear()

    registry = OperationsRegistry(experiment_service=MagicMock(), db_path=workspace["db"])
    try:
        text = "\n".join(registry.execute("local_replays_list", {"limit": 5}).output_lines)
        assert "hunk variant v1 [home-gpu]:" in text
    finally:
        registry.close()
