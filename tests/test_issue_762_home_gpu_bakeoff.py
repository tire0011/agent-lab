"""Issue #762: home-gpu part 4a - bake-off --via home-gpu / --collect.

``--via home-gpu`` submits one ``bakeoff_prompt`` job per bake-off fixture case
through ``modules.home_gpu.submit_job``; the payload is the micro-task prompt
plus the base commit id only. It writes no rows. ``--collect`` applies each
answered SEARCH/REPLACE edit with the same SR applier and test checker as the
VM path in a temporary worktree at the base commit and writes the normal
``local_replay_units`` row with ``host='home-gpu'``; unanswered jobs stay
``queued`` and are never scored.

The real-git tests build a throwaway repo (base + two merged commits) and real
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
from modules.mailbox import core as mailbox_core
from modules.run_store import init_db

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("bakeoff_script_762",
                                              ROOT / "scripts/local_model_bakeoff.py")
assert SPEC and SPEC.loader
bakeoff = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bakeoff)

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
COLORS = "pkg/colors.py"
BASE_COLORS = "def red():\n    return 0\n"
MERGED_COLORS = "def red():\n    return 255\n"
TEST_COLORS = "from pkg import colors\n\n\ndef test_red():\n    assert colors.red() == 255\n"
GOAL_SHAPES = "GitHub Issue #42: shapes compute real values"
GOAL_COLORS = "GitHub Issue #43: colors compute real values"

# Valid SR answers: the shapes case gets both functions fixed (the case's merged
# tests only all pass then), the colors case its one function.
SR_ANSWER_SHAPES = (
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
SR_ANSWER_COLORS = (
    f"{COLORS}\n"
    "<<<<<<< SEARCH\n"
    "def red():\n"
    "    return 0\n"
    "=======\n"
    "def red():\n"
    "    return 255\n"
    ">>>>>>> REPLACE\n"
)
SR_ANSWERS = {"exp-1": SR_ANSWER_SHAPES, "exp-2": SR_ANSWER_COLORS}
MALFORMED_ANSWER = "I would fix the function, but here is prose."
FIXTURE = [{"experiment_id": "exp-1"}, {"experiment_id": "exp-2"}]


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
    _write(repo, COLORS, BASE_COLORS)
    _write(repo, "README.md", "base\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    _write(repo, SHAPES, MERGED_SHAPES)
    _write(repo, "tests/test_shapes.py", TEST_SHAPES)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "merged shapes (#42)")
    merge1 = _git(repo, "rev-parse", "HEAD")
    _write(repo, COLORS, MERGED_COLORS)
    _write(repo, "tests/test_colors.py", TEST_COLORS)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "merged colors (#43)")
    return repo, base, merge1, _git(repo, "rev-parse", "HEAD")


def add_experiment(db_path, experiment_id, goal, *, merged, base,
                   ended_at="2026-11-01T00:00:00+00:00"):
    conn = sqlite3.connect(db_path)
    with conn:
        conn.execute(
            "INSERT INTO experiments (id, goal, status, created_at, implementation_provider, "
            "base_commit_sha) VALUES (?, ?, 'succeeded', ?, 'codex', ?)",
            (experiment_id, goal, ended_at, base),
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
    repo, base, merge1, merge2 = make_repo(tmp_path)
    add_experiment(db_path, "exp-1", GOAL_SHAPES, merged=merge1, base=base)
    add_experiment(db_path, "exp-2", GOAL_COLORS, merged=merge2, base=base)
    mailbox = tmp_path / "mailbox"
    (mailbox / "inbox").mkdir(parents=True)
    fixture_path = tmp_path / "fixture.json"
    fixture_path.write_text(json.dumps(FIXTURE), encoding="utf-8")
    return {"tmp": tmp_path, "db": db_path, "repo": repo, "base": base,
            "mailbox": mailbox, "fixture_path": fixture_path}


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


def _submit(ws, **kwargs):
    return bakeoff.submit_home_gpu_bakeoff(
        FIXTURE, db_path=ws["db"], repo_root=ws["repo"],
        mailbox_dir=ws["mailbox"], commit=False, **kwargs)


def _collect(ws, **kwargs):
    return bakeoff.collect_home_gpu_bakeoff(
        db_path=ws["db"], repo_root=ws["repo"], mailbox_dir=ws["mailbox"], **kwargs)


def _cases(ws):
    return _rows(ws["db"], "SELECT job_id, experiment_id, file, symbol, status "
                           "FROM local_bakeoff_home_gpu_cases ORDER BY experiment_id")


def _write_replies_for_all(ws, answer_by_experiment=SR_ANSWERS):
    for case in _cases(ws):
        _write_reply(ws["mailbox"], case["job_id"], answer_by_experiment[case["experiment_id"]])


# ---- --via home-gpu: N cases give N inbox files and no rows -------------------


def test_n_cases_give_n_inbox_files_and_no_rows(workspace):
    report = _submit(workspace)
    # One bake-off case per fixture entry (the VM path scores max_units=1 per
    # experiment): two cases, two jobs.
    assert report["submitted"] == 2 and report["fallback"] == 0
    assert report["kind"] == "bakeoff_prompt"
    inbox = _inbox(workspace["mailbox"])
    assert len(inbox) == 2
    assert {meta["kind"] for meta, _ in inbox} == {"bakeoff_prompt"}
    assert {meta["to"] for meta, _ in inbox} == {"home-gpu"}
    for meta, payload in inbox:
        # The prompt plus the base commit id only: no file content leaves the VM.
        assert set(payload) == {"prompt", "base_commit"}
        assert payload["base_commit"] == workspace["base"]
        assert "pkg/" in payload["prompt"]
        assert BASE_SHAPES not in payload["prompt"]
        assert BASE_COLORS not in payload["prompt"]
    # Submission writes no rows - neither replay units nor bake-off rows.
    assert _unit_rows(workspace["db"]) == []
    assert _rows(workspace["db"], "SELECT * FROM local_model_bakeoffs") == []
    jobs = _rows(workspace["db"], "SELECT job_id, kind, status FROM home_gpu_jobs")
    assert len(jobs) == 2
    assert {j["kind"] for j in jobs} == {"bakeoff_prompt"}
    assert all(j["status"] == "queued" for j in jobs)


def test_cli_via_home_gpu_writes_inbox_files_and_no_rows(workspace, capsys):
    code = bakeoff.main([
        "--via", "home-gpu", "--db-path", workspace["db"], "--repo-root", workspace["repo"],
        "--fixture", str(workspace["fixture_path"]), "--mailbox-dir", str(workspace["mailbox"]),
        "--no-commit",
    ])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["submitted"] == 2 and report["via"] == "home-gpu"
    assert len(_inbox(workspace["mailbox"])) == 2
    assert _unit_rows(workspace["db"]) == []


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


def test_collect_with_fixture_replies_writes_home_gpu_rows(workspace):
    _submit(workspace)
    _write_replies_for_all(workspace)
    report = _collect(workspace)
    assert report["written"] == 2 and report["waiting"] == []
    rows = _unit_rows(workspace["db"], host="home-gpu")
    assert len(rows) == 2
    assert {r["experiment_id"] for r in rows} == {"exp-1", "exp-2"}
    for row in rows:
        assert row["host"] == "home-gpu"
        assert row["status"] == "scored"
        assert row["applied"] == 1 and row["compiled"] == 1
        assert row["has_tests"] == 1 and row["tests_passed"] == 1
        assert row["error"] is None
        assert row["model"] == "pc-9b"
        assert row["prompt_tokens"] == 100
        assert row["seconds"] == 10.0
    by_experiment = {r["experiment_id"]: r for r in rows}
    assert by_experiment["exp-1"]["tests_total"] == 2
    assert by_experiment["exp-1"]["tests_ok"] == 2
    assert by_experiment["exp-2"]["tests_total"] == 1
    # The VM rows are untouched: no vm row exists for these units.
    assert _unit_rows(workspace["db"], host="vm") == []
    # The cases are marked collected.
    assert all(c["status"] == "collected" for c in _cases(workspace))


def test_missing_replies_stay_queued_and_are_not_scored(workspace):
    _submit(workspace)
    report = _collect(workspace)  # nothing in the outbox
    assert report["written"] == 0
    assert len(report["waiting"]) == 2
    assert all(w["status"] == "queued" for w in report["waiting"])
    assert _unit_rows(workspace["db"]) == []
    # The jobs are still queued, not failed.
    jobs = _rows(workspace["db"], "SELECT status FROM home_gpu_jobs")
    assert all(j["status"] == "queued" for j in jobs)
    # A later collect picks the answered jobs up.
    _write_replies_for_all(workspace)
    again = _collect(workspace)
    assert again["written"] == 2
    assert len(_unit_rows(workspace["db"], host="home-gpu")) == 2


def test_partial_replies_score_only_the_answered_case(workspace):
    _submit(workspace)
    answered = _cases(workspace)[0]
    _write_reply(workspace["mailbox"], answered["job_id"],
                 SR_ANSWERS[answered["experiment_id"]])
    report = _collect(workspace)
    assert report["written"] == 1
    assert len(report["waiting"]) == 1 and report["waiting"][0]["status"] == "queued"
    rows = _unit_rows(workspace["db"], host="home-gpu")
    assert len(rows) == 1
    assert rows[0]["experiment_id"] == answered["experiment_id"]


def test_malformed_reply_writes_a_format_failure_row(workspace):
    _submit(workspace)
    case = _cases(workspace)[0]
    _write_reply(workspace["mailbox"], case["job_id"], MALFORMED_ANSWER)
    report = _collect(workspace)
    assert report["written"] == 1
    rows = _unit_rows(workspace["db"], host="home-gpu")
    assert len(rows) == 1
    row = rows[0]
    assert row["host"] == "home-gpu"
    assert row["status"] == "error"
    assert row["applied"] == 0 and row["tests_passed"] == 0
    assert row["format_rounds"] == 1
    assert "SEARCH/REPLACE" in row["error"]


def test_repeated_collect_does_not_write_a_case_twice(workspace):
    _submit(workspace)
    _write_replies_for_all(workspace)
    assert _collect(workspace)["written"] == 2
    again = _collect(workspace)
    assert again["written"] == 0 and len(again["skipped"]) == 0
    assert len(_unit_rows(workspace["db"], host="home-gpu")) == 2


def test_collect_via_cli(workspace, capsys):
    _submit(workspace)
    _write_replies_for_all(workspace)
    code = bakeoff.main([
        "--collect", "--db-path", workspace["db"], "--repo-root", workspace["repo"],
        "--mailbox-dir", str(workspace["mailbox"]),
    ])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["written"] == 2
    assert len(_unit_rows(workspace["db"], host="home-gpu")) == 2
