"""Open Nexus PRs whose issue is closed or split are closed too, so finished or
replaced work does not leave PRs behind."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from modules.nexus_initiative import (
    DECISION_SPLIT,
    KIND_ISSUE,
    Candidate,
    InitiativeDecision,
    NexusInitiativeService,
)


def _service(tmp_path: Path, pulls, closer):
    return NexusInitiativeService(
        db_path=str(tmp_path / "initiative.db"),
        experiment_service=SimpleNamespace(repo_root=str(tmp_path)),
        controller=SimpleNamespace(handle_issue=MagicMock()),
        issue_lister=lambda: [{"number": 10, "title": "open", "body": ""}],
        pr_lister=lambda: pulls,
        stale_pr_closer=closer,
        reflection_sweep=lambda **kwargs: None,
    )


def test_closes_only_nexus_prs_of_issues_that_are_not_open(tmp_path: Path):
    pulls = [
        {"number": 1, "headRefName": "nexus/10-still-open"},
        {"number": 2, "headRefName": "nexus/7-done-in-parts"},
        {"number": 3, "headRefName": "nexus-communication"},
        {"number": 4, "headRefName": "vibe/manual-work"},
    ]
    closer = MagicMock(return_value=True)
    service = _service(tmp_path, pulls, closer)
    try:
        service._issue_candidates()
    finally:
        service.close()
    assert [(c.args[0], c.args[1]) for c in closer.call_args_list] == [(2, 7)]
    assert "Issue #7 is closed" in closer.call_args.args[2]


def _record_split(service, children: list[int]):
    plan = [{"title": f"part {n}", "body": "text"} for n in range(2)]
    service._record(InitiativeDecision(
        DECISION_SPLIT, candidate=Candidate(KIND_ISSUE, "10", "", "too large"),
        detail=json.dumps({"plan": plan, "children": children}), tick_id="t1",
    ))


def test_split_issue_closes_its_pr_once_all_parts_exist(tmp_path: Path):
    pulls = [
        {"number": 1, "headRefName": "nexus/10-too-large"},
        {"number": 2, "headRefName": "nexus/11-part-one"},
        # A part that continues the split issue's branch keeps its own PR.
        {"number": 3, "headRefName": "nexus/10-too-large", "body": "Tracks #12\n\nmore"},
    ]
    closer = MagicMock(return_value=True)
    service = _service(tmp_path, pulls, closer)
    service._issue_lister = lambda: [{"number": n, "title": "x", "body": ""} for n in (10, 11, 12)]
    try:
        _record_split(service, [11])
        service._issue_candidates()
        closer.assert_not_called()  # a part is still missing
        service._conn.execute("DELETE FROM nexus_initiative_log")
        _record_split(service, [11, 12])
        service._issue_candidates()
    finally:
        service.close()
    assert [(c.args[0], c.args[1], c.args[3]) for c in closer.call_args_list] == [(1, 10, True)]
    assert "split into #11, #12" in closer.call_args.args[2]


def test_lookup_or_close_failures_do_not_break_candidates(tmp_path: Path):
    def broken():
        raise RuntimeError("gh down")

    service = _service(tmp_path, [], MagicMock())
    service._pr_lister = broken
    try:
        service._issue_candidates()  # must not raise
        service._pr_lister = lambda: [{"number": 2, "headRefName": "nexus/7-x"}]
        service._stale_pr_closer = MagicMock(side_effect=RuntimeError("422"))
        service._issue_candidates()
    finally:
        service.close()


def test_empty_issue_list_closes_nothing(tmp_path: Path):
    closer = MagicMock(return_value=True)
    service = _service(tmp_path, [{"number": 2, "headRefName": "nexus/7-x"}], closer)
    service._issue_lister = lambda: []
    try:
        service._issue_candidates()
    finally:
        service.close()
    closer.assert_not_called()


def test_closer_confirms_the_issue_state(monkeypatch):
    import nexus_tick

    calls: list[list[str]] = []

    def run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout='{"state": "OPEN"}', stderr="")

    monkeypatch.setattr(nexus_tick.subprocess, "run", run)
    assert nexus_tick._close_stale_pull_request(".", 2, 7, "text") is False
    assert calls == [["gh", "issue", "view", "7", "--json", "state"]]


def test_closer_does_not_need_a_closed_issue_after_a_split(monkeypatch):
    import nexus_tick

    calls: list[list[str]] = []
    monkeypatch.setattr(nexus_tick, "_gh", lambda root, argv: calls.append(argv))
    assert nexus_tick._close_stale_pull_request(".", 2, 7, "text", True) is True
    assert calls == [["pr", "comment", "2", "--body", "text"], ["pr", "close", "2"]]
