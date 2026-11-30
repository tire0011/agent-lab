"""#721 part 3: the localization replay report summary is computed correctly
from stored rows (the numbers posted on #696/#637 and the flag decision)."""

from __future__ import annotations

import pytest

from scripts.localization_replay import (
    MEDIAN_SECONDS_LIMIT,
    RECALL_AT_5_TARGET,
    list_localizations,
    percentile,
    report_summary,
    store_localization,
    summarize_rows,
)


def _store(db: str, sha: str, predicted: list[str], actual: list[str], seconds: float):
    return store_localization(
        commit_sha=sha, issue_number=None, predicted=predicted, actual=actual,
        seconds=seconds, db_path=db,
    )


def test_summary_is_computed_from_stored_rows(tmp_path):
    db = str(tmp_path / "runs.db")
    _store(db, "c1", ["a.py", "c.py"], ["a.py", "b.py"], 10.0)          # r 0.5, p 0.5
    _store(db, "c2", ["a.py"], ["a.py"], 20.0)                          # r 1.0, p 1.0
    _store(db, "c3", ["x.py"], ["a.py", "b.py", "c.py"], 30.0)          # r 0.0, p 0.0
    _store(db, "c4", ["a.py", "b.py", "d.py"], ["a.py", "b.py"], 40.0)  # r 1.0, p 2/3

    summary = report_summary(db_path=db)

    assert summary["rows"] == 4
    assert summary["mean_recall_at_5"] == pytest.approx(0.625)
    assert summary["mean_precision_at_5"] == pytest.approx(13 / 24)
    assert summary["mean_seconds"] == pytest.approx(25.0)
    assert summary["median_seconds"] == pytest.approx(25.0)
    assert summary["p90_seconds"] == pytest.approx(37.0)
    assert summary["recall_at_5_target"] == RECALL_AT_5_TARGET == 0.6
    assert summary["median_seconds_limit"] == MEDIAN_SECONDS_LIMIT == 60.0
    assert summary["misses"] == []
    assert summary["enable_localize"] is True


def test_recall_miss_keeps_the_flag_off_and_names_the_failure(tmp_path):
    # The measured #721 shape: recall far below target, time within budget.
    db = str(tmp_path / "runs.db")
    _store(db, "r1", ["x.py"], ["a.py"], 40.0)
    _store(db, "r2", ["y.py"], ["b.py"], 50.0)
    _store(db, "r3", ["z.py"], ["c.py"], 53.0)

    summary = report_summary(db_path=db)

    assert summary["mean_recall_at_5"] == 0.0
    assert summary["mean_precision_at_5"] == 0.0
    assert summary["median_seconds"] == pytest.approx(50.0)
    assert summary["misses"] == ["recall_at_5"]
    assert summary["enable_localize"] is False


def test_time_miss_and_double_miss_are_reported(tmp_path):
    db = str(tmp_path / "runs.db")
    _store(db, "t1", ["a.py"], ["a.py"], 70.0)
    _store(db, "t2", ["b.py"], ["b.py"], 90.0)
    summary = report_summary(db_path=db)
    assert summary["median_seconds"] == pytest.approx(80.0)
    assert summary["misses"] == ["median_seconds"]
    assert summary["enable_localize"] is False

    _store(db, "t3", ["x.py"], ["c.py"], 100.0)
    _store(db, "t4", ["y.py"], ["d.py"], 110.0)
    _store(db, "t5", ["z.py"], ["e.py"], 120.0)
    summary = summarize_rows(list_localizations(db_path=db))
    assert summary["mean_recall_at_5"] == pytest.approx(2 / 5)
    assert summary["misses"] == ["recall_at_5", "median_seconds"]
    assert summary["enable_localize"] is False


def test_thresholds_are_inclusive_on_the_passing_side(tmp_path):
    db = str(tmp_path / "runs.db")
    # recall exactly 0.6 passes; median exactly 60 s fails.
    _store(db, "b1", ["a", "b", "c", "x", "y"], ["a", "b", "c", "d", "e"], 59.9)
    summary = report_summary(db_path=db)
    assert summary["mean_recall_at_5"] == pytest.approx(0.6)
    assert summary["median_seconds"] == pytest.approx(59.9)
    assert summary["misses"] == []
    assert summary["enable_localize"] is True

    _store(db, "b2", ["a"], ["a"], MEDIAN_SECONDS_LIMIT)
    summary = summarize_rows([row for row in list_localizations(db_path=db)
                              if row["commit_sha"] == "b2"])
    assert summary["median_seconds"] == MEDIAN_SECONDS_LIMIT
    assert summary["misses"] == ["median_seconds"]
    assert summary["enable_localize"] is False


def test_report_uses_only_the_newest_stored_rows(tmp_path):
    db = str(tmp_path / "runs.db")
    _store(db, "old", ["a.py"], ["a.py"], 10.0)
    _store(db, "mid", ["a.py"], ["a.py"], 20.0)
    _store(db, "new", ["x.py"], ["b.py"], 30.0)

    summary = report_summary(2, db_path=db)

    assert summary["rows"] == 2
    assert summary["mean_seconds"] == pytest.approx(25.0)
    assert summary["median_seconds"] == pytest.approx(25.0)


def test_empty_report_is_none(tmp_path):
    db = str(tmp_path / "runs.db")
    assert report_summary(db_path=db) is None
    assert summarize_rows([]) is None


def test_percentile_interpolates_and_handles_edges():
    assert percentile([10.0, 20.0, 30.0, 40.0], 90) == pytest.approx(37.0)
    assert percentile([40.0, 10.0, 30.0, 20.0], 90) == pytest.approx(37.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    assert percentile([7.0], 90) == 7.0
    assert percentile([], 90) is None
