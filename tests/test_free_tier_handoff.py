"""Tests for #937: free-tier format handoff eligibility check and failure counter."""

from __future__ import annotations

import importlib
import sqlite3

import modules.free_tier_handoff as fth
from modules.free_tier_handoff import (
    FREE_TIER_CODERS,
    free_tier_handoff_target,
    record_free_tier_format_failure,
)

PATCH_ERROR = "patch rejected (ApplyPatchFailed): hunks do not apply"


def _target(provider="mistral", error=PATCH_ERROR, worktree_clean=True, cancelled=False, candidates=("local",)):
    return free_tier_handoff_target(
        provider, error, worktree_clean, cancelled,
        list(candidates) if candidates is not None else None,
    )


def test_default_free_tier_coders_is_mistral():
    assert "mistral" in FREE_TIER_CODERS


def test_returns_first_free_candidate_that_is_not_same_provider():
    assert _target(candidates=["openai", "gemini", "local"]) == "gemini"
    assert _target(candidates=["gemini", "local"]) == "gemini"
    assert _target(candidates=["local"]) == "local"
    # gemini is a valid handoff *target* but not a free-tier *coder* by default
    assert _target(provider="gemini", candidates=["mistral", "local"]) is None


def test_skips_same_provider_even_though_it_is_free():
    assert _target(provider="mistral", candidates=["mistral", "local"]) == "local"
    assert _target(provider="mistral", candidates=["mistral"]) is None


def test_provider_not_in_free_tier_coders_returns_none():
    assert _target(provider="openai") is None
    assert _target(provider="codex") is None
    assert _target(provider="azure") is None


def test_error_without_patch_rejected_prefix_returns_none():
    assert _target(error="rate_limited") is None
    assert _target(error="patch rejected") is None  # missing the " (" detail part
    assert _target(error="Patch rejected (X): y") is None  # case-sensitive prefix
    assert _target(error=None) is None
    assert _target(error="") is None


def test_dirty_worktree_returns_none():
    assert _target(worktree_clean=False) is None


def test_cancelled_returns_none():
    assert _target(cancelled=True) is None


def test_paid_provider_among_candidates_is_never_returned():
    assert _target(candidates=["openai", "local"]) == "local"
    assert _target(candidates=["codex", "gemini"]) == "gemini"


def test_only_paid_candidates_returns_none():
    assert _target(candidates=["openai", "codex", "azure", "claude"]) is None


def test_empty_candidates_returns_none():
    assert _target(candidates=[]) is None
    assert _target(candidates=None) is None


def test_env_var_extends_free_tier_coders(monkeypatch):
    monkeypatch.setenv("NEXUS_FREE_TIER_CODERS", "codex, VertexAi")
    importlib.reload(fth)
    try:
        assert fth.FREE_TIER_CODERS == {"mistral", "codex", "vertexai"}
        # codex is now an eligible (free-tier) provider and can hand off
        result = fth.free_tier_handoff_target(
            "codex", PATCH_ERROR, True, False, ["mistral", "openai"]
        )
        assert result == "mistral"
        # and a paid provider still cannot hand off
        assert fth.free_tier_handoff_target(
            "openai", PATCH_ERROR, True, False, ["local"]
        ) is None
    finally:
        monkeypatch.delenv("NEXUS_FREE_TIER_CODERS", raising=False)
        importlib.reload(fth)
    assert fth.FREE_TIER_CODERS == {"mistral"}


def test_record_free_tier_format_failure_writes_row(tmp_path):
    db_path = str(tmp_path / "state.db")
    record_free_tier_format_failure(db_path, "exp-937", "mistral")
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT experiment_id, provider, created_at FROM free_tier_format_failures"
        ).fetchall()
    finally:
        conn.close()
    assert len(rows) == 1
    experiment_id, provider, created_at = rows[0]
    assert experiment_id == "exp-937"
    assert provider == "mistral"
    assert created_at  # non-empty ISO timestamp


def test_migration_runs_twice_without_error(tmp_path):
    db_path = str(tmp_path / "state.db")
    record_free_tier_format_failure(db_path, "exp-1", "mistral")
    record_free_tier_format_failure(db_path, "exp-2", "gemini")  # migration runs again
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT experiment_id, provider FROM free_tier_format_failures ORDER BY experiment_id"
        ).fetchall()
    finally:
        conn.close()
    assert rows == [("exp-1", "mistral"), ("exp-2", "gemini")]
