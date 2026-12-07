"""#950: review follow-up for #945 in modules/tick_replay.py.

The review of PR #949 (the #945 merge) deferred two fixes, covered here:

1. Policies used to get shallow copies (``dict(r)``) of the rows, so a policy
   editing a nested value inside a row could still change the caller's input
   or what the next policy sees. :func:`modules.tick_replay.replay` now hands
   every policy its own deep copies.
2. :func:`modules.tick_replay.provider_cooldown` only counted providers that
   appear in the history or the candidate row, so a configured provider that
   has never run was invisible and a start could be skipped even though that
   provider could have taken it. The policy now accepts the configured
   provider list, :func:`modules.tick_replay.replay` forwards it to every
   policy that declares a ``providers`` parameter, and the
   ``scripts/tick_replay.py`` CLI passes the live configuration by default.

The module tests use fixture rows only: no DB, no subprocess, no network. The
CLI tests reuse the synthetic-DB helpers of tests/test_issue_947_tick_replay_cli.
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path

from modules.tick_replay import POLICIES, provider_cooldown, replay
from tests.test_issue_945_tick_replay import T0, WEEKLY_LIMIT, _row, sequence_2026_11_18
from tests.test_issue_947_tick_replay_cli import (
    SINCE,
    UNTIL,
    build_synthetic_db,
    run_cli,
    tick_replay_cli,
)

WINDOW_2H = (T0, T0 + timedelta(hours=2))
SINCE_DT = datetime(2026, 11, 6, tzinfo=timezone.utc)
UNTIL_DT = datetime(2026, 12, 6, tzinfo=timezone.utc)


def cooling_codex_history():
    """Codex ended on the weekly limit at minute 50 (cooled until ~minute 110)."""
    return [_row("c0", 50, issue=745, provider="codex", error=WEEKLY_LIMIT,
                 seconds=6.0, usage=None)]


class DeepCopyTests(unittest.TestCase):
    """#950 fix 1: policies get deep copies, not shallow ``dict(r)`` copies."""

    def test_nested_mutation_cannot_change_input_or_other_policies(self):
        rows = sequence_2026_11_18()
        for row in rows:
            row["extra"] = {"nested": [1], "usage": {"input_tokens": 5}}
        clean = replay(rows, [provider_cooldown], *WINDOW_2H)
        before = json.dumps(rows, sort_keys=True, default=str)

        def vandal(history, row):
            row["extra"]["nested"].append(99)
            row["extra"]["usage"]["input_tokens"] = 0
            for h in history:
                h["extra"]["nested"].append(99)
                h["duration"] = 9999
            return "allow"

        mixed = replay(rows, [vandal, provider_cooldown], *WINDOW_2H)
        # The caller's rows are untouched and the second policy saw pristine
        # data, so the report is exactly the clean one.
        self.assertEqual(json.dumps(rows, sort_keys=True, default=str), before)
        self.assertEqual(mixed, clean)

    def test_each_policy_gets_its_own_deep_copy(self):
        rows = [
            _row("a", 0, issue=1, provider="codex", error="kaboom", seconds=600.0),
            _row("b", 60, issue=2, provider="codex", seconds=600.0),
        ]
        seen = []

        def vandal(history, row):
            if history:
                history[0]["error"] = "vandalized"
                history[0]["nested"] = {"x": [1]}
                history[0]["nested"]["x"].append(2)
            row["provider"] = "vandal"
            return "allow"

        def recorder(history, row):
            seen.append((json.dumps(list(history), sort_keys=True, default=str),
                         row.get("provider")))
            return "allow"

        replay(rows, [vandal, recorder], T0, T0 + timedelta(hours=3))
        self.assertEqual(len(seen), 2)
        # The recorder saw the original rows, not the vandal's edits: the
        # candidate keeps provider codex and history row "a" keeps "kaboom".
        self.assertTrue(all(provider == "codex" for _, provider in seen))
        self.assertNotIn("vandalized", seen[1][0])
        self.assertIn("kaboom", seen[1][0])
        self.assertEqual(rows[0]["error"], "kaboom")
        self.assertEqual(rows[1]["provider"], "codex")


class ProviderCooldownConfiguredProvidersTests(unittest.TestCase):
    """#950 fix 2: a configured provider that never ran still counts."""

    def test_without_configured_providers_the_cooled_start_is_skipped(self):
        candidate = _row("c1", 60, issue=746, provider="codex", seconds=600.0)
        decision = provider_cooldown(cooling_codex_history(), candidate)
        self.assertIsInstance(decision, tuple)
        self.assertEqual(decision[0], "skip")
        self.assertIn("providers_cooling_down", decision[1])
        self.assertIn("codex", decision[1])

    def test_configured_provider_that_never_ran_keeps_the_start_allowed(self):
        candidate = _row("c1", 60, issue=746, provider="codex", seconds=600.0)
        decision = provider_cooldown(
            cooling_codex_history(), candidate,
            providers=["codex", "claude", "mistral"],
        )
        # Mistral is configured but never ran, so it is not cooling and the
        # tick could have started it: allowed, not skipped.
        self.assertEqual(decision, "allow")

    def test_configured_list_without_the_unseen_provider_still_skips(self):
        candidate = _row("c1", 60, issue=746, provider="codex", seconds=600.0)
        decision = provider_cooldown(
            cooling_codex_history(), candidate, providers=["codex"],
        )
        self.assertEqual(decision[0], "skip")

    def test_all_configured_providers_cooling_still_skips(self):
        history = cooling_codex_history() + [
            _row("m0", 55, issue=745, provider="mistral", error=WEEKLY_LIMIT,
                 seconds=6.0, usage=None),
        ]
        candidate = _row("c1", 60, issue=746, provider="codex", seconds=600.0)
        decision = provider_cooldown(history, candidate, providers=["codex", "mistral"])
        self.assertEqual(decision[0], "skip")
        self.assertIn("codex", decision[1])
        self.assertIn("mistral", decision[1])

    def test_history_provider_outside_the_configured_list_still_counts(self):
        # A provider seen in the history but not configured anymore is still
        # in play: with it not cooling, the start is allowed.
        history = cooling_codex_history() + [
            _row("g0", 52, issue=745, provider="legacy", seconds=600.0),
        ]
        candidate = _row("c1", 60, issue=746, provider="codex", seconds=600.0)
        decision = provider_cooldown(history, candidate, providers=["codex"])
        self.assertEqual(decision, "allow")


class ReplayProvidersForwardingTests(unittest.TestCase):
    """replay(providers=...) reaches only the policies that accept it."""

    def rows(self):
        return cooling_codex_history() + [
            _row("c1", 60, issue=746, provider="codex", seconds=600.0),
        ]

    def test_forwarded_to_provider_cooldown_but_not_to_two_arg_policies(self):
        rows = self.rows()
        calls = []

        def two_arg_policy(history, row):
            calls.append(row["id"])
            return "allow"

        report = replay(rows, [two_arg_policy, provider_cooldown], *WINDOW_2H)
        self.assertEqual((report.saved, report.simulated_starts), (1, 1))
        # With a configured provider that never ran, nothing is skipped, and
        # the two-argument policy was still called the usual way (4 calls).
        report = replay(rows, [two_arg_policy, provider_cooldown], *WINDOW_2H,
                        providers=["codex", "claude", "mistral"])
        self.assertEqual((report.saved, report.simulated_starts), (0, 2))
        self.assertEqual(calls, ["c0", "c1", "c0", "c1"])

    def test_replay_providers_win_over_a_keyword_bound_partial(self):
        rows = self.rows()
        bound = partial(provider_cooldown, providers=["codex"])
        # A partial binding ``providers`` by keyword still exposes the
        # parameter, so replay's explicit list is forwarded and wins: with
        # mistral configured but never run, nothing is skipped.
        report = replay(rows, [bound], *WINDOW_2H,
                        providers=["codex", "claude", "mistral"])
        self.assertEqual((report.saved, report.simulated_starts), (0, 2))

    def test_none_providers_keeps_the_history_only_behaviour(self):
        rows = self.rows()
        report = replay(rows, [provider_cooldown], *WINDOW_2H, providers=None)
        self.assertEqual((report.saved, report.simulated_starts), (1, 1))


class CliProvidersTests(unittest.TestCase):
    """The CLI passes the configured provider list into the replay (#950)."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = str(Path(self.temp_dir.name) / "agent.db")
        self.rows = build_synthetic_db(self.db_path)

    def test_default_providers_come_from_the_live_configuration(self):
        result = run_cli("--db", self.db_path, "--since", SINCE, "--until", UNTIL,
                         "--policy", "provider_cooldown", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = dataclasses.asdict(
            replay(self.rows, [POLICIES["provider_cooldown"]], SINCE_DT, UNTIL_DT,
                   providers=tick_replay_cli.configured_providers())
        )
        self.assertEqual(json.loads(result.stdout), expected)

    def test_explicit_providers_flag_overrides_the_configuration(self):
        result = run_cli("--db", self.db_path, "--since", SINCE, "--until", UNTIL,
                         "--policy", "provider_cooldown",
                         "--providers", " codex , ,claude,", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = dataclasses.asdict(
            replay(self.rows, [POLICIES["provider_cooldown"]], SINCE_DT, UNTIL_DT,
                   providers=["codex", "claude"])
        )
        self.assertEqual(json.loads(result.stdout), expected)

    def test_text_output_lists_the_providers_in_play(self):
        result = run_cli("--db", self.db_path, "--since", SINCE, "--until", UNTIL,
                         "--policy", "provider_cooldown",
                         "--providers", "codex,claude")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("providers: codex,claude", result.stdout)

    def test_parse_providers_drops_blank_entries(self):
        self.assertEqual(tick_replay_cli.parse_providers(" codex , ,claude,"),
                         ["codex", "claude"])
        self.assertEqual(tick_replay_cli.parse_providers(""), [])


if __name__ == "__main__":
    unittest.main()
