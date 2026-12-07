"""Regression tests for tick replay policy isolation and provider selection (#950)."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import UserDict
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from unittest.mock import patch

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


    def test_mapping_mutation_before_failure_or_interrupt_leaves_no_state(self):
        rows = [UserDict(row) for row in cooling_codex_history()]
        rows.append(UserDict(_row("c1", 60, issue=746, provider="codex")))
        for row in rows:
            row["implementation_usage_json"] = UserDict(tokens=[0])
        clean = replay(rows, [provider_cooldown], *WINDOW_2H)

        for failure in (RuntimeError, KeyboardInterrupt):
            with self.subTest(failure=failure):
                def fail_halfway(history, row):
                    self.assertIs(type(row), dict)
                    row["implementation_usage_json"]["tokens"].append(1)
                    if history:
                        self.assertIs(type(history[0]), dict)
                        history[0]["implementation_usage_json"]["tokens"].clear()
                        raise failure("after mutation")
                    return "allow"

                with self.assertRaisesRegex(failure, "after mutation"):
                    replay(rows, [fail_halfway, provider_cooldown], *WINDOW_2H)
                for row in rows:
                    self.assertEqual(row["implementation_usage_json"]["tokens"], [0])
                self.assertEqual(replay(rows, [provider_cooldown], *WINDOW_2H), clean)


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

    def test_explicit_eligibility_excludes_retired_history_and_candidate_providers(self):
        history = cooling_codex_history() + [
            _row("g0", 52, issue=745, provider="legacy", seconds=600.0),
        ]
        candidate = _row("c1", 60, issue=746, provider="retired", seconds=600.0)
        decision = provider_cooldown(history, candidate, providers=["codex"])
        self.assertEqual(decision[0], "skip")
        self.assertNotIn("legacy", decision[1])
        self.assertNotIn("retired", decision[1])
        self.assertEqual(provider_cooldown(history, candidate), "allow")
        self.assertEqual(provider_cooldown(history, candidate, providers=[]), "allow")


class ReplayProvidersForwardingTests(unittest.TestCase):
    """replay(providers=...) reaches only the policies that accept it."""

    def rows(self):
        return cooling_codex_history() + [
            _row("c1", 60, issue=746, provider="codex", seconds=600.0),
        ]

    def test_forwarded_to_provider_cooldown_but_not_to_two_arg_policies(self):
        rows = self.rows()
        calls = []

        def two_arg_policy(history, providers):
            calls.append(providers["id"])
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

    def test_omitted_providers_preserve_partial_and_policy_defaults(self):
        bound = partial(provider_cooldown, providers=["codex", "claude"])

        def with_default(history, row, *, providers=("codex", "claude")):
            return provider_cooldown(history, row, providers)

        for policy in (bound, with_default):
            with self.subTest(policy=policy):
                self.assertEqual(replay(self.rows(), [policy], *WINDOW_2H).saved, 0)
                self.assertEqual(
                    replay(self.rows(), [policy], *WINDOW_2H, providers=["codex"]).saved, 1
                )

    def test_positional_only_provider_parameter_keeps_its_default(self):
        def positional_only(history, row, providers=("codex",), /):
            return provider_cooldown(history, row, providers)

        report = replay(self.rows(), [positional_only], *WINDOW_2H,
                        providers=["codex", "claude"])
        self.assertEqual(report.saved, 1)

    def test_provider_argument_cannot_change_later_calls(self):
        def tries_to_clear(history, row, *, providers):
            self.assertEqual(providers, ("codex",))
            with self.assertRaises(AttributeError):
                providers.clear()
            return "allow"

        providers = ["codex"]
        rows = self.rows()
        expected = replay(rows, [provider_cooldown], *WINDOW_2H, providers=providers)
        for _ in range(2):
            self.assertEqual(
                replay(rows, [tries_to_clear, provider_cooldown], *WINDOW_2H,
                       providers=providers),
                expected,
            )
        self.assertEqual(providers, ["codex"])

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

    def test_default_uses_pin_then_available_providers_then_allow_list(self):
        from modules import coding_provider

        with patch.dict(os.environ, {"AGENT_CODING_PROVIDER": "claude",
                                     "AGENT_CODING_PROVIDERS": "codex,mistral"}):
            with patch.object(coding_provider, "is_available") as available:
                self.assertEqual(tick_replay_cli.configured_providers(), ["claude"])
                available.assert_not_called()
            os.environ["AGENT_CODING_PROVIDER"] = ""
            with patch.object(coding_provider, "is_available",
                              side_effect=lambda provider: provider == "codex"):
                self.assertEqual(tick_replay_cli.configured_providers(), ["codex"])
            with patch.object(coding_provider, "is_available", return_value=False):
                self.assertEqual(tick_replay_cli.configured_providers(), ["codex", "mistral"])

    def test_cli_default_runs_without_site_packages_or_worker_imports(self):
        code = """
import sys
from scripts.tick_replay import main

class BlockWorkers:
    def find_spec(self, fullname, *args):
        if fullname == "httpx" or fullname.endswith("_worker"):
            raise ImportError(fullname)

sys.meta_path.insert(0, BlockWorkers())
raise SystemExit(main())
"""
        config = Path(self.temp_dir.name) / "models.json"
        config.write_text(json.dumps({"models": [{
            "id": "test", "model": "test", "base_url": "https://api.mistral.ai/v1",
            "roles": ["coding"],
        }]}))
        env = dict(os.environ, AGENT_CODING_PROVIDER="", AGENT_CODING_PROVIDERS="mistral,codex",
                   AGENT_VIBE_BIN=str(config), AGENT_CODEX_BIN=str(config),
                   NEXUS_MODELS_FILE=str(config))
        for policy in ("provider_cooldown", "issue_loop_guard"):
            with self.subTest(policy=policy):
                result = subprocess.run(
                    [sys.executable, "-S", "-c", code, "--db", self.db_path,
                     "--since", SINCE, "--until", UNTIL, "--policy", policy],
                    env=env, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("providers: mistral\n", result.stdout)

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
