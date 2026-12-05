"""#707: SR grammar on vs off probe - decision rule, incremental --out, default pin."""

from __future__ import annotations

import os
import unittest
from contextlib import closing
from unittest.mock import patch

from modules.sr_grammar import (
    DEFAULT_SR_GRAMMAR,
    ENV_SR_GRAMMAR,
    FORMAT_ROUND_RATE_TARGET,
    MAX_TOKENS_PER_SECOND_DROP,
    grammar_default_verdict,
    sr_grammar_enabled,
)
from scripts import sr_grammar_probe as probe


def _summary(**overrides):
    row = {
        "format_round_rate": 0.4,
        "unit_pass_rate": 0.5,
        "generation_tokens_per_second": 3.0,
        "units": 10,
    }
    row.update(overrides)
    return row


class DefaultPinTests(unittest.TestCase):
    """The shipped default of NEXUS_LOCAL_SR_GRAMMAR is pinned here.

    #707: change DEFAULT_SR_GRAMMAR only with probe numbers, and update this
    test in the same change.
    """

    def test_default_constant_is_pinned(self):
        self.assertEqual(DEFAULT_SR_GRAMMAR, "1")

    def test_unset_env_uses_the_pinned_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_SR_GRAMMAR, None)
            self.assertTrue(sr_grammar_enabled())
        with patch.dict(os.environ, {ENV_SR_GRAMMAR: "0"}):
            self.assertFalse(sr_grammar_enabled())


class VerdictRuleTests(unittest.TestCase):
    def test_tok_s_drop_over_budget_without_higher_pass_rate_turns_default_off(self):
        verdict = grammar_default_verdict(
            _summary(generation_tokens_per_second=4.0, unit_pass_rate=0.5),
            _summary(generation_tokens_per_second=3.0, unit_pass_rate=0.5),
        )
        self.assertEqual(verdict["default"], "off")
        self.assertAlmostEqual(verdict["tok_s_drop"], 0.25)
        self.assertGreater(verdict["tok_s_drop"], MAX_TOKENS_PER_SECOND_DROP)
        self.assertFalse(verdict["pass_rate_higher_with_grammar"])

    def test_tok_s_drop_over_budget_but_higher_pass_rate_keeps_default_on(self):
        verdict = grammar_default_verdict(
            _summary(generation_tokens_per_second=4.0, unit_pass_rate=0.5),
            _summary(generation_tokens_per_second=3.0, unit_pass_rate=0.7),
        )
        self.assertEqual(verdict["default"], "on")
        self.assertTrue(verdict["pass_rate_higher_with_grammar"])

    def test_small_tok_s_drop_keeps_default_on(self):
        verdict = grammar_default_verdict(
            _summary(generation_tokens_per_second=4.0),
            _summary(generation_tokens_per_second=3.9),
        )
        self.assertEqual(verdict["default"], "on")

    def test_exactly_twenty_percent_keeps_default_on(self):
        verdict = grammar_default_verdict(_summary(generation_tokens_per_second=3.0),
                                          _summary(generation_tokens_per_second=2.4))
        self.assertEqual(verdict["default"], "on")
        self.assertEqual(verdict["tok_s_drop"], 0.2)

    def test_missing_tok_s_cannot_flip_the_default(self):
        verdict = grammar_default_verdict(
            _summary(generation_tokens_per_second=None),
            _summary(generation_tokens_per_second=0.1),
        )
        self.assertEqual(verdict["default"], "on")
        self.assertIsNone(verdict["tok_s_drop"])

    def test_format_round_rate_target_is_reported(self):
        halved = grammar_default_verdict(
            _summary(format_round_rate=0.4), _summary(format_round_rate=0.2))
        self.assertTrue(halved["format_round_rate_target_met"])
        self.assertEqual(halved["default"], "on")
        missed = grammar_default_verdict(
            _summary(format_round_rate=0.4), _summary(format_round_rate=0.3))
        self.assertFalse(missed["format_round_rate_target_met"])
        self.assertEqual(FORMAT_ROUND_RATE_TARGET, 0.5)


class ProbeScriptTests(unittest.TestCase):
    def setUp(self):
        from tests.test_issue_649_hunk_replay import (
            SHAPES, MERGED_SHAPES, FakeClient, FakeWorker, HunkFixture,
        )

        self.fx = HunkFixture(self)
        self.out = str(self.fx.root / "probe.jsonl")
        self.client = FakeClient()
        self.worker = FakeWorker(files={SHAPES: MERGED_SHAPES})
        self.manifest = probe.manifest_for(
            self.fx.db_path, 42, probe.DEFAULT_VARIANT_OFF,
            probe.DEFAULT_VARIANT_ON, self.client.model,
        )
        probe.register(self.fx.db_path, self.manifest)

    def run_arm(self, arm="off", *, max_units=None, before_append=None):
        with probe.journal(self.out) as (records, append):
            if not records:
                append(self.manifest)

            def write(record):
                if before_append:
                    before_append(record)
                append(record)

            return probe.run_arm(
                arm, self.manifest, db_path=self.fx.db_path, repo_root=self.fx.repo,
                records=records, append=write, client=self.client, max_units=max_units,
                worker_factory=lambda _client: self.worker,
            )

    def compare(self):
        return probe.compare(self.fx.db_path, self.manifest)

    def test_fixed_set_is_the_merged_paid_experiments_in_canonical_order(self):
        self.fx.add_experiment("earlier", merged=self.fx.merged, base=self.fx.base,
                               ended_at="2026-10-01T00:00:00+00:00")
        self.assertEqual(probe.fixed_hunk_replay_set(self.fx.db_path), ["earlier", "exp-1"])

    def test_budgeted_run_resumes_without_duplicate_records(self):
        self.assertEqual(self.run_arm(max_units=1), 1)
        self.assertEqual(len(probe.read_records(self.out)), 2)
        self.assertIsNone(self.compare()["verdict"])
        self.assertEqual(self.run_arm(), 1)
        self.assertEqual(self.run_arm(), 0)
        self.assertEqual(len(probe.read_records(self.out)), 3)

    def test_interruption_mid_unit_retries_only_the_unfinished_unit(self):
        self.worker.per_call = lambda call: KeyboardInterrupt() if call == 2 else None
        with self.assertRaises(KeyboardInterrupt):
            self.run_arm()
        self.assertEqual(len(probe.read_records(self.out)), 2)
        self.assertEqual(self.run_arm(), 1)
        self.assertEqual(len(self.worker.calls), 3)
        self.assertEqual(len(probe.read_records(self.out)), 3)

    def test_process_crash_after_commit_repairs_torn_record_and_backfills(self):
        def crash(_record):
            with open(self.out, "ab") as handle:
                handle.write(b'{"kind":"unit"')
            os._exit(99)

        pid = os.fork()
        if pid == 0:
            try:
                self.run_arm(before_append=crash)
            finally:
                os._exit(98)
        _, status = os.waitpid(pid, 0)
        self.assertEqual(os.waitstatus_to_exitcode(status), 99)
        with closing(probe.lsr._connect(self.fx.db_path)) as conn:
            conn.execute("UPDATE local_replay_lease SET lease_expires_at='2000-01-01'")
        self.assertEqual(len(probe.read_records(self.out)), 1)
        self.assertEqual(self.run_arm(), 1)
        self.assertEqual(len(self.worker.calls), 1)
        self.assertEqual(len(probe.read_records(self.out)), 3)
        self.assertEqual(self.run_arm(), 0)

    def test_io_failure_retries_without_rescoring_committed_unit(self):
        def fail(_record):
            raise OSError("disk full")

        with self.assertRaisesRegex(OSError, "disk full"):
            self.run_arm(before_append=fail)
        self.assertEqual(self.run_arm(), 1)
        self.assertEqual(len(self.worker.calls), 2)

    def test_setup_failure_can_resume_after_repair(self):
        with patch.object(probe.lsr, "_create_worktree", side_effect=OSError("worktree failed")):
            with self.assertRaisesRegex(RuntimeError, "worktree failed"):
                self.run_arm()
        self.assertIsNone(self.compare()["verdict"])
        self.assertEqual(self.run_arm(), 2)

    def test_transient_unit_failure_retries_without_rescoring_other_units(self):
        self.worker.per_call = lambda call: OSError("transient failure") if call == 2 else None
        self.assertEqual(self.run_arm(), 2)
        self.assertIsNone(self.compare()["verdict"])
        self.assertEqual(self.run_arm(), 1)
        self.assertEqual(self.run_arm(), 0)
        self.assertEqual(len(self.worker.calls), 3)
        records = probe.read_records(self.out)[1:]
        self.assertEqual([record["status"] for record in records], ["scored", "error", "scored"])

    def test_rerun_rejects_seed_change_for_used_variants(self):
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            probe.register(self.fx.db_path, dict(self.manifest, seed=43))

    def test_equal_counts_with_different_unit_identities_have_no_verdict(self):
        self.run_arm("off")
        self.run_arm("on")
        with closing(probe.lsr._connect(self.fx.db_path)) as conn:
            conn.execute("UPDATE local_replay_units SET generation_tokens_per_second=3.0")
            self.assertIsNone(self.compare()["verdict"])
            conn.execute(
                "UPDATE local_replay_units SET sr_grammar=1 WHERE prompt_variant=?",
                (probe.DEFAULT_VARIANT_ON,),
            )
            self.assertEqual(self.compare()["verdict"]["default"], "on")
            conn.execute(
                "UPDATE local_replay_units SET symbol=symbol || '-changed' WHERE prompt_variant=?",
                (probe.DEFAULT_VARIANT_ON,),
            )
        self.assertIsNone(self.compare()["verdict"])

    def test_arm_environment_is_pinned_and_rate_files_are_isolated(self):
        settings = []

        def observe(_call):
            settings.append((os.environ[ENV_SR_GRAMMAR],
                             os.environ["NEXUS_SHADOW_REPLAY_UNIT"],
                             os.environ["LOCAL_EDIT_FORMAT"],
                             os.environ[probe.ENV_RATES_PATH]))

        self.worker.per_call = observe
        with patch.dict(os.environ, {ENV_SR_GRAMMAR: "old", "LOCAL_EDIT_FORMAT": "unified"}):
            self.run_arm("off", max_units=1)
            self.run_arm("on", max_units=1)
            self.assertEqual(os.environ[ENV_SR_GRAMMAR], "old")
            self.assertEqual(os.environ["LOCAL_EDIT_FORMAT"], "unified")
        self.assertEqual([row[:3] for row in settings],
                         [("0", "hunk", "search_replace"), ("1", "hunk", "search_replace")])
        self.assertNotEqual(settings[0][3], settings[1][3])
        self.assertTrue(all(os.path.dirname(row[3]) == str(self.fx.root) for row in settings))

    def test_equal_partial_runs_have_no_verdict(self):
        self.run_arm("off", max_units=1)
        self.run_arm("on", max_units=1)
        self.assertIsNone(self.compare()["verdict"])

    def test_seed_reaches_llama_server_payload_for_both_arms(self):
        import asyncio
        import json
        import httpx

        payloads = []

        def respond(request):
            payloads.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        for grammar in (None, 'root ::= "ok"'):
            client = probe.SeededReplayClient(model="test", seed=self.manifest["seed"], timeout=1)
            client.stream = False
            with patch.object(client, "_http", side_effect=lambda timeout: httpx.AsyncClient(
                timeout=timeout, transport=httpx.MockTransport(respond),
            )):
                asyncio.run(client.complete("task", grammar=grammar))
        self.assertEqual([body["seed"] for body in payloads], [42, 42])
        self.assertNotIn("grammar", payloads[0])
        self.assertIn("grammar", payloads[1])


if __name__ == "__main__":
    unittest.main()
