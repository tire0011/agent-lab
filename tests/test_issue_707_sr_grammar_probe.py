"""#707: SR grammar on vs off probe - decision rule, incremental --out, default pin."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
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
        from tests.test_issue_649_hunk_replay import SHAPES, MERGED_SHAPES, FakeClient, FakeWorker, HunkFixture

        self.fx = HunkFixture(self)
        self.shapes, self.merged = SHAPES, MERGED_SHAPES
        self.fake_client = FakeClient
        self.worker_cls = lambda: FakeWorker(files={self.shapes: self.merged})
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = str(Path(self.tmp.name) / "probe.jsonl")

    def test_fixed_set_is_the_merged_paid_experiments_in_canonical_order(self):
        self.assertEqual(probe.fixed_hunk_replay_set(self.fx.db_path), ["exp-1"])

    def test_records_are_incremental_jsonl_and_survive_a_rerun(self):
        env = patch.dict(os.environ, {probe.ENV_LOCAL_SAMPLES: "1"})
        env.start()
        self.addCleanup(env.stop)
        first = probe.run_arm(
            "off", ["exp-1"], db_path=self.fx.db_path, repo_root=self.fx.repo,
            variant=probe.DEFAULT_VARIANT_OFF, out_path=self.out, grammar=False,
            client=self.fake_client(), worker_factory=lambda _c: self.worker_cls(),
        )
        self.assertEqual(first["scored_now"], 2)  # area and perimeter
        records = probe.read_records(self.out)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["kind"], "unit")
        self.assertEqual(records[0]["arm"], "off")
        self.assertEqual(len(records[0]["units"]), 2)
        with open(self.out, encoding="utf-8") as handle:
            self.assertEqual(len(handle.read().strip().splitlines()), 1)

        # A re-run of the same arm scores nothing new but appends nothing broken.
        again = probe.run_arm(
            "off", ["exp-1"], db_path=self.fx.db_path, repo_root=self.fx.repo,
            variant=probe.DEFAULT_VARIANT_OFF, out_path=self.out, grammar=False,
            client=self.fake_client(), worker_factory=lambda _c: self.worker_cls(),
        )
        self.assertEqual(again["scored_now"], 0)
        records = probe.read_records(self.out)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[1]["scored_now"], 0)  # resume scored nothing new
        self.assertEqual(records[1]["units"], records[0]["units"])

    def test_both_arms_compare_to_a_verdict(self):
        env = patch.dict(os.environ, {probe.ENV_LOCAL_SAMPLES: "1"})
        env.start()
        self.addCleanup(env.stop)
        for arm, grammar in (("off", False), ("on", True)):
            variant = probe.DEFAULT_VARIANT_ON if arm == "on" else probe.DEFAULT_VARIANT_OFF
            probe.run_arm(
                arm, ["exp-1"], db_path=self.fx.db_path, repo_root=self.fx.repo,
                variant=variant, out_path=self.out, grammar=grammar,
                client=self.fake_client(), worker_factory=lambda _c: self.worker_cls(),
            )
        report = probe.compare(self.fx.db_path, variant_off=probe.DEFAULT_VARIANT_OFF,
                               variant_on=probe.DEFAULT_VARIANT_ON)
        self.assertIn("off", report)
        self.assertIn("on", report)
        self.assertEqual(report["off"]["prompt_variant"], probe.DEFAULT_VARIANT_OFF)
        self.assertEqual(report["on"]["prompt_variant"], probe.DEFAULT_VARIANT_ON)
        self.assertEqual(report["off"]["units"], 2)
        self.assertEqual(report["on"]["units"], 2)
        self.assertIn(report["verdict"]["default"], ("on", "off"))
        # The fake worker always writes the merged file: both arms pass.
        self.assertEqual(report["off"]["unit_pass_rate"], 1.0)
        self.assertEqual(report["on"]["unit_pass_rate"], 1.0)

    def test_main_compare_mode_reads_the_db(self):
        report = probe.main([
            "--db-path", self.fx.db_path, "--compare",
            "--variant-off", probe.DEFAULT_VARIANT_OFF, "--variant-on", probe.DEFAULT_VARIANT_ON,
        ])
        self.assertEqual(report, 0)


if __name__ == "__main__":
    unittest.main()
