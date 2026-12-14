"""Tests for ``modules.measurement_refs`` (#1066).

Measurement records may only cite code that exists on the branch: the #1019
probe record cited ``modules.sr_grammar_probe.compare`` and
``scripts/hunk_replay.py --resume --seed`` from the unmerged #1017 branch
(PR #1020). These tests pin the extraction, the missing-reference verdict,
the proposed/Planned skip rules, the gate wiring (including the
``NEXUS_MEASUREMENT_REF_CHECK=0`` kill switch) and a regression guard over
every current ``docs/measurements/*.md``.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from modules.measurement_refs import (
    FAILURE_PREFIX,
    MEASUREMENT_REF_CHECK_ENV_VAR,
    check_changed_measurement_docs,
    extract_refs,
    measurement_ref_check_enabled,
    measurement_ref_failure,
    missing_refs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# The original, uncorrected 1019 record (fixture copy): the compare verdict and
# the --resume/--seed invocation came from the unmerged #1017 branch.
ORIGINAL_1019_DOC = """\
# Issue #1019 probe record: SR grammar probe part 3, a bounded --resume tick of both arms

Part 3 of #707 (split into #1017 part 1, #1018 part 2, #1019 part 3). This
document records one bounded run of the two probe arms; per the issue, an
`incomplete` compare means progress is posted on #707 and no code change is
made (the `NEXUS_LOCAL_SR_GRAMMAR` default in `modules/sr_grammar.py` is
untouched and #707 stays open).

## Setup

- Fixed #649 hunk set: the 98 merged paid experiments (adoption status
  `adopted`, provider `codex`/`claude`, non-empty `base_commit_sha`) in
  canonical adoption order (`COALESCE(a.ended_at, a.updated_at, e.created_at)`),
  derived from the production DB snapshot named by `NEXUS_PROD_DB_SNAPSHOT`
  (read-only copy; the live database is never opened).
- Both arms run through the part-1 driver (`scripts/hunk_replay.py --arm
  off|on --resume --seed 42`, experiment `2584e63f` / commit `e2c4270`):
  `--resume` skips units with a scored row for the arm's variant and retries
  interrupted unscored ones, seed 42 is passed to the local model, and the
  rows land in `local_replay_units` with variant `sr_off`/`sr_on` and
  `sr_grammar` 0/1.
- Host: `vm` - home-gpu is off (`NEXUS_HOME_GPU` is not set, the PC did not
  answer), local `qwen2.5-coder-7b-instruct Q4_K_M` at ~2.6 tok/s, so a full
  pass over the 98-experiment set takes hours and proceeds across ticks.
- This tick was bounded to the first experiment of the set
  (`01d03ab57e454f8c8670850e239507d1`, 5 hunk units) with at most 2 todo units
  per arm invocation.

## Result this tick

Units done per arm:

- `sr_off`: 5 finished units (4 scored, 1 timeout after 3 format rounds);
  experiment 1 of 98 done.
- `sr_on`: 4 finished units (4 scored); experiment 1 of 98 done,
  `compute_budget` still todo.

`modules.sr_grammar_probe.compare` (part 1) over the two arms' rows:

- verdict: `incomplete`
- missing: `01d03ab57e454f8c8670850e239507d1:modules/prompt_budget.py:compute_budget`
  (sr_off timed out, sr_on has not run it yet)
- observed metrics (context only, not a verdict): format_round_rate 1.5 vs
  1.5, unit_pass_rate 0.0 vs 0.0, generation tok/s 2.64 vs 2.57.

Progress was posted on #707 (comment 7656075963). No code change: the
default of `NEXUS_LOCAL_SR_GRAMMAR` stays as it is, DECISIONS.md is unchanged,
and #707 stays open until both arms cover the same unit set over the fixed
hunk set, at which point the numbers go to #637 and #694 and the default is
set from the verdict.
"""


class ExtractRefsTestCase(unittest.TestCase):
    def test_finds_module_path_and_flag_refs(self) -> None:
        refs = extract_refs(ORIGINAL_1019_DOC)
        by_text = {ref.text: ref for ref in refs}
        self.assertEqual(by_text["modules.sr_grammar_probe.compare"].kind, "module")
        self.assertEqual(by_text["modules.sr_grammar_probe.compare"].name, "compare")
        self.assertEqual(by_text["modules/sr_grammar.py"].kind, "path")
        self.assertEqual(by_text["scripts/hunk_replay.py"].kind, "path")
        # Flags of the same (line-wrapped) backticked span belong to the script.
        for flag in ("--arm", "--resume", "--seed"):
            self.assertEqual(by_text[flag].kind, "flag")
            self.assertEqual(by_text[flag].script, "scripts/hunk_replay.py")
        # Non-code spans are not refs.
        self.assertNotIn("incomplete", by_text)
        self.assertNotIn("NEXUS_LOCAL_SR_GRAMMAR", by_text)

    def test_proposed_fence_and_planned_lines_are_skipped(self) -> None:
        doc = "\n".join([
            "`modules.sr_grammar` is real.",
            "Planned: `modules.sr_grammar_probe.compare`",
            "```proposed",
            "`modules.sr_grammar_probe.compare` and `scripts/hunk_replay.py --resume --seed 42`",
            "```",
            "`modules.sr_grammar.no_such_function` is not real.",
        ])
        texts = [ref.text for ref in extract_refs(doc)]
        self.assertEqual(texts, ["modules.sr_grammar", "modules.sr_grammar.no_such_function"])


class MissingRefsTestCase(unittest.TestCase):
    def test_original_1019_doc_is_flagged(self) -> None:
        missing = missing_refs(ORIGINAL_1019_DOC, REPO_ROOT)
        self.assertEqual(
            sorted(missing),
            sorted(["modules.sr_grammar_probe.compare", "--resume", "--seed"]),
        )

    def test_existing_refs_give_no_findings(self) -> None:
        doc = (
            "See `modules.sr_grammar` and run "
            "`scripts/hunk_replay.py --arm on --via home-gpu`."
        )
        self.assertEqual(missing_refs(doc, REPO_ROOT), [])

    def test_nonexistent_function_in_existing_module_is_flagged(self) -> None:
        self.assertEqual(
            missing_refs("`modules.sr_grammar.no_such_function_xyz`", REPO_ROOT),
            ["modules.sr_grammar.no_such_function_xyz"],
        )
        self.assertEqual(
            missing_refs("`modules.sr_grammar.build_sr_grammar`", REPO_ROOT), []
        )

    def test_missing_path_is_flagged(self) -> None:
        self.assertEqual(
            missing_refs("`modules/no_such_module.py`", REPO_ROOT),
            ["modules/no_such_module.py"],
        )


class GateWiringTestCase(unittest.TestCase):
    def _fake_repo(self, doc_text: str) -> tuple[tempfile.TemporaryDirectory, str]:
        temp = tempfile.TemporaryDirectory(prefix="nexus-measurement-refs-")
        doc = Path(temp.name) / "docs" / "measurements" / "9999_fake.md"
        doc.parent.mkdir(parents=True)
        doc.write_text(doc_text, encoding="utf-8")
        return temp, temp.name

    def test_fake_diff_with_missing_ref_fails_verification(self) -> None:
        temp, root = self._fake_repo(
            "# fake\n\nVerdict from `modules.sr_grammar_probe.compare`.\n"
        )
        self.addCleanup(temp.cleanup)
        changed = ["docs/measurements/9999_fake.md", "modules/other.py"]
        hits = check_changed_measurement_docs(changed, root)
        self.assertEqual(hits, ["modules.sr_grammar_probe.compare"])
        message = measurement_ref_failure(changed, root)
        self.assertIsNotNone(message)
        self.assertTrue(message.startswith(FAILURE_PREFIX))
        self.assertIn("modules.sr_grammar_probe.compare", message)

    def test_kill_switch_disables_the_check(self) -> None:
        temp, root = self._fake_repo(
            "# fake\n\nVerdict from `modules.sr_grammar_probe.compare`.\n"
        )
        self.addCleanup(temp.cleanup)
        changed = ["docs/measurements/9999_fake.md"]
        env = {MEASUREMENT_REF_CHECK_ENV_VAR: "0"}
        self.assertFalse(measurement_ref_check_enabled(env))
        self.assertEqual(check_changed_measurement_docs(changed, root, env=env), [])
        self.assertIsNone(measurement_ref_failure(changed, root, env=env))
        # Default (unset) is enabled.
        self.assertTrue(measurement_ref_check_enabled({}))

    def test_clean_diff_passes(self) -> None:
        temp, root = self._fake_repo("# fake\n\nNothing to cite here.\n")
        self.addCleanup(temp.cleanup)
        changed = ["docs/measurements/9999_fake.md"]
        self.assertEqual(check_changed_measurement_docs(changed, root), [])
        self.assertIsNone(measurement_ref_failure(changed, root))

    def test_gate_is_wired_into_the_verification_mixin(self) -> None:
        from modules.experiment_service.service_parts.verification import VerificationMixin

        self.assertTrue(hasattr(VerificationMixin, "_measurement_ref_gate"))


class CurrentDocsRegressionTestCase(unittest.TestCase):
    """Every docs/measurements/*.md on main passes; proves the 1019 correction."""

    def test_all_current_measurement_docs_pass(self) -> None:
        docs = sorted((REPO_ROOT / "docs" / "measurements").glob("*.md"))
        self.assertTrue(docs, "no measurement docs found")
        for doc in docs:
            with self.subTest(doc=doc.name):
                self.assertEqual(missing_refs(doc.read_text(encoding="utf-8"), REPO_ROOT), [])


if __name__ == "__main__":
    unittest.main()
