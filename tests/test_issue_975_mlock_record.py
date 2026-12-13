"""Tests for the #1049 / #975 decision record docs/measurements/975_mlock_decision.md.

The record posts the PR #980 six-run numbers on #699 and confirms the VM runs
MLOCK=0: MLOCK=0 averaged 2.793 tok/s, MLOCK=1 (shim run, the deployed binary
has no --mlock) averaged 2.349 tok/s (-15.9 %), and the 2026-11-26 owner rule
(+10 % tok/s, no OOM, test slowdown at most 20 %) gives the verdict MLOCK=0.
These tests pin that the doc exists and carries the two averages, the delta,
and the verdict.
"""

from __future__ import annotations

import unittest
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs" / "measurements" / "975_mlock_decision.md"


class MlockDecisionRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = DOC.read_text(encoding="utf-8") if DOC.exists() else ""

    def test_doc_exists(self) -> None:
        self.assertTrue(DOC.exists(), f"missing decision record {DOC}")

    def test_names_both_averages(self) -> None:
        self.assertIn("2.793", self.text, "MLOCK=0 average 2.793 tok/s missing")
        self.assertIn("2.349", self.text, "MLOCK=1 average 2.349 tok/s missing")

    def test_states_mlock_0_verdict(self) -> None:
        self.assertIn("MLOCK=0", self.text)

    def test_records_the_delta_and_rule(self) -> None:
        self.assertIn("-15.9", self.text)
        self.assertIn("+10", self.text)
        self.assertIn("shim", self.text.lower())


if __name__ == "__main__":
    unittest.main()
