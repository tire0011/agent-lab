"""Issue #1128 (#1120 part 1): the #1076 prereview doc must show the live numbers.

The live probes ran on the VM llama-server and their numbers were posted on
#1076 (2026-12-19: 20/20 cases, recall 0/26 = 0.0%, false alarms 2/10 =
20.0%; 2026-12-20 vm8 run: recall 0/5, false alarms 1/5). The doc must carry
those results and the "do not wire" decision, and must no longer claim that
no isolated VM model was available with zero answers.
"""

from __future__ import annotations

import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_PATH = REPO_ROOT / "docs" / "measurements" / "1076_prereview.md"


class Issue1120DocTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = DOC_PATH.read_text(encoding="utf-8")

    def test_doc_mentions_recall(self) -> None:
        self.assertIn("Recall", self.text)

    def test_doc_has_2026_12_19_recall_count(self) -> None:
        self.assertIn("0/26", self.text)

    def test_doc_states_do_not_wire_decision(self) -> None:
        self.assertIn("do not wire", self.text.lower())

    def test_doc_no_longer_claims_zero_answers(self) -> None:
        self.assertNotIn("zero answers", self.text.lower())

    def test_doc_cites_jsonl_probe_output_names(self) -> None:
        self.assertIn("state/prereview_replay/2026-12-19.jsonl", self.text)
        self.assertIn("state/prereview_replay/2026-12-20-vm8.jsonl", self.text)


if __name__ == "__main__":
    unittest.main()
