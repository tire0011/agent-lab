"""Tests for the #1049 / #975 decision record docs/measurements/975_mlock_decision.md.

The record posts the PR #980 six-run numbers on #699 and confirms the VM runs
MLOCK=0: MLOCK=0 averaged 2.793 tok/s, MLOCK=1 (shim run, the deployed binary
has no --mlock) averaged 2.349 tok/s (-15.9 %), and the 2026-11-26 owner rule
(+10 % tok/s, no OOM, test slowdown at most 20 %) gives the verdict MLOCK=0.

These tests pin that the doc exists and carries the two averages, the delta
and the verdict; that the six-run table is complete and consistent with the
stated averages (a half-written or twice-appended table fails); and that the
doc names the #699 comment it was posted as, exactly once.

Set NEXUS_TEST_CHECK_699_COMMENT=1 to also fetch that comment with `gh` and check
that it exists once and carries the same table rows and verdict.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs" / "measurements" / "975_mlock_decision.md"
COMMENT_ID = "7662649970"
COMMENT_URL = f"https://github.com/tire0011/agent-lab/issues/699#issuecomment-{COMMENT_ID}"
ROW_RE = re.compile(r"^\|\s*([01])\s*\|\s*(\d)\s*\|.*\|\s*$", re.MULTILINE)


def table_rows(text: str) -> list[str]:
    """Return the normalized six-run table rows (MLOCK, run, ...) in order."""
    return [re.sub(r"\s+", " ", m.group(0).strip()) for m in ROW_RE.finditer(text)]


def generation_tok_s(row: str) -> tuple[int, int, float]:
    cells = [c.strip() for c in row.strip("|").split("|")]
    return int(cells[0]), int(cells[1]), float(cells[3])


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
        self.assertRegex(self.text, r"## Verdict\s+\*\*MLOCK=0\.\*\*")

    def test_records_the_delta_and_rule(self) -> None:
        self.assertIn("-15.9", self.text)
        self.assertIn("+10", self.text)
        self.assertIn("2026-11-26", self.text)
        self.assertIn("20 %", self.text)
        self.assertIn("shim", self.text.lower())

    def test_table_has_exactly_six_unique_runs(self) -> None:
        rows = table_rows(self.text)
        keys = [generation_tok_s(r)[:2] for r in rows]
        self.assertEqual(len(rows), 6, "table must have six runs, not a partial or duplicated one")
        self.assertEqual(sorted(keys), [(m, r) for m in (0, 1) for r in (1, 2, 3)])

    def test_table_matches_stated_averages_and_delta(self) -> None:
        by_mlock: dict[int, list[float]] = {0: [], 1: []}
        for row in table_rows(self.text):
            mlock, _run, gen = generation_tok_s(row)
            by_mlock[mlock].append(gen)
        avg0 = sum(by_mlock[0]) / len(by_mlock[0])
        avg1 = sum(by_mlock[1]) / len(by_mlock[1])
        self.assertAlmostEqual(avg0, 2.793, places=3)
        self.assertAlmostEqual(avg1, 2.349, places=3)
        self.assertAlmostEqual((avg1 / avg0 - 1) * 100, -15.9, places=1)
        # Owner rule: keep MLOCK=1 only at >= +10 %; the measured delta fails it.
        self.assertLess((avg1 / avg0 - 1) * 100, 10.0)

    def test_records_live_state_read_only(self) -> None:
        self.assertIn('{"status":"ok"}', self.text)
        self.assertIn("LimitMEMLOCK=infinity", self.text)
        self.assertIn("No tune, switch, or restart was issued", self.text)

    def test_names_the_699_comment_exactly_once(self) -> None:
        self.assertIn("## Posted on #699", self.text)
        self.assertEqual(self.text.count(COMMENT_URL), 1)
        self.assertIn("did **not** post a duplicate", self.text)


@unittest.skipUnless(
    os.environ.get("NEXUS_TEST_CHECK_699_COMMENT") == "1" and shutil.which("gh"),
    "set NEXUS_TEST_CHECK_699_COMMENT=1 (needs gh login) to check the live #699 comment",
)
class Live699CommentTests(unittest.TestCase):
    def test_comment_posted_once_with_same_table(self) -> None:
        out = subprocess.run(
            ["gh", "api", "--paginate", "repos/tire0011/agent-lab/issues/699/comments"],
            check=True, capture_output=True, text=True, timeout=60,
        ).stdout
        # --paginate concatenates JSON arrays; split them back apart.
        comments = [c for chunk in re.split(r"(?<=\])\s*(?=\[)", out.strip()) for c in json.loads(chunk)]
        matches = [c for c in comments if "MLOCK decision record (#1049" in c["body"]]
        self.assertEqual(len(matches), 1, "expected exactly one #1049 record comment on #699")
        self.assertEqual(str(matches[0]["id"]), COMMENT_ID)
        body = matches[0]["body"]
        self.assertEqual(table_rows(body), table_rows(DOC.read_text(encoding="utf-8")))
        self.assertIn("MLOCK=0", body)
        self.assertIn("2.793", body)
        self.assertIn("2.349", body)


if __name__ == "__main__":
    unittest.main()
