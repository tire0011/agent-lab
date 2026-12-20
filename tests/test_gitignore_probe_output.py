"""Probe output must never be staged (#1120, part 2 of #1129).

``scripts/local_prereview_replay.py`` writes JSONL measurement artifacts to
``state/prereview_replay/<date>.jsonl``. Those files sit untracked in the
checkout and made an earlier adoption fail when it tried to delete a tracked
file (d613d733), so the directory is gitignored instead of deleted.
"""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = "state/prereview_replay/2026-12-19.jsonl"


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, text=True, capture_output=True,
    )


class GitignoreProbeOutputTests(unittest.TestCase):
    def test_probe_output_path_is_ignored(self) -> None:
        result = _git("check-ignore", "-q", PROBE_PATH)
        self.assertEqual(
            result.returncode, 0,
            f"git check-ignore -q {PROBE_PATH} failed: {result.stderr}",
        )

    def test_no_probe_output_is_tracked(self) -> None:
        result = _git("ls-files", "state/prereview_replay")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip(), "",
            "tracked files under state/prereview_replay would need deletion",
        )

    def test_gitignore_entry_has_one_line_comment(self) -> None:
        lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        index = lines.index("state/prereview_replay/")
        self.assertGreater(index, 0)
        self.assertTrue(lines[index - 1].startswith("#"))


if __name__ == "__main__":
    unittest.main()
