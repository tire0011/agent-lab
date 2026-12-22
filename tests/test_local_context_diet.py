"""#1155: the local worker diets the context instead of raising context_too_small.

When even the smallest ``_FILE_LEVELS`` excerpt overflows n_ctx, the worker now
ranks the excerpt windows of all named files (distinct keyword hits, then a
task-named def/class), keeps the best until the prompt fits, and only then
drops files (the ``Likely files:`` hint's, else the first two). These tests use
a fake counter and no model.
"""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from modules.local_coding_worker import (
    CONTEXT_TOO_SMALL,
    ContextTooSmallError,
    _FILE_LEVELS,
    _SYSTEM_PROMPT,
    _hinted_files,
    _keywords,
    _render_files,
    _render_prompt,
    build_prompt_parts,
)

_BUDGET = 12_000  # n_ctx 16384 - 4128 output - 256 margin


class _Counter:
    """Deterministic counter: one token per 4 bytes, rounded up."""

    source = "test"

    async def __call__(self, text: str) -> int:
        return -(-len(text.encode("utf-8")) // 4)


class _Client:
    timeout = 300.0


def _plan(essential: str, repo: Path, *, n_ctx: int = 16_384, max_output: int = 4_128,
          likely_files: tuple[str, ...] = ()):
    return asyncio.run(build_prompt_parts(
        essential, "", str(repo), _Client(), max_output_tokens=max_output,
        n_ctx=n_ctx, n_ctx_source="test", counter=_Counter(), likely_files=likely_files,
    ))


def _base_tokens(essential: str) -> int:
    """The step-1 measurement: system prompt plus the prompt without files."""
    counter = _Counter()
    return asyncio.run(counter(_SYSTEM_PROMPT)) + asyncio.run(
        counter(_render_prompt(essential, "", "")))


class LocalContextDietTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name: str, text: str) -> None:
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    # ---- 1. eight files plus a long issue fit the budget, best window kept ----

    def test_eight_files_and_long_issue_fit_instead_of_raising(self):
        keywords = [f"marker_{i:03d}" for i in range(40)]
        for f in range(8):
            lines = []
            for i in range(300):
                if i % 15 == 0:
                    lines.append(f"{keywords[(f * 20 + i // 15) % 40]} = {i}  # hit")
                else:
                    lines.append(f"filler line {i} about ordinary prose")
            if f == 4:
                # The best window: four distinct keywords and a named def.
                lines[100] = "def marker_000():  # sentinel-top-window"
                lines[101] = "marker_001 = 1"
                lines[102] = "marker_002 = 2"
                lines[103] = "marker_003 = 3"
            if f == 7:
                lines[295] = "marker_039 = 295  # sentinel-cut-window"
            self._write(f"diet_file_{f}.py", "\n".join(lines) + "\n")
        filler = ("the issue reports that the worker should shrink the context "
                  "when the prompt overflows the local model window ")
        essential = (
            "Fix the local worker context diet.\n\n" + filler * 220
            + "\n\nKeywords: " + ", ".join(f"`{k}`" for k in keywords)
            + "\n\nFiles: " + ", ".join(f"diet_file_{f}.py" for f in range(8))
        )
        self.assertGreaterEqual(len(essential.split()), 3_000)

        # Sanity: every _FILE_LEVELS level overflows, so the old code raised here.
        files = _hinted_files(essential, str(self.repo), ())
        counter = _Counter()

        async def smallest_level_tokens() -> int:
            files_text = _render_files(files, _keywords(essential), _FILE_LEVELS[-1])
            return (await counter(_SYSTEM_PROMPT)
                    + await counter(_render_prompt(essential, files_text, "")))

        self.assertGreater(asyncio.run(smallest_level_tokens()), _BUDGET)

        plan = _plan(essential, self.repo)

        self.assertLessEqual(plan.prompt_tokens, _BUDGET)
        self.assertEqual(len(_FILE_LEVELS), plan.file_level)  # beyond every level
        self.assertEqual([], plan.files_dropped)
        self.assertGreaterEqual(plan.windows_kept, 1)
        # The window with the most keyword hits (and the named def) is kept.
        self.assertIn("sentinel-top-window", plan.prompt)
        self.assertIn("def marker_000():", plan.prompt)
        # The diet really cut: the lowest-ranked window did not survive.
        self.assertNotIn("sentinel-cut-window", plan.prompt)

    # ---- 2. a case that fits today keeps exactly the same prompt ----

    def test_fitting_case_prompt_is_byte_identical(self):
        self._write("alpha.py", "value = 1\n")
        self._write("beta.py", "other = 2\n")
        essential = "Change alpha.py and beta.py so the tests pass."
        files = _hinted_files(essential, str(self.repo), ())

        plan = _plan(essential, self.repo, n_ctx=8_192, max_output=1_024)

        expected_files = _render_files(files, _keywords(essential), _FILE_LEVELS[0])
        self.assertEqual(_render_prompt(essential, expected_files, ""), plan.prompt)
        self.assertEqual(0, plan.file_level)
        self.assertEqual(0, plan.windows_kept)
        self.assertEqual([], plan.files_dropped)

    def test_fitting_case_at_a_middle_level_is_byte_identical(self):
        # No keyword hits, so every level falls back to its head lines.
        lines = [f"filler line {i} about ordinary prose" for i in range(400)]
        self._write("big_file.py", "\n".join(lines) + "\n")
        essential = "Change big_file.py so the tests pass."
        files = _hinted_files(essential, str(self.repo), ())
        keywords = _keywords(essential)
        counter = _Counter()

        async def tokens(files_text: str) -> int:
            return (await counter(_SYSTEM_PROMPT)
                    + await counter(_render_prompt(essential, files_text, "")))

        # Pick the first level that fits a 3000-token budget, as the loop does.
        budget = 3_000
        level_used = None
        for index, level in enumerate(_FILE_LEVELS):
            if asyncio.run(tokens(_render_files(files, keywords, level))) <= budget:
                level_used = index
                break
        self.assertIsNotNone(level_used, "test setup: no level fits")
        self.assertGreater(level_used, 0, "test setup: level 0 must not fit")
        n_ctx = budget + 1_024 + 256

        plan = _plan(essential, self.repo, n_ctx=n_ctx, max_output=1_024)

        expected_files = _render_files(files, keywords, _FILE_LEVELS[level_used])
        self.assertEqual(_render_prompt(essential, expected_files, ""), plan.prompt)
        self.assertEqual(level_used, plan.file_level)
        self.assertEqual(0, plan.windows_kept)
        self.assertEqual([], plan.files_dropped)

    # ---- 3. instructions alone over the budget still raise ----

    def test_instructions_alone_over_budget_still_raise(self):
        self._write("alpha.py", "value = 1\n")
        essential = ("Change alpha.py. " + "filler prose about the issue " * 4_000)
        self.assertGreater(_base_tokens(essential), _BUDGET)

        with self.assertRaises(ContextTooSmallError) as caught:
            _plan(essential, self.repo)

        self.assertTrue(str(caught.exception).startswith(CONTEXT_TOO_SMALL))
        self.assertIn("the instructions and the goal", str(caught.exception))

    # ---- 4. the Likely files: hint decides which files survive step (b) ----

    def _razor_essential(self, names: list[str], hint: str = "") -> str:
        """An essential whose base prompt nearly fills the context budget."""
        essential = (
            "Fix the worker. Files: " + ", ".join(names)
            + ("\n\n" + hint if hint else "")
            + "\n\n" + "filler prose about the issue " * 200
        )
        return essential

    def _n_ctx_for(self, essential: str, room: int, max_output: int = 4_128) -> int:
        """n_ctx leaving exactly *room* tokens between the base prompt and n_ctx."""
        return _base_tokens(essential) + room + max_output + 256

    def test_likely_files_hint_decides_step_b_survivors(self):
        names = [f"diet_file_{f}.py" for f in range(8)]
        for name in names:
            self._write(name, "value = 1\n")
        hint = "Likely files: diet_file_2.py, diet_file_6.py"
        essential = self._razor_essential(names, hint)
        # Room for the base prompt plus about half of the eight omitted lines:
        # the full skeleton overflows (step a fails), two files fit (step b).
        omitted = "".join(f"\n--- {name} --- (1 lines, not shown)" for name in names)
        counter = _Counter()
        skeleton_extra = asyncio.run(counter(omitted)) - asyncio.run(counter(" none"))
        n_ctx = self._n_ctx_for(essential, room=skeleton_extra // 2)

        plan = _plan(essential, self.repo, n_ctx=n_ctx)

        self.assertEqual(len(_FILE_LEVELS), plan.file_level)  # the diet ran
        self.assertEqual(
            ["diet_file_0.py", "diet_file_1.py", "diet_file_3.py", "diet_file_4.py",
             "diet_file_5.py", "diet_file_7.py"],
            plan.files_dropped,
        )
        self.assertIn("--- diet_file_2.py ---", plan.prompt)
        self.assertIn("--- diet_file_6.py ---", plan.prompt)
        self.assertNotIn("--- diet_file_0.py ---", plan.prompt)
        self.assertLessEqual(plan.prompt_tokens, plan.budget_tokens)

    def test_step_b_without_hint_keeps_the_first_two_named_files(self):
        names = [f"diet_file_{f}.py" for f in range(8)]
        for name in names:
            self._write(name, "value = 1\n")
        essential = self._razor_essential(names)
        omitted = "".join(f"\n--- {name} --- (1 lines, not shown)" for name in names)
        counter = _Counter()
        skeleton_extra = asyncio.run(counter(omitted)) - asyncio.run(counter(" none"))
        n_ctx = self._n_ctx_for(essential, room=skeleton_extra // 2)

        plan = _plan(essential, self.repo, n_ctx=n_ctx)

        self.assertEqual(len(_FILE_LEVELS), plan.file_level)  # the diet ran
        self.assertEqual(names[2:], plan.files_dropped)
        self.assertIn("--- diet_file_0.py ---", plan.prompt)
        self.assertIn("--- diet_file_1.py ---", plan.prompt)
        self.assertNotIn("--- diet_file_2.py ---", plan.prompt)

    def test_even_two_files_overflow_sends_no_file_content_instead_of_raising(self):
        names = [f"diet_file_{f}.py" for f in range(8)]
        for name in names:
            self._write(name, "value = 1\n")
        essential = self._razor_essential(names)
        # Less room than two omitted lines need: only the no-files prompt fits.
        n_ctx = self._n_ctx_for(essential, room=1)

        plan = _plan(essential, self.repo, n_ctx=n_ctx)

        self.assertEqual(len(_FILE_LEVELS), plan.file_level)  # the diet ran
        self.assertEqual(names, plan.files_dropped)
        self.assertEqual(0, plan.windows_kept)
        self.assertIn("Contents of target files (relevant parts): none", plan.prompt)
        self.assertLessEqual(plan.prompt_tokens, plan.budget_tokens)


if __name__ == "__main__":
    unittest.main()
