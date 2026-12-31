"""#1411 (#1189 part 1): pure two-pass free review with a fake ``ask``, no model call."""

import os
import unittest
import unittest.mock

from modules import prereview_replay as replay
from modules import prereview_two_pass as two_pass


def _diff(*files):
    out = []
    for path, lines in files:
        out += [f"diff --git a/{path} b/{path}", f"--- a/{path}", f"+++ b/{path}", "@@ -1 +1 @@", *lines]
    return "\n".join(out)


# Test file first on purpose: split_diff must put the non-test Python file first.
DIFF = _diff(
    ("tests/test_alpha.py", [" import unittest", "+class TestAlpha(unittest.TestCase):"]),
    ("modules/alpha.py", [" import os", "-MAX_OLD = 1", "+MAX_RETRIES   = RETRY_CAP + 1"]),
)
CLAIM = "(1) modules/alpha.py: `MAX_RETRIES = RETRY_CAP + 1` bypasses RETRY_CAP"


class FakeAsk:
    def __init__(self, *responses):
        self.responses, self.prompts = list(responses), []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        response = self.responses.pop(0) if self.responses else "NONE"
        if isinstance(response, Exception):
            raise response
        return response


class SplitDiffTest(unittest.TestCase):
    def test_non_test_python_first_deleted_and_binary_skipped(self):
        self.assertEqual(["modules/alpha.py", "tests/test_alpha.py"],
                         [p for p, _ in two_pass.split_diff(DIFF)])
        mixed = _diff(("modules/gone.py", ["deleted file mode 100644", "-x = 1"]),
                      ("assets/logo.png", ["Binary files a/x b/x differ"]),
                      ("modules/keep.py", ["+KEEP = 1"]))
        self.assertEqual(["modules/keep.py"], [p for p, _ in two_pass.split_diff(mixed)])

    def test_complete_prompts_respect_byte_cap(self):
        big = "+y = '\u00e4'\n" * 1000
        for cap in (1, 20, 100, 700, 2000):  # below the marker, below the fixed text, above both
            with unittest.mock.patch.dict(os.environ, {replay.PROMPT_BYTE_CAP_ENV: str(cap)}):
                for prompt in (two_pass.file_prompt("\u00e4" * 5000, "modules/alpha.py", big),
                               two_pass.file_prompt("T", "d/" * 5000 + "a.py", "+x = 1"),
                               two_pass.check_prompt(CLAIM, big),
                               two_pass.check_prompt("\u00e4" * 5000, "+x = 1")):
                    self.assertLessEqual(len(prompt.encode("utf-8")), cap)
        prompt = two_pass.file_prompt("t" * 50_000, "modules/alpha.py", "+x = 1")
        self.assertIn("File: modules/alpha.py\n\nDiff:\n+x = 1", prompt)  # long title cut first


class ReviewTest(unittest.TestCase):
    def test_two_files_give_two_prompts_each_with_only_its_own_file(self):
        ask = FakeAsk("NONE", "NONE")
        result = two_pass.review(DIFF, "Title", ask)
        alpha_prompt, test_prompt = ask.prompts
        self.assertEqual(2, result["calls"])
        self.assertIn("File: modules/alpha.py", alpha_prompt)
        self.assertIn("MAX_RETRIES", alpha_prompt)
        self.assertNotIn("TestAlpha", alpha_prompt)
        self.assertIn("File: tests/test_alpha.py", test_prompt)
        self.assertIn("TestAlpha", test_prompt)
        self.assertNotIn("MAX_RETRIES", test_prompt)
        self.assertEqual(("NONE", 0), (result["answer"], result["files_skipped"]))

    def test_ungrounded_claims_dropped_without_check_call(self):
        self.assertTrue(two_pass.is_grounded(CLAIM, two_pass.split_diff(DIFF)[0][1]))  # whitespace
        for claim in ("(1) modules/alpha.py: run retries past the cap",      # no quote
                      "(1) modules/alpha.py: `import os` is now unused",      # context line
                      "(1) modules/alpha.py: `MAX_OLD = 1` still referenced",  # removed line
                      "(1) modules/alpha.py: `CAP + 1` overflows"):           # quote < 8 chars
            result = two_pass.review(DIFF, "Title", FakeAsk(claim, "NONE"))
            self.assertEqual(2, result["calls"], claim)
            self.assertEqual([], result["grounded_claims"], claim)
            self.assertEqual("NONE", result["answer"], claim)

    def test_check_verdicts(self):
        for verdict, kept in (("REFUTED: no", False), ("I cannot tell", False), ("CONFIRMED: x", True)):
            result = two_pass.review(DIFF, "Title", FakeAsk(CLAIM, "NONE", verdict))
            self.assertEqual(3, result["calls"], verdict)
            self.assertEqual(kept, bool(result["confirmed_claims"]), verdict)

    def test_answer_parses_and_scores_with_replay_helpers(self):
        result = two_pass.review(DIFF, "Title", FakeAsk(CLAIM, "NONE", "CONFIRMED"))
        answer = result["answer"]
        self.assertTrue(answer.startswith("Blocking problems: (1) "), answer)
        self.assertEqual(result["confirmed_claims"], [f.text for f in replay.local_claims(answer)])
        reason = ("Review by codex blocked the merge: x. Blocking problems: "
                  "(1) In modules/alpha.py, MAX_RETRIES bypasses RETRY_CAP for run.")
        scored = replay.match(answer, replay.paid_findings(reason))
        self.assertEqual((1.0, {"modules/alpha.py"}), (scored.recall, scored.hit_paths))
        self.assertEqual([], replay.local_claims("NONE"))

    def test_file_and_check_limits_and_files_skipped(self):
        diff = _diff(("modules/aa.py", ["+ALPHA = 100"]), ("modules/bb.py", ["+BETA = 200"]),
                     ("modules/cc.py", ["+GAMMA = 300"]))
        answer_a = "(1) modules/aa.py: `ALPHA = 100` one (2) modules/aa.py: `ALPHA = 100` two"
        answer_b = "(1) modules/bb.py: `BETA = 200` one (2) modules/bb.py: `BETA = 200` two"
        ask = FakeAsk(answer_a, answer_b, "CONFIRMED", "CONFIRMED", "CONFIRMED")
        result = two_pass.review(diff, "Title", ask, max_files=2, max_checks=3)
        self.assertEqual(1, result["files_skipped"])
        self.assertEqual(5, result["calls"])  # 2 file prompts + 3 checks
        self.assertEqual([4, 4, 3], [len(result[f"{kind}_claims"])
                                     for kind in ("raw", "grounded", "confirmed")])

    def test_claim_without_the_reviewed_path_gets_it(self):
        for claim in ("(1) `MAX_RETRIES = RETRY_CAP + 1` is wrong",
                      "(1) other.py: `MAX_RETRIES = RETRY_CAP + 1` is wrong"):
            answer = two_pass.review(DIFF, "T", FakeAsk(claim, "NONE", "CONFIRMED"))["answer"]
            self.assertEqual(["modules/alpha.py"], [f.path for f in replay.local_claims(answer)])

    def test_ask_exception_propagates_at_every_call_and_a_rerun_is_complete(self):
        script = (CLAIM, "NONE", "CONFIRMED")
        clean = two_pass.review(DIFF, "Title", FakeAsk(*script))
        for at in range(3):  # first file, second file, check
            ask = FakeAsk(*script[:at], RuntimeError("rate limited"))
            with self.assertRaisesRegex(RuntimeError, "rate limited"):
                two_pass.review(DIFF, "Title", ask)
            self.assertEqual(at + 1, len(ask.prompts))  # no call after the failure
            self.assertEqual(clean, two_pass.review(DIFF, "Title", FakeAsk(*script)))
