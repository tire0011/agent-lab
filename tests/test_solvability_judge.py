"""#1264: the local solvability judge, with the model faked (no network)."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.solvability_judge import (build_prompt, estimate_tokens, judge_entries,
                                       judge_entry, main, parse_verdict, truncate_to_tokens)


def ans(reproducible, expected, scope, verdict, quote):
    return {"reproducible": reproducible, "expected_result_stated": expected,
            "scope": scope, "verdict": verdict, "quote": quote}


# The five owner-labelled fixtures from #1260: (repo, number, title, body, comments, owner label, fake answer)
FIXTURES = [
    ("flower", 7953, "Intermittent crash", "It happens only sometimes, without a cause or a reproduction script.", "",
     "not_solvable", ans("no", False, "small", "not_solvable", "without a cause or a reproduction script")),
    ("shap", 3918, "Rework the explanation engine", "This needs a large rework of the whole module.", ["agreed, this is a rewrite"],
     "not_solvable", ans("yes", True, "large", "not_solvable", "large rework of the whole module")),
    ("flower", 101, "Crash on empty input", "Run `flower --empty`; it crashes. Expected: a clean exit.", "",
     "solvable", ans("yes", True, "small", "solvable", "Run `flower --empty`")),
    ("shap", 102, "Typo in docs", "The docs say 'recieve'. Expected: 'receive'.", "",
     "solvable", ans("yes", True, "small", "solvable", "recieve")),
    ("flower", 103, "Add --verbose flag", "Expected: `--verbose` prints each step. Small addition.", "",
     "solvable", ans("yes", True, "small", "solvable", "Expected: `--verbose` prints each step")),
]
FIXTURE_ANSWERS = {f[1]: f[6] for f in FIXTURES}


def fixture_entries():
    return [dict(repo=f[0], number=f[1], title=f[2], body=f[3], comments=f[4]) for f in FIXTURES]


def fake_model(answers):
    def call(prompt):
        for number, answer in answers.items():
            if f"#{number} " in prompt:
                if isinstance(answer, Exception):
                    raise answer
                return answer if isinstance(answer, str) else json.dumps(answer)
        raise AssertionError("prompt matched no fixture")
    return call


class PromptTests(unittest.TestCase):
    def test_prompt_building_and_truncation(self):
        entry = {"repo": "flower", "number": 7, "title": "T", "body": "x" * 40000, "comments": ["c1", "c2"]}
        prompt = build_prompt(entry, body_tokens=100)
        self.assertIn("flower#7 T", prompt)
        self.assertIn("c1\n\nc2", prompt)
        body = prompt.split("Body:\n", 1)[1].split("\nComments:", 1)[0]
        self.assertIn("...[truncated]", body)
        self.assertLessEqual(estimate_tokens(body), 100)
        short = build_prompt({"repo": "r", "number": 1, "title": "t", "body": "short body", "comments": ""}, 100)
        self.assertIn("short body", short)
        self.assertNotIn("...[truncated]", short)
        self.assertLessEqual(estimate_tokens(truncate_to_tokens("y" * 10000, 50)), 50)


class ParseTests(unittest.TestCase):
    def test_valid_answer(self):
        raw = "```json\n" + json.dumps(ans("yes", True, "small", "solvable", "q")) + "\n```"
        verdict = parse_verdict(raw)
        self.assertEqual((verdict["verdict"], verdict["reproducible"], verdict["scope"]),
                         ("solvable", "yes", "small"))
        self.assertIs(verdict["expected_result_stated"], True)

    def test_malformed_answers_give_unclear(self):
        bad = ["not json at all", '{"reproducible": "maybe"}', "[]",
               '{"reproducible": "yes", "expected_result_stated": "yes", "scope": "small", "verdict": "solvable"}',
               '{"reproducible": "yes", "expected_result_stated": true, "scope": "small", "verdict": "solvable", "quote": 5}']
        for raw in bad:
            with self.subTest(raw=raw):
                record = judge_entry({"repo": "r", "number": 1, "title": "t", "body": "b", "comments": ""},
                                     lambda prompt: raw)
                self.assertEqual(record["verdict"], "unclear")
                self.assertIn("error", record)

    def test_timeout_gives_unclear(self):
        record = judge_entry({"repo": "r", "number": 1, "title": "t", "body": "b", "comments": ""},
                             fake_model({1: TimeoutError("too slow")}))
        self.assertEqual((record["verdict"], record["reproducible"]), ("unclear", "unclear"))
        self.assertIn("TimeoutError", record["error"])

    def test_contradictory_solvable_is_downgraded(self):
        raw = json.dumps(ans("no", False, "large", "solvable", "q"))
        self.assertEqual(parse_verdict(raw)["verdict"], "unclear")


class FixturePipelineTests(unittest.TestCase):
    def test_five_owner_labelled_fixtures(self):
        records = judge_entries(fixture_entries(), fake_model(FIXTURE_ANSWERS))
        self.assertEqual(len(records), 5)
        by_number = {r["number"]: r for r in records}
        agreement = sum(by_number[f[1]]["verdict"] == f[5] for f in FIXTURES)
        self.assertGreaterEqual(agreement, 4)
        for number in (7953, 3918):  # never a false "solvable" on these two
            self.assertNotEqual(by_number[number]["verdict"], "solvable")

    def test_main_writes_jsonl_and_discovery(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / "survivors.json"
            source.write_text(json.dumps(fixture_entries()), encoding="utf-8")
            output, discovery = tmp / "state" / "solvability_judge.jsonl", tmp / "discovery.json"
            rc = main([str(source), "--output", str(output), "--write-discovery", str(discovery)],
                      call_model=fake_model(FIXTURE_ANSWERS))
            self.assertEqual(rc, 0)
            lines = output.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 5)
            self.assertEqual(json.loads(lines[0])["number"], 7953)
            annotated = json.loads(discovery.read_text(encoding="utf-8"))
            self.assertEqual(len(annotated), 5)
            for item in annotated:
                self.assertTrue(item["local_judge"].startswith("Local judge: "))


if __name__ == "__main__":
    unittest.main()
