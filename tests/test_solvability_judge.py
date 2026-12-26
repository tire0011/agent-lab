"""#1264: the local solvability judge, with the model faked (no network)."""

import json
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.solvability_judge import (build_prompt, estimate_tokens, judge_entries,
                                       judge_entry, main, make_http_call_model, parse_verdict, truncate_to_tokens)


def ans(reproducible, expected, scope, verdict, quote):
    return {"reproducible": reproducible, "expected_result_stated": expected,
            "scope": scope, "verdict": verdict, "quote": quote}


# Condensed cases from tire0011/agent-lab#1260, issuecomment-8060481676.
# Only "holds up" is a positive recommendation. Keep the distinct owner reasons.
FIXTURES = [
    ("flwrlabs/flower", 7953, "Simulator run occasionally does not start",
     "Sometimes flwr run . --stream reports success but the run does not start.", [],
     "not solvable as it stands", ans("no", False, "small", "not_solvable", "Sometimes")),
    ("shap/shap", 3918, "DeepExplainer additivity error with HyenaDNA",
     "PyTorch backend lacks support for multiple operators in this model.", ["Marked stale"],
     "large rework", ans("yes", True, "large", "not_solvable", "lacks support for multiple operators")),
    ("mne-tools/mne-python", 14780, "cluster_test mixes channels",
     "Use synthetic subjects with different bad channels. Expected: raise on mismatched channel names.", [],
     "holds up", ans("yes", True, "small", "solvable", "raise on mismatched channel names")),
    ("deepset-ai/haystack", 14458, "Compaction drops tool call rejection",
     "Compaction loses a rejected call. I have a small fix with tests. Would you accept a PR for this?", [],
     "not free", ans("yes", True, "small", "not_solvable", "I have a small fix with tests")),
    ("qdrant/qdrant", 12294, "Conditional upserts with repeated point id",
     "insert_only lets the second copy overwrite the first.", ["If this issue is parked can I solve it?"],
     "not wanted", ans("yes", True, "small", "not_solvable", "issue is parked")),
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

    def test_missing_or_blank_evidence(self):
        missing = dict(FIXTURE_ANSWERS[14780])
        del missing["quote"]
        for data in (missing, dict(missing, quote=""), dict(missing, quote="  ")):
            self.assertEqual(judge_entry({}, lambda _: json.dumps(data))["verdict"], "unclear")

    def test_timeout_gives_unclear(self):
        record = judge_entry({"repo": "r", "number": 1, "title": "t", "body": "b", "comments": ""},
                             fake_model({1: TimeoutError("too slow")}))
        self.assertEqual((record["verdict"], record["reproducible"]), ("unclear", "unclear"))
        self.assertIn("TimeoutError", record["error"])

    def test_contradictory_solvable_is_downgraded(self):
        raw = json.dumps(ans("no", False, "large", "solvable", "q"))
        self.assertEqual(parse_verdict(raw)["verdict"], "unclear")


class TransportTests(unittest.TestCase):
    @patch("httpx.post")
    def test_local_only(self, post):
        for url in ("https://example.org/v1", "http://localhost@evil.example",
                    "http://127.0.0.1.evil.example", "http://192.168.1.1:8080"):
            with self.assertRaises(ValueError):
                make_http_call_model(url, "local", 1)
        with TemporaryDirectory() as tmp, patch.dict("os.environ", LOCAL_MODEL_URL="http://remote"):
            path = Path(tmp) / "in.json"
            path.write_text(json.dumps(fixture_entries()))
            with self.assertRaises(SystemExit):
                main([str(path), "--output", str(path.parent / "out")])
        post.assert_not_called()

    @patch("httpx.post")
    def test_explicit_refusal_overrides_content(self, post):
        message = {"content": json.dumps(FIXTURE_ANSWERS[14780]), "refusal": "declined"}
        post.return_value.json.return_value = {"choices": [{"message": message}]}
        call = make_http_call_model("http://localhost:8080/v1/", "local", 3)
        self.assertEqual(judge_entry({}, call)["verdict"], "unclear")
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:8080/v1/chat/completions")
        kwargs = post.call_args.kwargs
        self.assertFalse(kwargs["trust_env"])
        self.assertFalse(kwargs["follow_redirects"])
        self.assertEqual(kwargs["json"]["temperature"], 0)
        self.assertEqual(kwargs["json"]["seed"], 1264)
        message.pop("refusal")
        self.assertEqual(judge_entry({}, call)["verdict"], "solvable")


class FixturePipelineTests(unittest.TestCase):
    def test_five_owner_labelled_fixtures(self):
        records = judge_entries(fixture_entries(), fake_model(FIXTURE_ANSWERS))
        self.assertEqual(len(records), 5)
        by_number = {r["number"]: r for r in records}
        for repo, number, _, _, _, label, answer in FIXTURES:
            record = by_number[number]
            self.assertEqual(record["repo"], repo)
            self.assertEqual(record["verdict"], "solvable" if label == "holds up" else "not_solvable")
            self.assertEqual(record["quote"], answer["quote"])
        for number in (7953, 3918):  # never a false "solvable" on these two
            self.assertNotEqual(by_number[number]["verdict"], "solvable")

    def test_model_crash_does_not_skip_later_issues(self):
        answers = dict(FIXTURE_ANSWERS)
        answers[3918] = RuntimeError("model died")
        records = judge_entries(fixture_entries(), fake_model(answers))
        self.assertEqual(records[1]["verdict"], "unclear")
        self.assertEqual(records[2]["verdict"], "solvable")

    def test_interruption_failed_publication_and_retry(self):
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input", Path(tmp) / "results"
            source.write_text(json.dumps(fixture_entries()))
            args = [str(source), "--output", str(output), "--write-discovery", str(source)]
            model = fake_model(FIXTURE_ANSWERS)
            with self.assertRaises(KeyboardInterrupt):
                main(args, call_model=unittest.mock.Mock(side_effect=[model("#7953 "), KeyboardInterrupt]))
            self.assertFalse(output.exists())
            replace = Path.replace

            def disk_failure(path, destination):
                if destination == source:
                    raise OSError("disk full")
                return replace(path, destination)

            with patch.object(Path, "replace", disk_failure), self.assertRaises(OSError):
                main(args, call_model=model)
            self.assertEqual(json.loads(source.read_text()), fixture_entries())
            self.assertEqual(len(output.read_text().splitlines()), 5)
            for _ in range(2):
                main(args, call_model=model)
            self.assertEqual(len(output.read_text().splitlines()), 5)
            self.assertEqual(source.read_text().count("Local judge:"), 5)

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
