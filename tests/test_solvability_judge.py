import io
import json
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.solvability_judge import (build_prompt, estimate_tokens, judge_entries,
                                       judge_entry, main, make_http_call_model, parse_verdict,
                                       valid_issue)


def ans(reproducible, expected, scope, verdict, quote):
    return {"reproducible": reproducible, "expected_result_stated": expected,
            "scope": scope, "verdict": verdict, "quote": quote}


# Condensed cases from tire0011/agent-lab#1260, issuecomment-8060481676.
# Provenance verified 2026-12-26 against the live issues (#1286): mne-tools/mne-python#14780
# "BUG: cluster_test mixes channels when subjects have different bad channels",
# deepset-ai/haystack#14458 "Compaction can remove a tool call rejection before the model has
# seen it", qdrant/qdrant#12294 "insert_only and update_filter let a repeated point id
# overwrite in one request". Bodies below are condensed paraphrases, not verbatim quotes.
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

ENTRIES = [dict(repo=f[0], number=f[1], title=f[2], body=f[3], comments=f[4]) for f in FIXTURES]


def fake_model(prompt):
    number = int(prompt.split("Issue: ")[1].split("#")[1].split()[0])
    return json.dumps(FIXTURE_ANSWERS[number])


class JudgeTests(unittest.TestCase):
    def test_prompt_building_and_truncation(self):
        entry = {"repo": "flower", "number": 7, "title": "T", "body": "x" * 40000, "comments": ["c1", "c2"]}
        prompt = build_prompt(entry, body_tokens=100)
        self.assertIn("flower#7 T", prompt)
        self.assertIn("c1\n\nc2", build_prompt(dict(entry, body="short"), 100))
        body = prompt.split("Body:\n", 1)[1].split("\nComments:", 1)[0]
        self.assertIn("...[truncated]", body)
        self.assertLessEqual(estimate_tokens(body), 100)

    def test_valid_answer(self):
        answer = FIXTURE_ANSWERS[14780]
        self.assertEqual(parse_verdict(json.dumps(answer)), answer)
    def test_missing_or_blank_evidence(self):
        missing = dict(FIXTURE_ANSWERS[14780])
        del missing["quote"]
        self.assertEqual(judge_entry({}, lambda _: "{")["verdict"], "unclear")
        for value in ([], missing, *(dict(missing, quote=q) for q in ("", " ", 5))):
            self.assertEqual(judge_entry({}, lambda _: json.dumps(value))["verdict"], "unclear")

    def test_timeout_gives_unclear(self):
        record = judge_entry({}, unittest.mock.Mock(side_effect=TimeoutError))
        self.assertEqual((record["verdict"], record["error"]), ("unclear", "TimeoutError"))
    def test_contradictory_solvable_is_downgraded(self):
        raw = json.dumps(ans("no", False, "large", "solvable", "q"))
        self.assertEqual(parse_verdict(raw)["verdict"], "unclear")

    @patch("httpx.post")
    def test_local_only(self, post):
        for url in ("https://example.org/v1", "http://localhost@evil.example",
                    "http://127.0.0.1.evil.example", "http://192.168.1.1:8080"):
            with self.assertRaises(ValueError):
                make_http_call_model(url, "local", 1)
        with TemporaryDirectory() as tmp, patch.dict("os.environ", LOCAL_MODEL_URL="http://remote"):
            path = Path(tmp) / "in.json"
            path.write_text(json.dumps(ENTRIES))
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

    def test_five_owner_labelled_fixtures(self):
        records = judge_entries(ENTRIES, fake_model)
        self.assertEqual(len(records), 5)
        for record, (repo, number, _, _, _, label, answer) in zip(records, FIXTURES):
            self.assertEqual((record["repo"], record["number"]), (repo, number))
            self.assertEqual(record["verdict"], "solvable" if label == "holds up" else "not_solvable")
            self.assertEqual(record["quote"], answer["quote"])
    def test_model_crash_does_not_skip_later_issues(self):
        model = unittest.mock.Mock(side_effect=[RuntimeError(), fake_model("Issue: #14780 ")])
        records = judge_entries(ENTRIES[1:3], model)
        self.assertEqual([r["verdict"] for r in records], ["unclear", "solvable"])

    def test_interruption_failed_publication_and_retry(self):
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input", Path(tmp) / "results"
            source.write_text(json.dumps(ENTRIES))
            args = [str(source), "--output", str(output), "--write-discovery", str(source)]
            with self.assertRaises(KeyboardInterrupt):
                main(args, call_model=unittest.mock.Mock(side_effect=[fake_model("Issue: #7953 "), KeyboardInterrupt]))
            self.assertFalse(output.exists())
            replace = Path.replace

            def disk_failure(path, destination):
                if destination == source:
                    raise OSError("disk full")
                return replace(path, destination)

            with patch.object(Path, "replace", disk_failure), self.assertRaises(OSError):
                main(args, call_model=fake_model)
            self.assertEqual(json.loads(source.read_text()), ENTRIES)
            self.assertEqual(len(output.read_text().splitlines()), 5)
            for _ in range(2):
                main(args, call_model=fake_model)
            self.assertEqual(len(output.read_text().splitlines()), 5)
            self.assertEqual(source.read_text().count("Local judge:"), 5)

    def run_with_previous(self, previous_text, entries):
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input", Path(tmp) / "results"
            source.write_text(json.dumps(entries))
            output.write_bytes(previous_text if isinstance(previous_text, bytes) else previous_text.encode())
            with patch("sys.stdout", new_callable=io.StringIO) as captured:
                main([str(source), "--output", str(output)], call_model=fake_model)
            records = [json.loads(line) for line in output.read_text().splitlines()]
        return records, captured.getvalue()

    def test_malformed_previous_lines_are_skipped(self):
        good = judge_entry(ENTRIES[0], fake_model)
        previous = "\n".join([json.dumps(good), "{broken json", "", "   "]) + "\n"
        records, printed = self.run_with_previous(previous, ENTRIES[1:])
        by_key = {(r["repo"], r["number"]): r for r in records}
        self.assertEqual(len(by_key), 5)
        self.assertEqual(by_key[("flwrlabs/flower", 7953)], good)
        self.assertIn("skipped 3", printed)

    def test_structurally_invalid_previous_records_are_skipped(self):
        good = judge_entry(ENTRIES[0], fake_model)
        bad_values = [
            ["not", "a", "dict"],
            "just a string",
            None,
            {"repo": "x", "number": "7"},
            {"repo": 7, "number": 7},
            {"repo": "x", "number": True},
            {"repo": "x", "number": False},
            {"repo": "  ", "number": 7},
            {"repo": "no/number"},
            {"number": 7},
        ]
        previous = "\n".join([json.dumps(good), *(json.dumps(v) for v in bad_values)]) + "\n"
        records, printed = self.run_with_previous(previous, ENTRIES[1:])
        by_key = {(r["repo"], r["number"]): r for r in records}
        self.assertEqual(len(by_key), 5)
        self.assertEqual(by_key[("flwrlabs/flower", 7953)], good)
        self.assertIn(f"skipped {len(bad_values)}", printed)

    def test_bad_utf8_between_valid_lines_and_truncated_tail(self):
        first, second = judge_entries(ENTRIES[:2], fake_model)
        previous = (json.dumps(first).encode() + b'\n{"repo":"x\xff","number":1}\n'
                    + json.dumps(second).encode() + b'\n{"repo":"partial\xe2')
        records, printed = self.run_with_previous(previous, ENTRIES[2:])
        self.assertEqual(records[:2], [first, second])
        self.assertEqual(len(records), 5)
        self.assertIn("skipped 2", printed)

    def test_boolean_input_cannot_overwrite_saved_issue(self):
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input", Path(tmp) / "results"
            source.write_text('[{"repo":"x","number":true}]')
            original = b'{"repo":"x","number":1}\n'
            output.write_bytes(original)
            with self.assertRaises(SystemExit), patch("sys.stderr", new_callable=io.StringIO):
                main([str(source), "--output", str(output)], call_model=fake_model)
            self.assertEqual(output.read_bytes(), original)

    def test_failed_jsonl_replace_preserves_original_until_retry(self):
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input", Path(tmp) / "results"
            source.write_text(json.dumps(ENTRIES[1:]))
            original = json.dumps(ENTRIES[0]).encode() + b"\n\xff"
            output.write_bytes(original)
            args = [str(source), "--output", str(output)]
            for failure in (OSError("disk full"), KeyboardInterrupt()):
                with patch.object(Path, "replace", side_effect=failure), self.assertRaises(type(failure)):
                    main(args, call_model=fake_model)
                self.assertEqual(output.read_bytes(), original)
                self.assertEqual(set(Path(tmp).iterdir()), {source, output})
            for _ in range(2):
                main(args, call_model=fake_model)
                records = [json.loads(line) for line in output.read_bytes().splitlines()]
                self.assertEqual([r["number"] for r in records], [e["number"] for e in ENTRIES])

    def test_skipped_lines_are_preserved_raw_in_quarantine(self):
        good = judge_entry(ENTRIES[0], fake_model)
        bad_lines = [b"{broken json\n", b'{"repo":"x\xff","number":1}\n',
                     b'{"repo":"  ","number":7}\n', b'{"repo":"x","number":true}\n']
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input", Path(tmp) / "results"
            source.write_text(json.dumps(ENTRIES[1:]))
            output.write_bytes(json.dumps(good).encode() + b"\n" + b"".join(bad_lines))
            with patch("sys.stdout", new_callable=io.StringIO) as captured:
                main([str(source), "--output", str(output)], call_model=fake_model)
            quarantine = Path(f"{output}.quarantine")
            self.assertEqual(quarantine.read_bytes(), b"".join(bad_lines))
            self.assertEqual(len(output.read_text().splitlines()), 5)
            self.assertIn(f"raw lines preserved in {quarantine}", captured.getvalue())

    def test_quarantine_accumulates_across_runs_and_explicit_path(self):
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input", Path(tmp) / "results"
            quarantine = Path(tmp) / "kept.jsonl"
            source.write_text(json.dumps(ENTRIES[1:]))
            args = [str(source), "--output", str(output), "--quarantine", str(quarantine)]
            output.write_bytes(b"{broken\n")
            with patch("sys.stdout", new_callable=io.StringIO):
                main(args, call_model=fake_model)
            self.assertEqual(quarantine.read_bytes(), b"{broken\n")
            output.write_bytes(b'{"repo":7,"number":1}\n')
            with patch("sys.stdout", new_callable=io.StringIO):
                main(args, call_model=fake_model)
            self.assertEqual(quarantine.read_bytes(), b"{broken\n" + b'{"repo":7,"number":1}\n')

    def test_quarantine_separates_unterminated_first_batch(self):
        # Regression: without a newline separator an unterminated first batch merges with the
        # next run's skipped lines into one unreadable record (review of #1281, issue #1286).
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input", Path(tmp) / "results"
            quarantine = Path(f"{output}.quarantine")
            source.write_text(json.dumps(ENTRIES[1:]))
            args = [str(source), "--output", str(output)]
            output.write_bytes(b"{broken")  # unterminated corrupted tail
            with patch("sys.stdout", new_callable=io.StringIO):
                main(args, call_model=fake_model)
            self.assertEqual(quarantine.read_bytes(), b"{broken")
            output.write_bytes(b'{"repo":7,"number":1}\n')
            with patch("sys.stdout", new_callable=io.StringIO):
                main(args, call_model=fake_model)
            self.assertEqual(quarantine.read_bytes(), b'{broken\n{"repo":7,"number":1}\n')

    def test_quarantine_halfway_crash_retry_does_not_duplicate(self):
        # A crash after the quarantine write but before the output rewrite leaves the corrupted
        # lines in the output, so the retry skips them again; the raw lines must not be
        # appended twice, and a clean re-run must not touch the quarantine at all.
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input", Path(tmp) / "results"
            quarantine = Path(f"{output}.quarantine")
            source.write_text(json.dumps(ENTRIES[1:]))
            args = [str(source), "--output", str(output)]
            replace = Path.replace

            def crash_output_publish(path, destination):
                if destination == output:
                    raise OSError("disk full")
                return replace(path, destination)

            output.write_bytes(b"{first\n")
            with patch.object(Path, "replace", crash_output_publish), self.assertRaises(OSError):
                main(args, call_model=fake_model)
            self.assertEqual(quarantine.read_bytes(), b"{first\n")
            self.assertEqual(output.read_bytes(), b"{first\n")
            output.write_bytes(b"{second")  # unterminated batch on top of existing quarantine
            with patch.object(Path, "replace", crash_output_publish), self.assertRaises(OSError):
                main(args, call_model=fake_model)
            self.assertEqual(quarantine.read_bytes(), b"{first\n{second")
            main(args, call_model=fake_model)  # retry after the halfway crash
            self.assertEqual(quarantine.read_bytes(), b"{first\n{second")
            self.assertEqual(len(output.read_text().splitlines()), 4)
            main(args, call_model=fake_model)  # clean re-run changes nothing
            self.assertEqual(quarantine.read_bytes(), b"{first\n{second")
            self.assertEqual(len(output.read_text().splitlines()), 4)

    def test_quarantine_publish_crash_leaves_no_partial_state(self):
        # An interrupted or failed quarantine write must leave the output untouched (the
        # corrupted lines are still there to retry) and leave no temp files behind.
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input", Path(tmp) / "results"
            quarantine = Path(f"{output}.quarantine")
            source.write_text(json.dumps(ENTRIES[1:]))
            args = [str(source), "--output", str(output)]
            original = b"{broken\n"
            output.write_bytes(original)
            for failure in (OSError("disk full"), KeyboardInterrupt()):
                with patch.object(Path, "replace", side_effect=failure), \
                        self.assertRaises(type(failure)):
                    main(args, call_model=fake_model)
                self.assertEqual(output.read_bytes(), original)
                self.assertFalse(quarantine.exists())
                self.assertEqual(set(Path(tmp).iterdir()), {source, output})
            main(args, call_model=fake_model)  # retry succeeds without duplication
            self.assertEqual(quarantine.read_bytes(), original)
            self.assertEqual(len(output.read_text().splitlines()), 4)

    def test_quarantine_colliding_with_output_is_rejected(self):
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input", Path(tmp) / "results"
            source.write_text(json.dumps(ENTRIES))
            output.write_bytes(b"{broken\n")
            with self.assertRaises(SystemExit), patch("sys.stderr", new_callable=io.StringIO):
                main([str(source), "--output", str(output), "--quarantine", str(output)],
                     call_model=fake_model)
            self.assertEqual(output.read_bytes(), b"{broken\n")

    def test_whitespace_only_repo_input_is_rejected(self):
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input", Path(tmp) / "results"
            source.write_text('[{"repo":"  ","number":7}]')
            original = b'{"repo":"x","number":1}\n'
            output.write_bytes(original)
            with self.assertRaises(SystemExit), patch("sys.stderr", new_callable=io.StringIO):
                main([str(source), "--output", str(output)], call_model=fake_model)
            self.assertEqual(output.read_bytes(), original)
            self.assertFalse(Path(f"{output}.quarantine").exists())

    def test_valid_issue_rejects_whitespace_repo_and_boolean_number(self):
        self.assertTrue(valid_issue({"repo": "a/b", "number": 7}))
        for bad in ({"repo": "  ", "number": 7}, {"repo": "", "number": 7},
                    {"repo": "a/b", "number": True}, {"repo": "a/b", "number": False},
                    {"repo": "a/b", "number": 1.0}, {"repo": 7, "number": 7}):
            self.assertFalse(valid_issue(bad))
