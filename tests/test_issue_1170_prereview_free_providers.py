"""#1170: free-tier pre-review arms (gemini_free / codestral_free) on the replay.

``scripts/local_prereview_replay.py --provider gemini_free|codestral_free``
sends the unchanged ``prereview_replay.prompt()`` text through
``modules/prereview_providers.py`` (the ``config/models.json`` registry,
free-cost entries only). A missing free-tier key exits with a clear
``provider_unavailable`` message and no paid fallback. Each stored row carries
``provider``, ``model``, ``latency_s``, hit/missed findings and a
``false_block`` flag; ``prereview_replay.summarize(rows)`` recaps them per
provider as a Markdown table.

All tests use fake provider clients (a fake ``model_registry`` transport or a
fake ``run_prompt``); no network and no real API key is involved.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sqlite3
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("AGENT_API_KEY", "test-key")

import httpx  # noqa: E402

from modules import model_registry  # noqa: E402
from modules import prereview_providers as providers  # noqa: E402
from modules import prereview_replay as prereview  # noqa: E402
from modules.model_registry import ModelSpec  # noqa: E402
from modules.run_store import init_db  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/local_prereview_replay.py"
SPEC = importlib.util.spec_from_file_location("local_prereview_replay_1170", SCRIPT)
assert SPEC and SPEC.loader
replay_cli = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = replay_cli
SPEC.loader.exec_module(replay_cli)

# A stored review-block reason in the real format (one paid finding).
REASON_BLOCKED = (
    "Review by codex blocked the merge: The retry path bypasses the per-unit "
    "attempt limit. Blocking problems: (1) In pkg/mod.py, _claim_unit applies "
    "MAX_UNIT_ATTEMPTS only when retry_unscored is false, so repeated --resume "
    "runs retry past the cap."
)

# An answer that catches the paid finding (same file + shared identifiers).
HIT_ANSWER = (
    "(1) pkg/mod.py: _claim_unit skips MAX_UNIT_ATTEMPTS when retry_unscored is set."
)

# An answer that claims a blocker on a clean (merged) diff.
CLAIM_ANSWER = "(1) pkg/mod.py: the change breaks the build."

GEMINI_KEY = "NEXUS_TEST_1170_GEMINI_KEY"
CODESTRAL_KEY = "NEXUS_TEST_1170_CODESTRAL_KEY"
PAID_KEY = "NEXUS_TEST_1170_PAID_KEY"

GEMINI_FREE = ModelSpec(
    "gemini-test", "https://gemini.example/v1", "gemini-test", "free",
    api_key_env=GEMINI_KEY,
)
GEMINI_FREE_2 = ModelSpec(
    "gemini-test-2", "https://gemini.example/v1", "gemini-test-2", "free",
    api_key_env=GEMINI_KEY,
)
CODESTRAL_FREE = ModelSpec(
    "codestral", "https://mistral.example/v1", "codestral-latest", "free",
    api_key_env=CODESTRAL_KEY,
)
PAID = ModelSpec(
    "paid-model", "https://paid.example/v1", "paid-model", "paid",
    api_key_env=PAID_KEY,
)
ALL_MODELS = [GEMINI_FREE, GEMINI_FREE_2, CODESTRAL_FREE, PAID]
KEYS = {GEMINI_KEY: "fake-gemini", CODESTRAL_KEY: "fake-codestral", PAID_KEY: "fake-paid"}


def fake_transport(calls: list, status: int = 200, content: str = "NONE"):
    """A fake ``model_registry`` transport: records calls, answers *content*."""
    def send(url, headers, body):
        calls.append({"url": url, "headers": dict(headers), "body": body})
        payload = {"choices": [{"message": {"content": content}}],
                   "usage": {"completion_tokens": 7}}
        return httpx.Response(status, json=payload)
    return send


class ProviderArmTest(unittest.TestCase):
    """The free arms send the exact local prompt through the registry."""

    def test_gemini_free_sends_exactly_the_local_prompt(self):
        diff = "diff --git a/pkg/mod.py b/pkg/mod.py\n+ BLOCKED_B1 = 1\n"
        title = "GitHub Issue #1170: free-tier pre-review arm"
        expected_prompt = prereview.prompt(diff, title)
        # The local arm's payload, built exactly as replay() builds it.
        local_payload = replay_cli._payload(expected_prompt)

        calls: list = []
        with unittest.mock.patch.dict(os.environ, KEYS, clear=True):
            ask = providers.make_run_prompt(
                "gemini_free", models=ALL_MODELS, transport=fake_transport(calls, content=HIT_ANSWER)
            )
            result = ask("review_draft", local_payload)

        self.assertEqual(1, len(calls))
        call = calls[0]
        self.assertEqual("https://gemini.example/v1/chat/completions", call["url"])
        # Exactly the prompt the local arm gets - unchanged, no system prefix.
        self.assertEqual(expected_prompt, call["body"]["messages"][0]["content"])
        self.assertEqual(local_payload["prompt"], call["body"]["messages"][0]["content"])
        self.assertEqual("gemini-test", call["body"]["model"])
        self.assertEqual(local_payload["max_tokens"], call["body"]["max_tokens"])
        # The key goes in the Authorization header, never in the prompt.
        self.assertEqual(f"Bearer {KEYS[GEMINI_KEY]}", call["headers"]["Authorization"])

        self.assertEqual(HIT_ANSWER, result.answer)
        self.assertEqual("gemini_free", result.provider)
        self.assertEqual("gemini_free", result.host)
        self.assertEqual("gemini-test", result.model)
        self.assertEqual(7, result.completion_tokens)

    def test_codestral_free_targets_the_codestral_model(self):
        calls: list = []
        with unittest.mock.patch.dict(os.environ, KEYS, clear=True):
            ask = providers.make_run_prompt(
                "codestral_free", models=ALL_MODELS, transport=fake_transport(calls)
            )
            result = ask("review_draft", {"prompt": "p", "max_tokens": 64})
        self.assertEqual(1, len(calls))
        self.assertEqual("https://mistral.example/v1/chat/completions", calls[0]["url"])
        self.assertEqual("codestral-latest", calls[0]["body"]["model"])
        self.assertEqual("codestral", result.model)
        self.assertEqual("codestral_free", result.provider)

    def test_unknown_provider_rejected(self):
        with self.assertRaises(ValueError):
            providers.make_run_prompt("paid_provider", models=ALL_MODELS)

    def test_failed_free_call_never_falls_back_to_paid(self):
        """Every free model of the arm fails: the paid model is never called."""
        calls: list = []
        with unittest.mock.patch.dict(os.environ, KEYS, clear=True):
            ask = providers.make_run_prompt(
                "gemini_free", models=ALL_MODELS,
                transport=fake_transport(calls, status=500),
            )
            with self.assertRaises(RuntimeError) as ctx:
                ask("review_draft", {"prompt": "p"})
        self.assertIn("gemini_free call failed", str(ctx.exception))
        # Both gemini free models were tried; the paid model never was.
        self.assertEqual(2, len(calls))
        for call in calls:
            self.assertEqual("https://gemini.example/v1/chat/completions", call["url"])
            self.assertNotEqual("paid-model", call["body"]["model"])

    def test_second_free_model_used_when_first_is_rate_limited(self):
        calls: list = []

        def flaky(url, headers, body):
            calls.append(body["model"])
            status = 429 if body["model"] == "gemini-test" else 200
            payload = {"choices": [{"message": {"content": "NONE"}}]}
            return httpx.Response(status, json=payload)

        with unittest.mock.patch.dict(os.environ, KEYS, clear=True):
            ask = providers.make_run_prompt(
                "gemini_free", models=ALL_MODELS, transport=flaky
            )
            result = ask("review_draft", {"prompt": "p"})
        self.assertEqual(["gemini-test", "gemini-test-2"], calls)
        self.assertEqual("gemini-test-2", result.model)


class MissingKeyTest(unittest.TestCase):
    """A missing free-tier key gives provider_unavailable, no paid fallback."""

    def test_make_run_prompt_raises_before_any_call(self):
        calls: list = []
        # Only the paid key is set: the gemini free tier is unavailable.
        with unittest.mock.patch.dict(os.environ, {PAID_KEY: "fake-paid"}, clear=True):
            with self.assertRaises(providers.ProviderUnavailableError) as ctx:
                providers.make_run_prompt(
                    "gemini_free", models=ALL_MODELS, transport=fake_transport(calls)
                )
        message = str(ctx.exception)
        self.assertIn("provider_unavailable", message)
        self.assertIn("gemini_free", message)
        self.assertIn(GEMINI_KEY, message)
        # The paid client was never called.
        self.assertEqual([], calls)

    def test_main_exits_with_provider_unavailable_and_never_calls_a_client(self):
        with tempfile.TemporaryDirectory(prefix="prereview-1170-") as tmp:
            db = str(Path(tmp) / "run.db")
            _make_db(db, base="base-sha")
            stderr = io.StringIO()
            with unittest.mock.patch.dict(os.environ, {PAID_KEY: "fake-paid"}, clear=True), \
                    unittest.mock.patch.object(
                        model_registry, "load_models", return_value=ALL_MODELS
                    ), \
                    unittest.mock.patch.object(
                        model_registry, "chat"
                    ) as chat_mock, \
                    contextlib.redirect_stderr(stderr):
                code = replay_cli.main([
                    "--provider", "gemini_free", "--db", db, "--repo-root", tmp,
                ])
            self.assertEqual(replay_cli.EXIT_PROVIDER_UNAVAILABLE, code)
            self.assertIn("provider_unavailable", stderr.getvalue())
            self.assertIn("gemini_free", stderr.getvalue())
            # No model client - free or paid - was ever called.
            chat_mock.assert_not_called()

    def test_codestral_missing_key_names_its_key(self):
        with unittest.mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(providers.ProviderUnavailableError) as ctx:
                providers.make_run_prompt("codestral_free", models=ALL_MODELS)
        self.assertIn(CODESTRAL_KEY, str(ctx.exception))


class SummarizeTest(unittest.TestCase):
    """summarize(rows) computes recall, false_block_rate, median latency, n."""

    def test_per_provider_metrics(self):
        rows = [
            # gemini_free: 3 of 4 paid findings caught over two blocked PRs.
            {"provider": "gemini_free", "model": "gemini-test", "latency_s": 10.0,
             "blocked": True, "findings": 3, "hits": 2, "answer": HIT_ANSWER,
             "false_block": False},
            {"provider": "gemini_free", "model": "gemini-test", "latency_s": 20.0,
             "blocked": True, "findings": 1, "hits": 1, "answer": HIT_ANSWER,
             "false_block": False},
            # Two merged PRs; one answer claims a blocker (a false block).
            {"provider": "gemini_free", "model": "gemini-test", "latency_s": 30.0,
             "blocked": False, "answer": CLAIM_ANSWER, "false_block": True},
            {"provider": "gemini_free", "model": "gemini-test", "latency_s": 40.0,
             "blocked": False, "answer": "NONE", "false_block": False},
            # codestral_free: no hits, no false blocks.
            {"provider": "codestral_free", "model": "codestral", "latency_s": 5.0,
             "blocked": True, "findings": 2, "hits": 0, "answer": "NONE",
             "false_block": False},
            {"provider": "codestral_free", "model": "codestral", "latency_s": 15.0,
             "blocked": False, "answer": "NONE", "false_block": False},
        ]
        summary = prereview.summarize(rows)
        self.assertEqual({"gemini_free", "codestral_free"}, set(summary))

        gemini = summary["gemini_free"]
        self.assertAlmostEqual(3 / 4, gemini["recall"])
        self.assertAlmostEqual(1 / 2, gemini["false_block_rate"])
        self.assertAlmostEqual(25.0, gemini["median_latency_s"])  # median of 10/20/30/40
        self.assertEqual(4, gemini["n"])

        codestral = summary["codestral_free"]
        self.assertAlmostEqual(0.0, codestral["recall"])
        self.assertAlmostEqual(0.0, codestral["false_block_rate"])
        self.assertAlmostEqual(10.0, codestral["median_latency_s"])
        self.assertEqual(2, codestral["n"])

    def test_merged_without_followup_with_blocking_claim_is_a_false_block(self):
        """A merged-without-follow-up fixture with a blocking claim counts."""
        rows = [
            {"provider": "gemini_free", "latency_s": 1.0, "blocked": False,
             "answer": CLAIM_ANSWER, "false_block": True},
            {"provider": "gemini_free", "latency_s": 2.0, "blocked": False,
             "answer": "NONE", "false_block": False},
            {"provider": "gemini_free", "latency_s": 3.0, "blocked": False,
             "answer": "NONE", "false_block": False},
        ]
        summary = prereview.summarize(rows)
        self.assertAlmostEqual(1 / 3, summary["gemini_free"]["false_block_rate"])

    def test_false_block_wins_over_false_alarm(self):
        """A followed-up merge: false alarm, but not a false block."""
        rows = [
            {"provider": "gemini_free", "latency_s": 1.0, "blocked": False,
             "answer": CLAIM_ANSWER, "false_alarm": True, "false_block": False,
             "followed_up": True},
        ]
        self.assertAlmostEqual(0.0, prereview.summarize(rows)["gemini_free"]["false_block_rate"])

    def test_followed_up_issues_parses_follow_up_titles(self):
        goals = [
            "GitHub Issue #1176: Review follow-up for #1174\n\nbody",
            "GitHub Issue #1200: decision or outside change from review of #1160",
            "GitHub Issue #1170: Free-tier pre-review arm",
            None,
        ]
        self.assertEqual({"1174", "1160"}, prereview.followed_up_issues(goals))

    def test_blocked_row_claim_is_not_a_false_block(self):
        rows = [
            {"provider": "gemini_free", "latency_s": 1.0, "blocked": True,
             "findings": 1, "hits": 1, "answer": HIT_ANSWER, "false_block": False},
        ]
        summary = prereview.summarize(rows)
        # No merged rows: the false-block rate is undefined, not 0.
        self.assertIsNone(summary["gemini_free"]["false_block_rate"])
        self.assertAlmostEqual(1.0, summary["gemini_free"]["recall"])

    def test_skipped_and_error_rows_are_not_measured(self):
        rows = [
            {"provider": "gemini_free", "skipped": True, "blocked": True},
            {"provider": "gemini_free", "error": "RuntimeError: boom", "blocked": True},
            {"provider": "gemini_free", "latency_s": 4.0, "blocked": False,
             "answer": "NONE", "false_block": False},
        ]
        summary = prereview.summarize(rows)
        self.assertEqual(1, summary["gemini_free"]["n"])
        self.assertAlmostEqual(4.0, summary["gemini_free"]["median_latency_s"])

    def test_rows_without_provider_count_as_local_and_legacy_fields_work(self):
        rows = [
            # Pre-#1170 checkpoint shape: no provider, "seconds", "false_alarm".
            {"experiment_id": "exp-a", "blocked": True, "findings": 2, "hits": 1,
             "seconds": 12.0, "answer": HIT_ANSWER},
            {"experiment_id": "exp-b", "blocked": False, "seconds": 8.0,
             "answer": CLAIM_ANSWER, "false_alarm": True},
        ]
        summary = prereview.summarize(rows)
        self.assertEqual(["local"], list(summary))
        local = summary["local"]
        self.assertAlmostEqual(0.5, local["recall"])
        self.assertAlmostEqual(1.0, local["false_block_rate"])
        self.assertAlmostEqual(10.0, local["median_latency_s"])
        self.assertEqual(2, local["n"])

    def test_empty_rows(self):
        self.assertEqual({}, prereview.summarize([]))
        self.assertEqual({}, prereview.summarize(None))

    def test_markdown_table(self):
        summary = prereview.summarize([
            {"provider": "gemini_free", "latency_s": 10.0, "blocked": True,
             "findings": 4, "hits": 3, "answer": HIT_ANSWER, "false_block": False},
            {"provider": "gemini_free", "latency_s": 20.0, "blocked": False,
             "answer": "NONE", "false_block": False},
            {"provider": "codestral_free", "latency_s": 5.0, "blocked": False,
             "answer": "NONE", "false_block": False},
        ])
        table = prereview.summarize_markdown(summary)
        lines = table.splitlines()
        self.assertEqual(
            "| provider | n | recall | false_block_rate | median_latency_s |", lines[0]
        )
        self.assertTrue(lines[1].startswith("| ---"))
        self.assertEqual(4, len(lines))  # header + separator + 2 providers
        gemini_line = next(line for line in lines if line.startswith("| gemini_free"))
        self.assertIn("| 2 |", gemini_line)
        self.assertIn("0.750", gemini_line)   # recall 3/4
        self.assertIn("0.000", gemini_line)   # false_block_rate 0/1
        self.assertIn("15.0", gemini_line)    # median latency
        codestral_line = next(line for line in lines if line.startswith("| codestral_free"))
        self.assertIn("n/a", codestral_line)  # no blocked rows: recall undefined

    def test_markdown_table_empty(self):
        table = prereview.summarize_markdown({})
        self.assertEqual(2, len(table.splitlines()))


# ---------------------------------------------------------------------------
# Script-level tests: temp git repo + run store, fake model clients only.


def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _write(root, rel, text):
    path = Path(root) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_repo(root):
    """A temp repo: base on main plus one commit per experiment branch."""
    repo = str(Path(root) / "repo")
    os.makedirs(repo)
    _git(repo, "init", "-q", "-b", "main")
    _write(repo, "pkg/mod.py", "BASE = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    for branch, line in (
        ("experiment/b1", "BLOCKED_B1 = 1\n"),
        ("experiment/c1", "CLEAN_C1 = 1\n"),
    ):
        _git(repo, "checkout", "-q", "-b", branch)
        _write(repo, "pkg/mod.py", f"BASE = 1\n{line}")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", branch)
    _git(repo, "checkout", "-q", "main")
    return repo, base


def _insert(conn, exp_id, *, goal, issue, branch, base, status, reason, ended):
    conn.execute(
        """INSERT INTO experiments
               (id, goal, status, created_at, ended_at, source_type, source_id,
                branch_name, base_commit_sha)
           VALUES (?, ?, 'succeeded', ?, ?, 'issue', ?, ?, ?)""",
        (exp_id, goal, ended, ended, str(issue), branch, base),
    )
    conn.execute(
        """INSERT INTO experiment_adoptions
               (id, experiment_id, status, reason, ended_at, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (f"adopt-{exp_id}", exp_id, status, reason, ended, ended, ended),
    )


def _make_db(path, base):
    conn = init_db(str(path))
    _insert(conn, "exp-b1", goal="GitHub Issue #1017: retry attempt cap",
            issue=1017, branch="experiment/b1", base=base,
            status="failed", reason=REASON_BLOCKED, ended="2026-08-10T10:00:00+00:00")
    _insert(conn, "exp-c1", goal="GitHub Issue #900: clean one",
            issue=900, branch="experiment/c1", base=base,
            status="adopted", reason="merged", ended="2026-08-12T10:00:00+00:00")
    conn.commit()
    conn.close()


class ProviderReplayTest(unittest.TestCase):
    """replay() with a free-provider arm: row fields, summary, exact prompt."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="prereview-1170-")
        self.repo, self.base = _make_repo(self.tmp.name)
        self.db = str(Path(self.tmp.name) / "run.db")
        _make_db(self.db, self.base)

    def tearDown(self):
        self.tmp.cleanup()

    def _fake_ask(self, calls, answer_by_issue=None, provider="gemini_free",
                  model="gemini-test"):
        """A fake provider client returning ProviderAnswer-shaped results."""
        answer_by_issue = answer_by_issue or {}

        def ask(kind, payload):
            calls.append((kind, payload))
            prompt = payload["prompt"]
            answer = "NONE"
            for marker, text in answer_by_issue.items():
                if marker in prompt:
                    answer = text
            return providers.ProviderAnswer(
                kind=kind, host=provider, answer=answer, prompt=prompt,
                model=model, provider=provider, completion_tokens=7,
            )
        return ask

    def test_rows_carry_provider_model_latency_findings_and_false_block(self):
        blocked, clean = replay_cli.load_cases(self.db, 5)
        calls: list = []
        out_path = str(Path(self.tmp.name) / "gemini.jsonl")
        report = replay_cli.replay(
            blocked, clean, repo_root=self.repo,
            run_prompt=self._fake_ask(calls, {"#1017": HIT_ANSWER, "#900": CLAIM_ANSWER}),
            out_path=out_path, provider="gemini_free",
        )
        self.assertEqual(2, report["calls"])
        self.assertEqual("gemini_free", report["provider"])

        blocked_entry = next(c for c in report["cases"] if c["experiment_id"] == "exp-b1")
        self.assertEqual("gemini_free", blocked_entry["provider"])
        self.assertEqual("gemini-test", blocked_entry["model"])
        self.assertIsInstance(blocked_entry["latency_s"], float)
        self.assertEqual(blocked_entry["latency_s"], blocked_entry["seconds"])
        self.assertEqual(1, blocked_entry["findings"])
        self.assertEqual(1, blocked_entry["hits"])
        self.assertEqual(1, len(blocked_entry["hit_findings"]))
        self.assertIn("pkg/mod.py", blocked_entry["hit_findings"][0])
        self.assertEqual([], blocked_entry["missed_findings"])
        self.assertFalse(blocked_entry["false_block"])

        # The clean PR merged without a follow-up; the claim is a false block.
        clean_entry = next(c for c in report["cases"] if c["experiment_id"] == "exp-c1")
        self.assertTrue(clean_entry["false_block"])
        self.assertTrue(clean_entry["false_alarm"])

        # The stored JSONL rows carry the same fields.
        stored = [json.loads(line) for line in Path(out_path).read_text().splitlines()]
        self.assertEqual(2, len(stored))
        for row in stored:
            self.assertEqual("gemini_free", row["provider"])
            self.assertEqual("gemini-test", row["model"])
            self.assertIn("latency_s", row)
            self.assertIn("false_block", row)

        # The per-provider summary and its Markdown table are in the report.
        summary = report["summary"]["gemini_free"]
        self.assertAlmostEqual(1.0, summary["recall"])
        self.assertAlmostEqual(1.0, summary["false_block_rate"])
        self.assertEqual(2, summary["n"])
        self.assertIn("| provider | n | recall | false_block_rate | median_latency_s |",
                      report["summary_markdown"])
        self.assertIn("| gemini_free |", report["summary_markdown"])

    def test_merged_pr_with_review_follow_up_is_not_a_false_block(self):
        """A claim on a merge whose review opened a follow-up issue is real."""
        conn = sqlite3.connect(self.db)
        _insert(conn, "exp-f1", goal="GitHub Issue #950: Review follow-up for #900",
                issue=950, branch="", base="", status="adopted", reason="merged",
                ended="2026-08-13T10:00:00+00:00")
        conn.commit()
        conn.close()
        blocked, clean = replay_cli.load_cases(self.db, 5)
        self.assertEqual({"900": True}, {c.issue: c.followed_up for c in clean})
        report = replay_cli.replay(
            blocked, clean, repo_root=self.repo,
            run_prompt=self._fake_ask([], {"#900": CLAIM_ANSWER}),
            provider="gemini_free",
        )
        clean_entry = next(c for c in report["cases"] if c["experiment_id"] == "exp-c1")
        self.assertTrue(clean_entry["followed_up"])
        self.assertTrue(clean_entry["false_alarm"])
        self.assertFalse(clean_entry["false_block"])
        self.assertAlmostEqual(0.0, report["summary"]["gemini_free"]["false_block_rate"])

    def test_provider_arm_gets_exactly_the_prompt_the_local_arm_gets(self):
        blocked, clean = replay_cli.load_cases(self.db, 5)
        local_calls: list = []
        provider_calls: list = []

        def local_ask(kind, payload):
            local_calls.append(payload["prompt"])
            return SimpleNamespace(host="vm", answer="NONE", seconds=1.0,
                                   completion_tokens=7)

        replay_cli.replay(blocked, clean, repo_root=self.repo, run_prompt=local_ask)
        replay_cli.replay(blocked, clean, repo_root=self.repo,
                          run_prompt=self._fake_ask(provider_calls),
                          provider="gemini_free")
        provider_prompts = [payload["prompt"] for _kind, payload in provider_calls]
        self.assertEqual(local_calls, provider_prompts)
        self.assertEqual(2, len(provider_prompts))
        for prompt in provider_prompts:
            self.assertIn("at most 3 blocking problems", prompt)

    def test_resume_is_provider_aware(self):
        """A local-arm checkpoint is not resumed by a gemini_free run."""
        out_path = str(Path(self.tmp.name) / "shared.jsonl")
        blocked, clean = replay_cli.load_cases(self.db, 5)

        local_calls: list = []
        first = replay_cli.replay(
            blocked, clean, repo_root=self.repo,
            run_prompt=self._fake_ask(local_calls, provider="local", model="local-model"),
            out_path=out_path,
        )
        self.assertEqual(2, first["calls"])

        # Same --out, but the gemini_free arm: fresh calls, no resume.
        gemini_calls: list = []
        second = replay_cli.replay(
            blocked, clean, repo_root=self.repo,
            run_prompt=self._fake_ask(gemini_calls), out_path=out_path,
            provider="gemini_free",
        )
        self.assertEqual(2, second["calls"])
        self.assertEqual(0, second["resumed"])
        self.assertEqual(2, len(gemini_calls))

        # A second gemini_free run resumes its own rows only.
        third_calls: list = []
        third = replay_cli.replay(
            blocked, clean, repo_root=self.repo,
            run_prompt=self._fake_ask(third_calls), out_path=out_path,
            provider="gemini_free",
        )
        self.assertEqual(0, third["calls"])
        self.assertEqual(2, third["resumed"])
        self.assertEqual([], third_calls)

    def test_main_end_to_end_with_fake_provider_client(self):
        calls: list = []
        stdout, stderr = io.StringIO(), io.StringIO()
        original = replay_cli.make_provider_ask
        replay_cli.make_provider_ask = lambda provider: self._fake_ask(
            calls, {"#1017": HIT_ANSWER}
        )
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = replay_cli.main([
                    "--provider", "gemini_free", "--limit", "5",
                    "--db", self.db, "--repo-root", self.repo,
                ])
        finally:
            replay_cli.make_provider_ask = original
        self.assertEqual(0, code)
        # stdout stays one JSON document.
        report = json.loads(stdout.getvalue())
        self.assertEqual("gemini_free", report["provider"])
        self.assertEqual(2, len(calls))
        self.assertAlmostEqual(1.0, report["summary"]["gemini_free"]["recall"])
        # The Markdown table is printed (stderr) and embedded (JSON).
        self.assertIn("| gemini_free |", stderr.getvalue())
        self.assertIn("| provider |", stderr.getvalue())
        self.assertEqual(report["summary_markdown"], stderr.getvalue().strip())

    def test_main_local_provider_unchanged(self):
        """--provider local (default) still uses the --via lane."""
        calls: list = []
        original = replay_cli.run_local
        replay_cli.run_local = lambda prompt, system="", max_tokens=0: "NONE"
        stdout = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                code = replay_cli.main([
                    "--limit", "5", "--db", self.db, "--repo-root", self.repo,
                    "--via", "vm",
                ])
        finally:
            replay_cli.run_local = original
        self.assertEqual(0, code)
        report = json.loads(stdout.getvalue())
        self.assertEqual("local", report["provider"])
        self.assertIn("local", report["summary"])


if __name__ == "__main__":
    unittest.main()
