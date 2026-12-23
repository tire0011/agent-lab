"""Owner 2026-12-23: steps in ai-research-graph use every provider in turn,
like the experiments, instead of always Codex; Vibe runs use Mistral 5 Flash."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import nexus_tick
from modules import coding_provider, rotating_worker
from modules.coding_provider import cooling_down, pin_next_provider
from modules.vibe_worker import VibeWorker


class RotatingWorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = str(Path(tmp.name, "agent.db"))
        self.errors, self.ran = {}, []

        def build(provider, **_):
            def run(*args, **kwargs):
                self.ran.append(provider)
                error = self.errors.get(provider)
                return SimpleNamespace(success=not error, error=error, timed_out=False)
            return SimpleNamespace(run=run)

        for target in (
            mock.patch.object(coding_provider, "build_worker", build),
            mock.patch.object(rotating_worker, "build_worker", build),
            mock.patch.object(coding_provider, "is_available", lambda provider: True),
            mock.patch.object(rotating_worker, "GuardedWorker", lambda worker, root: worker),
            mock.patch.dict(os.environ, {"AGENT_CODING_PROVIDER": ""}),
        ):
            target.start()
            self.addCleanup(target.stop)
        self.providers = coding_provider.available_providers()
        self.worker = nexus_tick._eu_repo_runner(self.db, ".")._worker

    def test_the_providers_take_turns(self):
        self.assertGreater(len(self.providers), 1)
        self.assertEqual(self.ran, [])  # nothing is chosen before a step runs
        for _ in self.providers:
            self.worker.run("t", "/w", sandbox="workspace-write")
        self.assertEqual(sorted(self.ran), sorted(self.providers))

    def test_an_extra_start_goes_to_its_provider(self):
        pin_next_provider("mistral", db_path=self.db)
        self.worker.run("t", "/w")
        self.assertEqual((self.ran, self.worker.provider), (["mistral"], "mistral"))

    def test_a_usage_limit_cools_down_and_another_provider_takes_over(self):
        first = self.providers[0]
        self.errors[first] = "usage limit reached"
        self.assertTrue(self.worker.run("t", "/w").success)
        self.assertEqual(self.ran[0], first)
        self.assertEqual(len(self.ran), 2)
        self.assertTrue(cooling_down(first, db_path=self.db))

    def test_a_plain_failure_is_not_retried(self):
        self.errors = dict.fromkeys(self.providers, "could not solve it")
        self.assertFalse(self.worker.run("t", "/w").success)
        self.assertEqual(len(self.ran), 1)


class VibeModelTests(unittest.TestCase):
    def test_flash_is_the_default_and_can_be_overridden(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("AGENT_VIBE_MODEL", None)
            worker = VibeWorker(vibe_bin="vibe")
            cmd = worker._build_command("p", "o", "/w", "workspace-write", 60)
            self.assertEqual(cmd[cmd.index("--model") + 1], "mistral-5-0-flash")
            os.environ["AGENT_VIBE_MODEL"] = "mistral-large-4-0"
            self.assertEqual(VibeWorker(vibe_bin="vibe").model, "mistral-large-4-0")


if __name__ == "__main__":
    unittest.main()
