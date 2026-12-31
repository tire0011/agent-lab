"""The free coder: free models through Vibe, switching inside one task, and
waiting instead of paid work when all of them are busy (owner 2026-12-31)."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import textwrap

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from modules import coding_provider as cp
from modules.coding_worker import PROD_DB_SNAPSHOT_ENV
from modules.free_worker import FreeWorker, _vibe_config
from modules.model_registry import ModelSpec, load_models
from modules.run_store import init_db

# Appends to one file per start; a model named in BUSY ends with a 429 after
# its edit (BUSY) or before doing anything (DEAD).
FAKE_VIBE = textwrap.dedent('''\
    #!{python}
    import json, os, sys
    args = sys.argv[1:]
    opt = lambda name: args[args.index(name) + 1]
    root = {root!r}
    model = opt("--model")
    home = os.environ["VIBE_HOME"]
    with open(root + "/log.jsonl", "a") as log:
        log.write(json.dumps({{"model": model, "prompt": open(opt("--prompt-file")).read(),
            "config": open(home + "/config.toml").read(), "key_file": open(home + "/key").read(),
            "mode": oct(os.stat(home + "/key").st_mode & 0o777), "home": home,
            "env": sorted(os.environ)}}) + "\\n")
    plan = json.load(open(root + "/plan.json"))
    state = plan.get(model, "ok")
    tokens = 0 if state == "dead" else 10
    if tokens:
        with open(opt("--workdir") + "/edited.txt", "a") as out:
            out.write(model + "\\n")
    export = {{"outcome": "finished", "error": None, "cost_usd": 0.0, "steps": 1,
               "usage": {{"input_tokens": 100, "output_tokens": tokens}}}}
    if state in ("busy", "dead"):
        export.update(outcome="infrastructure_failure", error={{"message": "429 Too Many Requests"}})
    if state == "wrong":
        export.update(outcome="failed", error={{"message": "cannot do this"}})
    if state == "busy":
        plan[model] = "dead"
        json.dump(plan, open(root + "/plan.json", "w"))
    os.makedirs(opt("--output-dir"), exist_ok=True)
    json.dump(export, open(opt("--output-dir") + "/export.json", "w"))
    sys.exit(0 if state == "ok" else 2)
''')


def _spec(name: str) -> ModelSpec:
    return ModelSpec(id=name, base_url="https://free.example/v1", model=f"vendor/{name}:free",
                     api_key_env="FREE_TEST_KEY", cost="free", roles=("coding",))


class FreeWorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "wt").mkdir()
        self.vibe = self.root / "vibe"
        self.vibe.write_text(FAKE_VIBE.format(python=sys.executable, root=str(self.root)), encoding="utf-8")
        self.vibe.chmod(0o755)
        patcher = mock.patch.dict(os.environ, {"FREE_TEST_KEY": "secret-key"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_worker(self, plan, **kwargs):
        (self.root / "plan.json").write_text(json.dumps(plan))
        worker = FreeWorker(vibe_bin=str(self.vibe), models=[_spec("a"), _spec("b")])
        return worker.run("Do it", str(self.root / "wt"), sandbox="workspace-write", **kwargs)

    def starts(self):
        return [json.loads(line) for line in (self.root / "log.jsonl").read_text().splitlines()]

    def test_the_next_model_continues_in_the_same_worktree(self):
        result = self.run_worker({"a": "busy"})
        self.assertTrue(result.success, result.error)
        self.assertEqual([s["model"] for s in self.starts()], ["a", "b"])
        self.assertEqual((self.root / "wt" / "edited.txt").read_text(), "a\nb\n")
        self.assertEqual(self.starts()[0]["prompt"], "Do it")
        self.assertIn("Another model started this task", self.starts()[1]["prompt"])
        self.assertIn("Do it", self.starts()[1]["prompt"])
        self.assertEqual((result.provider, result.task), ("free", "Do it"))
        self.assertEqual(result.usage["output_tokens"], 20)

    def test_all_models_busy_is_a_limit_with_a_cooldown(self):
        result = self.run_worker({"a": "dead", "b": "dead"})
        self.assertFalse(result.success)
        self.assertEqual(len(self.starts()), 2)
        self.assertTrue(cp.is_provider_limit(result.error))
        self.assertTrue(cp.is_provider_overload(result.error))
        now = datetime(2026, 12, 31, 12, tzinfo=timezone.utc)
        self.assertEqual(cp.parse_limit_reset(result.error, now), now + timedelta(minutes=30))

    def test_a_round_with_progress_is_followed_by_another(self):
        self.run_worker({"a": "busy", "b": "dead"})
        self.assertEqual([s["model"] for s in self.starts()], ["a", "b", "a", "b"])

    def test_a_real_failure_does_not_switch(self):
        result = self.run_worker({"a": "wrong"})
        self.assertIn("cannot do this", result.error)
        self.assertEqual(len(self.starts()), 1)

    def test_no_further_start_without_time(self):
        self.run_worker({"a": "busy"}, timeout_seconds=60)
        self.assertEqual(len(self.starts()), 1)

    def test_the_key_stays_in_a_private_home_and_no_production_data_is_given(self):
        snapshot = self.root / "snapshot.db"
        snapshot.write_text("x")
        with mock.patch("modules.vibe_worker.filtered_env",
                        return_value={"PATH": os.environ["PATH"], PROD_DB_SNAPSHOT_ENV: str(snapshot)}):
            self.run_worker({})
        start = self.starts()[0]
        self.assertEqual((start["key_file"], start["mode"]), ("secret-key\n", "0o600"))
        self.assertNotIn("FREE_TEST_KEY", start["env"])
        self.assertNotIn("secret-key", start["config"])
        self.assertNotIn(PROD_DB_SNAPSHOT_ENV, start["env"])
        self.assertFalse(snapshot.exists())
        self.assertFalse(Path(start["home"]).exists())

    def test_no_model_is_a_clean_failure(self):
        result = FreeWorker(vibe_bin=str(self.vibe), models=[]).run("x", str(self.root / "wt"))
        self.assertIn("no free coding model", result.error)

    @unittest.skipIf(sys.version_info < (3, 11), "tomllib")
    def test_the_config_is_valid_toml(self):
        import tomllib

        config = tomllib.loads(_vibe_config(_spec("a"), "/x/key"))
        self.assertEqual(config["models"][0]["name"], "vendor/a:free")
        self.assertEqual(config["providers"][0]["credential_command"], ["cat", "/x/key"])


class SelectionTests(unittest.TestCase):
    PAID = ["codex", "claude", "mistral"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = str(Path(tmp.name) / "agent.db")
        init_db(self.db).close()
        for target, value in (("available_providers", self.PAID), ("allowed_providers", self.PAID),
                              ("free_available", True), ("is_available", True)):
            patcher = mock.patch.object(cp, target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def cool(self, *providers):
        for provider in providers:
            self.assertIsNotNone(cp.note_provider_limit(provider, "usage limit reached", db_path=self.db))

    def test_free_is_not_in_the_rotation_but_can_be_pinned(self):
        self.assertEqual([cp.choose_provider(db_path=self.db) for _ in range(4)],
                         ["codex", "claude", "mistral", "codex"])
        cp.pin_next_provider("free", db_path=self.db)
        self.assertEqual(cp.choose_provider(db_path=self.db), "free")

    def test_free_runs_when_every_other_provider_cools_down(self):
        self.cool(*self.PAID)
        self.assertEqual(cp.choose_provider(db_path=self.db), "free")
        self.assertEqual(cp.other_provider("codex", db_path=self.db), "free")
        self.assertIn("free", cp.usable_providers())

    def test_busy_free_models_wait_and_never_fall_back_to_paid_work(self):
        self.assertIsNone(cp.other_provider("free", db_path=self.db))
        self.cool("free")
        self.assertTrue(cp.cooling_down("free", db_path=self.db))
        self.cool(*self.PAID)
        self.assertIsNone(cp.other_provider("codex", db_path=self.db))

    def test_the_extra_budget_offers_free_starts(self):
        from tests.test_nexus_initiative import InitiativeFixture

        fx = InitiativeFixture()
        with sqlite3.connect(fx.db_path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS service_settings "
                         "(key TEXT PRIMARY KEY, value TEXT, updated_at TEXT)")
            conn.execute("INSERT INTO service_settings VALUES ('nexus.extra_budget.free', '10', ?)",
                         (datetime.now(timezone.utc).isoformat(),))
        self.assertEqual(fx.service()._provider_extra_left(), "free")


class RegistryTests(unittest.TestCase):
    def test_only_free_models_outside_mistrals_own_api_code_here(self):
        with mock.patch.dict(os.environ, {spec.api_key_env: "k" for spec in load_models() if spec.api_key_env}):
            models = cp.free_coding_models()
        self.assertTrue(models)
        self.assertEqual({spec.cost for spec in models}, {"free"})
        for spec in models:
            self.assertNotIn("api.mistral.ai", spec.base_url)
            if "openrouter.ai" in spec.base_url:
                self.assertTrue(spec.model.endswith(":free"), spec.model)


if __name__ == "__main__":
    unittest.main()
