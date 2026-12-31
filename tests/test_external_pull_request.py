"""Stage 2 for other projects' issues (owner 2026-12-26): the project's tests on
a throwaway runner, and the submission to the owner's fork."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from modules.coding_worker import filtered_env
from modules.external_check import ExternalCheck
from modules.external_pull_request import TOKEN_ENV, ExternalPullRequest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "external_check.py"


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@example.org", *args], cwd=cwd,
                          check=True, capture_output=True, text=True).stdout


class PullRequestTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "patches").mkdir()
        self.calls, self.envs, self.posted = [], [], []

    def _prepare(self, repo, ready=True):
        path = self.root / repo.replace("/", "__")
        path.mkdir()
        git(path, "init", "-q")
        (path / "a.py").write_text("x = 1\n")
        git(path, "add", "-A")
        git(path, "commit", "-q", "-m", "base")
        (path / "a.py").write_text("x = 2\n")
        (self.root / "patches/agent-lab-40.patch").write_text(git(path, "diff"))
        (self.root / "patches/agent-lab-40.json").write_text(json.dumps({
            "repo": repo, "issue": 7, "base": git(path, "rev-parse", "HEAD").strip(), "ready": ready,
            "title": "Fix x", "summary": "Sets x."}))
        return path

    def _command(self, argv, **kwargs):
        self.calls.append(argv)
        self.envs.append(kwargs["env"])
        if argv[:2] == ["gh", "api"]:
            if argv[2].endswith("/pulls"):
                self.posted.append(json.loads(kwargs["input"]))
            data = {"id": 1, "login": "owner", "name": None, "default_branch": "main",
                    "full_name": "owner/widget", "html_url": "https://github.com/x/pull/9"}
            return subprocess.CompletedProcess(argv, 0, json.dumps(data), "")
        if "push" in argv:
            return subprocess.CompletedProcess(argv, 0, "", "")
        return subprocess.run(argv, **kwargs)

    def _submit(self, token="sekret", taken=""):
        return ExternalPullRequest(self.root, runner=self._command, sleep=lambda s: None,
                                   token=token).submit(40, lambda repo, number: taken)

    def test_an_allowed_project_gets_the_pull_request_with_the_ai_note(self):
        path = self._prepare("flwrlabs/flower")
        sent, text = self._submit()
        self.assertTrue(sent, text)
        [pull] = self.posted
        self.assertEqual((pull["title"], pull["head"], pull["base"]), ("Fix x", "owner:fix-issue-7", "main"))
        self.assertIn("Fixes #7", pull["body"])
        self.assertIn("AI coding agent wrote", pull["body"])
        self.assertEqual(git(path, "log", "-1", "--format=%ae %s").strip(), "1+owner@users.noreply.github.com Fix x")
        self.assertFalse([c for c in self.calls if any("sekret" in part for part in c)])

    def test_elsewhere_the_owner_opens_it(self):
        self._prepare("mne-tools/mne-python")
        sent, text = self._submit()
        self.assertTrue(sent, text)
        self.assertEqual(self.posted, [])
        self.assertIn("compare/main...owner:fix-issue-7?expand=1", text)

    def test_nothing_is_sent_without_token_checks_or_a_free_issue(self):
        self._prepare("flwrlabs/flower")
        self.assertFalse(self._submit(token="")[0])
        self.assertFalse(self._submit(taken="somebody is assigned")[0])
        (self.root / "flwrlabs__flower").rename(self.root / "old")
        self._prepare("flwrlabs/flower", ready=False)
        self.assertFalse(self._submit()[0])
        self.assertFalse([c for c in self.calls if "push" in c or any("/pulls" in part for part in c)])

    def test_no_coding_agent_sees_the_token(self):
        with patch.dict(os.environ, {TOKEN_ENV: "sekret"}):
            self.assertNotIn(TOKEN_ENV, filtered_env())


class CheckTests(unittest.TestCase):
    def test_the_result_comes_from_the_run_and_the_branch_is_removed(self):
        for conclusion, log, expected in (
            ("success", "RESULT: the tests pass", (True, "the tests pass")),
            ("failure", "RESULT: the tests fail with the change", (False, "the tests fail with the change")),
        ):
            calls = []

            def command(argv, **kwargs):
                calls.append((argv[3], argv[4], kwargs["input"]))
                if "logs" in argv[4]:
                    return subprocess.CompletedProcess(argv, 0, f"2026 {log}\n", "")
                run = {"name": "check", "status": "completed", "conclusion": conclusion, "id": 5}
                data = {"object": {"sha": "m"}, "sha": "s", "check_runs": [run]}
                return subprocess.CompletedProcess(argv, 0, json.dumps(data), "")

            result = ExternalCheck(".", runner=command, sleep=lambda s: None).run(40, "acme/widget", "abc", "P")
            self.assertEqual(result, expected)
            tree = json.loads(next(body for _m, path, body in calls if path.endswith("git/trees")))
            self.assertEqual(json.loads(tree["tree"][0]["content"]), {"repo": "acme/widget", "base": "abc", "patch": "P"})
            self.assertEqual((calls[-1][0], calls[-1][1].split("agent-lab/")[1]), ("DELETE", "git/refs/heads/external/40"))

    def test_an_error_is_not_a_pass(self):
        failing = lambda argv, **kwargs: subprocess.CompletedProcess(argv, 1, "", "down")  # noqa: E731
        self.assertFalse(ExternalCheck(".", runner=failing, sleep=lambda s: None).run(40, "a/b", "c", "P")[0])

    def _load_script(self, **modules):
        """Load scripts/external_check.py with sys.modules patched by *modules*."""
        with patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location("external_check_script", SCRIPT)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        return module

    def test_the_script_falls_back_to_tomli_when_tomllib_is_missing(self):
        read = []
        stand_in = types.ModuleType("tomli")
        stand_in.loads = lambda text: read.append(text) or {
            "project": {"optional-dependencies": {"test": []}}}
        module = self._load_script(tomllib=None, tomli=stand_in)
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            (project / "pyproject.toml").write_text("[project]\nname='w'\n", encoding="utf-8")
            arguments = module.install_arguments(project)
        self.assertEqual(read, ["[project]\nname='w'\n"])
        self.assertEqual(arguments, ["-e", ".[test]", "pytest"])

    def test_the_script_loads_with_tomllib_and_no_tomli(self):
        stand_in = types.ModuleType("tomllib")
        stand_in.loads = lambda text: {}
        module = self._load_script(tomllib=stand_in, tomli=None)
        self.assertIs(module.tomllib, stand_in)

    def test_the_python_version_follows_the_project(self):
        module = self._load_script()
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            self.assertEqual(module.python_version(project), "3.12")  # setup.py only
            for required, expected in (
                (">=3.9", "3.12"), ("", "3.12"), (">=3.12,<3.15", "3.12"), ("==3.12", "3.12"),
                (">=3.13,<3.14", "3.13"), (">=3.13.2", "3.13"), (">=3.14", "3.14"), ("~=3.13.1", "3.13"),
                ("<3.12", "3.11"), (">=3.10,<=3.11", "3.11"), ("==3.10.*", "3.10"), (">=3.10,!=3.12.*", "3.13"),
                ("not a version", "3.12"),
            ):
                (project / "pyproject.toml").write_text(
                    f"[project]\nname='w'\nrequires-python='{required}'\n", encoding="utf-8")
                self.assertEqual(module.python_version(project), expected, required)
            (project / "pyproject.toml").write_text("[project]\nname='w'\nrequires-python='<3.9'\n", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "no Python for requires-python"):
                module.python_version(project)

    def _script(self, patch_change):
        with tempfile.TemporaryDirectory() as tmp:
            root, tools = Path(tmp) / "up", Path(tmp) / "bin"
            root.mkdir()
            tools.mkdir()
            # A stand-in for uv: the "venv" python is this one, installs do nothing.
            (tools / "uv").write_text('#!/bin/sh\nif [ "$1" = venv ]; then for d; do :; done; mkdir -p "$d/bin"; '
                                      f'printf \'#!/bin/sh\\nexec {sys.executable} "$@"\\n\' > "$d/bin/python"; '
                                      'chmod +x "$d/bin/python"; fi\n')
            (tools / "uv").chmod(0o755)
            (root / "pyproject.toml").write_text("[project]\nname='w'\nversion='1'\n")
            (root / "w.py").write_text("def f():\n    return 1\n")
            git(root, "init", "-q")
            git(root, "add", "-A")
            git(root, "commit", "-q", "-m", "base")
            base = git(root, "rev-parse", "HEAD").strip()
            patch_change(root)
            git(root, "add", "-A")
            spec = Path(tmp) / "spec.json"
            spec.write_text(json.dumps({"repo": "x/y", "url": f"file://{root}", "base": base,
                                        "patch": git(root, "diff", "--cached", "--binary")}))
            env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"}
            result = subprocess.run([sys.executable, str(SCRIPT), str(spec)], env=env, capture_output=True,
                                    text=True, timeout=120)
            return result.returncode, (result.stdout + result.stderr).split("RESULT: ")[-1].strip()

    def test_the_new_test_must_need_the_fix(self):
        def fixed(root):
            (root / "w.py").write_text("def f():\n    return 2\n")
            (root / "test_w.py").write_text("import w\n\ndef test_f():\n    assert w.f() == 2\n")

        def pointless(root):
            (root / "w.py").write_text("def f():\n    return 2\n")
            (root / "test_w.py").write_text("def test_f():\n    assert True\n")

        def wrong(root):
            (root / "test_w.py").write_text("import w\n\ndef test_f():\n    assert w.f() == 3\n")

        def untested(root):
            (root / "w.py").write_text("def f():\n    return 2\n")

        self.assertEqual(self._script(fixed), (0, "the tests pass with the change and fail without it"))
        self.assertEqual(self._script(pointless), (1, "the tests do not fail without the change"))
        self.assertEqual(self._script(wrong), (1, "the tests fail with the change"))
        self.assertEqual(self._script(untested)[0], 1)


if __name__ == "__main__":
    unittest.main()
