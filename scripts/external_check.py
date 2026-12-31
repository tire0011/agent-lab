"""Run another project's tests on a patch (see .github/workflows/external-check.yml).

Reads ``{"repo", "base", "patch"}``. The changed tests must pass with the patch
and fail without its other files, so they really cover the fix. Python projects
only. Runs on a throwaway GitHub runner, never on the Nexus VM.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11 (the VM runs 3.10); see requirements-test.txt.
    import tomli as tomllib
from pathlib import Path

_TEST_EXTRAS = {"test", "tests", "testing", "dev", "develop"}
# Optional parts a project's tests need; without them they would only be skipped.
_PROJECT_EXTRAS = {"openeurollm/oellm-eval": {"eval-base"}}
# Python 3.<minor>, preferred first. ai-research-graph picks projects by the same list.
_PYTHON_MINORS = (12, 13, 14, 11, 10)
_SPECIFIER_RE = re.compile(r"(===|==|!=|<=|>=|~=|<|>)\s*(\d+(?:\.\d+)*)(\.\*)?")
_TEST_FILE_RE = re.compile(r"(^|/)(test_[^/]*|[^/]*_test)\.py$")


def run(argv: list[str], cwd: Path, check: bool = True) -> int:
    print("+", " ".join(argv)[:300], flush=True)
    # No bytecode: the second run would use the first one's when size and second match.
    env = {**os.environ, "UV_TORCH_BACKEND": "cpu", "PYTHONDONTWRITEBYTECODE": "1"}
    code = subprocess.run(argv, cwd=cwd, env=env).returncode
    if check and code:
        sys.exit(f"RESULT: could not check: {argv[0]} {argv[1]} ended with {code}")
    return code


def changed_files(root: Path) -> list[str]:
    out = subprocess.run(["git", "diff", "--cached", "--name-only", "-z"], cwd=root, check=True,
                         capture_output=True, text=True).stdout
    return [name for name in out.split("\0") if name]


def project_dir(root: Path, test_file: str) -> Path:
    """The nearest folder above the test that can be installed (monorepos)."""
    for folder in (root / test_file).parents:
        if (folder / "pyproject.toml").exists() or (folder / "setup.py").exists():
            return folder
        if folder == root:
            break
    sys.exit("RESULT: could not check: no installable Python project")


def install_arguments(project: Path, repo: str = "") -> list[str]:
    path = project / "pyproject.toml"
    data = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    wanted = _TEST_EXTRAS | _PROJECT_EXTRAS.get(repo.lower(), set())
    extras = sorted(wanted & set((data.get("project") or {}).get("optional-dependencies") or {}))
    groups = sorted(_TEST_EXTRAS & set(data.get("dependency-groups") or {}))
    arguments = ["-e", f".[{','.join(extras)}]" if extras else "."]
    for group in groups:
        arguments += ["--group", group]
    return [*arguments, "pytest"]


def _allows(clause: str, python: tuple[int, ...]) -> bool:
    """Whether *python* satisfies one requires-python clause; an unreadable one allows all."""
    found = _SPECIFIER_RE.fullmatch(clause.strip())
    if not found:
        return True
    op, version = found.group(1), tuple(map(int, found.group(2).split(".")))
    if found.group(3) or op == "~=":
        prefix = version if found.group(3) else version[:-1]
        same = python[:len(prefix)] == prefix
        return not same if op == "!=" else same and (op != "~=" or python >= version)
    size = max(len(python), len(version))
    have, want = (value + (0,) * (size - len(value)) for value in (python, version))
    return {"==": have == want, "===": have == want, "!=": have != want, ">=": have >= want,
            "<=": have <= want, ">": have > want, "<": have < want}[op]


def python_version(project: Path) -> str:
    """The first of our Python versions the project's requires-python allows."""
    path = project / "pyproject.toml"
    data = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    required = str((data.get("project") or {}).get("requires-python") or "")
    for minor in _PYTHON_MINORS:
        # x.y stands for its newest patch release, so ">=3.13.2" allows 3.13.
        if all(_allows(clause, (3, minor)) or _allows(clause, (3, minor, 99)) for clause in required.split(",")):
            return f"3.{minor}"
    sys.exit(f"RESULT: could not check: no Python for requires-python {required!r}")


def main(spec_path: str) -> None:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "project"
        root.mkdir()
        url = spec.get("url") or f"https://github.com/{spec['repo']}.git"
        run(["git", "init", "-q"], root)
        run(["git", "fetch", "-q", "--depth", "1", url, spec["base"]], root)
        run(["git", "checkout", "-q", "FETCH_HEAD"], root)
        patch = Path(tmp) / "change.patch"
        patch.write_text(spec["patch"], encoding="utf-8")
        run(["git", "apply", "--index", str(patch)], root)
        files = changed_files(root)
        tests = [name for name in files if _TEST_FILE_RE.search(name) and (root / name).exists()]
        others = [name for name in files if name not in tests]
        if not tests:
            sys.exit("RESULT: could not check: the patch changes no Python test")
        project = project_dir(root, tests[0])
        venv = Path(tmp) / "venv"
        python = str(venv / "bin" / "python")
        run(["uv", "venv", "-q", "--python", python_version(project), str(venv)], project)
        run(["uv", "pip", "install", "-q", "--python", python, *install_arguments(project, spec["repo"])], project)
        command = [python, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                   *(str(root / name) for name in tests)]
        if run(command, project, check=False):
            sys.exit("RESULT: the tests fail with the change")
        if others:
            run(["git", "apply", "--index", "-R", *(f"--include={name}" for name in others), str(patch)], root)
        # 2: the test file cannot even import what the change adds.
        if run(command, project, check=False) not in (1, 2):
            sys.exit("RESULT: the tests do not fail without the change")
    print("RESULT: the tests pass with the change and fail without it")


if __name__ == "__main__":
    main(sys.argv[1])
