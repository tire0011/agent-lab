"""Targeted VM verification subset (#989).

On the 2-vCPU VM the full suite (5,056 tests) takes 46-79 min while llama-server
runs alongside, and on 2026-12-07 a #699 run hit the 90-min safety cap at 893 of
4,179 tests. No single test is slow (slowest 10 s, mean 0.12 s) - the cost is
the sheer number of unrelated tests. The full run also duplicates CI: Nexus
merges only after the GitHub ``unittest`` check passed on the integrated tree.

So a *local* verification/re-verification run on the VM executes only a targeted
subset, computed from the experiment's own diff:

* test files the change added or modified,
* test files that statically import a changed module (AST scan of ``tests/``),
* a small fixed smoke set (suite environment, api and tick smoke).

The full suite stays the merge gate through GitHub CI (unchanged) and remains
the local fallback whenever the change touches shared infrastructure
(``tests/conftest.py``, ``modules/verification_env.py``, the run-store schema)
or the subset cannot be computed. Every run logs the subset size, the fallback
reason when one happened, and its runtime.
"""

from __future__ import annotations

import ast
import os
import re
import tempfile

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Sequence

#: Fixed smoke set: always part of a targeted subset, when present in the tree.
#: ``tests/test_suite_environment.py`` pins the environment the suite itself
#: needs; the other two are small api/tick smoke tests.
SMOKE_TEST_FILES: tuple[str, ...] = (
    "tests/test_suite_environment.py",
    "tests/test_nexus_liveness_api.py",
    "tests/test_issue_356_tick_timer_setup.py",
)

#: A change to any of these files steers every test run, so a targeted subset
#: would not be representative: fall back to the full suite.
SHARED_INFRASTRUCTURE_FILES: frozenset[str] = frozenset(
    {
        "tests/conftest.py",
        "modules/verification_env.py",
        "modules/run_store/schema.py",
    }
)

# Fallback reasons, stable strings for logs and tests.
FALLBACK_SHARED_INFRASTRUCTURE = "shared_infrastructure"
FALLBACK_EMPTY_SUBSET = "empty_subset"
FALLBACK_SCAN_FAILED = "scan_failed"
FALLBACK_CHANGED_FILES_UNAVAILABLE = "changed_files_unavailable"

#: unittest's exit code when no tests were collected at all. Python >= 3.12
#: exits 5 for a "Ran 0 tests" run; older versions exit 0, so the zero-test
#: total has to be checked as well (see :func:`targeted_run_is_vacuous`).
UNITTEST_NO_TESTS_EXIT_CODE = 5


def targeted_run_is_vacuous(exit_code: int | None, tests_total: int | None) -> bool:
    """Whether a targeted subset run executed no test at all.

    Such a run verifies nothing - a changed test file can legitimately hold
    only pytest-style bare functions, which ``unittest`` does not collect - so
    its exit code must never be read as a pass or a failure. The caller falls
    back to the full suite instead.
    """
    return tests_total == 0 or exit_code == UNITTEST_NO_TESTS_EXIT_CODE

# Test files larger than this are scanned with the regex fallback only; the AST
# is exact but a huge generated file would slow the scan for nothing.
_AST_MAX_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class TargetedSelection:
    """Outcome of one subset computation.

    ``fallback_reason`` is ``None`` exactly when ``test_files`` is a usable
    subset; otherwise the full suite must run and the reason says why.
    """

    test_files: tuple[str, ...]
    fallback_reason: str | None

    @property
    def is_fallback(self) -> bool:
        return self.fallback_reason is not None


def is_shared_infrastructure(path: str) -> bool:
    """Whether *path* steers every test run, not just the changed tests."""
    return str(PurePosixPath(path)) in SHARED_INFRASTRUCTURE_FILES


def is_test_file(path: str) -> bool:
    """Whether *path* is a test module under ``tests/`` (``tests/test_*.py``)."""
    pure = PurePosixPath(path)
    return (
        len(pure.parts) >= 2
        and pure.parts[0] == "tests"
        and pure.name.startswith("test_")
        and pure.suffix == ".py"
    )


def module_name_for_path(path: str) -> str | None:
    """Importable dotted module name of a repo-relative source path.

    ``modules/a/b.py`` -> ``modules.a.b``, ``api.py`` -> ``api``, and an
    ``__init__.py`` names its package. Non-Python paths give ``None``.
    """
    pure = PurePosixPath(path)
    if pure.suffix != ".py":
        return None
    parts = list(pure.with_suffix("").parts)
    if not parts:
        return None
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return None
    return ".".join(parts)


def test_file_module(path: str) -> str:
    """Dotted module name rooted at the repo: ``tests/test_x.py`` -> ``tests.test_x``."""
    pure = PurePosixPath(path)
    return ".".join(pure.with_suffix("").parts)


def test_module_in_tests_dir(path: str) -> str:
    """Module name of a test file relative to ``tests/``.

    ``tests/test_x.py`` -> ``test_x``, ``tests/integration/test_y.py`` ->
    ``integration.test_y``. These are exactly the names ``unittest discover
    -s tests`` loads, so a targeted run reports the same canonical test IDs as
    the full suite (the baseline recheck selects on them with ``-k``); the
    caller puts the worktree's ``tests/`` directory on ``PYTHONPATH``.
    """
    pure = PurePosixPath(path)
    parts = pure.with_suffix("").parts
    if parts and parts[0] == "tests":
        parts = parts[1:]
    return ".".join(parts)


def imported_module_names(source: str) -> set[str]:
    """Dotted names statically imported by one Python source text.

    AST-based; a file that does not parse falls back to a regex word-boundary
    scan so a syntax error in one test file never disables the whole scan.
    """
    names: set[str] = set()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        for match in re.finditer(r"[A-Za-z_][\w.]*", source):
            names.add(match.group(0))
        return names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import: resolved against the test package
                continue
            module = node.module or ""
            if module:
                names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names if module)
    return names


def _imports_module(source: str, module: str) -> bool:
    """Whether *source* statically imports *module* or something inside it."""
    prefix = module + "."
    for name in imported_module_names(source):
        if name == module or name.startswith(prefix):
            return True
    return False


def _test_files_importing(modules: Sequence[str], tests_dir: Path) -> set[str]:
    """Test files under *tests_dir* that statically import any of *modules*."""
    wanted = [m for m in modules if m]
    if not wanted:
        return set()
    found: set[str] = set()
    for test_path in sorted(tests_dir.rglob("*.py")):
        rel = test_path.relative_to(tests_dir.parent).as_posix()
        if not is_test_file(rel):
            continue
        try:
            size = test_path.stat().st_size
            source = test_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if size > _AST_MAX_BYTES:
            # Too big for a useful AST walk: a plain word-boundary search still
            # finds "import <module>" lines, which is all we need.
            if any(
                re.search(r"(?<![\w.])" + re.escape(module) + r"(?![\w])", source)
                for module in wanted
            ):
                found.add(rel)
            continue
        if any(_imports_module(source, module) for module in wanted):
            found.add(rel)
    return found


def select_targeted_test_files(
    changed_files: Iterable[str], repo_root: str | Path
) -> TargetedSelection:
    """Compute the targeted subset for a change touching *changed_files*.

    *changed_files* are repo-relative posix paths (committed or not). The
    result is sorted and deduplicated; ``fallback_reason`` is set whenever the
    full suite must run instead: a shared-infrastructure file changed, the
    scan failed, or nothing selectable remained.
    """
    repo = Path(repo_root)
    tests_dir = repo / "tests"
    try:
        changed = sorted({str(PurePosixPath(f)) for f in changed_files if f})
        shared = [f for f in changed if is_shared_infrastructure(f)]
        if shared:
            shown = ", ".join(shared[:5]) + (" ..." if len(shared) > 5 else "")
            return TargetedSelection((), f"{FALLBACK_SHARED_INFRASTRUCTURE}: {shown}")
        if not tests_dir.is_dir():
            return TargetedSelection((), f"{FALLBACK_SCAN_FAILED}: tests/ directory missing")

        selected = {f for f in changed if is_test_file(f) and (repo / f).is_file()}
        changed_modules = [
            module
            for module in (module_name_for_path(f) for f in changed if not is_test_file(f))
            if module
        ]
        if changed_modules:
            selected.update(_test_files_importing(changed_modules, tests_dir))
        for smoke in SMOKE_TEST_FILES:
            if (repo / smoke).is_file():
                selected.add(smoke)
        if not selected:
            return TargetedSelection((), FALLBACK_EMPTY_SUBSET)
        return TargetedSelection(tuple(sorted(selected)), None)
    except Exception as exc:  # noqa: BLE001 - a failed scan must fall back, never crash verification
        return TargetedSelection((), f"{FALLBACK_SCAN_FAILED}: {type(exc).__name__}: {exc}")


def targeted_test_command(test_files: Iterable[str]) -> list[str]:
    """The monitored local command running exactly *test_files*.

    Same shape as the full-suite ``unittest-discover`` template: ``{python}``
    is formatted by the caller with the configured interpreter, and ``-v``
    keeps the in-band progress signal the watchdog parses. Modules are named
    relative to ``tests/`` so test IDs match a full ``discover -s tests`` run;
    the caller adds the worktree's ``tests/`` directory to ``PYTHONPATH``.
    """
    modules = sorted(test_module_in_tests_dir(f) for f in test_files)
    return ["{python}", "-m", "unittest", "-v", *modules]


def targeted_test_env(base_env: dict[str, str], worktree_path: str | Path) -> dict[str, str]:
    """Copy of *base_env* with the worktree's ``tests/`` importable by bare name.

    ``python -m unittest -v test_x`` runs from the worktree root with the repo
    root as ``sys.path[0]``; this entry lets the bare test-module names resolve
    exactly as ``unittest discover -s tests`` resolves them, while ``tests.``-
    package imports keep working through the root on ``sys.path``.

    ``AGENT_MAILBOX_REPO_PATH`` is also pinned to an isolated temporary
    directory when absent: ``api.py`` requires it at import time, the full
    suite gets it from ``tests/conftest.py`` (pytest) or from an early
    alphabetically-sorted test module (``unittest discover``), but a targeted
    subset may contain neither - and the verification environment strips the
    variable because it names the real mailbox checkout.
    """
    env = dict(base_env)
    tests_dir = str(Path(worktree_path) / "tests")
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (tests_dir, env.get("PYTHONPATH", "")) if p
    )
    if not env.get("AGENT_MAILBOX_REPO_PATH"):
        env["AGENT_MAILBOX_REPO_PATH"] = tempfile.mkdtemp(prefix="nexus-targeted-mailbox-")
    return env
