"""Test selection for a targeted verification run (#989).

Given the paths an experiment changed and its checkout, compute the small
test subset a local VM verification run executes instead of the full suite:
the changed test files, the test files that statically import a changed
Python module, and a fixed smoke set.

The subset is always a subset of the full local suite, which is
``unittest discover -s tests``: only top-level ``tests/test*.py`` files are
ever selected (``live_tests/`` and the non-package subdirectories of
``tests/`` are not part of that suite, so they are never selected either).

Whenever the subset cannot be trusted, ``select_tests`` returns a
``fallback_reason`` instead and the caller must run the full suite:

* ``shared_infrastructure`` - a changed file steers every test run (see
  ``SHARED_INFRASTRUCTURE_PREFIXES``), or it is a non-test file inside
  ``tests/`` (helpers, fixtures, fakes) that tests load by other names,
* ``parse_error`` - the changed paths could not be read losslessly: the diff
  is not text, a ``diff --git`` header does not parse (a quoted path, a path
  with spaces), or a supplied path is not a plain repo-relative path,
* ``unmapped_change`` - a changed path is neither a test file nor a Python
  module some test imports (a doc, a prompt, a script run as a subprocess):
  no test in the subset can be said to cover it,
* ``unsafe_tree`` - the test tree cannot be scanned safely: a test file is a
  symlink, a FIFO or another non-regular file, is too large, or does not
  parse,
* ``empty_selection`` - nothing changed, or only deleted tests changed (the
  smoke set alone never counts as a selection).

The scan never follows symlinks and never opens anything but regular files
(``O_NOFOLLOW | O_NONBLOCK`` plus an ``fstat`` check), so an untracked
test-named FIFO can not block the verifier before its watchdog starts.

A parked re-verification (#1061) uses :func:`select_reverification_tests`
instead: when the change is only partly unmapped (docs, prompts, data files,
also ``tests/data.json``) and it changed at least one test file, it runs the
experiment's own changed or added test files, the importers of its changed
modules and the smoke set rather than the full suite. Shared infrastructure,
executable helpers inside ``tests/`` and a change without any test file keep
the full suite.
"""

from __future__ import annotations

import ast
import os
import re
import stat

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable

from modules import timing_check

#: The directory ``unittest discover -s tests`` starts in; the full suite.
TEST_ROOT = "tests"

#: Names ``unittest discover`` loads from ``TEST_ROOT`` with its default
#: ``test*.py`` pattern (it also requires an importable module name).
_DISCOVERABLE_NAME = re.compile(r"^test\w*\.py$", re.IGNORECASE | re.ASCII)

#: Fixed smoke set: always part of a targeted selection when the file exists
#: in the tree. ``tests/test_suite_environment.py`` pins the environment the
#: suite itself needs; the other two are small api/tick smoke tests.
SMOKE_TESTS: tuple[str, ...] = (
    "tests/test_suite_environment.py",
    "tests/test_nexus_liveness_api.py",
    "tests/test_issue_356_tick_timer_setup.py",
)

#: A change to any path starting with one of these prefixes steers every test
#: run, so a targeted subset would not be representative: fall back to the
#: full suite. The ``endswith`` match covers the same files in subdirectories
#: (``tests/conftest.py``, ``live_tests/conftest.py``).
SHARED_INFRASTRUCTURE_PREFIXES: tuple[str, ...] = (
    "conftest.py",
    "sitecustomize.py",
    "modules/verification_env.py",
    "modules/verification_runner.py",
    "modules/test_progress.py",
    "modules/targeted_verification.py",
    "modules/run_store",
    "pytest.ini",
    "pyproject.toml",
    "setup.cfg",
    "requirements",
)

#: A test file larger than this is not parsed in the service process; the
#: selection falls back instead.
MAX_SCAN_BYTES = 2 * 1024 * 1024

# Fallback reasons, stable strings for logs and tests.
FALLBACK_SHARED_INFRASTRUCTURE = "shared_infrastructure"
FALLBACK_PARSE_ERROR = "parse_error"
FALLBACK_UNMAPPED_CHANGE = "unmapped_change"
FALLBACK_UNSAFE_TREE = "unsafe_tree"
FALLBACK_EMPTY_SELECTION = "empty_selection"

#: ``Selection.basis`` values, stable strings for the ``verification_subset``
#: event: a regular import-mapped subset, or a re-verification that runs the
#: experiment's own tests although part of its change is unmapped (#1061).
BASIS_MAPPED = "mapped"
BASIS_REVERIFICATION_OWN_TESTS = "reverification_own_tests"

# Strict ``diff --git`` header: both sides plain, unquoted, without spaces.
_STRICT_HEADER = re.compile(r"^diff --git a/(\S+) b/(\S+)$")
_FILE_LINE = re.compile(r"^(?:---|\+\+\+) (?:[ab]/(\S+)|/dev/null)$")


class UnsafeTree(Exception):
    """The test tree cannot be scanned without risk; run the full suite."""


@dataclass(frozen=True)
class Selection:
    """Outcome of one selection: ``tests`` to run, or a ``fallback_reason``.

    ``fallback_reason`` is ``None`` exactly when ``tests`` is a usable subset;
    otherwise the full suite must run and the reason says why.
    """

    tests: list[str]
    fallback_reason: str | None
    #: How a usable subset was chosen (``BASIS_*``); ``""`` on a fallback.
    basis: str = field(default="", compare=False)

    @property
    def is_fallback(self) -> bool:
        return self.fallback_reason is not None


def is_shared_infrastructure(path: str) -> bool:
    """Whether a repo-relative changed path steers every test run."""
    normalized = str(PurePosixPath(path))
    return any(
        normalized.startswith(prefix) or ("/" + prefix) in ("/" + normalized)
        for prefix in SHARED_INFRASTRUCTURE_PREFIXES
    )


def is_discoverable_test(path: str) -> bool:
    """Whether *path* is a file the full ``discover -s tests`` suite loads."""
    parts = PurePosixPath(path).parts
    return len(parts) == 2 and parts[0] == TEST_ROOT and bool(_DISCOVERABLE_NAME.match(parts[1]))


def parse_changed_paths(diff: str) -> set[str] | None:
    """Changed paths of a unified git diff, or ``None`` when any is unreadable.

    Lossless or nothing: a ``diff --git`` header that does not parse strictly
    (Git quotes unusual paths; a path with a space splits ambiguously) makes
    the whole result ``None``, so a caller can never run a subset that
    silently misses a changed file.
    """
    paths: set[str] = set()
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            match = _STRICT_HEADER.match(line)
            if match is None:
                return None
            paths.update(match.groups())
        elif line.startswith(("--- ", "+++ ")):
            match = _FILE_LINE.match(line)
            if match is None:
                return None
            if match.group(1):
                paths.add(match.group(1))
    return paths or None


def _valid_relative_path(path: object) -> bool:
    if not isinstance(path, str) or not path or "\0" in path:
        return False
    parsed = PurePosixPath(path)
    return not parsed.is_absolute() and ".." not in parsed.parts and str(parsed) == path


def _read_regular_file(path: Path) -> bytes:
    """Read *path* only if it is a regular file, never following a symlink."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise UnsafeTree(f"cannot open {path.name}: {exc}") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise UnsafeTree(f"{path.name} is not a regular file")
        if info.st_size > MAX_SCAN_BYTES:
            raise UnsafeTree(f"{path.name} is larger than {MAX_SCAN_BYTES} bytes")
        chunks: list[bytes] = []
        remaining = MAX_SCAN_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        if len(data) > MAX_SCAN_BYTES:
            raise UnsafeTree(f"{path.name} grew past {MAX_SCAN_BYTES} bytes")
        return data
    finally:
        os.close(fd)


def _imports(source: bytes, name: str, literals: set[str] | None = None) -> set[str]:
    try:
        tree = ast.parse(source, filename=name)
    except (SyntaxError, ValueError) as exc:
        raise UnsafeTree(f"{name} does not parse: {exc}") from exc
    found: set[str] = set()
    for node in ast.walk(tree):
        if literals is not None and isinstance(node, ast.Constant) and isinstance(node.value, str):
            literals.update(node.value.replace("\\", "/").split("/"))
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def scan_test_tree(
    repo: str | os.PathLike[str], *, literal_parts: dict[str, set[str]] | None = None,
) -> dict[str, set[str]]:
    """``{"tests/test_x.py": imported module names}`` for the full suite's files.

    If requested, collect path components from string literals in the same pass.
    Only regular files directly inside ``tests/`` that ``discover`` would load
    are read. A test-named symlink, FIFO, device or directory, an oversized or
    unparsable file, or a symlinked/missing ``tests/`` raises ``UnsafeTree``.
    """
    root = Path(repo)
    test_dir = root / TEST_ROOT
    try:
        info = os.lstat(test_dir)
    except OSError as exc:
        raise UnsafeTree(f"{TEST_ROOT}/ is not readable: {exc}") from exc
    if not stat.S_ISDIR(info.st_mode):
        raise UnsafeTree(f"{TEST_ROOT}/ is not a plain directory")
    found: dict[str, set[str]] = {}
    try:
        entries = sorted(os.scandir(test_dir), key=lambda entry: entry.name)
    except OSError as exc:
        raise UnsafeTree(f"{TEST_ROOT}/ cannot be listed: {exc}") from exc
    for entry in entries:
        if not _DISCOVERABLE_NAME.match(entry.name):
            continue
        if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
            raise UnsafeTree(f"{TEST_ROOT}/{entry.name} is not a regular file")
        data = _read_regular_file(Path(entry.path))
        path = f"{TEST_ROOT}/{entry.name}"
        parts = literal_parts.setdefault(path, set()) if literal_parts is not None else None
        found[path] = _imports(data, entry.name, parts)
    return found


def _importers(changed: str, tree: dict[str, set[str]]) -> set[str]:
    modules = timing_check._module_names(changed)
    return {
        test for test, imports in tree.items()
        if any(name == module or name.startswith(module + ".") for name in imports for module in modules)
    }


def select_tests(
    diff: str | None,
    repo: str | os.PathLike[str],
    *,
    changed_paths: Iterable[str] | None = None,
) -> Selection:
    """Select the targeted test subset for a change in the checkout *repo*.

    The change is read from *changed_paths* when given (lossless, e.g. from
    ``git diff --name-only -z``), otherwise parsed from the unified *diff*.
    Returns the selected tests plus the smoke tests present in the tree - or a
    ``fallback_reason`` telling the caller to run the full suite instead.
    """
    root = Path(repo)
    try:
        if changed_paths is not None:
            changed_list = list(changed_paths)
            if not all(_valid_relative_path(path) for path in changed_list):
                return Selection([], FALLBACK_PARSE_ERROR)
            changed = set(changed_list)
            if not changed:
                return Selection([], FALLBACK_EMPTY_SELECTION)
        else:
            if not isinstance(diff, str):
                return Selection([], FALLBACK_PARSE_ERROR)
            if not diff.strip():
                # Nothing changed: decide before the smoke set is added, or
                # smoke tests alone would pose as a targeted selection.
                return Selection([], FALLBACK_EMPTY_SELECTION)
            parsed = parse_changed_paths(diff)
            if parsed is None or not all(_valid_relative_path(path) for path in parsed):
                return Selection([], FALLBACK_PARSE_ERROR)
            changed = parsed

        if any(is_shared_infrastructure(path) for path in changed):
            return Selection([], FALLBACK_SHARED_INFRASTRUCTURE)
        if any(
            PurePosixPath(path).parts[0] == TEST_ROOT and not is_discoverable_test(path)
            for path in changed
        ):
            return Selection([], FALLBACK_SHARED_INFRASTRUCTURE)

        try:
            tree = scan_test_tree(root)
        except UnsafeTree:
            return Selection([], FALLBACK_UNSAFE_TREE)

        selected: set[str] = set()
        for path in sorted(changed):
            if is_discoverable_test(path):
                if path in tree:
                    selected.add(path)
                elif os.path.lexists(root / path):
                    # Present but not scanned: never guess.
                    return Selection([], FALLBACK_UNSAFE_TREE)
                # Otherwise deleted: the full suite does not run it either.
                continue
            importers = _importers(path, tree)
            if not importers:
                return Selection([], FALLBACK_UNMAPPED_CHANGE)
            selected.update(importers)
        if not selected:
            # The smoke set alone never verifies the change itself.
            return Selection([], FALLBACK_EMPTY_SELECTION)
        selected.update(smoke for smoke in SMOKE_TESTS if smoke in tree)
    except Exception:  # noqa: BLE001 - a failed selection falls back, never crashes verification
        return Selection([], FALLBACK_PARSE_ERROR)
    return Selection(sorted(selected), None, BASIS_MAPPED)


def _changed_set(
    diff: str | None,
    changed_paths: Iterable[str] | None,
) -> tuple[set[str] | None, str | None]:
    """``(changed, None)`` or ``(None, fallback_reason)``, as ``select_tests`` reads it."""
    if changed_paths is not None:
        changed_list = list(changed_paths)
        if not all(_valid_relative_path(path) for path in changed_list):
            return None, FALLBACK_PARSE_ERROR
        if not changed_list:
            return None, FALLBACK_EMPTY_SELECTION
        return set(changed_list), None
    if not isinstance(diff, str):
        return None, FALLBACK_PARSE_ERROR
    if not diff.strip():
        return None, FALLBACK_EMPTY_SELECTION
    parsed = parse_changed_paths(diff)
    if parsed is None or not all(_valid_relative_path(path) for path in parsed):
        return None, FALLBACK_PARSE_ERROR
    return parsed, None


def is_executable_test_helper(path: str) -> bool:
    """A non-discoverable Python file inside ``tests/`` (helper, fake server).

    Tests load such files by other names or run them as subprocesses by path,
    so no import scan can tell which tests a change to one affects.
    """
    parsed = PurePosixPath(path)
    return (
        len(parsed.parts) >= 2
        and parsed.parts[0] == TEST_ROOT
        and parsed.suffix == ".py"
        and not is_discoverable_test(path)
    )


def select_reverification_tests(
    diff: str | None,
    repo: str | os.PathLike[str],
    *,
    changed_paths: Iterable[str] | None = None,
) -> Selection:
    """Select the test subset for a parked re-verification run (#1061).

    A re-verification re-runs a change GitHub CI usually already verified.
    When :func:`select_tests` would fall back only because part of the change
    is unmapped (a doc, a prompt, a data file - also one inside ``tests/``
    such as ``tests/data.json`` or ``tests/README.md``), this runs the
    experiment's own changed or added test files, the tests importing its
    changed modules, likely fixture readers, and the smoke set.

    The full suite stays for everything else: shared infrastructure
    (:func:`is_shared_infrastructure`: conftest, verification_env, run_store
    schema, ...), an executable Python helper inside ``tests/``
    (:func:`is_executable_test_helper`), an unreadable change, an unsafe
    tree, an empty change - and a change without any existing changed test
    file, because the smoke set alone never verifies the change itself (the
    reason is then ``unmapped_change`` as for a plain verification).

    Pure and deterministic: it only reads the checkout, so an interrupted or
    repeated call leaves nothing behind and repeats the same answer. Never
    raises; any error falls back to the full suite.
    """
    try:
        changed, early = _changed_set(diff, changed_paths)
        if changed is None:
            return Selection([], early or FALLBACK_PARSE_ERROR)
        # select_tests sees the same, already materialized paths (an iterator
        # must not be consumed twice).
        selection = select_tests(None, repo, changed_paths=sorted(changed))
        if not selection.is_fallback:
            return selection
        if selection.fallback_reason not in (
            FALLBACK_UNMAPPED_CHANGE, FALLBACK_SHARED_INFRASTRUCTURE,
        ):
            return selection
        # Only real shared infrastructure or an executable test helper keeps
        # the full suite; select_tests also flags plain data/docs in tests/.
        if any(
            is_shared_infrastructure(path) or is_executable_test_helper(path)
            for path in changed
        ):
            return Selection([], FALLBACK_SHARED_INFRASTRUCTURE)
        root = Path(repo)
        try:
            # Match by basename so Path joins and relative paths both work,
            # even for deleted fixtures. Duplicate names can only add tests.
            data_names = {
                Path(path).name for path in changed
                if path.startswith(f"{TEST_ROOT}/") and not is_discoverable_test(path)
            }
            literals: dict[str, set[str]] = {}
            tree = scan_test_tree(root, literal_parts=literals) if data_names else scan_test_tree(root)
        except UnsafeTree:
            return Selection([], FALLBACK_UNSAFE_TREE)
        own: set[str] = set()
        covering: set[str] = set()
        for path in sorted(changed):
            if is_discoverable_test(path):
                if path in tree:
                    own.add(path)
                elif os.path.lexists(root / path):
                    # Present but not scanned: never guess.
                    return Selection([], FALLBACK_UNSAFE_TREE)
                # Otherwise deleted: the full suite does not run it either.
                continue
            covering.update(_importers(path, tree))
        if not own:
            # No (existing) test file changed: the smoke set alone - and the
            # importers of the mapped part - cannot verify an unmapped change.
            return Selection([], FALLBACK_UNMAPPED_CHANGE)
        readers = {test for test, parts in literals.items() if not data_names.isdisjoint(parts)}
        selected = own | covering | readers
        selected.update(smoke for smoke in SMOKE_TESTS if smoke in tree)
    except Exception:  # noqa: BLE001 - a failed selection falls back, never crashes verification
        return Selection([], FALLBACK_PARSE_ERROR)
    return Selection(sorted(selected), None, BASIS_REVERIFICATION_OWN_TESTS)
