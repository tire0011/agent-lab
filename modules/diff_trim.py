"""Trim proposed edits while preserving protected files."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
from collections import namedtuple
from pathlib import Path

from modules.local_edit_format import _safe_path, parse_edit_blocks
from modules.review_size_stats import parse_numstat_files

PROTECTED_ROOT_FILES = ("conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg")

TrimResult = namedtuple("TrimResult", "applied numstat reason")


def protected_fingerprint(worktree: str) -> str:
    """SHA-256 over the sorted relative paths and bytes of protected files."""
    root = os.path.abspath(worktree)
    rel_paths = [os.path.relpath(os.path.join(folder, name), root)
                 for folder, _dirs, files in os.walk(os.path.join(root, "tests"))
                 for name in files]
    rel_paths.extend(PROTECTED_ROOT_FILES)
    digest = hashlib.sha256()
    for rel in sorted(set(rel_paths)):
        path = os.path.join(root, rel)
        if os.path.isfile(path):
            digest.update(rel.encode() + b"\0" + Path(path).read_bytes() + b"\0")
    return digest.hexdigest()


def trim_prompt(diff: str, threshold: int, numstat: list[tuple[str, int, int]]) -> str:
    """Prompt to trim *diff* to *threshold* lines under the owner rule."""
    return (f"Trim to {threshold} lines. Remove only comments, long docstrings and unrelated reformatting. "
            "Keep tests, test configuration, error handling, validation, logging and checks. "
            "Return only blocks like:\npath/to/file.py\n<<<<<<< SEARCH\nexact text\n=======\n"
            f"replacement\n>>>>>>> REPLACE\n{list(numstat)}\n{diff}")


def apply_trim(worktree: str, blocks, baseline: str = "HEAD", allowed: set[str] | None = None) -> TrimResult:
    """Apply edit *blocks*; on any failure restore every attempted file byte for byte.

    *allowed* (relative paths) refuses outside edits before any write (#1253)."""
    root = Path(worktree).resolve()
    originals, attempted = {}, []
    try:
        if isinstance(blocks, str):
            text = blocks.strip()
            fence = re.fullmatch(r"```\w*[ \t]*\r?\n(.*)\r?\n```[ \t]*", text, re.S)
            # Only a fence wrapping the whole text is an outer wrapper; fences
            # inside SEARCH/REPLACE content are legitimate (e.g. trimming a
            # Markdown file) and stray fence lines fail as residue (#1251).
            body = fence[1] if fence else text
            blocks = parse_edit_blocks(body, strip_fence=False)
        before = protected_fingerprint(str(root))
        edits: dict[Path, str] = {}
        for block in blocks:
            path = _safe_path(root, block.path, block.number)
            if allowed is not None and path.relative_to(root).as_posix() not in allowed:
                raise ValueError(f"edit outside the allowed set: {block.path}")
            if (".git" in path.relative_to(root).parts or path.resolve() != path
                    or not path.is_file() or path.stat().st_nlink != 1):
                raise ValueError(f"unsafe path: {block.path}")
            if path not in originals:
                originals[path] = path.read_bytes()
                edits[path] = originals[path].decode()
            if not block.search or edits[path].count(block.search) != 1:
                raise ValueError(f"SEARCH must match exactly once in {block.path}")
            edits[path] = edits[path].replace(block.search, block.replacement, 1)
        if not edits:
            raise ValueError("no edits")
        for path, content in edits.items():
            attempted.append(path)
            path.write_bytes(content.encode())
        if protected_fingerprint(str(root)) != before:
            raise ValueError("protected files changed")
        stats = subprocess.check_output(
            ["git", "diff", "--no-renames", "--numstat", baseline, "--"],
            cwd=root, timeout=30, text=True)
        return TrimResult(True, tuple(parse_numstat_files(stats)), "applied")
    except BaseException as error:
        failures, interrupt = [], None
        for path in reversed(attempted):
            try:
                path.write_bytes(originals[path])
            except BaseException as exc:
                failures.append(f"rollback failed for {path}: {exc}")
                if interrupt is None and not isinstance(exc, Exception):
                    interrupt = exc
        if isinstance(error, Exception):
            if interrupt is not None:
                # Every file was still attempted, but a BaseException raised by
                # a restore write (e.g. KeyboardInterrupt) must not be
                # swallowed; it propagates with the original error as context.
                if hasattr(interrupt, "add_note"):
                    interrupt.add_note("; ".join([f"while handling: {error}", *failures]))
                raise interrupt
            return TrimResult(False, (), "; ".join([str(error), *failures]))
        if failures and hasattr(error, "add_note"):
            error.add_note("; ".join(failures))
        raise


def _snapshot(root: Path, numstat_files: list[tuple[str, int, int]]) -> dict[str, bytes | None]:
    """Bytes of every listed path (None when absent); unsafe paths raise pre-mutation.

    Keys are normalized posix relatives, so equivalent numstat spellings like
    './a.py' match the normalized paths apply_trim() compares against (#1257)."""
    snapshot: dict[str, bytes | None] = {}
    for rel, _added, _removed in numstat_files:
        path = _safe_path(root, rel, 0)
        if (".git" in path.relative_to(root).parts or path.resolve() != path
                or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1))):
            raise ValueError(f"unsafe snapshot path: {rel}")
        snapshot[path.relative_to(root).as_posix()] = path.read_bytes() if path.is_file() else None
    return snapshot


_TMP_PREFIX = ".nexus-diff-trim-restore-"  # restore temp files this module owns (#1273)


def _replace_bytes(path: Path, data: bytes) -> None:
    """Write *data* to *path* via a temp file + os.replace (#1257).

    A link swapped in after any check is replaced atomically, never followed,
    and a failure before the replace leaves the destination untouched."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{_TMP_PREFIX}{os.getpid()}-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.lexists(tmp):
            os.unlink(tmp)
        raise


def _restore(root: Path, snapshot: dict[str, bytes | None]) -> list[str]:
    """Restore every entry without following symlinks or leaving *root*; return failures.

    All-or-nothing (#1257): every destination's current bytes are staged as a
    backup before it is touched, and when any entry fails the replacements
    already made are rolled back, so a failed restore leaves the tree as it
    found it and a later run can retry. An interrupt (a non-Exception
    BaseException) propagates only after the rollback."""
    failures, backups, done, interrupt = [], {}, [], None
    for rel, data in snapshot.items():
        path = root / rel
        try:
            if path.parent.resolve() != path.parent:
                raise ValueError(f"unsafe parent directory for {rel}")
            for stale in path.parent.glob(_TMP_PREFIX + "*"):
                # Residue of a run killed mid-restore: only this module's own regular
                # files; user files, links and directories with the prefix stay (#1273).
                if stale.is_file() and not stale.is_symlink():
                    stale.unlink()
            if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
                # Replaced meanwhile (symlink/dir/hardlink): remove it, never write through.
                shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except FileNotFoundError:
                backups[path] = None  # absent: nothing to back up
            else:
                info = os.fstat(fd)
                if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    with os.fdopen(fd, "rb") as handle:  # takes ownership of fd
                        backups[path] = handle.read()
                else:
                    os.close(fd)  # a link or special file swapped in: never read it
                    backups[path] = None
            if data is None:
                path.unlink(missing_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                _replace_bytes(path, data)
            done.append(path)
        except BaseException as exc:
            failures.append(f"{rel}: {exc}")
            if interrupt is None and not isinstance(exc, Exception):
                interrupt = exc
            break
    if failures:
        # Roll back the replacements already made so the tree returns to the
        # state this restore found it in (#1257).
        for path in reversed(done):
            try:
                data = backups[path]
                if data is None:
                    path.unlink(missing_ok=True)
                else:
                    _replace_bytes(path, data)
            except BaseException as exc:
                failures.append(f"rollback of {path.relative_to(root)}: {exc}")
                if interrupt is None and not isinstance(exc, Exception):
                    interrupt = exc
    if interrupt is not None:
        if failures and hasattr(interrupt, "add_note"):
            interrupt.add_note("; ".join(failures))
        raise interrupt
    return failures


def _too_slow(exc: BaseException) -> bool:
    """Duck-typed LocalTooSlow-like check, without importing the model client (#1253)."""
    return "tooslow" in f"{type(exc).__name__} {getattr(exc, 'reason', '')} {exc}".lower().replace("_", "")


def near_miss_salvage(worktree: str, numstat_files: list[tuple[str, int, int]], threshold: int,
                      generate, run_tests, measure, attempts: int = 2) -> dict:
    """#1242 part A: trim a near-miss diff via injected callables (#1253).
    'saved' only when tests pass, lines fit, fingerprint unchanged; too-slow generate
    ends 'skipped', anything else restores the snapshot, ending 'restored'."""
    started = time.monotonic()
    root = Path(worktree).resolve()
    snapshot = _snapshot(root, numstat_files)
    fingerprint = protected_fingerprint(str(root))
    before = sum(added + removed for _rel, added, removed in numstat_files)
    after, tests_ok, outcome, used = before, False, "restored", 0
    prompt = trim_prompt("\n".join(f"{rel}\n{data.decode('utf-8', 'replace')}" for rel, data
                                  in snapshot.items() if data is not None), threshold, list(numstat_files))

    def restore(exc: BaseException | None = None) -> None:
        """Restore the snapshot; unresolved failures raise without masking *exc*."""
        failures = _restore(root, snapshot)
        if not failures:
            return
        error = RuntimeError("rollback incomplete: " + "; ".join(failures))
        if exc is None:
            raise error
        raise exc from error  # the original propagates; the rollback failure stays visible

    for used in range(1, max(0, attempts) + 1):
        tests_ok, error = False, None
        try:
            text = generate(prompt)
        except BaseException as exc:
            restore(exc)
            if not isinstance(exc, Exception):
                raise
            outcome = "skipped" if _too_slow(exc) else "restored"
            break
        try:
            applied = apply_trim(str(root), text, allowed=set(snapshot)).applied
            tests_ok = bool(run_tests())
            after = measure()
            ok = applied and tests_ok and after <= threshold and protected_fingerprint(str(root)) == fingerprint
        except Exception as exc:
            ok, error = False, exc
        except BaseException as exc:
            restore(exc)
            raise
        if ok:
            outcome = "saved"
            break
        restore(error)
        after = before  # the restored tree matches the snapshot, so lines_after == before
    return {"before": before, "after": after, "tests_ok": tests_ok, "outcome": outcome,
            "attempts": used, "latency_s": round(time.monotonic() - started, 3)}
