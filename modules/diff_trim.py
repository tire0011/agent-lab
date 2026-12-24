import hashlib
import os
import subprocess
from collections import namedtuple
from pathlib import Path

from modules.local_edit_format import _safe_path, parse_edit_blocks
from modules.review_size_stats import parse_numstat_files

TrimResult = namedtuple("TrimResult", "applied numstat reason")

def is_protected_path(path):
    *dirs, name = Path(path.lower()).parts
    return (any(d.startswith("test") for d in dirs) or name.startswith("test_")
            or "_test." in name or name in {"conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg"})

def protected_fingerprint(worktree):
    def fail(error):
        raise error
    result = {}
    for folder, dirs, files in os.walk(worktree, onerror=fail):
        dirs[:] = [d for d in dirs if d != ".git"]
        for name in files:
            path = Path(folder) / name
            rel = path.relative_to(worktree).as_posix()
            if is_protected_path(rel):
                data = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
                result[rel] = hashlib.sha256(data).hexdigest()
    return result

def trim_prompt(diff, threshold, numstat):
    return (f"Trim to {threshold} lines. Remove only comments, long docstrings and unrelated reformatting. "
            "Keep tests, test configuration, error handling, validation, logging and checks. "
            "Return only blocks like:\npath/to/file.py\n<<<<<<< SEARCH\nexact text\n=======\n"
            f"replacement\n>>>>>>> REPLACE\n{list(numstat)}\n{diff}")

def apply_trim(worktree, blocks, baseline="HEAD"):
    originals, edits, attempted = {}, {}, []
    try:
        root = Path(worktree).resolve()
        before = protected_fingerprint(root)
        for block in parse_edit_blocks(blocks) if isinstance(blocks, str) else blocks:
            path = _safe_path(root, block.path, block.number)
            if (".git" in path.relative_to(root).parts or is_protected_path(block.path)
                    or path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1):
                raise ValueError(f"protected or unsafe path: {block.path}")
            if path not in originals:
                originals[path] = path.read_bytes()
                edits[path] = originals[path].decode()
            if not block.search or edits[path].count(block.search) != 1:
                raise ValueError("SEARCH must match exactly once")
            edits[path] = edits[path].replace(block.search, block.replacement, 1)
        if not edits:
            raise ValueError("no edits")
        for path, content in edits.items():
            attempted.append(path)
            path.write_bytes(content.encode())
        if protected_fingerprint(root) != before:
            raise ValueError("protected files changed")
        stats = subprocess.check_output(["git", "diff", "--no-renames", "--numstat", baseline, "--"],
                                        cwd=root, timeout=30, text=True)
        return TrimResult(True, tuple(parse_numstat_files(stats)), "applied")
    except BaseException as error:
        failed = []
        for path in reversed(attempted):
            try:
                if not path.exists() or path.read_bytes() != originals[path]:
                    path.write_bytes(originals[path])
            except Exception:
                failed.append(str(path))
        if not isinstance(error, Exception):
            raise
        return TrimResult(False, (), str(error) + (f" UNRECOVERED: {failed}" if failed else ""))
