"""Issue #859: docs/home-gpu.md cannot drift from modules/home_gpu.

The doc test reads ``docs/home-gpu.md`` and asserts that

- every job kind in ``modules.home_gpu.jobs.ALLOWED_KINDS`` is named in the
  doc, and
- every environment variable read anywhere under ``modules/home_gpu/`` is
  named in the doc,

and that ``README.md`` links the doc.

The env-var scan is AST-based and covers *every* Python file of the package
(``modules/home_gpu/**/*.py``, ``__init__.py`` included), not a hard-coded
module list. It recognizes every literal quote form (``os.environ.get("X")``,
``os.environ.get('X')``, ``os.getenv("X")``, ``os.environ["X"]`` ... - Python
parses both quote styles to the same constant), every read method of the
environment mapping (``get``, ``setdefault`` and ``pop``) and every ``os``
import alias (``import os as o``, ``from os import environ``,
``from os import getenv``), and it resolves constant references
(``os.environ.get(ENV_FLAG)``, ``os.environ.get(jobs.ENV_FLAG)``) through the
imported module's real namespace - never by evaluating source - so a
non-string constant or an unresolvable name is safely skipped.
"""

from __future__ import annotations

import ast
import importlib
import re
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_PATH = REPO_ROOT / "docs" / "home-gpu.md"
README_PATH = REPO_ROOT / "README.md"
HOME_GPU_DIR = REPO_ROOT / "modules" / "home_gpu"

_ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")


def _home_gpu_source_files() -> list[Path]:
    """Every Python source file of the home-GPU package, sorted."""
    return sorted(HOME_GPU_DIR.rglob("*.py"))


def _module_for(path: Path):
    """The imported module object for one package source file."""
    rel = path.relative_to(REPO_ROOT).with_suffix("")
    name = ".".join(rel.parts)
    if name.endswith(".__init__"):
        name = name[: -len(".__init__")]
    return importlib.import_module(name)


def _os_aliases(tree: ast.AST) -> dict[str, str]:
    """Local names mapped to the ``os`` object they refer to.

    ``import os`` / ``import os as o`` bind the (aliased) name to the ``os``
    module itself; ``from os import environ`` / ``from os import getenv``
    bind the bare name - optionally aliased - to ``os.environ`` /
    ``os.getenv``. ``os`` itself is always mapped, so ``os.environ`` reads are
    found even in a source fragment without its import statement.
    """
    aliases = {"os": "os"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                if name.name == "os":
                    aliases[name.asname or "os"] = "os"
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            for name in node.names:
                if name.name in ("environ", "getenv"):
                    aliases[name.asname or name.name] = f"os.{name.name}"
    return aliases


def _os_ref(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """What *node* refers to: ``"os"``, ``"os.environ"``, ``"os.getenv"`` or ``None``."""
    if isinstance(node, ast.Name):
        if node.id in aliases:
            return aliases[node.id]
        # A bare ``environ`` counts as ``os.environ`` even without a visible
        # import: over-matching only means the name must appear in the doc.
        if node.id == "environ":
            return "os.environ"
        return None
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        base = aliases.get(node.value.id)
        if base == "os" and node.attr in ("environ", "getenv"):
            return f"os.{node.attr}"
    return None


def _resolve_string(node: ast.AST, namespace: dict) -> str | None:
    """Resolve *node* to a string, safely.

    String literals (any quote form) resolve directly. A plain name resolves
    against the imported module's namespace; an attribute chain like
    ``jobs.ENV_FLAG`` resolves the base object in that namespace and then the
    attribute on it. Anything else - calls, joins, non-string values - yields
    ``None``. No source is ever evaluated.
    """
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.Name):
        value = namespace.get(node.id)
        return value if isinstance(value, str) else None
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        base = namespace.get(node.value.id)
        if base is not None and not isinstance(base, str):
            value = getattr(base, node.attr, None)
            return value if isinstance(value, str) else None
    return None


#: Methods of the environment mapping whose first argument is an env var
#: name read (``setdefault`` returns the current value, ``pop`` reads and
#: removes it).
_ENVIRON_READ_METHODS = ("get", "setdefault", "pop")


def _env_reads_in_source(source: str, namespace: dict) -> set[str]:
    """Every env var name read via ``os.environ``/``os.getenv`` in *source*.

    *namespace* is the module's ``vars()``, used to resolve constant
    references. Handles ``os.environ.get(X)``, ``os.environ.setdefault(X, ...)``,
    ``os.environ.pop(X)``, ``os.getenv(X)`` and ``os.environ[X]`` with literal
    or constant *X*, in any quote form - and the same through any ``os``
    import alias (``import os as o``, ``from os import environ``,
    ``from os import getenv``; a bare ``environ`` name counts too).
    """
    found: set[str] = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return found
    aliases = _os_aliases(tree)
    for node in ast.walk(tree):
        arg: ast.AST | None = None
        if isinstance(node, ast.Call) and node.args:
            func = node.func
            if isinstance(func, ast.Attribute):
                owner = _os_ref(func.value, aliases)
                if owner == "os.environ" and func.attr in _ENVIRON_READ_METHODS:
                    arg = node.args[0]
                elif owner == "os" and func.attr == "getenv":
                    arg = node.args[0]
            elif isinstance(func, ast.Name) and _os_ref(func, aliases) == "os.getenv":
                # ``from os import getenv``: a bare ``getenv(X)`` call.
                arg = node.args[0]
        elif isinstance(node, ast.Subscript):
            if _os_ref(node.value, aliases) == "os.environ":
                arg = node.slice
        if arg is None:
            continue
        value = _resolve_string(arg, namespace)
        if value:
            found.add(value)
    return found


def _env_vars_read_by_home_gpu() -> tuple[set[str], list[Path]]:
    """Every env var read under ``modules/home_gpu`` plus the scanned files.

    Scans every ``*.py`` file of the package (AST, all quote forms, all read
    methods and import aliases, constant references resolved through each
    module's namespace) and also collects every ``ENV_*`` string constant of
    each module, so a documented switch can never be missed even if its read
    form changes.
    """
    found: set[str] = set()
    scanned: list[Path] = []
    for path in _home_gpu_source_files():
        module = _module_for(path)
        source = path.read_text(encoding="utf-8")
        namespace = dict(vars(module))
        found.update(_env_reads_in_source(source, namespace))
        for name, value in namespace.items():
            if name.startswith("ENV") and isinstance(value, str):
                found.add(value)
        scanned.append(path)
    return {name for name in found if _ENV_NAME.match(name)}, scanned


def _missing_from_doc(doc: str, names) -> list[str]:
    return [
        name
        for name in sorted(names)
        if not re.search(rf"\b{re.escape(str(name))}\b", doc)
    ]


class HomeGpuDocTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = DOC_PATH.read_text(encoding="utf-8")

    def test_doc_exists_and_is_linked_from_readme(self):
        self.assertTrue(DOC_PATH.is_file(), "docs/home-gpu.md is missing")
        readme = README_PATH.read_text(encoding="utf-8")
        self.assertIn("docs/home-gpu.md", readme, "README.md must link docs/home-gpu.md")

    def test_every_allowed_job_kind_is_named_in_the_doc(self):
        from modules.home_gpu.jobs import ALLOWED_KINDS

        self.assertTrue(ALLOWED_KINDS, "ALLOWED_KINDS must not be empty")
        missing = _missing_from_doc(self.doc, ALLOWED_KINDS)
        self.assertEqual(missing, [], f"job kinds missing from docs/home-gpu.md: {missing}")

    def test_every_home_gpu_env_var_is_named_in_the_doc(self):
        env_vars, _ = _env_vars_read_by_home_gpu()
        # Loud self-check: the scan must really find the package's switches,
        # otherwise a broken scanner would pass against a stripped doc.
        self.assertIn("NEXUS_HOME_GPU", env_vars, "the scan must find the master switch")
        self.assertTrue(
            {"NEXUS_HOME_GPU", "NEXUS_HOME_GPU_VM_HOURS", "NEXUS_HOME_GPU_PC_PROBE_HOURS"}
            <= env_vars,
            f"the scan must find all package switches, got: {sorted(env_vars)}",
        )
        missing = _missing_from_doc(self.doc, env_vars)
        self.assertEqual(missing, [], f"env vars missing from docs/home-gpu.md: {missing}")

    def test_scanner_covers_every_python_file_of_the_package(self):
        _, scanned = _env_vars_read_by_home_gpu()
        expected = _home_gpu_source_files()
        self.assertGreaterEqual(len(expected), 4, "the package must have several source files")
        self.assertEqual(scanned, expected, "every *.py under modules/home_gpu must be scanned")
        self.assertIn(HOME_GPU_DIR / "__init__.py", scanned)

    def test_scanner_recognizes_every_env_read_source_form(self):
        source = (
            "import os\n"
            "import os as o\n"
            "from os import getenv\n"
            "from os import getenv as getenv_alias\n"
            "from os import environ as env\n"
            'v1 = os.environ.get("NEXUS_DOUBLE")\n'
            "v2 = os.environ.get('NEXUS_SINGLE')\n"
            'v3 = os.getenv("NEXUS_GETENV")\n'
            "v4 = os.getenv('NEXUS_GETENV_SINGLE')\n"
            'v5 = os.environ["NEXUS_SUBSCRIPT"]\n'
            "v6 = os.environ['NEXUS_SUBSCRIPT_SINGLE']\n"
            "v7 = os.environ.get(ENV_LOCAL)\n"
            "v8 = os.environ.get(mod.ENV_IMPORTED)\n"
            "v9 = os.environ.get(ENV_NOT_A_STRING)\n"
            "v10 = os.environ.get(ENV_UNDEFINED)\n"
            "v11 = os.environ.get(make_name())\n"
            'v12 = o.environ.get("NEXUS_ALIAS_GET")\n'
            'v13 = o.getenv("NEXUS_ALIAS_GETENV")\n'
            'v14 = o.environ["NEXUS_ALIAS_SUBSCRIPT"]\n'
            'v15 = o.environ.setdefault("NEXUS_ALIAS_SETDEFAULT", "1")\n'
            'v16 = o.environ.pop("NEXUS_ALIAS_POP")\n'
            'v17 = os.environ.setdefault("NEXUS_SETDEFAULT", "1")\n'
            'v18 = os.environ.pop("NEXUS_POP")\n'
            'v19 = getenv("NEXUS_FROM_GETENV")\n'
            'v20 = getenv_alias("NEXUS_FROM_GETENV_ALIAS")\n'
            'v21 = env.get("NEXUS_FROM_ENVIRON_GET")\n'
            'v22 = env["NEXUS_FROM_ENVIRON_SUBSCRIPT"]\n'
            'v23 = env.setdefault("NEXUS_FROM_ENVIRON_SETDEFAULT", "1")\n'
            'v24 = env.pop("NEXUS_FROM_ENVIRON_POP")\n'
            'v25 = config.getenv("NEXUS_NOT_AN_ENV_READ")\n'
            'v26 = other.environ.get("NEXUS_NOT_AN_ENV_READ_EITHER")\n'
        )
        namespace = {
            "ENV_LOCAL": "NEXUS_CONSTANT",
            "ENV_NOT_A_STRING": 42,
            "mod": types.SimpleNamespace(ENV_IMPORTED="NEXUS_ATTR"),
            "make_name": lambda: "NEXUS_CALL",
            "config": types.SimpleNamespace(getenv=lambda x: x),
            "other": types.SimpleNamespace(environ={}),
        }
        found = _env_reads_in_source(source, namespace)
        self.assertEqual(
            found,
            {
                "NEXUS_DOUBLE",
                "NEXUS_SINGLE",
                "NEXUS_GETENV",
                "NEXUS_GETENV_SINGLE",
                "NEXUS_SUBSCRIPT",
                "NEXUS_SUBSCRIPT_SINGLE",
                "NEXUS_CONSTANT",
                "NEXUS_ATTR",
                "NEXUS_ALIAS_GET",
                "NEXUS_ALIAS_GETENV",
                "NEXUS_ALIAS_SUBSCRIPT",
                "NEXUS_ALIAS_SETDEFAULT",
                "NEXUS_ALIAS_POP",
                "NEXUS_SETDEFAULT",
                "NEXUS_POP",
                "NEXUS_FROM_GETENV",
                "NEXUS_FROM_GETENV_ALIAS",
                "NEXUS_FROM_ENVIRON_GET",
                "NEXUS_FROM_ENVIRON_SUBSCRIPT",
                "NEXUS_FROM_ENVIRON_SETDEFAULT",
                "NEXUS_FROM_ENVIRON_POP",
            },
            "every literal quote form, every read method (get/setdefault/pop), every "
            "os import alias and every safely resolvable constant must be found; "
            "non-string, undefined and call results and non-os lookalikes must be skipped",
        )

    def test_scanner_is_stable_across_repeated_runs(self):
        """Running the scan twice (a repeated, half-interrupted collection)
        must give exactly the same result."""
        first_vars, first_files = _env_vars_read_by_home_gpu()
        second_vars, second_files = _env_vars_read_by_home_gpu()
        self.assertEqual(first_vars, second_vars)
        self.assertEqual(first_files, second_files)

    def test_drift_would_actually_be_detected(self):
        """A doc missing a kind or an env var must fail the check - the test
        cannot silently pass on a broken scan or an over-matching regex."""
        from modules.home_gpu.jobs import ALLOWED_KINDS

        env_vars, _ = _env_vars_read_by_home_gpu()
        stripped = "\n".join(
            line
            for line in self.doc.splitlines()
            if "hunk_replay" not in line and "NEXUS_HOME_GPU_VM_HOURS" not in line
        )
        self.assertIn("hunk_replay", _missing_from_doc(stripped, ALLOWED_KINDS))
        self.assertIn("NEXUS_HOME_GPU_VM_HOURS", _missing_from_doc(stripped, env_vars))

    def test_doc_covers_the_reply_contract_and_caps(self):
        for token in (
            "reply_to",
            "in_reply_to",
            "kind",
            "does not repeat",
            "ALLOWED_KINDS",
            "HomeGpuJobError",
            "answer body",
            "MAX_ANSWER_BYTES",
            "256 KiB",
            "MAX_PAYLOAD_BYTES",
            "64 KiB",
            "batch_job",
            "home-gpu",
            "home_gpu_jobs_list",
            "/home-gpu/jobs",
            "vm_seconds_saved",
            "/status",
            "127.0.0.1",
            "ornith-ai/Ornith-1.5-9B-GGUF",
            "Q4_K_M",
            "24576",
        ):
            self.assertIn(token, self.doc, f"docs/home-gpu.md must mention {token!r}")

    def test_doc_documents_interrupted_crash_and_repeated_runs(self):
        """The failure modes of a step that is interrupted, crashes, fails
        halfway or runs twice must be documented, not just implemented."""
        for token in (
            "orphan",
            "atomic",
            "idempotent",
            "seen",
            "expired",
            "fallback",
        ):
            self.assertIn(token, self.doc, f"docs/home-gpu.md must mention {token!r}")


if __name__ == "__main__":
    unittest.main()
