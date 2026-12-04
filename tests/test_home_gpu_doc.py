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
``from os import getenv``). The variable name is taken from the first
positional argument or, failing that, the ``key=`` keyword
(``getenv(key="X")``, ``environ.setdefault(key="X", value="1")``). Aliases
are resolved lexically in the scope of each read (module, function, lambda,
class body, comprehension - Python's own rules, including shadowing,
``global`` and ``nonlocal``), so one alias name reused for different ``os``
objects in separate functions is followed correctly in each. It resolves constant references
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


#: Names that refer to an ``os`` object even without any visible binding in
#: the scanned source (a fragment without its import statement). Over-matching
#: here only means the name must appear in the doc.
_IMPLICIT_OS_NAMES = {"os": "os", "environ": "os.environ"}

#: ``from os import <name>`` names the scanner follows.
_OS_MEMBERS = ("environ", "getenv")


class _Scope:
    """One Python name scope: module, function/lambda, class or comprehension.

    ``bound`` holds every name bound in the scope (import, assignment,
    parameter, def/class name, loop/with/except/match target ...), which by
    Python's rules makes the name local for the *whole* scope.
    ``os_bindings`` maps the subset bound by an ``os`` import to the ``os``
    objects it may refer to - a set, because one scope may bind the same name
    by several imports (``import os as env`` and later
    ``from os import environ as env``); every one of them is followed, so a
    read is never missed (flow-insensitive over-approximation).
    """

    def __init__(self, kind: str, parent: "_Scope | None"):
        self.kind = kind
        self.parent = parent
        self.bound: set[str] = set()
        self.os_bindings: dict[str, set[str]] = {}
        self.declared_global: set[str] = set()
        self.declared_nonlocal: set[str] = set()

    def root(self) -> "_Scope":
        scope = self
        while scope.parent is not None:
            scope = scope.parent
        return scope

    def bind(self, name: str, os_ref: str | None = None) -> None:
        """Bind *name* here - or where ``global``/``nonlocal`` sends it."""
        if name in self.declared_global:
            self.root().bind(name, os_ref)
            return
        if name in self.declared_nonlocal:
            target = self.parent
            while target is not None and target.kind == "class":
                target = target.parent
            if target is not None:
                target.bind(name, os_ref)
            return
        self.bound.add(name)
        if os_ref is not None:
            self.os_bindings.setdefault(name, set()).add(os_ref)

    def lookup(self, name: str) -> set[str]:
        """The ``os`` objects *name* may refer to when read in this scope.

        Follows Python's lexical rules: the innermost scope binding the name
        wins (a non-``os`` binding there shadows outer ``os`` aliases), a
        ``global`` declaration jumps to the module scope, ``nonlocal`` skips
        the current scope, and class bodies are invisible to the scopes nested
        in them.
        """
        scope: _Scope | None = self
        while scope is not None:
            if scope.kind == "class" and scope is not self:
                scope = scope.parent
                continue
            if name in scope.declared_global:
                module = scope.root()
                if name in module.bound:
                    return set(module.os_bindings.get(name, ()))
                break
            if name in scope.declared_nonlocal:
                scope = scope.parent
                continue
            if name in scope.bound:
                return set(scope.os_bindings.get(name, ()))
            scope = scope.parent
        implicit = _IMPLICIT_OS_NAMES.get(name)
        return {implicit} if implicit else set()


_COMPREHENSION_NODES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


class _ScopeBuilder:
    """Walks a module AST once, building its scopes and binding every name.

    Each ``Call``/``Subscript`` node is recorded together with the scope it is
    evaluated in, so it can be resolved after *all* bindings are known (a
    function may read a module-level alias imported further down). Parts of a
    def/lambda/class/comprehension that Python evaluates in the *enclosing*
    scope (decorators, defaults, annotations, bases, the first iterable) are
    visited there.
    """

    def __init__(self) -> None:
        self.reads: list[tuple[ast.AST, _Scope]] = []

    def build(self, tree: ast.AST) -> _Scope:
        module = _Scope("module", None)
        for child in ast.iter_child_nodes(tree):
            self._visit(child, module)
        return module

    def _visit_all(self, nodes, scope: _Scope) -> None:
        for node in nodes:
            if node is not None:
                self._visit(node, scope)

    def _visit_arguments_outside(self, args: ast.arguments, scope: _Scope) -> None:
        self._visit_all(args.defaults, scope)
        self._visit_all(args.kw_defaults, scope)
        for arg in self._all_args(args):
            if arg.annotation is not None:
                self._visit(arg.annotation, scope)

    @staticmethod
    def _all_args(args: ast.arguments) -> list[ast.arg]:
        every = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        every.extend(a for a in (args.vararg, args.kwarg) if a is not None)
        return every

    def _function(self, node, scope: _Scope, body) -> None:
        inner = _Scope("function", scope)
        for arg in self._all_args(node.args):
            inner.bind(arg.arg)
        self._visit_all(body, inner)

    def _visit(self, node: ast.AST, scope: _Scope) -> None:  # noqa: C901 - one AST dispatch
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._visit_all(node.decorator_list, scope)
            self._visit_arguments_outside(node.args, scope)
            if node.returns is not None:
                self._visit(node.returns, scope)
            scope.bind(node.name)
            self._function(node, scope, node.body)
            return
        if isinstance(node, ast.Lambda):
            self._visit_arguments_outside(node.args, scope)
            self._function(node, scope, [node.body])
            return
        if isinstance(node, ast.ClassDef):
            self._visit_all(node.decorator_list, scope)
            self._visit_all(node.bases, scope)
            self._visit_all(node.keywords, scope)
            scope.bind(node.name)
            inner = _Scope("class", scope)
            self._visit_all(node.body, inner)
            return
        if isinstance(node, _COMPREHENSION_NODES):
            generators = node.generators
            self._visit(generators[0].iter, scope)
            inner = _Scope("comprehension", scope)
            for index, generator in enumerate(generators):
                if index:
                    self._visit(generator.iter, inner)
                self._visit(generator.target, inner)
                self._visit_all(generator.ifs, inner)
            if isinstance(node, ast.DictComp):
                self._visit_all((node.key, node.value), inner)
            else:
                self._visit(node.elt, inner)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    scope.bind(alias.asname, "os" if alias.name == "os" else None)
                else:
                    # ``import os.path`` binds ``os`` to the os module too.
                    top = alias.name.split(".")[0]
                    scope.bind(top, "os" if top == "os" else None)
            return
        if isinstance(node, ast.ImportFrom):
            from_os = node.module == "os" and not node.level
            for alias in node.names:
                if alias.name == "*":
                    if from_os:
                        for member in _OS_MEMBERS:
                            scope.bind(member, f"os.{member}")
                    continue
                os_ref = f"os.{alias.name}" if from_os and alias.name in _OS_MEMBERS else None
                scope.bind(alias.asname or alias.name, os_ref)
            return
        if isinstance(node, ast.Global):
            scope.declared_global.update(node.names)
            return
        if isinstance(node, ast.Nonlocal):
            scope.declared_nonlocal.update(node.names)
            return
        if isinstance(node, ast.NamedExpr):
            # A walrus inside a comprehension binds in the enclosing scope.
            target_scope = scope
            while target_scope.kind == "comprehension" and target_scope.parent is not None:
                target_scope = target_scope.parent
            target_scope.bind(node.target.id)
            self._visit(node.value, scope)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            scope.bind(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            scope.bind(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            scope.bind(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            scope.bind(node.rest)
        elif isinstance(node, (ast.Call, ast.Subscript)):
            self.reads.append((node, scope))
        for child in ast.iter_child_nodes(node):
            self._visit(child, scope)


def _os_refs(node: ast.AST, scope: _Scope) -> set[str]:
    """What *node* may refer to in *scope*: any of ``"os"``, ``"os.environ"``, ``"os.getenv"``."""
    if isinstance(node, ast.Name):
        return scope.lookup(node.id)
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.attr in _OS_MEMBERS
        and "os" in scope.lookup(node.value.id)
    ):
        return {f"os.{node.attr}"}
    return set()


def _key_argument(call: ast.Call) -> ast.AST | None:
    """The env var name argument of a read call: first positional or ``key=``.

    ``os.getenv``, ``Mapping.get``, ``MutableMapping.setdefault`` and
    ``MutableMapping.pop`` all name that parameter ``key``, so
    ``getenv(key="X")`` and ``environ.setdefault(key="X", value="1")`` are
    valid reads too.
    """
    if call.args and not isinstance(call.args[0], ast.Starred):
        return call.args[0]
    for keyword in call.keywords:
        if keyword.arg == "key":
            return keyword.value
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
            try:
                value = getattr(base, node.attr, None)
            except Exception:  # a raising property / lazy module attribute
                return None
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
    or constant *X*, in any quote form, passed positionally or as ``key=`` -
    and the same through any ``os`` import alias (``import os as o``,
    ``from os import environ``, ``from os import getenv``; a bare
    ``environ`` name counts too), each alias resolved in the scope of the read.
    Unparseable (e.g. half-written) source yields an empty set, never an error.
    """
    found: set[str] = set()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        # A half-written / truncated file (or one with a NUL byte) is not a
        # crash of the scan; the real import in ``_module_for`` fails loudly.
        return found
    builder = _ScopeBuilder()
    builder.build(tree)
    for node, scope in builder.reads:
        arg: ast.AST | None = None
        if isinstance(node, ast.Call):
            func = node.func
            is_read = False
            if isinstance(func, ast.Attribute):
                owners = _os_refs(func.value, scope)
                is_read = ("os.environ" in owners and func.attr in _ENVIRON_READ_METHODS) or (
                    "os" in owners and func.attr == "getenv"
                )
            elif isinstance(func, ast.Name):
                # ``from os import getenv``: a bare ``getenv(X)`` call.
                is_read = "os.getenv" in _os_refs(func, scope)
            if is_read:
                arg = _key_argument(node)
        elif isinstance(node, ast.Subscript):
            if "os.environ" in _os_refs(node.value, scope):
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

    def test_scanner_reads_the_key_keyword_through_every_alias_and_method(self):
        """Review of 9341ea9e: ``key=`` calls must not escape the check."""
        source = (
            "import os\n"
            "import os as o\n"
            "from os import getenv\n"
            "from os import getenv as ge\n"
            "from os import environ as env\n"
            'a1 = getenv(key="NEXUS_KW_FROM_GETENV")\n'
            'a2 = getenv(default="x", key="NEXUS_KW_FROM_GETENV_DEFAULT_FIRST")\n'
            'a3 = ge(key="NEXUS_KW_GETENV_ALIAS")\n'
            'a4 = os.getenv(key="NEXUS_KW_OS_GETENV")\n'
            'a5 = o.getenv(key="NEXUS_KW_ALIAS_GETENV")\n'
            'a6 = o.environ.setdefault(key="NEXUS_KW_ALIAS_SETDEFAULT", value="1")\n'
            'a7 = o.environ.pop(key="NEXUS_KW_ALIAS_POP")\n'
            'a8 = o.environ.get(key="NEXUS_KW_ALIAS_GET")\n'
            'a9 = os.environ.setdefault(key="NEXUS_KW_SETDEFAULT", value="1")\n'
            'a10 = os.environ.pop(key="NEXUS_KW_POP", default=None)\n'
            'a11 = env.get(key="NEXUS_KW_ENVIRON_GET")\n'
            'a12 = env.setdefault(key="NEXUS_KW_ENVIRON_SETDEFAULT", value="1")\n'
            'a13 = env.pop(key="NEXUS_KW_ENVIRON_POP")\n'
            "a14 = o.environ.get(key=ENV_KW_CONSTANT)\n"
            # Not a key: other keywords, ``**kwargs`` and non-os lookalikes.
            'b1 = getenv(default="NEXUS_NOT_A_KEY")\n'
            "b2 = getenv(**{'key': 'NEXUS_DOUBLE_STAR'})\n"
            'b3 = config.getenv(key="NEXUS_KW_NOT_OS")\n'
        )
        found = _env_reads_in_source(source, {"ENV_KW_CONSTANT": "NEXUS_KW_CONSTANT"})
        self.assertEqual(
            found,
            {
                "NEXUS_KW_FROM_GETENV",
                "NEXUS_KW_FROM_GETENV_DEFAULT_FIRST",
                "NEXUS_KW_GETENV_ALIAS",
                "NEXUS_KW_OS_GETENV",
                "NEXUS_KW_ALIAS_GETENV",
                "NEXUS_KW_ALIAS_SETDEFAULT",
                "NEXUS_KW_ALIAS_POP",
                "NEXUS_KW_ALIAS_GET",
                "NEXUS_KW_SETDEFAULT",
                "NEXUS_KW_POP",
                "NEXUS_KW_ENVIRON_GET",
                "NEXUS_KW_ENVIRON_SETDEFAULT",
                "NEXUS_KW_ENVIRON_POP",
                "NEXUS_KW_CONSTANT",
            },
        )

    def test_keyword_reads_in_the_test_source_are_valid_python_calls(self):
        """The keyword forms the scanner follows really read the environment."""
        import os

        os.environ["NEXUS_DOC_TEST_KW"] = "v"
        try:
            self.assertEqual(os.getenv(key="NEXUS_DOC_TEST_KW"), "v")
            self.assertEqual(os.environ.get(key="NEXUS_DOC_TEST_KW"), "v")
            self.assertEqual(os.environ.setdefault(key="NEXUS_DOC_TEST_KW", value="w"), "v")
            self.assertEqual(os.environ.pop(key="NEXUS_DOC_TEST_KW"), "v")
        finally:
            os.environ.pop("NEXUS_DOC_TEST_KW", None)

    def test_scanner_resolves_aliases_in_the_scope_of_each_read(self):
        """Review of 9341ea9e: one alias reused for different os objects in
        separate functions must not overwrite each other."""
        source = (
            "def via_module():\n"
            "    import os as env\n"
            '    return env.environ.get("NEXUS_SCOPE_MODULE_ALIAS")\n'
            "\n"
            "def via_environ():\n"
            "    from os import environ as env\n"
            '    return env.get("NEXUS_SCOPE_ENVIRON_ALIAS")\n'
            "\n"
            "def via_getenv():\n"
            "    from os import getenv as env\n"
            '    return env(key="NEXUS_SCOPE_GETENV_ALIAS")\n'
            "\n"
            "def again_module():\n"
            "    import os as env\n"
            '    return env.getenv("NEXUS_SCOPE_MODULE_ALIAS_AGAIN")\n'
        )
        self.assertEqual(
            _env_reads_in_source(source, {}),
            {
                "NEXUS_SCOPE_MODULE_ALIAS",
                "NEXUS_SCOPE_ENVIRON_ALIAS",
                "NEXUS_SCOPE_GETENV_ALIAS",
                "NEXUS_SCOPE_MODULE_ALIAS_AGAIN",
            },
        )
        # The same functions in the reverse order must give the same result -
        # a last-binding-wins map would lose a different read each way.
        reordered = "\n".join(reversed(source.split("\n\n")))
        self.assertEqual(_env_reads_in_source(reordered, {}), _env_reads_in_source(source, {}))

    def test_scope_resolution_follows_python_lexical_rules(self):
        source = (
            "from os import environ as env\n"
            "import os as o\n"
            "\n"
            "def inherits_module_alias():\n"
            '    return env.get("NEXUS_SCOPE_INHERITED")\n'
            "\n"
            "def outer():\n"
            "    from os import getenv as env\n"
            "    def inner():\n"
            '        return env("NEXUS_SCOPE_ENCLOSING")\n'
            "    return inner\n"
            "\n"
            "def shadowed(env):\n"
            '    return env.get("NEXUS_SCOPE_SHADOWED_PARAM")\n'
            "\n"
            "def shadowed_by_assignment():\n"
            "    env = {}\n"
            '    return env.get("NEXUS_SCOPE_SHADOWED_ASSIGN")\n'
            "\n"
            "def uses_global():\n"
            "    global env\n"
            '    return env.get("NEXUS_SCOPE_GLOBAL")\n'
            "\n"
            "def both_imports_in_one_scope(flag):\n"
            "    if flag:\n"
            "        import os as e\n"
            "    else:\n"
            "        from os import environ as e\n"
            '    return e.environ.get("NEXUS_SCOPE_BOTH_A") or e.get("NEXUS_SCOPE_BOTH_B")\n'
            "\n"
            "class Settings:\n"
            "    from os import getenv as o\n"
            '    value = o("NEXUS_SCOPE_CLASS_BODY")\n'
            "    def method(self):\n"
            "        # the class body is invisible here: o is the module alias\n"
            '        return o.environ.get("NEXUS_SCOPE_METHOD_SEES_MODULE")\n'
            "\n"
            "lam = lambda env: env.get('NEXUS_SCOPE_LAMBDA_PARAM')\n"
            "comp = [env.get('NEXUS_SCOPE_COMP_TARGET') for env in []]\n"
            "late = lambda: late_alias.get('NEXUS_SCOPE_LATE_IMPORT')\n"
            "from os import environ as late_alias\n"
        )
        self.assertEqual(
            _env_reads_in_source(source, {}),
            {
                "NEXUS_SCOPE_INHERITED",
                "NEXUS_SCOPE_ENCLOSING",
                "NEXUS_SCOPE_GLOBAL",
                "NEXUS_SCOPE_BOTH_A",
                "NEXUS_SCOPE_BOTH_B",
                "NEXUS_SCOPE_CLASS_BODY",
                "NEXUS_SCOPE_METHOD_SEES_MODULE",
                "NEXUS_SCOPE_LATE_IMPORT",
            },
        )

    def test_scanner_survives_broken_or_half_written_sources(self):
        """An interrupted write (truncated file), a NUL byte or a constant
        whose lookup raises must not crash the scan or leave state behind."""
        full = (
            "import os\n"
            "def f():\n"
            '    return os.environ.get("NEXUS_HALF_A")\n'
            'B = os.getenv("NEXUS_HALF_B")\n'
        )
        for cut in range(len(full) + 1):
            with self.subTest(cut=cut):
                found = _env_reads_in_source(full[:cut], {})
                self.assertLessEqual(found, {"NEXUS_HALF_A", "NEXUS_HALF_B"})
        self.assertEqual(_env_reads_in_source(full, {}), {"NEXUS_HALF_A", "NEXUS_HALF_B"})
        self.assertEqual(_env_reads_in_source('x = "\0"\x00', {}), set())

        class Exploding:
            @property
            def ENV_BOOM(self):
                raise RuntimeError("lazy attribute failed")

        namespace = {"mod": Exploding()}
        source = 'import os\nos.environ.get(mod.ENV_BOOM)\nos.getenv("NEXUS_AFTER_BOOM")\n'
        self.assertEqual(_env_reads_in_source(source, namespace), {"NEXUS_AFTER_BOOM"})
        # Running the same scan twice gives the same answer and never mutates
        # the namespace it resolves constants in.
        before = dict(namespace)
        self.assertEqual(_env_reads_in_source(source, namespace), {"NEXUS_AFTER_BOOM"})
        self.assertEqual(namespace, before)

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
