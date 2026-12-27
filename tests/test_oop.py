"""Encapsulation of the mining state: every miner keeps its state in its own instance.

- no module of PAMI uses a ``global`` statement, so that two miners (also in two threads) cannot overwrite each
  other's thresholds or results through module variables;
- no class of PAMI holds a mutable container (dict, list, set, ...) as a class attribute, which every instance would
  share until it assigns its own; such containers are created per instance in ``__init__``;
- every algorithm of the registry has ``getPatterns()``; before ``mine()`` it returns an empty dict that belongs to
  the instance, and two instances constructed on the example database of the algorithm share no container.
"""
import ast
import contextlib
import doctest
import importlib
import io
import os
import threading
import warnings
from pathlib import Path

import pytest

import PAMI
from PAMI.agent._registry import registry

ROOT = Path(PAMI.__file__).resolve().parent
MODULES = sorted(p for p in ROOT.rglob("*.py") if ".ipynb_checkpoints" not in p.parts)
# calls whose result is a mutable container
CONTAINER_CALLS = {"dict", "list", "set", "defaultdict", "OrderedDict", "Counter", "deque", "bytearray"}


def _isContainer(node):
    if isinstance(node, (ast.Dict, ast.List, ast.Set, ast.DictComp, ast.ListComp, ast.SetComp)):
        return True
    if isinstance(node, ast.BinOp):                       # [0] * 5000
        return _isContainer(node.left) or _isContainer(node.right)
    if isinstance(node, ast.Call):
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
        return name in CONTAINER_CALLS or name in ("_Tree", "_UPNode")      # tree objects of the miners
    return False


def _relative(path):
    return path.relative_to(ROOT.parent).as_posix()


def test_no_module_uses_a_global_statement():
    found = []
    for path in MODULES:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        found += [f"{_relative(path)}:{n.lineno} global {', '.join(n.names)}" for n in ast.walk(tree)
                  if isinstance(n, ast.Global)]
    assert not found, "module variables used as mining state:\n" + "\n".join(found)


def test_no_class_holds_a_mutable_container_as_a_class_attribute():
    found = []
    for path in MODULES:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
            for statement in cls.body:
                if isinstance(statement, ast.Assign):
                    targets, value = statement.targets, statement.value
                elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
                    targets, value = [statement.target], statement.value
                else:
                    continue
                if _isContainer(value):
                    names = ", ".join(ast.unparse(t) for t in targets)
                    found.append(f"{_relative(path)}:{statement.lineno} {cls.name}.{names}")
    assert not found, "class-level containers shared by all instances:\n" + "\n".join(found)


# ---------------------------------------------------------------------------------------------- the registry

def _entries():
    return sorted(registry().items())


def _imports(tree, module):
    """alias -> (module, name or None) of the imports of a module, relative imports resolved."""
    out, package = {}, module.rsplit(".", 1)[0]
    for n in tree.body:
        if isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                parts = package.split(".")[:len(package.split(".")) - n.level + 1]
                base = ".".join(parts + ([base] if base else []))
            for a in n.names:
                out.setdefault(a.asname or a.name, []).append((base, a.name))
        elif isinstance(n, ast.Import):
            for a in n.names:
                out.setdefault(a.asname or a.name.split(".")[0], []).append((a.name, None))
    return out


def _source(module):
    path = ROOT.parent / (module.replace(".", "/") + ".py")
    if not path.exists():
        path = ROOT.parent / module.replace(".", "/") / "__init__.py"
    return ast.parse(path.read_text(encoding="utf-8")) if path.exists() else None


def _definesStatically(module, name, method, seen=None):
    """Whether class ``name`` of ``module`` or one of its PAMI base classes defines ``method``, read from the source
    (for the algorithms whose optional dependencies, CUDA or Spark, are not installed here)."""
    seen = seen or set()
    if (module, name) in seen:
        return False
    seen.add((module, name))
    tree = _source(module)
    if tree is None:
        return False
    imports = _imports(tree, module)
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name), None)
    if cls is None:                                       # imported into the module
        for base, imported in imports.get(name, []):
            if imported and _definesStatically(base, imported, method, seen):
                return True
        return any(_definesStatically(base, name, method, seen) for base, imported in imports.get("*", []))
    if any(isinstance(n, ast.FunctionDef) and n.name == method for n in cls.body):
        return True
    for base in cls.bases:
        if isinstance(base, ast.Name):
            if any(isinstance(n, ast.ClassDef) and n.name == base.id for n in tree.body):
                candidates = [(module, base.id)]
            else:
                candidates = [(m, n) for m, n in imports.get(base.id, []) if n] + \
                             [(m, base.id) for m, _ in imports.get("*", [])]
        elif isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name):
            candidates = [((m + "." + n) if n else m, base.attr) for m, n in imports.get(base.value.id, [])]
        else:
            candidates = []
        if any(m.startswith("PAMI") and _definesStatically(m, n, method, seen) for m, n in candidates):
            return True
    return False


def _load(algorithmId):
    module, name = algorithmId.rsplit(".", 1)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return getattr(importlib.import_module(module), name)


def test_every_algorithm_has_getPatterns():
    missing = []
    for algorithmId, entry in _entries():
        if entry["available"]:
            if not callable(getattr(_load(algorithmId), "getPatterns", None)):
                missing.append(algorithmId)
        elif not _definesStatically(*algorithmId.rsplit(".", 1), "getPatterns"):
            missing.append(algorithmId)
    assert not missing, "algorithms without getPatterns(): " + ", ".join(missing)


def _construct(cls, examples, folder):
    """A new instance of ``cls``: the examples of its docstring run until one of them has constructed it."""
    namespace = {"__name__": "__example__"}
    cwd = os.getcwd()
    os.chdir(folder)
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            for source in examples:
                exec(compile(source, "<example>", "exec"), namespace)
                miner = next((v for v in namespace.values() if isinstance(v, cls)), None)
                if miner is not None:
                    return miner
    finally:
        os.chdir(cwd)
    return None


def _benchmarkInstance(cls, entry, folder):
    """A new instance of ``cls`` on the smallest case of the correctness benchmark (for a class without example)."""
    from PAMI.benchmark import _common
    kind = _common.load_registry()["types"][entry["benchmarkType"]]
    case = min(kind["cases"], key=lambda c: len(repr(c)))
    with _common.CaseFiles(case) as files, contextlib.redirect_stdout(io.StringIO()):
        return _common.construct(cls, files, case["params"], kind.get("aliases"))


def _examples(cls, skipped=False):
    """The statements of the docstring example of ``cls``; those marked +SKIP (the Spark examples, which need a
    Java runtime to mine) only if ``skipped``."""
    return [e.source for t in doctest.DocTestFinder(recurse=False).find(cls, cls.__name__, globs={})
            for e in t.examples if skipped or not e.options.get(doctest.SKIP)]


def _containers(obj):
    return {name: value for name, value in vars(obj).items() if isinstance(value, (dict, list, set))}


def test_instances_share_no_state(tmp_path):
    checked, problems = 0, []
    for algorithmId, entry in _entries():
        if not entry["available"]:
            continue
        cls = _load(algorithmId)
        examples = _examples(cls)

        def build():
            miner = _construct(cls, examples, tmp_path) if examples else None
            if miner is None and entry["backend"] == "spark":      # constructing does not start Spark
                miner = _construct(cls, _examples(cls, skipped=True), tmp_path)
            if miner is None and entry["benchmarkType"]:     # the example shows a related class only
                miner = _benchmarkInstance(cls, entry, tmp_path)
            return miner

        try:
            first, second = build(), build()
        except Exception as error:
            problems.append(f"{algorithmId}: example does not construct: {type(error).__name__}: {error}")
            continue
        if first is None or second is None:
            problems.append(f"{algorithmId}: the example constructs no instance")
            continue
        checked += 1
        # no container of the class hierarchy is visible from an instance
        for klass in type(first).__mro__:
            if klass.__module__.startswith("PAMI"):
                for name, value in vars(klass).items():
                    # __slotnames__ is the cache that copyreg adds to a class whose instance was pickled (Spark)
                    if isinstance(value, (dict, list, set)) and name != "__slotnames__":
                        problems.append(f"{algorithmId}: class attribute {klass.__name__}.{name} is a container")
        a, b = _containers(first), _containers(second)
        shared = sorted(name for name in a if name in b and a[name] is b[name])
        if shared:
            problems.append(f"{algorithmId}: instances share {shared}")
        # getPatterns() before mine(): an empty dict of the instance
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                patterns = first.getPatterns()
        except Exception as error:
            problems.append(f"{algorithmId}: getPatterns() before mine() raises {type(error).__name__}: {error}")
            continue
        if not isinstance(patterns, dict) or patterns:
            problems.append(f"{algorithmId}: getPatterns() before mine() returned {patterns!r:.60}")
            continue
        patterns["changed by the first instance"] = 1
        third = build()
        with contextlib.redirect_stdout(io.StringIO()):
            if third.getPatterns() or second.getPatterns():
                problems.append(f"{algorithmId}: a change to the result of one instance is seen by another")
    assert not problems, "\n".join(problems)
    assert checked >= 120, f"only {checked} algorithms were constructed on their example database"


def test_two_miners_in_two_threads_do_not_interfere(tmp_path):
    """The periodic-frequent miners whose thresholds were module variables give the same patterns in parallel."""
    from PAMI.periodicFrequentPattern.basic.PFPGrowthPlus import PFPGrowthPlus
    from PAMI.periodicFrequentPattern.basic.PSGrowth import PSGrowth
    from PAMI.periodicFrequentPattern.maximal.MaxPFGrowth import MaxPFGrowth
    from PAMI.stablePeriodicFrequentPattern.basic.SPPGrowth import SPPGrowth
    import random
    rng = random.Random(7)
    path = tmp_path / "temporal.txt"
    path.write_text("".join(f"{ts}\t" + "\t".join(sorted(rng.sample("abcdefghij", rng.randint(1, 6)))) + "\n"
                            for ts in range(1, 301)))

    def run(cls, arguments, out, key):
        with contextlib.redirect_stdout(io.StringIO()):
            miner = cls(str(path), *arguments)
            miner.mine()
        out[key] = sorted(map(str, miner.getPatterns().items()))

    for cls, first, second in ((PFPGrowthPlus, (40, 12), (25, 30)), (PSGrowth, (40, 12), (25, 30)),
                               (MaxPFGrowth, (40, 12), (25, 30)), (SPPGrowth, (40, 12, 20), (25, 30, 60))):
        sequential = {}
        run(cls, first, sequential, "a")
        run(cls, second, sequential, "b")
        assert sequential["a"] != sequential["b"]
        for _ in range(3):
            parallel = {}
            threads = [threading.Thread(target=run, args=(cls, first, parallel, "a")),
                       threading.Thread(target=run, args=(cls, second, parallel, "b"))]
            [t.start() for t in threads]
            [t.join() for t in threads]
            assert parallel == sequential, cls.__name__
