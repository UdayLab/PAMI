"""Encapsulation of the mining state: every miner keeps its state in its own instance.

- no module of PAMI uses a ``global`` statement, so that two miners (also in two threads) cannot overwrite each
  other's thresholds or results through module variables;
- no class of PAMI holds a mutable container (dict, list, set, ...) as a class attribute, which every instance would
  share until it assigns its own; such containers are created per instance in ``__init__``;
- every algorithm of the registry has ``getPatterns()``; before ``mine()`` it returns an empty dict that belongs to
  the instance, and two instances constructed on the example database of the algorithm share no container;
- no algorithm class, nor an abstract base class of one, assigns a public instance attribute; a former public name is a
  read-only property that emits one DeprecationWarning;
- every algorithm returns the parameters of its constructor by ``getParameters()``;
- every algorithm derives from ``PAMI._minerBase.PatternMiner``, which implements the common methods once, and no class
  repeats the body of a method that it would inherit.
"""
import ast
import contextlib
import doctest
import importlib
import inspect
import io
import os
import threading
import warnings
from pathlib import Path

import pytest

import PAMI
from PAMI._families import FAMILIES
from PAMI._minerBase import PATTERN_STYLES, PatternMiner, TabularPatternMiner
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


def _ancestorsStatically(module, name, seen=None):
    """Yield (module, class definition) of class ``name`` of ``module`` and of its PAMI base classes, read from the
    source (for the algorithms whose optional dependencies, CUDA or Spark, are not installed here)."""
    seen = set() if seen is None else seen
    if (module, name) in seen:
        return
    seen.add((module, name))
    tree = _source(module)
    if tree is None:
        return
    imports = _imports(tree, module)
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name), None)
    if cls is None:                                       # imported into the module
        for base, imported in imports.get(name, []) + [(m, name) for m, _ in imports.get("*", [])]:
            if imported and base.startswith("PAMI"):
                yield from _ancestorsStatically(base, imported, seen)
        return
    yield module, cls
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
        for m, n in candidates:
            if m.startswith("PAMI"):
                yield from _ancestorsStatically(m, n, seen)


def _definesStatically(module, name, method):
    """Whether class ``name`` of ``module`` or one of its PAMI base classes defines ``method``."""
    return any(isinstance(n, ast.FunctionDef) and n.name == method
               for _, cls in _ancestorsStatically(module, name) for n in cls.body)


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


def _instance(cls, entry, folder):
    """A new instance of the algorithm ``cls``, from its docstring example or the correctness benchmark."""
    examples = _examples(cls)
    miner = _construct(cls, examples, folder) if examples else None
    if miner is None and entry["backend"] == "spark":      # constructing does not start Spark
        miner = _construct(cls, _examples(cls, skipped=True), folder)
    if miner is None and entry["benchmarkType"]:           # the example shows a related class only
        miner = _benchmarkInstance(cls, entry, folder)
    return miner


def _containers(obj):
    return {name: value for name, value in vars(obj).items() if isinstance(value, (dict, list, set))}


def test_instances_share_no_state(tmp_path):
    checked, problems = 0, []
    for algorithmId, entry in _entries():
        if not entry["available"]:
            continue
        cls = _load(algorithmId)
        try:
            first, second = _instance(cls, entry, tmp_path), _instance(cls, entry, tmp_path)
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
        third = _instance(cls, entry, tmp_path)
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


# ----------------------------------------------------------------------------------------- private attributes

ENTRY_POINTS = {"mine", "startMine", "Mine", "run", "getPatterns"}
# search engines and worker threads that a miner calls: they are internal helper classes, not algorithms
HELPERS = {"_Vertical", "_VerticalPar", "GFPBitDFS", "GFPCBitDFS", "GFPTidDFS", "GFPBitDFSPlus", "GFPCBitDFSPlus",
           "GFPTidDFSPlus", "DfsThread"}
BASES = {"_PatternMiner", "_TabularPatternMiner"}         # PAMI._minerBase, as the modules import it
ENGINE_MODULES = {"_gfpVerticalCore.py", "_gfpVerticalParCore.py", "DFSThread.py"}


def _minerClasses():
    """(path, class) of the algorithm classes and their abstract bases in the pattern families, from the source."""
    classes = []
    for family in FAMILIES:
        for path in sorted((ROOT / family).rglob("*.py")):
            if ".ipynb_checkpoints" in path.parts:
                continue
            for node in ast.parse(path.read_text(encoding="utf-8", errors="replace")).body:
                if isinstance(node, ast.ClassDef) and not (path.name in ENGINE_MODULES and node.name in HELPERS):
                    classes.append((path, node))
    names, size = set(), -1
    while len(names) != size:                             # a class is a miner also if one of its bases is
        size = len(names)
        for path, node in classes:
            bases = {ast.unparse(b).split(".")[-1] for b in node.bases}
            methods = {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
            if methods & ENTRY_POINTS or bases & (names | BASES):
                names.add(node.name)
    return [(path, node) for path, node in classes if node.name in names]


def test_no_miner_assigns_a_public_attribute():
    miners, found = _minerClasses(), []
    for path, cls in miners:
        for method in (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.args.args):
            me = method.args.args[0].arg
            for n in ast.walk(method):
                if isinstance(n, ast.Attribute) and isinstance(n.ctx, (ast.Store, ast.Del)) \
                        and isinstance(n.value, ast.Name) and n.value.id == me \
                        and (not n.attr.startswith("_") or "__" in n.attr.lstrip("_")):
                    found.append(f"{_relative(path)}:{n.lineno} {cls.name}.{n.attr}")
    assert len(miners) > 200
    assert not found, "public or externally mangled attributes assigned by miners:\n" + "\n".join(found)


def test_deprecated_attributes_refer_to_private_attributes_of_the_module():
    """Also for the classes that cannot be imported here: each alias names a private attribute that the module uses."""
    pairs, problems = 0, []
    for path, cls in _minerClasses():
        for decorator in cls.decorator_list:
            if isinstance(decorator, ast.Call) and ast.unparse(decorator.func) == "_deprecatedAttributes":
                own = {n.attr for n in ast.walk(cls) if isinstance(n, ast.Attribute)} | \
                      {t.id for n in cls.body if isinstance(n, ast.Assign) for t in n.targets
                       if isinstance(t, ast.Name)} | {"_oFile"}      # assigned by TabularPatternMiner.save()
                for keyword in decorator.keywords:
                    pairs += 1
                    if not keyword.value.value.startswith("_") or keyword.value.value not in own or keyword.arg in own:
                        problems.append(f"{_relative(path)} {cls.name}.{keyword.arg}")
    assert pairs > 250
    # the names of a module-level object or of a helper object may equal an old name (self._dataset.strToint)
    allowed = {"items", "strToint", "intTostr", "runtime"}
    assert not [p for p in problems if p.rsplit(".", 1)[1] not in allowed], problems


def _aliases(cls):
    """{old name: private name} of a class and its bases."""
    pairs = {}
    for klass in reversed(cls.__mro__):
        pairs.update(vars(klass).get("_deprecatedAttributes", ()))
    return pairs


def test_old_attribute_names_are_deprecated_read_only_aliases(tmp_path):
    checked, problems = 0, []
    for algorithmId, entry in _entries():
        if not entry["available"]:
            continue
        cls = _load(algorithmId)
        miner = _instance(cls, entry, tmp_path)
        aliases = _aliases(cls)
        assert "keepCandidates" in aliases, algorithmId
        for old, new in aliases.items():
            if not hasattr(miner, new):                   # assigned by mine() only
                setattr(miner, new, object())
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                value = getattr(miner, old)
            if value is not getattr(miner, new):
                problems.append(f"{algorithmId}.{old} differs from {new}")
            if [w.category for w in caught] != [DeprecationWarning] or caught[0].filename != __file__ \
                    or f"{type(miner).__name__}.{old} is deprecated" not in str(caught[0].message):
                problems.append(f"{algorithmId}.{old}: warnings {[str(w.message) for w in caught]}")
            try:
                setattr(miner, old, None)
                problems.append(f"{algorithmId}.{old} can be assigned")
            except AttributeError:
                pass
            checked += 1
    assert not problems, "\n".join(problems)
    assert checked >= 200, f"only {checked} deprecated names were checked"


def test_the_code_of_PAMI_does_not_use_the_old_names(tmp_path, monkeypatch):
    """The docstring examples, which mine and save, emit no DeprecationWarning of PAMI from a line of PAMI."""
    monkeypatch.chdir(tmp_path)
    checked, found = 0, set()
    for algorithmId, entry in _entries():
        if not entry["available"] or entry["backend"] == "spark":
            continue
        examples = _examples(_load(algorithmId))
        with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("always")
            namespace = {"__name__": "__example__"}
            for source in examples:
                exec(compile(source, "<example>", "exec"), namespace)
        checked += bool(examples)
        found |= {f"{w.filename}:{w.lineno} {w.message}" for w in caught
                  if issubclass(w.category, DeprecationWarning) and w.filename.startswith(str(ROOT))
                  and "will be removed in a future version" in str(w.message)}
    assert not found, "\n".join(sorted(found))
    assert checked >= 100, f"only {checked} examples were run"


def test_messages_of_the_deprecated_attributes():
    from PAMI._parameterNames import deprecatedAttributes

    @deprecatedAttributes(runtime="_runtime", minsup="_minSup", tree="_tree")
    class Miner:
        def __init__(self, minSup):
            self._runtime, self._minSup, self._tree = 1.0, minSup, None

        def getRuntime(self):
            return self._runtime

    for name, advice in (("runtime", "use getRuntime() instead"), ("minsup", "use getParameters()['minSup'] instead"),
                         ("tree", "no public replacement")):
        with pytest.warns(DeprecationWarning) as caught:
            getattr(Miner(3), name)
        assert len(caught) == 1 and advice in str(caught[0].message)
    assert Miner._deprecatedAttributes == (("runtime", "_runtime"), ("minsup", "_minSup"), ("tree", "_tree"))


def test_the_limits_are_checked_on_assignment():
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    miner = FPGrowth("db.txt", 2)
    miner.timeout, miner.memoryLimitMB = 60, None
    assert miner.timeout == 60 and miner.memoryLimitMB is None
    with pytest.raises(ValueError):
        miner.timeout = -1
    with pytest.raises(TypeError):
        miner.memoryLimitMB = "10"
    assert miner.timeout == 60


# --------------------------------------------------------------------------------------------- getParameters()

def test_every_algorithm_returns_its_parameters(tmp_path, monkeypatch):
    checked, problems = 0, []
    monkeypatch.chdir(tmp_path)
    for algorithmId, entry in _entries():
        if not entry["available"]:
            continue
        cls = _load(algorithmId)
        miner = _instance(cls, entry, tmp_path)
        parameters = miner.getParameters()
        signature = inspect.signature(cls).parameters
        expected = [p.name for p in signature.values() if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
        if list(parameters)[:len(expected)] != expected or parameters is miner.getParameters():
            problems.append(f"{algorithmId}: {list(parameters)} instead of {expected}")
        # a second object constructed with the parameters of the first one has the same parameters
        if all(not isinstance(v, str) or not name.endswith("File") or os.path.exists(v)
               for name, v in parameters.items()):
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter("error", DeprecationWarning)
                again = cls(**parameters).getParameters()
            if any(again[name] is not value and again[name] != value for name, value in parameters.items()):
                problems.append(f"{algorithmId}: {again} instead of {parameters}")
            checked += 1
    assert not problems, "\n".join(problems)
    assert checked >= 100, f"only {checked} algorithms were constructed again"


def test_getParameters_returns_the_values_of_the_user(monkeypatch):
    import copy
    import pickle
    import pandas as pd
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    from PAMI.partialPeriodicPattern.basic.PPPGrowth import PPPGrowth
    with pytest.warns(DeprecationWarning):
        miner = PPPGrowth("db.txt", 0.5, period="3", timeout=60)
    expected = {"iFile": "db.txt", "minPS": 0.5, "maxPer": "3", "sep": "\t", "timeout": 60, "memoryLimitMB": None,
                "keepCandidates": None}
    assert miner.getParameters() == expected
    miner.getParameters()["minPS"] = 1
    assert miner.getParameters() == copy.copy(miner).getParameters() == expected
    assert pickle.loads(pickle.dumps(miner)).getParameters() == expected
    frame = pd.DataFrame({"Transactions": [["a", "b"], ["a"]]})
    monkeypatch.setenv("PAMI_MINING_TIMEOUT", "7")
    miner = FPGrowth(frame, 1, verbose=False)
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    parameters = miner.getParameters()
    assert parameters["iFile"] is frame and parameters["minSup"] == 1 and parameters["timeout"] == 7


# --------------------------------------------------------------------------------------------- the common base class

# ADFPGrowth.py is distributed as a file that runs without the rest of PAMI, so that it holds its own base class
SELF_CONTAINED = {"PAMI.frequentPattern.pyspark.ADFPGrowth.ADFPGrowth"}


def test_every_algorithm_derives_from_PatternMiner():
    wrong = set()
    for algorithmId, entry in _entries():
        static = any((module, cls.name) == ("PAMI._minerBase", "PatternMiner")
                     for module, cls in _ancestorsStatically(*algorithmId.rsplit(".", 1)))
        if static != (algorithmId not in SELF_CONTAINED) or \
                entry["available"] and issubclass(_load(algorithmId), PatternMiner) != static:
            wrong.add(algorithmId)
    assert not wrong, sorted(wrong)


def _body(function):
    """The statements of a function without its docstring, in a form that can be compared."""
    statements = function.body[1:] if ast.get_docstring(function) is not None else function.body
    return [ast.dump(n) for n in statements]


def test_no_class_repeats_a_method_of_the_base_classes():
    base = {(cls.name, n.name): _body(n) for cls in _source("PAMI._minerBase").body if isinstance(cls, ast.ClassDef)
            for n in cls.body if isinstance(n, ast.FunctionDef)}
    names = {method for _, method in base}
    assert {"startMine", "getPatterns", "getMemoryUSS", "getMemoryRSS", "getRuntime", "printResults", "save",
            "getPatternsAsDataFrame"} <= names
    repeated, delegating, checked = [], [["self.mine()"], ["self._resetCandidatePatterns()", "self.mine()"]], 0
    for path in MODULES:
        module = ".".join(path.relative_to(ROOT.parent).with_suffix("").parts)
        if module == "PAMI._minerBase":
            continue
        for cls in (n for n in _source(module).body if isinstance(n, ast.ClassDef)):
            methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
            if not methods or not any(m == "PAMI._minerBase" for m, _ in _ancestorsStatically(module, cls.name)):
                continue
            checked += 1
            for n in methods:
                if n.name != "mine" and _body(n) in [b for (_, name), b in base.items() if name == n.name] or \
                        n.name == "startMine" and [ast.unparse(x) for x in n.body[-2:]] in delegating:
                    repeated.append(f"{module}:{n.lineno} {cls.name}.{n.name}")
    assert not repeated, "\n".join(repeated)
    assert checked >= 100, f"only {checked} classes were checked"


def test_startMine_is_deprecated_in_the_same_way_everywhere(tmp_path, monkeypatch):
    """startMine() of the base class is used, except in Muse, whose mine() takes the thresholds."""
    monkeypatch.chdir(tmp_path)
    own = {a for a, e in _entries() if e["available"] and a not in SELF_CONTAINED
           and _load(a).startMine is not PatternMiner.startMine}
    assert own == {"PAMI.uncertainGraphMining.muse.muse.Muse"}
    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth
    miners = [_construct(PFPGrowth, _examples(PFPGrowth), tmp_path) for _ in range(2)]
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        miners[0].startMine()
    assert [(w.category, w.filename) for w in caught] == [(DeprecationWarning, __file__)]
    assert "use 'mine()' instead" in str(caught[0].message)
    with contextlib.redirect_stdout(io.StringIO()):
        miners[1].mine()
    assert miners[0].getPatterns() == miners[1].getPatterns() != {}


def test_the_class_attributes_describe_the_output(tmp_path, capsys):
    class Miner(TabularPatternMiner):
        _resultsTitle = "Total number of Test Patterns"
        _frameColumns = ("Patterns", "Support", "Periodicity")
        _frameStyle, _textStyle, _lineEnd = "spaced", "stripped", "\n"

        def __init__(self):
            self._finalPatterns = {}
            self._startTime = self._endTime = self._memoryUSS = self._memoryRSS = 0.0

        def mine(self):
            self._finalPatterns = {"a\tb\t": [3, 2, "not shown"], "c": (4, 1)}

    with pytest.raises(TypeError):
        TabularPatternMiner()                             # mine() is abstract
    miner = Miner()
    assert miner.getPatterns() == {} and list(miner.getPatternsAsDataFrame().columns) == list(Miner._frameColumns)
    miner.mine(timeout=60)
    assert miner.getPatternsAsDataFrame().values.tolist() == [["a b ", 3, 2], ["c", 4, 1]]
    miner.save(tmp_path / "patterns.txt")
    assert (tmp_path / "patterns.txt").read_text() == "a\tb:3:2\nc:4:1\n"
    with pytest.warns(DeprecationWarning, match="outFile"):
        miner.save(oFile=tmp_path / "patterns.json", fileFormat="json")
    assert (tmp_path / "patterns.json").exists()
    capsys.readouterr()
    miner.printResults()
    assert capsys.readouterr().out == ("Total number of Test Patterns: 2\nTotal Memory in USS: 0.0\n"
                                       "Total Memory in RSS 0.0\nTotal ExecutionTime in seconds: 0.0\n")
    for algorithmId, entry in _entries():
        cls = _load(algorithmId) if entry["available"] else Miner
        if issubclass(cls, TabularPatternMiner):
            assert {cls._frameStyle, cls._textStyle} <= set(PATTERN_STYLES), algorithmId
            assert isinstance(cls._frameColumns, tuple) and len(cls._frameColumns) > 1, algorithmId


def test_association_rules_have_a_data_frame_of_patterns(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from PAMI.AssociationRules.basic.confidence import confidence
    rules = _construct(confidence, _examples(confidence), tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        rules.mine()
    frame = rules.getPatternsAsDataFrame()
    assert frame.equals(rules.getAssociationRulesAsDataFrame())
    assert list(frame.columns) == ["Antecedent", "Consequent", "Support", "Confidence"] and len(frame)
