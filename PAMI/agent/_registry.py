"""Metadata of every PAMI algorithm, taken from the code rather than from a language model.

The registry is built by importing every algorithm module in a separate Python process, so that a module whose
optional dependencies are missing (cupy, pyspark) is recorded as unavailable instead of stopping the agent. For each
algorithm it records:

- ``id``: the full class path, e.g. ``PAMI.frequentPattern.basic.FPGrowth.FPGrowth``;
- ``family``, ``database`` (the kind of input database, from ``PAMI._families``) and ``variant`` (basic, closed,
  maximal, topk, topK, cuda, pyspark, parallel, binary or muse);
- ``output``: what the algorithm returns, ``all``, ``closed``, ``maximal`` or ``topk``, and ``binary`` for the
  variant binary, which reads 0/1 databases. Two algorithms are interchangeable only if they have the same family and
  the same output;
- ``backend``: ``cpu``, ``cuda`` or ``spark``;
- ``parameters``: the constructor parameters with their defaults; ``mineParameters``: the arguments of ``mine()``
  with their defaults, apart from the limits ``timeout`` and ``memoryLimitMB`` that every ``mine()`` accepts (the
  thresholds of Muse, for example); and ``thresholds``, the required ones of both apart from the input file;
- ``aliases``: the deprecated parameter names that the constructor, ``mine()`` and ``save()`` still accept, as
  {method: {old name: canonical name}} (see ``PAMI._parameterNames``), for example
  ``{"__init__": {"period": "maxPer"}}``; empty for an algorithm whose parameters were never renamed;
- ``available`` and ``error``: whether the module can be imported here;
- ``benchmarkType`` and ``knownFailure``: the pattern type of the correctness benchmark that covers it, if any, and
  whether the benchmark lists it as a known failure.

The registry is cached in ``<cache>/agent/registry-<key>.json``, where the key changes when a file of PAMI, the
Python interpreter or the installed version of an optional package (cupy, pyspark, numba, ...) changes; a new
registry file replaces the older ones. A module that cannot be imported because an optional package is missing,
whether the import fails with ``ModuleNotFoundError`` or the module raises its own ``ImportError`` naming the
package, is imported again with stand-ins for the optional packages, only to read the constructor's parameters.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import PAMI
from PAMI._families import FAMILIES, algorithms, modules
from PAMI.assistant._download import cacheFolder
from PAMI.assistant._environment import samePAMI

ROOT = Path(PAMI.__file__).resolve().parent
OUTPUT = {"basic": "all", "cuda": "all", "pyspark": "all", "parallel": "all", "closed": "closed",
          "maximal": "maximal", "topk": "topk", "topK": "topk", "muse": "all"}
# the algorithms whose output or input differs from that of their folder: TUFP returns the minSup most frequent
# patterns, VBFTMine reads transactions without probabilities, and FuzzyCMine reads fuzzy transactions
_EXCEPTIONS = {"TUFP": {"output": "topk"},
               "VBFTMine": {"database": "transactional"},
               "FuzzyCMine": {"database": "fuzzy"}}
# the binary variant (frequentPattern/binary) reads 0/1 matrices; its output stays "binary" so that it is chosen only
# when a binary database is given explicitly
_BACKEND_IMPORTS = (("spark", re.compile(r"^\s*(?:import|from)\s+pyspark\b", re.M)),
                    ("cuda", re.compile(r"^\s*(?:import|from)\s+(?:cupy|pycuda|cudf|numba\.cuda)\b", re.M)))
# parameters that name files or the separator, which are not thresholds of the mining task (the canonical names;
# a deprecated name, such as inputFile, is no longer a parameter of any signature)
NOT_THRESHOLDS = {"self", "iFile", "nFile", "wFile", "outFile", "sep", "sepSeq"}

OPTIONAL = ("cupy", "cupyx", "pycuda", "pyspark", "cudf", "bitarray", "numba")

_CHILD = r"""
import contextlib, importlib, inspect, io, json, re, sys, warnings
warnings.simplefilter("ignore")
OPTIONAL = tuple(json.loads(sys.argv[2]))
NAMED = re.compile(r"\b(?:" + "|".join(map(re.escape, OPTIONAL)) + r")\b")
found, optionalMissing = {}, set()

def mineParameters(cls):
    # the arguments of mine() other than the limits that every mine() accepts, such as the thresholds of Muse
    method = getattr(cls, "mine", None)
    if not callable(method):
        return []
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return []
    result = []
    for p in signature.parameters.values():
        if p.name in ("self", "timeout", "memoryLimitMB") or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        default = None if p.default is p.empty else p.default
        plain = isinstance(default, (int, float, str, bool, type(None)))
        result.append({"name": p.name, "required": p.default is p.empty, "keywordOnly": p.kind == p.KEYWORD_ONLY,
                      "default": default if plain else repr(default)})
    return result

def aliases(cls):
    # the deprecated parameter names of the constructor, mine() and save(): {method: {old name: canonical name}}
    from PAMI._parameterNames import classAliases
    return classAliases(cls)

def lacksOptional(error):
    # a missing optional package: a ModuleNotFoundError of it anywhere in the chain of causes, or a message (such as
    # "... needs the package numba ...") that names it
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, ModuleNotFoundError) and (error.name or "").split(".")[0] in OPTIONAL:
            return True
        if isinstance(error, ImportError) and NAMED.search(str(error)):
            return True
        error = error.__cause__ or error.__context__
    return False

for module, name in json.loads(sys.argv[1]):
    key = module + "." + name
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            loaded = importlib.import_module(module)
        cls = vars(loaded).get(name)
        if not inspect.isclass(cls) or not any(hasattr(cls, entry) for entry in ("mine", "startMine", "Mine", "run")):
            continue
        parameters = []
        for p in inspect.signature(cls.__init__).parameters.values():
            if p.name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            default = None if p.default is p.empty else p.default
            plain = isinstance(default, (int, float, str, bool, type(None)))
            parameters.append({"name": p.name, "required": p.default is p.empty,
                               "keywordOnly": p.kind == p.KEYWORD_ONLY, "default": default if plain else repr(default)})
        found[key] = {"module": module, "class": name, "available": True, "parameters": parameters,
                      "mineParameters": mineParameters(cls), "aliases": aliases(cls), "error": None}
    except BaseException as error:
        if lacksOptional(error):
            optionalMissing.add(key)
        found[key] = {"module": module, "class": name, "available": False, "parameters": [],
                      "error": type(error).__name__ + ": " + str(error)[:200]}

# A module whose GPU or Spark packages are missing cannot run here, but its constructor's parameters are still needed
# (for the documentation of its constraints): import it again with stand-ins for the missing packages, only to read
# the signature. The stand-ins are removed afterwards and the algorithm stays unavailable.
import importlib.abc, importlib.machinery, types
from unittest import mock

class _Stub(types.ModuleType):
    def __getattr__(self, attribute):
        if attribute.startswith("__"):
            raise AttributeError(attribute)
        return mock.MagicMock(name=self.__name__ + "." + attribute)

class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in OPTIONAL and fullname not in sys.modules:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
    def create_module(self, spec):
        module = _Stub(spec.name)
        module.__path__ = []
        return module
    def exec_module(self, module):
        pass

missing = [m for m, f in found.items()
           if not f["available"] and (m in optionalMissing or "No module named" in (f["error"] or ""))]
if missing:
    finder = _Finder()
    sys.meta_path.insert(0, finder)
    for key in missing:
        module, name = found[key]["module"], found[key]["class"]
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                loaded = importlib.import_module(module)
            cls = vars(loaded)[name]
            parameters = []
            for p in inspect.signature(cls.__init__).parameters.values():
                if p.name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                    continue
                default = None if p.default is p.empty else p.default
                plain = isinstance(default, (int, float, str, bool, type(None)))
                parameters.append({"name": p.name, "required": p.default is p.empty,
                                   "keywordOnly": p.kind == p.KEYWORD_ONLY,
                                   "default": default if plain else repr(default)})
            found[key]["parameters"] = parameters
            found[key]["mineParameters"] = mineParameters(cls)
            found[key]["aliases"] = aliases(cls)
        except BaseException:
            pass
print(json.dumps(found))
"""


def _candidates():
    """(module, class, family, variant) of every algorithm of the pattern families, found as the documentation finds
    them (:func:`PAMI._families.algorithms`). The variant is the first folder below the family (basic, closed, topk,
    cuda, ...); an algorithm directly in the family's folder counts as basic."""
    for family in FAMILIES:
        folder = ROOT / family
        if not folder.is_dir():
            continue
        for path in modules(folder, recursive=True):
            relative = path.relative_to(folder).parts
            variant = relative[0] if len(relative) > 1 else "basic"
            if variant.startswith("_"):
                continue
            module = "PAMI." + ".".join(path.relative_to(ROOT).with_suffix("").parts)
            for name in algorithms(path):
                yield module, name, family, variant


_PAMI_IMPORT = re.compile(r"^\s*from\s+(PAMI(?:\.\w+)*)\s+import\s+([\w, ]+)", re.M)


def _source(module):
    path = ROOT.parent / (module.replace(".", "/") + ".py")
    return path.read_text(errors="replace") if path.exists() else ""


def _backend(module):
    """``spark``, ``cuda`` or ``cpu``, from the imports of the algorithm's source file and of the PAMI modules it
    imports (most GPU and Spark miners import cupy or pyspark through their package's ``abstract`` module), not from
    the folder name: ``periodicFrequentPattern/basic/parallelPFPGrowth`` uses Spark."""
    source = _source(module)
    sources = [source]
    for package, names in _PAMI_IMPORT.findall(source):
        sources.append(_source(package))
        sources += [_source(f"{package}.{name.split()[0]}") for name in names.split(",") if name.strip()]
    for backend, pattern in _BACKEND_IMPORTS:
        if any(pattern.search(text) for text in sources):
            return backend
    return "cpu"


_VERSIONS = {}      # state of sys.path (see _pathState) -> the versions found by _optionalVersions in that state


def _pathState():
    """The folders and archives of ``sys.path`` with their modification times. Installing, upgrading or removing a
    distribution adds or removes its ``.dist-info`` folder, which changes the time of the folder that holds it."""
    state = []
    for entry in sys.path:
        try:
            state.append((entry, os.stat(entry or os.curdir).st_mtime_ns))
        except OSError:
            state.append((entry, None))
    return tuple(state)


def _optionalVersions():
    """{package: installed version or None} of the optional packages, whose presence decides what is available.

    The version is that of the distribution that provides the module (``cupy-cuda12x`` provides cupy), or None when no
    distribution provides it. Reading the metadata of every installed distribution takes about half a second, and
    every call of :func:`PAMI.constraints.check` with the name of an algorithm looks up the registry, so the versions
    are read again only when a folder of ``sys.path`` has changed (:func:`_pathState`)."""
    from importlib import metadata

    state = _pathState()
    if state in _VERSIONS:
        return dict(_VERSIONS[state])
    providers = metadata.packages_distributions()
    versions = {}
    for package in OPTIONAL:
        found = []
        for distribution in sorted(set(providers.get(package, ()))):
            try:
                found.append(f"{distribution}=={metadata.version(distribution)}")
            except metadata.PackageNotFoundError:
                pass
        versions[package] = ",".join(found) or None
    _VERSIONS.clear()
    _VERSIONS[state] = versions
    return dict(versions)


def _key():
    """The cache key of the registry: the version and files of PAMI, the Python interpreter and the versions of the
    optional packages, so that installing cupy or numba later, or using another environment, rebuilds it."""
    digest = hashlib.sha256(str(getattr(PAMI, "__version__", "")).encode())
    digest.update(sys.executable.encode())
    digest.update(json.dumps(_optionalVersions(), sort_keys=True).encode())
    for path in sorted(ROOT.rglob("*.py")):
        stat = path.stat()
        digest.update(f"{path.relative_to(ROOT)}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()[:16]


def _benchmark():
    """{package path: (type, known failures)} of the correctness benchmark."""
    path = ROOT / "benchmark" / "registry.json"
    if not path.exists():
        return {}, {}
    registry = json.loads(path.read_text())
    packages, algorithms = {}, {}
    for typeName, spec in registry["types"].items():
        failures = set(spec.get("knownFailures", {}))
        for package in spec.get("packages", []):
            packages[package.replace("/", ".")] = (typeName, failures, set(spec.get("exclude", {})))
        for algorithm in spec.get("algorithms", []):
            algorithms[algorithm] = (typeName, failures, set())
    return packages, algorithms


def build(timeout=600):
    """Build the registry by importing every algorithm (slow; :func:`registry` caches the result)."""
    candidates = list(_candidates())
    process = subprocess.run([sys.executable, "-c", _CHILD, json.dumps([[m, n] for m, n, _, _ in candidates]),
                              json.dumps(OPTIONAL)],
                             capture_output=True, text=True, timeout=timeout, env=samePAMI())
    lines = [line for line in process.stdout.splitlines() if line.startswith("{")]
    if not lines:
        raise RuntimeError("the registry could not be built: " + process.stderr.strip()[-500:])
    imported = json.loads(lines[-1])
    packages, listed = _benchmark()
    entries = {}
    for module, name, family, variant in candidates:
        if f"{module}.{name}" not in imported:          # not a class with a mining entry point once imported
            continue
        found = imported[f"{module}.{name}"]
        algorithmId = f"{module}.{name}"
        package = module.rsplit(".", 1)[0]
        typeName, failures, excluded = listed.get(algorithmId) or packages.get(package, (None, set(), set()))
        if algorithmId in excluded or name in excluded:
            typeName = None
        entries[algorithmId] = {
            "id": algorithmId, "name": name, "family": family, "database": FAMILIES[family][1], "variant": variant,
            "output": OUTPUT.get(variant, variant), "backend": _backend(module),
            "parameters": found["parameters"], "mineParameters": found.get("mineParameters", []),
            "aliases": found.get("aliases", {}),
            "thresholds": [p["name"] for p in found["parameters"] + found.get("mineParameters", [])
                           if p["required"] and p["name"] not in NOT_THRESHOLDS],
            "available": found["available"], "error": found["error"],
            "benchmarkType": typeName, "knownFailure": algorithmId in failures or name in failures,
            **_EXCEPTIONS.get(name, {})}
    return entries


_CACHE = {}


def registry(refresh=False):
    """{algorithm id: metadata} of every PAMI algorithm, built once per version of the code."""
    key = _key()
    if key in _CACHE and not refresh:
        return _CACHE[key]
    path = cacheFolder() / "agent" / f"registry-{key}.json"
    if path.exists() and not refresh:
        entries = json.loads(path.read_text())
    else:
        entries = build()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(entries, indent=1))
        temporary.replace(path)
        for old in path.parent.glob("registry-*.json"):     # registries of earlier versions are never read again
            if old != path:
                try:
                    old.unlink()
                except OSError:
                    pass
    _CACHE.clear()
    _CACHE[key] = entries
    return entries


def compatible(family, output="all", backends=("cpu",), entries=None):
    """The available algorithms that return exactly the patterns of ``family`` and ``output`` on ``backends``.

    Algorithms that the correctness benchmark lists as known failures are left out, since their results are known to
    differ from the definition of the family.
    """
    entries = entries or registry()
    return [entry for entry in entries.values()
            if entry["family"] == family and entry["output"] == output and entry["backend"] in backends
            and entry["available"] and not entry["knownFailure"]]
