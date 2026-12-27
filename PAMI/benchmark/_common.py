"""Shared code of the PAMI correctness benchmark: the registry, the test cases, running an algorithm and comparing its
output with the expected patterns.

A *pattern type* (for example ``frequent`` or ``fuzzyGeoreferencedPeriodicFrequent``) is an entry of ``registry.json``.
It names the PAMI packages whose algorithms mine that type, the values of a pattern that are compared (support,
periodicity, ...) and its test cases. A *case* is one database (with its neighbourhood file when the type needs one),
the constructor arguments, and the file of expected patterns in ``expected/``. An algorithm is correct if, on every case
of its type, it returns exactly the expected patterns with the expected values.
"""
import gzip
import importlib
import inspect
import json
import re
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent                          # the repository, or site-packages when installed
PREFIX = HERE.relative_to(REPO).as_posix() + "/"  # path of this folder in the repository: PAMI/benchmark/
REGISTRY = HERE / "registry.json"
EXPECTED = HERE / "expected"
DATA = HERE / "data"

POINT = re.compile(r"Point\([^)]*\)(?:\.\w+)?")
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
REL_TOL = 1e-6          # relative tolerance of real-valued measures (fuzzy supports)
ABS_TOL = 1e-9


# --------------------------------------------------------------------------------------------------------------------
# registry and cases
# --------------------------------------------------------------------------------------------------------------------
def load_registry():
    return json.loads(REGISTRY.read_text())


def save_registry(reg):
    REGISTRY.write_text(json.dumps(reg, indent=2, sort_keys=False) + "\n")


def type_of_package(reg, package):
    """The pattern type whose packages contain ``package`` (a path such as PAMI/frequentPattern/basic), or None."""
    package = package.rstrip("/")
    for name, t in reg["types"].items():
        if package in t.get("packages", []):
            return name
    return None


def type_of_algorithm(reg, qualified):
    """The pattern type of an algorithm: a type that lists it explicitly, else the type of its package unless that type
    excludes it. Returns None if no type covers it."""
    for name, t in reg["types"].items():
        if qualified in t.get("algorithms", []):
            return name
    package = "/".join(qualified.split(".")[:-2])
    name = type_of_package(reg, package)
    if name and qualified.split(".")[-2] not in reg["types"][name].get("exclude", {}):
        return name
    return None


def registered_algorithms(reg):
    """{qualified algorithm: pattern type} for every algorithm that the registry covers."""
    out = {}
    for name, t in reg["types"].items():
        for package in t.get("packages", []):
            for a in algorithms_in_package(package):
                if type_of_algorithm(reg, a) == name:
                    out[a] = name
        for a in t.get("algorithms", []):
            out[a] = name
    return out


def is_known_failure(reg, qualified, type_name):
    return qualified.split(".")[-2] in reg["types"][type_name].get("knownFailures", {})


def load_case(case):
    return json.loads((EXPECTED / case["expected"]).read_text())


class CaseFiles:
    """Context manager that decompresses the files of a case into a temporary folder and yields their paths."""

    def __init__(self, case):
        self.case = case

    def __enter__(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="pami-benchmark-"))
        paths = {}
        for role in ("database", "neighbours"):
            rel = self.case.get(role)
            if not rel:
                continue
            src = DATA / rel
            dst = self.tmp / (src.name[:-3] if src.suffix == ".gz" else src.name)
            if src.suffix == ".gz":
                with gzip.open(src, "rb") as f, open(dst, "wb") as o:
                    shutil.copyfileobj(f, o)
            else:
                shutil.copyfile(src, dst)
            paths[role] = str(dst)
        return paths

    def __exit__(self, *exc):
        shutil.rmtree(self.tmp, ignore_errors=True)


# --------------------------------------------------------------------------------------------------------------------
# algorithms
# --------------------------------------------------------------------------------------------------------------------
def algorithms_in_file(path):
    """Public algorithm classes defined in a PAMI source file.

    An algorithm class is a public class (its name does not start with _) that defines mine() or startMine(). Files
    whose names start with _ and abstract.py hold helpers, not algorithms. If several classes qualify, the one named
    after the file comes first, then the others in the order of the file."""
    import ast
    path = Path(path)
    if path.suffix != ".py" or path.name.startswith("_") or path.stem == "abstract" or not path.exists():
        return []
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return [f"{'.'.join(path.resolve().relative_to(REPO).with_suffix('').parts)}.{path.stem}"]
    names = [n.name for n in tree.body if isinstance(n, ast.ClassDef) and not n.name.startswith("_")
             and any(isinstance(b, ast.FunctionDef) and b.name in ("mine", "startMine") for b in n.body)]
    if not names:                    # a thin file that subclasses or re-exports an engine defined elsewhere
        defined = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
        for n in tree.body:
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                defined |= {x.asname or x.name for x in n.names}
            elif isinstance(n, ast.Assign):
                defined |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        names = [path.stem] if path.stem in defined else []
    names.sort(key=lambda n: n != path.stem)
    module = ".".join(path.resolve().relative_to(REPO).with_suffix("").parts)
    return [f"{module}.{n}" for n in names[:1]]


def algorithms_in_package(package):
    out = []
    for f in sorted((REPO / package).glob("*.py")):
        out += algorithms_in_file(f)
    return out


def load_class(qualified):
    module, cls = qualified.rsplit(".", 1)
    return getattr(importlib.import_module(module), cls)


def construct(cls, files, params, aliases=None):
    """Instantiate ``cls`` by the names of its constructor parameters (iFile, nFile, minSup, maxPer, sep, ...).

    The parameters have the canonical names of ``PAMI._parameterNames`` in every algorithm, and a case parameter
    given by a deprecated name (``period``) is passed by its canonical name (``maxPer``). ``aliases`` maps a
    constructor parameter name to the name of the case parameter it receives; a deprecated constructor parameter name
    in it, such as the ``period`` of earlier registries, is read as its canonical name."""
    from PAMI._parameterNames import ALIASES

    sig = inspect.signature(cls.__init__)
    names = [p for p in sig.parameters if p != "self"]
    values = {ALIASES.get(name, name): value for name, value in dict(params).items()}
    values.setdefault("sep", "\t")
    for name, source in (aliases or {}).items():
        name, source = ALIASES.get(name, name), ALIASES.get(source, source)
        if source in values and name != source:
            values.setdefault(name, values[source])
    if "database" in files:
        values["iFile"] = files["database"]
    if "neighbours" in files:
        values["nFile"] = files["neighbours"]
    kwargs, missing = {}, []
    for n in names:
        p = sig.parameters[n]
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if n in values:
            kwargs[n] = values[n]
        elif p.default is p.empty:
            missing.append(n)
    if missing:
        raise TypeError(f"no value for constructor parameter(s) {missing}; give them in the case parameters")
    return cls(**kwargs)


def normalise(patterns, n_values):
    """{tuple(sorted items): [values...]} from any of PAMI's pattern dictionaries or a list of (items, values)."""
    out = {}
    items_of = patterns.items() if isinstance(patterns, dict) else patterns
    for k, v in items_of:
        if isinstance(k, (tuple, list, frozenset, set)):
            items = []
            for x in k:
                items += POINT.findall(str(x)) or [str(x).strip()]
        else:
            s = str(k)
            items = POINT.findall(s) or [x for x in re.split(r"[\t ]+", s.strip()) if x]
        vals = []
        for x in (v if isinstance(v, (list, tuple)) else [v]):
            if isinstance(x, bool):
                continue
            if isinstance(x, (int, float)):
                vals.append(float(x))
            elif isinstance(x, str):                       # some miners return their values as strings
                vals += [float(y) for y in NUMBER.findall(x)]
            elif hasattr(x, "__float__") and not isinstance(x, (set, frozenset, dict)):
                vals.append(float(x))
        vals = vals[:n_values]
        out[tuple(sorted(items))] = vals
    return out


def mine(qualified, case, params=None, aliases=None):
    cls = load_class(qualified)
    with CaseFiles(case) as files:
        m = construct(cls, files, params if params is not None else case["params"], aliases)
        m.mine()
        return m.getPatterns()


# --------------------------------------------------------------------------------------------------------------------
# comparison
# --------------------------------------------------------------------------------------------------------------------
def close(a, b):
    return abs(a - b) <= max(ABS_TOL, REL_TOL * max(abs(a), abs(b)))


def compare(found, expected, required=None):
    """Compare two normalised pattern dictionaries; returns a dict with ok, counts and a few examples.

    The first ``required`` values of a pattern (all by default) must be reported; values reported beyond them are
    compared as well, so that an algorithm that reports a periodicity must report the correct one."""
    only_f, only_e = set(found) - set(expected), set(expected) - set(found)
    wrong = [p for p in set(found) & set(expected)
             if len(found[p]) < (len(expected[p]) if required is None else required)
             or not all(close(a, b) for a, b in zip(found[p], expected[p]))]
    return dict(ok=not (only_f or only_e or wrong), found=len(found), expected=len(expected), missing=len(only_e),
                extra=len(only_f), wrong_values=len(wrong),
                examples=dict(missing=[list(p) for p in sorted(only_e)[:3]], extra=[list(p) for p in sorted(only_f)[:3]],
                              wrong=[[list(p), found[p], expected[p]] for p in sorted(wrong)[:3]]))


def expected_patterns(exp):
    return {tuple(p["items"]): p["values"] for p in exp["patterns"]}


def error_message(e):
    """A one-line message; for errors raised in a worker process (Spark, multiprocessing) the innermost Python error."""
    text = f"{type(e).__name__}: {e}"
    inner = re.findall(r"^(\w+(?:Error|Exception): .*)$", str(e), re.M)
    return (inner[-1] if inner else text.splitlines()[0])[:300]


def check_algorithm(qualified, type_name, reg=None, log=print):
    """Run ``qualified`` on every case of ``type_name``; returns (all ok, list of per-case results)."""
    reg = reg or load_registry()
    t = reg["types"][type_name]
    results = []
    for case in t["cases"]:
        exp = load_case(case)
        try:
            got = normalise(mine(qualified, case, aliases=t.get("aliases")), len(t["values"]))
            r = compare(got, expected_patterns(exp), t.get("requiredValues"))
            short = sorted({t["values"][len(v)] for v in got.values() if len(v) < len(t["values"])})
            if short:
                r["unreported"] = short
        except Exception as e:                                   # an error is a failure, with its message
            r = dict(ok=False, error=error_message(e))
        r["case"] = case["name"]
        results.append(r)
        if "error" in r:
            log(f"  {case['name']:28s} ERROR {r['error']}")
        else:
            log(f"  {case['name']:28s} {'ok  ' if r['ok'] else 'FAIL'} found={r['found']} expected={r['expected']} "
                f"missing={r['missing']} extra={r['extra']} wrong={r['wrong_values']}"
                + (f" (does not report: {', '.join(r['unreported'])})" if r.get("unreported") else "")
                + ("" if r["ok"] else f" examples={json.dumps(r['examples'])}"))
    return all(r["ok"] for r in results), results


def write_expected(path, patterns, meta):
    """Write a file of expected patterns: meta data and the patterns sorted by their items."""
    rows = [dict(items=list(k), values=[round(x, 9) for x in v]) for k, v in sorted(patterns.items())]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(meta, n_patterns=len(rows), patterns=rows), separators=(",", ":")) + "\n")
