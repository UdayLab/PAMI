"""Assign every test of PAMI to one *data group*, the kind of database its algorithm mines.

The groups are the database kinds registered in ``tools/docs/families.py`` (transactional, temporal, geo, utility,
fuzzy, uncertain, sequence, graph, rules) plus ``general`` for tests of no single kind (input/output, utilities,
the shared infrastructure). The continuous-integration workflow runs one job per group, so that the jobs stay short
as PAMI grows; since every test is assigned exactly one group, the jobs together run every test.

A test is assigned, in this order of precedence, by

1. an explicit marker, ``@pytest.mark.pami_group("temporal")``;
2. the algorithm classes named in its name or parameters (``test_fix_TubeS_upperBound`` is an uncertain test,
   since TubeS belongs to ``uncertainFrequentPattern``), using an index of the public classes of every family;
3. the family folder of its file (``tests/periodicFrequentPattern/...``), including the aliases of folders whose
   names differ from the family;
4. the name of its file (``tests/regression/test_utility.py`` is a utility test);
5. otherwise ``general``.

A new family registered in ``families.py`` and a new algorithm in a family are picked up without changing this file
or the workflow. Run ``python tools/ci/testgroups.py`` to print the index, or ``pytest --collect-only --pami-groups``
to see how the tests are assigned.
"""

import ast
import difflib
import functools
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "docs"))
from families import DATABASES, FAMILIES  # noqa: E402

GENERAL = "general"
GROUPS = tuple(DATABASES) + (GENERAL,)

# Test folders whose names are not those of a family.
FOLDER_ALIASES = {
    "multipleMinimumFrequentPatterns": "multipleMinimumSupportBasedFrequentPattern",
    "sequentialPattren": "sequentialPattern",
    "weightedFrequentPatterns": "weightedFrequentPattern",
    "graphTransactionalCoveragePatterns": "graphTransactionalCoveragePattern",
}

# Names of test files (without "test_") that stand for a kind of database.
FILE_KINDS = {
    "frequent": "transactional", "transactional": "transactional", "periodic": "temporal", "temporal": "temporal",
    "geo": "geo", "fuzzy": "fuzzy", "utility": "utility", "uncertain": "uncertain", "sequential": "sequence",
    "graph": "graph",
}

_SKIP_DIRS = {"extras", "benchmark", "__pycache__"}

# Class and module names too generic to identify an algorithm when they occur in the name of a test.
_GENERIC = {"abstract", "basic", "Plus", "Dataset", "Element", "Edge", "Graph", "Node", "Tree", "Item", "Vertex",
            "Pattern", "Patterns", "Miner", "Gabstract", "DFSCode", "DfsCode", "DFSThread", "DfsThread",
            "ExtendedEdge", "FrequentSubgraph", "SparseTriangularMatrix", "confidence"}


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


@functools.lru_cache(maxsize=None)
def classIndex():
    """Map the name of every public class (and module) of a family to the set of database kinds it belongs to."""
    index = {}
    for family, (_title, kind, _definition) in FAMILIES.items():
        index.setdefault(family, set()).add(kind)
        folder = ROOT / "PAMI" / family
        if not folder.is_dir():
            continue
        for path in folder.rglob("*.py"):
            if _SKIP_DIRS & set(path.parts) or path.name.startswith("_"):
                continue
            names = {path.stem}
            try:
                tree = ast.parse(path.read_text(errors="ignore"))
            except SyntaxError:
                continue
            names |= {n.name for n in tree.body if isinstance(n, ast.ClassDef) and not n.name.startswith("_")}
            for name in names:
                if len(name) > 2 and name not in _GENERIC:
                    index.setdefault(name, set()).add(kind)
    return index


@functools.lru_cache(maxsize=None)
def folderKind(part):
    """The database kind of a test folder named like a family, or None."""
    family = FOLDER_ALIASES.get(part, part)
    if family in FAMILIES:
        return FAMILIES[family][1]
    match = difflib.get_close_matches(_norm(family), [_norm(f) for f in FAMILIES], n=1, cutoff=0.9)
    if match:
        return next(FAMILIES[f][1] for f in FAMILIES if _norm(f) == match[0])
    return None


def _tokens(text):
    return [t for t in re.split(r"[^A-Za-z0-9]+", text) if t]


def groupOf(relpath, testname, marker=None):
    """The data group of the test ``testname`` (its name with parameters) in the file ``relpath`` (under tests/)."""
    if marker:
        if marker not in GROUPS:
            raise ValueError(f"unknown pami_group {marker!r}; choose from {', '.join(GROUPS)}")
        return marker
    index = classIndex()
    for token in _tokens(testname):
        kinds = index.get(token)
        if kinds and len(kinds) == 1:
            return next(iter(kinds))
    parts = Path(relpath).parts
    for part in parts[:-1]:
        kind = folderKind(part)
        if kind:
            return kind
    stem = Path(relpath).stem
    stem = stem[5:] if stem.startswith("test_") else stem
    for token in _tokens(stem):
        if token in FILE_KINDS:
            return FILE_KINDS[token]
        kinds = index.get(token)
        if kinds and len(kinds) == 1:
            return next(iter(kinds))
    return GENERAL


if __name__ == "__main__":
    index = classIndex()
    for kind in GROUPS:
        names = sorted(n for n, k in index.items() if k == {kind})
        print(f"{kind:14s} {len(names):4d}  {' '.join(names[:12])}{' ...' if len(names) > 12 else ''}")
    ambiguous = sorted(n for n, k in index.items() if len(k) > 1)
    print(f"{'(several)':14s} {len(ambiguous):4d}  {' '.join(ambiguous)}")
