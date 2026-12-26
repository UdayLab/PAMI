#!/usr/bin/env python3
"""Generate the API reference of PAMI (``finalSphinxDocs/api``) from the source tree.

    python tools/docs/generate_api.py

For every pattern family registered in ``families.py`` the program writes one page with the definition of the family
and, for each variant (basic, closed, maximal, top-k, CUDA, PySpark, ...), a summary table of its algorithms, as the
API reference of scikit-learn does. Sphinx's autosummary then generates one page per algorithm. The algorithms are found
by parsing the source files, without importing them: a public class is an algorithm if it defines a mining entry point
(``mine``, ``startMine``, ``Mine`` or ``run``) or if a base class of the same module or package does.

The program also writes ``api/extras.rst`` for the utility programs of ``PAMI.extras`` and ``api/datasets.rst``.
"""
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from families import DATABASES, FAMILIES, UNIMPORTABLE, VARIANTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "PAMI"
OUT = ROOT / "finalSphinxDocs" / "api"
ENTRY = {"mine", "startMine", "Mine", "run"}


def title(text, ch="="):
    return f"{text}\n{ch * len(text)}\n"


def _definesEntry(module, name):
    """True if the class ``name`` of the PAMI module ``module`` defines a mining entry point."""
    path = ROOT.joinpath(*module.split(".")).with_suffix(".py")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return False
    return any(isinstance(n, ast.ClassDef) and n.name == name and
               any(isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name in ENTRY for m in n.body)
               for n in tree.body)


def algorithms(path):
    """Return the public algorithm classes defined in ``path``."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return []
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    # public classes imported from another PAMI module: a subclass of one of them is an algorithm under a former name
    imported = {a.asname or a.name: n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.module
                and n.module.startswith("PAMI.") for a in n.names}

    def isAlgorithm(node, seen=()):
        if any(ast.unparse(b).split(".")[-1] == "Thread" for b in node.bases):   # worker threads of a miner
            return False
        if any(isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name in ENTRY for m in node.body):
            return True
        for b in node.bases:
            name = ast.unparse(b).split(".")[-1]
            if name.startswith("_") and name not in classes:   # abstract or shared bases such as _frequentPatterns
                return True
            if name in imported and name not in classes and imported[name].rsplit(".", 1)[-1] == name:
                return True                                     # e.g. class GFSP_Miner(GFSPminer)
            if name in imported and name not in classes and _definesEntry(imported[name], name):
                return True                                     # e.g. class FPGrowth(FrequentPatternMiner)
            if name in classes and name not in seen and isAlgorithm(classes[name], seen + (name,)):
                return True
        return False

    return [n for n in classes if not n.startswith("_") and isAlgorithm(classes[n])]


def modules(folder, recursive=False):
    files = folder.rglob("*.py") if recursive else folder.glob("*.py")
    for f in sorted(files, key=lambda p: str(p).lower()):
        if "__pycache__" in f.parts:
            continue
        if f.stem.startswith("_") or f.stem in ("abstract",) or "_old" in f.stem or " " in f.stem:
            continue
        if ".".join(f.relative_to(ROOT).with_suffix("").parts) in UNIMPORTABLE:
            continue
        yield f


def familyPage(name, spec):
    head, db, definition = spec
    folder = PKG / name
    variants = sorted([d for d in folder.iterdir() if d.is_dir() and any(d.glob("*.py"))
                       and not d.name.startswith("_")], key=lambda d: list(VARIANTS).index(d.name)
                      if d.name in VARIANTS else 99)
    groups = [(None, folder)] + [(d.name, d) for d in variants]
    body = [f".. _api-{name}:\n", title(head), f"``PAMI.{name}`` -- {DATABASES[db][0].lower()}.\n", definition, ""]
    count = 0
    for variant, d in groups:
        rows = []
        for f in modules(d, recursive=variant is not None):
            mod = ".".join(f.relative_to(ROOT).with_suffix("").parts)
            rows += [f"{mod}.{c}" for c in algorithms(f)]
        if not rows:
            continue
        count += len(rows)
        label = VARIANTS.get(variant, variant) if variant else "Algorithms"
        body += [title(label, "-"), f".. currentmodule:: PAMI.{name}" + (f".{variant}" if variant else ""), "",
                 ".. autosummary::", "   :toctree: generated", "   :template: autosummary/class.rst", "   :nosignatures:", ""]
        prefix = f"PAMI.{name}." + (f"{variant}." if variant else "")
        body += [f"   {r[len(prefix):]}" for r in rows] + [""]
    return "\n".join(body), count


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = [title("API reference"),
             "This reference lists every algorithm of PAMI, grouped by the kind of database it mines and then by the "
             "pattern family. All algorithms share the interface described in :doc:`../user_guide/miners`: construct a "
             "miner with the database and the user-specified thresholds, call ``mine()``, and read the patterns with "
             "``getPatterns()``, ``getPatternsAsDataFrame()`` or ``save()``.", ""]
    total = 0
    byDb = {}
    for name, spec in FAMILIES.items():
        page, n = familyPage(name, spec)
        (OUT / f"{name}.rst").write_text(page, encoding="utf-8")
        byDb.setdefault(spec[1], []).append((spec[0], name, n))
        total += n
    for db, (head, text) in DATABASES.items():
        if db not in byDb:
            continue
        index += [title(head, "-"), text, "", ".. list-table::", "   :widths: 60 40", "   :header-rows: 0", ""]
        for t, name, n in sorted(byDb[db]):
            index += [f"   * - :doc:`{t} <{name}>`", f"     - ``PAMI.{name}`` ({n} algorithm{'s' if n != 1 else ''})"]
        index += [""]
    index += [title("Datasets and utilities", "-"),
              ".. list-table::", "   :widths: 60 40", "", "   * - :doc:`Benchmark datasets <datasets>`",
              "     - ``PAMI.datasets``", "   * - :doc:`Utilities: conversion, statistics, generation, plots <extras>`",
              "     - ``PAMI.extras``", "",
              ".. toctree::", "   :hidden:", ""] + [f"   {n}" for n in FAMILIES] + ["   datasets", "   extras", ""]
    (OUT / "index.rst").write_text("\n".join(index), encoding="utf-8")
    (OUT / "datasets.rst").write_text(title("Benchmark datasets") + """
``PAMI.datasets`` downloads named benchmark databases once and returns the path of the local copy, so that an example
or an experiment does not have to manage files.

.. currentmodule:: PAMI.datasets

.. autosummary::
   :toctree: generated
   :nosignatures:

   available
   load
""", encoding="utf-8")
    extras = [title("Utilities (PAMI.extras)"),
              "Programs to convert data into PAMI databases, compute statistics of a database, generate synthetic "
              "databases, transform quantitative data into fuzzy databases, build neighbourhood files and plot results.",
              ""]
    for d in sorted((PKG / "extras").iterdir(), key=lambda p: p.name.lower()):
        if not d.is_dir() or d.name.startswith("_") or not (d / "__init__.py").exists():
            continue
        mods = [".".join(f.relative_to(ROOT).with_suffix("").parts) for f in modules(d)]
        if mods:
            extras += [title(d.name, "-"), ".. autosummary::", "   :toctree: generated", "   :template: autosummary/module.rst",
                       "   :nosignatures:", ""] + [f"   {m}" for m in mods] + [""]
    (OUT / "extras.rst").write_text("\n".join(extras), encoding="utf-8")
    print(f"wrote {len(FAMILIES)} family pages with {total} algorithms to {OUT}")
    for m, why in UNIMPORTABLE.items():
        print(f"  left out {m}: {why}")


if __name__ == "__main__":
    main()
