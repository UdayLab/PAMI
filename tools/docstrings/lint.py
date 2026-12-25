#!/usr/bin/env python3
"""Report which public algorithms of PAMI follow the docstring template.

    python tools/docstrings/lint.py [--family frequentPattern] [--details] [--strict]

For each public algorithm (as found by ``tools/docs/generate_api.py``) the program checks the sections of the template of
``finalSphinxDocs/contributing/docstrings.rst``: a summary line ending with a full stop, an extended summary, and the
sections Parameters, Attributes, See Also, Notes, How it works (with numbered steps), References and Examples, in
this order, that every argument of the constructor is documented,
that the example is a doctest, and that the standard methods have docstrings. It prints a table per family and, with
``--details``, the problems of every class. ``--strict`` exits with status 1 if any algorithm does not comply.
"""
import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "docs"))
from families import FAMILIES  # noqa: E402
from generate_api import algorithms, modules  # noqa: E402

SECTIONS = ["Parameters", "Attributes", "See Also", "Notes", "How it works", "References", "Examples"]
METHODS = ["mine", "getPatterns", "getPatternsAsDataFrame", "save", "getMemoryUSS", "getMemoryRSS", "getRuntime"]


def sections(doc):
    return {m.group(1) for m in re.finditer(r"^([A-Z][A-Za-z ]+)\n-{3,}\s*$", doc, re.M)}


def check(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    doc = ast.get_docstring(cls) or ""
    problems = []
    lines = doc.strip().splitlines()
    if not lines or not lines[0].strip().endswith("."):
        problems.append("summary line")
    elif len(lines) < 3 or lines[1].strip():
        problems.append("extended summary")
    have = sections(doc)
    problems += [f"section {s}" for s in SECTIONS if s not in have]
    # the sections appear in the order of the template, which is also the order of the right panel
    found = [m.group(1) for m in re.finditer(r"^([A-Z][A-Za-z ]+)\n-{3,}\s*$", doc, re.M) if m.group(1) in SECTIONS]
    if found != sorted(found, key=SECTIONS.index):
        problems.append("order of the sections")
    if "How it works" in have:
        steps = re.split(r"^[A-Z][A-Za-z ]+\n-{3,}\s*$", doc.split("How it works\n------------", 1)[1], 1, flags=re.M)[0]
        if not re.search(r"^\s*1\. ", steps, re.M):
            problems.append("steps of How it works")
    if "Examples" in have and ">>>" not in doc.split("Examples\n--------", 1)[-1]:
        problems.append("doctest example")
    init = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    if init is not None and "Parameters" in have:
        params = doc.split("Parameters\n----------", 1)[1]
        for a in [a.arg for a in init.args.args[1:]] + ["timeout", "memoryLimitMB"]:
            if not re.search(rf"^{re.escape(a.lstrip('_'))}\s*:", params, re.M) and \
                    not re.search(rf"^{re.escape(a)}\s*:", params, re.M):
                problems.append(f"parameter {a}")
    fns = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    for m in METHODS:
        if m in fns and not ast.get_docstring(fns[m]):
            problems.append(f"method {m}")
        elif m in fns and m in ("getPatterns", "getPatternsAsDataFrame") and "Returns" not in (ast.get_docstring(fns[m]) or ""):
            problems.append(f"Returns of {m}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family")
    ap.add_argument("--details", action="store_true")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    total = ok = 0
    print(f"{'family':48s} {'algorithms':>10s} {'compliant':>10s}")
    for fam in FAMILIES:
        if a.family and fam != a.family:
            continue
        folder = ROOT / "PAMI" / fam
        rows = []
        for d in [folder] + sorted(p for p in folder.iterdir() if p.is_dir()):
            for f in modules(d, recursive=d != folder):
                for c in algorithms(f):
                    rows.append((f, c, check(f, c)))
        good = sum(1 for r in rows if not r[2])
        total += len(rows); ok += good
        print(f"{fam:48s} {len(rows):10d} {good:10d}")
        if a.details:
            for f, c, p in rows:
                if p:
                    print(f"    {f.relative_to(ROOT)}:{c}: missing {', '.join(p)}")
    print(f"{'total':48s} {total:10d} {ok:10d}")
    if a.strict and ok < total:
        sys.exit(1)


if __name__ == "__main__":
    main()
