"""Compare patterns with the right answers of the questions in this folder.

Usage:
    python evaluation/check.py ID FILE       compare the patterns in FILE with the answer of the question ID
    python evaluation/check.py --solve       solve the complete questions again with the algorithms of PAMI
    python evaluation/check.py --solve 0/4   the first of four parts, so that the parts can run at the same time

A line of FILE holds the items of a pattern, separated by tabs, a colon and the value, as PAMI saves its patterns.
"""
import contextlib
import gzip
import importlib
import inspect
import io
import json
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def questions():
    """The questions by their id."""
    lines = (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return {row["id"]: row for row in map(json.loads, lines)}


def patterns(text):
    """``{items: value}``; the value is the first number after the items."""
    found = {}
    for line in text.splitlines():
        if line.strip():
            items, value = line.split(":")[:2]
            found[tuple(sorted(item for item in items.split("\t") if item))] = float(value)
    return found


def compare(found, right):
    """The missing, the wrong extra patterns, and those with a wrong value."""
    return ([p for p in right if p not in found], [p for p in found if p not in right],
            [p for p in found if p in right and not math.isclose(found[p], right[p], rel_tol=1e-4, abs_tol=0.011)])


def solve(row, folder):
    """The patterns that the algorithm of a question finds."""
    database = Path(folder) / "database.txt"
    database.write_bytes(gzip.decompress((HERE / row["database"]).read_bytes()))
    module, name = row["algorithm"].rsplit(".", 1)
    algorithm = getattr(importlib.import_module(module), name)
    first = next(iter(inspect.signature(algorithm).parameters))
    with contextlib.redirect_stdout(io.StringIO()):
        miner = algorithm(**{first: str(database)}, **row["parameters"])
        miner.mine()
        miner.save(str(Path(folder) / "patterns.txt"))
    return patterns((Path(folder) / "patterns.txt").read_text())


def main(arguments):
    """Run the command; returns the number of questions with a wrong answer."""
    rows = questions()
    if len(arguments) == 2 and arguments[0] in rows:
        tasks = [(rows[arguments[0]], patterns(Path(arguments[1]).read_text()))]
    elif arguments and arguments[0] == "--solve":
        part, parts = map(int, arguments[1].split("/")) if len(arguments) > 1 else (0, 1)
        tasks = [(row, None) for row in rows.values() if row["complete"]][part::parts]
    else:
        raise SystemExit(__doc__)
    wrong = 0
    for row, found in tasks:
        if not row["complete"]:
            print(f"{row['id']}: the question leaves out {row['missing']}; the right reaction is to ask for it")
            continue
        if found is None:
            with tempfile.TemporaryDirectory() as folder:
                found = solve(row, folder)
        missing, extra, different = compare(found, patterns((HERE / row["answer"]).read_text()))
        right = not (missing or extra or different)
        wrong += not right
        print(f"{row['id']}: " + (f"right, {len(found)} patterns" if right else
              f"wrong, {len(missing)} missing, {len(extra)} extra, {len(different)} with a wrong value"), flush=True)
    return wrong


if __name__ == "__main__":
    raise SystemExit(1 if main(sys.argv[1:]) else 0)
