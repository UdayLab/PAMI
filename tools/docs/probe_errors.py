"""Measure how every registered PAMI algorithm reacts to invalid input, for the code documentation.

For every algorithm of the correctness benchmark (PAMI/benchmark/registry.json) the smallest case of its pattern type
is run with each threshold replaced by an invalid value (negative, zero, a fraction above 1, a non-numeric string and
None) and with a missing input file; the terminal interface is run with no arguments and with one argument. Each run
is a fresh Python process with a time limit. The result, one JSON object per algorithm, records the exception and its
message or that the value was accepted and how many patterns were returned.

Usage::

    python tools/docs/probe_errors.py [--out tools/docs/errorProbe.json] [--workers 8] [--timeout 60] [algorithm ...]
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "PAMI" / "benchmark"))
sys.path.insert(0, str(REPO))
import _common as c  # noqa: E402

INVALID = [("negative", -1), ("zero", 0), ("fraction above 1", 1.5), ("non-numeric string", "abc"), ("None", None)]
NOT_THRESHOLDS = {"sep", "k", "numRegions", "nFile", "iFile", "outFile"}

CHILD = r"""
import json, sys
sys.path.insert(0, {benchmark!r}); sys.path.insert(0, {repo!r})
import contextlib, io
import _common as c
case = {case!r}
params = json.loads({params!r})
missing = {missing!r}
try:
    cls = c.load_class({algorithm!r})
    with contextlib.redirect_stdout(io.StringIO()):
        with c.CaseFiles(case) as files:
            if missing:
                files = dict(files, database="no_such_database.txt")
            miner = c.construct(cls, files, params, {aliases!r})
            miner.mine()
            patterns = miner.getPatterns()
    print("@@" + json.dumps({{"outcome": "accepted", "patterns": len(patterns)}}))
except BaseException as error:
    print("@@" + json.dumps({{"outcome": "raised", "error": type(error).__name__,
                             "message": str(error).splitlines()[0][:200] if str(error) else ""}}))
"""


def _child(code, timeout, args=None):
    env = dict(os.environ, PYTHONPATH=str(REPO))
    command = [sys.executable, "-c", code] if args is None else [sys.executable, "-m", *args]
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout, cwd=REPO, env=env)
    except subprocess.TimeoutExpired:
        return None


def _run(algorithm, case, params, aliases, timeout, missing=False):
    process = _child(CHILD.format(benchmark=str(REPO / "PAMI" / "benchmark"), repo=str(REPO), case=case,
                                  params=json.dumps(params), missing=missing, algorithm=algorithm,
                                  aliases=aliases), timeout)
    if process is None:
        return {"outcome": "timeout", "seconds": timeout}
    marked = [line for line in process.stdout.splitlines() if line.startswith("@@")]
    if marked:
        return json.loads(marked[-1][2:])
    return {"outcome": "crashed", "message": (process.stderr.strip().splitlines() or [""])[-1][:200]}


def _terminal(module, timeout):
    found = {}
    for label, args in (("no arguments", []), ("one argument", ["input.txt"])):
        process = _child(None, timeout, [module, *args])
        if process is None:
            found[label] = {"outcome": "timeout"}
            continue
        text = (process.stdout + process.stderr).strip()
        found[label] = {"exitCode": process.returncode, "output": text[-600:]}
    return found


def smallestCase(cases):
    def size(case):
        path = c.DATA / case["database"]
        return path.stat().st_size if path.exists() else float("inf")
    return min(cases, key=size)


def probe(algorithm, typeName, registry, timeout):
    spec = registry["types"][typeName]
    case = smallestCase(spec["cases"])
    aliases = spec.get("aliases", {})
    params = {key: value for key, value in case["params"].items()}
    result = {"algorithm": algorithm, "type": typeName, "case": case["name"], "params": params,
              "valid": _run(algorithm, case, params, aliases, timeout), "invalid": {},
              "missingFile": _run(algorithm, case, params, aliases, timeout, missing=True),
              "terminal": _terminal(algorithm.rsplit(".", 1)[0], timeout)}
    for name in params:
        if name in NOT_THRESHOLDS:
            continue
        result["invalid"][name] = {label: _run(algorithm, case, dict(params, **{name: value}), aliases, timeout)
                                   for label, value in INVALID}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("algorithms", nargs="*")
    parser.add_argument("--out", default=str(REPO / "tools" / "docs" / "errorProbe.json"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args(argv)
    registry = c.load_registry()
    algorithms = c.registered_algorithms(registry)
    selected = args.algorithms or sorted(algorithms)
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda a: probe(a, algorithms[a], registry, args.timeout), selected))
    Path(args.out).write_text(json.dumps(results, indent=1))
    accepted = sum(1 for r in results for v in r["invalid"].values() for o in v.values() if o["outcome"] == "accepted")
    total = sum(len(v) for r in results for v in r["invalid"].values())
    print(f"{len(results)} algorithms; {accepted} of {total} invalid thresholds were accepted without an error")


if __name__ == "__main__":
    main()
