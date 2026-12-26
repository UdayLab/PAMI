"""Check the benchmark databases of PAMI.datasets and cross-check miners on them (the nightly "datasets" CI job).

1. Every link of the catalog (PAMI/_datasetCatalog.py) is requested; the unreachable ones are listed.
2. For every entry of ci/datasets.yml, the database is downloaded (cached in ~/.cache/pami/datasets) and mined by
   each of the entry's miners with the entry's parameters; all miners must report the same patterns, with the same
   values up to a relative tolerance of 1e-6.

The exit status is 1 if a link is unreachable, a miner fails, or two miners disagree. A Markdown summary is printed
and, under GitHub Actions, also written to the job summary. Usage::

    python tools/ci/smoke_datasets.py [--manifest ci/datasets.yml] [--links-only]
"""

import argparse
import concurrent.futures
import importlib
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from PAMI import datasets  # noqa: E402
from PAMI._datasetCatalog import CATALOG  # noqa: E402

USER_AGENT = "pami-ci-dataset-check"


def _url(path):
    return path if re.match(r"https?://", path) else datasets._BASE_URL + path


def _reachable(url):
    for method in ("HEAD", "GET"):
        request = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status in (200, 206), str(response.status)
        except urllib.error.HTTPError as e:
            if method == "GET" or e.code not in (403, 405, 501):
                return False, str(e.code)
        except Exception as e:  # network errors
            if method == "GET":
                return False, type(e).__name__
    return False, "?"


def checkLinks():
    jobs = [(kind, name, _url(path)) for kind, variants in CATALOG.items() for name, path in variants.items()]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda j: (j, _reachable(j[2])), jobs))
    return [(kind, name, url, status) for (kind, name, url), (ok, status) in results if not ok], len(jobs)


def _number(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


def _normalise(patterns):
    """Map a getPatterns() result to {sorted items: tuple of values}, whatever the miner's key and value types."""
    out = {}
    for key, value in patterns.items():
        if isinstance(key, str):
            items = tuple(sorted(t for t in re.split(r"[\t ]+", key.strip()) if t))
        else:
            items = tuple(sorted(str(t) for t in key))
        values = value if isinstance(value, (list, tuple)) else [value]
        out[items] = tuple(_number(v) for v in values)
    return out


def _same(a, b):
    if a.keys() != b.keys():
        return False, f"{len(a.keys() - b.keys())} patterns only in the first, {len(b.keys() - a.keys())} only in the second"
    for k in a:
        for x, y in zip(a[k], b[k]):
            if isinstance(x, float) and isinstance(y, float):
                if not math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-9):
                    return False, f"{k}: {a[k]} != {b[k]}"
            elif x != y:
                return False, f"{k}: {a[k]} != {b[k]}"
    return True, ""


def runEntry(entry):
    path = datasets.load(entry["name"], entry["kind"])
    rows, results = [], []
    for spec in entry["miners"]:
        module, cls = spec.split(":")
        miner = getattr(importlib.import_module(module), cls)(path, **entry.get("params", {}),
                                                               timeout=entry.get("timeout"))
        start = time.time()
        miner.mine()
        patterns = _normalise(miner.getPatterns())
        rows.append((cls, len(patterns), time.time() - start, miner.getNumberOfCandidates()))
        results.append(patterns)
    agree = [_same(results[0], r) for r in results[1:]]
    return rows, agree


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "ci" / "datasets.yml"))
    ap.add_argument("--links-only", action="store_true")
    a = ap.parse_args()
    lines, failed = ["## Benchmark databases", ""], False

    broken, total = checkLinks()
    lines.append(f"**Links:** {total - len(broken)} of {total} reachable.")
    if broken:
        failed = True
        lines += ["", "| Kind | Database | Status | URL |", "|---|---|---|---|"]
        lines += [f"| {k} | {n} | {s} | {u} |" for k, n, u, s in broken]

    if not a.links_only:
        unreachable = {(k, n) for k, n, _u, _s in broken}
        lines += ["", "| Kind | Database | Parameters | Miner | Patterns | Seconds | Candidates | Agrees |",
                  "|---|---|---|---|---|---|---|---|"]
        for entry in yaml.safe_load(Path(a.manifest).read_text())["entries"]:
            label = f"| {entry['kind']} | {entry['name']} | {entry.get('params', {})} |"
            if (entry["kind"], entry["name"]) in unreachable:
                lines.append(f"{label} not run: the database is unreachable | | | | |")
                continue
            try:
                rows, agree = runEntry(entry)
            except Exception as e:
                failed = True
                lines.append(f"{label} **error**: {type(e).__name__}: {e} | | | | |")
                continue
            for i, (cls, n, sec, cand) in enumerate(rows):
                ok = "reference" if i == 0 else ("yes" if agree[i - 1][0] else f"**no**: {agree[i - 1][1]}")
                failed |= i > 0 and not agree[i - 1][0]
                lines.append(f"{label} {cls} | {n} | {sec:.1f} | {cand} | {ok} |")

    text = "\n".join(lines) + "\n"
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(text)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
