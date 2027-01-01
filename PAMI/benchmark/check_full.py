"""Optional, slow check of an algorithm on the full GEOPAM databases (not run by the workflow).

The file results/geopam_benchmark.jsonl records, for every run of PAMI's miners on the full GEOPAM databases, the number
of patterns and the number of patterns of every length. This program runs an algorithm on the same databases with the
same thresholds and compares both, which tests it at a scale that the small cases of the workflow cannot reach. Only
runs that finished within the limits are used, and only those whose result was confirmed by a second miner of the same
pattern type or by the reference miner (field "confirmedBy"), unless --unconfirmed is given.

The databases are those of the GEOPAM records on Zenodo; give their local paths in a JSON file:
  {"Wildfire": {"tr": ..., "te": ..., "ftr": ..., "fte": ..., "nb": ...}, "NDVI": {...}, ...}
(nb is the 80 km neighbourhood file, 500 km for ENSO, taken from the georeferenced zip files of the record).

Usage: python -m PAMI.benchmark.check_full ALGORITHM --sources sources.json [--type T] [--max-runtime 300] [--unconfirmed]
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402

RESULTS = c.HERE / "results" / "geopam_benchmark.jsonl"
FORM = {"frequent": "tr", "periodicFrequent": "te", "georeferencedFrequent": "tr", "georeferencedPeriodicFrequent": "te",
        "fuzzyFrequent": "ftr", "fuzzyPeriodicFrequent": "fte", "fuzzyGeoreferencedFrequent": "ftr",
        "fuzzyGeoreferencedPeriodicFrequent": "fte"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("algorithm")
    ap.add_argument("--sources", required=True)
    ap.add_argument("--type")
    ap.add_argument("--max-runtime", type=float, default=300, help="use the runs that took at most this long (s)")
    ap.add_argument("--unconfirmed", action="store_true")
    a = ap.parse_args()
    reg = c.load_registry()
    alg = a.algorithm if not a.algorithm.endswith(".py") else c.algorithms_in_file(Path(a.algorithm))[0]
    t = a.type or c.type_of_algorithm(reg, alg)
    if t not in FORM:
        raise SystemExit(f"no full-database results exist for the pattern type {t}")
    sources = json.load(open(a.sources, encoding='utf-8-sig'))
    runs = [json.loads(x) for x in open(RESULTS, encoding='utf-8-sig')]
    runs = [r for r in runs if r["type"] == t and r["status"] == "ok" and r["runtime"] <= a.max_runtime
            and (a.unconfirmed or r.get("confirmedBy")) and r["dataset"] in sources]
    seen, todo = set(), []
    for r in sorted(runs, key=lambda r: r["runtime"]):
        if (r["dataset"], r["minSup"]) not in seen:
            seen.add((r["dataset"], r["minSup"]))
            todo.append(r)
    if not todo:
        raise SystemExit("no usable run: give --sources for more records, a larger --max-runtime or --unconfirmed")
    cls = c.load_class(alg)
    failed = 0
    for r in todo:
        src = sources[r["dataset"]]
        files = {"database": src[FORM[t]]}
        if "neighbours" in r and r["neighbours"]:
            files["neighbours"] = src["nb"]
        params = {"minSup": r["minSup"]}
        if r.get("maxPer") is not None:
            params["maxPer"] = r["maxPer"]
        t0 = time.time()
        m = c.construct(cls, files, params, reg["types"][t].get("aliases"))
        m.mine()
        got = c.normalise(m.getPatterns(), 1)
        lengths = {str(k): v for k, v in sorted(Counter(len(p) for p in got).items())}
        ok = len(got) == r["patterns"] and lengths == {str(k): v for k, v in sorted((int(k), v) for k, v in
                                                                                        r["lengths"].items())}
        failed += not ok
        print(f"{r['dataset']:8s} minSup={r['minSup']:>7} {'ok  ' if ok else 'FAIL'} patterns={len(got)} "
              f"expected={r['patterns']} ({r['algorithm']}) lengths={lengths} {time.time() - t0:.0f} s", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
