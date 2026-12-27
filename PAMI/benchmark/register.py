"""Register a new pattern type in the correctness benchmark, with its test cases and expected results.

Use this when an algorithm mines a pattern type for which no benchmark exists. The expected results are computed by
one of two sources, which the registry records as the provenance of the type:

  --reference module:function   a reference implementation, preferably a brute-force miner written from the definitions
                                and independently of the algorithm (see reference.py); the algorithm is then checked
                                against it, and registration stops if they disagree;
  --from-algorithm              the algorithm itself; its results are recorded as *unverified* and become the reference
                                that every later algorithm of the type must reproduce.

The cases are either the GEOPAM samples of one database form (--geopam tr|te|ftr|fte, with --neighbours and --periodic
when the type needs a neighbourhood file and maxPer), whose thresholds are those of the existing cases, or databases of
your own (--case, repeated). Every database must be small enough to be mined in seconds; compress it with gzip.

Examples
  python -m PAMI.benchmark.register --type multipleFuzzyFrequent \\
      --algorithms PAMI.fuzzyFrequentPattern.basic.MFFIMiner.MFFIMiner --values support --geopam ftr \\
      --reference reference:multiple_fuzzy_frequent \\
      --description "Fuzzy frequent patterns over every linguistic label of an item (MFFI-Miner)"

  python -m PAMI.benchmark.register --type highUtility --packages PAMI/highUtilityPattern/basic \\
      --algorithm PAMI.highUtilityPattern.basic.EFIM.EFIM --values utility --from-algorithm \\
      --case name=retail,database=my_data/retail_utility.txt.gz,minUtil=30000 \\
      --description "High-utility itemsets"
"""
import argparse
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402


def number(v):
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def own_case(spec, type_name):
    """--case name=...,database=...[,neighbours=...],param=value,... -> a case; the files are copied to data/<type>/."""
    fields = dict(x.split("=", 1) for x in spec.split(","))
    name = fields.pop("name")
    case = dict(name=f"{type_name}/{name}", params={})
    for role in ("database", "neighbours"):
        if role in fields:
            src = Path(fields.pop(role))
            if not src.exists():
                raise SystemExit(f"{src} does not exist")
            dst = c.DATA / type_name / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            case[role] = str(dst.relative_to(c.DATA))
    case["params"] = {k: number(v) for k, v in fields.items()}
    case["expected"] = f"{type_name}/{name}.json"
    return case


def geopam_cases(reg, form, neighbours, periodic):
    """Cases on the GEOPAM samples of one database form, with the thresholds of the existing GEOPAM cases."""
    fuzzy = form.startswith("f")
    out = []
    for path in sorted((c.EXPECTED / ("fuzzyFrequent" if fuzzy else "frequent")).glob("*.json")):
        meta = json.loads(path.read_text())
        stem = meta["case"]
        params = dict(minSup=meta["params"]["minSup"])
        if periodic:
            per = json.loads((c.EXPECTED / ("fuzzyPeriodicFrequent" if fuzzy else "periodicFrequent") /
                              path.name).read_text())
            params["maxPer"] = per["params"]["maxPer"]
        case = dict(name=stem, database=f"{stem}_{form}.txt.gz", params=params)
        if neighbours:
            case["neighbours"] = f"{stem}_neighbours.txt.gz"
        out.append(case)
    return out


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=c.REPO).stdout.strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--type", required=True, help="name of the new pattern type (camelCase, e.g. highUtility)")
    ap.add_argument("--description", required=True)
    ap.add_argument("--packages", nargs="*", default=[], help="packages whose algorithms mine this type")
    ap.add_argument("--algorithms", nargs="*", default=[], help="algorithms that mine this type (qualified names)")
    ap.add_argument("--algorithm", help="the algorithm to check (and, with --from-algorithm, the source of the results)")
    ap.add_argument("--values", nargs="+", required=True, help="values of a pattern, in the order the miners report them")
    ap.add_argument("--required-values", type=int, default=1, help="how many of the values every miner must report")
    ap.add_argument("--aliases", nargs="*", default=[], help="constructor parameter=case parameter, for a constructor whose parameter has another name than the case "
                    "parameter; the canonical names (PAMI._parameterNames) need none")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--reference", help="module:function computing the expected patterns (module in PAMI/benchmark/)")
    src.add_argument("--from-algorithm", action="store_true")
    ap.add_argument("--geopam", choices=("tr", "te", "ftr", "fte"))
    ap.add_argument("--neighbours", action="store_true")
    ap.add_argument("--periodic", action="store_true")
    ap.add_argument("--case", action="append", default=[], help="name=...,database=...[,neighbours=...],param=value,...")
    ap.add_argument("--replace", action="store_true", help="replace an existing type of the same name")
    a = ap.parse_args()

    reg = c.load_registry()
    if a.type in reg["types"] and not a.replace:
        raise SystemExit(f"the pattern type {a.type} exists; its expected results can only be replaced with --replace, "
                         "which a maintainer must approve")
    for p in a.packages:
        other = c.type_of_package(reg, p)
        if other and other != a.type:
            raise SystemExit(f"{p} already belongs to the pattern type {other}; list the algorithms with --algorithms "
                             f"and exclude them from {other} instead")
    algorithm = a.algorithm or (a.algorithms[0] if a.algorithms else None)
    if algorithm is None:
        found = [x for p in a.packages for x in c.algorithms_in_package(p)]
        algorithm = found[0] if found else None
    if algorithm is None:
        raise SystemExit("give the algorithm with --algorithm")
    cases = (geopam_cases(reg, a.geopam, a.neighbours, a.periodic) if a.geopam else []) + \
        [own_case(s, a.type) for s in a.case]
    if not cases:
        raise SystemExit("give the cases with --geopam or --case")
    for case in cases:
        case["expected"] = case.get("expected") or f"{a.type}/{case['name'].split('/')[-1]}.json"

    aliases = dict(x.split("=", 1) for x in a.aliases)
    if a.reference:
        module, func = a.reference.split(":")
        ref = getattr(importlib.import_module(module), func)
        provenance = f"reference {a.reference} (independent of the algorithms)"
    else:
        provenance = f"results of {algorithm} at commit {git_commit()} (unverified: no independent reference)"
    for case in cases:
        if a.reference:
            with c.CaseFiles(case) as files:
                pats = {tuple(k): list(v) for k, v in ref(files, case["params"]).items()}
        else:
            pats = c.normalise(c.mine(algorithm, case, aliases=aliases), len(a.values))
        c.write_expected(c.EXPECTED / case["expected"], pats, dict(
            type=a.type, case=case["name"], params=case["params"], values=a.values, source=provenance))
        print(f"{case['name']:28s} {len(pats):6d} expected patterns")

    reg["types"][a.type] = dict(
        description=a.description, packages=a.packages, algorithms=a.algorithms, values=a.values,
        requiredValues=a.required_values, aliases=aliases, exclude={}, knownFailures={}, provenance=provenance,
        verified=bool(a.reference), cases=cases)
    c.save_registry(reg)
    print(f"registered {a.type}; checking {algorithm}")
    ok, _ = c.check_algorithm(algorithm, a.type, reg)
    if not ok:
        raise SystemExit(f"{algorithm} does not reproduce the expected results of {a.type}: fix the algorithm or the "
                         "reference before committing")
    print("done: commit PAMI/benchmark/registry.json, PAMI/benchmark/expected/ and PAMI/benchmark/data/ with your algorithm")


if __name__ == "__main__":
    main()
