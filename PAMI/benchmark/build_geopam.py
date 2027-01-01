"""Build the GEOPAM test cases of the benchmark (maintainers only; contributors never need to run this).

The cases are the first 200 and the first 400 transactions of the GEOPAM records (R. U. Kiran, "Georeferenced
Earth-Observation Databases for Benchmarking Pattern Mining Algorithms", Zenodo DOIs listed in data/geopam/README.md).
For each sample, the thresholds are chosen as in the GEOPAM article: minSup is the support of the item of rank 12 (rank
20 for 400 transactions), the fuzzy minSup is the corresponding rank of the largest fuzzy support of a cell, and maxPer is
the median periodicity of the frequent items. The expected patterns of the eight pattern types are computed by the
brute-force miner of reference.py, which was written from the definitions and independently of PAMI.

To keep the repository small, every sample is reduced: an item is kept if its support is at least ``--keep`` times the
minSup (a cell of a fuzzy database is kept with all its labels if its largest fuzzy support is), and the neighbourhood
file is restricted to the kept cells. Since every item of a pattern has at least the support of the pattern, and no
smaller periodicity, the reduction cannot remove a pattern; it keeps the items below the threshold that an algorithm must
prune. The program verifies this by mining every sample before and after the reduction and stops if the results differ.
A transaction that would become empty keeps its most frequent item, since PAMI cannot read an empty line, and the
timestamps are unchanged, so that the periods are those of the original sample.

Usage: python build_geopam.py sources.json [--keep 0.25]
where sources.json maps every record to its files: {"Wildfire": {"tr": ..., "te": ..., "ftr": ..., "fte": ...,
"nb": ..., "nbDistance": "80 km", "doi": ...}, ...}"""
import argparse
import gzip
import itertools
import json
from collections import Counter

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402
import reference as ref  # noqa: E402

SIZES = ((200, 12), (400, 20))
TYPES = {  # pattern type: (database form, neighbours, maxPer, fuzzy, values)
    "frequent": ("tr", False, False, False, ["support"]),
    "periodicFrequent": ("te", False, True, False, ["support", "periodicity"]),
    "georeferencedFrequent": ("tr", True, False, False, ["support"]),
    "georeferencedPeriodicFrequent": ("te", True, True, False, ["support", "periodicity"]),
    "fuzzyFrequent": ("ftr", False, False, True, ["support"]),
    "fuzzyPeriodicFrequent": ("fte", False, True, True, ["support", "periodicity"]),
    "fuzzyGeoreferencedFrequent": ("ftr", True, False, True, ["support"]),
    "fuzzyGeoreferencedPeriodicFrequent": ("fte", True, True, True, ["support", "periodicity"]),
}


def head(path, n):
    with open(path, encoding='utf-8-sig') as f:
        return list(itertools.islice(f, n))


def kth(values, k):
    v = sorted(values, reverse=True)
    return v[min(k, len(v)) - 1]


def parse_crisp(lines, temporal):
    return [(int(f[0]) if temporal else n, f[1:] if temporal else f)
            for n, f in enumerate(([x for x in line.rstrip("\n").split("\t") if x] for line in lines), 1)]


def parse_fuzzy(lines, temporal):
    out = []
    for n, l in enumerate(lines, 1):
        names, values = l.rstrip("\n").split(":")
        names = [x for x in names.split("\t") if x]
        ts = int(names[0]) if temporal else n
        out.append((ts, list(zip(names[1:] if temporal else names, values_raw(values)))))
    return out


def values_raw(values):
    return [x for x in values.split("\t") if x]


def reduce_crisp(lines, temporal, keep):
    rows = parse_crisp(lines, temporal)
    cnt = Counter(i for _, t in rows for i in t)
    out = []
    for ts, t in rows:
        k = [i for i in t if keep(i, cnt)] or [max(t, key=lambda i: cnt[i])]
        out.append(("\t".join([str(ts)] + k) if temporal else "\t".join(k)) + "\n")
    return out


def reduce_fuzzy(lines, temporal, keep_cell):
    rows = parse_fuzzy(lines, temporal)
    out = []
    for ts, t in rows:
        k = [(i, v) for i, v in t if keep_cell(ref.base(i))] or [max(t, key=lambda x: float(x[1]))]
        names = "\t".join(([str(ts)] if temporal else []) + [i for i, _ in k])
        out.append(names + ":" + "\t".join(v for _, v in k) + "\n")
    return out


def inside(item, box):
    lon, lat = map(float, ref.base(item)[6:-1].split())
    return box[0] <= lon <= box[2] and box[1] <= lat <= box[3]


def crop(raw, box):
    """Keep only the cells inside box = [lon_min, lat_min, lon_max, lat_max], for records too dense to reduce enough.
    The cropped sample is a database of its own; its thresholds are computed from it. A line without a cell in the box is
    dropped from all four forms, so that the forms stay aligned."""
    crisp = {k: parse_crisp(raw[k], k == "te") for k in ("tr", "te")}
    fuzzy = {k: parse_fuzzy(raw[k], k == "fte") for k in ("ftr", "fte")}
    out = {k: [] for k in raw}
    for j in range(len(raw["te"])):
        rows = {k: crisp[k][j] for k in crisp} | {k: fuzzy[k][j] for k in fuzzy}
        ts = rows["te"][0]
        kept = {k: [i for i in rows[k][1] if inside(i, box)] for k in crisp}
        kept |= {k: [(i, v) for i, v in rows[k][1] if inside(i, box)] for k in fuzzy}
        if not kept["te"]:
            continue
        out["tr"].append("\t".join(kept["tr"]) + "\n")
        out["te"].append("\t".join([str(ts)] + kept["te"]) + "\n")
        for k in fuzzy:
            names = ([str(ts)] if k == "fte" else []) + [i for i, _ in kept[k]]
            out[k].append("\t".join(names) + ":" + "\t".join(v for _, v in kept[k]) + "\n")
    return out


def gz_write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", compresslevel=9) as f:       # mtime=0 is not exposed by gzip.open; content is what matters
        f.writelines(lines)


def mine_lines(lines, form, ms, mp, nb, fz):
    temporal = form.endswith("te")
    db = (ref.read_fuzzy_lines if fz else ref.read_crisp_lines)(lines, temporal)
    return ref.mine(db, ms, mp, nb, fz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources")
    ap.add_argument("--keep", type=float, default=0.25)
    ap.add_argument("--records", nargs="*", help="rebuild only these records and keep the other cases")
    a = ap.parse_args()
    sources = json.load(open(a.sources, encoding='utf-8-sig'))
    if a.records:
        sources = {k: v for k, v in sources.items() if k in a.records}
    reg = c.load_registry()
    for t in TYPES:
        reg["types"][t]["cases"] = [x for x in reg["types"][t]["cases"]
                                    if not any(x["name"].startswith(f"geopam/{r}_") for r in sources)]
    for name, src in sources.items():
        nb_full = ref.read_neighbours(src["nb"])
        for n, rank in SIZES:
            raw = {k: head(src[k], n) for k in ("tr", "te", "ftr", "fte")}
            if src.get("bbox"):
                raw = crop(raw, src["bbox"])
            crisp = parse_crisp(raw["te"], True)
            ts_max = max(t for t, _ in crisp)
            cnt = Counter(i for _, t in crisp for i in t)
            ms = int(kth(cnt.values(), rank))
            tot = Counter()
            for _, t in parse_fuzzy(raw["fte"], True):
                for i, v in t:
                    tot[i] += float(v)
            best = {}
            for i, s in tot.items():
                best[ref.base(i)] = max(best.get(ref.base(i), 0), s)
            fms = int(kth(best.values(), rank))
            tids = {}
            for ts, t in crisp:
                for i in t:
                    tids.setdefault(i, []).append(ts)
            pers = sorted(ref.periodicity(v, ts_max) for i, v in tids.items() if cnt[i] >= ms)
            mp = int(pers[len(pers) // 2])
            red = {
                "tr": reduce_crisp(raw["tr"], False, lambda i, k: k[i] >= a.keep * ms),
                "te": reduce_crisp(raw["te"], True, lambda i, k: k[i] >= a.keep * ms),
                "ftr": reduce_fuzzy(raw["ftr"], False, lambda b: best.get(b, 0) >= a.keep * fms),
                "fte": reduce_fuzzy(raw["fte"], True, lambda b: best.get(b, 0) >= a.keep * fms),
            }
            cells = set()
            for k in ("tr", "te"):
                cells |= {i for _, t in parse_crisp(red[k], k == "te") for i in t}
            for k in ("ftr", "fte"):
                cells |= {ref.base(i) for _, t in parse_fuzzy(red[k], k == "fte") for i, _ in t}
            nb = {i: nb_full.get(i, set()) & cells for i in cells}
            nb_lines = ["\t".join([i] + sorted(nb[i])) + "\n" for i in sorted(cells)]
            stem = f"geopam/{name}_n{n}"
            for k, lines in red.items():
                gz_write(c.DATA / f"{stem}_{k}.txt.gz", lines)
            gz_write(c.DATA / f"{stem}_neighbours.txt.gz", nb_lines)
            params = dict(n=n, minSup=ms, fuzzyMinSup=fms, maxPer=mp, ts_max=ts_max)
            sizes = {k: len({i for line in v for i in line.split(":")[0].split("\t")[1:]}) for k, v in red.items()}
            print(name, n, params, sizes, flush=True)
            for t, (form, spatial, periodic, fz, values) in TYPES.items():
                full = mine_lines(raw[form], form, fms if fz else ms, mp if periodic else None,
                                  nb_full if spatial else None, fz)
                small = mine_lines(red[form], form, fms if fz else ms, mp if periodic else None,
                                   nb if spatial else None, fz)
                if full != small:
                    raise SystemExit(f"{name} n={n} {t}: the reduction changed the patterns; use a smaller --keep")
                pats = {tuple(sorted(p)): ([s, per] if periodic else [s]) for p, (s, per) in small.items()}
                case_params = dict(minSup=fms if fz else ms)
                if periodic:
                    case_params["maxPer"] = mp
                case = dict(name=f"{stem}", database=f"{stem}_{form}.txt.gz", params=case_params,
                            expected=f"{t}/{stem.split('/')[1]}.json")
                if spatial:
                    case["neighbours"] = f"{stem}_neighbours.txt.gz"
                c.write_expected(c.EXPECTED / case["expected"], pats, dict(
                    type=t, case=case["name"], params=case_params, values=values,
                    source="reference.py (brute force, independent of PAMI)", record=name, doi=src.get("doi"),
                    transactions=n, keep=a.keep, bbox=src.get("bbox"),
                    neighbourDistance=src.get("nbDistance") if spatial else None))
                reg["types"][t]["cases"].append(case)
                print(f"   {t:36s} {len(pats):6d} patterns", flush=True)
    c.save_registry(reg)


if __name__ == "__main__":
    main()
