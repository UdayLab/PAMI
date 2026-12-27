# PAMI correctness benchmark

Every algorithm in PAMI must return the **complete and correct** set of patterns of its pattern type. This folder holds
the reference results against which that is checked, and the GitHub workflow
[`correctness-benchmark.yml`](../../.github/workflows/correctness-benchmark.yml) runs the check on every pull request. A pull
request that adds or changes an algorithm can be merged only if the algorithm reproduces the expected results.

| File | Content |
|---|---|
| `registry.json` | the registered pattern types: their packages, the values compared (support, periodicity, ...), the test cases, known failures and the provenance of the expected results |
| `expected/<type>/<case>.json` | the expected patterns of every case, with their values |
| `data/` | the test databases (gzip-compressed); `data/geopam/` are samples of the GEOPAM databases |
| `check.py` | checks algorithms against the expected results |
| `register.py` | registers a new pattern type with its cases and expected results |
| `reference.py` | brute-force reference miner, written from the definitions and independently of PAMI |
| `build_geopam.py` | rebuilds the GEOPAM cases from the GEOPAM records (maintainers only) |
| `results/` | runtime, memory and number of patterns of PAMI's miners on the full GEOPAM databases |

## What is checked

A **pattern type** is, for example, `frequent`, `periodicFrequent` or `fuzzyGeoreferencedPeriodicFrequent`. Every
algorithm in one of the packages of a type (for example `PAMI/frequentPattern/basic`), or listed explicitly for the type,
is run on every **case** of that type: a database, its neighbourhood file if the type needs one, and the thresholds. The
algorithm passes a case if it returns exactly the expected patterns, none missing and none extra, and if each value it
reports (support, and periodicity where reported) equals the expected one; real-valued supports are compared with a
relative tolerance of 10⁻⁶. An error, or more than 15 minutes for all cases, is a failure.

The 12 GEOPAM cases of each of the nine registered types are the first 200 and 400 transactions of the six GEOPAM records
(wildfires, vegetation stress, aerosol optical depth, drought, rainfall over Japan and sea-surface temperature anomalies),
with thresholds set as in the GEOPAM article: minSup is the support of the item of rank 12 (rank 20 for 400 transactions)
and maxPer is the median periodicity of the frequent items. Their expected results were computed by `reference.py`. To
keep the repository small, items whose support is below half of minSup were removed; since every item of a pattern has
at least the support of the pattern, this removes no pattern, which `build_geopam.py` verifies, and the items between
half of minSup and minSup remain, so that an algorithm must still prune them. Drought, a dense record, is restricted to
the cells between 0° and 40° E and 35° and 70° N.

| Pattern type | Packages | Algorithms that pass |
|---|---|---|
| frequent | `frequentPattern/basic` | Apriori, Aprioribitset, ECLAT, ECLATbitset, ECLATDiffset, FPGrowth |
| periodicFrequent | `periodicFrequentPattern/basic` | PFECLAT, PFPGrowth, PFPGrowthPlus, PFPMC, PSGrowth |
| georeferencedFrequent | `georeferencedFrequentPattern/basic` | FSPGrowth, GeoBitGrowth, GFPBitDFS, GFPBitDFSPlus, GFPCBitDFS, GFPCBitDFSPlus, GFPGrowthLocal, GFPTidDFS, GFPTidDFSPlus, PGeoBitGrowth, SpatialECLAT |
| georeferencedPeriodicFrequent | `geoReferencedPeriodicFrequentPattern/basic` | GPFPMiner |
| fuzzyFrequent | `fuzzyFrequentPattern/basic` | FFIMiner |
| multipleFuzzyFrequent | MFFIMiner (listed explicitly) | MFFIMiner |
| fuzzyPeriodicFrequent | `fuzzyPeriodicFrequentPattern/basic` | FPFPMiner |
| fuzzyGeoreferencedFrequent | `fuzzyGeoreferencedFrequentPattern/basic` | FFSPMiner |
| fuzzyGeoreferencedPeriodicFrequent | `fuzzyGeoreferencedPeriodicFrequentPattern/basic` | FGPFPMiner (it does not report periodicities, so only its patterns and supports are checked) |

The **known failures** of a type are listed with their reasons in `registry.json` (the legacy `*_old` copies, and
`parallelPFPGrowth`, which reads only integer items). A change that only affects them through a shared module is
reported but does not block a pull request; a change to their own file must make them pass.

## Checking your algorithm

```bash
pip install -e ".[fast]"
python -m PAMI.benchmark.check PAMI/frequentPattern/basic/MyMiner.py          # one algorithm, by file or class name
python -m PAMI.benchmark.check --changed origin/main                          # what the workflow checks for your branch
python -m PAMI.benchmark.check --all                                          # every registered algorithm
```

The constructor of an algorithm receives the case parameters by name: `iFile` (the database), `nFile` (the
neighbourhood file), `minSup`, `maxPer` and `sep` (a tab), which are the canonical parameter names of every PAMI
algorithm (see "Names of parameters" in the user guide). A case parameter given by a deprecated name, such as `period`,
is passed by its canonical name, `maxPer`; a type may still map other names in `aliases`. `getPatterns()` must return a dictionary from patterns (a tuple of items or a string of
items separated by tabs or spaces) to the support, or to a list of the values of the type in the order of `values`.

## Checking an installed PAMI

The benchmark is part of the PAMI package, so that the algorithms of an installed PAMI can be checked without the
repository:

```
pip install pami
python -m PAMI.benchmark.check PAMI.frequentPattern.basic.FPGrowth.FPGrowth   # one algorithm
python -m PAMI.benchmark.check --all                                         # every registered algorithm
```

`--changed` needs the git repository, and new pattern types are registered in the repository (see below), not in an
installed copy.

## How a pull request is checked

The workflow runs `check.py --changed origin/main`, which selects the algorithms as follows.

1. An algorithm whose own file the pull request adds or modifies must pass, even if it is a known failure.
2. An algorithm that imports a changed module (an abstract class, `PAMI/_databaseIO.py`, ...) must pass, unless it is a
   known failure, which is only reported.
3. A new algorithm in a package that no pattern type covers fails the check, with a request to register its pattern
   type (next section).
4. A change of `PAMI/benchmark/` checks every registered algorithm, and a change of the expected results or of the registry
   is flagged for the review of a maintainer (see `.github/CODEOWNERS`).

The results appear in the summary of the workflow run, and the details are kept as the artifact `benchmark-results`.

## A new pattern type

If your algorithm mines a pattern type for which no benchmark exists, register the type in the same pull request:

```bash
python -m PAMI.benchmark.register --type highUtility --description "High-utility itemsets" \
    --packages PAMI/highUtilityPattern/basic --algorithm PAMI.highUtilityPattern.basic.EFIM.EFIM \
    --values utility --case name=retail,database=path/to/retail_sample.txt.gz,minUtil=30000 \
    --reference my_reference:high_utility          # or --from-algorithm
```

* `--case` adds a database of your own (repeat it for several databases); it is copied to `data/<type>/`. Use small
  databases that are mined in seconds, but large enough that the thresholds prune items and longer patterns exist. If
  the type reads one of the GEOPAM forms, use `--geopam tr|te|ftr|fte` (with `--neighbours` and `--periodic` when the type
  needs them) instead.
* `--reference module:function` computes the expected results with an independent implementation, preferably a
  brute-force miner written from the definitions, placed in `PAMI/benchmark/` (see `reference.py`); the function receives the
  paths of the case files and the case parameters and returns `{tuple(sorted items): [values]}`. The algorithm is then
  checked against it, and the type is recorded as *verified*.
* `--from-algorithm` takes the expected results from the algorithm itself, for a new type without an independent
  reference. They are recorded as *unverified*, with the commit, and every later algorithm of the type must reproduce
  them. A maintainer should check such results, for example on a small example worked out by hand, before merging.

Commit `registry.json`, `expected/<type>/` and `data/<type>/` with the algorithm. The expected results of an existing
type are never overwritten by `register.py` without `--replace`, which a maintainer must approve.

## Data and licence

The GEOPAM samples in `data/geopam/` are derived from the GEOPAM records on Zenodo and are distributed under the licence
of the processed files of their records: ODbL v1.0 with DbCL v1.0 for the Drought samples, which are derived from CRU TS,
and CC BY-NC 4.0 for the others (see `data/geopam/README.md`). The code in this folder is part of PAMI and has its
licence (AGPL-3.0).
