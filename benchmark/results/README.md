# Full-database results of PAMI on the GEOPAM records

`geopam_benchmark.jsonl` holds one line per run of eleven PAMI 2026.12.25.2 miners on the full GEOPAM databases (version 1.1
of the six Zenodo records), as reported in the GEOPAM article: for every record and miner, minSup was the support of the item
of rank 10, 50, 100, 200, 500 and 1000, and a sweep stopped at the first run that exceeded 30 minutes or its memory limit
(16 GB for Wildfire, 10 GB for AOD, 6 GB otherwise). Each run was a separate process on an AMD EPYC 7542 server (Ubuntu 22.04,
Python 3.10.12), with up to four runs at a time.

| Field | Meaning |
|---|---|
| `type`, `algorithm` | pattern type of `registry.json` and the qualified class name |
| `minSup`, `maxPer`, `neighbours` | thresholds and neighbourhood distance (80 km; 500 km for ENSO, warmSSTA databases) |
| `status` | `ok`, or the limit that was exceeded (`memory`, `timeout`) |
| `patterns`, `lengths` | number of patterns, and number of patterns of every length |
| `runtime`, `peakMB` | runtime reported by PAMI (s, including reading the database) and peak resident memory |
| `confirmedBy` | the other miner of the same type that returned the same counts, or null |

`check_full.py` uses these results to check an algorithm on the full databases. Runtimes vary between runs: three sequential
repetitions of the rank-100 runs differed by at most 11.8 % (median 2.3 %), and the concurrent runs of the benchmark were a
median 1.22 times slower than sequential ones.
