# PAMI roadmap: from an algorithm collection to a pattern-mining platform

Written on 2026-12-26 (JST). It collects the proposed features, says which ones exist or are being built, and keeps
the open ones for later discussion. Status: **done** (in the repository), **in progress** (being built on the branch
`fix/algorithm-issues`), **planned** (design agreed, not started), **open** (needs a decision or research first).

PAMI serves three groups, and each feature below names the group it serves most:
researchers who develop algorithms (R), data scientists who apply them (D), and developers who build applications on
PAMI (A).

## 0. What PAMI already has

| Capability | Where |
|---|---|
| 159 algorithms in 47 families (frequent, correlated, fault-tolerant, periodic, partial periodic, recurring, georeferenced, utility, fuzzy, uncertain, sequential, graph, coverage, rules) | `PAMI/<family>/<variant>/` |
| CPU, CUDA (GPU) and PySpark versions of many algorithms | `basic`, `cuda`, `pyspark`, `parallel` variants |
| Candidate counts, runtime, memory (RSS and USS) and energy of every run | `getNumberOfCandidates()`, `getRuntime()`, `getMemoryRSS()`, `getEnergyConsumed()` |
| Time and memory limits of a run | `timeout`, `memoryLimitMB`, `python -m PAMI` |
| Database statistics and plots | `PAMI.extras.dbStats` |
| Synthetic database generators (transactional, temporal, utility, uncertain, fuzzy, georeferenced, fuzzy temporal, fuzzy georeferenced, sequential, graph) | `PAMI.extras.syntheticDataGenerator` |
| Conversion from data frames, CSV and Parquet | `PAMI.extras.convert` |
| 112 benchmark databases by name | `PAMI.datasets` |
| A correctness benchmark against brute force | `PAMI.benchmark`, CI workflow `correctness-benchmark.yml` |
| A local LLM assistant grounded in the docstrings, with an LLM benchmark | `PAMI.assistant` |
| Semi-autonomous mining with validation, preparation of raw tables, significance tests and memory | `PAMI.agent` |
| Pattern mining in a conversation, in the terminal and in the browser | `PAMI.chat`, `PAMI.gui` |
| Studies of several runs with a report, comparison of results, reasons of patterns | `PAMI.chat`, `PAMI.gui` |
| PAMI as a tool of other agents (Model Context Protocol) | `python -m PAMI.agent --mcp` |
| Lessons, quizzes and questions on your own documents | `PAMI.agent.teach`, `PAMI.agent.quiz`, `PAMI.chat`, `PAMI.gui` |
| Validity constraints of every parameter | `PAMI.constraints` |

## 1. Platform features (P0, release 1)

| # | Feature | Group | Status | Notes |
|---|---|---|---|---|
| 1 | Unified API: `PatternMiner(algorithm, **parameters).fit(data)`, `getPatterns()`, `summary()`, `export()` | D, A | planned (this branch) | A thin front end over the existing classes; algorithm-specific parameters are passed through and validated by the algorithm itself. |
| 2 | Algorithm recommendation | D | planned (this branch) | Evidence-based: candidate algorithms of the family are run on a sample of the user's database under a time limit, their results are checked for agreement, and they are ranked by runtime and memory. Rules alone (dense means ECLAT, ...) are not reliable enough to be the default. GPU and Spark variants are candidates only when cupy or pyspark is installed. |
| 3 | Benchmarking and comparison framework | R | planned (this branch) | Several algorithms on one database over a parameter grid; runtime, memory, patterns, candidates and energy; a check that the algorithms agree; tables as CSV and LaTeX, plots, and a JSON file of the configuration, versions, hardware and database checksums for reproducibility. |
| 4 | Pattern quality measures | R, D | planned (this branch) | Itemsets: support, relative support, all-confidence, interest (lift of an itemset). Rules: confidence, lift, leverage, conviction. Computed from the database, not from the miner's output. |
| 5 | Pattern visualization studio | D | open | PAMI has plots of database statistics. To decide: which views first (pattern network, rule graph, temporal evolution, maps for georeferenced patterns) and the library (matplotlib for papers, plotly for interaction). |
| 6 | Natural-language mining ("find periodic patterns during weekends in the traffic data") | D | in progress | `PAMI.assistant` recommends algorithms, runs them and explains the results with tools; generating and running full pipelines from a request is the next step (see 4.1). |

## 2. Research features (P1, release 2)

| # | Feature | Group | Status | Notes |
|---|---|---|---|---|
| 7 | Pattern explanation | D, R | done in the chat | For one pattern: its supporting transactions, its timestamps and gaps for temporal data, and how each threshold of the run is satisfied, all computed from the database. Locations and co-occurring conditions (weather) need the neighbourhood file and side data: open. |
| 8 | Pattern evolution and drift | D | first part done in the chat | First part: compare two pattern sets (two windows, two runs): appeared, disappeared, increased, decreased, with the change of each measure. Open: change of periodicity and of geographical distribution, and drift tests with statistical significance. |
| 9 | Constraint-based mining | R | open | Pushing constraints (must contain an item, minimum length, excluded items, regions) into the search needs per-algorithm work and a proof that each constraint is anti-monotone, monotone or succinct, otherwise patterns are lost. A post-filter is easy but is not what is proposed. Research contribution. |
| 10 | Incremental pattern maintenance and streaming API (`StreamMiner.update(batch)`) | A | open | Needs update semantics per algorithm (sliding window, landmark, damped). PAMI has stream algorithms in `highUtilityPatternsInStreams`; a common interface must be designed first. |
| 11 | Interestingness beyond frequency (novelty, unexpectedness, redundancy, overlap) | R | open | Measures need agreed definitions; redundancy can build on closed and maximal patterns. |
| 12 | Coverage, periodicity strength and regularity measures across families | R | open | Many exist inside individual algorithms; a common evaluation needs one definition per measure. |

## 3. Integration (P1 and P2)

| Feature | Status | Notes |
|---|---|---|
| pandas data frames as input | done | Most miners accept a DataFrame; `PAMI.extras.convert` converts dense and sparse frames. |
| Spark | done (for some families) | `pyspark` variants. |
| Polars, DuckDB and PostgreSQL input | open | A reader that produces PAMI's transaction lists from a query; needs a decision on optional dependencies. |
| REST API | open | A small FastAPI service over the unified API; needs authentication and resource limits by design. |
| scikit-learn-style pipelines | open | Depends on the unified API (1). |
| Saving and reloading mining results with metadata | planned (this branch) | Pattern interchange format (section 5, item 12 of the proposal). |
| Experiment tracking | open | The benchmark's JSON configuration (3) is the first step; MLflow integration later. |

## 4. AI features (P2, release 3)

1. **Full natural-language workflows** (open): "analyse the traffic dataset, find periodic patterns, compare the top
   five algorithms and write a report". Builds on `PAMI.assistant` (tools) and on features 2, 3 and 7.
2. **Automated research reports** (open): tables and figures of feature 3, with text written by the assistant and
   every number taken from the run.
3. **Fine-tuned models** (open): LoRA adapters trained on question and answer pairs from the docstrings, adopted only
   if they beat retrieval on the assistant benchmark.
4. **Choosing the best LLM** (in progress): `python -m PAMI.assistant.benchmark`, derived from M. Palla's thesis
   questions, ranks the models per machine; `Assistant()` uses the best one.

## 5. Scale (P2, release 3)

| Feature | Status | Notes |
|---|---|---|
| Automatic CPU or GPU choice | in progress | Done for the assistant's model; for mining, part of feature 2 (GPU variants are measured on a sample). |
| Multi-GPU execution | open | Research: partitioning the search space across GPUs with load balancing. |
| GPU utilisation monitoring | open | `nvidia-smi`/NVML sampling during a run, like the energy measurement. |
| Out-of-core mining from SSD | open | Research: projected databases on disk. |
| Distributed mining beyond Spark | open | Dask or Ray variants, to be decided. |

## 6. Repository and sharing (P2)

**Pattern interchange format** (planned, this branch): a JSON file with the patterns and their measures, the
algorithm and its version, the parameters, the SHA-256 of the input database, the hardware and the date, so that
results can be shared, reloaded and compared. Open: a public repository of shared results.

## 7. Further suggestions

Further suggestions beyond the original proposal.

- **Parameter guidance** (planned): suggest a starting minSup from the item-frequency distribution of
  `PAMI.extras.dbStats`, so that the number of patterns is moderate; verified by a trial run.
- **Error messages that teach** (in progress with the documentation): every algorithm states the errors it raises for
  invalid thresholds, wrong numbers of arguments and malformed input, and its terminal help.
- **Reproducible seeds** (open): one `seed` argument for every synthetic generator and randomized algorithm.
- **Type hints and a stable public API list** (open): for IDE help and for checking compatibility between releases.
- **Pattern-count estimation before mining** (open, research): estimate the output size from a sample, to warn before
  a run explodes.
- **Notebook gallery tested in CI** (open): run every notebook on a small database in the nightly workflow.

## 8. Software paper

A software paper on the platform (unified API, recommendation, benchmarking, explanation, assistant) can follow once
release 1 is complete, with experiments that show what the platform adds over an algorithm collection.
