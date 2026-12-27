| | |
|---|---|
| **Package** | [![PyPI](https://img.shields.io/pypi/v/PAMI)](https://pypi.org/project/pami/) [![Python versions](https://img.shields.io/pypi/pyversions/PAMI)](https://pypi.org/project/pami/) [![Wheel](https://img.shields.io/pypi/wheel/PAMI)](https://pypi.org/project/pami/#files) [![Status](https://img.shields.io/pypi/status/PAMI)](https://pypi.org/project/pami/) [![License: AGPL v3 or later](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue)](https://github.com/UdayLab/PAMI/blob/main/LICENSE) |
| **Quality** | [![CI](https://github.com/UdayLab/PAMI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/UdayLab/PAMI/actions/workflows/ci.yml) [![Correctness benchmark](https://github.com/UdayLab/PAMI/actions/workflows/correctness-benchmark.yml/badge.svg?branch=main)](https://github.com/UdayLab/PAMI/actions/workflows/correctness-benchmark.yml) [![CodeQL](https://github.com/UdayLab/PAMI/actions/workflows/github-code-scanning/codeql/badge.svg)](https://github.com/UdayLab/PAMI/actions/workflows/github-code-scanning/codeql) [![Tested with pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/UdayLab/PAMI/tree/main/tests) [![Documentation](https://readthedocs.org/projects/pami-1/badge/?version=latest)](https://pami-1.readthedocs.io/en/latest/?badge=latest) |
| **Features** | [![Algorithms: 159](https://img.shields.io/badge/algorithms-159-6A5ACD)](#maintenance) [![GPU: CUDA](https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white)](#maintenance) [![Apache Spark](https://img.shields.io/badge/distributed-Apache%20Spark-E25A1C?logo=apachespark&logoColor=white)](#maintenance) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/) |
| **Community** | [![Downloads](https://static.pepy.tech/badge/pami)](https://pepy.tech/project/pami) [![Downloads per month](https://static.pepy.tech/badge/pami/month)](https://pepy.tech/project/pami) [![GitHub stars](https://img.shields.io/github/stars/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/stargazers) [![GitHub forks](https://img.shields.io/github/forks/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/network) [![Contributors](https://img.shields.io/github/contributors/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/graphs/contributors) [![Last commit](https://img.shields.io/github/last-commit/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/commits/main) [![Issues](https://img.shields.io/github/issues/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/issues) [![Pull requests welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)](https://github.com/UdayLab/PAMI/blob/main/CONTRIBUTING.md) |
| **Paper** | [![JMLR](https://img.shields.io/badge/JMLR-25%28209%29%3A1--6%2C%202024-blue)](https://jmlr.org/papers/v25/22-1026.html) |


***

# Table of Contents

- [Introduction](#introduction)
- [Development process](#process-flow-chart)
- [Inputs and outputs of a PAMI algorithm](#inputs-and-outputs-of-an-algorithm-in-pami)
- [Recent updates](#recent-updates)
- [Features](#features)
- [Maintenance](#Maintenance)
- [Try your first PAMI program](#try-your-first-PAMI-program)
- [Evaluation](#evaluation)
- [Reading Material](#Reading-Material)
- [License](#License)
- [Documentation](#Documentation)
- [Background](#Background)
- [Getting Help](#Getting-Help)
- [Discussion and Development](#Discussion-and-Development)
- [Contribution to PAMI](#Contribution-to-PAMI)
- [Tutorials](#tutorials)
  - [Association rule mining](#0-association-rule-mining)
  - [Mining transactional databases](#1-pattern-mining-in-binary-transactional-databases)
  - [Mining temporal databases](#2-pattern-mining-in-binary-temporal-databases)
  - [Mining spatiotemporal databases](#3-mining-patterns-from-binary-geo-referenced-or-spatiotemporal-databases)
  - [Mining utility databases](#4-mining-patterns-from-utility-or-non-binary-databases)
  - [Mining fuzzy databases](#5-mining--patterns-from-fuzzy-transactionaltemporalgeo-referenced-databases)
  - [Mining uncertain databases](#6-mining-patterns-from-uncertain-transactionaltemporalgeo-referenced-databases)
  - [Mining sequence databases](#7-mining-patterns-from-sequence-databases)
  - [Mining multiple timeseries](#8-mining-patterns-from-multiple-timeseries-databases)
  - [Mining streams](#9-mining-interesting-patterns-from-streams)
  - [Mining character sequences](#10-mining-patterns-from-contiguous-character-sequences-eg-dna-genome-and-game-sequences)
  - [Mining graphs](#11-mining-patterns-from-graphs)
  - [Additional features](#12-additional-features)
    - [Synthetic data generator](#121-creation-of-synthetic-databases)
    - [Dataframes to databases](#122-converting-a-dataframe-into-a-specific-database-type)
    - [Gathering database statistics](#123-gathering-the-statistical-details-of-a-database)
- [Real-World Case Studies](#real-world-case-studies)


***
# Introduction

PAttern MIning (PAMI) is a Python library containing several algorithms to discover user interest-based patterns in a wide-spectrum of datasets across multiple computing platforms. Useful links to utilize the services of this library were provided below:

1. Youtube tutorial https://www.youtube.com/playlist?list=PLKP768gjVJmDer6MajaLbwtfC9ULVuaCZ

2. Tutorials (Notebooks) https://github.com/UdayLab/PAMI/tree/main/notebooks
   
3. User manual https://udaylab.github.io/PAMI/manuals/index.html

4. Coders manual https://udaylab.github.io/PAMI/codersManual/index.html

5. Code documentation https://pami-1.readthedocs.io

6. [Dataset catalog and loading examples](docs/datasets.md)

7. Discussions on PAMI usage https://github.com/UdayLab/PAMI/discussions

8. Report issues https://github.com/UdayLab/PAMI/issues

***
# Flow Chart of Developing Algorithms in PAMI

![PAMI's production process](./images/pamiDevelopmentSteps.png?raw=true)

<!--- ![alt text](https://github.com/[username]/[reponame]/blob/[branch]/image.jpg?raw=true) ---> 
***
# Inputs and Outputs of an Algorithm in PAMI

![Inputs and Outputs](./images/inputOutputPAMIalgo.png?raw=true)
***
# Recent Updates

- **Version 2026.12.26.1**
  - **Validity constraints.** `PAMI.constraints` states the valid range of every parameter of every algorithm (for example, `minSup` is an int of at least 1, a count, or a float in (0, 1], a proportion); `PAMI.constraints.check("FPGrowth", minSup=0.3)` returns the arguments, whereas `PAMI.constraints.check("FPGrowth", minSup=1.5)` raises `PAMI.constraints.InvalidParameterError` and lists every problem, `describe(...)` prints the constraints, and `python -m PAMI.agent --constraints FPGrowth` does the same in a terminal. Every algorithm's docstring and API page have a highlighted *Validity constraints* section that is generated from these rules (`tools/docs/constraints.py`, checked in CI), and the [constraints page](https://pami-1.readthedocs.io/en/latest/api/constraints.html) lists them all.
  - **PAMI.assistant**: a local open-weight language model (Qwen4-35B-A3B by default, on CPU or GPU through llama-server) that answers questions on PAMI from its documentation and runs algorithms through tools; it reads the validity constraints before it suggests code, and a benchmark chooses the best model for the machine.
  - **PAMI.agent**: semi-autonomous, multi-agent pattern mining. From a request in natural language or a typed specification, it profiles the database, finds the algorithms that return the requested patterns, checks the thresholds (and advises minSup), measures the candidates on samples, asks for approval, runs the chosen algorithm with time and memory limits, validates the result independently (for all frequent and all periodic-frequent patterns, the measures are recomputed from the database and the result is compared with a brute-force reference miner on a sub-database; for every family, the result is compared with a second implementation where one exists) and writes a report whose every number cites its entry in a SHA-256-chained ledger. The model never sees the rows of a database, and nothing is sent to a remote model before the user allows it; `pip install 'pami[agent]'` adds Claude as an optional model.
  - **PAMI.chat and PAMI.gui**: pattern mining in a conversation. Add a dataset, say what you want to learn from it, and a language model asks, advises and proposes one of PAMI's algorithms with its parameters; PAMI runs it on your computer when you approve, the model explains the patterns, and you save them as csv, xlsx, tsv or json. `python -m PAMI.chat` talks in the terminal and `python -m PAMI.gui` opens a local web page; both share the same chats. The model can be the open-weight model of PAMI.assistant, Claude (`pip install 'pami[agent]'`, then `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`), any service with the OpenAI chat API (OpenAI, Gemini, Mistral, DeepSeek, Groq, OpenRouter, Ollama, LM Studio, vLLM, ...) or a plugin. The model computes no pattern itself, never sees the rows of a dataset, and nothing is sent to a remote model before you allow it. See the [guide](finalSphinxDocs/user_guide/chat.rst).
  - The test suite passes on Python 3.10 and on Python 3.15.3 (with pandas 3.1, NumPy 2.5 and PySpark 4.3 on OpenJDK 21); the classifiers now list Python 3.13, 3.14 and 3.15.
  - **Changes in behaviour.** (i) A missing input file raises `FileNotFoundError` instead of `SystemExit` in the 102 algorithm modules that printed "File Not Found" and called `quit()`, whereas a `PermissionError` or an `IsADirectoryError` in these modules keeps its type. (ii) The constructor rejects, with `PAMI.InvalidThresholdError`, `None` for a required threshold and a string that the algorithms cannot read, such as `"1e-1"`, since a string is read as a float only if it contains a decimal point. (iii) The constructor rejects only a parameter named `min...` or `max...` that is 0, negative, not a number or a ratio above 1 (since PR #683); every other threshold, such as `k` or `numRegions`, and any other value outside the validity constraints can make the result empty or wrong without an error, so check the values with `PAMI.constraints.check` before calling `mine()`. (iv) `InvalidThresholdError` is now a subclass of `PAMI.constraints.InvalidParameterError`, and so still a `ValueError`. (v) In `PAMI.constraints.check`, an integer parameter such as `k` rejects a float such as `3.0`. (vi) NumPy numbers are read as the Python numbers they stand for, so that `numpy.float32(0.4)` is the proportion 0.4. (vii) PAMI requires Python 3.10 or later (`python_requires='>=3.10'`). (viii) The utility, fuzzy and association-rule miners and GPFgrowth skip a line that is empty or white space, as the other non-transactional miners do, instead of failing with an `IndexError`, whereas the transactional miners still count it as an empty transaction. (ix) A miner given a `pandas.DataFrame` that lacks a column it reads raises a `ValueError` that names the missing and the expected columns, instead of returning no pattern. (ix-a) *Temporal.* A temporal data frame needs a timestamp column (`TS`, `Timestamp` or `Timestamps`, in any case) and a column `Transactions`, but FPFPMiner, FGPFPMiner, cuGPFMiner, cuGPPMiner of partial periodic patterns, cuFPFPMiner and cuFGPFPMiner need the name `TS` exactly. Every temporal miner except these six, GPFPMiner and STEclat also accepts a data frame of a single column, whose cells are whole lines such as `"1\ta\tb"` or lists such as `[1, 'a', 'b']`, and one that holds an item in every cell. Since such a miner reads the first value of every line as the timestamp, a single column `Transactions` of lines without timestamps now raises a `ValueError` that asks for a timestamp at the start of every line or for a column `TS`, instead of the error of `int()`. A data frame of several columns that has `Transactions` but no timestamp column is rejected, whereas UPFPGrowth and UPFPGrowthPlus, which read the timestamps under the same names, number the rows 1, 2, ... without them. (ix-b) *Transactional and columnar files.* The transactional miners that read a data frame with the shared reader of PAMI, such as FPGrowth, CHARM, MaxMiner, CoMine, CMine and RSFPGrowth, read a data frame of several columns without `Transactions` as one item in every cell. They now reject such a data frame when a cell holds a list, a tuple or an array, which they read as a single item before. A parquet, feather, json or jsonl file of several columns without `Transactions` (or `Patterns`) whose cells hold lists is rejected likewise. (ix-c) *Utility and fuzzy.* EFIM, HMiner, UPGrowth, HUFIM, SHUFIM, RHUIM, HUPMS and SHUGrowth need the columns `Transactions`, `UtilitySum` and `Utilities` under exactly these names. The utility miners efimParallel (also the class of parallelRHUIM), GPUEFIM, cuREFIM, HDSHUIM, SHUIM and TKSHUIM also look up these names, with a column `PMUs` of probable maximum utilities that SHUIM requires and HDSHUIM and TKSHUIM accept, and the fuzzy FPPFPMiner and FPPFPTwoPhase look up `TS`, `Transactions` and `fuzzyValues`. In these eight miners a column found by its name is read as that column wherever it stands, whereas a column not found is read by its position, provided that the data frame has as many columns as the miner reads and the column at that position matches none of the names. (x) The pattern keys of the uncertain miners, WFRIMiner and SWFPGrowth no longer end with a separator, and EFIM, HMiner and SHUIM return the utilities as numbers rather than strings. (xi) The keys of cuFCPGrowth are those of FCPGrowth, such as `'b.M\ta.L'`, instead of tuples of `(item, region)` pairs. (xii) *Names of parameters.* Every algorithm now names a concept with the same camel-case parameter, as listed in the user guide ([Names of parameters](https://pami-1.readthedocs.io/en/latest/user_guide/parameters.html#parameters-names)): `inputFile`, `filePath`, `iFile1`, `datapath` and `file_path` → `iFile`; `minsup` and `minSupport` → `minSup`; `periodicSupport` → `minPS`; `period`, `maxPeriod`, `regularity` and `maxIAT` → `maxPer`; `maxLA` → `maxLa`; `WS` → `minWS`; `maxlen` and `maxlength` → `maxLength`; `_wFile` → `wFile`; `numWorker` → `numWorkers`; `fastio` → `fastIO`; `oFile` and `outputFile` → `outFile`, also in `save()`; `seperator` → `sep` in `save()`; and `k` → `numRegions` in the fuzzy miners FFIMiner, FCPGrowth, FPFPMiner, F3PMiner, FFSPMiner, FGPFPMiner and cuFGPFPMiner, where it was the number of fuzzy regions kept per item, so that `k` always means the number of patterns of a top-k miner. The positions of the parameters are unchanged, and a deprecated name is still accepted with one `DeprecationWarning`, whereas giving both names raises `TypeError`; `PAMI.constraints`, `PAMI.agent` (including its flags, such as `--period`) and `PAMI.assistant` accept the deprecated names likewise. Since the constructor examines every parameter named `min...` or `max...`, the renamed thresholds are now checked: `PPPGrowth(iFile, 2, 0)`, for example, raises `InvalidThresholdError` for `maxPer=0`, whereas `period=0` returned no pattern before, and the same holds for 0, a negative value or a non-number given to `minPS`, `maxPer` or `minWS` by either name. The third positional argument of `cudaAprioriGCT(filePath, minSup, iFile=None, sep)`, which was never used, is still ignored, now with a `DeprecationWarning`, so that the separator should be given by keyword. The public methods whose names were not in camel case were renamed, and each former name remains a deprecated alias: `get_numberOfPatterns` → `getNumberOfPatterns` (cudaAprioriGCT, cudaAprioriTID, cudaEclatGCT), `PrintStats` → `printStats` (UPGrowth), `getPattern_positions` → `getPatternPositions` and `get_Klength_patterns` → `getKLengthPatterns` (PositionMining), `Coverage`, `OverlapRatio`, `GetFIDBasedFlatTransactions` and `Cmine` → `coverage`, `overlapRatio`, `getFIDBasedFlatTransactions` and `cMine` (GTCP), and `Mine` → `mine` in the miners that had it, while helper methods such as `sort_transaction` of EFIM became private. (xiii) *Boundary of the thresholds.* The CPU fuzzy miners and the uncertain miners compare supports with `minSup` exactly, as the GPU fuzzy miners did, so that a pattern whose support equals `minSup` is no longer lost to the rounding of floating-point sums, whereas FPPFPMiner and FPPFPTwoPhase no longer accept a support up to 1e-9 below `minSup`. (xiv) *Repeated items.* The periodic and partial periodic miners built on a tree (PFPGrowth, PFPGrowthPlus, PSGrowth, MaxPFGrowth, TopkPFPGrowth, PPPGrowth, GThreePGrowth, Max3PGrowth, PPGrowth and the Spark versions of PFPGrowth and 3P-growth) count an item that is repeated within a transaction once. (xv) GPFPMiner and STEclat no longer report patterns of items that are not neighbours when a data frame holds integer items, and HUPMS and SHUGrowth no longer change the data frame of the user. (xvi) *Statistics.* `getSparsity()` equals 1 - `getDensity()` also when an item is repeated in a line. (xvii) *Encapsulation.* The variables of the algorithm classes are private and named in camel case. A former public attribute, such as `Patterns`, `runtime` or `keepCandidates`, can still be read, with a `DeprecationWarning` that names the public method to use instead, but it can no longer be assigned to an object (a class attribute `keepCandidates = True` of an algorithm or of a subclass still takes effect), whereas `timeout` and `memoryLimitMB` remain assignable and are now checked on assignment. The new method `getParameters()` of every algorithm returns the parameters given to its constructor. (xviii) *Common base class.* Every algorithm except ADFPGrowth, which is a self-contained file, derives from `PAMI._minerBase.PatternMiner`, which implements `startMine()`, `getPatterns()`, `getRuntime()`, `getMemoryUSS()`, `getMemoryRSS()` and `printResults()` once, and most algorithms also inherit `getPatternsAsDataFrame()` and `save()` from its subclass `TabularPatternMiner`; the patterns, the data frames and the files are unchanged. `startMine()` now emits one `DeprecationWarning` with the same message in these algorithms, also in those that gave none, and the warning points at the line of the caller, so that Python shows it by default in a script. `printResults()` and `startMine()` are new in the algorithms that lacked them, and `confidence`, `lift` and `leverage` have `getPatternsAsDataFrame()`, which returns the data frame of `getAssociationRulesAsDataFrame()`. The inherited `save()` accepts the deprecated keyword `oFile` for `outFile` in every algorithm. (xix) *Input data.* PFPGrowthPlus, PSGrowth, MaxPFGrowth, UPFPGrowth and UPFPGrowthPlus sort the transactions by timestamp, whereas they silently missed patterns when the lines were in another order. An item that is repeated in an uncertain transaction is read once, with the sum of its probabilities, in every algorithm of uncertain data that reads its input through the shared reader. A request of `PAMI.agent` or `PAMI.assistant` to a model server on the same machine never goes through the proxy given by `http_proxy`. (xx) *Licence.* PAMI is distributed under the AGPL-3.0-or-later instead of the GPL-3.0-or-later.
  - Added `getNumberOfCandidates()`, the number of candidates whose support each algorithm tested, and `getEnergyConsumed()` / `getEnergyMethod()`, the energy of a mining run in joules, measured with the Running Average Power Limit (RAPL) counters of the processor where readable and estimated from processor time otherwise.
  - Candidates are kept for `getCandidatePatterns()` only with `keepCandidates=True`, which saves memory by default.
  - Packaging: PAMI now declares Python 3.10 or later (it uses `int.bit_count` and `X | None` annotations); new `rapids` (cuDF for gdscuGPPMiner) and `test` (pytest, pyspark, openpyxl, bitarray) extras; `all` no longer includes the GPU packages, which cannot be installed without CUDA; the unused `urllib3` and `Pillow` were removed from the required packages, and so was `fastparquet`, since parquet and feather files are read and written with `pyarrow` (the `formats` extra); the conda environment `environment.yml` lists `pyspark>=3.5` with `openjdk=21`, since PySpark 4 needs Java 17 or later, and `anthropic`.
  - Rewrote **Muse** (uncertain graph mining) to the published MUSE algorithm: patterns are now labelled subgraphs, given as the tuple of the edges `(i, j, label of i, label of j, edge label)` of their minimum DFS code instead of sets of vertex ids; the expected support is the average over all graphs of the probability that some embedding survives; `mine(minSup, epsilon=0.1, delta=0.1, mode='auto', seed=None)` (the first argument was called `minsup`) adds an exact mode and a seed for the Monte-Carlo estimator; `getPatterns()`, `getSupportIntervals()`, `getFrequentSubgraphs()` and `getRuntime()` were added, and `save()` writes `t # <id> * <expected support>` blocks with labelled `v` and `e` lines.
  - `PAMI.datasets` follows the reorganised [dataset server](https://u-aizu.ac.jp/~udayrage/download.html): the kinds `fuzzyTransactional`, `fuzzyTemporal`, `georeferencedTransactional` and `georeferencedTemporal` replace `fuzzy` and `spatiotemporal`, which remain as deprecated aliases of the first and the fourth; the new kind `externalUtility` and 45 more databases (MODIS, rainfall, pollution, WebDocs, the ×10 enlargements, and more uncertain and utility databases) bring the catalog to 112 databases. A georeferenced database is an archive of the database with its neighbourhood files; `datasets.load` unpacks it and returns its folder.

Total number of algorithms: 159

- **Version 2026.11.30**
  - Added the CPU **FuzzyCMine** coverage pattern miner, a synthetic fuzzy transaction generator, and a [worked notebook](https://github.com/UdayLab/PAMI/blob/main/notebooks/coveragePattern/basic/FuzzyCMine.ipynb).
  - Added `getCandidatePatterns()` to inspect the candidates generated during mining, including rejected candidates.
  - Corrected spelling in the documentation and exercise examples.

- **Version 2026.10.06.2:**
Since Version 2026.07.29, the following updates have been made:
  - Added **BinaryApriori, BinaryECLAT, and BinaryFPGrowth** to mine frequent patterns directly from binary (0/1) databases.
  - Added **MSECLAT**, a vertical frequent pattern miner with an individual minimum support threshold for each item.
  - Added **MFFIMiner** and its CUDA implementation, **cuMFFIMiner**, for mining multiple fuzzy frequent itemsets. Both retain all frequent regions and allow at most one region of each item in a pattern.
  - Added the **generateBinaryDatabase** and **BinaryDatabase** synthetic binary database generators.
  - Fixed custom separator handling in **CFPGrowth**, standardized pattern formatting and saved output in **CFPGrowthPlus**, and reset shared mining state in both algorithms between runs.
  - Fixed double conversion of minimum support and neighbor selection in **GPFPMiner**, skipped blank transaction and neighborhood rows, reset its transaction counter between runs, and removed a duplicate command-line mining call.
  - Fixed item ordering for equal-support items in **FPGrowth** and retained single-item transactions in **MaxFPGrowth**.
  - Preserved configured minimum support thresholds between mining runs in **Apriori, Aprioribitset, ECLAT, ECLATDiffset, ECLATbitset, FPGrowth, CHARM, GenMax, MaxMiner, MaxFPGrowth, PFECLAT, and PFPGrowth**. **PFECLAT** and **PFPGrowth** also preserve their configured maximum periodicity thresholds.
  - Cleared previous patterns on each `mine()` call in **Apriori, ECLAT, FPGrowth, and PFPGrowth**.
  - Optimized **Apriori** by reusing prefix and parent intersections, **ECLAT** by carrying prefix transaction IDs through recursion, and **FPGrowth** by aggregating identical filtered transaction paths.
  - Added the **MFFIMiner** user manual, Sphinx API and usage documentation, notebook examples, and README links for the CPU and CUDA miners.
  - Moved **Sphinx** and **sphinx-rtd-theme** from core dependencies into the `docs` and `all` extras, removed the duplicate `validators` requirement, and updated the package version.
  - Updated **Read the Docs** to install PAMI with the `docs` extra.

Total number of algorithms: 140

- **Version 2026.07.29:**
In this latest version, the following updates have been made:
  - Added four new pattern-mining algorithms: **CorrelatedECLAT** (a vertical correlated pattern miner), **FTECLAT** (a vertical fault-tolerant frequent pattern miner), and two new maximal-pattern miners, **GenMax** and **MaxMiner**.
  - Added CUDA implementations for the fuzzy pattern-mining algorithms **FFIMiner, FPFPMiner, F3PMiner, FCPGrowth, FFSPMiner, and FGPFPMiner**, and for **CMine** (coverage pattern mining).
  - Fixed a bug in **CMine** where the first item of a transaction was dropped, and optimized its bitset construction.
  - Made the `plotGraphs()` charts in **TransactionalDatabase** interactive, with hover tooltips showing the item name and value at each point.
  - Fixed a crash in the `plotGraphs()` method of the database statistics classes, and in the underlying line-graph and pattern-visualization utilities.
  - Optimized **CoMine, CoMinePlus, FCPGrowth, FPFPMiner, FTApriori, FTFPGrowth, MaxFPGrowth, cuApriori, cuAprioriBit, cuEclat, and cuEclatBit**.

Total number of algorithms: 134

- **Version 2026.07.01:**
In this latest version, the following updates have been made:
  - Added a **k (maximum-cardinality)** parameter to the fuzzy pattern-mining algorithms -- **FFIMiner, FPFPMiner, FFSPMiner, FGPFPMiner, FCPGrowth, and F3PMiner** -- to control how many top fuzzy terms are retained per item during mining. `k=1` (default) keeps only the highest-support term per item, `k=2` keeps the top two, and `k<=0` disables the filter (mines every term).
  - Added two new visualization utilities for association analysis: an item co-occurrence heatmap and an association-rule scatter plot.
  - Fixed the lattice traversal in **SpatialECLAT** so that itemsets larger than size 2 are mined correctly.
  - Optimized the following pattern mining algorithms: **SpatialECLAT, FSPGrowth, ECLAT, ECLATDiffset, FPGrowth, FFIMiner, PFECLAT, GPFgrowth, PPF_DFS, PPP_ECLAT, PPPGrowth, Aprioribitset, ECLATbitset, and PFPGrowth**.
  - Fixed duplicate mining calls and output-path issues in the command-line entry points of **Apriori, ECLAT, and FPGrowth**.

Total number of algorithms: 123

***
# Features

- ✅ Tested to the best of our possibility
- 🔋 Highly optimized to our best effort, light-weight, and energy-efficient
- 👀 Proper code documentation
- 🍼 Ample examples of using various algorithms at [./notebooks](https://github.com/UdayLab/PAMI/tree/main/notebooks) folder
- 🤖 Works with AI libraries such as TensorFlow, PyTorch, and sklearn. 
- ⚡️ Supports Cuda and PySpark 
- 🖥️ Operating System Independence
- 🔬 Knowledge discovery in static data and streams
- 🐎 Snappy
- 🐻 Ease of use

***

# Maintenance

  __Installation__

  PAMI needs Python 3.10 or later.

  1. Installing basic pami package (recommended)

         pip install pami

  2. Installing pami package with optional features: add one or more extras in brackets, separated by commas,
     for example `pip install 'pami[spark,formats]'`.

     | Extra | Installs | Needed for |
     |---|---|---|
     | `gpu` | cupy, pycuda | the GPU miners (`*/cuda/`, GPUEFIM, cuREFIM); needs an NVIDIA GPU and the CUDA toolkit. If the generic `cupy` does not build, install the wheel for your CUDA version, e.g. `cupy-cuda12x` |
     | `rapids` | cudf-cu12 | gdscuGPPMiner, which reads data with RAPIDS cuDF (CUDA 12) |
     | `spark` | pyspark | the distributed miners (`*/pyspark/`, ADFPGrowth); also needs Java, version 17 or later for PySpark 4 |
     | `formats` | pyarrow, openpyxl, fastavro | parquet, feather, Excel and Avro input and output files |
     | `fast` | numba | the compiled, multi-threaded geo-referenced miners (GFP\*DFSPlus, PGeoBitGrowth) |
     | `maps` | folium, geopy | map plots and geodesic neighbourhoods in `PAMI.extras` |
     | `notebook` | ipython | display helpers in `PAMI.extras.graph` |
     | `docs` | sphinx, pydata-sphinx-theme, sphinx-design, sphinx-copybutton | building the documentation |
     | `test` | pytest, pyspark, openpyxl, bitarray | running the test suite (the Spark tests also need Java) |
     | `dev` | twine, setuptools, build | building and publishing the package |
     | `agent` | anthropic | Claude as the language model of PAMI.chat, PAMI.gui, PAMI.agent and PAMI.assistant (AnthropicProvider); the local open-weight model needs no Python package |
     | `all` | every extra above except `gpu` and `rapids` | a complete installation on a machine without a GPU |

  3. Installing pami package in a GPU machine that supports CUDA

         pip install 'pami[gpu]'

  4. Installing pami package in a distributed network environment supporting Spark

         pip install 'pami[spark]'

  5. Installing complete Library of pami (without the GPU packages, which need CUDA; add `gpu` on a GPU machine)

         pip install 'pami[all]'
         pip install 'pami[all,gpu]'

  __Upgradation__

  
        pip install --upgrade pami
  

  __Uninstallation__

  
        pip uninstall pami 
       

  __Information__ 


        pip show pami

***
# *Try your first PAMI program*

```shell
$ python
```

```python
# first import pami 
from PAMI.frequentPattern.basic import FPGrowth as alg
fileURL = "https://u-aizu.ac.jp/~udayrage/datasets/transactionalDatabases/Transactional_T10I4D100K.csv"
minSup=300
obj = alg.FPGrowth(iFile=fileURL, minSup=minSup, sep='\t')
#obj.startMine()  #deprecated
obj.mine()
obj.save('frequentPatternsAtMinSupCount300.txt')
frequentPatternsDF= obj.getPatternsAsDataFrame()
print('Total No of patterns: ' + str(len(frequentPatternsDF))) #print the total number of patterns
print('Runtime: ' + str(obj.getRuntime())) #measure the runtime
print('Memory (RSS): ' + str(obj.getMemoryRSS()))
print('Memory (USS): ' + str(obj.getMemoryUSS()))
```

Every mining run has a **45-minute wall-clock timeout**, regardless of minimum support.
Supply `timeout` in seconds when creating a miner, or override it for one call.
Use `None` to disable the limit.

```python
obj = alg.FPGrowth(fileURL, minSup, timeout=600)  # 10 minutes per run
obj.mine()
obj.mine(timeout=120)  # 2 minutes for this call
obj.mine(timeout=None)  # unlimited for this call
```

An expired Python call raises `TimeoutError`. Discard partial results from that
run. In-process interruption of native calls can be delayed until Python regains
control. Background threads and remote jobs can have their own lifetimes.

For a hard cutoff on the local miner process, use the command below with the
miner's usual positional arguments. It exits with code 124 on timeout.
Omit `--timeout` for 45 minutes, or use `--timeout none` to disable it.

```shell
python -m PAMI --timeout 600 PAMI.frequentPattern.basic.Apriori input.txt output.txt 5
```

Use `memoryLimitMB` to stop a run when the miner process exceeds a resident
memory (RSS) limit, measured in MiB. It defaults to `None` (unlimited).
Set it on the constructor or override it for one call:

```python
obj.mine(memoryLimitMB=2048)  # 2 GiB for the whole Python process
obj.mine(memoryLimitMB=None)  # disable the memory limit for this run
```

The Python API checks RSS at entry, periodically during mining, and on return.
If the limit is exceeded, it raises `MemoryError`. Sampling can miss brief
peaks, and in-process checks can be delayed during native calls. GPU memory
and separate worker processes are outside this limit. The CLI option
`--memory-limit-mb 2048` monitors the miner from a separate process and exits
with code 125 when it detects an overrun.

Use `obj.getCandidatePatterns()` to retrieve distinct explicit candidates, and
`len(obj.getCandidatePatterns())` to count them. This includes rejected candidates
from the latest run and requires additional memory. Algorithms without explicit
candidate generation, including FP Growth in this example, return an empty list.

```
Output:
Frequent patterns were generated successfully using frequentPatternGrowth algorithm
Total No of patterns: 4540
Runtime: 8.749667644500732
Memory (RSS): 522911744
Memory (USS): 475353088
```

***

# Evaluation:

1. we compared three different Python libraries such as PAMI, mlxtend and efficient-apriori for Apriori.
2. (Transactional_T10I4D100K.csv)is a transactional database downloaded from PAMI and
used as an input file for all libraries.
3. Minimum support values and seperator are also same.

* The performance of the **Apriori algorithm** is shown in the graphical results below:
1. Comparing the **Patterns Generated** by different Python libraries for the Apriori algorithm:

   <img width="573" alt="Screenshot 2024-04-11 at 13 31 31" src="https://github.com/vanithakattumuri/PAMI/assets/134862983/fd7974bc-ffe2-44dd-82e3-a5306a8a23bd">
   
2. Evaluating the **Runtime** of the Apriori algorithm across different Python libraries:

   <img width="567" alt="Screenshot 2024-04-11 at 13 31 20" src="https://github.com/vanithakattumuri/PAMI/assets/134862983/5d615ae3-dc0d-49ba-a880-4890bb1f11c5">

3. Comparing the **Memory Consumption** of the Apriori algorithm across different Python libraries:

   <img width="570" alt="Screenshot 2024-04-11 at 13 31 08" src="https://github.com/vanithakattumuri/PAMI/assets/134862983/5d5991ca-51ae-442d-9b5e-2d21bbebfedd">

For more information, we have uploaded the evaluation file in two formats:
- One **ipynb** file format, please check it here. [Evaluation File ipynb](https://github.com/UdayLab/PAMI/blob/main/notebooks/Evaluation-neverDelete.ipynb) 
- Two **pdf** file format, check here. [Evaluation File Pdf](https://github.com/UdayLab/PAMI/blob/main/notebooks/evaluation.pdf)

***
# Reading Material

For more examples, refer this YouTube link [YouTube](https://www.youtube.com/playlist?list=PLKP768gjVJmDer6MajaLbwtfC9ULVuaCZ)

***
# License

[![License: AGPL v3 or later](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue)](https://github.com/UdayLab/PAMI/blob/main/LICENSE)

PAMI is free software under the [GNU Affero General Public License, version 3 or any later version](LICENSE) (AGPL-3.0-or-later), and you may run it without accepting any other terms. Whoever distributes PAMI or a modified version must do so under this licence with the source code, and whoever lets others use a modified version over a network, for example in a web service, must offer them its source code (Section 13). The versions released before this change remain available under the GNU General Public License, version 3 or later. The online services of the project (the hosted datasets, the documentation site and the issue tracker) have [terms of use](CONSUMER_TERMS.md), with a [usage policy](USAGE_POLICY.md), a [disclaimer of results](DISCLAIMER.md) and a [privacy statement](PRIVACY.md); [What you should know before using PAMI](ACCEPTANCE.md) summarises them.
***

# Documentation

The official documentation is hosted on [PAMI](https://pami-1.readthedocs.io).
***

# Background

The idea and motivation to develop PAMI was from [Kitsuregawa Lab](https://www.tkl.iis.u-tokyo.ac.jp/new/resources?lang=en) at the University of Tokyo. Work on ``PAMI`` started at [University of Aizu](https://u-aizu.ac.jp/en/) in 2020 and
has been under active development since then.

***
# Getting Help

For any queries, the best place to go to is Github Issues [GithubIssues](https://github.com/orgs/UdayLab/discussions/categories/q-a).

***
# Discussion and Development

In our GitHub repository, the primary platform for discussing development-related matters is the university lab. We encourage our team members and contributors to utilize this platform for a wide range of discussions, including bug reports, feature requests, design decisions, and implementation details.

***
# Contribution to PAMI

We invite and encourage all community members to contribute, report bugs, fix bugs, enhance documentation, propose improvements, and share their creative ideas.

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to set up a development copy, the checks a pull request must pass, and how to add an algorithm. Everyone who takes part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

***
# Tutorials
### 0. Association Rule Mining

| Basic                                                                                                                                                                                                                                                |
|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Confidence <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/associationRules/basic/confidence.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> |
| Lift <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/associationRules/basic/lift.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>             |
| Leverage <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/associationRules/basic/leverage.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>     |

### 1. Pattern mining in binary transactional databases

#### 1.1. Frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/frequentPatternMining.html)

| Basic                                                                                                                                                                                                                                                      | Closed                                                                                                                                                                                                                                       | Maximal                                                                                                                                                                                                                                                     | Top-k                                                                                                                                                                                                                                  | CUDA           | pyspark                                                                                                                                                                                                                                                             |
|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Apriori <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/frequentPattern/basic/Apriori.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>              | CHARM <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/frequentPattern/closed/CHARM.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | maxFP-growth  <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/frequentPattern/maximal/MaxFPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | FAE <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/frequentPattern/topk/FAE.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | cudaAprioriGCT | parallelApriori <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/frequentPattern/pyspark/parallelApriori.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>   |
| FP-growth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/frequentPattern/basic/FPGrowth.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>           |                                                                                                                                                                                                                                              |                                                                                                                                                                                                                                                             |                                                                                                                                                                                                                                        | cudaAprioriTID | parallelFPGrowth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/frequentPattern/pyspark/parallelFPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |
| ECLAT  <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/frequentPattern/basic/ECLAT.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>                 |                                                                                                                                                                                                                                              |                                                                                                                                                                                                                                                             |                                                                                                                                                                                                                                        | cudaEclatGCT   | parallelECLAT <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/frequentPattern/pyspark/parallelECLAT.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>       |
| ECLAT-bitSet <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/frequentPattern/basic/ECLATbitset.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>   |                                                                                                                                                                                                                                              |                                                                                                                                                                                                                                                             |                                                                                                                                                                                                                                        |                |                                                                                                                                                                                                                                                                     |
| ECLAT-diffset <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/frequentPattern/basic/ECLATDiffset.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |                                                                                                                                                                                                                                              |                                                                                                                                                                                                                                                             |                                                                                                                                                                                                                                        |                |

#### 1.2. Relative frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/relativeFrequentPatternMining.html)

| Basic                                                                                                                                                                                                                                                          |
|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| RSFP-growth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/relativeFrequentPattern/basic/RSFPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |


#### 1.3. Frequent pattern with multiple minimum support: [Sample](https://udaylab.github.io/PAMI/multipleMinSupFrequentPatternMining.html)

| Basic                                                                                                                                                                                                                                                                     |
|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| CFPGrowth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/multipleMinimumFrequentPatterns/basic/CFPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>       |
| CFPGrowth++ <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/multipleMinimumFrequentPatterns/basic/CFPGrowthPlus.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |


#### 1.4. Correlated pattern mining: [Sample](https://udaylab.github.io/PAMI/correlatePatternMining.html)

| Basic                                                                                                                                                                                                                                                 |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| CoMine <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/correlatedPattern/basic/CoMine.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>       |
| CoMine++ <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/correlatedPattern/basic/CoMinePuls.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |

#### 1.5. Fault-tolerant frequent pattern mining (under development)

| Basic                                                                                                                                                                                                                                                                                   |
|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| FTApriori <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/faultTolerantFrequentPatterns/basic/FTApriori.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>                       |
| FTFPGrowth (under development) <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/faultTolerantFrequentPatterns/basic/FTFPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |

#### 1.6. Coverage pattern mining (under development)

| Basic                                                                                                                                                                                                                                             |
|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| CMine <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/coveragePattern/basic/CMine.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>       |
| CMine++ <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/coveragePattern/basic/CMinePlus.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |

### 2. Pattern mining in binary temporal databases

#### 2.1. Periodic-frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/periodicFrequentPatternMining.html)

| Basic                                                                                                                                                                                                                                                              | Closed                                                                                                                                                                                                                                                  | Maximal                                                                                                                                                                                                                                                           | Top-K                                                                                                                                                                                                                                                      |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| PFP-growth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/periodicFrequentPattern/basic/PFPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>       | CPFP <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/periodicFrequentPattern/closed/CPFPMiner.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | maxPF-growth<a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/periodicFrequentPattern/maximal/MaxPFGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | kPFPMiner <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/periodicFrequentPattern/topk/kPFPMiner.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |
| PFP-growth++ <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/periodicFrequentPattern/basic/PFPGrowthPlus.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |                                                                                                                                                                                                                                                         | Topk-PFP<a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/periodicFrequentPattern/topk/TopKPFP.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>            |
| PS-growth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/periodicFrequentPattern/basic/PSGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>         |                                                                                                                                                                                                                                                         |                                                                                                                                                                                                                                                                   |
| PFP-ECLAT <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/periodicFrequentPattern/basic/PFECLAT.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>           |                                                                                                                                                                                                                                                         |                                                                                                                                                                                                                                                                   |
 | PFPM-Compliments <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/periodicFrequentPattern/basic/PFPMC.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>     |                                                                                                                                                                                                                                                         |                                                                                                                                                                                                                                                                   |

#### 2.2. Local periodic pattern mining: [Sample](https://udaylab.github.io/PAMI/localPeriodicPatternMining.html)

| Basic                                                                                                                                                                                                                                                                             |
|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| LPPGrowth  (under development) <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/localPeriodicPattern/basic/LPPgrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>     |
| LPPMBreadth (under development) <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/localPeriodicPattern/basic/LPPM_breadth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |
| LPPMDepth   (under development) <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/localPeriodicPattern/basic/LPPM_depth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>   |

#### 2.3. Partial periodic-frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/partialPeriodicFrequentPattern.html)

| Basic                                                                                                                                                                                                                                                               |
|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| GPF-growth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/partialPeriodicFrequentPattern/basic/GPFgrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |
| PPF-DFS <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/partialPeriodicFrequentPattern/basic/PPF_DFS.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>      |
| [GPPF-DFS](PAMI/partialPeriodicFrequentPattern/basic/GPPF_DFS.py) ([paper](https://doi.org/10.1109/ACCESS.2025.3581769)) |


#### 2.4. Partial periodic pattern mining: [Sample](https://udaylab.github.io/PAMI/partialPeriodicPatternMining.html)

| Basic                                                                                                                                                                                                                                                           | Closed                                                                                                                                                                                                                                                    | Maximal                                                                                                                                                                                                                                                           | topK                                                                                                                                                                                                                                                                | CUDA                                                                                                                                                                                                                                                                            |
|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 3P-growth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/partialPeriodicPattern/basic/PPPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>      | 3P-close <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/partialPeriodicPattern/closed/PPPClose.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | max3P-growth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/partialPeriodicPattern/maximal/Max3PGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | topK-3P growth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/partialPeriodicPattern/topk/Topk_PPPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | cuGPPMiner (under development) <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/partialPeriodicPattern/cuda/cuGPPMiner.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |                                                                                                                                                                                                                                  |                                                                                                                                  |               | |
| 3P-ECLAT <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/partialPeriodicPattern/basic/PPP_ECLAT.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>       |                                                                                                                                                                                                                                                           |                                                                                                                                                                                                                                                                   |                                                                                                                                                                                                                                                                     | gPPMiner (under development)  <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/partialPeriodicPattern/cuda/gPPMiner.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>    |
| G3P-Growth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/partialPeriodicPattern/basic/GThreePGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |                                                                                                                                                                                                                                                           |                                                                                                                                                                                                                                                                   |                                                                                                                                                                                                                                                                     |                                                                                                                                                                                                                                                                                 |


#### 2.5. Periodic correlated pattern mining: [Sample](https://udaylab.github.io/PAMI/periodicCorrelatedPatternMining.html)

| Basic                                                                                                                                                                                                                                                            |
|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| EPCP-growth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/periodicCorrelatedPattern/basic/EPCPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |

#### 2.6. Stable periodic pattern mining: [Sample](https://udaylab.github.io/PAMI/stablePeriodicPatterns.html)

| Basic                                                                                                                                                                                                                                                           | TopK  |
|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------|
| SPP-growth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/stablePeriodicPatterns/basic/SPPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | TSPIN <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/stablePeriodicPatterns/topk/TSPIN.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>|
| SPP-ECLAT <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/stablePeriodicPatterns/basic/SPPECLAT.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>   |       |

#### 2.7. Recurring pattern mining: [Sample](https://udaylab.github.io/PAMI/RecurringPatterns.html)

| Basic                                                                                                                                                                                                                                               |
|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| RPgrowth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/recurringPatterns/basic/RPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |


### 3. Mining patterns from binary Geo-referenced (or spatiotemporal) databases

#### 3.1. Geo-referenced frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/frequentSpatialPatternMining.html)

| Basic                                                                                                                                                                                                                                                                   |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| spatialECLAT  <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/georeferencedFrequentPattern/basic/SpatialECLAT.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |
| FSP-growth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/georeferencedFrequentPattern/basic/FSPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>       |

#### 3.2. Geo-referenced periodic frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/periodicFrequentSpatial.html)

| Basic                                                                                                                                                                                                                                                                    |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| GPFPMiner <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/georeferencedPeriodicFrequentPattern/basic/GPFPMiner.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |
| PFS-ECLAT <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/georeferencedPeriodicFrequentPattern/basic/PFS_ECLAT.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |
| ST-ECLAT <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/georeferencedPeriodicFrequentPattern/basic/STECLAT.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>    |

#### 3.3. Geo-referenced partial periodic pattern mining:[Sample](https://udaylab.github.io/PAMI/partialPeriodicSpatialPatternMining.html)

| Basic                                                                                                                                                                                                                                                                |
|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| STECLAT <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/georeferencedPeriodicFrequentPattern/basic/STECLAT.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |


### 4. Mining patterns from Utility (or non-binary) databases

#### 4.1. High utility pattern mining:   [Sample](https://udaylab.github.io/PAMI/highUtilityPatternMining.html)

| Basic    |
|----------|
| EFIM  <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/highUtilityPattern/basic/EFIM.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>   |
| HMiner <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/highUtilityPattern/basic/HMiner.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |
| UPGrowth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/highUtilityPattern/basic/UPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>|

#### 4.2. High utility frequent pattern mining:  [Sample](https://udaylab.github.io/PAMI/highUtiltiyFrequentPatternMining.html)

| Basic                                                                                                                                                                                                                                                   |
|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| HUFIM <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/highUtilityFrequentPatterns/basic/HUFIM.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |


#### 4.3. High utility geo-referenced frequent pattern mining:  [Sample](https://udaylab.github.io/PAMI/highUtilitySpatialPatternMining.html)

| Basic                                                                                                                                                                                                                                                                 |
|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| SHUFIM <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/highUtilityGeoreferencedFrequentPattern/basic/SHUFIM.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |

#### 4.4. High utility spatial pattern mining:  [Sample](https://udaylab.github.io/PAMI/highUtilitySpatialPatternMining.html)

| Basic                                                                                                                                                                                                                                                    | topk                                                                                                                                                                                                                                                     |
|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| HDSHIM <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/highUtilitySpatialPattern/basic/HDSHUIM.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | TKSHUIM <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/highUtilitySpatialPattern/topK/TKSHUIM.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |
| SHUIM  <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/highUtilitySpatialPattern/basic/SHUIM.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>   |


#### 4.5. Relative High utility pattern mining: [Sample](https://github.com/UdayLab/PAMI/blob/main/sampleManuals/mainManuals/relativeUtility.html)

| Basic                                                                                                                                                                                                                                                  |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| RHUIM <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/relativeHighUtilityPattern/basic/RHUIM.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | 


#### 4.6. Weighted frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/weightedFrequentPattern.html)

| Basic                                                                                                                                                                                                                                               |
|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| WFIM  <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/weightedFrequentPatterns/basic/WFIM.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |


#### 4.7. Weighted frequent regular pattern mining: [Sample](https://udaylab.github.io/PAMI/weightedFrequentRegularPatterns.html)

| Basic                                                                                                                                                                                                                                                          |
|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| WFRIMiner <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/weightedFrequentRegularPatterns/basic/WFRI.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |


#### 4.8. Weighted frequent neighbourhood pattern mining: [Sample](https://udaylab.github.io/PAMI/weightedSpatialFrequentPattern.html)

| Basic       |
|-------------|
| SSWFPGrowth |

### 5. Mining  patterns from fuzzy transactional/temporal/geo-referenced databases
#### 5.1. Fuzzy Frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/fuzzyFrequentPatternMining.html)

| Basic                                                                                                                                                                                                                                                   | CUDA |
|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------|
| FFI-Miner <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/fuzzyFrequentPattern/basic/FFIMiner.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | cuFFIMiner |
| [MFFI-Miner](./PAMI/fuzzyFrequentPattern/basic/MFFIMiner.py) <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/fuzzyFrequentPattern/basic/MFFIMiner.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | [cuMFFIMiner](./PAMI/fuzzyFrequentPattern/cuda/cuMFFIMiner.py) |


#### 5.2. Fuzzy correlated pattern mining: [Sample](https://udaylab.github.io/PAMI/fuzzyCorrelatedPatternMining.html)

| Basic                                                                                                                                                                                                                                                       |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| FCP-growth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/fuzzyCorrelatedPattern/basic/FCPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |


#### 5.3. Fuzzy geo-referenced frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/fuzzyFrequentSpatialPatternMining.html)

| Basic                                                                                                                                                                                                                                                                  |
|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| FFSP-Miner <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/fuzzyGeoreferencedFrequentPattern/basic/FFSPMiner.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |

#### 5.4. Fuzzy periodic frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/fuzzyPeriodicFrequentPatternMining.html)

| Basic                                                                                                                                                                                                                                                             |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| FPFP-Miner <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/fuzzyPeriodicFrequentPattern/basic/FPFPMiner.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |

#### 5.5. Fuzzy geo-referenced periodic frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/fuzzySpatialPeriodicFrequentPatternMining.html)

| Basic                                                                                                                                                                                                                                                                                                 |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| FGPFP-Miner (under development) <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/fuzzyGeoreferencedPeriodicFrequentPattern/basic/FGPFP_miner.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |

### 6. Mining patterns from uncertain transactional/temporal/geo-referenced databases


#### 6.1. Uncertain frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/uncertainFrequentPatternMining.html)

| Basic                                                                                                                                                                                                                                                   | top-k |
|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------|
| PUF <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/uncertainFrequentPatterns/basic/PUFGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | TUFP  |
| TubeP  <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/uncertainFrequentPatterns/basic/TubeP.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>  |       |
| TubeS  <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/uncertainFrequentPatterns/basic/TubeS.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>  |       | 
| UVEclat                                                                                                                                                                                                                                                 |       |

#### 6.2. Uncertain periodic frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/uncertainPeriodicFrequentPatternMining.html)

| Basic                                                                                                                                                                                                                                                                          |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| UPFP-growth <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/uncertainPeriodicFrequentPatterns/basic/UPFPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>       |
| UPFP-growth++ <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/uncertainPeriodicFrequentPatterns/basic/UPFPGrowthPlus.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |


#### 6.3. Uncertain Weighted frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/weightedUncertainFrequentPatterns.html)

| Basic                                                                                                                                                                                                                                                 |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| WUFIM <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/uncertainWeightedFrequent/basic/WUFIM.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |

### 7. Mining patterns from sequence databases

#### 7.1. Sequence frequent pattern mining: [Sample](https://udaylab.github.io/PAMI/sequentialFrequentPatternMining.html)
    
| Basic                                                                                                                                                                                                                                                       |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| SPADE <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/sequencePatternMining/basic/SPADE.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a>           |
| PrefixSpan <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/sequencePatternMining/basic/prefixSpan.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |


#### 7.2. Geo-referenced Frequent Sequence Pattern mining

| Basic                                                                                                                                                                                                                                                                                         |
|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| GFSP-Miner (under development)<a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/georeferencedFrequentSequencePattern/basic/GFSP_miner.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |

### 8. Mining patterns from multiple timeseries databases

#### 8.1. Partial periodic pattern mining (under development)

| Basic                                                                                                                                                                                                                                                                                             |
|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| PP-Growth (under development) <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/partialPeriodicPatternInMultipleTimeSeries/basic/PPGrowth.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |

## 9. Mining interesting patterns from Streams

1. Frequent pattern mining

| Basic         |
|---------------|
 | to be written |

2. High utility pattern mining

| Basic |
|-------|
 | HUPMS |


## 10. Mining patterns from contiguous character sequences (E.g., DNA, Genome, and Game sequences)

#### 10.1. Contiguous Frequent Patterns

| Basic                                                                                                                                                                                                                                                                   |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| PositionMining <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/contiguousFrequentPattern/basic/PositionMining.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |

## 11. Mining patterns from Graphs

#### 11.1. Frequent sub-graph mining
| Basic                                                                                                                                                                                                                                      | topk                                                                                                                                                                                                                                  |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
 | Gspan <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/subgraphMining/basic/gspan.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> | TKG <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/subgraphMining/topk/tkg.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |

#### 11.2. Graph transactional coverage pattern mining
| Basic                                                                                                                                                                                                                                                       |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| GTCP<a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/graphTransactionalCoveragePatterns/basic/GTCP.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/> </a> |

## 12. Additional Features

#### 12.1. Creation of synthetic databases

| Database type                                                                                                                                                                                                                                                                        |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Transactional database <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/extras/syntheticDataGenerators/TransactionalDatabase.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> | |
| Temporal database <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/extras/syntheticDataGenerators/TemporalDatabase.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>           |
| Utility database (coming soon)                                                                                                                                                                                                                                                       |
| spatio-transactional database (coming soon)                                                                                                                                                                                                                                          |
| spatio-temporal database (coming soon)                                                                                                                                                                                                                                               |
| fuzzy transactional database (coming soon)                                                                                                                                                                                                                                           |
| fuzzy temporal database (coming soon)                                                                                                                                                                                                                                                |
| Sequence database generator (coming soon)                                                                                                                                                                                                                                            |


#### 12.2. Converting a dataframe into a specific database type
| Approaches                                                                                                                                                                                                                                                   |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Dense dataframe to databases <a target="_blank" href="https://colab.research.google.com/github/udayLab/PAMI/blob/main/notebooks/extras/DF2DB/denseDF2DB.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> |
| Sparse dataframe to databases (coming soon)                                                                                                                                                                                                                  |


#### 12.3. Gathering the statistical details of a database
| Approaches                                                                                                                                                                                                                                                        |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Transactional database <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/extras/stats/TransactionalDatabase.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> |
| Temporal database <a target="_blank" href="https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/extras/stats/TemporalDatabase.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>           |
| Utility database (coming soon)                                                                                                                                                                                                                                    |

#### 12.4. Convertors
| Approaches                 |
|----------------------------|
| Subgraphs2FlatTransactions |
| CSV2Parquet                |
| CSV2BitInteger             |
| CSV2Integer                |



#### 12.4. Generating Latex code for the experimental results
| Approaches               |
|--------------------------|
| Latex code (coming soon) |

***

# Real World Case Studies

1. Air pollution analytics <a target="_blank" href="https://colab.research.google.com/github/udayLab/PAMI/blob/main/notebooks/airPollutionAnalytics.ipynb"> <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>


[Go to Top](#table-of-contents)
