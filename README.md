<div align="center">

![PAMI Agent-AI: From Data to Discovery. A robot genie in a magician's dress with the letters KDD holds the wand PAMI and asks a data scientist beside a database: What's your wish? 158 algorithms, 47 pattern families, 34+ synthetic data generators, free and open source. Agentic, ReAct, intent handling, works with LLMs. Four steps: plan, approve, mine, explain.](images/newBanner_v2.png)

[![PyPI](https://img.shields.io/pypi/v/PAMI)](https://pypi.org/project/pami/) [![Python versions](https://img.shields.io/pypi/pyversions/PAMI)](https://pypi.org/project/pami/) [![Wheel](https://img.shields.io/pypi/wheel/PAMI)](https://pypi.org/project/pami/#files) [![Status](https://img.shields.io/pypi/status/PAMI)](https://pypi.org/project/pami/) [![Python implementation](https://img.shields.io/pypi/implementation/PAMI)](https://pypi.org/project/pami/) [![GitHub license](https://img.shields.io/github/license/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/blob/main/LICENSE) [![License: AGPL v3 or later](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue)](https://github.com/UdayLab/PAMI/blob/main/LICENSE) [![CI](https://github.com/UdayLab/PAMI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/UdayLab/PAMI/actions/workflows/ci.yml) [![Correctness benchmark](https://github.com/UdayLab/PAMI/actions/workflows/correctness-benchmark.yml/badge.svg?branch=main)](https://github.com/UdayLab/PAMI/actions/workflows/correctness-benchmark.yml) [![CodeQL](https://github.com/UdayLab/PAMI/actions/workflows/github-code-scanning/codeql/badge.svg)](https://github.com/UdayLab/PAMI/actions/workflows/github-code-scanning/codeql) [![Tested with pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/UdayLab/PAMI/tree/main/tests) [![Documentation](https://readthedocs.org/projects/pami-1/badge/?version=latest)](https://pami-1.readthedocs.io/en/latest/?badge=latest) [![Website](https://github.com/UdayLab/PAMI/actions/workflows/website.yml/badge.svg?branch=main)](https://github.com/UdayLab/PAMI/actions/workflows/website.yml) [![Dependabot updates](https://github.com/UdayLab/PAMI/actions/workflows/dependabot/dependabot-updates/badge.svg)](https://github.com/UdayLab/PAMI/actions/workflows/dependabot/dependabot-updates) [![Algorithms: 158](https://img.shields.io/badge/algorithms-158-6A5ACD)](#installation) [![GPU: CUDA](https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white)](#installation) [![Apache Spark](https://img.shields.io/badge/distributed-Apache%20Spark-E25A1C?logo=apachespark&logoColor=white)](#installation) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/) [![Downloads](https://static.pepy.tech/badge/pami)](https://pepy.tech/project/pami) [![Downloads per month](https://static.pepy.tech/badge/pami/month)](https://pepy.tech/project/pami) [![Downloads per week](https://static.pepy.tech/badge/pami/week)](https://pepy.tech/project/pami) [![GitHub stars](https://img.shields.io/github/stars/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/stargazers) [![GitHub forks](https://img.shields.io/github/forks/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/network) [![Contributors](https://img.shields.io/github/contributors/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/graphs/contributors) [![Last commit](https://img.shields.io/github/last-commit/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/commits/main) [![Issues](https://img.shields.io/github/issues/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/issues) [![Open pull requests](https://img.shields.io/github/issues-pr/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/pulls) [![Pull requests welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)](https://github.com/UdayLab/PAMI/blob/main/CONTRIBUTING.md) [![JMLR](https://img.shields.io/badge/JMLR-25%28209%29%3A1--6%2C%202024-blue)](https://jmlr.org/papers/v25/22-1026.html)

</div>

**PAMI Agent-AI** is a free, open source library that finds the patterns hidden in data: what is bought together, which streets are congested at the same hours, which symptoms return at regular intervals. It joins two things:

- **PAMI**, a Python library with **158 algorithms** for **47 families of patterns** in transactions, time series, locations, sequences, graphs and other data. It runs on ordinary computers, NVIDIA GPUs and Apache Spark clusters.
- **Agent-AI**, an agent and two chats on top of it. Say in your own words what you want to learn; it examines your data, proposes an algorithm with its thresholds, waits for your approval, and explains the result. The language model only advises: PAMI computes the patterns, and the model never sees the rows of your data.

For 34 of the 47 families, the agent also checks the result exactly: it proves that no pattern is wrong or missing, or names those that are. The framework of the agent is called **CertiPAMI** (Certified PAttern MIning): it reads a request twice, lets the data decide between two readings, and certifies the result. [How it works](https://udaylab.github.io/PAMI/agent/framework.html) PAMI was started in 2020 and is developed at the [University of Aizu](https://u-aizu.ac.jp/en/), Japan.

![Overview: five ways to work, 158 algorithms for nine kinds of data and tasks, the results, and the optional language model](images/pamiOverview.jpg)

## Architecture

Four layers lead from the data to an answer. You can enter at any of the ways at the top: with a question in plain words, or with Python code that calls an algorithm directly.

![Architecture of PAMI in four layers. 1: ways to use it, the browser, the chat, the agent, other AI programs and Python code. 2: Agent-AI, which understands, plans, asks for approval, mines, certifies and explains, with a language model that only advises. 3: the library with 158 algorithms in 47 pattern families, on CPU, GPU and Spark. 4: the data, from files, DataFrames and company databases.](images/pamiArchitecture.jpg)

## Installation

PAMI needs [Python](https://www.python.org/downloads/) 3.10 or later, on Windows, macOS or Linux. New to Python? The [setup guide](tutorial/setup.md) shows every step.

```shell
pip install pami
```

To update PAMI to the newest version, add `--upgrade`. This is enough for most users. The other options add one ability each:

| Type this | What you can do then |
|---|---|
| `pip install pami` | run 122 of the 158 algorithms, from Python or a terminal; use the agent, both chats, a free language model on your own computer, data generators, statistics and plots |
| `pip install "pami[formats]"` | also read Excel, Parquet, Feather and Avro files |
| `pip install "pami[agent]"` | also talk to Claude, with your own Anthropic account |
| `pip install "pami[fast]"` | also run the 5 compiled, multi-threaded algorithms for places |
| `pip install "pami[maps]"` | also draw maps, and find neighbours by the distance on the globe |
| `pip install "pami[spark]"` | also run the 7 algorithms for Apache Spark clusters (needs Java 17 or later) |
| `pip install "pami[gpu]"` | also run the 24 algorithms for NVIDIA GPUs (needs CUDA) |
| `pip install "pami[all]"` | all of the above except the GPU algorithms |
| [Open a notebook in Google Colab](notebooks/README.md) | try every algorithm in the browser, without an installation |
| `git clone https://github.com/UdayLab/PAMI.git`<br>`cd PAMI`<br>`pip install -e ".[test]"` | change PAMI and test your own algorithm |

Several options go together: `pip install "pami[formats,agent]"`. The agent and the chats need version 2026.12.26.1 or later; `pip show pami` prints yours.

<details>
<summary><b>What each option installs</b></summary>

Add one or more extras in brackets, separated by commas, for example `pip install "pami[formats,agent]"`.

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
| `dev` | twine, setuptools, build, pyyaml | building and publishing the package |
| `documents` | pypdf | Reading PDF files in PAMI.chat and PAMI.gui; Word, PowerPoint and other formats need no package |
| `agent` | anthropic | Claude as the language model of PAMI.chat, PAMI.gui, PAMI.agent and PAMI.assistant (AnthropicProvider); the local open-weight model needs no Python package |
| `all` | every extra above except `gpu` and `rapids` | a complete installation on a machine without a GPU |

</details>

## Manuals for users

[![Which group are you? Beginner, intermediate, master and expert, each with its tool](tutorial/images/levels.jpg)](tutorial/README.md)

| You are | You want to | Your manual | With Agent-AI |
|---|---|---|---|
| 🌱 a **beginner** | find patterns by clicking, without programming | [Beginner](tutorial/beginner.md) | [In the browser](https://udaylab.github.io/PAMI/agent/browser.html) |
| 🚀 **intermediate** | mine your own files with a little Python | [Intermediate](tutorial/intermediate.md) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/tutorial/notebooks/intermediate.ipynb) | [In the terminal](https://udaylab.github.io/PAMI/agent/terminal.html) |
| 🎯 a **master** | choose the right pattern, prepare raw data and trust the result | [Master](tutorial/master.md) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/tutorial/notebooks/master.ipynb) | [In Python](https://udaylab.github.io/PAMI/agent/python.html) |
| 🔬 an **expert** | scale up, automate, and write your own algorithm | [Expert](tutorial/expert.md) | [Build with it](https://udaylab.github.io/PAMI/agent/build.html) |

For everyone: [the ideas in pictures](https://pami-1.readthedocs.io/en/latest/learn/ideas.html) · [language models and agents explained](https://udaylab.github.io/PAMI/agent/concepts.html) · [exercises with solutions](tutorial/exercises.md) · [cheat sheet to print](tutorial/cheatsheet.pdf) · [help](tutorial/help.md)

## Documentation for coders

| You want to | Read | You will find |
|---|---|---|
| **use PAMI in a program** | [First patterns in Python](https://udaylab.github.io/PAMI/start/python.html) and the [API reference](https://pami-1.readthedocs.io/en/latest/api/index.html) | every algorithm with its parameters, steps, references and an example |
| **run it in scripts and on servers** | [The command line](https://pami-1.readthedocs.io/en/latest/user_guide/terminal.html) | commands, limits of time and memory, exit codes |
| **build an application with the agent** | [Build with it](https://udaylab.github.io/PAMI/agent/build.html) and the [guide to the agent](https://pami-1.readthedocs.io/en/latest/user_guide/agent.html) | how to call the agent, plug in a model, and check what another program has found |
| **write your own algorithm** | [Your first algorithm](https://udaylab.github.io/PAMI/code/algorithm.html) and [how a miner is built](https://pami-1.readthedocs.io/en/latest/user_guide/miners.html) | a complete algorithm in 30 lines, the base classes, and the tests |
| **document your code** | [Template of the docstrings](https://pami-1.readthedocs.io/en/latest/contributing/docstrings.html) | which sections a docstring needs; the notebook and the pages of an algorithm are made from it |
| **add it to PAMI** | [CONTRIBUTING.md](CONTRIBUTING.md) and [Contribute](https://udaylab.github.io/PAMI/code/contribute.html) | the way from a fork to a pull request, and the checks that a change must pass |
| **run experiments** | [Experiments](https://pami-1.readthedocs.io/en/latest/user_guide/experiments.html) | fair measurements of runtime, memory and energy, and figures for a paper |

## A sample program

Copy this program into a file, or into a [notebook](https://colab.research.google.com/), and run it. Each inner list is one receipt.

```python
import pandas as pd
from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

baskets = pd.DataFrame({"Transactions": [
    ["bread", "milk", "butter"],
    ["bread", "milk"],
    ["bread", "butter", "jam"],
    ["milk", "cereal"],
    ["bread", "milk", "butter", "jam"],
]})

miner = FPGrowth(baskets, minSup=3)      # patterns in at least 3 receipts
miner.mine()
print(miner.getPatternsAsDataFrame())
miner.save("patterns.txt")
```

![Animation: the program above and its output, a table of five patterns with their supports](images/pamiQuickStart.gif)

The result says that bread is in four receipts, and that bread and butter are together in three:

| Patterns | Support |
|---|---|
| bread | 4 |
| milk | 4 |
| butter | 3 |
| bread, milk | 3 |
| bread, butter | 3 |

Every algorithm is used in the same way: create it with the data and its thresholds, call `mine()`, and read the patterns. To use your own file, give its name instead of the data frame: `FPGrowth("purchases.csv", minSup=3, sep=",")`.

[![Open FPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/basic/FPGrowth.ipynb) runs a similar program in your browser.

The agent does the same without a program. It advises `minSup`, compares algorithms on a sample, asks for your approval, checks the result and writes a report:

```shell
python -m PAMI.agent --database purchases.txt --family frequentPattern
```

![A recorded run in a terminal: PAMI.agent plans a run on 88,125 receipts, waits for approval, finds 203 patterns in 0.583 seconds and validates them](images/pamiAgent.gif)

*A recorded run on the public dataset Retail; the waiting times are shortened, and the notice of the first start is left out.*

## Menus

**Website.** Each button opens a tab of the [website](https://udaylab.github.io/PAMI/).

[![Start](https://img.shields.io/badge/🚀%20Start-0a3f9e?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#start) [![Use it](https://img.shields.io/badge/💬%20Use%20it-1f3a9a?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#use-it) [![Agent-AI](https://img.shields.io/badge/🤖%20Agent--AI-2b1e8a?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#agent-ai) [![Find my pattern](https://img.shields.io/badge/🔍%20Find%20my%20pattern-4a1f9c?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#find-my-pattern) [![Help](https://img.shields.io/badge/❓%20Help-6421ae?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#help) [![Cite](https://img.shields.io/badge/📖%20Cite-7a22c2?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#cite)

| Menu | What is there |
|---|---|
| 📓 **Notebooks** | [one for every algorithm, data generator and tool](#notebooks), below · [the same list on a page](notebooks/README.md) |
| 🌐 **Web pages** | [Start](https://udaylab.github.io/PAMI/start/index.html) · [PAMI Agent-AI](https://udaylab.github.io/PAMI/agent/index.html) · [Patterns](https://udaylab.github.io/PAMI/patterns/index.html) · [For coders](https://udaylab.github.io/PAMI/code/index.html) |
| 📚 **Reference** | [Documentation](https://pami-1.readthedocs.io) · [User guide](https://pami-1.readthedocs.io/en/latest/user_guide/index.html) · [All algorithms](https://pami-1.readthedocs.io/en/latest/api/index.html) · [Valid parameters](https://pami-1.readthedocs.io/en/latest/api/constraints.html) |
| 🎓 **Learning** | [Tutorial](tutorial/README.md) · [All pattern types in pictures](tutorial/patterns.md) · [How algorithms work](https://pami-1.readthedocs.io/en/latest/learn/algorithms.html) · [Video course](https://www.youtube.com/playlist?list=PLKP768gjVJmDer6MajaLbwtfC9ULVuaCZ) |
| 🗂️ **Data** | [Datasets to download](docs/data/datasets.md) · [Make synthetic data](https://udaylab.github.io/PAMI/data/synthetic.html) · [Formats](https://pami-1.readthedocs.io/en/latest/user_guide/databases.html) |
| 🏭 **Applications** | [Air pollution analytics](notebooks/airPollutionAnalytics.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/airPollutionAnalytics.ipynb) |
| 🛠️ **Project** | [Changelog](CHANGELOG.md) · [Roadmap](ROADMAP.md) · [How an algorithm is added](images/pamiDevelopmentSteps.png) · [Discussions](https://github.com/UdayLab/PAMI/discussions) · [Issues](https://github.com/UdayLab/PAMI/issues) |

### Notebooks

Open a kind of data below. **A button opens the notebook in Google Colab**, where you can run it without an installation (you need a Google account). Each notebook explains one algorithm or tool, runs a small example that you can check by hand, and lists the parameters.

<!-- notebooks:start -->
<details>
<summary><b>Transactional databases: 40 notebooks</b></summary>

Each transaction is a set of items.

| Patterns | Algorithm | Variant | Open |
|---|---|---|---|
| [Frequent patterns](https://pami-1.readthedocs.io/en/latest/api/frequentPattern.html) | [Apriori](notebooks/algorithms/frequentPattern/basic/Apriori.ipynb) | Complete set | [![Open Apriori in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/basic/Apriori.ipynb) |
|  | [Aprioribitset](notebooks/algorithms/frequentPattern/basic/Aprioribitset.ipynb) | Complete set | [![Open Aprioribitset in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/basic/Aprioribitset.ipynb) |
|  | [ECLAT](notebooks/algorithms/frequentPattern/basic/ECLAT.ipynb) | Complete set | [![Open ECLAT in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/basic/ECLAT.ipynb) |
|  | [ECLATbitset](notebooks/algorithms/frequentPattern/basic/ECLATbitset.ipynb) | Complete set | [![Open ECLATbitset in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/basic/ECLATbitset.ipynb) |
|  | [ECLATDiffset](notebooks/algorithms/frequentPattern/basic/ECLATDiffset.ipynb) | Complete set | [![Open ECLATDiffset in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/basic/ECLATDiffset.ipynb) |
|  | [FPGrowth](notebooks/algorithms/frequentPattern/basic/FPGrowth.ipynb) | Complete set | [![Open FPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/basic/FPGrowth.ipynb) |
|  | [BinaryApriori](notebooks/algorithms/frequentPattern/binary/BinaryApriori.ipynb) | Binary databases | [![Open BinaryApriori in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/binary/BinaryApriori.ipynb) |
|  | [BinaryECLAT](notebooks/algorithms/frequentPattern/binary/BinaryECLAT.ipynb) | Binary databases | [![Open BinaryECLAT in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/binary/BinaryECLAT.ipynb) |
|  | [BinaryFPGrowth](notebooks/algorithms/frequentPattern/binary/BinaryFPGrowth.ipynb) | Binary databases | [![Open BinaryFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/binary/BinaryFPGrowth.ipynb) |
|  | [CHARM](notebooks/algorithms/frequentPattern/closed/CHARM.ipynb) | Closed patterns | [![Open CHARM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/closed/CHARM.ipynb) |
|  | [cuApriori](notebooks/algorithms/frequentPattern/cuda/cuApriori.ipynb) | GPU (CUDA) | [![Open cuApriori in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/cuda/cuApriori.ipynb) |
|  | [cuAprioriBit](notebooks/algorithms/frequentPattern/cuda/cuAprioriBit.ipynb) | GPU (CUDA) | [![Open cuAprioriBit in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/cuda/cuAprioriBit.ipynb) |
|  | [cudaAprioriGCT](notebooks/algorithms/frequentPattern/cuda/cudaAprioriGCT.ipynb) | GPU (CUDA) | [![Open cudaAprioriGCT in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/cuda/cudaAprioriGCT.ipynb) |
|  | [cudaAprioriTID](notebooks/algorithms/frequentPattern/cuda/cudaAprioriTID.ipynb) | GPU (CUDA) | [![Open cudaAprioriTID in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/cuda/cudaAprioriTID.ipynb) |
|  | [cudaEclatGCT](notebooks/algorithms/frequentPattern/cuda/cudaEclatGCT.ipynb) | GPU (CUDA) | [![Open cudaEclatGCT in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/cuda/cudaEclatGCT.ipynb) |
|  | [cuEclat](notebooks/algorithms/frequentPattern/cuda/cuEclat.ipynb) | GPU (CUDA) | [![Open cuEclat in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/cuda/cuEclat.ipynb) |
|  | [cuEclatBit](notebooks/algorithms/frequentPattern/cuda/cuEclatBit.ipynb) | GPU (CUDA) | [![Open cuEclatBit in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/cuda/cuEclatBit.ipynb) |
|  | [GenMax](notebooks/algorithms/frequentPattern/maximal/GenMax.ipynb) | Maximal patterns | [![Open GenMax in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/maximal/GenMax.ipynb) |
|  | [MaxFPGrowth](notebooks/algorithms/frequentPattern/maximal/MaxFPGrowth.ipynb) | Maximal patterns | [![Open MaxFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/maximal/MaxFPGrowth.ipynb) |
|  | [MaxMiner](notebooks/algorithms/frequentPattern/maximal/MaxMiner.ipynb) | Maximal patterns | [![Open MaxMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/maximal/MaxMiner.ipynb) |
|  | [ADFPGrowth](notebooks/algorithms/frequentPattern/pyspark/ADFPGrowth.ipynb) | Distributed (PySpark) | [![Open ADFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/pyspark/ADFPGrowth.ipynb) |
|  | [parallelApriori](notebooks/algorithms/frequentPattern/pyspark/parallelApriori.ipynb) | Distributed (PySpark) | [![Open parallelApriori in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/pyspark/parallelApriori.ipynb) |
|  | [parallelECLAT](notebooks/algorithms/frequentPattern/pyspark/parallelECLAT.ipynb) | Distributed (PySpark) | [![Open parallelECLAT in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/pyspark/parallelECLAT.ipynb) |
|  | [parallelFPGrowth](notebooks/algorithms/frequentPattern/pyspark/parallelFPGrowth.ipynb) | Distributed (PySpark) | [![Open parallelFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/pyspark/parallelFPGrowth.ipynb) |
|  | [FAE](notebooks/algorithms/frequentPattern/topk/FAE.ipynb) | Top-k patterns | [![Open FAE in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/frequentPattern/topk/FAE.ipynb) |
| [Correlated patterns](https://pami-1.readthedocs.io/en/latest/api/correlatedPattern.html) | [CoMine](notebooks/algorithms/correlatedPattern/basic/CoMine.ipynb) | Complete set | [![Open CoMine in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/correlatedPattern/basic/CoMine.ipynb) |
|  | [CoMinePlus](notebooks/algorithms/correlatedPattern/basic/CoMinePlus.ipynb) | Complete set | [![Open CoMinePlus in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/correlatedPattern/basic/CoMinePlus.ipynb) |
|  | [CorrelatedECLAT](notebooks/algorithms/correlatedPattern/basic/CorrelatedECLAT.ipynb) | Complete set | [![Open CorrelatedECLAT in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/correlatedPattern/basic/CorrelatedECLAT.ipynb) |
| [Fault-tolerant frequent patterns](https://pami-1.readthedocs.io/en/latest/api/faultTolerantFrequentPattern.html) | [FTApriori](notebooks/algorithms/faultTolerantFrequentPattern/basic/FTApriori.ipynb) | Complete set | [![Open FTApriori in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/faultTolerantFrequentPattern/basic/FTApriori.ipynb) |
|  | [FTECLAT](notebooks/algorithms/faultTolerantFrequentPattern/basic/FTECLAT.ipynb) | Complete set | [![Open FTECLAT in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/faultTolerantFrequentPattern/basic/FTECLAT.ipynb) |
|  | [FTFPGrowth](notebooks/algorithms/faultTolerantFrequentPattern/basic/FTFPGrowth.ipynb) | Complete set | [![Open FTFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/faultTolerantFrequentPattern/basic/FTFPGrowth.ipynb) |
| [Frequent patterns with multiple minimum supports](https://pami-1.readthedocs.io/en/latest/api/multipleMinimumSupportBasedFrequentPattern.html) | [CFPGrowth](notebooks/algorithms/multipleMinimumSupportBasedFrequentPattern/basic/CFPGrowth.ipynb) | Complete set | [![Open CFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/multipleMinimumSupportBasedFrequentPattern/basic/CFPGrowth.ipynb) |
|  | [CFPGrowthPlus](notebooks/algorithms/multipleMinimumSupportBasedFrequentPattern/basic/CFPGrowthPlus.ipynb) | Complete set | [![Open CFPGrowthPlus in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/multipleMinimumSupportBasedFrequentPattern/basic/CFPGrowthPlus.ipynb) |
|  | [MSECLAT](notebooks/algorithms/multipleMinimumSupportBasedFrequentPattern/basic/MSECLAT.ipynb) | Complete set | [![Open MSECLAT in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/multipleMinimumSupportBasedFrequentPattern/basic/MSECLAT.ipynb) |
| [Relative frequent patterns](https://pami-1.readthedocs.io/en/latest/api/relativeFrequentPattern.html) | [RSFPGrowth](notebooks/algorithms/relativeFrequentPattern/basic/RSFPGrowth.ipynb) | Complete set | [![Open RSFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/relativeFrequentPattern/basic/RSFPGrowth.ipynb) |
| [Coverage patterns](https://pami-1.readthedocs.io/en/latest/api/coveragePattern.html) | [CMine](notebooks/algorithms/coveragePattern/basic/CMine.ipynb) | Complete set | [![Open CMine in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/coveragePattern/basic/CMine.ipynb) |
|  | [CPPG](notebooks/algorithms/coveragePattern/basic/CPPG.ipynb) | Complete set | [![Open CPPG in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/coveragePattern/basic/CPPG.ipynb) |
|  | [FuzzyCMine](notebooks/algorithms/coveragePattern/basic/FuzzyCMine.ipynb) | Complete set | [![Open FuzzyCMine in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/coveragePattern/basic/FuzzyCMine.ipynb) |
|  | [cuCMine](notebooks/algorithms/coveragePattern/cuda/cuCMine.ipynb) | GPU (CUDA) | [![Open cuCMine in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/coveragePattern/cuda/cuCMine.ipynb) |
| [Weighted frequent patterns](https://pami-1.readthedocs.io/en/latest/api/weightedFrequentPattern.html) | [WFIM](notebooks/algorithms/weightedFrequentPattern/basic/WFIM.ipynb) | Complete set | [![Open WFIM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/weightedFrequentPattern/basic/WFIM.ipynb) |

</details>

<details>
<summary><b>Temporal databases: 38 notebooks</b></summary>

Each transaction is a set of items with a timestamp.

| Patterns | Algorithm | Variant | Open |
|---|---|---|---|
| [Periodic-frequent patterns](https://pami-1.readthedocs.io/en/latest/api/periodicFrequentPattern.html) | [parallelPFPGrowth](notebooks/algorithms/periodicFrequentPattern/basic/parallelPFPGrowth.ipynb) (Spark) | Complete set | [![Open parallelPFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/periodicFrequentPattern/basic/parallelPFPGrowth.ipynb) |
|  | [PFECLAT](notebooks/algorithms/periodicFrequentPattern/basic/PFECLAT.ipynb) | Complete set | [![Open PFECLAT in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/periodicFrequentPattern/basic/PFECLAT.ipynb) |
|  | [PFPGrowth](notebooks/algorithms/periodicFrequentPattern/basic/PFPGrowth.ipynb) | Complete set | [![Open PFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/periodicFrequentPattern/basic/PFPGrowth.ipynb) |
|  | [PFPGrowthPlus](notebooks/algorithms/periodicFrequentPattern/basic/PFPGrowthPlus.ipynb) | Complete set | [![Open PFPGrowthPlus in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/periodicFrequentPattern/basic/PFPGrowthPlus.ipynb) |
|  | [PFPMC](notebooks/algorithms/periodicFrequentPattern/basic/PFPMC.ipynb) | Complete set | [![Open PFPMC in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/periodicFrequentPattern/basic/PFPMC.ipynb) |
|  | [PSGrowth](notebooks/algorithms/periodicFrequentPattern/basic/PSGrowth.ipynb) | Complete set | [![Open PSGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/periodicFrequentPattern/basic/PSGrowth.ipynb) |
|  | [CPFPMiner](notebooks/algorithms/periodicFrequentPattern/closed/CPFPMiner.ipynb) | Closed patterns | [![Open CPFPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/periodicFrequentPattern/closed/CPFPMiner.ipynb) |
|  | [cuGPFMiner](notebooks/algorithms/periodicFrequentPattern/cuda/cuGPFMiner.ipynb) | GPU (CUDA) | [![Open cuGPFMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/periodicFrequentPattern/cuda/cuGPFMiner.ipynb) |
|  | [gPFMinerBit](notebooks/algorithms/periodicFrequentPattern/cuda/gPFMinerBit.ipynb) | GPU (CUDA) | [![Open gPFMinerBit in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/periodicFrequentPattern/cuda/gPFMinerBit.ipynb) |
|  | [MaxPFGrowth](notebooks/algorithms/periodicFrequentPattern/maximal/MaxPFGrowth.ipynb) | Maximal patterns | [![Open MaxPFGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/periodicFrequentPattern/maximal/MaxPFGrowth.ipynb) |
|  | [parallelPFPGrowth](notebooks/algorithms/periodicFrequentPattern/pyspark/parallelPFPGrowth.ipynb) | Distributed (PySpark) | [![Open parallelPFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/periodicFrequentPattern/pyspark/parallelPFPGrowth.ipynb) |
|  | [kPFPMiner](notebooks/algorithms/periodicFrequentPattern/topk/kPFPMiner.ipynb) | Top-k patterns | [![Open kPFPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/periodicFrequentPattern/topk/kPFPMiner.ipynb) |
|  | [TopkPFPGrowth](notebooks/algorithms/periodicFrequentPattern/topk/TopkPFPGrowth.ipynb) | Top-k patterns | [![Open TopkPFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/periodicFrequentPattern/topk/TopkPFPGrowth.ipynb) |
| [Partial periodic patterns](https://pami-1.readthedocs.io/en/latest/api/partialPeriodicPattern.html) | [GThreePGrowth](notebooks/algorithms/partialPeriodicPattern/basic/GThreePGrowth.ipynb) | Complete set | [![Open GThreePGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicPattern/basic/GThreePGrowth.ipynb) |
|  | [PPP_ECLAT](notebooks/algorithms/partialPeriodicPattern/basic/PPP_ECLAT.ipynb) | Complete set | [![Open PPP_ECLAT in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicPattern/basic/PPP_ECLAT.ipynb) |
|  | [PPPGrowth](notebooks/algorithms/partialPeriodicPattern/basic/PPPGrowth.ipynb) | Complete set | [![Open PPPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicPattern/basic/PPPGrowth.ipynb) |
|  | [PPPClose](notebooks/algorithms/partialPeriodicPattern/closed/PPPClose.ipynb) | Closed patterns | [![Open PPPClose in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicPattern/closed/PPPClose.ipynb) |
|  | [cpucuGPPMiner](notebooks/algorithms/partialPeriodicPattern/cuda/cpucuGPPMiner.ipynb) | GPU (CUDA) | [![Open cpucuGPPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicPattern/cuda/cpucuGPPMiner.ipynb) |
|  | [cuGPPMiner](notebooks/algorithms/partialPeriodicPattern/cuda/cuGPPMiner.ipynb) | GPU (CUDA) | [![Open cuGPPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicPattern/cuda/cuGPPMiner.ipynb) |
|  | [gdscuGPPMiner](notebooks/algorithms/partialPeriodicPattern/cuda/gdscuGPPMiner.ipynb) | GPU (CUDA) | [![Open gdscuGPPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicPattern/cuda/gdscuGPPMiner.ipynb) |
|  | [gPPMiner](notebooks/algorithms/partialPeriodicPattern/cuda/gPPMiner.ipynb) | GPU (CUDA) | [![Open gPPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicPattern/cuda/gPPMiner.ipynb) |
|  | [Max3PGrowth](notebooks/algorithms/partialPeriodicPattern/maximal/Max3PGrowth.ipynb) | Maximal patterns | [![Open Max3PGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicPattern/maximal/Max3PGrowth.ipynb) |
|  | [parallel3PGrowth](notebooks/algorithms/partialPeriodicPattern/pyspark/parallel3PGrowth.ipynb) | Distributed (PySpark) | [![Open parallel3PGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicPattern/pyspark/parallel3PGrowth.ipynb) |
|  | [k3PMiner](notebooks/algorithms/partialPeriodicPattern/topk/k3PMiner.ipynb) | Top-k patterns | [![Open k3PMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicPattern/topk/k3PMiner.ipynb) |
| [Partial periodic-frequent patterns](https://pami-1.readthedocs.io/en/latest/api/partialPeriodicFrequentPattern.html) | [GPFgrowth](notebooks/algorithms/partialPeriodicFrequentPattern/basic/GPFgrowth.ipynb) | Complete set | [![Open GPFgrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicFrequentPattern/basic/GPFgrowth.ipynb) |
|  | [GPPF_DFS](notebooks/algorithms/partialPeriodicFrequentPattern/basic/GPPF_DFS.ipynb) | Complete set | [![Open GPPF_DFS in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicFrequentPattern/basic/GPPF_DFS.ipynb) |
|  | [PPF_DFS](notebooks/algorithms/partialPeriodicFrequentPattern/basic/PPF_DFS.ipynb) | Complete set | [![Open PPF_DFS in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicFrequentPattern/basic/PPF_DFS.ipynb) |
|  | [cuGPPMiner](notebooks/algorithms/partialPeriodicFrequentPattern/cuda/cuGPPMiner.ipynb) | GPU (CUDA) | [![Open cuGPPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicFrequentPattern/cuda/cuGPPMiner.ipynb) |
| [Local periodic patterns](https://pami-1.readthedocs.io/en/latest/api/localPeriodicPattern.html) | [LPPGrowth](notebooks/algorithms/localPeriodicPattern/basic/LPPGrowth.ipynb) | Complete set | [![Open LPPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/localPeriodicPattern/basic/LPPGrowth.ipynb) |
|  | [LPPMBreadth](notebooks/algorithms/localPeriodicPattern/basic/LPPMBreadth.ipynb) | Complete set | [![Open LPPMBreadth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/localPeriodicPattern/basic/LPPMBreadth.ipynb) |
|  | [LPPMDepth](notebooks/algorithms/localPeriodicPattern/basic/LPPMDepth.ipynb) | Complete set | [![Open LPPMDepth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/localPeriodicPattern/basic/LPPMDepth.ipynb) |
| [Recurring patterns](https://pami-1.readthedocs.io/en/latest/api/recurringPattern.html) | [RPGrowth](notebooks/algorithms/recurringPattern/basic/RPGrowth.ipynb) | Complete set | [![Open RPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/recurringPattern/basic/RPGrowth.ipynb) |
| [Stable periodic-frequent patterns](https://pami-1.readthedocs.io/en/latest/api/stablePeriodicFrequentPattern.html) | [SPPEclat](notebooks/algorithms/stablePeriodicFrequentPattern/basic/SPPEclat.ipynb) | Complete set | [![Open SPPEclat in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/stablePeriodicFrequentPattern/basic/SPPEclat.ipynb) |
|  | [SPPGrowth](notebooks/algorithms/stablePeriodicFrequentPattern/basic/SPPGrowth.ipynb) | Complete set | [![Open SPPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/stablePeriodicFrequentPattern/basic/SPPGrowth.ipynb) |
|  | [TSPIN](notebooks/algorithms/stablePeriodicFrequentPattern/topK/TSPIN.ipynb) | Top-k patterns | [![Open TSPIN in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/stablePeriodicFrequentPattern/topK/TSPIN.ipynb) |
| [Periodic-correlated patterns](https://pami-1.readthedocs.io/en/latest/api/periodicCorrelatedPattern.html) | [EPCPGrowth](notebooks/algorithms/periodicCorrelatedPattern/basic/EPCPGrowth.ipynb) | Complete set | [![Open EPCPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/periodicCorrelatedPattern/basic/EPCPGrowth.ipynb) |
| [Weighted frequent regular patterns](https://pami-1.readthedocs.io/en/latest/api/weightedFrequentRegularPattern.html) | [WFRIMiner](notebooks/algorithms/weightedFrequentRegularPattern/basic/WFRIMiner.ipynb) | Complete set | [![Open WFRIMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/weightedFrequentRegularPattern/basic/WFRIMiner.ipynb) |
| [Partial periodic patterns in multiple time series](https://pami-1.readthedocs.io/en/latest/api/partialPeriodicPatternInMultipleTimeSeries.html) | [PPGrowth](notebooks/algorithms/partialPeriodicPatternInMultipleTimeSeries/PPGrowth.ipynb) | Complete set | [![Open PPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/partialPeriodicPatternInMultipleTimeSeries/PPGrowth.ipynb) |

</details>

<details>
<summary><b>Georeferenced databases: 20 notebooks</b></summary>

Items are locations, linked by a neighbourhood file.

| Patterns | Algorithm | Variant | Open |
|---|---|---|---|
| [Georeferenced frequent patterns](https://pami-1.readthedocs.io/en/latest/api/georeferencedFrequentPattern.html) | [FSPGrowth](notebooks/algorithms/georeferencedFrequentPattern/basic/FSPGrowth.ipynb) | Complete set | [![Open FSPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentPattern/basic/FSPGrowth.ipynb) |
|  | [SpatialFPGrowth](notebooks/algorithms/georeferencedFrequentPattern/basic/SpatialFPGrowth.ipynb) | Complete set | [![Open SpatialFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentPattern/basic/SpatialFPGrowth.ipynb) |
|  | [GeoBitGrowth](notebooks/algorithms/georeferencedFrequentPattern/basic/GeoBitGrowth.ipynb) | Complete set | [![Open GeoBitGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentPattern/basic/GeoBitGrowth.ipynb) |
|  | [GeoBitGrowthNoMerge](notebooks/algorithms/georeferencedFrequentPattern/basic/GeoBitGrowthNoMerge.ipynb) | Complete set | [![Open GeoBitGrowthNoMerge in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentPattern/basic/GeoBitGrowthNoMerge.ipynb) |
|  | [GFPBitDFS](notebooks/algorithms/georeferencedFrequentPattern/basic/GFPBitDFS.ipynb) | Complete set | [![Open GFPBitDFS in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentPattern/basic/GFPBitDFS.ipynb) |
|  | [GFPBitDFSPlus](notebooks/algorithms/georeferencedFrequentPattern/basic/GFPBitDFSPlus.ipynb) | Complete set | [![Open GFPBitDFSPlus in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentPattern/basic/GFPBitDFSPlus.ipynb) |
|  | [GFPCBitDFS](notebooks/algorithms/georeferencedFrequentPattern/basic/GFPCBitDFS.ipynb) | Complete set | [![Open GFPCBitDFS in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentPattern/basic/GFPCBitDFS.ipynb) |
|  | [GFPCBitDFSPlus](notebooks/algorithms/georeferencedFrequentPattern/basic/GFPCBitDFSPlus.ipynb) | Complete set | [![Open GFPCBitDFSPlus in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentPattern/basic/GFPCBitDFSPlus.ipynb) |
|  | [GFPGrowthLocal](notebooks/algorithms/georeferencedFrequentPattern/basic/GFPGrowthLocal.ipynb) | Complete set | [![Open GFPGrowthLocal in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentPattern/basic/GFPGrowthLocal.ipynb) |
|  | [GFPTidDFS](notebooks/algorithms/georeferencedFrequentPattern/basic/GFPTidDFS.ipynb) | Complete set | [![Open GFPTidDFS in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentPattern/basic/GFPTidDFS.ipynb) |
|  | [GFPTidDFSPlus](notebooks/algorithms/georeferencedFrequentPattern/basic/GFPTidDFSPlus.ipynb) | Complete set | [![Open GFPTidDFSPlus in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentPattern/basic/GFPTidDFSPlus.ipynb) |
|  | [PGeoBitGrowth](notebooks/algorithms/georeferencedFrequentPattern/basic/PGeoBitGrowth.ipynb) | Complete set | [![Open PGeoBitGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentPattern/basic/PGeoBitGrowth.ipynb) |
|  | [PGeoBitGrowth1](notebooks/algorithms/georeferencedFrequentPattern/basic/PGeoBitGrowth1.ipynb) | Complete set | [![Open PGeoBitGrowth1 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentPattern/basic/PGeoBitGrowth1.ipynb) |
|  | [SpatialECLAT](notebooks/algorithms/georeferencedFrequentPattern/basic/SpatialECLAT.ipynb) | Complete set | [![Open SpatialECLAT in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentPattern/basic/SpatialECLAT.ipynb) |
| [Georeferenced periodic-frequent patterns](https://pami-1.readthedocs.io/en/latest/api/geoReferencedPeriodicFrequentPattern.html) | [GPFPMiner](notebooks/algorithms/geoReferencedPeriodicFrequentPattern/basic/GPFPMiner.ipynb) | Complete set | [![Open GPFPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/geoReferencedPeriodicFrequentPattern/basic/GPFPMiner.ipynb) |
| [Georeferenced partial periodic patterns](https://pami-1.readthedocs.io/en/latest/api/georeferencedPartialPeriodicPattern.html) | [STEclat](notebooks/algorithms/georeferencedPartialPeriodicPattern/basic/STEclat.ipynb) | Complete set | [![Open STEclat in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedPartialPeriodicPattern/basic/STEclat.ipynb) |
| [Georeferenced frequent sequential patterns](https://pami-1.readthedocs.io/en/latest/api/georeferencedFrequentSequencePattern.html) | [GFSP_Miner](notebooks/algorithms/georeferencedFrequentSequencePattern/basic/GFSP_Miner.ipynb) | Complete set | [![Open GFSP_Miner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentSequencePattern/basic/GFSP_Miner.ipynb) |
|  | [GFSPminer](notebooks/algorithms/georeferencedFrequentSequencePattern/basic/GFSPminer.ipynb) | Complete set | [![Open GFSPminer in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/georeferencedFrequentSequencePattern/basic/GFSPminer.ipynb) |
| [Weighted frequent neighbourhood patterns](https://pami-1.readthedocs.io/en/latest/api/weightedFrequentNeighbourhoodPattern.html) | [SWFPGrowth](notebooks/algorithms/weightedFrequentNeighbourhoodPattern/basic/SWFPGrowth.ipynb) | Complete set | [![Open SWFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/weightedFrequentNeighbourhoodPattern/basic/SWFPGrowth.ipynb) |
| [Spatial sequential patterns](https://pami-1.readthedocs.io/en/latest/api/sequentialSpatialPattern.html) | [spatialPrefixSpan](notebooks/algorithms/sequentialSpatialPattern/basic/spatialPrefixSpan.ipynb) | Complete set | [![Open spatialPrefixSpan in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/sequentialSpatialPattern/basic/spatialPrefixSpan.ipynb) |

</details>

<details>
<summary><b>Utility databases: 16 notebooks</b></summary>

Each item of a transaction carries a utility, such as a profit.

| Patterns | Algorithm | Variant | Open |
|---|---|---|---|
| [High-utility patterns](https://pami-1.readthedocs.io/en/latest/api/highUtilityPattern.html) | [EFIM](notebooks/algorithms/highUtilityPattern/basic/EFIM.ipynb) | Complete set | [![Open EFIM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/highUtilityPattern/basic/EFIM.ipynb) |
|  | [efimParallel](notebooks/algorithms/highUtilityPattern/basic/efimParallel.ipynb) | Complete set | [![Open efimParallel in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/highUtilityPattern/basic/efimParallel.ipynb) |
|  | [HMiner](notebooks/algorithms/highUtilityPattern/basic/HMiner.ipynb) | Complete set | [![Open HMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/highUtilityPattern/basic/HMiner.ipynb) |
|  | [UPGrowth](notebooks/algorithms/highUtilityPattern/basic/UPGrowth.ipynb) | Complete set | [![Open UPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/highUtilityPattern/basic/UPGrowth.ipynb) |
|  | [efimParallel](notebooks/algorithms/highUtilityPattern/parallel/efimParallel.ipynb) | Parallel | [![Open efimParallel in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/highUtilityPattern/parallel/efimParallel.ipynb) |
|  | [GPUEFIM](notebooks/algorithms/highUtilityPattern/parallel/GPUEFIM.ipynb) (GPU) | Parallel | [![Open GPUEFIM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/highUtilityPattern/parallel/GPUEFIM.ipynb) |
| [High-utility frequent patterns](https://pami-1.readthedocs.io/en/latest/api/highUtilityFrequentPattern.html) | [HUFIM](notebooks/algorithms/highUtilityFrequentPattern/basic/HUFIM.ipynb) | Complete set | [![Open HUFIM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/highUtilityFrequentPattern/basic/HUFIM.ipynb) |
| [High-utility spatial patterns](https://pami-1.readthedocs.io/en/latest/api/highUtilitySpatialPattern.html) | [HDSHUIM](notebooks/algorithms/highUtilitySpatialPattern/basic/HDSHUIM.ipynb) | Complete set | [![Open HDSHUIM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/highUtilitySpatialPattern/basic/HDSHUIM.ipynb) |
|  | [SHUIM](notebooks/algorithms/highUtilitySpatialPattern/basic/SHUIM.ipynb) | Complete set | [![Open SHUIM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/highUtilitySpatialPattern/basic/SHUIM.ipynb) |
|  | [TKSHUIM](notebooks/algorithms/highUtilitySpatialPattern/topk/TKSHUIM.ipynb) | Top-k patterns | [![Open TKSHUIM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/highUtilitySpatialPattern/topk/TKSHUIM.ipynb) |
| [High-utility georeferenced frequent patterns](https://pami-1.readthedocs.io/en/latest/api/highUtilityGeoreferencedFrequentPattern.html) | [SHUFIM](notebooks/algorithms/highUtilityGeoreferencedFrequentPattern/basic/SHUFIM.ipynb) | Complete set | [![Open SHUFIM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/highUtilityGeoreferencedFrequentPattern/basic/SHUFIM.ipynb) |
| [Relative high-utility patterns](https://pami-1.readthedocs.io/en/latest/api/relativeHighUtilityPattern.html) | [RHUIM](notebooks/algorithms/relativeHighUtilityPattern/basic/RHUIM.ipynb) | Complete set | [![Open RHUIM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/relativeHighUtilityPattern/basic/RHUIM.ipynb) |
|  | [GPUEFIM](notebooks/algorithms/relativeHighUtilityPattern/parallel/GPUEFIM.ipynb) (GPU) | Parallel | [![Open GPUEFIM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/relativeHighUtilityPattern/parallel/GPUEFIM.ipynb) |
|  | [efimParallel](notebooks/algorithms/relativeHighUtilityPattern/parallel/efimParallel.ipynb) | Parallel | [![Open efimParallel in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/relativeHighUtilityPattern/parallel/efimParallel.ipynb) |
| [High-utility patterns in data streams](https://pami-1.readthedocs.io/en/latest/api/highUtilityPatternsInStreams.html) | [HUPMS](notebooks/algorithms/highUtilityPatternsInStreams/HUPMS.ipynb) | Complete set | [![Open HUPMS in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/highUtilityPatternsInStreams/HUPMS.ipynb) |
|  | [SHUGrowth](notebooks/algorithms/highUtilityPatternsInStreams/SHUGrowth.ipynb) | Complete set | [![Open SHUGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/highUtilityPatternsInStreams/SHUGrowth.ipynb) |

</details>

<details>
<summary><b>Fuzzy databases: 16 notebooks</b></summary>

Each item of a transaction carries a membership degree in [0, 1].

| Patterns | Algorithm | Variant | Open |
|---|---|---|---|
| [Fuzzy frequent patterns](https://pami-1.readthedocs.io/en/latest/api/fuzzyFrequentPattern.html) | [FFIMiner](notebooks/algorithms/fuzzyFrequentPattern/basic/FFIMiner.ipynb) | Complete set | [![Open FFIMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyFrequentPattern/basic/FFIMiner.ipynb) |
|  | [MFFIMiner](notebooks/algorithms/fuzzyFrequentPattern/basic/MFFIMiner.ipynb) | Complete set | [![Open MFFIMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyFrequentPattern/basic/MFFIMiner.ipynb) |
|  | [cuFFIMiner](notebooks/algorithms/fuzzyFrequentPattern/cuda/cuFFIMiner.ipynb) | GPU (CUDA) | [![Open cuFFIMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyFrequentPattern/cuda/cuFFIMiner.ipynb) |
|  | [cuMFFIMiner](notebooks/algorithms/fuzzyFrequentPattern/cuda/cuMFFIMiner.ipynb) | GPU (CUDA) | [![Open cuMFFIMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyFrequentPattern/cuda/cuMFFIMiner.ipynb) |
| [Fuzzy correlated patterns](https://pami-1.readthedocs.io/en/latest/api/fuzzyCorrelatedPattern.html) | [FCPGrowth](notebooks/algorithms/fuzzyCorrelatedPattern/basic/FCPGrowth.ipynb) | Complete set | [![Open FCPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyCorrelatedPattern/basic/FCPGrowth.ipynb) |
|  | [cuFCPGrowth](notebooks/algorithms/fuzzyCorrelatedPattern/cuda/cuFCPGrowth.ipynb) | GPU (CUDA) | [![Open cuFCPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyCorrelatedPattern/cuda/cuFCPGrowth.ipynb) |
| [Fuzzy periodic-frequent patterns](https://pami-1.readthedocs.io/en/latest/api/fuzzyPeriodicFrequentPattern.html) | [FPFPMiner](notebooks/algorithms/fuzzyPeriodicFrequentPattern/basic/FPFPMiner.ipynb) | Complete set | [![Open FPFPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyPeriodicFrequentPattern/basic/FPFPMiner.ipynb) |
|  | [cuFPFPMiner](notebooks/algorithms/fuzzyPeriodicFrequentPattern/cuda/cuFPFPMiner.ipynb) | GPU (CUDA) | [![Open cuFPFPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyPeriodicFrequentPattern/cuda/cuFPFPMiner.ipynb) |
| [Fuzzy partial periodic patterns](https://pami-1.readthedocs.io/en/latest/api/fuzzyPartialPeriodicPatterns.html) | [F3PMiner](notebooks/algorithms/fuzzyPartialPeriodicPatterns/basic/F3PMiner.ipynb) | Complete set | [![Open F3PMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyPartialPeriodicPatterns/basic/F3PMiner.ipynb) |
|  | [cuF3PMiner](notebooks/algorithms/fuzzyPartialPeriodicPatterns/cuda/cuF3PMiner.ipynb) | GPU (CUDA) | [![Open cuF3PMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyPartialPeriodicPatterns/cuda/cuF3PMiner.ipynb) |
| [Fuzzy partial periodic-frequent patterns](https://pami-1.readthedocs.io/en/latest/api/fuzzyPartialPeriodicFrequentPattern.html) | [FPPFPMiner](notebooks/algorithms/fuzzyPartialPeriodicFrequentPattern/basic/FPPFPMiner.ipynb) | Complete set | [![Open FPPFPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyPartialPeriodicFrequentPattern/basic/FPPFPMiner.ipynb) |
|  | [FPPFPTwoPhase](notebooks/algorithms/fuzzyPartialPeriodicFrequentPattern/basic/FPPFPTwoPhase.ipynb) | Complete set | [![Open FPPFPTwoPhase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyPartialPeriodicFrequentPattern/basic/FPPFPTwoPhase.ipynb) |
| [Fuzzy georeferenced frequent patterns](https://pami-1.readthedocs.io/en/latest/api/fuzzyGeoreferencedFrequentPattern.html) | [FFSPMiner](notebooks/algorithms/fuzzyGeoreferencedFrequentPattern/basic/FFSPMiner.ipynb) | Complete set | [![Open FFSPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyGeoreferencedFrequentPattern/basic/FFSPMiner.ipynb) |
|  | [cuFFSPMiner](notebooks/algorithms/fuzzyGeoreferencedFrequentPattern/cuda/cuFFSPMiner.ipynb) | GPU (CUDA) | [![Open cuFFSPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyGeoreferencedFrequentPattern/cuda/cuFFSPMiner.ipynb) |
| [Fuzzy georeferenced periodic-frequent patterns](https://pami-1.readthedocs.io/en/latest/api/fuzzyGeoreferencedPeriodicFrequentPattern.html) | [FGPFPMiner](notebooks/algorithms/fuzzyGeoreferencedPeriodicFrequentPattern/basic/FGPFPMiner.ipynb) | Complete set | [![Open FGPFPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyGeoreferencedPeriodicFrequentPattern/basic/FGPFPMiner.ipynb) |
|  | [cuFGPFPMiner](notebooks/algorithms/fuzzyGeoreferencedPeriodicFrequentPattern/cuda/cuFGPFPMiner.ipynb) | GPU (CUDA) | [![Open cuFGPFPMiner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/fuzzyGeoreferencedPeriodicFrequentPattern/cuda/cuFGPFPMiner.ipynb) |

</details>

<details>
<summary><b>Uncertain databases: 12 notebooks</b></summary>

Each item of a transaction carries an existential probability.

| Patterns | Algorithm | Variant | Open |
|---|---|---|---|
| [Uncertain frequent patterns](https://pami-1.readthedocs.io/en/latest/api/uncertainFrequentPattern.html) | [CUFPTree](notebooks/algorithms/uncertainFrequentPattern/basic/CUFPTree.ipynb) | Complete set | [![Open CUFPTree in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/uncertainFrequentPattern/basic/CUFPTree.ipynb) |
|  | [PUFGrowth](notebooks/algorithms/uncertainFrequentPattern/basic/PUFGrowth.ipynb) | Complete set | [![Open PUFGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/uncertainFrequentPattern/basic/PUFGrowth.ipynb) |
|  | [TubeP](notebooks/algorithms/uncertainFrequentPattern/basic/TubeP.ipynb) | Complete set | [![Open TubeP in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/uncertainFrequentPattern/basic/TubeP.ipynb) |
|  | [TubeS](notebooks/algorithms/uncertainFrequentPattern/basic/TubeS.ipynb) | Complete set | [![Open TubeS in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/uncertainFrequentPattern/basic/TubeS.ipynb) |
|  | [TUFP](notebooks/algorithms/uncertainFrequentPattern/basic/TUFP.ipynb) | Complete set | [![Open TUFP in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/uncertainFrequentPattern/basic/TUFP.ipynb) |
|  | [UFGrowth](notebooks/algorithms/uncertainFrequentPattern/basic/UFGrowth.ipynb) | Complete set | [![Open UFGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/uncertainFrequentPattern/basic/UFGrowth.ipynb) |
|  | [UVEclat](notebooks/algorithms/uncertainFrequentPattern/basic/UVEclat.ipynb) | Complete set | [![Open UVEclat in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/uncertainFrequentPattern/basic/UVEclat.ipynb) |
| [Uncertain periodic-frequent patterns](https://pami-1.readthedocs.io/en/latest/api/uncertainPeriodicFrequentPattern.html) | [UPFPGrowth](notebooks/algorithms/uncertainPeriodicFrequentPattern/basic/UPFPGrowth.ipynb) | Complete set | [![Open UPFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/uncertainPeriodicFrequentPattern/basic/UPFPGrowth.ipynb) |
|  | [UPFPGrowthPlus](notebooks/algorithms/uncertainPeriodicFrequentPattern/basic/UPFPGrowthPlus.ipynb) | Complete set | [![Open UPFPGrowthPlus in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/uncertainPeriodicFrequentPattern/basic/UPFPGrowthPlus.ipynb) |
| [Uncertain georeferenced frequent patterns](https://pami-1.readthedocs.io/en/latest/api/uncertainGeoreferencedFrequentPattern.html) | [GFPGrowth](notebooks/algorithms/uncertainGeoreferencedFrequentPattern/basic/GFPGrowth.ipynb) | Complete set | [![Open GFPGrowth in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/uncertainGeoreferencedFrequentPattern/basic/GFPGrowth.ipynb) |
| [Uncertain fault-tolerant frequent patterns](https://pami-1.readthedocs.io/en/latest/api/uncertainFaultTolerantFrequentPattern.html) | [VBFTMine](notebooks/algorithms/uncertainFaultTolerantFrequentPattern/VBFTMine.ipynb) | Complete set | [![Open VBFTMine in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/uncertainFaultTolerantFrequentPattern/VBFTMine.ipynb) |
| [Weighted uncertain frequent patterns](https://pami-1.readthedocs.io/en/latest/api/weightedUncertainFrequentPattern.html) | [WUFIM](notebooks/algorithms/weightedUncertainFrequentPattern/basic/WUFIM.ipynb) | Complete set | [![Open WUFIM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/weightedUncertainFrequentPattern/basic/WUFIM.ipynb) |

</details>

<details>
<summary><b>Sequence databases: 9 notebooks</b></summary>

Each record is an ordered list of itemsets.

| Patterns | Algorithm | Variant | Open |
|---|---|---|---|
| [Sequential patterns](https://pami-1.readthedocs.io/en/latest/api/sequentialPattern.html) | [bitSPADE](notebooks/algorithms/sequentialPattern/basic/bitSPADE.ipynb) | Complete set | [![Open bitSPADE in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/sequentialPattern/basic/bitSPADE.ipynb) |
|  | [GSP](notebooks/algorithms/sequentialPattern/basic/GSP.ipynb) | Complete set | [![Open GSP in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/sequentialPattern/basic/GSP.ipynb) |
|  | [PrefixSpan](notebooks/algorithms/sequentialPattern/basic/PrefixSpan.ipynb) | Complete set | [![Open PrefixSpan in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/sequentialPattern/basic/PrefixSpan.ipynb) |
|  | [PrefixSpanPlus](notebooks/algorithms/sequentialPattern/basic/PrefixSpanPlus.ipynb) | Complete set | [![Open PrefixSpanPlus in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/sequentialPattern/basic/PrefixSpanPlus.ipynb) |
|  | [SPADE](notebooks/algorithms/sequentialPattern/basic/SPADE.ipynb) | Complete set | [![Open SPADE in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/sequentialPattern/basic/SPADE.ipynb) |
|  | [SPADEPlus](notebooks/algorithms/sequentialPattern/basic/SPADEPlus.ipynb) | Complete set | [![Open SPADEPlus in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/sequentialPattern/basic/SPADEPlus.ipynb) |
|  | [SPAM](notebooks/algorithms/sequentialPattern/basic/SPAM.ipynb) | Complete set | [![Open SPAM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/sequentialPattern/basic/SPAM.ipynb) |
| [Sequential patterns with multiple minimum supports](https://pami-1.readthedocs.io/en/latest/api/multipleMinimumSupportBasedSequentialPattern.html) | [MMSBprefixSpan](notebooks/algorithms/multipleMinimumSupportBasedSequentialPattern/basic/MMSBprefixSpan.ipynb) | Complete set | [![Open MMSBprefixSpan in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/multipleMinimumSupportBasedSequentialPattern/basic/MMSBprefixSpan.ipynb) |
| [Contiguous frequent patterns](https://pami-1.readthedocs.io/en/latest/api/contiguousFrequentPattern.html) | [PositionMining](notebooks/algorithms/contiguousFrequentPattern/basic/PositionMining.ipynb) | Complete set | [![Open PositionMining in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/contiguousFrequentPattern/basic/PositionMining.ipynb) |

</details>

<details>
<summary><b>Graph databases: 4 notebooks</b></summary>

Each record is a labelled graph.

| Patterns | Algorithm | Variant | Open |
|---|---|---|---|
| [Frequent subgraphs](https://pami-1.readthedocs.io/en/latest/api/subgraphMining.html) | [GSpan](notebooks/algorithms/subgraphMining/basic/GSpan.ipynb) | Complete set | [![Open GSpan in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/subgraphMining/basic/GSpan.ipynb) |
|  | [TKG](notebooks/algorithms/subgraphMining/topK/TKG.ipynb) | Top-k patterns | [![Open TKG in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/subgraphMining/topK/TKG.ipynb) |
| [Frequent subgraphs in uncertain graphs](https://pami-1.readthedocs.io/en/latest/api/uncertainGraphMining.html) | [Muse](notebooks/algorithms/uncertainGraphMining/muse/Muse.ipynb) | MUSE | [![Open Muse in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/uncertainGraphMining/muse/Muse.ipynb) |
| [Graph transactional coverage patterns](https://pami-1.readthedocs.io/en/latest/api/graphTransactionalCoveragePattern.html) | [GTCP](notebooks/algorithms/graphTransactionalCoveragePattern/basic/GTCP.ipynb) | Complete set | [![Open GTCP in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/graphTransactionalCoveragePattern/basic/GTCP.ipynb) |

</details>

<details>
<summary><b>Association rules: 3 notebooks</b></summary>

Rules derived from frequent patterns.

| Patterns | Algorithm | Variant | Open |
|---|---|---|---|
| [Association rules](https://pami-1.readthedocs.io/en/latest/api/AssociationRules.html) | [confidence](notebooks/algorithms/AssociationRules/basic/confidence.ipynb) | Complete set | [![Open confidence in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/AssociationRules/basic/confidence.ipynb) |
|  | [leverage](notebooks/algorithms/AssociationRules/basic/leverage.ipynb) | Complete set | [![Open leverage in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/AssociationRules/basic/leverage.ipynb) |
|  | [lift](notebooks/algorithms/AssociationRules/basic/lift.ipynb) | Complete set | [![Open lift in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/algorithms/AssociationRules/basic/lift.ipynb) |

</details>

<details>
<summary><b>Synthetic data generators: 34 notebooks</b></summary>

Make databases of any size, to try an algorithm or to measure it.

| Tool | What it does | Open |
|---|---|---|
| [BinaryDatabase](notebooks/tools/syntheticDataGenerator/BinaryDatabase.ipynb) | Generator of a synthetic binary transactional database. | [![Open BinaryDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/BinaryDatabase.ipynb) |
| [certainGraphTransactions](notebooks/tools/syntheticDataGenerator/certainGraphTransactions.ipynb) | Generate a database of random labelled, connected graphs. | [![Open certainGraphTransactions in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/certainGraphTransactions.ipynb) |
| [createSyntheticGeoreferentialTransaction](notebooks/tools/syntheticDataGenerator/createSyntheticGeoreferentialTransaction.ipynb) | Generate a random geo-referenced transactional database. | [![Open createSyntheticGeoreferentialTransaction in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/createSyntheticGeoreferentialTransaction.ipynb) |
| [createSyntheticGeoreferentialUncertainTransaction](notebooks/tools/syntheticDataGenerator/createSyntheticGeoreferentialUncertainTransaction.ipynb) | Generate a random geo-referenced uncertain transactional database. | [![Open createSyntheticGeoreferentialUncertainTransaction in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/createSyntheticGeoreferentialUncertainTransaction.ipynb) |
| [createSyntheticTemporal](notebooks/tools/syntheticDataGenerator/createSyntheticTemporal.ipynb) | Generate a random temporal database. | [![Open createSyntheticTemporal in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/createSyntheticTemporal.ipynb) |
| [createSyntheticTransaction](notebooks/tools/syntheticDataGenerator/createSyntheticTransaction.ipynb) | Generate a random transactional database. | [![Open createSyntheticTransaction in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/createSyntheticTransaction.ipynb) |
| [createSyntheticUncertainTemporal](notebooks/tools/syntheticDataGenerator/createSyntheticUncertainTemporal.ipynb) | Generate a random uncertain temporal database. | [![Open createSyntheticUncertainTemporal in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/createSyntheticUncertainTemporal.ipynb) |
| [createSyntheticUncertainTransaction](notebooks/tools/syntheticDataGenerator/createSyntheticUncertainTransaction.ipynb) | Generate a random uncertain transactional database. | [![Open createSyntheticUncertainTransaction in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/createSyntheticUncertainTransaction.ipynb) |
| [createSyntheticUtility](notebooks/tools/syntheticDataGenerator/createSyntheticUtility.ipynb) | Generate a random utility database. | [![Open createSyntheticUtility in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/createSyntheticUtility.ipynb) |
| [FuzzyDatabase](notebooks/tools/syntheticDataGenerator/FuzzyDatabase.ipynb) | Generate a random fuzzy transactional database. | [![Open FuzzyDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/FuzzyDatabase.ipynb) |
| [FuzzyGeoReferentialTemporalDatabase](notebooks/tools/syntheticDataGenerator/FuzzyGeoReferentialTemporalDatabase.ipynb) | Generate a random fuzzy geo-referenced temporal database. | [![Open FuzzyGeoReferentialTemporalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/FuzzyGeoReferentialTemporalDatabase.ipynb) |
| [FuzzyGeoReferentialTransactionalDatabase](notebooks/tools/syntheticDataGenerator/FuzzyGeoReferentialTransactionalDatabase.ipynb) | Generate a random fuzzy geo-referenced transactional database. | [![Open FuzzyGeoReferentialTransactionalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/FuzzyGeoReferentialTransactionalDatabase.ipynb) |
| [FuzzyTemporalDatabase](notebooks/tools/syntheticDataGenerator/FuzzyTemporalDatabase.ipynb) | Generate a random fuzzy temporal database. | [![Open FuzzyTemporalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/FuzzyTemporalDatabase.ipynb) |
| [generateSpatioTemporal](notebooks/tools/syntheticDataGenerator/generateSpatioTemporal.ipynb) | Generate a temporal database whose items are points. | [![Open generateSpatioTemporal in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/generateSpatioTemporal.ipynb) |
| [generateSpatioTransactional](notebooks/tools/syntheticDataGenerator/generateSpatioTransactional.ipynb) | Generate a transactional database whose items are points. | [![Open generateSpatioTransactional in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/generateSpatioTransactional.ipynb) |
| [generateTemporal](notebooks/tools/syntheticDataGenerator/generateTemporal.ipynb) | Generate a temporal database with a given average transaction length. | [![Open generateTemporal in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/generateTemporal.ipynb) |
| [generateTransactional](notebooks/tools/syntheticDataGenerator/generateTransactional.ipynb) | Generate a transactional database with a given average transaction length. | [![Open generateTransactional in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/generateTransactional.ipynb) |
| [generateUncertainTemporal](notebooks/tools/syntheticDataGenerator/generateUncertainTemporal.ipynb) | Generate a random uncertain temporal database. | [![Open generateUncertainTemporal in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/generateUncertainTemporal.ipynb) |
| [generateUncertainTransactional](notebooks/tools/syntheticDataGenerator/generateUncertainTransactional.ipynb) | Generate a random uncertain database. | [![Open generateUncertainTransactional in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/generateUncertainTransactional.ipynb) |
| [generateUtilityTemporal](notebooks/tools/syntheticDataGenerator/generateUtilityTemporal.ipynb) | Generate a random utility temporal database. | [![Open generateUtilityTemporal in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/generateUtilityTemporal.ipynb) |
| [generateUtilityTransactional](notebooks/tools/syntheticDataGenerator/generateUtilityTransactional.ipynb) | Generate a random utility database. | [![Open generateUtilityTransactional in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/generateUtilityTransactional.ipynb) |
| [GeoReferentialSequentialDatabase](notebooks/tools/syntheticDataGenerator/GeoReferentialSequentialDatabase.ipynb) | Generate a sequential database whose items are points. | [![Open GeoReferentialSequentialDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/GeoReferentialSequentialDatabase.ipynb) |
| [geoReferentialTemporalDatabase](notebooks/tools/syntheticDataGenerator/geoReferentialTemporalDatabase.ipynb) | Generate a geo-referenced temporal database. | [![Open geoReferentialTemporalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/geoReferentialTemporalDatabase.ipynb) |
| [GeoReferentialTemporalDatabaseByTriangle](notebooks/tools/syntheticDataGenerator/GeoReferentialTemporalDatabaseByTriangle.ipynb) | Generate a geo-referenced temporal database whose points lie on a Sierpinski triangle. | [![Open GeoReferentialTemporalDatabaseByTriangle in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/GeoReferentialTemporalDatabaseByTriangle.ipynb) |
| [geoReferentialTransactionalDatabase](notebooks/tools/syntheticDataGenerator/geoReferentialTransactionalDatabase.ipynb) | Generate a geo-referenced transactional database. | [![Open geoReferentialTransactionalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/geoReferentialTransactionalDatabase.ipynb) |
| [GeoReferentialTransactionalDatabaseByTriangle](notebooks/tools/syntheticDataGenerator/GeoReferentialTransactionalDatabaseByTriangle.ipynb) | Generate a geo-referenced transactional database whose points lie on a Sierpinski triangle. | [![Open GeoReferentialTransactionalDatabaseByTriangle in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/GeoReferentialTransactionalDatabaseByTriangle.ipynb) |
| [NucleotideSequenceGenerator](notebooks/tools/syntheticDataGenerator/NucleotideSequenceGenerator.ipynb) | Generate a random DNA or RNA sequence with a given GC content. | [![Open NucleotideSequenceGenerator in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/NucleotideSequenceGenerator.ipynb) |
| [SequentialDatabase](notebooks/tools/syntheticDataGenerator/SequentialDatabase.ipynb) | Generate a random sequential database. | [![Open SequentialDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/SequentialDatabase.ipynb) |
| [symbolicSequenceDatabase](notebooks/tools/syntheticDataGenerator/symbolicSequenceDatabase.ipynb) | Generate a random sequence over an alphabet of symbols. | [![Open symbolicSequenceDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/symbolicSequenceDatabase.ipynb) |
| [syntheticUtilityDatabase](notebooks/tools/syntheticDataGenerator/syntheticUtilityDatabase.ipynb) | Generator of a synthetic utility database in the colon-separated format. | [![Open syntheticUtilityDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/syntheticUtilityDatabase.ipynb) |
| [TemporalDatabase](notebooks/tools/syntheticDataGenerator/TemporalDatabase.ipynb) | Generator of a synthetic temporal database. | [![Open TemporalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/TemporalDatabase.ipynb) |
| [TransactionalDatabase](notebooks/tools/syntheticDataGenerator/TransactionalDatabase.ipynb) | Generator of a synthetic transactional database. | [![Open TransactionalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/TransactionalDatabase.ipynb) |
| [UncertainTransactionalDatabase](notebooks/tools/syntheticDataGenerator/UncertainTransactionalDatabase.ipynb) | Generator of a synthetic uncertain transactional database. | [![Open UncertainTransactionalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/UncertainTransactionalDatabase.ipynb) |
| [UtilityDatabase](notebooks/tools/syntheticDataGenerator/UtilityDatabase.ipynb) | Generator of a synthetic utility database and of the item external utilities. | [![Open UtilityDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/syntheticDataGenerator/UtilityDatabase.ipynb) |

</details>

<details>
<summary><b>More data generators: 5 notebooks</b></summary>

Make databases with chosen lengths, empty times or grid points.

| Tool | What it does | Open |
|---|---|---|
| [generateBinaryDatabase](notebooks/tools/generateDatabase/generateBinaryDatabase.ipynb) | Generator of a synthetic binary transactional database with Poisson lengths. | [![Open generateBinaryDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/generateDatabase/generateBinaryDatabase.ipynb) |
| [generateSpatioTemporalDatabase](notebooks/tools/generateDatabase/generateSpatioTemporalDatabase.ipynb) | Generator of a synthetic spatiotemporal database whose items are grid points. | [![Open generateSpatioTemporalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/generateDatabase/generateSpatioTemporalDatabase.ipynb) |
| [generateSpatioTransactionalDatabase](notebooks/tools/generateDatabase/generateSpatioTransactionalDatabase.ipynb) | Generator of a synthetic transactional database whose items are grid points. | [![Open generateSpatioTransactionalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/generateDatabase/generateSpatioTransactionalDatabase.ipynb) |
| [generateTemporalDatabase](notebooks/tools/generateDatabase/generateTemporalDatabase.ipynb) | Generator of a synthetic temporal database with empty timestamps. | [![Open generateTemporalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/generateDatabase/generateTemporalDatabase.ipynb) |
| [generateTransactionalDatabase](notebooks/tools/generateDatabase/generateTransactionalDatabase.ipynb) | Generator of a synthetic transactional database with an exact average length. | [![Open generateTransactionalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/generateDatabase/generateTransactionalDatabase.ipynb) |

</details>

<details>
<summary><b>Converters: 8 notebooks</b></summary>

Turn data frames and files into the databases that the algorithms read.

| Tool | What it does | Open |
|---|---|---|
| [csvToBitInteger](notebooks/tools/convert/csvToBitInteger.ipynb) | Conversion of a temporal database into a binary item-by-timestamp matrix stored as Parquet. | [![Open csvToBitInteger in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/convert/csvToBitInteger.ipynb) |
| [CSV2Parquet](notebooks/tools/convert/CSV2Parquet.ipynb) | Conversion of a text database into a Parquet file. | [![Open CSV2Parquet in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/convert/CSV2Parquet.ipynb) |
| [denseDF2DB](notebooks/tools/convert/denseDF2DB.ipynb) | Conversion of a dense data frame into a PAMI database. | [![Open denseDF2DB in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/convert/denseDF2DB.ipynb) |
| [DF2DB](notebooks/tools/convert/DF2DB.ipynb) | Conversion of a data frame into a PAMI database. | [![Open DF2DB in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/convert/DF2DB.ipynb) |
| [Fasta2CSV](notebooks/tools/convert/Fasta2CSV.ipynb) | Conversion of a FASTA file into a CSV file of sequences. | [![Open Fasta2CSV in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/convert/Fasta2CSV.ipynb) |
| [Parquet2CSV](notebooks/tools/convert/Parquet2CSV.ipynb) | Conversion of a Parquet file into a text database. | [![Open Parquet2CSV in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/convert/Parquet2CSV.ipynb) |
| [sparseDF2DB](notebooks/tools/convert/sparseDF2DB.ipynb) | Conversion of a sparse data frame into a PAMI database. | [![Open sparseDF2DB in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/convert/sparseDF2DB.ipynb) |
| [Subgraphs2FlatTransactions](notebooks/tools/convert/Subgraphs2FlatTransactions.ipynb) | Conversion of the output of subgraph mining into flat transactions. | [![Open Subgraphs2FlatTransactions in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/convert/Subgraphs2FlatTransactions.ipynb) |

</details>

<details>
<summary><b>Fuzzy data: 3 notebooks</b></summary>

Turn quantities into degrees such as low, medium and high.

| Tool | What it does | Open |
|---|---|---|
| [temporalToFuzzy](notebooks/tools/fuzzyTransformation/temporalToFuzzy.ipynb) | Conversion of a temporal database with quantities into a fuzzy temporal database. | [![Open temporalToFuzzy in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/fuzzyTransformation/temporalToFuzzy.ipynb) |
| [transactionalToFuzzy](notebooks/tools/fuzzyTransformation/transactionalToFuzzy.ipynb) | Conversion of a transactional database with quantities into a fuzzy transactional database. | [![Open transactionalToFuzzy in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/fuzzyTransformation/transactionalToFuzzy.ipynb) |
| [utilityToFuzzy](notebooks/tools/fuzzyTransformation/utilityToFuzzy.ipynb) | Conversion of a utility database with quantities into a fuzzy utility database. | [![Open utilityToFuzzy in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/fuzzyTransformation/utilityToFuzzy.ipynb) |

</details>

<details>
<summary><b>Statistics of a database: 11 notebooks</b></summary>

Look at the data before you choose a threshold.

| Tool | What it does | Open |
|---|---|---|
| [FuzzyDatabase](notebooks/tools/dbStats/FuzzyDatabase.ipynb) | Statistics of a fuzzy transactional database. | [![Open FuzzyDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/dbStats/FuzzyDatabase.ipynb) |
| [GeoreferencedTemporalDatabase](notebooks/tools/dbStats/GeoreferencedTemporalDatabase.ipynb) | Statistics of a geo-referenced temporal database. | [![Open GeoreferencedTemporalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/dbStats/GeoreferencedTemporalDatabase.ipynb) |
| [GeoreferencedTransactionalDatabase](notebooks/tools/dbStats/GeoreferencedTransactionalDatabase.ipynb) | Statistics of a geo-referenced transactional database. | [![Open GeoreferencedTransactionalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/dbStats/GeoreferencedTransactionalDatabase.ipynb) |
| [MultipleTimeSeriesFuzzyDatabaseStats](notebooks/tools/dbStats/MultipleTimeSeriesFuzzyDatabaseStats.ipynb) | Statistics of a multiple time-series fuzzy database. | [![Open MultipleTimeSeriesFuzzyDatabaseStats in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/dbStats/MultipleTimeSeriesFuzzyDatabaseStats.ipynb) |
| [sequentialDatabaseSPMF](notebooks/tools/dbStats/sequentialDatabaseSPMF.ipynb) | Statistics of a sequential database in the SPMF format. | [![Open sequentialDatabaseSPMF in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/dbStats/sequentialDatabaseSPMF.ipynb) |
| [SequentialDatabase](notebooks/tools/dbStats/SequentialDatabase.ipynb) | Statistics of a sequential database. | [![Open SequentialDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/dbStats/SequentialDatabase.ipynb) |
| [TemporalDatabase](notebooks/tools/dbStats/TemporalDatabase.ipynb) | Statistics of a temporal database. | [![Open TemporalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/dbStats/TemporalDatabase.ipynb) |
| [TransactionalDatabase](notebooks/tools/dbStats/TransactionalDatabase.ipynb) | Statistics of a transactional database. | [![Open TransactionalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/dbStats/TransactionalDatabase.ipynb) |
| [UncertainTemporalDatabase](notebooks/tools/dbStats/UncertainTemporalDatabase.ipynb) | Statistics of an uncertain temporal database. | [![Open UncertainTemporalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/dbStats/UncertainTemporalDatabase.ipynb) |
| [UncertainTransactionalDatabase](notebooks/tools/dbStats/UncertainTransactionalDatabase.ipynb) | Statistics of an uncertain transactional database. | [![Open UncertainTransactionalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/dbStats/UncertainTransactionalDatabase.ipynb) |
| [UtilityDatabase](notebooks/tools/dbStats/UtilityDatabase.ipynb) | Statistics of a utility database. | [![Open UtilityDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/dbStats/UtilityDatabase.ipynb) |

</details>

<details>
<summary><b>More statistics: 6 notebooks</b></summary>

Statistics of graphs, sequences, symbols and utilities.

| Tool | What it does | Open |
|---|---|---|
| [graphDatabase](notebooks/tools/stats/graphDatabase.ipynb) | Statistics of a database of labelled graphs. | [![Open graphDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/stats/graphDatabase.ipynb) |
| [sequentialDatabase](notebooks/tools/stats/sequentialDatabase.ipynb) | Statistics of a sequential database whose itemsets are kept as lists. | [![Open sequentialDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/stats/sequentialDatabase.ipynb) |
| [SymbolicSequentialDatabase](notebooks/tools/stats/SymbolicSequentialDatabase.ipynb) | Statistics of a symbolic sequence, such as a DNA or protein sequence. | [![Open SymbolicSequentialDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/stats/SymbolicSequentialDatabase.ipynb) |
| [temporalDatabase](notebooks/tools/stats/temporalDatabase.ipynb) | Statistics of a temporal database. | [![Open temporalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/stats/temporalDatabase.ipynb) |
| [TransactionalDatabase](notebooks/tools/stats/TransactionalDatabase.ipynb) | Statistics of a transactional database. | [![Open TransactionalDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/stats/TransactionalDatabase.ipynb) |
| [utilityDatabase](notebooks/tools/stats/utilityDatabase.ipynb) | Statistics of a utility database. | [![Open utilityDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/stats/utilityDatabase.ipynb) |

</details>

<details>
<summary><b>Neighbours of places: 2 notebooks</b></summary>

Find which places lie near one another.

| Tool | What it does | Open |
|---|---|---|
| [FindNeighboursUsingEuclidean](notebooks/tools/neighbours/FindNeighboursUsingEuclidean.ipynb) | Neighbourhood file of a set of points, computed with the Euclidean distance. | [![Open FindNeighboursUsingEuclidean in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/neighbours/FindNeighboursUsingEuclidean.ipynb) |
| [FindNeighboursUsingGeodesic](notebooks/tools/neighbours/FindNeighboursUsingGeodesic.ipynb) | Neighbourhood file of a set of geographic points, computed with the geodesic distance. | [![Open FindNeighboursUsingGeodesic in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/neighbours/FindNeighboursUsingGeodesic.ipynb) |

</details>

<details>
<summary><b>Minimum supports for every item: 2 notebooks</b></summary>

Give rare items a lower threshold.

| Tool | What it does | Open |
|---|---|---|
| [usingBeta](notebooks/tools/calculateMISValues/usingBeta.ipynb) | Minimum item supports (MIS) computed with the beta method. | [![Open usingBeta in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/calculateMISValues/usingBeta.ipynb) |
| [usingSD](notebooks/tools/calculateMISValues/usingSD.ipynb) | Minimum item supports (MIS) computed from the standard deviation of the item supports. | [![Open usingSD in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/calculateMISValues/usingSD.ipynb) |

</details>

<details>
<summary><b>Plots and tables: 12 notebooks</b></summary>

Draw patterns and the results of experiments, also for LaTeX.

| Tool | What it does | Open |
|---|---|---|
| [DF2Fig](notebooks/tools/graph/DF2Fig.ipynb) | Interactive line graphs of the results of experiments stored in a data frame. | [![Open DF2Fig in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/graph/DF2Fig.ipynb) |
| [DF2Tex](notebooks/tools/graph/DF2Tex.ipynb) | LaTeX (pgfplots) line graph of the results of experiments stored in a data frame. | [![Open DF2Tex in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/graph/DF2Tex.ipynb) |
| [GraphConvertor](notebooks/tools/graph/GraphConvertor.ipynb) | Conversion of a graph database between the traditional and the compressed text format. | [![Open GraphConvertor in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/graph/GraphConvertor.ipynb) |
| [GraphTransactionExtras](notebooks/tools/graph/GraphTransactionExtras.ipynb) | Read the graphs of a graph database, retrieve them by identifier and plot them. | [![Open GraphTransactionExtras in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/graph/GraphTransactionExtras.ipynb) |
| [plotAssociationRuleScatter](notebooks/tools/graph/plotAssociationRuleScatter.ipynb) | Scatter plot of association rules by support and an interestingness measure. | [![Open plotAssociationRuleScatter in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/graph/plotAssociationRuleScatter.ipynb) |
| [plotFrequentPatternSetsGraph](notebooks/tools/graph/plotFrequentPatternSetsGraph.ipynb) | Bar chart of the number of frequent patterns of each size. | [![Open plotFrequentPatternSetsGraph in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/graph/plotFrequentPatternSetsGraph.ipynb) |
| [plotItemCooccurrenceHeatmap](notebooks/tools/graph/plotItemCooccurrenceHeatmap.ipynb) | Heat map of the pairwise co-occurrence of the most frequent items. | [![Open plotItemCooccurrenceHeatmap in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/graph/plotItemCooccurrenceHeatmap.ipynb) |
| [plotLineGraphFromDictionary](notebooks/tools/graph/plotLineGraphFromDictionary.ipynb) | Line graph of a dictionary, drawn with matplotlib or as an interactive plotly graph. | [![Open plotLineGraphFromDictionary in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/graph/plotLineGraphFromDictionary.ipynb) |
| [PlotLineGraphs4DataFrame](notebooks/tools/graph/PlotLineGraphs4DataFrame.ipynb) | Line graphs, drawn with matplotlib, of the results of experiments stored in a data frame. | [![Open PlotLineGraphs4DataFrame in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/graph/PlotLineGraphs4DataFrame.ipynb) |
| [Results2Latex](notebooks/tools/graph/Results2Latex.ipynb) | LaTeX (pgfplots) line graphs of the results of experiments, printed or saved in one call. | [![Open Results2Latex in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/graph/Results2Latex.ipynb) |
| [visualizeFuzzyPatterns](notebooks/tools/graph/visualizeFuzzyPatterns.ipynb) | Map of the spatial points of the fuzzy patterns in a pattern file. | [![Open visualizeFuzzyPatterns in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/graph/visualizeFuzzyPatterns.ipynb) |
| [visualizePatterns](notebooks/tools/graph/visualizePatterns.ipynb) | Map of the spatial points of the frequent patterns in a pattern file. | [![Open visualizePatterns in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/graph/visualizePatterns.ipynb) |

</details>

<details>
<summary><b>Pictures of graphs</b></summary>

Draw the graphs that were mined.

| Tool | What it does | Open |
|---|---|---|
| [graphDatabase](notebooks/tools/visualize/graphDatabase.ipynb) | Plots of all graphs of a graph database, e.g. the frequent subgraphs found by a miner. | [![Open graphDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/visualize/graphDatabase.ipynb) |

</details>

<details>
<summary><b>Images</b></summary>

Turn the objects found in images into databases.

| Tool | What it does | Open |
|---|---|---|
| [createDatabase](notebooks/tools/imageProcessing/createDatabase.ipynb) | Conversion of object-detection results into transactional, temporal, utility and uncertain databases. | [![Open createDatabase in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/tools/imageProcessing/createDatabase.ipynb) |

</details>
<!-- notebooks:end -->

## Chat with your data

You can also use PAMI without programming. Tell a language model what you want to learn; it asks, advises and proposes an algorithm. PAMI computes the patterns when you approve, the model explains them, and you save them as csv, Excel, tsv or json.

```shell
python -m PAMI.gui                     # in your browser; in a notebook: import PAMI.gui; PAMI.gui.show()
python -m PAMI.chat purchases.csv      # in the terminal
python -m PAMI.agent --teach periodic  # a lesson; --quiz periodic makes questions
```

![A recorded session in the browser: an example dataset is added, an algorithm is run with minSup 0.2, 16 patterns are found, those with bread are searched, and the button to save them is shown](images/pamiChat.gif)

*The browser chat, recorded without a language model: with "Run an algorithm" you choose everything yourself. With a model, you ask in your own words.*

Both work on your own computer and share the same chats. A conversation needs a language model, and PAMI helps you to get one.

<details>
<summary><b>Get a language model</b>: free on your computer, or from a service</summary>

```shell
python -m PAMI.assistant.find          # shows your computer and the language models on it
python -m PAMI.assistant.setup         # leads you to a model, step by step
```

`find` looks for the models of Ollama, LM Studio, llama.cpp, vLLM, GPT4All, Jan, Hugging Face and PAMI. It asks only your own computer, and it starts and installs nothing. In the chats, the same models are offered when you choose a language model. If you have none, there are three ways: a free model that PAMI downloads, an API, or a plugin.

| Model | Cost | What you need |
|---|---|---|
| A model that is already on your computer | free | a model that supports tool calls; for Ollama, start the program first |
| A free model that PAMI downloads, with the program that runs it | free | free memory of at least 4 GB for Qwen3.5-4B (2 to 5 GB to download), 8 GB for Qwen3.5-9B (5 to 10 GB) or 30 GB for Qwen4-35B-A3B (24 to 60 GB); without a GPU, an answer can take minutes |
| Claude | paid | `pip install "pami[agent]"`, then sign in with `ant auth login` ([ant CLI](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)) or set `ANTHROPIC_API_KEY` |
| OpenAI, Gemini, Mistral, DeepSeek, Groq, OpenRouter | depends on the service | an API key of the service |
| Plugin | depends on the plugin | a package that adds its own model |

A download starts only after you have seen its name, licence, size and folder and said yes. It can be continued after an interruption, it is verified, and it needs no administrator rights. Ollama and LM Studio are installed from their own pages, [ollama.com](https://ollama.com/download) and [lmstudio.ai](https://lmstudio.ai/download). In a script, write `python -m PAMI.assistant.setup --model Qwen3.5-4B --yes`. We have not yet measured how well the two smaller models answer questions about PAMI.

</details>

**Claude, GPT and Gemini cannot be downloaded.** These frontier models run at their provider. You use them through an API with your own account and key, and the provider bills you.

**Your data stays with you.** The model never sees the rows of your dataset, and nothing is sent to a model on another computer before you allow it. What is sent then, such as your messages, the statistics of the dataset and the patterns that the model asks for, is listed in the [privacy statement](PRIVACY.md). A language model can be wrong, so compare its explanations with the table of patterns. More in the [guide to the chats](finalSphinxDocs/user_guide/chat.rst).

## Which pattern do I need?

![Ten questions and the patterns that answer them, such as: what occurs together often? Frequent patterns, with FPGrowth](images/pamiQuestions.jpg)

The table adds the thresholds that you choose for each of them.

| You want to know | Pattern | Start with | You choose |
|---|---|---|---|
| What occurs together often? | frequent | `FPGrowth` | `minSup` |
| Only the largest frequent sets? | maximal | `MaxFPGrowth` | `minSup` |
| The *k* most frequent sets, without a threshold? | top-k | `FAE` | `k` |
| What occurs together often **and** belongs together? | correlated | `CoMine` | `minSup`, `minAllConf` |
| "If A, then how likely B?" | association rule | `confidence`, on the saved result of `FPGrowth` | `minConf` |
| What returns at regular intervals? | periodic-frequent | `PFPGrowth` | `minSup`, `maxPer` |
| What occurs together in nearby places? | georeferenced | `SpatialECLAT` | `minSup`, a file of neighbours |
| Which sets earn the most? | high-utility | `EFIM` | `minUtil` |
| What follows what? | sequential | `PrefixSpan` | `minSup` |
| Which structures recur in networks or molecules? | frequent subgraph | `GSpan` | `minSup` |

All 158 algorithms are listed in the [API reference](https://pami-1.readthedocs.io), many of them with notebooks in the [tutorials](docs/code/notebooks.md), and by task in the [guide to choosing an algorithm](finalSphinxDocs/user_guide/choosing.rst).

> **A whole number is a count, a decimal number is a share.** `minSup=3` means three transactions, and `minSup=0.3` means 30% of them. Begin high and lower the value until the number of patterns is useful; a very low value can produce millions of patterns.

## Prepare your data

In a text file, each line is one transaction, and its items are separated by one character: a tab by default, or the one you give with `sep`.

| Kind of data | One line of the file (comma-separated) |
|---|---|
| Transactions | `bread,milk,butter` |
| Transactions with a time (a whole number first) | `1,bread,milk` |
| Transactions with values (items : total : value of each item) | `bread,milk:5:2,3` |

The main rules are:

- An item occurs only once in a line; otherwise PAMI stops and shows the line. Only sequences may repeat an item.
- An empty line is allowed, but PAMI skips it, does not count it, and gives a warning.
- A time is a whole number that starts at 1, not a date.
- Values, degrees and probabilities stand in the same order as the items, one for each item.

The [rules for creating a database](https://udaylab.github.io/PAMI/data/rules.html) explain every type with examples: transactional, temporal, utility, fuzzy, uncertain, geo-referenced, sequence and graph.

Files in xlsx, parquet, feather, json and jsonl format and pandas data frames are read too. The [guide to databases](finalSphinxDocs/user_guide/databases.rst) describes every format, and [ready-made datasets](docs/data/datasets.md) can be loaded by name.

## Everyday tasks

<details>
<summary><b>Limit the time and memory of a run</b></summary>

Every run stops after 45 minutes unless you choose another limit.

```python
miner = FPGrowth("purchases.csv", minSup=3, sep=",", timeout=600)   # seconds
miner.mine()
miner.mine(timeout=None, memoryLimitMB=2048)                         # no time limit, 2 GiB
```

A run that exceeds a limit raises `TimeoutError` or `MemoryError`; discard its partial results. The checks inside Python can be delayed during native calls, and GPU memory and separate worker processes are outside the memory limit. For a hard stop, use the command line, which exits with the code 124 (time) or 125 (memory):

```shell
python -m PAMI --timeout 600 --memory-limit-mb 2048 PAMI.frequentPattern.basic.FPGrowth purchases.txt patterns.txt 3
```

</details>

<details>
<summary><b>Measure a run</b></summary>

```python
print(miner.getRuntime(), "seconds")
print(miner.getMemoryRSS(), "bytes")
print(miner.getNumberOfCandidates(), "candidates tested")
print(miner.getEnergyConsumed(), "joules, method:", miner.getEnergyMethod())
```

</details>

<details>
<summary><b>Check the parameters of an algorithm</b></summary>

```shell
python -m PAMI.agent --constraints FPGrowth
```

prints the valid values of every parameter. Invalid values raise an error that says what is wrong.

</details>

## Common questions

<details>
<summary><b>I get no patterns.</b></summary>

The threshold is too high, or the separator is wrong. Lower `minSup`, and check `sep`: if a whole line is read as one item, the separator does not match the file.

</details>

<details>
<summary><b>I get far too many patterns, or the run does not end.</b></summary>

Raise `minSup`, or choose maximal, closed or top-k patterns.

</details>

<details>
<summary><b><code>FileNotFoundError</code>?</b></summary>

Python looks for the file in the folder in which it was started. Give the full path of the file.

</details>

<details>
<summary><b>Does a pattern prove a cause?</b></summary>

No. It shows that items occur together, not that one causes the other, and in small data a pattern may be due to chance.

</details>

<details>
<summary><b>May I use PAMI at work?</b></summary>

Yes, under the conditions of its [license](#license).

</details>

## Getting help

- **Questions:** [GitHub Discussions](https://github.com/UdayLab/PAMI/discussions). Beginners are welcome.
- **Errors:** [GitHub Issues](https://github.com/UdayLab/PAMI/issues). Please add the program, a few lines of the data that you may share, and the whole error message.
- **Security problems:** see the [security policy](SECURITY.md).

## Contributing

Reports, corrections, documentation, examples and new algorithms are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to set up a development copy and which checks a change must pass. Everyone who takes part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

The idea of PAMI came from the [Kitsuregawa Lab](https://www.tkl.iis.u-tokyo.ac.jp/new/resources?lang=en) of the University of Tokyo, and it has been developed at the University of Aizu since 2020.

## Citation

If PAMI helps your research, please cite the [paper](https://jmlr.org/papers/v25/22-1026.html):

```bibtex
@article{pami2024,
  author  = {Rage, Uday Kiran and Pamalla, Veena and Toyoda, Masashi and Kitsuregawa, Masaru},
  title   = {{PAMI}: An Open-Source {Python} Library for Pattern Mining},
  journal = {Journal of Machine Learning Research},
  year    = {2024}, volume = {25}, number = {209}, pages = {1--6},
  url     = {https://jmlr.org/papers/v25/22-1026.html}
}
```

## License

PAMI is free software under the [GNU Affero General Public License, version 3 or any later version](LICENSE) (AGPL-3.0-or-later), and you may run it without accepting any other terms. Whoever distributes PAMI or a modified version must do so under this licence with the source code, and whoever lets others use a modified version over a network, for example in a web service, must offer them its source code (Section 13). The versions released before this change remain available under the GNU General Public License, version 3 or later. The online services of the project (the hosted datasets, the documentation site and the issue tracker) have [terms of use](CONSUMER_TERMS.md), with a [usage policy](USAGE_POLICY.md), a [disclaimer of results](DISCLAIMER.md) and a [privacy statement](PRIVACY.md); [What you should know before using PAMI](ACCEPTANCE.md) summarises them.
