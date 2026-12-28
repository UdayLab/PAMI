<div align="center">

![PAMI Agent-AI: ask your data, get its patterns. A friendly robot with a pickaxe between a pattern lattice and a bar chart. 159 algorithms, 47 pattern families, free and open source; works with free models on your computer and with cloud models. Five steps: ask, plan, approve, mine, explain.](images/pamiBanner.jpg)

# PAMI Agent-AI: PAttern MIning in Python

**Find the patterns hidden in your data: with a few lines of Python, from the command line, or by asking in plain language.**

| | |
|---|---|
| **Package** | [![PyPI](https://img.shields.io/pypi/v/PAMI)](https://pypi.org/project/pami/) [![Python versions](https://img.shields.io/pypi/pyversions/PAMI)](https://pypi.org/project/pami/) [![Wheel](https://img.shields.io/pypi/wheel/PAMI)](https://pypi.org/project/pami/#files) [![Status](https://img.shields.io/pypi/status/PAMI)](https://pypi.org/project/pami/) [![Python implementation](https://img.shields.io/pypi/implementation/PAMI)](https://pypi.org/project/pami/) [![GitHub license](https://img.shields.io/github/license/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/blob/main/LICENSE) [![License: AGPL v3 or later](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue)](https://github.com/UdayLab/PAMI/blob/main/LICENSE) |
| **Quality** | [![CI](https://github.com/UdayLab/PAMI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/UdayLab/PAMI/actions/workflows/ci.yml) [![Correctness benchmark](https://github.com/UdayLab/PAMI/actions/workflows/correctness-benchmark.yml/badge.svg?branch=main)](https://github.com/UdayLab/PAMI/actions/workflows/correctness-benchmark.yml) [![CodeQL](https://github.com/UdayLab/PAMI/actions/workflows/github-code-scanning/codeql/badge.svg)](https://github.com/UdayLab/PAMI/actions/workflows/github-code-scanning/codeql) [![Tested with pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/UdayLab/PAMI/tree/main/tests) [![Documentation](https://readthedocs.org/projects/pami-1/badge/?version=latest)](https://pami-1.readthedocs.io/en/latest/?badge=latest) [![Website](https://github.com/UdayLab/PAMI/actions/workflows/website.yml/badge.svg?branch=main)](https://github.com/UdayLab/PAMI/actions/workflows/website.yml) [![Dependabot updates](https://github.com/UdayLab/PAMI/actions/workflows/dependabot/dependabot-updates/badge.svg)](https://github.com/UdayLab/PAMI/actions/workflows/dependabot/dependabot-updates) |
| **Features** | [![Algorithms: 159](https://img.shields.io/badge/algorithms-159-6A5ACD)](#installation) [![GPU: CUDA](https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white)](#installation) [![Apache Spark](https://img.shields.io/badge/distributed-Apache%20Spark-E25A1C?logo=apachespark&logoColor=white)](#installation) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UdayLab/PAMI/) |
| **Community** | [![Downloads](https://static.pepy.tech/badge/pami)](https://pepy.tech/project/pami) [![Downloads per month](https://static.pepy.tech/badge/pami/month)](https://pepy.tech/project/pami) [![Downloads per week](https://static.pepy.tech/badge/pami/week)](https://pepy.tech/project/pami) [![GitHub stars](https://img.shields.io/github/stars/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/stargazers) [![GitHub forks](https://img.shields.io/github/forks/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/network) [![Contributors](https://img.shields.io/github/contributors/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/graphs/contributors) [![Last commit](https://img.shields.io/github/last-commit/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/commits/main) [![Issues](https://img.shields.io/github/issues/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/issues) [![Open pull requests](https://img.shields.io/github/issues-pr/UdayLab/PAMI)](https://github.com/UdayLab/PAMI/pulls) [![Pull requests welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)](https://github.com/UdayLab/PAMI/blob/main/CONTRIBUTING.md) |
| **Paper** | [![JMLR](https://img.shields.io/badge/JMLR-25%28209%29%3A1--6%2C%202024-blue)](https://jmlr.org/papers/v25/22-1026.html) |

[![Start](https://img.shields.io/badge/🚀%20Start-0a3f9e?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#start) [![Use it](https://img.shields.io/badge/💬%20Use%20it-1f3a9a?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#use-it) [![Agent-AI](https://img.shields.io/badge/🤖%20Agent--AI-2b1e8a?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#agent-ai) [![Find my pattern](https://img.shields.io/badge/🔍%20Find%20my%20pattern-4a1f9c?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#find-my-pattern) [![Help](https://img.shields.io/badge/❓%20Help-6421ae?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#help) [![Cite](https://img.shields.io/badge/📖%20Cite-7a22c2?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#cite)

*Each button opens a tab of the [website](https://udaylab.github.io/PAMI/).* On this page: [**Quick start**](#quick-start) · [**Meet the agent**](#meet-the-agent) · [**Chat with your data**](#chat-with-your-data) · [Which pattern do I need?](#which-pattern-do-i-need) · [**Tutorial**](tutorial/README.md) · [Documentation](https://pami-1.readthedocs.io) · [Get help](#getting-help)

</div>

PAMI is a free Python library with **159 algorithms** that discover **47 families of patterns** in transactions, time series, locations, sequences, graphs and other data. PAMI Agent-AI adds an agent and two chats to it: say what you want to learn, approve the plan, and PAMI computes the answer. It is developed at the [University of Aizu](https://u-aizu.ac.jp/en/), Japan, and runs on ordinary computers, NVIDIA GPUs and Apache Spark clusters.

## Start here

[![Which group are you? Beginner, intermediate, master and expert, each with its tool](tutorial/images/levels.jpg)](tutorial/README.md)

| You are | You want to | Your tutorial |
|---|---|---|
| 🌱 a **beginner** | find patterns by clicking, without programming | [Beginner](tutorial/beginner.md) |
| 🚀 **intermediate** | mine your own files with a little Python | [Intermediate](tutorial/intermediate.md) |
| 🎯 a **master** | choose the right pattern, prepare raw data and trust the result | [Master](tutorial/master.md) |
| 🔬 an **expert** | scale up, automate, and write your own algorithm | [Expert](tutorial/expert.md) |

[![Animation: whole branches of combinations are crossed out after one count](finalSphinxDocs/images/learn/searchspace.gif)](https://pami-1.readthedocs.io/en/latest/learn/ideas.html)

**Learn in pictures.** Short animations explain [the ideas](https://pami-1.readthedocs.io/en/latest/learn/ideas.html), [how the algorithms work](https://pami-1.readthedocs.io/en/latest/learn/algorithms.html), [how to make synthetic data](https://pami-1.readthedocs.io/en/latest/learn/synthetic.html) and [how to read the statistics of a database](https://pami-1.readthedocs.io/en/latest/learn/statistics.html).

**New to language models and agents?** The [website of PAMI Agent-AI](https://udaylab.github.io/PAMI/agent/index.html) explains them from the beginning, with a path for your level.

New here? Follow the [setup for Windows, macOS and Linux](tutorial/setup.md) first. There are also a [gallery of all pattern types](tutorial/patterns.md), [exercises with solutions](tutorial/exercises.md), a [cheat sheet to print](tutorial/cheatsheet.pdf) and [help](tutorial/help.md).

## Meet the agent

![A recorded run in a terminal: PAMI.agent plans a run on 88,125 receipts, waits for approval, finds 203 patterns in 0.583 seconds and validates them](images/pamiAgent.gif)

*A recorded run on the public dataset Retail; the waiting times are shortened, and the notice of the first start is left out.*

![The five steps: you ask, the agent plans, you approve, PAMI mines, and the agent checks the result](images/pamiSteps.jpg)

```shell
python -m PAMI.agent --database purchases.txt --family frequentPattern
```

The agent examines the database, advises `minSup`, compares algorithms on a sample, asks for your approval, runs the best one, checks the result and writes a report. For 34 of the 47 pattern families, the check is exact: it proves that no pattern is wrong or missing, or names those that are, and the agent then tries another algorithm. It needs no language model when you name the family; with one, you can write the task in your own words. See the [guide to the agent](finalSphinxDocs/user_guide/agent.rst).

> **Which version do I need?** The agent and the chats come with PAMI 2026.12.26.1 or later; `pip show pami` prints yours. If it is older, type `pip install --upgrade pami`. The package is called `pami`, as before.

![Overview: five ways to work, 159 algorithms for nine kinds of data and tasks, the results, and the optional language model](images/pamiOverview.jpg)

<details>
<summary><b>All sections of this page</b></summary>

- [Start here](#start-here)
- [Meet the agent](#meet-the-agent)
- [What is pattern mining?](#what-is-pattern-mining)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Chat with your data](#chat-with-your-data)
- [Which pattern do I need?](#which-pattern-do-i-need)
- [Prepare your data](#prepare-your-data)
- [Everyday tasks](#everyday-tasks)
- [Common questions](#common-questions)
- [Learn more](#learn-more)
- [Getting help](#getting-help)
- [Contributing](#contributing)
- [License](#license)

</details>

## What is pattern mining?

Pattern mining finds combinations that occur together in data more often than a limit that you choose. A shop, for example, may learn from its receipts that bread, milk and butter are often bought together; a city may learn which streets are congested at the same time; a hospital may learn which symptoms return at regular intervals.

![Animation: five receipts of a shop; bread is in four of them, milk in four, butter in three, bread with butter in three, and bread with milk in three; jam, and butter with milk, are in two only and are dropped](images/pamiMining.gif)

Four words are enough to begin:

| Word | Meaning | In a shop |
|---|---|---|
| **Item** | one thing that can occur | bread |
| **Transaction** | the items that occur together once | one receipt |
| **Pattern** | a set of items | {bread, butter} |
| **Support** | the number of transactions that contain the pattern | the receipts with both bread and butter |

You choose the smallest support that interests you, called the *minimum support* (`minSup`), and PAMI returns every pattern that reaches it.

## Installation

PAMI needs [Python](https://www.python.org/downloads/) 3.10 or later. In a terminal, type

```shell
pip install pami
```

To upgrade, type `pip install --upgrade pami`.

<details>
<summary><b>Optional features</b>: GPUs, Spark, Excel and Parquet files, Claude</summary>

Add one or more extras in brackets, separated by commas, for example `pip install 'pami[formats,agent]'`.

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

## Quick start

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

## Chat with your data

You can also use PAMI without programming. Tell a language model what you want to learn; it asks, advises and proposes an algorithm. PAMI computes the patterns when you approve, the model explains them, and you save them as csv, Excel, tsv or json.

```shell
python -m PAMI.gui                     # in your browser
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
| Claude | paid | `pip install 'pami[agent]'`, then sign in with `ant auth login` ([ant CLI](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)) or set `ANTHROPIC_API_KEY` |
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

All 159 algorithms are listed in the [API reference](https://pami-1.readthedocs.io), many of them with notebooks in the [tutorials](docs/code/notebooks.md), and by task in the [guide to choosing an algorithm](finalSphinxDocs/user_guide/choosing.rst).

> **A whole number is a count, a decimal number is a share.** `minSup=3` means three transactions, and `minSup=0.3` means 30% of them. Begin high and lower the value until the number of patterns is useful; a very low value can produce millions of patterns.

## Prepare your data

In a text file, each line is one transaction, and its items are separated by one character: a tab by default, or the one you give with `sep`.

| Kind of data | One line of the file (comma-separated) |
|---|---|
| Transactions | `bread,milk,butter` |
| Transactions with a time (a whole number first) | `1,bread,milk` |
| Transactions with values (items : total : value of each item) | `bread,milk:5:2,3` |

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

## Learn more

| | |
|---|---|
| **Learn** | [Tutorial for your group](tutorial/README.md) · [Pattern gallery](tutorial/patterns.md) · [Notebooks of the algorithms](docs/code/notebooks.md) · [Video course](https://www.youtube.com/playlist?list=PLKP768gjVJmDer6MajaLbwtfC9ULVuaCZ) · [Worked examples](https://udaylab.github.io/PAMI/patterns/index.html) · [User guide](https://pami-1.readthedocs.io/en/latest/user_guide/index.html) |
| **Look up** | [Documentation and API](https://pami-1.readthedocs.io) · [Datasets](docs/data/datasets.md) |
| **Develop** | [For coders](https://udaylab.github.io/PAMI/code/index.html) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Roadmap](ROADMAP.md) · [How an algorithm is added](images/pamiDevelopmentSteps.png) · [Inputs and outputs of an algorithm](images/inputOutputPAMIalgo.png) |

A real application: [air pollution analytics](https://colab.research.google.com/github/udayLab/PAMI/blob/main/notebooks/airPollutionAnalytics.ipynb).

## Getting help

- **Questions:** [GitHub Discussions](https://github.com/UdayLab/PAMI/discussions). Beginners are welcome.
- **Errors:** [GitHub Issues](https://github.com/UdayLab/PAMI/issues). Please add the program, a few lines of the data that you may share, and the whole error message.
- **Security problems:** see the [security policy](SECURITY.md).

## Contributing

Reports, corrections, documentation, examples and new algorithms are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to set up a development copy and which checks a change must pass. Everyone who takes part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

The idea of PAMI came from the [Kitsuregawa Lab](https://www.tkl.iis.u-tokyo.ac.jp/new/resources?lang=en) of the University of Tokyo, and it has been developed at the University of Aizu since 2020.

## License

PAMI is free software under the [GNU Affero General Public License, version 3 or any later version](LICENSE) (AGPL-3.0-or-later), and you may run it without accepting any other terms. Whoever distributes PAMI or a modified version must do so under this licence with the source code, and whoever lets others use a modified version over a network, for example in a web service, must offer them its source code (Section 13). The versions released before this change remain available under the GNU General Public License, version 3 or later. The online services of the project (the hosted datasets, the documentation site and the issue tracker) have [terms of use](CONSUMER_TERMS.md), with a [usage policy](USAGE_POLICY.md), a [disclaimer of results](DISCLAIMER.md) and a [privacy statement](PRIVACY.md); [What you should know before using PAMI](ACCEPTANCE.md) summarises them.
