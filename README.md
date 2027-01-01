<div align="center">

![PAMI Agent-AI: Pattern Mining and Knowledge Discovery. A robot genie in a magician's dress with the letters KDD asks: What's your wish? A scientist at a laptop answers: Find valuable patterns. The wand of the genie points at a database named Big Data, in which the pattern beer, diapers lights up. 158 algorithms, 47 pattern families, 34+ synthetic data generators, free and open source. Agentic, ReAct, intent handling, works with LLMs. Five steps: intent understanding, data preparation, algorithm orchestration, pattern mining and validation, explanation and knowledge discovery.](images/newBanner_v4.png)

[![PyPI](https://img.shields.io/pypi/v/PAMI)](https://pypi.org/project/pami/) [![Python versions](https://img.shields.io/pypi/pyversions/PAMI)](https://pypi.org/project/pami/) [![CI](https://github.com/UdayLab/PAMI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/UdayLab/PAMI/actions/workflows/ci.yml) [![Documentation](https://readthedocs.org/projects/pami-1/badge/?version=latest)](https://pami-1.readthedocs.io/en/latest/?badge=latest)

[Website](https://udaylab.github.io/PAMI/) · [Documentation](https://pami-1.readthedocs.io) · [Tutorial](tutorial/README.md) · [Notebooks](notebooks/README.md) · [Discussions](https://github.com/UdayLab/PAMI/discussions)

[![Watch PAMI on YouTube](https://img.shields.io/badge/YouTube-Watch%20the%20video-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://www.youtube.com/playlist?list=PLMUdv3JEymlw) [![Follow PAMI on Instagram](https://img.shields.io/badge/Instagram-Follow%20%40patternmining-E4405F?style=for-the-badge&logo=instagram&logoColor=white)](https://www.instagram.com/patternmining/)

</div>

**PAMI** is a free Python library that finds the patterns hidden in data: what is bought together, which streets are congested at the same hours, which symptoms return at regular intervals. It has **158 algorithms** for **47 families of patterns**, on ordinary computers, NVIDIA GPUs and Apache Spark.

**Agent-AI** lets you use them in your own words. It examines your data, proposes an algorithm with its thresholds, waits for your approval, checks the result and explains it. The language model only advises: PAMI computes the patterns, and the model never sees the rows of your data.

## Installation

```shell
pip install pami
```

PAMI needs Python 3.10 or later. [More options](https://pami-1.readthedocs.io/en/latest/getting_started/install.html): Excel files, maps, GPU, Spark, Claude.

## Ask in your own words

```shell
python -m PAMI.gui                     # in your browser
python -m PAMI.chat purchases.csv      # in the terminal
```

![A recorded session in the browser: an example dataset is added, an algorithm is run with minSup 0.2, 16 patterns are found, those with bread are searched, and the button to save them is shown](images/pamiChat.gif)

*Recorded without a language model: with "Run an algorithm" you choose everything yourself. For questions in your own words, [get a model](https://udaylab.github.io/PAMI/agent/setup.html), free on your computer or from a service.*

Nothing is sent to a model on another computer before you allow it; the [privacy statement](PRIVACY.md) lists what is sent then. A language model can be wrong, so compare its explanations with the table of patterns.

## Or write a program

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

Every algorithm is used in the same way: create it with the data and its thresholds, call `mine()`, and read the patterns. `minSup=3` means three transactions, and `minSup=0.3` means 30 % of them. For your own file, write `FPGrowth("purchases.csv", minSup=3, sep=",")`.

## Which pattern do I need?

| You want to know | Pattern | Start with |
|---|---|---|
| What occurs together often? | frequent | `FPGrowth` |
| What occurs together often **and** belongs together? | correlated | `CoMine` |
| What returns at regular intervals? | periodic-frequent | `PFPGrowth` |
| What occurs together in nearby places? | georeferenced | `SpatialECLAT` |
| Which sets earn the most? | high-utility | `EFIM` |
| What follows what? | sequential | `PrefixSpan` |
| Which structures recur in networks? | frequent subgraph | `GSpan` |

[All algorithms](https://pami-1.readthedocs.io/en/latest/api/index.html) · [How to choose](finalSphinxDocs/user_guide/choosing.rst) · [All patterns in pictures](tutorial/patterns.md)

## How it works

![Architecture of PAMI in four layers. 1: ways to use it, the browser, the chat, the agent, other AI programs and Python code. 2: Agent-AI in three parts. Intent handling reads what you want and asks if something is missing. ReAct reasons, calls a tool and observes the result until it can answer. Agentic mining prepares, plans, waits for your approval, mines, certifies and explains. A language model only reads and advises. 3: the PAMI library with 158 algorithms in 47 pattern families. 4: the data, from files to company databases](images/pamiArchitecture.jpg)

Agent-AI has three parts:

- **Intent handling** finds out what you want: the kind of your question and everything the answer must contain. It asks you if something is missing.
- **ReAct** lets the language model work in steps. It reasons, calls a tool such as a search or a calculation, and reads the result, until it can answer.
- **Agentic mining** prepares the data, plans the run, mines, checks the result and explains it.

You approve every run. For 34 of the 47 families, the agent then checks the result exactly: it proves that no pattern is wrong or missing, or names those that are. [How it works inside](https://udaylab.github.io/PAMI/agent/framework.html)

## Learn more

[![Start](https://img.shields.io/badge/🚀%20Start-0a3f9e?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#start) [![Use it](https://img.shields.io/badge/💬%20Use%20it-1f3a9a?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#use-it) [![Agent-AI](https://img.shields.io/badge/🤖%20Agent--AI-2b1e8a?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#agent-ai) [![Find my pattern](https://img.shields.io/badge/🔍%20Find%20my%20pattern-4a1f9c?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#find-my-pattern) [![Help](https://img.shields.io/badge/❓%20Help-6421ae?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#help) [![Cite](https://img.shields.io/badge/📖%20Cite-7a22c2?style=for-the-badge)](https://udaylab.github.io/PAMI/index.html#cite)

| You want to | Read |
|---|---|
| start without programming | [Beginner](tutorial/beginner.md) |
| mine your own files | [Intermediate](tutorial/intermediate.md) · [Prepare your data](https://udaylab.github.io/PAMI/data/rules.html) · [Datasets](docs/data/datasets.md) |
| choose, prepare and trust | [Master](tutorial/master.md) |
| build with it, or add an algorithm | [Expert](tutorial/expert.md) · [For coders](https://udaylab.github.io/PAMI/code/index.html) · [Contributing](CONTRIBUTING.md) |
| try an algorithm in the browser | [One notebook for every algorithm](notebooks/README.md) |
| watch and follow | [YouTube](https://www.youtube.com/playlist?list=PLMUdv3JEymlw) · [Instagram](https://www.instagram.com/patternmining/) |
| get help | [Common questions](tutorial/help.md) · [Discussions](https://github.com/UdayLab/PAMI/discussions) · [Report an error](https://github.com/UdayLab/PAMI/issues) · [Security](SECURITY.md) |

The idea of PAMI came from the [Kitsuregawa Lab](https://www.tkl.iis.u-tokyo.ac.jp/new/resources?lang=en) of the University of Tokyo, and it has been developed at the University of Aizu since 2020. Everyone who takes part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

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
