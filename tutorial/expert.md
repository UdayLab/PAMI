# 🔬 Expert: scale, automate and extend

[Tutorial](README.md) · [Setup](setup.md) · [Beginner](beginner.md) · [Intermediate](intermediate.md) · [Master](master.md) · **Expert** · [Help](help.md)

**You will** run PAMI without supervision, use graphics cards and clusters, and write, check and contribute an algorithm.
**You need** good knowledge of Python, and the files `baskets.csv` and `sales.csv` in your folder.

![Five steps: write the algorithm, compare it with a known one, document it, run the correctness benchmark, open a pull request](images/ownAlgorithm.jpg)

## Step 1: run algorithms from scripts

Every algorithm is a program: input, output, thresholds in the order of the constructor, and the separator.

```bash
python -m PAMI.frequentPattern.basic.FPGrowth baskets.csv patterns.txt 12 ,
```

`python -m PAMI` in front of the module adds hard limits of time and memory. It ends with the code 124 when the time is over and 125 when the memory is:

```bash
python -m PAMI --timeout 600 --memory-limit-mb 2048 PAMI.frequentPattern.basic.FPGrowth baskets.csv patterns.txt 12 ,
```

The valid values of every parameter are printed by

```bash
python -m PAMI.agent --constraints PFPGrowth
```

## Step 2: scale up

| Your data or machine | Use | Install |
|---|---|---|
| fits into memory | the `basic` algorithms | nothing more |
| dense, with long patterns | the `closed` and `maximal` algorithms | nothing more |
| NVIDIA graphics card | the `cuda` algorithms, such as `PAMI.frequentPattern.cuda.cuEclat` | the extra `gpu`, and the CUDA toolkit |
| Apache Spark cluster | the `pyspark` algorithms, such as `PAMI.frequentPattern.pyspark.parallelFPGrowth` | the extra `spark`, and Java |

Compare on a sample first: a graphics card or a cluster does not pay off for a small database. With `--gpu` or `--spark`, the agent includes these algorithms in its comparison and asks before it uses them.

## Step 3: study the search

![Animation: Apriori counts candidates level by level and drops the infrequent ones](../finalSphinxDocs/images/apriori.gif)

The [algorithm guide](../finalSphinxDocs/user_guide/choosing.rst) shows FP-growth and ECLAT in the same way.

Every algorithm counts the candidates whose support it tested, which shows the effect of a pruning technique independently of the machine:

```python
from PAMI.frequentPattern.basic.Apriori import Apriori

miner = Apriori("baskets.csv", 12, sep=",", keepCandidates=True)
miner.mine()
print(len(miner.getPatterns()), "patterns from", miner.getNumberOfCandidates(), "candidates")
```

```text
Frequent patterns were generated successfully using Apriori algorithm
22 patterns from 46 candidates
```

`getEnergyConsumed()` gives the energy of the run in joules, and `getEnergyMethod()` says whether it was measured or estimated.

## Step 4: write an algorithm

Derive the class from `TabularPatternMiner` and implement `mine()`. The base class adds the data frame, `save()`, `printResults()` and the other shared methods. This small example finds pairs only:

```python
import time
from collections import Counter
from itertools import combinations

import psutil

from PAMI._minerBase import TabularPatternMiner


class PairMiner(TabularPatternMiner):
    """Find the pairs of items that occur together in at least minSup transactions."""

    _frameStyle = "spaceJoined"        # how a pattern is written in the data frame ...
    _textStyle = "tabJoined"           # ... and in a file

    def __init__(self, iFile, minSup, sep="\t"):
        self._iFile, self._minSup, self._sep = iFile, minSup, sep
        self._finalPatterns = {}
        self._startTime = self._endTime = 0.0
        self._memoryUSS = self._memoryRSS = 0

    def mine(self):
        self._startTime = time.time()
        counts = Counter()
        with open(self._iFile, encoding="utf-8") as file:
            for line in file:
                items = sorted(set(line.strip().split(self._sep)))
                counts.update(combinations(items, 2))
        self._finalPatterns = {pair: n for pair, n in counts.items() if n >= self._minSup}
        self._endTime = time.time()
        memory = psutil.Process().memory_full_info()
        self._memoryUSS, self._memoryRSS = memory.uss, memory.rss


pairs = PairMiner("baskets.csv", 12, sep=",")
pairs.mine()
print(pairs.getPatternsAsDataFrame().head(3))
pairs.save("pairs.txt")
```

```text
       Patterns  Support
0  bread butter       32
1  bread coffee       15
2    bread milk       16
```

## Step 5: check it

An algorithm must return the complete and correct set of patterns. Compare it with a known algorithm, on many databases and thresholds:

```python
import random

from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

draw = random.Random(1)
agree = 0
for trial in range(20):
    with open("random.txt", "w") as file:
        for _ in range(30):
            file.write("\t".join(draw.sample("abcdefgh", draw.randint(1, 6))) + "\n")
    minSup = draw.randint(2, 10)
    known, own = FPGrowth("random.txt", minSup), PairMiner("random.txt", minSup)
    known.mine()
    own.mine()
    expected = {frozenset(p): n for p, n in known.getPatterns().items() if len(p) == 2}
    agree += expected == {frozenset(p): n for p, n in own.getPatterns().items()}
print("the same patterns in", agree, "of 20 databases")
```

```text varies
the same patterns in 20 of 20 databases
```

For the algorithms of PAMI, the correctness benchmark does this with stored, independently computed results:

![Animation: the correctness benchmark checks FPGrowth, and all 12 cases pass](images/expert.gif)

```bash
python -m PAMI.benchmark.check PAMI.frequentPattern.basic.FPGrowth.FPGrowth
```

## Step 6: use the agent in a program

The agent validates every result with a definition that shares no code with the algorithms, and records the experiment:

```python
from PAMI.agent import PAMIAgent, Policy, checkExplanation

agent = PAMIAgent(policy=Policy(autonomy="full", maxSeconds=60, maxMemoryMB=2048))
outcome = agent.run(database="baskets.csv", spec={"family": "frequentPattern", "parameters": {"minSup": 12}})
print(outcome.state, len(outcome.getPatterns()))
print(checkExplanation("Bread and butter are together on 32 receipts.", outcome)["status"])
print(checkExplanation("Bread and butter are together on 40 receipts.", outcome)["status"])
```

```text
COMPLETED 22
supported
unsupported
```

`checkExplanation` compares the numbers of a text, such as the answer of a language model, with the result.

## Step 7: connect your own language model

The chats accept every service with the interface of OpenAI, and further models through a plugin: a Python package with a subclass of `PAMI.chat.ChatProvider`. The [guide to the chats](../finalSphinxDocs/user_guide/chat.rst) has a complete example.

## Step 8: contribute

1. Fork PAMI, and place the class in `PAMI/<family>/<variant>/<Algorithm>.py`.
2. Document it with the [template of the docstrings](../finalSphinxDocs/contributing/docstrings.rst).
3. Run the tests and the benchmark listed in [CONTRIBUTING.md](../CONTRIBUTING.md).
4. Open a pull request, and state how you checked the result.

If you use PAMI in a publication, please cite the [JMLR paper](https://jmlr.org/papers/v25/22-1026.html).

## Check yourself

- [ ] I can run PAMI in a script with limits.
- [ ] I can compare the candidates of two algorithms.
- [ ] I can write an algorithm and prove by tests that it is correct.

**Next:** exercise 10 of the [exercises](exercises.md), the [documentation](https://pami-1.readthedocs.io), and the [open issues](https://github.com/UdayLab/PAMI/issues).
