# Your first algorithm

In this page you write a complete algorithm for PAMI, run it, and test it. You need Python, [PAMI](../start/install.md) and [baskets.csv](../files/baskets.csv).

## 1. The task

We search for **pairs** of items that occur together in at least `minSup` transactions. It is a small task, so that you see how an algorithm is built and not how a clever one works.

## 2. The program

You write two methods. `__init__` keeps the input, and `mine()` fills `self._finalPatterns`. The base class `TabularPatternMiner` adds everything else, such as the data frame and `save()`.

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
            for line in file:                                      # one line is one transaction
                items = sorted(set(line.strip().split(self._sep)))
                counts.update(combinations(items, 2))              # count all pairs of this transaction
        self._finalPatterns = {pair: n for pair, n in counts.items() if n >= self._minSup}
        self._endTime = time.time()
        memory = psutil.Process().memory_full_info()
        self._memoryUSS, self._memoryRSS = memory.uss, memory.rss
```

## 3. Run it

```python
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

## 4. Is it right?

A result that looks right is not enough. Compare your algorithm with a known one, on many small random databases:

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

If no known algorithm exists for your kind of pattern, write the definition down as a slow program that tries all combinations, and compare with that.

## 5. Make it better

![Animation: Apriori counts candidates level by level and drops the infrequent ones](../img/docs/apriori.gif)

`PairMiner` counts all pairs. Most algorithms are fast because they **do not count** what cannot become a pattern: if bread is rare, then no pair with bread can be frequent. [Learn in pictures](../patterns/learn.md) shows how Apriori, FP-growth and ECLAT use this idea.

**Next:** [add your algorithm to PAMI](contribute.md).
