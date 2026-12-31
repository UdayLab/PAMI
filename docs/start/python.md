# First patterns in Python

<!-- video: firstPatterns -->
??? example "Watch the video: Your first patterns in Python (0:48)"

    <video controls preload="none" crossorigin="anonymous" width="100%" poster="../videos/005_firstPatterns.jpg" aria-label="Video: Your first patterns in Python"><source src="../videos/005_firstPatterns.mp4" type="video/mp4"><track kind="captions" srclang="en" label="English" src="../videos/005_firstPatterns.vtt" default></video>

<!-- /video -->

You know a little Python: this page is for you. [Install PAMI](install.md) first, and put [baskets.csv](../files/baskets.csv) and [sales.csv](../files/sales.csv) into your folder.

![Animation: a short Python program is typed, and its output shows the patterns of the shop](../img/tutorial/intermediate.gif)

## Three moves

All algorithms of PAMI are used in the same way: **create** one with the data and the threshold, call **`mine()`**, and **read** the patterns.

```python
from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

miner = FPGrowth("baskets.csv", minSup=12, sep=",")
miner.mine()
patterns = miner.getPatternsAsDataFrame()
print(patterns.head(9))
```

```text
Frequent patterns were generated successfully using frequentPatternGrowth algorithm
       Patterns  Support
0         bread       36
1        butter       32
2          milk       29
3        coffee       24
4         sugar       23
5        apples       15
6          eggs       13
7           jam       13
8  bread,butter       32
```

!!! warning "The most common mistake"

    A forgotten `sep=","`. PAMI expects tabs between the items unless you say otherwise; without it, a whole line is read as one item.

## Look at the interesting ones

The result is a pandas data frame, which you can sort and filter.

```python
patterns["Length"] = patterns["Patterns"].str.count(",") + 1
together = patterns[patterns["Length"] >= 2].sort_values("Support", ascending=False)
print(together.head(3).to_string(index=False))
miner.save("patterns.txt")
```

```text
    Patterns  Support  Length
bread,butter       32       2
coffee,sugar       23       2
  bread,milk       16       2
```

## Choose the threshold

A whole number is a **count**, and a decimal number is a **share**: `minSup=12` means 12 receipts, and `minSup=0.2` means 20% of them.

## Begin with a spreadsheet

`sales.csv` has one product per line. Group the products by receipt:

```python
import pandas as pd

sales = pd.read_csv("sales.csv")
baskets = pd.DataFrame({"Transactions": sales.groupby("receipt")["product"].apply(list)})
again = FPGrowth(baskets, minSup=12)
again.mine()
print(len(again.getPatterns()), "patterns")
```

```text
Frequent patterns were generated successfully using frequentPatternGrowth algorithm
22 patterns
```

## Another question, another algorithm

Milk and bread are both popular, so they meet often without having anything to do with each other. A **correlated** pattern must also *belong together*:

```python
from PAMI.correlatedPattern.basic.CoMine import CoMine

miner = CoMine("baskets.csv", minSup=6, minAllConf=0.6, sep=",")
miner.mine()
found = miner.getPatternsAsDataFrame()
print(found[found["Patterns"].str.contains(" ")].to_string(index=False))
```

```text
Correlated patterns were generated successfully using CoMine algorithm
    Patterns  Support  Confidence
butter bread       32    0.888889
sugar coffee       23    0.958333
   fish rice        7    1.000000
```

**Next:** [find the pattern for your question](../patterns/index.md), or [let the agent choose the algorithm](../agent/python.md).
