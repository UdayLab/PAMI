# 🚀 Intermediate: mine your files with Python

[Tutorial](README.md) · [Setup](setup.md) · [Beginner](beginner.md) · **Intermediate** · [Master](master.md) · [Expert](expert.md) · [Help](help.md)

**You will** read a file, find its patterns, choose a useful threshold and save the result, with a few lines of Python.
**You need** PAMI ([Setup](setup.md)), or only a browser: [open this page as a notebook in Colab](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/tutorial/notebooks/intermediate.ipynb).

![Animation: a short Python program is typed, and its output shows the patterns of the shop](images/intermediate.gif)

## Step 1: get the practice data

Save this program as `first.py` and run it with `python first.py`. You can add the code of the following steps to the same file.

```python
from pathlib import Path
from urllib.request import urlretrieve

address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
for name in ("baskets.csv", "sales.csv"):
    if not Path(name).exists():
        urlretrieve(address + name, name)
print(Path("baskets.csv").read_text().splitlines()[1])
```

```text
bread,butter,jam,apples
```

Every line of `baskets.csv` is one receipt, and commas separate its products.

## Step 2: find the patterns

Every algorithm of PAMI is used in the same three moves: **create** it with the data and the threshold, call **`mine()`**, and **read** the patterns.

```python
from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

miner = FPGrowth("baskets.csv", minSup=12, sep=",")
miner.mine()
patterns = miner.getPatternsAsDataFrame()
print(len(patterns), "patterns")
print(patterns.head(10))
```

```text
Frequent patterns were generated successfully using frequentPatternGrowth algorithm
22 patterns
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
9    bread,milk       16
```

> **The most common mistake** is a forgotten `sep=","`. PAMI expects tabs between the items unless you tell it otherwise. Without `sep=","`, a whole line is read as one item.

## Step 3: look at the interesting ones

The result is a pandas data frame, so you can sort and filter it.

```python
patterns["Length"] = patterns["Patterns"].str.count(",") + 1
together = patterns[patterns["Length"] >= 2].sort_values("Support", ascending=False, kind="stable")
print(together.head(5).to_string(index=False))
```

```text
         Patterns  Support  Length
     bread,butter       32       2
     coffee,sugar       23       2
       bread,milk       16       2
      butter,milk       15       2
bread,butter,milk       15       3
```

## Step 4: choose the threshold

A whole number is a count, and a decimal number is a share: `minSup=12` means 12 receipts, and `minSup=0.2` means 20% of them, which is the same here.

```python
for minSup in (30, 12, 6, 3, 1):
    trial = FPGrowth("baskets.csv", minSup=minSup, sep=",")
    trial.mine()
    print("minSup", minSup, "->", len(trial.getPatterns()), "patterns")
```

```text
Frequent patterns were generated successfully using frequentPatternGrowth algorithm
minSup 30 -> 3 patterns
Frequent patterns were generated successfully using frequentPatternGrowth algorithm
minSup 12 -> 22 patterns
Frequent patterns were generated successfully using frequentPatternGrowth algorithm
minSup 6 -> 62 patterns
Frequent patterns were generated successfully using frequentPatternGrowth algorithm
minSup 3 -> 149 patterns
Frequent patterns were generated successfully using frequentPatternGrowth algorithm
minSup 1 -> 1199 patterns
```

![Bar chart of the same numbers](images/thresholds.jpg)

Begin high, and lower the value until the patterns become useful.

## Step 5: too many patterns? Ask for fewer

| You want | Algorithm |
|---|---|
| only the largest patterns | `MaxFPGrowth` |
| no pattern that a larger one with the same support already covers | `CHARM` |
| the *k* most frequent patterns, without a threshold | `FAE` |

```python
from PAMI.frequentPattern.topk.FAE import FAE

best = FAE("baskets.csv", k=5, sep=",")
best.mine()
print(best.getPatternsAsDataFrame())
```

```text
 TopK frequent patterns were successfully generated using FAE algorithm.
       Patterns  Support
0         bread       36
1        butter       32
2  bread butter       32
3          milk       29
4        coffee       24
```

## Step 6: from patterns to rules

"Customers who buy coffee also buy ..." is an **association rule**. Its **confidence** is the share of the receipts with coffee that also have the other product.

```python
from PAMI.AssociationRules.basic.confidence import confidence

rules = confidence(patterns[["Patterns", "Support"]], minConf=0.95, sep=",")
rules.mine()
found = rules.getPatternsAsDataFrame()
print(found[found["Antecedent"].isin(["coffee", "sugar"])].to_string(index=False))
```

```text
Association rules successfully generated
Antecedent Consequent  Support  Confidence
    coffee      sugar       23    0.958333
     sugar     coffee       23    1.000000
```

## Step 7: use a table from a spreadsheet

`sales.csv` has one product per line. Group the products by receipt, and PAMI reads the data frame directly:

```python
import pandas as pd

sales = pd.read_csv("sales.csv")
print(sales.head(3))
baskets = pd.DataFrame({"Transactions": sales.groupby("receipt")["product"].apply(list)})
again = FPGrowth(baskets, minSup=12)
again.mine()
print(len(again.getPatterns()), "patterns, as before")
```

```text
   receipt  day product  quantity  price
0        1    1   bread         2      3
1        1    1  butter         2      4
2        1    1  coffee         1      9
Frequent patterns were generated successfully using frequentPatternGrowth algorithm
22 patterns, as before
```

## Step 8: save the result

```python
miner.save("patterns.txt")                          # one pattern per line, with its support
patterns.to_csv("patterns.csv", index=False)        # for a spreadsheet
print(Path("patterns.csv").read_text().splitlines()[9])
```

```text
"bread,butter",32,2
```

## Check yourself

- [ ] I can mine a file of my own and set `sep`.
- [ ] I can tell `minSup=12` from `minSup=0.2`.
- [ ] I can turn a table into transactions.
- [ ] I can explain what a confidence of 0.96 means.

**Next:** exercises 4 to 6 of the [exercises](exercises.md), or [Master](master.md).
