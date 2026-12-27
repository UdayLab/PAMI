# Exercises

[Tutorial](README.md) · [Setup](setup.md) · [Beginner](beginner.md) · [Intermediate](intermediate.md) · [Master](master.md) · [Expert](expert.md) · [Help](help.md)

All exercises use the [practice data](README.md#the-practice-data). Try first, and then open the solution. Teachers are welcome to use them in class.

## 🌱 Beginner

**1.** How many patterns of `baskets.csv` are on at least half of the receipts?

<details>
<summary>Solution</summary>

Half of 60 is 30. With `minSup` 30, PAMI finds 3 patterns: bread, butter, and both together.
</details>

**2.** On how many receipts are fish and rice together? Is one of them ever sold without the other?

<details>
<summary>Solution</summary>

Run FPGrowth with `minSup` 6 and search for `fish`. Fish, rice, and both together all have the support 7, so that neither is sold without the other.
</details>

**3.** Why is a `minSup` of 1 a bad idea?

<details>
<summary>Solution</summary>

Every combination on any receipt becomes a pattern: 1,199 for only 60 receipts. Nobody can read them, and most occur by chance.
</details>

## 🚀 Intermediate

**4.** Find the patterns on at least 10% of the receipts without computing the number of receipts yourself.

<details>
<summary>Solution</summary>

```python
from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

miner = FPGrowth("baskets.csv", minSup=0.1, sep=",")
miner.mine()
print(len(miner.getPatterns()))
```

```text
Frequent patterns were generated successfully using frequentPatternGrowth algorithm
62
```
</details>

**5.** Which patterns are the largest ones that reach a support of 12?

<details>
<summary>Solution</summary>

```python
from PAMI.frequentPattern.maximal.MaxFPGrowth import MaxFPGrowth

miner = MaxFPGrowth("baskets.csv", minSup=12, sep=",")
miner.mine()
print(miner.getPatternsAsDataFrame())
```

```text
Maximal Frequent patterns were generated successfully using MaxFp-Growth algorithm
                    Patterns  Support
0                        jam       13
1                       eggs       13
2                     apples       15
3  bread butter coffee sugar       12
4          bread butter milk       15
```
</details>

**6.** What happens if you forget `sep=","`?

<details>
<summary>Solution</summary>

```python
miner = FPGrowth("baskets.csv", minSup=2)
miner.mine()
print(miner.getPatternsAsDataFrame().head(3))
```

```text
Frequent patterns were generated successfully using frequentPatternGrowth algorithm
                         Patterns  Support
0                            milk        6
1  bread,butter,coffee,sugar,milk        3
2               bread,butter,milk        3
```

Each whole line is one item, such as `milk,apples`. PAMI counts identical receipts, which is not what you want.
</details>

## 🎯 Master

**7.** Which kind of pattern answers each question? (a) Which alarms always come before a failure? (b) Which streets are congested together and lie side by side? (c) Which products bring the most money together?

<details>
<summary>Solution</summary>

(a) sequential patterns, (b) geo-referenced frequent patterns, (c) high-utility patterns.
</details>

**8.** Bread and milk are together on 16 receipts. Is this an association?

<details>
<summary>Solution</summary>

No. Bread is on 36 and milk on 29 of 60 receipts. If they had nothing to do with each other, we would expect them together on 36 × 29 / 60 = 17.4 receipts. They meet slightly less often than that.
</details>

**9.** Which products are sold at least every three days?

<details>
<summary>Solution</summary>

```python
import pandas as pd
from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth

sales = pd.read_csv("sales.csv")
perDay = sales.groupby("day")["product"].agg(lambda products: sorted(set(products)))
miner = PFPGrowth(pd.DataFrame({"TS": perDay.index, "Transactions": perDay.values}), minSup=4, maxPer=3)
miner.mine()
result = miner.getPatternsAsDataFrame()
result["Patterns"] = result["Patterns"].str.split().str.join(" + ")
print(result)
```

```text
Periodic Frequent patterns were generated successfully using PFPGrowth algorithm
         Patterns  Support  Periodicity
0           bread       27            3
1          butter       26            3
2            milk       22            3
3  butter + bread       26            3
```
</details>

## 🔬 Expert

**10.** Extend `PairMiner` of the [expert tutorial](expert.md#step-4-write-an-algorithm), so that it counts only pairs of items that are frequent themselves. Why does it lose no pattern?

<details>
<summary>Solution</summary>

Read the file once to count the single items, and drop the items below `minSup` before you form the pairs. The support of a pair is at most the support of each of its items, because every transaction with the pair contains both. A pair with an infrequent item can therefore not be frequent. This is the *downward closure property*, on which Apriori is built.
</details>
