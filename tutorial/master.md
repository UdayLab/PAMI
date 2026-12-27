# 🎯 Master: ask the right question and trust the answer

[Tutorial](README.md) · [Setup](setup.md) · [Beginner](beginner.md) · [Intermediate](intermediate.md) · **Master** · [Expert](expert.md) · [Help](help.md)

**You will** choose the kind of pattern that answers your question, let the agent prepare and check a run, and separate real associations from chance.
**You need** the [intermediate tutorial](intermediate.md) and the files `baskets.csv` and `sales.csv` in your folder, or the [notebook in Colab](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/tutorial/notebooks/master.ipynb).

## Step 1: choose the question, not the algorithm

![Ten questions and the patterns that answer them](../images/pamiQuestions.jpg)

The [pattern gallery](patterns.md) has a picture of every pattern type. "What is frequent?" is only one question. The same table of sales answers several:

![Four questions to one shop: what sells together, what belongs together, what returns every week, and what earns the most](images/fourQuestions.jpg)

The next steps compute these four answers. The first line of the program loads the table:

```python
import pandas as pd

sales = pd.read_csv("sales.csv")
print(len(sales), "rows,", sales["receipt"].nunique(), "receipts,", sales["day"].nunique(), "days")
```

```text
213 rows, 60 receipts, 30 days
```

## Step 2: what really belongs together?

Milk and bread are both popular, so they meet often without having anything to do with each other. A **correlated** pattern must also reach `minAllConf`: its support divided by the support of its most frequent item.

```python
from PAMI.correlatedPattern.basic.CoMine import CoMine

miner = CoMine("baskets.csv", minSup=6, minAllConf=0.6, sep=",")
miner.mine()
result = miner.getPatternsAsDataFrame()
print(result[result["Patterns"].str.contains(" ")].to_string(index=False))
```

```text
Correlated patterns were generated successfully using CoMine algorithm
    Patterns  Support  Confidence
butter bread       32    0.888889
sugar coffee       23    0.958333
   fish rice        7    1.000000
```

These are the three hidden habits of the shop. Bread with milk has a support of 16, more than fish with rice, but it is not among them.

## Step 3: what returns regularly?

![Animation: the longest time without a product is its periodicity](../finalSphinxDocs/images/periodicity.gif)

A **periodic-frequent** pattern occurs often *and* never stays away longer than `maxPer`. It needs a time: here the day.

```python
from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth

perDay = sales.groupby("day")["product"].agg(lambda products: sorted(set(products)))
days = pd.DataFrame({"TS": perDay.index, "Transactions": perDay.values})
miner = PFPGrowth(days, minSup=4, maxPer=7)
miner.mine()
result = miner.getPatternsAsDataFrame()
result["Patterns"] = result["Patterns"].str.split().str.join(" + ")
print(result[result["Patterns"].str.contains("newspaper")].to_string(index=False))
```

```text
Periodic Frequent patterns were generated successfully using PFPGrowth algorithm
                  Patterns  Support  Periodicity
                 newspaper        5            7
         newspaper + sugar        5            7
        newspaper + coffee        5            7
newspaper + sugar + coffee        5            7
```

The newspaper is on only 5 of 30 days, so that a search for frequent products would miss it. It is sold every seven days, always with coffee and sugar.

## Step 4: what earns the most?

A **high-utility** pattern is judged by its value, here quantity times price.

```python
from PAMI.highUtilityPattern.basic.EFIM import EFIM

sales["value"] = sales["quantity"] * sales["price"]
receipts = sales.groupby("receipt")
values = pd.DataFrame({"Transactions": receipts["product"].apply(list),
                       "UtilitySum": receipts["value"].sum(),
                       "Utilities": receipts["value"].apply(list)})
miner = EFIM(values, minUtil=280)
miner.mine()
result = miner.getPatternsAsDataFrame().sort_values("Utility", ascending=False)
print(result.to_string(index=False))
```

```text
High Utility patterns were generated successfully using EFIM algorithm
                 Patterns  Utility
             sugar coffee      382
             butter bread      343
                   coffee      315
sugar coffee butter bread      311
      coffee butter bread      295
       sugar coffee bread      293
                fish rice      288
```

Fish with rice is on only 7 receipts and still earns 288.

## Step 5: let the agent do the routine

The agent reads the raw table, proposes each step of the preparation, compares algorithms, and runs the best one after your approval. It needs no language model when you name the family of patterns.

![Animation: the agent prepares sales.csv in two steps, asks for approval, and finds 62 patterns, 3 of them significant](images/master.gif)

*A recorded run; the waiting times are shortened, and the notice of the first start is left out.*

```bash
python -m PAMI.agent --database sales.csv --family frequentPattern --minSup 6 --significant --folder results
```

The folder `results` then holds one folder for the run, with a report (`report.md`), the patterns, and a record of every step, so that you can repeat it later.

## Step 6: is it more than chance?

The option `--significant` applies a statistical test with a correction for the many patterns that are tested. Of 51 patterns with two or more products, only 3 remain: coffee with sugar, bread with butter, and fish with rice. The same from Python:

```python
from PAMI.agent import PAMIAgent, Policy

agent = PAMIAgent(policy=Policy(autonomy="full"))        # "full" starts runs within the limits without asking
outcome = agent.run(database="baskets.csv", spec={"family": "frequentPattern", "parameters": {"minSup": 6},
                                                  "significant": True})
print(outcome.state)
for pattern in sorted(map(sorted, outcome.getPatterns())):    # the order depends on the algorithm that was chosen
    print(pattern)
```

```text
COMPLETED
['bread', 'butter']
['coffee', 'sugar']
['fish', 'rice']
```

> **A pattern is not a cause.** It says that things occur together, not why. Test an idea, such as moving the sugar next to the coffee, before you rely on it.

## Step 7: say how many patterns you want

If you do not know a good threshold, state a goal, and the agent searches for it:

```python
outcome = agent.run(database="baskets.csv", spec={"family": "frequentPattern",
                                                  "goal": {"minPatterns": 10, "maxPatterns": 25}})
print(outcome.extra["goal"]["met"], 10 <= len(outcome.getPatterns()) <= 25)
```

```text
True True
```

## Step 8: compare algorithms

Algorithms of one family return the same patterns but differ in time and memory. Compare them on your data, not on somebody else's:

```python
from PAMI.frequentPattern.basic.Apriori import Apriori
from PAMI.frequentPattern.basic.ECLAT import ECLAT
from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

rows = []
for algorithm in (Apriori, ECLAT, FPGrowth):
    miner = algorithm("baskets.csv", minSup=3, sep=",")
    miner.mine()
    rows.append({"algorithm": algorithm.__name__, "patterns": len(miner.getPatterns()),
                 "seconds": miner.getRuntime()})
print(pd.DataFrame(rows)[["algorithm", "patterns"]])
```

```text
Frequent patterns were generated successfully using Apriori algorithm
Frequent patterns were generated successfully using ECLAT algorithm
Frequent patterns were generated successfully using frequentPatternGrowth algorithm
  algorithm  patterns
0   Apriori       149
1     ECLAT       149
2  FPGrowth       149
```

The guide [Preparing data and comparing algorithms](../finalSphinxDocs/user_guide/experiments.rst) draws such results as graphs and writes them as LaTeX for a paper.

## Check yourself

- [ ] I can name the kind of pattern that answers my question.
- [ ] I can prepare a database with times and one with values.
- [ ] I can tell a frequent pattern from a significant one.
- [ ] I can give a colleague the report of a run.

**Next:** exercises 7 to 9 of the [exercises](exercises.md), or [Expert](expert.md).
