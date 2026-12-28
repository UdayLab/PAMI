# Make synthetic data

A **synthetic database** is made by a program, with random numbers. Use it to practise, to test your own code, or to measure how fast an algorithm is. Do not use it to learn something about the world: its patterns have no meaning.

![Eleven kinds of synthetic data and the class that makes each](../img/learn/generators.jpg)

This page shows the four kinds of **fuzzy** data step by step. The other kinds work in the same way, and [the documentation](https://pami-1.readthedocs.io/en/latest/learn/synthetic.html) has an example of each.

## What is fuzzy data?

In a shop, bread is in a basket or it is not. Other facts are a matter of degree: the air can be *a little* or *very* polluted. In fuzzy data every item therefore has a **degree** (also called membership), a number above 0 and up to 1.

![Animation: six rows get degrees, then times, then places, and at last the neighbours of the places](../img/learn/fuzzyGenerators.gif)

## Which generator do I need?

Ask two questions: does the *time* matter, and are the items *places*?

| My items are | Time matters? | Generator | Then find patterns with |
|---|---|---|---|
| names | no | `FuzzyDatabase` | `FFIMiner` |
| names | yes | `FuzzyTemporalDatabase` | `FPFPMiner` |
| places | no | `FuzzyGeoReferentialTransactionalDatabase` | `FFSPMiner` |
| places | yes | `FuzzyGeoReferentialTemporalDatabase` | `FGPFPMiner` |

[Install PAMI](../start/install.md) first, then run the programs below one after another, or [open them in Google Colab](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/notebooks/extras/syntheticDataGenerators/fuzzyDatabases.ipynb) without installing anything.

## 1. Only degrees

This makes 6 rows with at most 3 of 4 items. The `seed` is any whole number; the same number makes the same data again.

```python
from PAMI.extras.syntheticDataGenerator.fuzzyDatabase import FuzzyDatabase

generator = FuzzyDatabase(
    databaseSize=6, numItems=4, maxItemsPerTransaction=3, seed=105)
print(generator.create())
generator.save("fuzzy.txt")
```

```text
  Transactions            fuzzyValues
0    [3, 4, 1]   [0.975, 0.003, 0.32]
1    [3, 2, 1]   [0.871, 0.357, 0.17]
2          [1]                [0.676]
3       [3, 1]         [0.868, 0.441]
4    [4, 2, 3]  [0.903, 0.893, 0.943]
5    [2, 3, 1]  [0.627, 0.319, 0.983]
```

In the first row, item 3 has the degree 0.975, item 4 the degree 0.003 and item 1 the degree 0.32.

## 2. Degrees and times

```python
from PAMI.extras.syntheticDataGenerator.fuzzyTemporalDatabase import (
    FuzzyTemporalDatabase)

generator = FuzzyTemporalDatabase(
    databaseSize=6, numItems=4, maxItemsPerTransaction=3,
    occurrenceProbabilityOfSameTimestamp=0.1,
    occurrenceProbabilityToSkipSubsequentTimestamp=0.1,
    seed=105)
generator.create()
generator.save("fuzzyTemporal.txt")
print(open("fuzzyTemporal.txt").read())
```

```text
1	3	4	1:0.975	0.003	0.32
2	3	2	1:0.871	0.357	0.17
3	1:0.676
4	3	1:0.868	0.441
4	4	2	3:0.903	0.893	0.943
6	2	3	1:0.627	0.319	0.983
```

A line of the file is the time, the items, a colon, and the degrees in the same order. The two probabilities decide how regular the times are: here, on average, one row in ten shares the time of the row before, and one new time in ten skips a value. Both are 0.1 if you leave them out. In this small example, two rows share the time 4, and the time 5 is skipped.

## 3. Degrees and places

The items are now points on a map. `x1`, `y1`, `x2` and `y2` are the corners of the map, in whole numbers; `x2` and `y2` themselves are not used.

```python
from PAMI.extras.syntheticDataGenerator.fuzzyGeoReferentialTransactionalDatabase import (
    FuzzyGeoReferentialTransactionalDatabase)

generator = FuzzyGeoReferentialTransactionalDatabase(
    databaseSize=6, numItems=4, maxItemsPerTransaction=3,
    x1=0, y1=0, x2=5, y2=5, seed=105)
generator.create()
generator.save("fuzzyPlaces.txt")
print(open("fuzzyPlaces.txt").read())
```

```text
(2, 1)	(3, 3)	(3, 0):0.975	0.003	0.32
(2, 1)	(1, 4)	(3, 0):0.871	0.357	0.17
(3, 0):0.676
(2, 1)	(3, 0):0.868	0.441
(3, 3)	(1, 4)	(2, 1):0.903	0.893	0.943
(1, 4)	(2, 1)	(3, 0):0.627	0.319	0.983
```

An algorithm for places reports only places that are close to each other, so it needs a **second file** with the neighbours of every place. You choose the largest distance, `maxDist`:

```python
generator.saveNeighbours("neighbours.txt", maxDist=3)
print(open("neighbours.txt").read())
```

```text
(3, 0)	(2, 1)	(3, 3)
(1, 4)	(3, 3)
(2, 1)	(3, 0)	(3, 3)
(3, 3)	(3, 0)	(1, 4)	(2, 1)
```

The first place of a line is followed by all places at most 3 away from it.

## 4. Degrees, times and places

```python
from PAMI.extras.syntheticDataGenerator.fuzzyGeoReferentialTemporalDatabase import (
    FuzzyGeoReferentialTemporalDatabase)

generator = FuzzyGeoReferentialTemporalDatabase(
    databaseSize=6, numItems=4, maxItemsPerTransaction=3,
    x1=0, y1=0, x2=5, y2=5, seed=105)
generator.create()
generator.save("fuzzyPlacesInTime.txt")
generator.saveNeighbours("neighbours.txt", maxDist=3)
print(open("fuzzyPlacesInTime.txt").read())
```

```text
1	(2, 1)	(3, 3)	(3, 0):0.975	0.003	0.32
2	(2, 1)	(1, 4)	(3, 0):0.871	0.357	0.17
3	(3, 0):0.676
4	(2, 1)	(3, 0):0.868	0.441
4	(3, 3)	(1, 4)	(2, 1):0.903	0.893	0.943
6	(1, 4)	(2, 1)	(3, 0):0.627	0.319	0.983
```

## Find patterns in it

Which neighbouring places have high degrees together, again and again? `minSup=0.1` asks for a total degree of at least a tenth of the 6 rows, and `maxPer=3` allows no gap longer than 3.

```python
from PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner import (
    FGPFPMiner)

miner = FGPFPMiner("fuzzyPlacesInTime.txt", "neighbours.txt", minSup=0.1, maxPer=3)
miner.mine()
for pattern, support in miner.getPatterns().items():
    print(pattern.split("\t"), round(float(support), 3))
```

```text
['(3, 3)'] 0.906
['(3, 3)', '(2, 1)'] 0.906
['(1, 4)'] 1.877
['(3, 0)'] 2.59
['(3, 0)', '(2, 1)'] 1.25
['(2, 1)'] 3.976
```

The last pair, (3, 0) and (2, 1), has the total degree 1.25: in every row that has both places, the smaller degree counts.

[PAMI Agent-AI](../agent/index.md) can do this step for you: give it the files and say in your own words what you are looking for.

## How large should it be?

| Number | A first choice | If you increase it |
|---|---|---|
| `databaseSize` | 1,000 to practise, 100,000 to measure | more to read; the time grows about in proportion |
| `numItems` | 100 | every item becomes rarer, and there are fewer patterns |
| `maxItemsPerTransaction` | 10 | many more combinations; the time grows quickly |

The number of items in a row is drawn from 1 to `maxItemsPerTransaction`, so its average is about half of the largest value.

## For coders

- **Repeatable.** Each generator has its own source of random numbers, so your other random numbers do not change it. The same `seed` gives the same transactions and degrees in all four generators, the same times in both with times, and the same places in both with places; you can therefore study the effect of the times or the places alone.
- **No file needed.** `create()` returns a pandas data frame with the columns `TS` (only with times), `Transactions` and `fuzzyValues`, and `createNeighbours(maxDist)` one with `items` and `Neighbours`. The algorithms accept them in place of the file names.
- **Places as a dictionary.** `generator.itemPoint` maps every item number to its point, for example for a map.
- **Whole coordinates.** The algorithms read the text after the last full stop of an item as its fuzzy region, such as `.L` for low, so a coordinate such as 0.5 is refused.
- **One row per time.** `FPPFPMiner` and `FPPFPTwoPhase` need `occurrenceProbabilityOfSameTimestamp=0`.
- **Reference.** All parameters are in the [API documentation](https://pami-1.readthedocs.io/en/latest/api/extras.html), and the programs are in [the folder of the generators](https://github.com/UdayLab/PAMI/tree/main/PAMI/extras/syntheticDataGenerator).
