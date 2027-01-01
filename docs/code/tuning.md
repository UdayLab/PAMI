# Choose the fastest algorithm

Several algorithms of PAMI find the same patterns, but one may need a second and another an hour. `PAMI.extras.tuning` has learned from 900 runs on 25 synthetic databases which one suits which data. It adapts to your computer with every run that you let it record.

It changes only **how long** you wait. The patterns stay the same.

## Ask for a recommendation

```python
from PAMI.extras.tuning import Tuner

advice = Tuner().recommend("myDatabase.txt", "frequentPattern", {"minSup": 300})
for row in advice["ranking"][:3]:
    print(row["algorithm"], row["options"], round(row["seconds"], 1), "s", row["patterns"], "patterns")
print(advice["reliable"], advice["reason"])
```

Or in a terminal:

```console
python -m PAMI.extras.tuning recommend myDatabase.txt frequentPattern minSup=300
```

| You get | Meaning |
|---|---|
| `ranking` | the algorithms with their options, the fastest first, with the predicted runtime, memory and number of patterns |
| `reliable` | `False` if your data are unlike all data that the tuner knows |
| `reason` | one sentence for you, or for a language model |

The tuner knows frequent, maximal frequent, correlated, periodic-frequent, partial periodic, high utility, uncertain frequent and fuzzy frequent patterns.

!!! note "A prediction is not a measurement"
    The numbers are estimates. If `reliable` is `False`, compare the first few algorithms on a part of your data. [PAMI Agent-AI](../agent/index.md) does this by itself: the tuner names up to three candidates, and short trials on your data decide.

## Let it learn from your runs

```python
tuner = Tuner(own="myRuns.jsonl")
tuner.record("myDatabase.txt", "frequentPattern", {"minSup": 300},
             "PAMI.frequentPattern.basic.FPGrowth.FPGrowth", {},
             {"status": "ok", "seconds": 4.2, "peakMemoryMB": 250, "patterns": 4540})
```

The file stays on your computer. It holds the sizes of your data, the thresholds and the runtime, but no transaction and no name of an item.

## Which support gives a useful number of patterns?

```python
Tuner().suggestMinSup("myDatabase.txt", target=(100, 1000))
```

This returns supports that probably give 100 to 1,000 patterns. Choose one yourself, because the support decides which patterns you get.

## Make your own knowledge

You can repeat the experiments on your computer, with other databases and limits:

```console
python -m PAMI.extras.tuning generate databases --count 25 --maxTransactions 1000000 --maxItems 500
python -m PAMI.extras.tuning run databases runs.jsonl --settings 5 --timeout 60 --jobs 2
python -m PAMI.extras.tuning evaluate runs.jsonl
python -m PAMI.extras.tuning learn runs.jsonl knowledge.json
```

1. `generate` makes random databases: transactional, temporal, utility, uncertain and fuzzy ones, from sparse to dense.
2. `run` tries every algorithm with every option at different thresholds. If you stop it, the next call continues.
3. `evaluate` tests the tuner on databases that it has not seen.
4. `learn` stores the knowledge. Use it with `Tuner(json.load(open("knowledge.json"))["runs"])`.

More jobs at the same time finish sooner, but they disturb the measured runtimes.
