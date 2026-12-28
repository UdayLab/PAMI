# For coders

![How an algorithm of PAMI is built](../img/tutorial/ownAlgorithm.jpg)

## What do you want to do?

<div class="grid cards" markdown>

-   :material-play-box:{ .lg } **Use PAMI in my program**

    Three lines per algorithm, data frames in and out.

    [First patterns in Python](../start/python.md)

-   :material-robot:{ .lg } **Build with the agent**

    Let it choose, run and check; test what an LLM has programmed; plug in your own model.

    [Expert: build with it](../agent/build.md)

-   :material-puzzle:{ .lg } **Write my own algorithm**

    A complete, working one in 30 lines, and how to test it.

    [Your first algorithm](algorithm.md)

-   :material-source-pull:{ .lg } **Add it to PAMI**

    From the fork to the pull request.

    [Contribute](contribute.md)

</div>

## Find your way in the code

```text
PAMI/
├── frequentPattern/             a family: one kind of pattern
│   ├── basic/                   a variant: basic, closed, maximal, topk, ...
│   │   ├── abstract.py          what all algorithms of this folder share
│   │   ├── FPGrowth.py          an algorithm: one file, one class of the same name
│   │   └── ECLAT.py
│   └── closed/ ...
├── periodicFrequentPattern/ ... 46 more families
├── agent/                       the agent: plan, run, check, report
├── chat/  gui/  assistant/      the conversation, the browser page, the free models
├── benchmark/                   stored results for the tests
└── extras/                      converters, statistics, graphs, maps
tests/                           the same folders as PAMI/
```

The import follows the folders: `from PAMI.frequentPattern.basic.FPGrowth import FPGrowth`.

## What every algorithm can do

| Method | Gives you |
|---|---|
| `mine()` | runs the algorithm |
| `getPatterns()` | a dictionary of the patterns and their measures |
| `getPatternsAsDataFrame()` | the same as a pandas data frame |
| `save(file)` | the patterns in a file |
| `getRuntime()`, `getMemoryRSS()` | seconds and bytes of the last run |
| `getNumberOfCandidates()` | how many candidates were tested, a measure of the search that does not depend on the computer |
| `getEnergyConsumed()`, `getEnergyMethod()` | joules, and whether they were measured or estimated |

## Look things up

- [Every algorithm](https://pami-1.readthedocs.io/en/latest/api/index.html) with its parameters, steps, references and an example
- [Notebooks of the algorithms](notebooks.md), which open in Google Colab
- [Anatomy of an algorithm](https://pami-1.readthedocs.io/en/latest/user_guide/miners.html): the base classes in detail
