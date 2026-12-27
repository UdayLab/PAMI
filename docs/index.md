# PAMI: pattern mining in Python

PAMI is a free Python library that discovers interesting patterns in transactions, time series, locations,
sequences, graphs and other data. Install it with `pip install pami`.

| | |
|---|---|
| **Start** | [Install PAMI and mine your first patterns](https://pami-1.readthedocs.io/en/latest/getting_started/index.html) |
| **Begin** | [Tutorial for beginners, intermediate users, masters and experts](https://github.com/UdayLab/PAMI/blob/main/tutorial/README.md), [setup](https://github.com/UdayLab/PAMI/blob/main/tutorial/setup.md), [pattern gallery](https://github.com/UdayLab/PAMI/blob/main/tutorial/patterns.md) |
| **Learn** | [User guide](https://pami-1.readthedocs.io/en/latest/user_guide/index.html), [tutorials with notebooks](tutorials.md) and the worked examples below |
| **Look up** | [Every algorithm](https://pami-1.readthedocs.io/en/latest/api/index.html), [formats of the databases](https://pami-1.readthedocs.io/en/latest/user_guide/databases.html), [ready-made datasets](datasets.md) |
| **Develop** | [Coder's manual](codersManual/index.md), [source code](https://github.com/UdayLab/PAMI) |
| **About** | [Motivation, and the people who support PAMI](manuals/aboutPAMI.md) |

## Worked examples

Each page defines one kind of pattern and mines it in a small database that you can check by hand.

### Transactional databases

- [Frequent patterns in a transactional database](frequentPatternMining.md)
- [Frequent patterns with relative support](relativeFrequentPatternMining.md)
- [Frequent patterns with multiple minimum supports](multipleMinSupFrequentPatternMining.md)
- [Correlated patterns in a transactional database](correlatePatternMining.md)
- [Weighted frequent patterns in a transactional database](weightedFrequentPattern.md)

### Temporal databases

- [Periodic-frequent patterns in a temporal database](periodicFrequentPatternMining.md)
- [Local periodic patterns in a temporal database](localPeriodicPatternMining.md)
- [Partial periodic-frequent patterns in a temporal database](partialPeriodicFrequentPattern.md)
- [Partial periodic patterns in a temporal database](partialPeriodicPatternMining.md)
- [Periodic-correlated patterns in a temporal database](periodicCorrelatedPatternMining.md)
- [Stable periodic-frequent patterns in a temporal database](stablePeriodicPatterns.md)
- [Recurring patterns in a temporal database](RecurringPatterns.md)
- [Weighted frequent regular patterns in a temporal database](weightedFrequentRegularPatterns.md)

### Geo-referenced databases

- [Geo-referenced frequent patterns in a transactional database](frequentSpatialPatternMining.md)
- [Geo-referenced periodic-frequent patterns in a temporal database](periodicFrequentSpatial.md)
- [Geo-referenced partial periodic patterns in a temporal database](partialPeriodicSpatialPatternMining.md)
- [Weighted frequent neighbourhood patterns](weightedSpatialFrequentPattern.md)

### Utility databases

- [High utility patterns in a utility database](highUtilityPatternMining.md)
- [High utility-frequent patterns in a utility database](highUtiltiyFrequentPatternMining.md)
- [Spatial high utility patterns in a utility database](highUtilitySpatialPatternMining.md)

### Fuzzy databases

- [Fuzzy frequent patterns in a fuzzy database](fuzzyFrequentPatternMining.md)
- [Correlated fuzzy patterns in a quantitative database](fuzzyCorrelatedPatternMining.md)
- [Geo-referenced fuzzy frequent patterns](fuzzyFrequentSpatialPatternMining.md)
- [Fuzzy periodic-frequent patterns in a fuzzy temporal database](fuzzyPeriodicFrequentPatternMining.md)
- [Geo-referenced fuzzy periodic-frequent patterns](fuzzySpatialPeriodicFrequentPatternMining.md)

### Uncertain databases

- [Frequent patterns in an uncertain database](uncertainFrequentPatternMining.md)
- [Periodic-frequent patterns in an uncertain temporal database](uncertainPeriodicFrequentPatternMining.md)
- [Weighted frequent patterns in an uncertain database](weightedUncertainFrequentPatterns.md)

### An introduction with an application

- [Periodic-frequent patterns in air pollution data](tutorials/periodicFrequentPattern.md)
