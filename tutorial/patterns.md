# Which patterns can PAMI find?

[Tutorial](README.md) · [Setup](setup.md) · [Beginner](beginner.md) · [Intermediate](intermediate.md) · [Master](master.md) · [Expert](expert.md) · [Help](help.md)

PAMI finds 47 types of patterns. Every picture shows a small database, one algorithm with its thresholds, and the result; the marked rows belong to the marked pattern.

First choose the kind of data that you have:

![Eight kinds of data with one line of each](../finalSphinxDocs/images/databases.jpg)

- [Transactional databases](#transactional-databases): Each transaction is a set of items.
- [Temporal databases](#temporal-databases): Each transaction is a set of items with a timestamp.
- [Georeferenced databases](#georeferenced-databases): Items are locations, linked by a neighbourhood file.
- [Utility databases](#utility-databases): Each item of a transaction carries a utility, such as a profit.
- [Fuzzy databases](#fuzzy-databases): Each item of a transaction carries a membership degree in [0, 1].
- [Uncertain databases](#uncertain-databases): Each item of a transaction carries an existential probability.
- [Sequence databases](#sequence-databases): Each record is an ordered list of itemsets.
- [Graph databases](#graph-databases): Each record is a labelled graph.
- [Association rules](#association-rules): Rules derived from frequent patterns.

## Transactional databases

### Frequent patterns

![An example of frequent patterns](../finalSphinxDocs/images/patterns/frequentPattern.jpg)

Algorithms: [`PAMI.frequentPattern`](../PAMI/frequentPattern)

### Correlated patterns

![An example of correlated patterns](../finalSphinxDocs/images/patterns/correlatedPattern.jpg)

Algorithms: [`PAMI.correlatedPattern`](../PAMI/correlatedPattern)

### Fault-tolerant frequent patterns

![An example of fault-tolerant frequent patterns](../finalSphinxDocs/images/patterns/faultTolerantFrequentPattern.jpg)

Algorithms: [`PAMI.faultTolerantFrequentPattern`](../PAMI/faultTolerantFrequentPattern)

### Frequent patterns with multiple minimum supports

![An example of frequent patterns with multiple minimum supports](../finalSphinxDocs/images/patterns/multipleMinimumSupportBasedFrequentPattern.jpg)

Algorithms: [`PAMI.multipleMinimumSupportBasedFrequentPattern`](../PAMI/multipleMinimumSupportBasedFrequentPattern)

### Relative frequent patterns

![An example of relative frequent patterns](../finalSphinxDocs/images/patterns/relativeFrequentPattern.jpg)

Algorithms: [`PAMI.relativeFrequentPattern`](../PAMI/relativeFrequentPattern)

### Coverage patterns

![An example of coverage patterns](../finalSphinxDocs/images/patterns/coveragePattern.jpg)

Algorithms: [`PAMI.coveragePattern`](../PAMI/coveragePattern)

### Weighted frequent patterns

![An example of weighted frequent patterns](../finalSphinxDocs/images/patterns/weightedFrequentPattern.jpg)

Algorithms: [`PAMI.weightedFrequentPattern`](../PAMI/weightedFrequentPattern)

## Temporal databases

### Periodic-frequent patterns

![An example of periodic-frequent patterns](../finalSphinxDocs/images/patterns/periodicFrequentPattern.jpg)

Algorithms: [`PAMI.periodicFrequentPattern`](../PAMI/periodicFrequentPattern)

### Partial periodic patterns

![An example of partial periodic patterns](../finalSphinxDocs/images/patterns/partialPeriodicPattern.jpg)

Algorithms: [`PAMI.partialPeriodicPattern`](../PAMI/partialPeriodicPattern)

### Partial periodic-frequent patterns

![An example of partial periodic-frequent patterns](../finalSphinxDocs/images/patterns/partialPeriodicFrequentPattern.jpg)

Algorithms: [`PAMI.partialPeriodicFrequentPattern`](../PAMI/partialPeriodicFrequentPattern)

### Local periodic patterns

![An example of local periodic patterns](../finalSphinxDocs/images/patterns/localPeriodicPattern.jpg)

Algorithms: [`PAMI.localPeriodicPattern`](../PAMI/localPeriodicPattern)

### Recurring patterns

![An example of recurring patterns](../finalSphinxDocs/images/patterns/recurringPattern.jpg)

Algorithms: [`PAMI.recurringPattern`](../PAMI/recurringPattern)

### Stable periodic-frequent patterns

![An example of stable periodic-frequent patterns](../finalSphinxDocs/images/patterns/stablePeriodicFrequentPattern.jpg)

Algorithms: [`PAMI.stablePeriodicFrequentPattern`](../PAMI/stablePeriodicFrequentPattern)

### Periodic-correlated patterns

![An example of periodic-correlated patterns](../finalSphinxDocs/images/patterns/periodicCorrelatedPattern.jpg)

Algorithms: [`PAMI.periodicCorrelatedPattern`](../PAMI/periodicCorrelatedPattern)

### Weighted frequent regular patterns

![An example of weighted frequent regular patterns](../finalSphinxDocs/images/patterns/weightedFrequentRegularPattern.jpg)

Algorithms: [`PAMI.weightedFrequentRegularPattern`](../PAMI/weightedFrequentRegularPattern)

### Partial periodic patterns in multiple time series

![An example of partial periodic patterns in multiple time series](../finalSphinxDocs/images/patterns/partialPeriodicPatternInMultipleTimeSeries.jpg)

Algorithms: [`PAMI.partialPeriodicPatternInMultipleTimeSeries`](../PAMI/partialPeriodicPatternInMultipleTimeSeries)

## Georeferenced databases

### Georeferenced frequent patterns

![An example of georeferenced frequent patterns](../finalSphinxDocs/images/patterns/georeferencedFrequentPattern.jpg)

Algorithms: [`PAMI.georeferencedFrequentPattern`](../PAMI/georeferencedFrequentPattern)

### Georeferenced periodic-frequent patterns

![An example of georeferenced periodic-frequent patterns](../finalSphinxDocs/images/patterns/geoReferencedPeriodicFrequentPattern.jpg)

Algorithms: [`PAMI.geoReferencedPeriodicFrequentPattern`](../PAMI/geoReferencedPeriodicFrequentPattern)

### Georeferenced partial periodic patterns

![An example of georeferenced partial periodic patterns](../finalSphinxDocs/images/patterns/georeferencedPartialPeriodicPattern.jpg)

Algorithms: [`PAMI.georeferencedPartialPeriodicPattern`](../PAMI/georeferencedPartialPeriodicPattern)

### Georeferenced frequent sequential patterns

![An example of georeferenced frequent sequential patterns](../finalSphinxDocs/images/patterns/georeferencedFrequentSequencePattern.jpg)

Algorithms: [`PAMI.georeferencedFrequentSequencePattern`](../PAMI/georeferencedFrequentSequencePattern)

### Weighted frequent neighbourhood patterns

![An example of weighted frequent neighbourhood patterns](../finalSphinxDocs/images/patterns/weightedFrequentNeighbourhoodPattern.jpg)

Algorithms: [`PAMI.weightedFrequentNeighbourhoodPattern`](../PAMI/weightedFrequentNeighbourhoodPattern)

### Spatial sequential patterns

![An example of spatial sequential patterns](../finalSphinxDocs/images/patterns/sequentialSpatialPattern.jpg)

Algorithms: [`PAMI.sequentialSpatialPattern`](../PAMI/sequentialSpatialPattern)

## Utility databases

### High-utility patterns

![An example of high-utility patterns](../finalSphinxDocs/images/patterns/highUtilityPattern.jpg)

Algorithms: [`PAMI.highUtilityPattern`](../PAMI/highUtilityPattern)

### High-utility frequent patterns

![An example of high-utility frequent patterns](../finalSphinxDocs/images/patterns/highUtilityFrequentPattern.jpg)

Algorithms: [`PAMI.highUtilityFrequentPattern`](../PAMI/highUtilityFrequentPattern)

### High-utility spatial patterns

![An example of high-utility spatial patterns](../finalSphinxDocs/images/patterns/highUtilitySpatialPattern.jpg)

Algorithms: [`PAMI.highUtilitySpatialPattern`](../PAMI/highUtilitySpatialPattern)

### High-utility georeferenced frequent patterns

![An example of high-utility georeferenced frequent patterns](../finalSphinxDocs/images/patterns/highUtilityGeoreferencedFrequentPattern.jpg)

Algorithms: [`PAMI.highUtilityGeoreferencedFrequentPattern`](../PAMI/highUtilityGeoreferencedFrequentPattern)

### Relative high-utility patterns

![An example of relative high-utility patterns](../finalSphinxDocs/images/patterns/relativeHighUtilityPattern.jpg)

Algorithms: [`PAMI.relativeHighUtilityPattern`](../PAMI/relativeHighUtilityPattern)

### High-utility patterns in data streams

![An example of high-utility patterns in data streams](../finalSphinxDocs/images/patterns/highUtilityPatternsInStreams.jpg)

Algorithms: [`PAMI.highUtilityPatternsInStreams`](../PAMI/highUtilityPatternsInStreams)

## Fuzzy databases

### Fuzzy frequent patterns

![An example of fuzzy frequent patterns](../finalSphinxDocs/images/patterns/fuzzyFrequentPattern.jpg)

Algorithms: [`PAMI.fuzzyFrequentPattern`](../PAMI/fuzzyFrequentPattern)

### Fuzzy correlated patterns

![An example of fuzzy correlated patterns](../finalSphinxDocs/images/patterns/fuzzyCorrelatedPattern.jpg)

Algorithms: [`PAMI.fuzzyCorrelatedPattern`](../PAMI/fuzzyCorrelatedPattern)

### Fuzzy periodic-frequent patterns

![An example of fuzzy periodic-frequent patterns](../finalSphinxDocs/images/patterns/fuzzyPeriodicFrequentPattern.jpg)

Algorithms: [`PAMI.fuzzyPeriodicFrequentPattern`](../PAMI/fuzzyPeriodicFrequentPattern)

### Fuzzy partial periodic patterns

![An example of fuzzy partial periodic patterns](../finalSphinxDocs/images/patterns/fuzzyPartialPeriodicPatterns.jpg)

Algorithms: [`PAMI.fuzzyPartialPeriodicPatterns`](../PAMI/fuzzyPartialPeriodicPatterns)

### Fuzzy partial periodic-frequent patterns

![An example of fuzzy partial periodic-frequent patterns](../finalSphinxDocs/images/patterns/fuzzyPartialPeriodicFrequentPattern.jpg)

Algorithms: [`PAMI.fuzzyPartialPeriodicFrequentPattern`](../PAMI/fuzzyPartialPeriodicFrequentPattern)

### Fuzzy georeferenced frequent patterns

![An example of fuzzy georeferenced frequent patterns](../finalSphinxDocs/images/patterns/fuzzyGeoreferencedFrequentPattern.jpg)

Algorithms: [`PAMI.fuzzyGeoreferencedFrequentPattern`](../PAMI/fuzzyGeoreferencedFrequentPattern)

### Fuzzy georeferenced periodic-frequent patterns

![An example of fuzzy georeferenced periodic-frequent patterns](../finalSphinxDocs/images/patterns/fuzzyGeoreferencedPeriodicFrequentPattern.jpg)

Algorithms: [`PAMI.fuzzyGeoreferencedPeriodicFrequentPattern`](../PAMI/fuzzyGeoreferencedPeriodicFrequentPattern)

## Uncertain databases

### Uncertain frequent patterns

![An example of uncertain frequent patterns](../finalSphinxDocs/images/patterns/uncertainFrequentPattern.jpg)

Algorithms: [`PAMI.uncertainFrequentPattern`](../PAMI/uncertainFrequentPattern)

### Uncertain periodic-frequent patterns

![An example of uncertain periodic-frequent patterns](../finalSphinxDocs/images/patterns/uncertainPeriodicFrequentPattern.jpg)

Algorithms: [`PAMI.uncertainPeriodicFrequentPattern`](../PAMI/uncertainPeriodicFrequentPattern)

### Uncertain georeferenced frequent patterns

![An example of uncertain georeferenced frequent patterns](../finalSphinxDocs/images/patterns/uncertainGeoreferencedFrequentPattern.jpg)

Algorithms: [`PAMI.uncertainGeoreferencedFrequentPattern`](../PAMI/uncertainGeoreferencedFrequentPattern)

### Uncertain fault-tolerant frequent patterns

![An example of uncertain fault-tolerant frequent patterns](../finalSphinxDocs/images/patterns/uncertainFaultTolerantFrequentPattern.jpg)

Algorithms: [`PAMI.uncertainFaultTolerantFrequentPattern`](../PAMI/uncertainFaultTolerantFrequentPattern)

### Weighted uncertain frequent patterns

![An example of weighted uncertain frequent patterns](../finalSphinxDocs/images/patterns/weightedUncertainFrequentPattern.jpg)

Algorithms: [`PAMI.weightedUncertainFrequentPattern`](../PAMI/weightedUncertainFrequentPattern)

## Sequence databases

### Sequential patterns

![An example of sequential patterns](../finalSphinxDocs/images/patterns/sequentialPattern.jpg)

Algorithms: [`PAMI.sequentialPattern`](../PAMI/sequentialPattern)

### Sequential patterns with multiple minimum supports

![An example of sequential patterns with multiple minimum supports](../finalSphinxDocs/images/patterns/multipleMinimumSupportBasedSequentialPattern.jpg)

Algorithms: [`PAMI.multipleMinimumSupportBasedSequentialPattern`](../PAMI/multipleMinimumSupportBasedSequentialPattern)

### Contiguous frequent patterns

![An example of contiguous frequent patterns](../finalSphinxDocs/images/patterns/contiguousFrequentPattern.jpg)

Algorithms: [`PAMI.contiguousFrequentPattern`](../PAMI/contiguousFrequentPattern)

## Graph databases

### Frequent subgraphs

![An example of frequent subgraphs](../finalSphinxDocs/images/patterns/subgraphMining.jpg)

Algorithms: [`PAMI.subgraphMining`](../PAMI/subgraphMining)

### Frequent subgraphs in uncertain graphs

![An example of frequent subgraphs in uncertain graphs](../finalSphinxDocs/images/patterns/uncertainGraphMining.jpg)

Algorithms: [`PAMI.uncertainGraphMining`](../PAMI/uncertainGraphMining)

### Graph transactional coverage patterns

![An example of graph transactional coverage patterns](../finalSphinxDocs/images/patterns/graphTransactionalCoveragePattern.jpg)

Algorithms: [`PAMI.graphTransactionalCoveragePattern`](../PAMI/graphTransactionalCoveragePattern)

## Association rules

### Association rules

![An example of association rules](../finalSphinxDocs/images/patterns/AssociationRules.jpg)

Algorithms: [`PAMI.AssociationRules`](../PAMI/AssociationRules)

**Next:** the [master tutorial](master.md) shows how to use four of them on one table.
