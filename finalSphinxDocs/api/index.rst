API reference
=============

This reference lists every algorithm of PAMI, grouped by the kind of database it mines and then by the pattern family. All algorithms share the interface described in :doc:`../user_guide/miners`: construct a miner with the database and the user-specified thresholds, call ``mine()``, and read the patterns with ``getPatterns()``, ``getPatternsAsDataFrame()`` or ``save()``.

Transactional databases
-----------------------

Each transaction is a set of items.

.. list-table::
   :widths: 60 40
   :header-rows: 0

   * - :doc:`Correlated patterns <correlatedPattern>`
     - ``PAMI.correlatedPattern`` (3 algorithms)
   * - :doc:`Coverage patterns <coveragePattern>`
     - ``PAMI.coveragePattern`` (4 algorithms)
   * - :doc:`Fault-tolerant frequent patterns <faultTolerantFrequentPattern>`
     - ``PAMI.faultTolerantFrequentPattern`` (3 algorithms)
   * - :doc:`Frequent patterns <frequentPattern>`
     - ``PAMI.frequentPattern`` (25 algorithms)
   * - :doc:`Frequent patterns with multiple minimum supports <multipleMinimumSupportBasedFrequentPattern>`
     - ``PAMI.multipleMinimumSupportBasedFrequentPattern`` (3 algorithms)
   * - :doc:`Relative frequent patterns <relativeFrequentPattern>`
     - ``PAMI.relativeFrequentPattern`` (1 algorithm)
   * - :doc:`Weighted frequent patterns <weightedFrequentPattern>`
     - ``PAMI.weightedFrequentPattern`` (1 algorithm)

Temporal databases
------------------

Each transaction is a set of items with a timestamp.

.. list-table::
   :widths: 60 40
   :header-rows: 0

   * - :doc:`Local periodic patterns <localPeriodicPattern>`
     - ``PAMI.localPeriodicPattern`` (3 algorithms)
   * - :doc:`Partial periodic patterns <partialPeriodicPattern>`
     - ``PAMI.partialPeriodicPattern`` (11 algorithms)
   * - :doc:`Partial periodic patterns in multiple time series <partialPeriodicPatternInMultipleTimeSeries>`
     - ``PAMI.partialPeriodicPatternInMultipleTimeSeries`` (1 algorithm)
   * - :doc:`Partial periodic-frequent patterns <partialPeriodicFrequentPattern>`
     - ``PAMI.partialPeriodicFrequentPattern`` (4 algorithms)
   * - :doc:`Periodic-correlated patterns <periodicCorrelatedPattern>`
     - ``PAMI.periodicCorrelatedPattern`` (1 algorithm)
   * - :doc:`Periodic-frequent patterns <periodicFrequentPattern>`
     - ``PAMI.periodicFrequentPattern`` (13 algorithms)
   * - :doc:`Recurring patterns <recurringPattern>`
     - ``PAMI.recurringPattern`` (1 algorithm)
   * - :doc:`Stable periodic-frequent patterns <stablePeriodicFrequentPattern>`
     - ``PAMI.stablePeriodicFrequentPattern`` (4 algorithms)
   * - :doc:`Weighted frequent regular patterns <weightedFrequentRegularPattern>`
     - ``PAMI.weightedFrequentRegularPattern`` (1 algorithm)

Georeferenced databases
-----------------------

Items are locations, linked by a neighbourhood file.

.. list-table::
   :widths: 60 40
   :header-rows: 0

   * - :doc:`Georeferenced frequent patterns <georeferencedFrequentPattern>`
     - ``PAMI.georeferencedFrequentPattern`` (14 algorithms)
   * - :doc:`Georeferenced frequent sequential patterns <georeferencedFrequentSequencePattern>`
     - ``PAMI.georeferencedFrequentSequencePattern`` (2 algorithms)
   * - :doc:`Georeferenced partial periodic patterns <georeferencedPartialPeriodicPattern>`
     - ``PAMI.georeferencedPartialPeriodicPattern`` (1 algorithm)
   * - :doc:`Georeferenced periodic-frequent patterns <geoReferencedPeriodicFrequentPattern>`
     - ``PAMI.geoReferencedPeriodicFrequentPattern`` (1 algorithm)
   * - :doc:`Spatial sequential patterns <sequentialSpatialPattern>`
     - ``PAMI.sequentialSpatialPattern`` (1 algorithm)
   * - :doc:`Weighted frequent neighbourhood patterns <weightedFrequentNeighbourhoodPattern>`
     - ``PAMI.weightedFrequentNeighbourhoodPattern`` (1 algorithm)

Utility databases
-----------------

Each item of a transaction carries a utility, such as a profit.

.. list-table::
   :widths: 60 40
   :header-rows: 0

   * - :doc:`High-utility frequent patterns <highUtilityFrequentPattern>`
     - ``PAMI.highUtilityFrequentPattern`` (1 algorithm)
   * - :doc:`High-utility georeferenced frequent patterns <highUtilityGeoreferencedFrequentPattern>`
     - ``PAMI.highUtilityGeoreferencedFrequentPattern`` (1 algorithm)
   * - :doc:`High-utility patterns <highUtilityPattern>`
     - ``PAMI.highUtilityPattern`` (6 algorithms)
   * - :doc:`High-utility patterns in data streams <highUtilityPatternsInStreams>`
     - ``PAMI.highUtilityPatternsInStreams`` (2 algorithms)
   * - :doc:`High-utility spatial patterns <highUtilitySpatialPattern>`
     - ``PAMI.highUtilitySpatialPattern`` (3 algorithms)
   * - :doc:`Relative high-utility patterns <relativeHighUtilityPattern>`
     - ``PAMI.relativeHighUtilityPattern`` (3 algorithms)

Fuzzy databases
---------------

Each item of a transaction carries a membership degree in [0, 1].

.. list-table::
   :widths: 60 40
   :header-rows: 0

   * - :doc:`Fuzzy correlated patterns <fuzzyCorrelatedPattern>`
     - ``PAMI.fuzzyCorrelatedPattern`` (2 algorithms)
   * - :doc:`Fuzzy frequent patterns <fuzzyFrequentPattern>`
     - ``PAMI.fuzzyFrequentPattern`` (4 algorithms)
   * - :doc:`Fuzzy georeferenced frequent patterns <fuzzyGeoreferencedFrequentPattern>`
     - ``PAMI.fuzzyGeoreferencedFrequentPattern`` (2 algorithms)
   * - :doc:`Fuzzy georeferenced periodic-frequent patterns <fuzzyGeoreferencedPeriodicFrequentPattern>`
     - ``PAMI.fuzzyGeoreferencedPeriodicFrequentPattern`` (2 algorithms)
   * - :doc:`Fuzzy partial periodic patterns <fuzzyPartialPeriodicPatterns>`
     - ``PAMI.fuzzyPartialPeriodicPatterns`` (2 algorithms)
   * - :doc:`Fuzzy partial periodic-frequent patterns <fuzzyPartialPeriodicFrequentPattern>`
     - ``PAMI.fuzzyPartialPeriodicFrequentPattern`` (2 algorithms)
   * - :doc:`Fuzzy periodic-frequent patterns <fuzzyPeriodicFrequentPattern>`
     - ``PAMI.fuzzyPeriodicFrequentPattern`` (2 algorithms)

Uncertain databases
-------------------

Each item of a transaction carries an existential probability.

.. list-table::
   :widths: 60 40
   :header-rows: 0

   * - :doc:`Uncertain fault-tolerant frequent patterns <uncertainFaultTolerantFrequentPattern>`
     - ``PAMI.uncertainFaultTolerantFrequentPattern`` (1 algorithm)
   * - :doc:`Uncertain frequent patterns <uncertainFrequentPattern>`
     - ``PAMI.uncertainFrequentPattern`` (7 algorithms)
   * - :doc:`Uncertain georeferenced frequent patterns <uncertainGeoreferencedFrequentPattern>`
     - ``PAMI.uncertainGeoreferencedFrequentPattern`` (1 algorithm)
   * - :doc:`Uncertain periodic-frequent patterns <uncertainPeriodicFrequentPattern>`
     - ``PAMI.uncertainPeriodicFrequentPattern`` (2 algorithms)
   * - :doc:`Weighted uncertain frequent patterns <weightedUncertainFrequentPattern>`
     - ``PAMI.weightedUncertainFrequentPattern`` (1 algorithm)

Sequence databases
------------------

Each record is an ordered list of itemsets.

.. list-table::
   :widths: 60 40
   :header-rows: 0

   * - :doc:`Contiguous frequent patterns <contiguousFrequentPattern>`
     - ``PAMI.contiguousFrequentPattern`` (1 algorithm)
   * - :doc:`Sequential patterns <sequentialPattern>`
     - ``PAMI.sequentialPattern`` (7 algorithms)
   * - :doc:`Sequential patterns with multiple minimum supports <multipleMinimumSupportBasedSequentialPattern>`
     - ``PAMI.multipleMinimumSupportBasedSequentialPattern`` (1 algorithm)

Graph databases
---------------

Each record is a labelled graph.

.. list-table::
   :widths: 60 40
   :header-rows: 0

   * - :doc:`Frequent subgraphs <subgraphMining>`
     - ``PAMI.subgraphMining`` (2 algorithms)
   * - :doc:`Frequent subgraphs in uncertain graphs <uncertainGraphMining>`
     - ``PAMI.uncertainGraphMining`` (1 algorithm)
   * - :doc:`Graph transactional coverage patterns <graphTransactionalCoveragePattern>`
     - ``PAMI.graphTransactionalCoveragePattern`` (1 algorithm)

Association rules
-----------------

Rules derived from frequent patterns.

.. list-table::
   :widths: 60 40
   :header-rows: 0

   * - :doc:`Association rules <AssociationRules>`
     - ``PAMI.AssociationRules`` (3 algorithms)

Datasets and utilities
----------------------

.. list-table::
   :widths: 60 40

   * - :doc:`Benchmark datasets <datasets>`
     - ``PAMI.datasets``
   * - :doc:`Utilities: conversion, statistics, generation, plots <extras>`
     - ``PAMI.extras``
   * - :doc:`Validity constraints of all algorithms <constraints>`
     - ``PAMI.constraints``
   * - :doc:`Validity constraints and PAMI.agent: the programming interface <agent>`
     - ``PAMI.constraints``, ``PAMI.agent``
   * - :doc:`Assistant, chat and GUI: the programming interface <chat>`
     - ``PAMI.assistant``, ``PAMI.chat``, ``PAMI.gui``

.. toctree::
   :hidden:

   frequentPattern
   correlatedPattern
   faultTolerantFrequentPattern
   multipleMinimumSupportBasedFrequentPattern
   relativeFrequentPattern
   coveragePattern
   weightedFrequentPattern
   periodicFrequentPattern
   partialPeriodicPattern
   partialPeriodicFrequentPattern
   localPeriodicPattern
   recurringPattern
   stablePeriodicFrequentPattern
   periodicCorrelatedPattern
   weightedFrequentRegularPattern
   partialPeriodicPatternInMultipleTimeSeries
   georeferencedFrequentPattern
   geoReferencedPeriodicFrequentPattern
   georeferencedPartialPeriodicPattern
   georeferencedFrequentSequencePattern
   weightedFrequentNeighbourhoodPattern
   sequentialSpatialPattern
   highUtilityPattern
   highUtilityFrequentPattern
   highUtilitySpatialPattern
   highUtilityGeoreferencedFrequentPattern
   relativeHighUtilityPattern
   highUtilityPatternsInStreams
   fuzzyFrequentPattern
   fuzzyCorrelatedPattern
   fuzzyPeriodicFrequentPattern
   fuzzyPartialPeriodicPatterns
   fuzzyPartialPeriodicFrequentPattern
   fuzzyGeoreferencedFrequentPattern
   fuzzyGeoreferencedPeriodicFrequentPattern
   uncertainFrequentPattern
   uncertainPeriodicFrequentPattern
   uncertainGeoreferencedFrequentPattern
   uncertainFaultTolerantFrequentPattern
   weightedUncertainFrequentPattern
   sequentialPattern
   multipleMinimumSupportBasedSequentialPattern
   contiguousFrequentPattern
   subgraphMining
   uncertainGraphMining
   graphTransactionalCoveragePattern
   AssociationRules
   datasets
   extras
   constraints
   agent
   chat
