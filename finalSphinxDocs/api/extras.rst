Utilities (PAMI.extras)
=======================

Programs to convert data into PAMI databases, compute statistics of a database, generate synthetic databases, transform quantitative data into fuzzy databases, build neighbourhood files and plot results.

calculateMISValues
------------------

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   PAMI.extras.calculateMISValues.usingBeta
   PAMI.extras.calculateMISValues.usingSD

convert
-------

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   PAMI.extras.convert.CSV2BitInteger
   PAMI.extras.convert.CSV2Integer
   PAMI.extras.convert.CSV2Parquet
   PAMI.extras.convert.denseDF2DB
   PAMI.extras.convert.DF2DB
   PAMI.extras.convert.fasta_to_csv
   PAMI.extras.convert.Parquet2CSV
   PAMI.extras.convert.sparseDF2DB
   PAMI.extras.convert.Subgraphs2FlatTransactions

dbStats
-------

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   PAMI.extras.dbStats.FuzzyDatabase
   PAMI.extras.dbStats.GeoreferencedTemporalDatabase
   PAMI.extras.dbStats.GeoreferencedTransactionalDatabase
   PAMI.extras.dbStats.MultipleTimeSeriesFuzzyDatabaseStats
   PAMI.extras.dbStats.seqentialDatabase
   PAMI.extras.dbStats.SequentialDatabase
   PAMI.extras.dbStats.TemporalDatabase
   PAMI.extras.dbStats.TransactionalDatabase
   PAMI.extras.dbStats.UncertainTemporalDatabase
   PAMI.extras.dbStats.UncertainTransactionalDatabase
   PAMI.extras.dbStats.UtilityDatabase

fuzzyTransformation
-------------------

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   PAMI.extras.fuzzyTransformation.temporalToFuzzy
   PAMI.extras.fuzzyTransformation.transactionalToFuzzy
   PAMI.extras.fuzzyTransformation.utilityToFuzzy

generateDatabase
----------------

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   PAMI.extras.generateDatabase.generateBinaryDatabase
   PAMI.extras.generateDatabase.generateSpatioTemporalDatabase
   PAMI.extras.generateDatabase.generateSpatioTransactionalDatabase
   PAMI.extras.generateDatabase.generateTemporalDatabase
   PAMI.extras.generateDatabase.generateTransactionalDatabase

graph
-----

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   PAMI.extras.graph.DF2Fig
   PAMI.extras.graph.DF2Tex
   PAMI.extras.graph.GraphConvertor
   PAMI.extras.graph.graphTransactionExtras
   PAMI.extras.graph.plotAssociationRuleScatter
   PAMI.extras.graph.plotFrequentPatternSetsGraph
   PAMI.extras.graph.plotItemCooccurrenceHeatmap
   PAMI.extras.graph.plotLineGraphFromDictionary
   PAMI.extras.graph.PlotLineGraphs4DataFrame
   PAMI.extras.graph.Results2Latex
   PAMI.extras.graph.sortedPatternFrequencyGraph
   PAMI.extras.graph.visualizeFuzzyPatterns
   PAMI.extras.graph.visualizePatterns

imageProcessing
---------------

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   PAMI.extras.imageProcessing.imagery2Databases

inputOutputExamples
-------------------

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   PAMI.extras.inputOutputExamples.databases
   PAMI.extras.inputOutputExamples.registry
   PAMI.extras.inputOutputExamples.run

messaging
---------

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   PAMI.extras.messaging.discord
   PAMI.extras.messaging.gmail

neighbours
----------

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   PAMI.extras.neighbours.FindNeighboursUsingEuclidean
   PAMI.extras.neighbours.FindNeighboursUsingGeodesic

stats
-----

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   PAMI.extras.stats.graphDatabase
   PAMI.extras.stats.sequentialDatabase
   PAMI.extras.stats.SymbolicSequentialDatabase
   PAMI.extras.stats.temporalDatabase
   PAMI.extras.stats.TransactionalDatabase
   PAMI.extras.stats.utilityDatabase

syntheticDataGenerator
----------------------

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   PAMI.extras.syntheticDataGenerator.BinaryDatabase
   PAMI.extras.syntheticDataGenerator.certainGraphTransactions
   PAMI.extras.syntheticDataGenerator.createSyntheticGeoreferentialTransactions
   PAMI.extras.syntheticDataGenerator.createSyntheticGeoreferentialUncertainTransaction
   PAMI.extras.syntheticDataGenerator.createSyntheticTemporal
   PAMI.extras.syntheticDataGenerator.createSyntheticTransactions
   PAMI.extras.syntheticDataGenerator.createSyntheticUncertainTemporal
   PAMI.extras.syntheticDataGenerator.createSyntheticUncertainTransactions
   PAMI.extras.syntheticDataGenerator.createSyntheticUtility
   PAMI.extras.syntheticDataGenerator.fuzzyDatabase
   PAMI.extras.syntheticDataGenerator.fuzzyGeoReferentialTemporalDatabase
   PAMI.extras.syntheticDataGenerator.fuzzyGeoReferentialTransactionalDatabase
   PAMI.extras.syntheticDataGenerator.fuzzyTemporalDatabase
   PAMI.extras.syntheticDataGenerator.generateSpatioTemporal
   PAMI.extras.syntheticDataGenerator.generateSpatioTransactional
   PAMI.extras.syntheticDataGenerator.generateTemporal
   PAMI.extras.syntheticDataGenerator.generateTransactional
   PAMI.extras.syntheticDataGenerator.generateUncertainTemporal
   PAMI.extras.syntheticDataGenerator.generateUncertainTransactional
   PAMI.extras.syntheticDataGenerator.generateUtilityTemporal
   PAMI.extras.syntheticDataGenerator.generateUtilityTransactional
   PAMI.extras.syntheticDataGenerator.GeoReferentialSequentialDatabase
   PAMI.extras.syntheticDataGenerator.geoReferentialTemporalDatabase
   PAMI.extras.syntheticDataGenerator.GeoReferentialTemporalDatabaseByTriangle
   PAMI.extras.syntheticDataGenerator.geoReferentialTransactionalDatabase
   PAMI.extras.syntheticDataGenerator.GeoReferentialTransactionalDatabaseByTriangle
   PAMI.extras.syntheticDataGenerator.NucleotideSequence
   PAMI.extras.syntheticDataGenerator.SequentialDatabase
   PAMI.extras.syntheticDataGenerator.symbolicSequenceDatabase
   PAMI.extras.syntheticDataGenerator.syntheticUtilityDatabase
   PAMI.extras.syntheticDataGenerator.TemporalDatabase
   PAMI.extras.syntheticDataGenerator.TransactionalDatabase
   PAMI.extras.syntheticDataGenerator.UncertainTransactionalDatabase
   PAMI.extras.syntheticDataGenerator.UtilityDatabase

tuning
------

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   PAMI.extras.tuning.databases
   PAMI.extras.tuning.experiments
   PAMI.extras.tuning.tuner

visualize
---------

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   PAMI.extras.visualize.graphs
