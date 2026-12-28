Make synthetic data
===================

A **synthetic database** is made by a program. It is useful when you

* want to practise and have no data yet,
* may not share the real data,
* want to know how the runtime grows with the size of the data, or
* test your own algorithm.

How is it made?
---------------

.. figure:: ../images/learn/generator.gif
   :width: 100%
   :alt: Animation: random numbers become the lengths of five transactions, which are then filled with random items

Three lines make a database, and a fourth saves it. The seed makes the result repeatable:

.. code-block:: python

   >>> import numpy as np
   >>> from PAMI.extras.syntheticDataGenerator.TransactionalDatabase import TransactionalDatabase
   >>> np.random.seed(0)
   >>> generator = TransactionalDatabase(databaseSize=5, avgItemsPerTransaction=3, numItems=8)
   >>> generator.create()
   >>> generator.save("synthetic.txt")
   >>> print(open("synthetic.txt").read().replace("\t", " "))
   2 7 4
   6 3 4 5
   3 6 7
   5 6 2
   5 3
   <BLANKLINE>

How do I choose the numbers?
----------------------------

=============================  =======================================================  ======================================
Number                         If you increase it                                       A first choice
=============================  =======================================================  ======================================
``databaseSize``               more to read; the runtime usually grows in proportion    1,000 to practise, 100,000 to measure
``avgItemsPerTransaction``     many more combinations; the runtime grows quickly        5 to 10
``numItems``                   the items become rarer, and there are fewer patterns     100 to 1,000
=============================  =======================================================  ======================================

The share of the table that is filled, the **density**, is about ``avgItemsPerTransaction / numItems``: 10 of 100 items
give a density of 10%. With random items, every item then has a support of about 10%, so choose ``minSup`` below that.

Which kind of data?
-------------------

.. figure:: ../images/learn/generators.jpg
   :width: 100%
   :alt: Eleven kinds of synthetic data and the class that generates each

.. tab-set::

   .. tab-item:: With time

      .. code-block:: python

         >>> from PAMI.extras.syntheticDataGenerator.TemporalDatabase import TemporalDatabase
         >>> generator = TemporalDatabase(databaseSize=1000, avgItemsPerTransaction=10, numItems=100,
         ...                              occurrenceProbabilityOfSameTimestamp=0.1,
         ...                              occurrenceProbabilityToSkipSubsequentTimestamp=0.1)
         >>> generator.create()
         >>> generator.save("temporal.txt")

   .. tab-item:: With values

      .. code-block:: python

         >>> from PAMI.extras.syntheticDataGenerator.UtilityDatabase import UtilityDatabase
         >>> generator = UtilityDatabase(databaseSize=1000, numItems=100, avgItemsPerTransaction=10,
         ...                             minInternalUtilityValue=1, maxInternalUtilityValue=9,
         ...                             minExternalUtilityValue=1, maxExternalUtilityValue=50)
         >>> generator.create()
         >>> generator.save("utility.txt")

   .. tab-item:: Fuzzy

      .. code-block:: python

         >>> from PAMI.extras.syntheticDataGenerator.fuzzyDatabase import FuzzyDatabase
         >>> generator = FuzzyDatabase(databaseSize=1000, numItems=100, maxItemsPerTransaction=10, seed=1)
         >>> database = generator.create()
         >>> generator.save("fuzzy.txt")

   .. tab-item:: Uncertain

      .. code-block:: python

         >>> from PAMI.extras.syntheticDataGenerator.UncertainTransactionalDatabase import UncertainTransactionalDatabase
         >>> generator = UncertainTransactionalDatabase(databaseSize=1000, avgItemsPerTransaction=10, numItems=100)
         >>> generator.create()
         >>> generator.save("uncertain.txt")

   .. tab-item:: Places

      .. code-block:: python

         >>> from PAMI.extras.syntheticDataGenerator.geoReferentialTransactionalDatabase import geoReferentialTransactionalDatabase
         >>> generator = geoReferentialTransactionalDatabase(databaseSize=1000, avgItemsPerTransaction=10, numItems=100,
         ...                                                 x1=0, y1=0, x2=50, y2=50)
         >>> generator.create()
         >>> generator.save("places.txt")

   .. tab-item:: Sequences

      .. code-block:: python

         >>> from PAMI.extras.syntheticDataGenerator.SequentialDatabase import SequentialDatabase
         >>> generator = SequentialDatabase(databaseSize=1000, numItems=100, avgItemsPerPatterns=2, avgPatternsPerSequence=5)
         >>> generator.create()
         >>> generator.save("sequences.txt")

   .. tab-item:: Graphs

      .. code-block:: python

         >>> from PAMI.extras.syntheticDataGenerator.certainGraphTransactions import certainGraphTransactions
         >>> generator = certainGraphTransactions(numGraphs=100, avgNumVertices=8, avgNumEdges=10,
         ...                                      numVertexLabels=4, numEdgeLabels=2, outputFileName="graphs.txt")

Fuzzy data
----------

In fuzzy data an item belongs to a transaction to a degree, a number above 0 and up to 1. There are four generators,
because the data may have times, places, both or neither:

.. figure:: ../images/learn/fuzzyGenerators.gif
   :width: 100%
   :alt: Animation: the same six transactions get degrees, then times, then places, and at last the neighbours of the places

==================  =============  =======================================================  =====================================
Items               Time           Generator                                                Patterns, for example
==================  =============  =======================================================  =====================================
names               no             ``FuzzyDatabase``                                        ``FFIMiner``, ``FCPGrowth``
names               yes            ``FuzzyTemporalDatabase``                                ``FPFPMiner``, ``FPPFPMiner``
places              no             ``FuzzyGeoReferentialTransactionalDatabase``             ``FFSPMiner``
places              yes            ``FuzzyGeoReferentialTemporalDatabase``                  ``FGPFPMiner``
==================  =============  =======================================================  =====================================

With the same ``seed``, all four make the same transactions with the same degrees, so that you can see what the times or
the places change:

.. code-block:: python

   >>> from PAMI.extras.syntheticDataGenerator.fuzzyGeoReferentialTemporalDatabase import FuzzyGeoReferentialTemporalDatabase
   >>> generator = FuzzyGeoReferentialTemporalDatabase(databaseSize=6, numItems=4, maxItemsPerTransaction=3,
   ...                                                 x1=0, y1=0, x2=5, y2=5, seed=105)
   >>> database = generator.create()
   >>> generator.save("fuzzyPlacesInTime.txt")
   >>> print(open("fuzzyPlacesInTime.txt").read().splitlines()[0].replace("\t", " "))
   1 (2, 1) (3, 3) (3, 0):0.975 0.003 0.32

The line says: at time 1, the place (2, 1) had the degree 0.975, the place (3, 3) the degree 0.003, and so on. The miners of
places also need to know which places are close to each other. The generator writes this second file, too:

.. code-block:: python

   >>> generator.saveNeighbours("neighbours.txt", maxDist=3)
   >>> print(open("neighbours.txt").read().splitlines()[0].replace("\t", " "))
   (3, 0) (2, 1) (3, 3)

Both files together are the input of a miner:

.. code-block:: python

   >>> from PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner import FGPFPMiner
   >>> miner = FGPFPMiner("fuzzyPlacesInTime.txt", "neighbours.txt", minSup=0.1, maxPer=3)
   >>> miner.mine()
   >>> [pattern.split("\t") for pattern in miner.getPatterns() if "\t" in pattern]          # pairs of places
   [['(3, 3)', '(2, 1)'], ['(3, 0)', '(2, 1)']]

``FPPFPMiner`` allows only one transaction at a time: give ``occurrenceProbabilityOfSameTimestamp=0`` for it.

Data with time
--------------

.. figure:: ../images/learn/timestamps.gif
   :width: 100%
   :alt: Animation: nine rows get their times; some share a time, and some times are skipped

Is synthetic data like real data?
---------------------------------

Not in one important point. In real data a few items are very frequent and some items belong together. In random data,
no item does, so the patterns found in it have no meaning.

.. figure:: ../images/learn/randomReal.jpg
   :width: 100%
   :alt: The support of the items in Retail falls steeply; in random data of the same size it is flat

   The real data has 211 patterns at minSup = 1%, and the random data of the same size has none.

.. tip::

   Use synthetic data to measure speed and memory, and real data to show that patterns are useful.
   ``PAMI.datasets`` downloads real databases by name; see :doc:`../api/datasets`.

All generators are listed in :doc:`../api/extras`. Next: :doc:`statistics`
