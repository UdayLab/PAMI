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
   :alt: Eight kinds of synthetic data and the class that generates each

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
