Preparing data and comparing algorithms
=======================================

The subpackage :doc:`PAMI.extras <../api/extras>` contains the programs that surround the mining itself: they convert a
table into a database, describe a database, generate synthetic databases, find the neighbours of places, and draw the
results of an experiment. This page shows one example of each. The formats of the files are described in
:doc:`databases`, and :doc:`agent` describes ``PAMI.agent``, which performs many of these steps for a request.

.. figure:: ../../tutorial/images/prepare.gif
   :width: 100%
   :alt: Animation: a table is prepared in two steps that the user approves

   PAMI.gui prepares a table without programming; the functions below do it in a program.

From a table to a database
--------------------------

A *dense* (or wide) table has one row per transaction and one column per item, and each cell holds a value, such as
the quantity sold. ``DF2DB`` keeps the items whose value satisfies a condition (``'>'``, ``'>='``, ``'<'``, ``'<='``,
``'=='`` or ``'!='``) with respect to a threshold:

.. code-block:: python

   >>> import pandas as pd
   >>> from PAMI.extras.convert.DF2DB import DF2DB
   >>> table = pd.DataFrame({"bread": [3, 0, 1, 2], "jam": [1, 2, 0, 0], "butter": [2, 0, 4, 1]})
   >>> converter = DF2DB(table)
   >>> converter.convert2TransactionalDatabase("transactions.txt", ">=", 1)
   >>> print(open("transactions.txt").read().replace("\t", " "))
   bread jam butter
   jam
   bread butter
   bread butter
   <BLANKLINE>

``convert2TemporalDatabase`` writes the number of the row, starting with 1, as the timestamp, and
``convert2UtilityDatabase`` writes the values as utilities:

.. code-block:: python

   >>> converter.convert2TemporalDatabase("temporal.txt", ">=", 1)
   >>> print(open("temporal.txt").read().splitlines()[1].replace("\t", " "))
   2 jam
   >>> converter.convert2UtilityDatabase("utility.txt")
   >>> print(open("utility.txt").read().splitlines()[0].replace("\t", " "))
   bread jam butter:6:3 1 2

.. warning::

   Every column of a dense table is read as an item, also a column that holds an identifier or a date. Remove such
   columns first, e.g., with ``table.drop(columns="tid")``.

A *sparse* (or long) table has one row per occurrence of an item, with three columns in this order: the identifier of the
transaction, the item and the value.

.. code-block:: python

   >>> from PAMI.extras.convert.sparseDF2DB import sparseDF2DB
   >>> table = pd.DataFrame({"tid": [1, 1, 2, 3, 3], "item": ["bread", "jam", "jam", "bread", "butter"],
   ...                       "value": [3, 1, 2, 1, 4]})
   >>> sparseDF2DB(table).convert2TransactionalDatabase("sparse.txt", ">=", 1)
   >>> print(open("sparse.txt").read().replace("\t", " "))
   bread jam
   jam
   bread butter
   <BLANKLINE>

Statistics of a database
------------------------

(:doc:`../learn/statistics` explains the numbers with animations.)

The thresholds depend on the size and the density of the database and on the supports of its items. The classes of
``PAMI.extras.dbStats`` report them for transactional, temporal, utility, fuzzy, uncertain, sequential and
geo-referenced databases:

.. code-block:: python

   >>> from PAMI.extras.dbStats.TransactionalDatabase import TransactionalDatabase
   >>> stats = TransactionalDatabase("transactions.txt")
   >>> stats.run()
   >>> stats.getDatabaseSize(), stats.getTotalNumberOfItems(), stats.getAverageTransactionLength()
   (4, 3, 2.0)
   >>> stats.getSortedListOfItemFrequencies()
   {'bread': 3, 'butter': 3, 'jam': 2}

``printStats()`` prints all statistics, and ``plotGraphs()`` draws the distributions of the supports of the items and of
the lengths of the transactions.

Synthetic databases
-------------------

(:doc:`../learn/synthetic` shows all kinds of synthetic data with animations.)

``PAMI.extras.syntheticDataGenerator`` generates databases of a chosen size, for example to study how the runtime of an
algorithm grows. The database below has 1,000 transactions with 10 of 100 items on average:

.. code-block:: python

   >>> from PAMI.extras.syntheticDataGenerator.TransactionalDatabase import TransactionalDatabase as Generator
   >>> generator = Generator(databaseSize=1000, avgItemsPerTransaction=10, numItems=100)
   >>> generator.create()
   >>> generator.save("synthetic.txt")
   >>> len(open("synthetic.txt").readlines())
   1000

The items are drawn at random, so that such a database shows the efficiency of an algorithm but contains no meaningful
patterns. ``PAMI.datasets`` downloads real databases (:doc:`../api/datasets`).

Neighbours of places
--------------------

The geo-referenced algorithms read a neighbourhood file. ``FindNeighboursUsingEuclidean`` writes it from a
geo-referenced temporal database, whose items are points: two points are neighbours if their Euclidean distance is at
most ``maxDist``, in the unit of the coordinates. For longitudes and latitudes, use ``FindNeighboursUsingGeodesic``
(``pip install 'pami[maps]'``), which measures the distance in kilometres.

.. code-block:: python

   >>> from PAMI.extras.neighbours.FindNeighboursUsingEuclidean import FindNeighboursUsingEuclidean
   >>> with open("places.txt", "w") as file:
   ...     _ = file.write("1\tPoint(0 0)\tPoint(0 1)\n2\tPoint(5 5)\tPoint(0 1)\n")
   >>> finder = FindNeighboursUsingEuclidean("places.txt", maxDist=2)
   >>> finder.create()
   Number of points: 3
   Number of neighbors: 2
   >>> finder.save("neighbours.txt")
   >>> print(open("neighbours.txt").read().splitlines()[0].split("\t"))
   ['Point(0 0)', 'Point(0 1)']

It reads databases without memberships. The generators of fuzzy geo-referenced databases write the neighbourhood file
themselves, with ``saveNeighbours``; see :doc:`../learn/synthetic`.

Comparing algorithms
--------------------

To compare algorithms, run each one at several thresholds and collect the results in a data frame:

.. code-block:: python

   >>> from PAMI.frequentPattern.basic.Apriori import Apriori
   >>> from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
   >>> rows = []
   >>> for algorithm in (Apriori, FPGrowth):
   ...     for minSup in (20, 40, 60):
   ...         miner = algorithm("synthetic.txt", minSup)
   ...         miner.mine()
   ...         rows.append({"algorithm": algorithm.__name__, "minSup": minSup, "patterns": len(miner.getPatterns()),
   ...                      "runtime": miner.getRuntime(), "memory": miner.getMemoryRSS()})   # doctest: +ELLIPSIS
   Frequent patterns were generated successfully...
   >>> result = pd.DataFrame(rows)
   >>> bool((result.patterns[:3].values == result.patterns[3:].values).all())   # both find the same patterns
   True

The result is drawn as line graphs, and written as LaTeX code (``pgfplots``) for a paper:

.. code-block:: python

   >>> from PAMI.extras.graph.PlotLineGraphs4DataFrame import PlotLineGraphs4DataFrame
   >>> PlotLineGraphs4DataFrame(result).save(xaxis="minSup", yaxis="runtime", label="algorithm", oFile="runtime.png")
   Graph saved as runtime.png!
   >>> from PAMI.extras.graph.Results2Latex import Results2Latex
   >>> Results2Latex().save(result, "minSup", "runtime", "algorithm", "runtime.tex")
   LaTeX file saved as runtime.tex

``getMemoryRSS()`` measures the memory of the whole Python process, which does not shrink between two runs. Run every
algorithm in a process of its own when the memory matters, and repeat short runs, since their runtimes vary.
