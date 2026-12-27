Quick start
===========

This page mines the frequent patterns of a small database in five steps and then shows how the same code runs on a
benchmark database and with another algorithm. Every example that starts with ``>>>`` is executed by
``tools/docstrings/run_doctests.py``, which the continuous integration runs, so that the outputs shown are the outputs
that PAMI produces; the example of a benchmark database is not executed, since it downloads the database.

.. figure:: ../../images/pamiQuickStart.gif
   :width: 100%
   :alt: Animation: a program of a few lines is typed, and its patterns appear

   A first program in PAMI and its output.

1. Prepare a database
---------------------

A transactional database is a list of transactions, each a set of items. It can be a file, a URL or a
:class:`pandas.DataFrame` with a ``Transactions`` column:

>>> import pandas as pd
>>> db = pd.DataFrame({"Transactions": [
...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})

.. figure:: ../images/transactionalDatabaseExample.png
   :width: 100%
   :alt: The five transactions and their itemset lattice; five patterns are frequent at minSup = 3

   The database of this page and its itemset lattice. A pattern is frequent if at least minSup = 3 transactions
   contain it.

2. Construct a miner
--------------------

Import an algorithm and give it the database and the minimum support (minSup), here three transactions:

>>> from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
>>> miner = FPGrowth(db, minSup=3)

A ``float`` in (0, 1] is read as a proportion of the transactions, so that ``minSup=0.6``, that is,
:math:`0.6 \times 5 = 3` transactions, is equivalent here.

3. Mine
-------

>>> miner.mine()
Frequent patterns were generated successfully using frequentPatternGrowth algorithm

4. Read the patterns
--------------------

>>> df = miner.getPatternsAsDataFrame()
>>> print(df.sort_values(["Support", "Patterns"], ascending=[False, True]).to_string(index=False))
     Patterns  Support
        bread        5
  bread\tmilk        4
         milk        4
bread\tbutter        3
       butter        3

The items of a pattern are joined by ``sep``, a tab by default. :meth:`~PAMI.frequentPattern.basic.FPGrowth.FPGrowth.getPatterns`
returns the same patterns as a dictionary, and
:meth:`~PAMI.frequentPattern.basic.FPGrowth.FPGrowth.save` writes them to a file:

>>> len(miner.getPatterns())
5
>>> miner.save("patterns.csv")  # doctest: +SKIP

5. Measure the cost
-------------------

>>> runtime = miner.getRuntime()      # seconds
>>> memory = miner.getMemoryUSS()     # bytes

Changing the algorithm
----------------------

All miners share one interface, so ECLAT replaces FP-growth by changing the import, and it finds the same patterns:

>>> from PAMI.frequentPattern.basic.ECLAT import ECLAT
>>> eclat = ECLAT(db, minSup=3)
>>> eclat.mine()
Frequent patterns were generated successfully using ECLAT algorithm
>>> {frozenset(p) for p in eclat.getPatterns()} == {frozenset(p) for p in miner.getPatterns()}
True

Mining a benchmark database
---------------------------

``PAMI.datasets`` (:doc:`../api/datasets`) downloads benchmark databases once and returns the path of the local copy:

.. code-block:: python

   from PAMI import datasets
   from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

   print(datasets.available("transactional"))       # 25 names: ['Accidents', 'Air pollution Japan', 'BMS-POS', ...]
   path = datasets.load("Mushroom")
   miner = FPGrowth(path, minSup=0.3)
   miner.mine()
   miner.printResults()

Next steps
----------

* :doc:`../user_guide/miners` explains the interface and the limits ``timeout`` and ``memoryLimitMB``.
* :doc:`../user_guide/databases` gives the formats of temporal, utility, fuzzy, uncertain, georeferenced and
  sequence databases.
* The :doc:`../api/index` lists every algorithm with its definition, references and an example.
