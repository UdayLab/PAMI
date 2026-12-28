Know your data
==============

Look at the data before you mine it. A few numbers tell whether mining will be fast or slow, and which thresholds make
sense.

The most important numbers
--------------------------

.. figure:: ../images/learn/statistics.gif
   :width: 100%
   :alt: Animation: five receipts as a table; its rows, columns, row lengths, density and supports are counted

.. code-block:: python

   >>> import pandas as pd
   >>> from PAMI.extras.dbStats.TransactionalDatabase import TransactionalDatabase
   >>> receipts = pd.DataFrame({"tid": [1, 2, 3, 4, 5], "Transactions": [
   ...     ["bread", "milk", "butter"], ["bread", "milk"], ["bread", "butter", "jam"], ["milk", "cereal"],
   ...     ["bread", "milk", "butter", "jam"]]})
   >>> stats = TransactionalDatabase(receipts)          # or the name of a file
   >>> stats.run()
   >>> stats.getDatabaseSize(), stats.getTotalNumberOfItems(), stats.getAverageTransactionLength()
   (5, 5, 2.8)
   >>> round(stats.getDensity(), 2)
   0.56
   >>> stats.getSortedListOfItemFrequencies()
   {'bread': 4, 'milk': 4, 'butter': 3, 'jam': 2, 'cereal': 1}

``stats.printStats()`` prints all numbers, and ``stats.plotGraphs()`` draws them.

What do they tell me?
---------------------

.. list-table::
   :header-rows: 1
   :widths: 25 33 42

   * - You see
     - It means
     - What to do
   * - A low density (sparse)
     - each transaction has few of the many items
     - start with a low ``minSup``, such as 1%
   * - A high density
     - most transactions look alike
     - start with a high ``minSup``, such as 50%, and look at closed or maximal patterns
   * - Very long transactions
     - a huge number of combinations
     - raise ``minSup``, or remove items that are always present
   * - One item in all rows
     - it is in every closed and maximal pattern
     - remove it if it tells nothing new

From the item frequencies to minSup
-----------------------------------

A pattern is never more frequent than its rarest item. The curve of the item frequencies therefore shows which items
can still take part at a given ``minSup``.

.. figure:: ../images/learn/longtail.gif
   :width: 100%
   :alt: Animation: the item frequencies of the database Retail, and the items and patterns left at three values of minSup

Start high and go down until the list is long enough to be interesting and short enough to be read.

Data with time
--------------

For a temporal database, the statistics also contain the gaps between the transactions and the periodicity of the
items, which help to choose ``maxPer``:

.. code-block:: python

   >>> from PAMI.extras.dbStats.TemporalDatabase import TemporalDatabase
   >>> _ = open("temporal.txt", "w").write("1\ta\tb\n2\tb\tc\td\n4\ta\tc\n5\ta\tb\tc\n7\tb\n")
   >>> stats = TemporalDatabase("temporal.txt")
   >>> stats.run()
   >>> stats.getMinimumInterArrivalPeriod(), stats.getMaximumInterArrivalPeriod()
   (1, 2)
   >>> stats.periods
   {'a': 3, 'b': 3, 'c': 2, 'd': 5}

With ``maxPer=3``, the items a, b and c can take part in a periodic pattern, and d cannot.

Other kinds of data
-------------------

========================  ===============================================================================
Data                      Class in ``PAMI.extras.dbStats``
========================  ===============================================================================
Transactions              ``TransactionalDatabase``
Time                      ``TemporalDatabase``
Values                    ``UtilityDatabase``
Degrees                   ``FuzzyDatabase``
Probabilities             ``UncertainTransactionalDatabase``, ``UncertainTemporalDatabase``
Places                    ``GeoreferencedTransactionalDatabase``, ``GeoreferencedTemporalDatabase``
Sequences                 ``SequentialDatabase``
========================  ===============================================================================

.. tip::

   ``python -m PAMI.agent`` computes these numbers for you and proposes the thresholds; see :doc:`../user_guide/agent`.

Next: :doc:`glossary`
