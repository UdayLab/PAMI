.. _databases:

Databases
=========

Every miner of PAMI reads one kind of database. This page defines each kind, gives the format of one line of its
text file, and states the rules that a file must follow. The same database can also be given as a
:class:`pandas.DataFrame` or as a parquet, feather, json, jsonl or Excel file, whose columns are listed in
:ref:`databases-columns`.

.. figure:: ../images/databaseTypes.png
   :width: 100%
   :alt: One line of each kind of database

   One line of each kind of database. The separator of the values is a tab by default and is set with the ``sep``
   parameter of the miner; ``:`` separates the sections of a line.

General rules
-------------

* A database is a text file with one record, such as a transaction, per line. Its format is detected from the
  extension of the file name (csv, tsv, txt, parquet, feather, json, jsonl or xlsx); a file with any other extension
  is read as text. The input can also be the URL of a file.
* The values of a line are separated by the separator, a tab by default. A tab is recommended because spatial items
  such as ``Point(0 1)`` contain spaces and commas.
* Items are strings or integers. Since the identifier of a transaction (TID) is its line number, it is not stored.
* Quantitative databases (utility, fuzzy and uncertain) add sections separated by ``:``; the *i*-th value of a later
  section belongs to the *i*-th item of the first section.

Transactional database
----------------------

A transactional database is a list of transactions, each a set of items.

.. code-block:: text

   item1<sep>item2<sep>...<sep>itemN

.. code-block:: text

   bread	milk
   bread	butter	milk
   bread	butter

Temporal database
-----------------

A temporal database is a list of transactions ordered by their timestamps; the first value of a line is the
timestamp. The gaps between consecutive timestamps may be uniform (a *regular* temporal database) or not (an
*irregular* one), and several transactions may share a timestamp. The timestamps should be relative, i.e., start from
1 and increase, rather than be absolute dates.

.. code-block:: text

   timestamp<sep>item1<sep>item2<sep>...<sep>itemN

.. code-block:: text

   1	bread	milk
   2	bread	butter	milk
   4	bread	butter

.. note::

   Some vertical (ECLAT-like) algorithms assume that every transaction has a distinct timestamp; the page of each
   algorithm states its assumptions.

Utility database
----------------

In a utility database each item of a transaction carries a utility, such as the profit of the quantity sold. The
external utility of an item (its unit price) is constant, whereas its internal utility (the quantity) varies between
transactions; the utility of an item in a transaction is their product. A line lists the items, the sum of their
utilities, and the utility of each item. A utility temporal database begins each line with a timestamp.

.. code-block:: text

   item1<sep>...<sep>itemN:utilitySum:utility1<sep>...<sep>utilityN
   timestamp<sep>item1<sep>...<sep>itemN:utilitySum:utility1<sep>...<sep>utilityN

.. code-block:: text

   bread	jam	butter:45:10	20	15
   bat	ball:110:100	10

Fuzzy database
--------------

A fuzzy database is derived from a quantitative database by fuzzy membership functions: each quantity of an item is
mapped to a membership degree in [0, 1] for each fuzzy region of the item, such as ``low`` or ``high``. A line lists
the fuzzy items and their membership degrees; a fuzzy temporal database begins each line with a timestamp. The
programs of :doc:`../api/extras` transform quantitative databases into fuzzy databases.

.. code-block:: text

   fuzzyItem1<sep>...<sep>fuzzyItemN:degree1<sep>...<sep>degreeN
   timestamp<sep>fuzzyItem1<sep>...<sep>fuzzyItemN:degree1<sep>...<sep>degreeN

.. code-block:: text

   bread.High	jam.Low	butter.High:0.6	0.8	0.8
   bat.Low	ball.High:0.5	0.6

Uncertain database
------------------

In an uncertain database each occurrence of an item has an existential probability in [0, 1]. A line lists the items
and their probabilities; an uncertain temporal database begins each line with a timestamp.

.. code-block:: text

   item1<sep>...<sep>itemN:probability1<sep>...<sep>probabilityN
   timestamp<sep>item1<sep>...<sep>itemN:probability1<sep>...<sep>probabilityN

.. code-block:: text

   bread	jam	butter:0.9	0.7	0.1
   bat	ball:1.0	0.5

Georeferenced database and neighbourhood file
---------------------------------------------

A georeferenced database is a transactional, temporal or utility database whose items are locations, such as the
sensors of a network, written as well-known text (``Point(x y)``). Its format is that of the underlying database. The
georeferenced miners also read a *neighbourhood file*, in which each line lists an item followed by its neighbours,
and they only report patterns whose items are pairwise neighbours. The programs of :doc:`../api/extras` build a
neighbourhood file from the coordinates of the items and a maximum distance.

.. code-block:: text

   1	Point(0 0)	Point(0 1)	Point(1 0)
   2	Point(0 0)	Point(0 2)	Point(5 0)

.. code-block:: text
   :caption: Neighbourhood file

   Point(0 0)	Point(0 1)	Point(1 0)
   Point(0 1)	Point(0 0)	Point(0 2)

Sequence database
-----------------

A sequence is an ordered list of itemsets, and a sequence database holds one sequence per line. The items of an
itemset are separated by the separator. The separator of the itemsets depends on the algorithm: PrefixSpan reads
``:``, whereas SPADE and SPAM read ``-1``. The page of each sequential miner gives its format.

.. code-block:: text

   a	b	c	d : a	d	e : a	e	f
   a	b	c : b	d	e : c	d	e

Multiple time series
--------------------

A binary multiple time series records, for each temporal window, the items and the timestamps at which they occur.
The first value of a line is the window identifier, followed by ``(item,timestamp)`` pairs.

.. code-block:: text

   1	(a,1)	(a,3)	(b,2)	(b,3)	(c,2)	(c,3)
   2	(a,1)	(b,1)	(b,2)	(b,3)	(c,1)

.. _databases-columns:

Data frames and columnar files
------------------------------

A :class:`pandas.DataFrame` and a parquet, feather, json or jsonl file hold the same database in named columns.
``Transactions`` is a list of items (or a string of items separated by ``sep``), ``TS`` an integer timestamp,
``UtilitySum`` a number, and the other columns lists of numbers:

==================  =========================================
Database            Columns
==================  =========================================
transactional       ``Transactions``
temporal            ``TS``, ``Transactions``
utility             ``Transactions``, ``UtilitySum``, ``Utilities``
utility temporal    ``TS``, ``Transactions``, ``UtilitySum``, ``Utilities``
uncertain           ``Transactions``, ``Probabilities``
uncertain temporal  ``TS``, ``Transactions``, ``Probabilities``
fuzzy               ``Transactions``, ``FuzzyValues``
fuzzy temporal      ``TS``, ``Transactions``, ``FuzzyValues``
==================  =========================================

The name of the timestamp column may also be ``Timestamp``. In an Excel file a temporal database holds the timestamp in
the first cell of a row and one item in every other cell.

>>> import pandas as pd
>>> from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth
>>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 5],
...                    "Transactions": [["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
...                                     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
>>> miner = PFPGrowth(db, minSup=3, maxPer=1)
>>> miner.mine()
Periodic Frequent patterns were generated successfully using PFPGrowth algorithm
>>> miner.getPatterns()
{'bread': [5, 1]}
