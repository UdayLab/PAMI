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

* A database is a text file that holds one record, such as a transaction, per line, and whose format is detected
  from the extension of the file name (csv, tsv, txt, parquet, feather, json, jsonl or xlsx), so that a file with any
  other extension is read as text; the input can also be the URL of a file.
* The values of a line are separated by the separator, a tab by default, which is recommended because spatial items
  such as ``Point(0 1)`` contain spaces and commas.
* Items are strings or integers. The transaction identifier (tid) of a transaction is its position in the database,
  that is, its line number, and it is therefore not stored in the file.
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

A temporal database is a list of transactions ordered by their timestamps, in which the first value of a line is the
timestamp. The gaps between consecutive timestamps may be uniform, as in a *regular* temporal database, or not, as in
an *irregular* one, and several transactions may share a timestamp. Since a duration threshold such as maxPer is
measured in the unit of the timestamps, the timestamps should be relative integers that start from 1 and increase,
rather than absolute dates.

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

In an uncertain database each occurrence of an item has an existential probability in [0, 1], and an item of
probability 0 does not occur, so that the miners drop it. A line lists the items and their probabilities, and an
uncertain temporal database begins each line with a timestamp. CUFPTree and TUFP also read a line in which every
item carries its probability in parentheses, as in ``bread(0.9)<sep>jam(0.7)``.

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

A sequence is an ordered list of itemsets, and a sequence database holds one sequence per line, in which the items
of an itemset are separated by the separator and two consecutive itemsets by the token ``-1``, the default value of
the parameter ``sepSeq`` of PrefixSpan, GSP, SPADE and SPAM; an end marker ``-2`` at the end of a line, as written by
the Sequential Pattern Mining Framework (SPMF), is ignored. PrefixSpan also reads the files of earlier versions, whose
itemsets are separated by ``:``, but only when ``-1`` occurs in no line of the file, whereas GSP, SPADE and SPAM read
such a ``:`` as an item. The page of each sequential miner gives its format.

.. code-block:: text

   a	b	c	d	-1	a	d	e	-1	a	e	f
   a	b	c	-1	b	d	e	-1	c	d	e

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

A parquet, feather, json or jsonl file holds a database in named columns, which PAMI turns back into the lines of the
text format before a miner reads them. The column ``TS`` (or ``Timestamp`` or ``Timestamps``, in any case) becomes
the timestamp, which is put in front of the items wherever its column stands, whereas ``Transactions`` (or
``Patterns``, in any case) and every other column become the sections of the line in the order of the columns. In a
file, therefore, ``Transactions`` must precede the other columns, and the order of these columns matters, whereas
their names do not. A file with the columns ``UtilitySum``, ``Transactions`` and ``Utilities``, for example, gives the
line ``5:a<tab>b:2<tab>3``, in which the utility sum 5 stands where a miner reads the items. A file of several columns
without the column ``Transactions`` (or ``Patterns``) is read as one item in every cell, so that a list in a cell
would become a single item such as ``['a' 'b']``. Such a file therefore raises :class:`ValueError`, which names the
missing column, when a cell holds a list. The converters of PAMI write the names of the second column of the table
below. A :class:`pandas.DataFrame` given to a miner, in contrast, is read by the miner itself, and since the miners of
the uncertain and fuzzy databases look up their columns by names that differ from those of a file, the third column
lists the names that the miners read. In both, ``Transactions`` is a list of items (or a string of items separated by
``sep``), ``TS`` an integer timestamp, ``UtilitySum`` a number, and the other columns lists of numbers.

==================  =================================================  =================================================
Database            Columns of a file                                  Columns of a DataFrame given to a miner
==================  =================================================  =================================================
transactional       ``Transactions``                                   ``Transactions``
temporal            ``TS``, ``Transactions``                           ``TS``, ``Transactions``
utility             ``Transactions``, ``UtilitySum``, ``Utilities``    ``Transactions``, ``UtilitySum``, ``Utilities``
utility temporal    ``TS``, ``Transactions``, ``UtilitySum``,          no miner of PAMI reads this kind of database
                    ``Utilities``
uncertain           ``Transactions``, ``Probabilities``                ``Transactions``, ``uncertain``
uncertain temporal  ``TS``, ``Transactions``, ``Probabilities``        ``TS``, ``Transactions``, ``uncertain``
fuzzy               ``Transactions``, ``FuzzyValues``                  ``Transactions``, ``fuzzyValues``
fuzzy temporal      ``TS``, ``Transactions``, ``FuzzyValues``          ``TS``, ``Transactions``, ``fuzzyValues``
==================  =================================================  =================================================

In every DataFrame, items of another type, such as int, are read as str, as in a file, so that the items of a database
match those of its neighbours, weights or minimum supports, and the DataFrame itself is not changed. An item that occurs
more than once in a transaction is counted once; in a utility database, its utilities are added, and in an uncertain
database its probabilities.

The miners differ from the table in the following cases, each of which was measured with this release:

* **Transactional.** The miners that read a DataFrame with the shared reader of PAMI, such as FPGrowth, ECLAT, CHARM,
  MaxMiner, CoMine, CMine, RSFPGrowth, CFPGrowth and WFIM, also read a DataFrame with a single column of any name,
  whose cells are lists of items or strings of items separated by ``sep``, and a DataFrame of several columns without
  ``Transactions``, which they read as one item in every cell of a row. Since a list, a tuple or an array in a cell of
  such a DataFrame would be read as a single item, these miners raise :class:`ValueError`, naming the missing column
  ``Transactions``, when a cell holds one. The georeferenced FSPGrowth, SpatialECLAT and their variants (GFPBitDFS,
  GeoBitGrowth, ...) accept only a column named exactly ``Transactions`` or ``Patterns``, and they reject both a
  single column of another name and a DataFrame that holds one item in every cell. MSECLAT, VBFTMine, the Spark miner
  parallelApriori and the GPU miners cuApriori, cuAprioriBit, cuEclat, cuEclatBit, cudaAprioriGCT, cudaAprioriTID and
  cudaEclatGCT need the column ``Transactions``.
* **Temporal.** The timestamp column may also be named ``Timestamp`` or ``Timestamps``, in any case, except in
  FPFPMiner, FGPFPMiner and the GPU miners cuGPFMiner, cuGPPMiner (of partial periodic patterns), cuFPFPMiner and
  cuFGPFPMiner, which need the name ``TS``. These six miners, GPFPMiner and STEclat need the timestamp column and
  ``Transactions``. The other miners of temporal databases, such as PFPGrowth, in contrast read a DataFrame as the
  lines of a file and therefore accept two further layouts: a DataFrame of a single column, whatever its name, whose
  cells are whole lines such as ``"1\ta\tb"`` or lists such as ``[1, "a", "b"]``, and a DataFrame without the column
  ``Transactions`` that holds one item in every cell of a row, the first cell being the timestamp, provided that no
  cell holds a list. Since the first value of every line is then read as its timestamp, these miners raise
  :class:`ValueError` when that value is a string that does not begin with a digit, as in a single column
  ``Transactions`` of lines without timestamps, and the message asks for a timestamp at the start of every line or for
  a column ``TS``. A DataFrame of several columns that has the column ``Transactions`` but no timestamp column fits
  neither layout, and these miners reject it as well.
* **Utility.** EFIM, HMiner, UPGrowth, HUFIM, SHUFIM, RHUIM, HUPMS and SHUGrowth need the three names exactly, in any
  order of the columns, and they reject any other layout. efimParallel (the class of the modules efimParallel and
  efimparallel of high utility patterns and of the module parallelRHUIM of relative high utility patterns), GPUEFIM,
  cuREFIM, HDSHUIM, SHUIM and TKSHUIM also look up these names, ``Transactions`` in any case, but they read a
  DataFrame of a single column as whole lines and a column found by its name as that column wherever it stands. The
  lines of SHUIM, HDSHUIM and TKSHUIM may have a fourth section, which holds the probable maximum utilities (PMUs) of
  the items and whose column is named ``PMUs``. A column that is not found is read by its position in the order
  ``Transactions``, ``UtilitySum``, ``Utilities``, ``PMUs``, provided that the DataFrame has as many columns as the
  miner reads, namely three, four for SHUIM, and three or four for HDSHUIM and TKSHUIM, and that the column at that
  position matches none of these names; otherwise the miner raises :class:`ValueError`. SHUIM thus needs a fourth
  column ``PMUs``, which TKSHUIM reads if it is present and HDSHUIM ignores.
* **Uncertain.** Without a column ``uncertain``, PUFGrowth, CUFPTree, TUFP, TubeP, TubeS, UFGrowth, UVEclat, the
  georeferenced GFPGrowth and WUFIM read every item of ``Transactions`` as ``item(probability)``. UPFPGrowth and
  UPFPGrowthPlus need the column ``uncertain`` but not the timestamp column, which they look up under the names of
  temporal databases and without which the timestamps are 1, 2, and so on.
* **Fuzzy.** FPPFPMiner and FPPFPTwoPhase look up the columns ``TS`` (or ``Timestamp`` or ``Timestamps``, in any
  case), ``Transactions`` and ``fuzzyValues``, and read a DataFrame of a single column as whole lines. A column that
  is not found is read by its position under the rule of the utility miners, so that a DataFrame of three columns
  whose third column has another name, such as ``degrees``, is read with that column as the fuzzy values, whatever
  the order of ``TS`` and ``Transactions`` in the first two columns.

A DataFrame that lacks a column that its miner reads makes ``mine()`` raise :class:`ValueError`, whose message names
the missing columns, the columns of the DataFrame and the columns that the kind of database needs, as in the second
example below. The same holds for a DataFrame given as the neighbourhood file, the weights or the minimum item
supports, whose columns the miners look up by names such as ``items`` and ``Neighbours``, ``items`` and ``weights``
(``weight`` in WFRIMiner), and ``items`` and ``MIS``; the message lists the names that the miner reads. In an Excel
file a temporal database holds the timestamp in the first cell of a row and one item in every other cell.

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
>>> PFPGrowth(db.rename(columns={"Transactions": "Items"}), minSup=3, maxPer=1).mine()
Traceback (most recent call last):
    ...
ValueError: PFPGrowth: the DataFrame has no column 'Transactions'; it has ['TS', 'Items']; a temporal database
needs the columns 'TS' (or 'Timestamp' or 'Timestamps', in any case) and 'Transactions'
