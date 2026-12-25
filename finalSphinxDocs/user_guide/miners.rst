.. _miners:

The miner interface
===================

Every algorithm of PAMI is a class with the same interface, much as every estimator of scikit-learn has ``fit`` and
``predict``: the constructor takes the database and the user-specified thresholds, :meth:`mine` discovers the
complete set of patterns, and the patterns and the cost of mining are then read from the miner. Since the interface is
shared, replacing one algorithm by another, for example FP-growth by ECLAT, changes only the import.

.. figure:: ../images/pamiWorkflow.png
   :width: 100%
   :alt: A database and the thresholds go into a miner; mine() produces patterns, a data frame, a file and statistics

   The life cycle of a miner.

Constructing a miner
--------------------

The first argument, ``iFile``, is the database: a file name, a URL, or a :class:`pandas.DataFrame` (see
:doc:`databases`). The thresholds follow, with the names used in the literature: ``minSup`` (minimum support),
``maxPer`` (maximum periodicity), ``minUtil`` (minimum utility), and so on. A support-like threshold given as an
``int`` is a count; given as a ``float`` in (0, 1) it is a proportion of the size of the database. ``sep`` is the
separator of the items in a text file.

Two keyword arguments, accepted by every miner, bound the cost of one call of :meth:`mine`:

``timeout`` (float or None, default 2700)
    Maximum wall-clock time in seconds. When it is exceeded, :meth:`mine` raises :class:`TimeoutError`. ``None``
    disables the limit; the environment variable ``PAMI_MINING_TIMEOUT`` changes the default (``none`` disables it).
``memoryLimitMB`` (float or None, default None)
    Maximum resident memory of the process, in mebibytes. When it is exceeded, :meth:`mine` raises
    :class:`MemoryError`.

.. code-block:: python

   from PAMI.frequentPattern.basic.ECLAT import ECLAT

   miner = ECLAT("retail.txt", minSup=0.01, sep="\t", timeout=600, memoryLimitMB=4096)

Mining and reading the results
------------------------------

==============================  ===========================================================================
Method                          Returns
==============================  ===========================================================================
``mine()``                      ``None``; discovers the complete set of patterns
``getPatterns()``               ``dict`` mapping each pattern to its measures
``getPatternsAsDataFrame()``    :class:`pandas.DataFrame` with one row per pattern and one column per measure
``save(oFile)``                 writes the patterns to csv, tsv, txt, parquet, feather, json, jsonl or xlsx
``getRuntime()``                runtime of the last call of ``mine()``, in seconds
``getMemoryUSS()``              unique set size (USS) memory of the process, in bytes
``getMemoryRSS()``              resident set size (RSS) memory of the process, in bytes
``getCandidatePatterns()``      candidates tested by the last run (empty for algorithms without candidates)
``printResults()``              prints the number of patterns, the memory and the runtime
==============================  ===========================================================================

The keys and values of ``getPatterns()`` differ between families, because the measures differ: a frequent pattern has
a support, a periodic-frequent pattern a support and a periodicity, a high-utility pattern a utility. The *Returns*
section of ``getPatterns`` on the page of each algorithm states the exact types, and ``getPatternsAsDataFrame()`` is
the representation that is uniform across the library.

.. note::

   ``startMine()`` is a deprecated alias of ``mine()``; use ``mine()`` in new code.

From a terminal
---------------

Most algorithms can also be run as a module, with the input file, the output file and the thresholds as positional
arguments; the *Examples* section of each algorithm shows its command line:

.. code-block:: console

   $ python -m PAMI.frequentPattern.basic.FPGrowth retail.txt patterns.csv 0.01

``python -m PAMI`` runs any miner under a time and memory limit enforced by a separate process:

.. code-block:: console

   $ python -m PAMI --timeout 600 --memory-limit-mb 4096 PAMI.frequentPattern.basic.FPGrowth retail.txt patterns.csv 0.01
