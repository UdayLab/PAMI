"""parallelECLAT: frequent pattern mining in transactional databases on Apache Spark.

The algorithm is implemented by the class :class:`parallelECLAT`.
"""

__copyright__ = """
Copyright (C)  2021 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU Affero General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU Affero General Public License for more details.

     You should have received a copy of the GNU Affero General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import sys as _sys

from PAMI.frequentPattern.pyspark import abstract as _ab
from PAMI.frequentPattern.pyspark import _distributed as _engine


class parallelECLAT(_engine._DistributedFrequentPatternMiner, _ab._frequentPatterns):
    r"""Frequent pattern mining with distributed ECLAT on Apache Spark (parallelECLAT).

    parallelECLAT discovers the complete set of frequent patterns in a transactional database on an Apache Spark
    cluster. The items are planned into independent work units, every unit receives the conditional
    database of its items, and the units are mined in parallel with ECLAT [1]_. The planning is shared
    with the other distributed miners of PAMI; only the mining of a work unit differs.

    Parameters
    ----------
    iFile : str, os.PathLike, pandas.DataFrame, pyspark.sql.DataFrame or pyspark.RDD
        Input transactional database. The format of a file is detected from its extension: text (.csv, .tsv, .txt,
        .dat, also compressed, or a directory; one transaction per line, items separated by ``sep``), .parquet,
        .orc, .json, .jsonl, .avro, .arrow / .feather, .xlsx and .rdd / .pickle. Local files, URLs and files of HDFS
        and object stores (s3a://, abfss://, gs://, ...) are read. A pandas data frame (in the layouts of the other
        PAMI miners, e.g. a column ``Transactions`` of lists), a Spark data frame or an RDD of transactions is
        accepted as it is.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float is a proportion of the number of
        transactions (multiplied by the number of transactions and not rounded). A str is read as a float if it
        contains a decimal point and as an int otherwise.
    numWorkers : int, default=1
        Number of workers (cores): the default of ``numGroups`` and ``numPartitions``, and the number of local cores
        when no Spark master is configured.
    sep : str, default='\t'
        Separator of the items in a line of a text file.
    distribution : {'lpt', 'contiguous', 'graph', 'modulo'}, default='lpt'
        Rule that assigns the items to groups: longest-processing-time-first (LPT) packing into groups of equal
        estimated cost, cost-balanced rank ranges (fewer replicated records), co-occurrence-aware partitioning, or
        rank modulo the number of groups.
    numGroups : int or None, default=None
        Number of item groups; None means ``numWorkers``. A larger value gives smaller work units.
    heavyFactor : float or None, default=1.0
        An item is split into sub-units when its estimated cost exceeds ``heavyFactor`` times the average cost of a
        group; None or 0 turns splitting off.
    maxSubSplits : int or None, default=None
        Largest number of sub-units of a split item; None means 4 * ``numWorkers``.
    costSampleFraction : float, default=1.0
        Share of the transactions from which the costs of the items are estimated.
    scheduling : {'lpt', 'hash'}, default='lpt'
        Placement of the work units on the Spark partitions: LPT by a custom partitioner, or Spark's hash placement.
    numPartitions : int or None, default=None
        Number of Spark partitions of the mining stage; None means ``numWorkers``.
    seed : int, default=42
        Seed of the samples (cost model, pilot mining, graph distribution).
    aggregatePrefixes : bool, default=False
        If True, equal prefixes of a partition are merged into one weighted record before the shuffle.
    costFeedback : dict, str or None, default=None
        Measured seconds of the items of an earlier run: the dict returned by ``getItemTimes()``, or the name of the
        JSON file written by ``saveItemTimes()``; they correct the cost model.
    pilotFraction : float, default=0.0
        Share of the transactions that is mined first to measure the items; 0 means no pilot run.
    pilotBudget : float, default=1.0
        Seconds that a work unit of the pilot run may use.
    graphSample : int, default=20000
        Number of transactions sampled for ``distribution='graph'``.
    graphBalance : float, default=0.05
        Share by which a group of ``distribution='graph'`` may exceed the average cost.
    outputDir : str or None, default=None
        Directory in which the executors write the patterns while they mine; the patterns are then not collected on
        the driver unless :meth:`getPatterns` is called. The output of an earlier run in this
        directory is deleted; a directory that holds other files is refused with a ``ValueError``.
    unitVolumeBudget : int or None, default=None
        Largest input (prefix items plus counts) of a work unit; larger units are refined before mining (memory-
        aware planning).
    maxUnitNodes : int or None, default=None
        Largest number of entries that a work unit may hold while it mines; a unit that needs more (or that raises
        MemoryError) is stopped, keeps the patterns it completed, and its remaining work is planned again.
    maxRetries : int, default=3
        Largest number of re-planning rounds.
    maxRefinements : int, default=8
        Largest number of passes of memory-aware planning.
    keepCandidates : bool, default=True
        Keep the candidates tested by :meth:`mine`, so that :meth:`getCandidatePatterns` can return them; their
        number, :meth:`getNumberOfCandidates`, is counted in either case. The candidates travel from the executors
        to the driver (also with ``outputDir``), so turn it off for large runs.
    stopContext : bool or None, default=None
        Whether :meth:`mine` stops the SparkContext at its end; None stops a context that :meth:`mine` started
        itself and keeps a context of the user.
    sparkConf : dict or None, default=None
        Spark settings for the SparkContext that :meth:`mine` starts; a key that starts with ``fs.`` is a Hadoop
        setting and is also applied to a running context.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default. It can also be passed to
        :meth:`mine` as ``mine(timeout=...)``.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the driver process during :meth:`mine`, in mebibytes; None disables the limit.
        It can also be passed to :meth:`mine` as ``mine(memoryLimitMB=...)``.

    Attributes
    ----------
    timeout : float or None
        Time limit of one call of :meth:`mine`, in seconds; None means no limit.
    memoryLimitMB : float or None
        Limit of the resident memory of the driver process during :meth:`mine`, in mebibytes; None means no limit.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("parallelECLAT", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``numWorkers``: an int of at least 1 (workers).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``numGroups``: None or an int of at least 1 (item groups; None means numWorkers).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).
       - ``distribution``, ``heavyFactor``, ``maxSubSplits``, ``costSampleFraction``, ``scheduling``,
         ``numPartitions``, ``seed``, ``aggregatePrefixes``, ``costFeedback``, ``pilotFraction``, ``pilotBudget``,
         ``graphSample``, ``graphBalance``, ``outputDir``, ``unitVolumeBudget``, ``maxUnitNodes``, ``maxRetries``,
         ``maxRefinements``, ``stopContext``, ``sparkConf``: see Parameters; these values are not checked.

    See Also
    --------
    parallelFPGrowth : The same distribution with FP-trees.
    ADFPGrowth : Adaptive distributed FP-growth.
    parallelApriori : Level-wise MapReduce Apriori.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    The rank of a frequent item is its position in the list of the frequent items sorted by decreasing support
    (ties in order of name), so that rank 0 is the most frequent item; a ranked transaction lists its frequent items
    in increasing rank. The prefix of an item :math:`x` in a ranked transaction is the part of the transaction that
    ends at :math:`x`. A work unit is an independent task of the mining stage that owns a set of items and finds
    every frequent pattern whose least frequent item it owns. The tid-set of an item :math:`y` in a conditional
    database, :math:`t(y)`, is the set of the local numbers of the records of that database that contain
    :math:`y`, so that the support of a pattern extended by :math:`y` is the (weighted) size of the intersection of
    tid-sets. A candidate is a pattern whose support the algorithm computes and compares with minSup.

    :meth:`getLoadStatistics` returns the replication factor, the partition imbalance and one row per work unit,
    and :meth:`getItemTimes` the measured seconds of every item, which can be passed to ``costFeedback`` in a later
    run.

    The class requires ``pyspark`` (and Java). When no SparkContext is running, :meth:`mine` starts one
    in local mode, unless a master is configured (for example by ``spark-submit``). The Python of the Spark
    workers (``PYSPARK_PYTHON``) must have the same version of PAMI installed as the driver; otherwise the
    workers fail to unpickle the tasks.

    The keys of :meth:`getPatterns` are tuples of the items, ordered from the least to the most frequent
    item, and the values are int supports.

    The program was written by Yudai Masu under the supervision of Professor Rage Uday Kiran.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    :meth:`getMemoryUSS` and :meth:`getMemoryRSS` measure the driver process only, not the executors.

    How it works
    ------------
    parallelECLAT partitions the search space by the least frequent item of every pattern, so that each work unit
    receives a conditional database in which it finds its patterns without communicating with the other units.
    The planning follows DPF-growth and is shared with :class:`parallelFPGrowth`; only the local mining differs.
    The algorithm has the following steps.

    1. *Support of the items.* Every Spark partition counts the support of its items, and ``reduceByKey`` adds the
       counts, so that at most one (item, count) pair per item and partition is shuffled. Since every superset of
       an infrequent item is infrequent, the infrequent items are removed; the frequent items are ranked and the
       ranks are broadcast to the executors.
    2. *Cost model.* The estimated cost of the item of rank :math:`r` is
       :math:`1 + \sum_{T \ni r} (pos_T(r) + 1)`, where :math:`pos_T(r)` is the position of :math:`r` in the ranked
       transaction :math:`T`, i.e. one plus the size of its conditional database. The cost may be computed on a
       sample (``costSampleFraction``) and corrected by measured times (``costFeedback``, ``pilotFraction``).
    3. *Plan.* With the target :math:`\tau` equal to the total cost divided by ``numGroups``, an item whose cost
       exceeds ``heavyFactor`` :math:`\cdot\,\tau` is split into :math:`S = \min(maxSubSplits, \lceil cost /
       \tau \rceil, r)` sub-units, sub-unit :math:`s` owning the patterns of the item whose next least frequent
       item :math:`y` satisfies :math:`y \bmod S = s`. The other items are assigned to groups by ``distribution``,
       the units are placed on ``numPartitions`` partitions by LPT (``scheduling``), and units whose input exceeds
       ``unitVolumeBudget`` are refined before mining.
    4. *Work-unit records.* Every ranked transaction, read from its least frequent item, sends to each group at most
       one record, the prefix of its last item of that group, and to each sub-unit of a split item the prefix of
       the last item that the sub-unit owns; ``groupByKey`` delivers the records to the units, optionally merged
       into weighted records beforehand (``aggregatePrefixes``).
    5. *Local mining.* A unit stores every distinct prefix once, with the number of transactions that sent it, and
       processes its own items in increasing order of support. The support of an item :math:`x` is the total count
       of the prefixes that contain it; the parts of these prefixes before :math:`x` form the conditional database
       of :math:`x`, which is stored vertically as tid-sets over the local numbers of the prefixes, as bit sets or
       as sets, whichever is expected to be faster. Every item of this database is a candidate; the frequent ones
       form an equivalence class that ECLAT mines depth-first, extending each member :math:`X` with every later
       member :math:`Y` by :math:`t(X \cup Y) = t(X) \cap t(Y)`.
    6. *Re-planning.* A unit that holds more than ``maxUnitNodes`` entries, or raises MemoryError, keeps the
       patterns of its completed items, and its remaining work is planned again with finer units in at most
       ``maxRetries`` rounds.
    7. *Termination.* The search ends when no equivalence class has a frequent member left. The patterns are
       collected on the driver (or written by the executors to ``outputDir``), decoded into item names, and
       returned by :meth:`getPatterns`; the 1-patterns of split items are taken from the first step.

    *Pruning and correctness.* Since :math:`t(X \cup Y) \subseteq t(X)`, the support does not increase when a
    pattern is extended; a member whose support is below minSup is therefore discarded together with all its
    supersets, and no frequent pattern is lost. The record that a transaction sends to the unit owning the least
    frequent item :math:`x` of a pattern :math:`Z` contains every item of :math:`Z`, since all other items of
    :math:`Z` have a lower rank than :math:`x`; the local support of :math:`Z` therefore equals its support in the
    database, and :math:`Z` is found by exactly one unit, which implies that no merge step is needed.

    *Candidates.* Every item of the database is a candidate of the item scan; every item :math:`y` of the
    conditional database of an item :math:`x` gives the candidate :math:`\{x, y\}`, and every join of two members
    of an equivalence class is a candidate. In a sub-unit of a split item :math:`x`, the pair :math:`\{x, y\}` of
    every item :math:`y` that it owns is a candidate, and the items of the conditional database of
    :math:`\{x, y\}` are candidates. Every unit returns the number of candidates of its completed items with its
    statistics, so that :meth:`getNumberOfCandidates` does not depend on ``keepCandidates`` or on Spark's
    scheduling. Since a conditional database holds only the items that occur together with :math:`x`, the count is
    that of :class:`PAMI.frequentPattern.basic.ECLAT.ECLAT` minus the pairs of frequent items with support 0, which
    ECLAT counts; splitting an item can change the count, but not the patterns.

    *Running example* (the database of the Examples, minSup = 3, ``numWorkers=1``). The item scan gives bread 5,
    milk 4, butter 3 and jam 1, so jam is removed and bread, milk and butter receive the ranks 0, 1 and 2. Their
    costs are 6, 9 and 9, and the target is 24, so no item is split and the single group receives every ranked
    transaction. The unit stores the prefixes (bread, milk) with count 2, (bread, milk, butter) with count 2 and
    (bread, butter) with count 1. Butter occurs in the last two, so its support is 3, and its conditional database
    holds the tid-sets of bread (both prefixes, weighted support 3) and milk (the first, weighted support 2); the
    unit outputs (butter, bread) with support 3 and prunes (butter, milk). Milk occurs in the first two prefixes
    (support 4) and yields (milk, bread) with support 4, and bread has an empty conditional database. Five frequent
    patterns are found, and :meth:`getNumberOfCandidates` returns 7: the four items and (butter, bread),
    (butter, milk) and (milk, bread). These numbers were obtained by running the item scan, the plan and the work
    unit of this module on the database without Spark.

    References
    ----------
    .. [1] M. J. Zaki, "Scalable algorithms for association mining," *IEEE Transactions on Knowledge and Data
       Engineering*, vol. 12, no. 3, pp. 372-390, 2000. https://doi.org/10.1109/69.846291

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> import os, sys
    >>> os.environ["PYSPARK_PYTHON"] = sys.executable  # doctest: +SKIP
    >>> from PAMI.frequentPattern.pyspark.parallelECLAT import parallelECLAT  # doctest: +SKIP
    >>> miner = parallelECLAT(db, minSup=3, numWorkers=1)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Frequent patterns were generated successfully using parallelECLAT algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):  # doctest: +SKIP
    ...     print(pattern, support)
    ('bread',) 5
    ('butter',) 3
    ('butter', 'bread') 3
    ('milk',) 4
    ('milk', 'bread') 4

    The patterns can also be returned as a data frame with the columns ``Patterns`` and ``Support``:

    >>> miner.getPatternsAsDataFrame().shape  # doctest: +SKIP
    (5, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` on ``numWorkers`` workers and writes the
    patterns to ``outputFile``; the optional ``sep`` is the separator of the items and ``outputFormat`` one
    of csv (default), tsv, txt, json, jsonl, parquet, orc, avro, arrow, feather, rdd, pickle or xlsx. The
    program can also be started with ``spark-submit``.

    .. code-block:: console

       $ python -m PAMI.frequentPattern.pyspark.parallelECLAT inputFile outputFile minSup numWorkers [sep] [outputFormat]
    """

    _algorithm = "parallelECLAT"
    _miner = 'eclat'

    def __init__(self, iFile, minSup, numWorkers=1, sep='\t', distribution='lpt', numGroups=None, heavyFactor=1.0,
                 maxSubSplits=None, costSampleFraction=1.0, scheduling='lpt', numPartitions=None, seed=42,
                 aggregatePrefixes=False, costFeedback=None, pilotFraction=0.0, pilotBudget=1.0, graphSample=20000,
                 graphBalance=0.05, outputDir=None, unitVolumeBudget=None, maxUnitNodes=None, maxRetries=3,
                 maxRefinements=8, keepCandidates=True, stopContext=None, sparkConf=None, **kwargs):
        _engine._DistributedFrequentPatternMiner.__init__(
            self, iFile, minSup, numWorkers, sep, distribution=distribution, numGroups=numGroups,
            heavyFactor=heavyFactor, maxSubSplits=maxSubSplits, costSampleFraction=costSampleFraction,
            scheduling=scheduling, numPartitions=numPartitions, seed=seed, aggregatePrefixes=aggregatePrefixes,
            costFeedback=costFeedback, pilotFraction=pilotFraction, pilotBudget=pilotBudget, graphSample=graphSample,
            graphBalance=graphBalance, outputDir=outputDir, unitVolumeBudget=unitVolumeBudget,
            maxUnitNodes=maxUnitNodes, maxRetries=maxRetries, maxRefinements=maxRefinements,
            keepCandidates=keepCandidates, stopContext=stopContext, sparkConf=sparkConf, **kwargs)


if __name__ == "__main__":
    _engine._main(parallelECLAT, _sys.argv)
