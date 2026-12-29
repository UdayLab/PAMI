"""parallelFPGrowth: frequent pattern mining in transactional databases on Apache Spark.

The algorithm is implemented by the class :class:`parallelFPGrowth`.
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


class parallelFPGrowth(_engine._DistributedFrequentPatternMiner, _ab._frequentPatterns):
    r"""Frequent pattern mining with distributed FP-growth on Apache Spark (parallelFPGrowth).

    parallelFPGrowth discovers the complete set of frequent patterns in a transactional database on an Apache Spark
    cluster. The items are planned into independent work units, every unit receives the conditional
    database of its items, and the units are mined in parallel with FP-growth [1]_. The planning is shared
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
    keepCandidates : bool, default=False
        Keep the candidates tested by :meth:`mine`, so that :meth:`getCandidatePatterns` can return them; their
        number, :meth:`getNumberOfCandidates`, is counted in either case. The candidates travel from the executors
        to the driver, so keeping them costs memory and network traffic in large runs.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("parallelFPGrowth", ...)``,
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
    parallelECLAT : The same distribution with tid-sets.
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
    every frequent pattern whose least frequent item it owns, as in parallel FP-growth (PFP) [1]_. An FP-tree is a
    prefix tree whose root is empty and whose every other node stores an item and a count, and the conditional
    pattern base of a pattern is the multiset of the prefix paths of its nodes.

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
    parallelFPGrowth partitions the search space by the least frequent item of every pattern, so that each work unit
    receives a conditional database in which it finds its patterns by pattern growth without communicating with the
    other units. The planning follows DPF-growth and is shared with :class:`parallelECLAT`; only the local mining
    differs. The algorithm has the following steps.

    1. *Support of the items.* Every Spark partition counts the support of its items, and ``reduceByKey`` adds the
       counts, so that at most one (item, count) pair per item and partition is shuffled. Since every superset of
       an infrequent item is infrequent, the infrequent items are removed; the frequent items are ranked and the
       ranks are broadcast to the executors.
    2. *Cost model.* The estimated cost of the item of rank :math:`r` is
       :math:`1 + \sum_{T \ni r} (pos_T(r) + 1)`, where :math:`pos_T(r)` is the position of :math:`r` in the ranked
       transaction :math:`T`, i.e. one plus the size of its conditional pattern base. The cost may be computed on a
       sample (``costSampleFraction``) and corrected by measured times (``costFeedback``, ``pilotFraction``).
    3. *Plan.* With the target :math:`\tau` equal to the total cost divided by ``numGroups``, an item whose cost
       exceeds ``heavyFactor`` :math:`\cdot\,\tau` is split into :math:`S = \min(maxSubSplits, \lceil cost /
       \tau \rceil, r)` sub-units, sub-unit :math:`s` owning the patterns of the item whose next least frequent
       item :math:`y` satisfies :math:`y \bmod S = s`. The other items are assigned to groups by ``distribution``
       (``'modulo'`` is the rank-modulo grouping of PFP), the units are placed on ``numPartitions`` partitions by
       LPT (``scheduling``), and units whose input exceeds ``unitVolumeBudget`` are refined before mining.
    4. *Work-unit records.* Every ranked transaction, read from its least frequent item, sends to each group at most
       one record, the prefix of its last item of that group, and to each sub-unit of a split item the prefix of
       the last item that the sub-unit owns; ``groupByKey`` delivers the records to the units, optionally merged
       into weighted records beforehand (``aggregatePrefixes``).
    5. *Local FP-tree.* A unit inserts its records into an FP-tree with a header table that lists the nodes of
       every item; the count of a path is added to its last node only, so that a node counts the records that end
       at it.
    6. *Pattern growth.* The items of the tree are processed in increasing order of support. The support of an item
       :math:`x` is the sum of the counts of its nodes; when :math:`x` is owned by the unit and frequent, the prefix
       paths of its nodes form its conditional pattern base, the items whose local support is below minSup are
       removed from it, and the remaining paths form a conditional FP-tree that is mined recursively in the same
       way. After :math:`x` has been processed, the count of each of its nodes is added to its parent and the nodes
       are removed, also for an item that the unit does not own.
    7. *Re-planning.* A unit that holds more than ``maxUnitNodes`` nodes, or raises MemoryError, keeps the patterns
       of its completed items, and its remaining work is planned again with finer units in at most ``maxRetries``
       rounds.
    8. *Termination.* A branch ends when a conditional pattern base has no locally frequent item. The patterns are
       collected on the driver (or written by the executors to ``outputDir``), decoded into item names, and
       returned by :meth:`getPatterns`; the 1-patterns of split items are taken from the first step.

    *Invariant.* When an item :math:`x` is processed, every item of a higher rank has already been removed and its
    counts pushed upwards, so that every node of :math:`x` is a leaf whose count is the number of records that pass
    through it; the sum of these counts is therefore the support of :math:`x` (with the suffix) in the conditional
    database. The record that a transaction sends to the unit owning the least frequent item of a pattern
    :math:`Z` contains every item of :math:`Z`, which implies that the local support of :math:`Z` equals its support
    in the database and that :math:`Z` is found by exactly one unit, so that no merge step is needed.

    *Candidates.* A candidate is a pattern whose support is computed and compared with minSup. Every item of the
    database is a candidate of the item scan, and every item :math:`y` of the conditional pattern base of a pattern
    :math:`P` (step 6) is the candidate :math:`P \cup \{y\}`; in a sub-unit of a split item :math:`x`, the pair
    :math:`\{x, y\}` of every item :math:`y` that the sub-unit owns is a candidate as well. Every unit returns the
    number of candidates of its completed items with its statistics, so that :meth:`getNumberOfCandidates` is the
    same with and without ``keepCandidates`` and does not depend on Spark's scheduling, whereas
    ``keepCandidates=True`` also sends the candidates themselves to the driver. Without split items the count is
    that of :class:`PAMI.frequentPattern.basic.FPGrowth.FPGrowth` except for the conditional trees that are a single
    path: FPGrowth outputs the combinations of such a path without computing supports, whereas this class mines
    the path item by item, so that its count can be larger. A sub-unit of a split item :math:`x` builds the
    conditional pattern base of :math:`\{x, y\}` from prefixes that are not restricted to the items frequent
    together with :math:`x`, so that splitting can increase the count, but not change the patterns.

    *Running example* (the database of the Examples, minSup = 3, ``numWorkers=1``). The item scan gives bread 5,
    milk 4, butter 3 and jam 1, so jam is removed and bread, milk and butter receive the ranks 0, 1 and 2. Their
    costs are 6, 9 and 9, and the target is 24, so no item is split and the single group receives every ranked
    transaction. The tree has the path bread, milk, butter, in which milk and butter end two records each, and the
    branch bread, butter, in which butter ends one record. Butter has support 2 + 1 = 3 and the conditional pattern
    base {(bread, milk):2, (bread):1}, in which milk, with local support 2, is removed, which yields (butter, bread)
    with support 3. Pushing the counts of butter upwards gives milk the count 4, so that (milk) has support 4 and
    the base {(bread):4} yields (milk, bread) with support 4; bread then has the count 5. Five frequent patterns are
    found, and :meth:`getNumberOfCandidates` returns 7: the four items of the item scan, (butter, bread) and
    (butter, milk) of the base of butter, and (milk, bread). These numbers were obtained by running the item scan, the plan and the work unit of this module on the
    database without Spark.

    References
    ----------
    .. [1] H. Li, Y. Wang, D. Zhang, M. Zhang and E. Y. Chang, "PFP: parallel FP-growth for query
       recommendation," in *Proc. ACM Conference on Recommender Systems (RecSys)*, 2008, pp. 107-114.
       https://doi.org/10.1145/1454008.1454027

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> import os, sys
    >>> os.environ["PYSPARK_PYTHON"] = sys.executable  # doctest: +SKIP
    >>> from PAMI.frequentPattern.pyspark.parallelFPGrowth import parallelFPGrowth  # doctest: +SKIP
    >>> miner = parallelFPGrowth(db, minSup=3, numWorkers=1)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Frequent patterns were generated successfully using parallelFPGrowth algorithm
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

       $ python -m PAMI.frequentPattern.pyspark.parallelFPGrowth inputFile outputFile minSup numWorkers [sep] [outputFormat]
    """

    _algorithm = "parallelFPGrowth"
    _miner = 'fpgrowth'

    def __init__(self, iFile, minSup, numWorkers=1, sep='\t', distribution='lpt', numGroups=None, heavyFactor=1.0,
                 maxSubSplits=None, costSampleFraction=1.0, scheduling='lpt', numPartitions=None, seed=42,
                 aggregatePrefixes=False, costFeedback=None, pilotFraction=0.0, pilotBudget=1.0, graphSample=20000,
                 graphBalance=0.05, outputDir=None, unitVolumeBudget=None, maxUnitNodes=None, maxRetries=3,
                 maxRefinements=8, keepCandidates=False, stopContext=None, sparkConf=None, **kwargs):
        _engine._DistributedFrequentPatternMiner.__init__(
            self, iFile, minSup, numWorkers, sep, distribution=distribution, numGroups=numGroups,
            heavyFactor=heavyFactor, maxSubSplits=maxSubSplits, costSampleFraction=costSampleFraction,
            scheduling=scheduling, numPartitions=numPartitions, seed=seed, aggregatePrefixes=aggregatePrefixes,
            costFeedback=costFeedback, pilotFraction=pilotFraction, pilotBudget=pilotBudget, graphSample=graphSample,
            graphBalance=graphBalance, outputDir=outputDir, unitVolumeBudget=unitVolumeBudget,
            maxUnitNodes=maxUnitNodes, maxRetries=maxRetries, maxRefinements=maxRefinements,
            keepCandidates=keepCandidates, stopContext=stopContext, sparkConf=sparkConf, **kwargs)


if __name__ == "__main__":
    _engine._main(parallelFPGrowth, _sys.argv)
