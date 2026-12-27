"""parallelPFPGrowth: periodic-frequent pattern mining in temporal databases with Apache Spark.

The algorithm is implemented by the class :class:`parallelPFPGrowth`.
"""

__copyright__ = """
 Copyright (C)  2021 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU General Public License for more details.

     You should have received a copy of the GNU General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
     Copyright (C)  2021 Rage Uday Kiran

"""

from PAMI.periodicFrequentPattern.pyspark import abstract as _ab
import pandas as pd
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI import _sparkStorage as _storage
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod

# from PAMI.periodicFrequentPattern.basic
#import abstract as _ab

_maxPer = float()
_minSup = float()
_lno = int()


class Node(object):
    """Node of a local periodic-frequent pattern tree of parallelPFPGrowth."""

    def __init__(self, item, count, children):
        """
        Initializing the Node class

        :param item: item of a node
        :param count: count of a node
        :param children: children of a node

        """
        self.item = item
        self.count = count
        self.children = children  # dictionary of children
        self.parent = None
        self.tids = set()

    def __repr__(self):
        return self.toString(0)

    def toString(self, level=0):
        """ To print the node

        :param level: level of a node
        """
        if self.item is None:
            s = "Root("
        else:
            s = "(item=" + str(self.item)
            s += ", count=" + str(self.count)
            for i in self.tids:
                s += " " + str(i)
        tabs = "\t".join(['' for _ in range(0, level + 2)])
        for v in self.children.values():
            s += tabs + "\n"
            s += tabs + v.toString(level=level + 1)
        s += ")"
        return s

    def addChild(self, node):
        """
        To add the children to a node

        :param node: children of a node
        """
        self.children[node.item] = node
        node.parent = self

    def _getTransactions(self):
        count = self.count
        tids = self.tids
        for child in self.children.values():
            for t in child._getTransactions():
                count -= t[2]
                t[0].insert(0, child.item)
                yield t
        if count > 0:
            yield [], tids, count


class PFPTree(object):
    """Local periodic-frequent pattern tree built and mined by one Spark partition."""

    def __init__(self):
        self.root = Node(None, 0, {})
        self.summaries = {}

    def __repr__(self):
        return repr(self.root)

    def add(self, basket, tid, count):
        """
        To add the basket to the tree

        :param basket: basket of a database
        :param tid: timestamp of a database
        :param count: count of a node
        """
        curr = self.root
        curr.count += count
        for i in tid:
            curr.tids.add(i)

        for i in range(0, len(basket)):
            item = basket[i]
            if item in self.summaries.keys():
                summary = self.summaries.get(item)
            else:
                summary = Summary(0, set())
                self.summaries[item] = summary
            summary.count += count

            if item in curr.children.keys():
                child = curr.children.get(item)
            else:
                child = Node(item, 0, {})
                curr.addChild(child)
            summary.nodes.add(child)
            child.count += count
            for j in tid:
                summary.tids.add(j)
                if i == len(basket) - 1:
                    child.tids.add(j)
            curr = child
        return self

    def getTransactions(self):
        """
        To get the transactions of the tree

        :return: returning the transactions of the tree
        """
        return [x for x in self.root._getTransactions()]

    def merge(self, tree):
        """
        To merge the tree

        :param tree: tree of a database
        """
        for t in tree.getTransactions():
            self.add(t[0], t[1], t[2])
        return self

    def project(self, itemId):
        """
        To project the tree

        :param itemId: item of a node
        """
        newTree = PFPTree()
        summaryItem = self.summaries.get(itemId)
        if summaryItem:
            for element in summaryItem.nodes:
                t = []
                curr = element.parent
                while curr.parent:
                    t.insert(0, curr.item)
                    curr = curr.parent
                newTree.add(t, element.tids, element.count)
        return newTree

    def satisfyPer(self, tids, maxPer, numTrans):
        """
        To satisfy the periodicity constraint

        :param tids: timestamps of a database
        :param maxPer: maximum periodicity
        :param numTrans: number of transactions

        """

        tids = list(tids)
        tids.sort()
        if tids[0] > maxPer:
            return 0
        tids.append(numTrans)
        for i in range(1, len(tids)):
            if (tids[i] - tids[i - 1]) > maxPer:
                return 0
        return 1

    def getPeriodicity(self, tids, numTrans):
        """
        To calculate the periodicity of a pattern, i.e., the largest gap between its consecutive timestamps

        :param tids: timestamps of a database
        :param numTrans: number of transactions
        :return: periodicity of the pattern
        """
        tids = sorted(tids)
        periodicity = tids[0]
        for i in range(1, len(tids)):
            periodicity = max(periodicity, tids[i] - tids[i - 1])
        return max(periodicity, numTrans - tids[-1])

    def extract(self, minCount, maxPer, numTrans, isResponsible=lambda x: True, tally=None, _pattern=None):
        """
        To extract the periodic frequent patterns

        :param minCount: minimum count of a node
        :param maxPer: maximum periodicity
        :param numTrans: number of transactions
        :param isResponsible: responsible node of a tree
        :param tally: None, or [count, list or None] that counts (and, with a list, keeps) the candidates: the
            patterns of a projected tree whose support and periodicity are computed and compared with the thresholds
            (the items of the local tree of a partition were tested in the first pass, and are not counted again)
        :param _pattern: the pattern (tuple of ranks) of a projected tree; None for the local tree of a partition
        :return: generator of (items, support, periodicity) for every periodic-frequent pattern

        """
        for item in sorted(self.summaries, reverse=True):
            summary = self.summaries[item]
            if isResponsible(item):
                if tally is not None and _pattern is not None:
                    tally[0] += 1
                    if tally[1] is not None:
                        tally[1].append(_pattern + (item,))
                if summary.count >= minCount and self.satisfyPer(summary.tids, maxPer, numTrans):
                    yield [item], summary.count, self.getPeriodicity(summary.tids, numTrans)
                    sub = None if tally is None else (_pattern or ()) + (item,)
                    for element in self.project(item).extract(minCount, maxPer, numTrans, tally=tally, _pattern=sub):
                        yield [item] + element[0], element[1], element[2]
            for element in summary.nodes:
                parent = element.parent
                parent.tids |= element.tids


def _keptAndCount(iterator, minSup):
    """
    The (item, support) pairs of one partition whose support reaches minSup (the support is -1 for an aperiodic
    item), followed by the record (None, number of items of the partition).
    """
    n = 0
    for kv in iterator:
        n += 1
        if kv[1] >= minSup:
            yield kv
    yield None, n


def _minePartition(partId_bonsai, minSup, maxPer, maxTS, numPartitions, keep):
    """
    Mines the local tree of one partition for the items that the partition is responsible for (rank modulo the
    number of partitions). Produces ('P', ranks, measures...) for every pattern, then ('N', number of candidates,
    candidates), where the candidates (tuples of ranks) are kept only if keep is True.
    """
    partId, tree = partId_bonsai
    tally = [0, [] if keep else None]
    for record in tree.extract(minSup, maxPer, maxTS, lambda x: x % numPartitions == partId, tally=tally):
        yield ('P',) + tuple(record)
    yield 'N', tally[0], tally[1] or ()


class Summary(object):
    """Support, nodes and timestamps of one item of a :class:`PFPTree`."""

    def __init__(self, count, nodes):
        self.count = count
        self.nodes = nodes
        self.tids = set()


from PAMI._candidatePatterns import CandidatePatternsMixin


class parallelPFPGrowth(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Periodic-frequent pattern mining with a parallel PF-growth algorithm on Apache Spark.

    parallelPFPGrowth discovers the complete set of periodic-frequent patterns in a temporal database with Apache
    Spark, following the parallel pattern growth of [1]_. The periodic-frequent items are found with one
    map-reduce pass; then every transaction is split into conditional transactions that are sent to the partitions
    responsible for their items, each partition builds a local PF-tree, and the trees are mined independently.

    Parameters
    ----------
    iFile : str or os.PathLike
        Input temporal database: a text file that Spark reads with ``textFile``, on the local disk or on any file
        system that Hadoop reaches (``hdfs://``, ``s3a://``, ``gs://``, ``abfss://``, ...). Every line is a
        timestamp followed by the items, all integers separated by ``sep``. A data frame is not accepted.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions; a float, or a str with a decimal point, is
        multiplied by the number of transactions, and a str without a decimal point is read as an int.
    maxPer : int, float or str
        Maximum periodicity (maxPer), in the unit of the timestamps. An int is used as it is; a float, or a str with
        a decimal point, is multiplied by the largest timestamp (the time span, since periods are measured in
        timestamp units).
    numWorkers : int, default=1
        Minimum number of partitions of the input (``minPartitions`` of ``textFile``), which bounds the degree of
        parallelism.
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file, and of the items of a string in the
        ``Transactions`` column of a data frame. It does not change the output: the keys of :meth:`getPatterns` are
        the items joined by a tab.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.
    keepCandidates : bool or None, default=None
        True keeps the candidates tested by :meth:`mine`, so that :meth:`getCandidatePatterns` can return them,
        and False does not keep them; None, the default, takes the class attribute ``keepCandidates``, which is
        False. Their number, :meth:`getNumberOfCandidates`, is counted in either case.

    Attributes
    ----------
    timeout : float or None
        Time limit of one call of :meth:`mine`, in seconds; None means no limit.
    memoryLimitMB : float or None
        Limit of the resident memory of the process during :meth:`mine`, in mebibytes; None means no limit.
    keepCandidates : bool
        Whether :meth:`getCandidatePatterns` keeps the candidates tested by :meth:`mine` (see
        :meth:`getNumberOfCandidates`).

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("parallelPFPGrowth",
       ...)``, which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a
       parameter named ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         largest timestamp); a str is read as a number.
       - ``numWorkers``: an int of at least 1 (workers).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    PFPGrowth : The sequential algorithm.
    PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth.parallelPFPGrowth : The earlier Spark version, which
        reports only the support.

    Notes
    -----
    Let :math:`I` be a set of items. A temporal database :math:`TDB` is a list of transactions :math:`(ts, Y)`,
    in which :math:`ts` is a timestamp and :math:`Y \subseteq I`. Let :math:`TS^X = (ts_1, \ldots, ts_m)` be the ordered
    timestamps of the transactions that contain a pattern :math:`X \subseteq I`. The support of :math:`X` is
    :math:`sup(X) = m`. The periods of :math:`X` are :math:`ts_1 - ts_{ini}`, :math:`ts_k - ts_{k-1}` for
    :math:`1 < k \leq m`, and :math:`ts_{fin} - ts_m`, where :math:`ts_{ini} = 0` and :math:`ts_{fin}` is the largest
    timestamp of :math:`TDB`; the periodicity :math:`per(X)` is the largest period. :math:`X` is a periodic-frequent
    pattern if :math:`sup(X) \geq minSup` and :math:`per(X) \leq maxPer`. Since the support cannot increase and the
    periodicity cannot decrease when a pattern is extended, an infrequent or aperiodic pattern is never extended.

    In the running example (the timestamps 1, 2, 3, 4 and 6), :math:`TS^{butter} = (2, 3, 6)` has the periods 2, 1, 3
    and 0, so that butter is frequent at minSup = 3 but not periodic at maxPer = 2, whereas bread (periodicity 2), milk
    (periodicity 2) and {bread, milk} (support 4, periodicity 2) are periodic-frequent.

    A float minSup is multiplied by the number of lines of the input, and a float maxPer by the largest timestamp.
    The keys of :meth:`getPatterns` are the item identifiers (str of int) joined by a tab. The algorithm needs
    PySpark and Java; when no SparkContext is active, one is started and stopped by :meth:`mine`. The Python
    workers must be able to import PAMI. The reference describes the parallel mining of partial periodic
    patterns, on which this implementation is modelled.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    The algorithm distributes the pattern growth of PF-growth over the partitions of a Spark data set: every
    periodic-frequent item is assigned to one partition, which receives all the prefix paths needed to mine the
    patterns whose last (least frequent) item is that item. The algorithm has the following steps.

    1. *Periodic-frequent items.* A map-reduce pass (``flatMap`` and ``aggregateByKey``) collects the timestamps
       of every item, and an item is kept if its support is at least minSup and every period, from 0 to its
       first timestamp, between consecutive timestamps and from its last timestamp to the largest timestamp, is
       at most maxPer. The kept items are ranked in descending order of support.
    2. *Conditional transactions.* Let :math:`p` be the number of partitions of the input; the item of rank
       :math:`r` is assigned to partition :math:`r \bmod p`. Every transaction, reduced to its ranked items in
       rank order, is sent to every partition that is responsible for one of its items, with the longest prefix
       that ends in an item of that partition, so that a partition receives each transaction at most once.
    3. *Local PF-trees.* Every partition inserts its conditional transactions into a local PF-tree, whose nodes
       keep a count and, at the tail node of a transaction, its timestamp; the header table of an item keeps its
       count, its nodes and the set of its timestamps.
    4. *Local mining.* Every partition mines its tree for the items it is responsible for, from the least frequent to
       the most frequent. An item that satisfies minSup and maxPer is output, and the prefix paths of its nodes, with
       their timestamps and counts, form a projected tree, which is mined recursively for all its items. After an item
       has been processed, the timestamps of its nodes are added to their parents, so that the tail-node timestamps of
       the remaining tree stay complete. Since support and periodicity are anti-monotone, a branch is not grown from an
       item that fails either threshold.
    5. *Collection.* The patterns of all partitions are collected on the driver, decoded into item identifiers
       and returned with their support and periodicity; since every pattern is grown only in the partition of its
       least frequent item, no pattern is reported twice.

    *Running example* (the file of the Examples, in which the items 1, 2, 3 and 4 are bread, milk, butter and
    jam; minSup = 3, maxPer = 2, one partition). The first pass keeps item 1 (support 5) and item 2 (support 4),
    whereas item 3 has the period 3 from timestamp 3 to 6 and item 4 first occurs at timestamp 4. The local tree
    is the path 1, 2, with the timestamp 3 at the node of item 1 and {1, 2, 4, 6} at the node of item 2. Item 2 is
    mined first and output with support 4 and periodicity 2; its projected tree, the path 1 with the timestamps
    {1, 2, 4, 6}, yields the pattern (2, 1) with support 4 and periodicity 2. The timestamps of item 2 are then
    added to its parent, and item 1 is output with support 5 and periodicity 2. :meth:`getNumberOfCandidates`
    returns 5: the four items of the first pass and (2, 1). These numbers were obtained by running the module on
    Spark in local mode.

    *Candidates.* Every item of the database is a candidate of the first pass, since its support and periodicity
    are computed there; every item :math:`y` of the projected tree of a pattern :math:`P` is the candidate
    :math:`P \cup \{y\}`, whose support and periodicity are computed and compared with minSup and maxPer. A
    projected tree keeps every item of the prefix paths, also the items that fail the thresholds together with
    :math:`P`, and the order of its items is the global rank, whereas
    :class:`PAMI.periodicFrequentPattern.basic.PFPGrowth.PFPGrowth` keeps only the items that pass and reorders
    them by their local support; the two counts therefore differ in general, although the patterns are the same.
    Every partition returns its number of candidates with its patterns, so that :meth:`getNumberOfCandidates` does
    not depend on ``keepCandidates`` or on Spark's scheduling.

    References
    ----------
    .. [1] C. Saideep, R. U. Kiran, K. Zettsu, C.-W. Wu, P. K. Reddy, M. Toyoda and M. Kitsuregawa, "Parallel
       mining of partial periodic itemsets in big data," in *Proc. IEA/AIE*, LNCS, 2020, pp. 807-819.
       https://doi.org/10.1007/978-3-030-55789-8_69

    Examples
    --------
    >>> with open("temporalDatabase.txt", "w") as f:
    ...     _ = f.write("1\t1\t2\n2\t1\t3\t2\n3\t1\t3\n4\t1\t2\t4\n6\t1\t3\t2\n")
    >>> from PAMI.periodicFrequentPattern.basic.parallelPFPGrowth import parallelPFPGrowth
    >>> miner = parallelPFPGrowth("temporalDatabase.txt", minSup=3, maxPer=2, numWorkers=1)
    >>> miner.mine()  # doctest: +SKIP
    >>> for pattern, value in sorted(miner.getPatterns().items()):  # doctest: +SKIP
    ...     print(repr(pattern), value)
    '1' [5, 2]
    '2' [4, 2]
    '2\t1' [4, 2]

    The items 1, 2, 3 and 4 stand for bread, milk, butter and jam of the running example. :meth:`mine` prints
    no message.

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.periodicFrequentPattern.basic.parallelPFPGrowth inputFile outputFile minSup maxPer numWorkers [sep]
    """
    __startTime = float()
    __endTime = float()
    _minSup = str()
    _maxPer = str()
    _numWorkers = str()
    _iFile = " "
    _oFile = " "
    _sep = " "
    __memoryUSS = float()
    __memoryRSS = float()
    __lno = 0
    # __tree = _Tree()
    _numTrans = str()
    _maxTS = None
    _perFreqItems = None

    def __init__(self, iFile, minSup, maxPer, numWorkers=1, sep='\t'):
        self.__Database = []
        self.__mapSupport = {}
        self.__rank = {}
        self.__rankDup = {}
        super().__init__(iFile, minSup, maxPer, int(numWorkers), sep)
        self._minSupInput = minSup
        self._maxPerInput = maxPer

    def func1(self, ps1, tid):
        """Append a timestamp to a list of timestamps.

        Parameters
        ----------
        ps1 : list of int
            Timestamps collected so far.
        tid : int
            Timestamp to append.

        Returns
        -------
        list of int
            ``ps1`` with ``tid`` appended.
        """
        ps1.append(tid)
        return ps1

    def func2(self, ps1, ps2):
        """Concatenate two lists of timestamps.

        Parameters
        ----------
        ps1, ps2 : list of int
            Timestamps of two partitions.

        Returns
        -------
        list of int
            The concatenation of ``ps1`` and ``ps2``.
        """

        ps1 += ps2
        return ps1

    def func3(self, tids, endts):
        """Return the support of a pattern if it is periodic, and -1 otherwise.

        Parameters
        ----------
        tids : iterable of int
            Timestamps of the transactions that contain the pattern.
        endts : int
            Last timestamp of the database.

        Returns
        -------
        int
            The number of timestamps (the support) if every gap, from 0 to the first occurrence, between consecutive
            occurrences, and from the last occurrence to ``endts``, is at most maxPer; -1 otherwise.
        """
        # print(tids)
        z = sorted(tids)
        # print(maxPer)
        cur = 0
        for i in z:
            if i - cur > self._maxPer:
                return -1
            cur = i
        if endts - cur > self._maxPer:
            return -1
        else:
            return len(z)

    def getFrequentItems(self, data):
        """
        Get the frequent items from the database

        :param data: database
        :return: frequent items

        """
        singleItems = data.flatMap(lambda x: [(x[i], x[0]) for i in range(1, len(x))])
        # a list, not a set: the support of an item counts its transactions, also those that share a timestamp, as
        # the tree does for the itemsets
        ps = []
        freqItems = singleItems.aggregateByKey(ps, lambda ps1, tid: self.func1(ps1, tid),
                                               lambda tuple1, tuple2: self.func2(tuple1, tuple2))
        # print(freqItems.take(10))
        freqItems = freqItems.map(lambda x: (x[0], self.func3(x[1], self._maxTS.value)))
        # every item of the database is a candidate: its support and periodicity are computed and compared with the
        # thresholds; the number of items is obtained in the same job as the periodic-frequent items
        minSup = self._minSup
        if self.keepCandidates:
            allItems = freqItems.collect()
            self._recordCandidates((str(item),) for item, _ in allItems)
            kept = [c for c in allItems if c[1] >= minSup]
        else:
            kept = []
            for item, value in freqItems.mapPartitions(lambda it: _keptAndCount(it, minSup)).collect():
                if item is None:
                    self._countCandidates(value)
                else:
                    kept.append((item, value))
        perFreqItems = [x for (x, y) in sorted(kept, key=lambda x: -x[1])]
        # print(perFreqItems)
        return perFreqItems

    def getFrequentItemsets(self, data, freqItems):
        """
        Get the frequent itemsets from the database

        :param data: database
        :param freqItems: frequent items
        :return: frequent itemsets

        """
        rank = dict([(index, item) for (item, index) in enumerate(self._perFreqItems)])
        numPartitions = data.getNumPartitions()
        workByPartition = data.flatMap(
            lambda basket: self.genCondTransactions(basket[0], basket[1:], rank, numPartitions))
        emptyTree = PFPTree()
        forest = workByPartition.aggregateByKey(emptyTree,
                                                lambda tree, transaction: tree.add(transaction[0], [transaction[1]], 1),
                                                lambda tree1, tree2: tree1.merge(tree2))
        minSup, maxPer, maxTS, keep = self._minSup, self._maxPer, self._maxTS.value, self.keepCandidates
        mined = forest.flatMap(lambda partId_bonsai: _minePartition(partId_bonsai, minSup, maxPer, maxTS,
                                                                    numPartitions, keep))
        names = self._perFreqItems
        # the patterns and the candidates of the partitions; the records ('N', count, candidates) carry the
        # candidates of the projected trees of one partition
        self._minedPatterns = []
        store = self._candidatePatterns
        for record in mined.collect():
            if record[0] == 'N':
                store.count += record[1]
                if store.patterns is not None:
                    for c in record[2]:
                        store.patterns.setdefault(tuple(str(names[z]) for z in c), None)
            else:
                self._minedPatterns.append(([names[z] for z in record[1]], record[2], record[3]))
        frequentItemsets = mined.filter(lambda record: record[0] == 'P').map(
            lambda record: ([names[z] for z in record[1]], record[2], record[3]))
        return frequentItemsets

    def genCondTransactions(self, tid, basket, rank, nPartitions):
        """
        Get the conditional transactions from the database

        :param tid: timestamp of a database
        :param basket: basket of a database
        :param rank: rank of a database
        :param nPartitions: number of partitions
        """
        filtered = [rank[int(x)] for x in basket if int(x) in rank.keys()]
        filtered = sorted(filtered)
        output = {}
        for i in range(len(filtered) - 1, -1, -1):
            item = filtered[i]
            partition = self.getPartitionId(item, nPartitions)
            if partition not in output.keys():
                output[partition] = [filtered[:i + 1], tid]
        return [x for x in output.items()]

    def getPartitionId(self, key, nPartitions):
        """
        Get the partition id

        :param key: key of a database
        :param nPartitions: number of partitions.
        :return: partition id

        """
        return key % nPartitions

    def __convert(self, value, size=None):
        """
        to convert the type of user specified minSup value

        :param value: user specified minSup value
        :param size: the number that a proportion is multiplied by (default: the number of transactions)
        :return: converted type
        """
        # a float minSup is a proportion of the number of transactions, a float maxPer of the largest timestamp
        if size is None:
            size = self._numTrans.value
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (size * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (size * value)
            else:
                value = int(value)
        return value

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self.mine()

    def mine(self):
        """Mine the complete set of periodic-frequent patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.


        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        self._resetCandidatePatterns()
        self.__startTime = _ab._time.time()
        APP_NAME = "parallelPFPGrowth"
        # The database may be a local file or a file of HDFS or of an object store (s3a://, abfss://, gs://, ...);
        # see PAMI/_sparkStorage.py. The master is local[*] unless one is configured (spark-submit).
        self._iFile = _storage.normalize(self._iFile)
        sc, createdContext = _storage.sparkContext(APP_NAME, None, [self._iFile])
        # The closures of this run pickle self: the broadcasts and patterns of an earlier run (whose context may
        # have been stopped) must not be part of it.
        self._numTrans, self._maxTS, self._perFreqItems, self._finalPatterns = None, None, None, {}
        sep = self._sep
        # a pattern is a set of items, so an item repeated within a transaction counts once
        data = sc.textFile(self._iFile, minPartitions=self._numWorkers).map(
            lambda x: [int(y) for y in x.strip().split(sep) if y.strip()]).filter(lambda x: len(x) > 0) \
            .map(lambda x: [x[0], *dict.fromkeys(x[1:])])
        # data = sc.textFile(finput).map(lambda x: [int(y) for y in x.strip().split(' ')])
        data.cache()
        self._numTrans = sc.broadcast(data.count())
        # the periodicity of a pattern ends at the last timestamp of the database, not at the number of transactions
        self._maxTS = sc.broadcast(data.map(lambda x: x[0]).max())
        self._minSup = self.__convert(self._minSupInput)
        self._maxPer = self.__convert(self._maxPerInput, self._maxTS.value)
        self._perFreqItems = self.getFrequentItems(data)
        freqItemsets = self.getFrequentItemsets(data, self._perFreqItems)
        self._finalPatterns = {}
        for items, support, periodicity in self._minedPatterns:
            self._finalPatterns["\t".join(str(item) for item in items)] = [support, periodicity]
        self._minedPatterns = None
        if createdContext:
            sc.stop()
        self.__endTime = _ab._time.time()
        self.__memoryUSS = float()
        self.__memoryRSS = float()
        process = _ab._psutil.Process(_ab._os.getpid())
        self.__memoryUSS = process.memory_full_info().uss
        self.__memoryRSS = process.memory_info().rss

    # 'Mine' was the original name of this method; kept so that existing code keeps working.
    Mine = _deprecatedMethod('mine', 'Mine')
    def getMemoryUSS(self):
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """

        return self.__memoryUSS

    def getMemoryRSS(self):
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """

        return self.__memoryRSS

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self.__endTime - self.__startTime

    def getPatternsAsDataFrame(self):
        """Return the periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the key of :meth:`getPatterns`) and ``Support``, ``Periodicity``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Periodicity`` (int) -- largest period of the pattern
        """

        data = [[pattern, values[0], values[1]] for pattern, values in self._finalPatterns.items()]
        return _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])

    def save(self, outFile, fileFormat="csv"):
        """Write the periodic-frequent patterns to a file.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        fileFormat : str, default='csv'
            Format of the output file: ``'csv'``, ``'tsv'``, ``'txt'``, ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` or ``'xlsx'``.
        """
        if _storage.isRemote(outFile):
            # a file of HDFS or of an object store (s3a://, abfss://, gs://, ...): written here, then moved there
            _storage.saveRemote(lambda name: self.save(name, fileFormat), outFile, "parallelPFPGrowth")
            self._oFile = _storage.normalize(outFile)
            return
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        self._oFile = outFile
        with open(self._oFile, 'w+') as writer:
            for x, y in self._finalPatterns.items():
                s1 = x + ":" + str(y[0]) + ":" + str(y[1])
                writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the item identifiers of the pattern joined by a tab) to the list ``[support, periodicity]`` of the pattern (list of int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 6 or len(_ab._sys.argv) == 7:
        if len(_ab._sys.argv) == 7:
            _ap = parallelPFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5],
                                    _ab._sys.argv[6])
        if len(_ab._sys.argv) == 6:
            _ap = parallelPFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        _ap.mine()
        print("Total number of Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.periodicFrequentPattern.basic.parallelPFPGrowth inputFile outputFile minSup maxPer numWorkers [sep]")
        _ab._sys.exit(1)
