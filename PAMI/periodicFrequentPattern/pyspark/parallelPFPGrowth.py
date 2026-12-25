"""parallelPFPGrowth: periodic-frequent pattern mining in temporal databases with Apache Spark (first version).

The algorithm is implemented by the class :class:`parallelPFPGrowth`.

This module is a repaired copy of PAMI 2026.11.30, ``PAMI/periodicFrequentPattern/pyspark/parallelPFPGrowth_old.py``,
used as the base model ("basic DPF-growth") of the DPF-growth experiments. The algorithm is unchanged; three
defects that prevented the shipped file from running were repaired: (R1) SparkConf and SparkContext were looked
up in the abstract module, which does not define them; (R2) the call of getFrequentItemsets() was commented out
in startMine() and Mine(), so that no pattern was mined; (R3) the constructor passed numWorker to the base class
as the separator. Not repaired: relative thresholds (len(self.__Database) is 0), so the thresholds must be given
as integers. The output maps a pattern to its support only (no periodicity).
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
from pyspark import SparkContext, SparkConf

from PAMI.periodicFrequentPattern.basic import abstract as _ab
import pandas as pd
from deprecated import deprecated

_maxPer = float()
_minSup = float()
_lno = int()


class Node(object):
    """Node of a local periodic-frequent pattern tree of parallelPFPGrowth."""

    def __init__(self, item, count, children):
        """ Initializing the Node class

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
        """ To add the children to a node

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

    def extract(self, minCount, maxPer, numTrans, isResponsible=lambda x: True):
        """
        To extract the periodic frequent patterns

        :param minCount: minimum count of a node
        :param maxPer: maximum periodicity
        :param numTrans: number of transactions
        :param isResponsible: responsible node of a tree
        """
        for item in sorted(self.summaries, reverse=True):
            summary = self.summaries[item]
            if isResponsible(item):
                if summary.count >= minCount and self.satisfyPer(summary.tids, maxPer, numTrans):
                    yield [item], summary.count
                    for element in self.project(item).extract(minCount, maxPer, numTrans):
                        yield [item] + element[0], element[1]
            for element in summary.nodes:
                parent = element.parent
                parent.tids |= element.tids


class Summary(object):
    """Support and nodes of one item of a :class:`PFPTree`."""

    def __init__(self, count, nodes):
        self.count = count
        self.nodes = nodes
        self.tids = set()


from PAMI._candidatePatterns import CandidatePatternsMixin


class parallelPFPGrowth(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Periodic-frequent pattern mining with the first Spark version of parallel PF-growth (support only).

    This parallelPFPGrowth discovers the periodic-frequent patterns of a temporal database with Apache Spark by the
    parallel pattern growth of [1]_, like
    :class:`PAMI.periodicFrequentPattern.basic.parallelPFPGrowth.parallelPFPGrowth`, but it reports only the
    support of each pattern. It is kept as the base model of the DPF-growth experiments; the module header lists
    the repairs that make it run.

    Parameters
    ----------
    iFile : str or os.PathLike
        Input temporal database: a text file that Spark reads with ``textFile``, on the local disk or on any file
        system that Hadoop reaches (``hdfs://``, ``s3a://``, ``gs://``, ``abfss://``, ...). Every line is a
        timestamp followed by the items, all integers separated by ``sep``. A data frame is not accepted.
    minSup : int or str
        Minimum support (minSup), a number of transactions. Proportions are not supported: a float, or a str with a
        decimal point, becomes 0.
    maxPer : int or str
        Maximum periodicity (maxPer), in the unit of the timestamps. As for minSup, a proportion becomes 0.
    numWorker : int
        Minimum number of partitions of the input (``minPartitions`` of ``textFile``).
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file, and of the items of a string in the
        ``Transactions`` column of a data frame. It does not change the output: the keys of :meth:`getPatterns` are
        the items joined by a tab.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    PAMI.periodicFrequentPattern.basic.parallelPFPGrowth.parallelPFPGrowth : The current Spark version, which
        also reports the periodicity.
    PFPGrowth : The sequential algorithm.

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

    The search is that of the basic version: periodic-frequent items by one map-reduce pass, conditional
    transactions per partition, local PF-trees mined independently. ``mine`` always creates a SparkContext with the
    application name ``parallelPFPGrowth`` from the default Spark configuration and stops it afterwards. The
    algorithm needs PySpark and Java, and the Python workers must be able to import PAMI.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] C. Saideep, R. U. Kiran, K. Zettsu, C.-W. Wu, P. K. Reddy, M. Toyoda and M. Kitsuregawa, "Parallel
       mining of partial periodic itemsets in big data," in *Proc. IEA/AIE*, LNCS, 2020, pp. 807-819.
       https://doi.org/10.1007/978-3-030-55789-8_69

    Examples
    --------
    >>> with open("temporalDatabase.txt", "w") as f:
    ...     _ = f.write("1\t1\t2\n2\t1\t3\t2\n3\t1\t3\n4\t1\t2\t4\n6\t1\t3\t2\n")
    >>> from PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth import parallelPFPGrowth
    >>> miner = parallelPFPGrowth("temporalDatabase.txt", 3, 2, 1)
    >>> miner.mine()  # doctest: +SKIP
    >>> sorted(miner.getPatterns().items())  # doctest: +SKIP
    [('1', 5), ('2', 4), ('2\t1', 4)]

    The items 1, 2, 3 and 4 stand for bread, milk, butter and jam of the running example; the values are the
    supports.

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth inputFile outputFile minSup maxPer numWorker sep
    """
    __startTime = float()
    __endTime = float()
    _minSup = str()
    _maxPer = str()
    _numWorkers = str()
    __finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    __memoryUSS = float()
    __memoryRSS = float()
    __Database = []
    __mapSupport = {}
    __lno = 0
    # __tree = _Tree()
    __rank = {}
    __rankDup = {}
    _numTrans = str()
    _maxTS = None
    __tarunpat = {}
    _perFreqItems = None

    def __init__(self, iFile, minSup, maxPer, numWorker, sep='\t'):
        super().__init__(iFile, minSup, maxPer, sep)
        self._numWorkers = int(numWorker)

    def func1(self, ps1, tid):
        """Add a timestamp to a set of timestamps.

        Parameters
        ----------
        ps1 : set of int
            Timestamps collected so far.
        tid : int
            Timestamp to add.

        Returns
        -------
        set of int
            ``ps1`` with ``tid`` added.
        """
        ps1.append(tid)
        return ps1

    def func2(self, ps1, ps2):
        """Return the union of two sets of timestamps.

        Parameters
        ----------
        ps1, ps2 : set of int
            Timestamps of two partitions.

        Returns
        -------
        set of int
            The union of ``ps1`` and ``ps2``.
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
        """Return the periodic-frequent items of the database.

        Parameters
        ----------
        data : pyspark.RDD
            The transactions of the database, each a list whose first element is the timestamp.

        Returns
        -------
        list
            The periodic-frequent items, in descending order of support.
        """
        singleItems = data.flatMap(lambda x: [(x[i], x[0]) for i in range(1, len(x))])
        # a list, not a set: the support of an item counts its transactions, also those that share a timestamp, as
        # the tree does for the itemsets
        ps = []
        freqItems = singleItems.aggregateByKey(ps, lambda ps1, tid: self.func1(ps1, tid),
                                               lambda tuple1, tuple2: self.func2(tuple1, tuple2))
        # print(freqItems.take(10))
        freqItems = freqItems.map(lambda x: (x[0], self.func3(x[1], self._maxTS.value)))
        # print(freqItems.take(10))
        perFreqItems = [x for (x, y) in
                        sorted(freqItems.filter(lambda c: c[1] >= self._minSup).collect(), key=lambda x: -x[1])]
        # print(perFreqItems)
        return perFreqItems

    def getFrequentItemsets(self, data, freqItems):
        """Return the periodic-frequent patterns grown from the periodic-frequent items.

        Parameters
        ----------
        data : pyspark.RDD
            The transactions of the database.
        freqItems : list
            The periodic-frequent items, as returned by :meth:`getFrequentItems`.

        Returns
        -------
        pyspark.RDD
            The periodic-frequent patterns with their measures.
        """
        rank = dict([(index, item) for (item, index) in enumerate(self._perFreqItems)])
        numPartitions = data.getNumPartitions()
        workByPartition = data.flatMap(
            lambda basket: self.genCondTransactions(basket[0], basket[1:], rank, numPartitions))
        emptyTree = PFPTree()
        forest = workByPartition.aggregateByKey(emptyTree,
                                                lambda tree, transaction: tree.add(transaction[0], [transaction[1]], 1),
                                                lambda tree1, tree2: tree1.merge(tree2))
        itemsets = forest.flatMap(
            lambda partId_bonsai: partId_bonsai[1].extract(self._minSup, self._maxPer, self._maxTS.value,
                                                           lambda x: self.getPartitionId(x, numPartitions) ==
                                                                     partId_bonsai[0]))
        frequentItemsets = itemsets.map(
            lambda ranks_count: ([self._perFreqItems[z] for z in ranks_count[0]], ranks_count[1]))

        ### TARUN MODIFICATION ###
        frequentItemsets_list = frequentItemsets.collect()

        for itemset, count in frequentItemsets_list:
            string = "\t".join([str(x) for x in itemset])
            self.__tarunpat[string] = count
        ##########################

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
        """Return the partition to which an item is assigned.

        Parameters
        ----------
        key : int
            Rank of the item.
        nPartitions : int
            Number of partitions.

        Returns
        -------
        int
            The partition identifier, ``key % nPartitions``.
        """
        return key % nPartitions

    def __convert(self, value):
        """
        to convert the type of user specified minSup value

        :param value: user specified minSup value
        :return: converted type
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (len(self.__Database) * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (len(self.__Database) * value)
            else:
                value = int(value)
        return value

    @deprecated("It is recommended to use mine() instead of mine() for mining process")
    def startMine(self):
        """Mine the complete set of periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.__startTime = _ab._time.time()

        APP_NAME = "parallelPFPGrowth"
        conf = SparkConf().setAppName(APP_NAME)
        # conf = conf.setMaster("local[*]")
        sc = SparkContext(conf=conf).getOrCreate()
        # sc = SparkContext.getOrCreate();
        # The closures of this run pickle self: the broadcasts and patterns of an earlier run (whose context has been
        # stopped) must not be part of it. The patterns were a class attribute shared by all objects and runs.
        self._numTrans, self._maxTS, self._perFreqItems, self.__tarunpat = None, None, None, {}
        sep = self._sep
        data = sc.textFile(self._iFile, minPartitions=self._numWorkers).map(
            lambda x: [int(y) for y in x.strip().split(sep)])
        # data = sc.textFile(finput).map(lambda x: [int(y) for y in x.strip().split(' ')])
        data.cache()
        # minSupport = data.count() * threshold/100
        # maxPer = data.count() * periodicity_threshold/100
        self._minSup = self.__convert(self._minSup)
        self._maxPer = self.__convert(self._maxPer)
        self._numTrans = sc.broadcast(data.count())
        # the periodicity of a pattern ends at the last timestamp of the database, not at the number of transactions
        self._maxTS = sc.broadcast(data.map(lambda x: x[0]).max())
        self._perFreqItems = self.getFrequentItems(data)
        freqItemsets = self.getFrequentItemsets(data, self._perFreqItems)
        self.__finalPatterns = self.__tarunpat
        sc.stop()
        self.__endTime = _ab._time.time()
        self.__memoryUSS = float()
        self.__memoryRSS = float()
        process = _ab._psutil.Process(_ab._os.getpid())
        self.__memoryUSS = process.memory_full_info().uss
        self.__memoryRSS = process.memory_info().rss

    def Mine(self):
        """
        Start the mining process

        """
        self._resetCandidatePatterns()
        self.__startTime = _ab._time.time()

        APP_NAME = "parallelPFPGrowth"
        conf = SparkConf().setAppName(APP_NAME)
        # conf = conf.setMaster("local[*]")
        sc = SparkContext(conf=conf).getOrCreate()
        # sc = SparkContext.getOrCreate();
        # The closures of this run pickle self: the broadcasts and patterns of an earlier run (whose context has been
        # stopped) must not be part of it. The patterns were a class attribute shared by all objects and runs.
        self._numTrans, self._maxTS, self._perFreqItems, self.__tarunpat = None, None, None, {}
        sep = self._sep
        data = sc.textFile(self._iFile, minPartitions=self._numWorkers).map(
            lambda x: [int(y) for y in x.strip().split(sep)])
        # data = sc.textFile(finput).map(lambda x: [int(y) for y in x.strip().split(' ')])
        data.cache()
        # minSupport = data.count() * threshold/100
        # maxPer = data.count() * periodicity_threshold/100
        self._minSup = self.__convert(self._minSup)
        self._maxPer = self.__convert(self._maxPer)
        self._numTrans = sc.broadcast(data.count())
        # the periodicity of a pattern ends at the last timestamp of the database, not at the number of transactions
        self._maxTS = sc.broadcast(data.map(lambda x: x[0]).max())
        self._perFreqItems = self.getFrequentItems(data)
        freqItemsets = self.getFrequentItemsets(data, self._perFreqItems)
        self.__finalPatterns = self.__tarunpat
        sc.stop()
        self.__endTime = _ab._time.time()
        self.__memoryUSS = float()
        self.__memoryRSS = float()
        process = _ab._psutil.Process(_ab._os.getpid())
        self.__memoryUSS = process.memory_full_info().uss
        self.__memoryRSS = process.memory_info().rss

    # the usage shown at the top of this file and the other miners call mine()
    mine = Mine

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
            Columns ``Patterns`` (str, the items joined by a space) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """

        dataframe = {}
        data = []
        for a, b in self.__tarunpat.items():
            data.append([a.replace('\t', ' '), b])
            dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataframe

    def save(self, outFile):
        """Write the periodic-frequent patterns to a file.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        """
        self._oFile = outFile
        writer = open(self._oFile, 'w+')
        # print(self.getFrequentItems())
        for x, y in self.__tarunpat.items():
            # print(x,y)
            s1 = x.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the item identifiers of the pattern joined by a tab) to the support of the pattern (int).
        """
        return self.__tarunpat

    def printResults(self):
        """Print the number of periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 6 or len(_ab._sys.argv) == 7:
        if len(_ab._sys.argv) == 7:
            _ap = parallelPFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5],
                                    _ab._sys.argv[6])
        if len(_ab._sys.argv) == 4:
            _ap = parallelPFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        _ap.mine()
        print("Total number of Frequent Patterns:", _ab.getPatterns())
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        _ap = parallelPFPGrowth('Temporal_T10I4D100K.csv', 500, 5000, 5, '\t')
        _ap.mine()
        # print("Total number of Frequent Patterns:", len( _ab.getPatterns()))
        # _ap.save(_ab._sys.argv[2])
        _ap.printResults()
        # print("Total Memory in USS:", _ap.getMemoryUSS())
        # print("Total Memory in RSS", _ap.getMemoryRSS())
        # print("Total ExecutionTime in seconds:", _ap.getRuntime())
        print("Error! The number of input parameters do not match the total number of parameters provided")