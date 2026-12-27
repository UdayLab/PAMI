"""parallel3PGrowth: partial periodic pattern mining in temporal databases with Apache Spark.

The algorithm is implemented by the class :class:`parallel3PGrowth`.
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

from PAMI.partialPeriodicPattern.pyspark import abstract as _ab
import validators as _validators
from urllib.request import urlopen as _urlopen
import sys as _sys
from pyspark import SparkContext, SparkConf
import pandas as pd
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI import _sparkStorage as _storage
from PAMI._parameterNames import renamedParameters as _renamedParameters
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod

_periodicSupport = float()
_period = float()
_lno = int()

def _keptAndCount(iterator, minPS):
    """
    The (item, periodic support) pairs of one partition whose periodic support reaches minPS, followed by the
    record (None, number of items of the partition).
    """
    n = 0
    for kv in iterator:
        n += 1
        if kv[1] >= minPS:
            yield kv
    yield None, n


class Node(object):
    """Node of a local 3P-tree of parallel3PGrowth."""
    def __init__(self, item, children):
        """
        :param item : int
            item of the node
        :param children : dict
            children of the node    
        
        """
        self.item = item
        self.children = children 
        self.parent = None 
        self.tids =  []

    def _getTransactions(self):
        """
        returns the list of transactions

        """
        tids = self.tids
        for child in self.children.values():
            for t in child._getTransactions():
                t[0].append(child.item)
                yield t
        if len(tids)>0:
            yield [],tids

    def addChild(self, node): 
        """
        adds the child node to the parent node

        :param node : class
                child node to be added
        """

        self.children[node.item] = node 
        node.parent = self



class Tree(object):
    """Local 3P-tree built and mined by one Spark partition."""

    def __init__(self):

        self.root = Node(None, {})
        self.summaries = {}
        self.info={}
        # the thresholds travel with the tree to the executors (a variable of the driver does not reach them)
        self.period = None
        self.minPS = None


    def addTransaction(self,transaction,tid):
        """
        adds the transaction to the tree

        :param transaction : list
                transaction to be added
        :param tid : int
                tid of the transaction

        :return: class returns the tree
        
        """
        curr_node=self.root
        for i in range(len(transaction)):
            if transaction[i] not in curr_node.children:
                new_node=Node(transaction[i],{})
                curr_node.addChild(new_node)
                if transaction[i] in self.summaries:
                    self.summaries[transaction[i]].append(new_node)
                else:
                    self.summaries[transaction[i]]=[new_node]                    
                curr_node=new_node                
            else:
                curr_node=curr_node.children[transaction[i]]            
        curr_node.tids.append(tid)
        return self

    add_transaction = _deprecatedMethod('addTransaction', 'add_transaction')
    
    def addTransactionSumm(self,transaction,tid_summ):
        """
        adds the transaction to the tree

        :param transaction : list
                transaction to be added
        :param tid_summ : list
                tid_summ of the transaction
        :return: class returns the tree
        
        """
        curr_node=self.root
        for i in range(len(transaction)):
            if transaction[i] not in curr_node.children:
                new_node=Node(transaction[i],{})
                curr_node.addChild(new_node)
                if transaction[i] in self.summaries:
                    self.summaries[transaction[i]].append(new_node)
                else:
                    self.summaries[transaction[i]]=[new_node]                    
                curr_node=new_node                
            else:
                curr_node=curr_node.children[transaction[i]]
        curr_node.tids+=tid_summ
        return self

    add_transaction_summ = _deprecatedMethod('addTransactionSumm', 'add_transaction_summ')
        
    def getConditionPattern(self,alpha,tested=None):
        """
        returns the condition pattern

        :param alpha : int
                alpha value
        :param tested : list or None
                if a list, the items of the conditional pattern base, whose periodic supports are computed and
                compared with minPS, are appended to it

        :return: list
                returns the list of patterns
        """
        final_patterns=[]
        final_sets=[]
        for i in self.summaries[alpha]:
            set1=i.tids
            set2=[]
            while i.parent.item is not None:
                set2.append(i.parent.item)
                i=i.parent
            if len(set2)>0:
                set2.reverse()
                final_patterns.append(set2)
                final_sets.append(set1)
        # print(final_patterns,final_sets)
        x,y,z=cond_trans(final_patterns,final_sets,self.period,self.minPS,tested)
        return x,y,z

    get_condition_pattern = _deprecatedMethod('getConditionPattern', 'get_condition_pattern')
    
    def removeNode(self,node_val):
        """
        removes the node from the tree

        :param node_val : int
                node value
        
        """
        for i in self.summaries[node_val]:
            i.parent.tids +=i.tids
            del i.parent.children[node_val]

    remove_node = _deprecatedMethod('removeNode', 'remove_node')
            #i=None

    def getTs(self,j):
        """
        returns the ts
        :param j : int
                j value

        :return: list
                returns the list of ts
        """
        summari=[]
        for i in self.summaries[j]:
            summari+=i.tids
        return summari

    get_ts = _deprecatedMethod('getTs', 'get_ts')
    
    def getTransactions(self):
        """
        returns the list of transactions
        :return: list
                returns the list of transactions
        """
        return [x for x in self.root._getTransactions()]

    def merge(self,tree):
        """
        merges the tree

        :param tree : class
                tree to be merged

        :return: class
                returns the merged tree
        """
        for t in tree.getTransactions():
            t[0].reverse()
            self.addTransactionSumm(t[0], t[1])
        return self
  
    def generatePatterns(self,prefix,glist,isResponsible = lambda x:True,tally=None):
        """
        generates the patterns

        :param prefix : list
                prefix of the pattern
        :param glist : list.
                list of items
        :param isResponsible : lambda function.
                lambda function to check the responsibility
        :param tally : list or None
                [count, list or None]: counts (and, with a list, keeps) the candidates, the patterns
                prefix + [item] of the conditional pattern bases whose periodic supports are computed and compared
                with minPS (the items of the tree of a partition were tested in the first pass)

        :return: list
                returns the list of patterns
        
        """
        for j in sorted(self.summaries,key= lambda x: (self.info.get(x),-x)):
            if isResponsible(j):
                rec_pattern=prefix.copy()
                rec_pattern.append(glist[j])
                yield rec_pattern,self.info[j]
                tested = None if tally is None else []
                patterns,tids,info=self.getConditionPattern(j,tested)
                if tested:
                    tally[0] += len(tested)
                    if tally[1] is not None:
                        tally[1].extend([tuple(rec_pattern) + (glist[m],) for m in tested])
                conditional_tree=Tree()
                conditional_tree.info=info
                conditional_tree.period=self.period
                conditional_tree.minPS=self.minPS
                for pat in range(len(patterns)):
                    conditional_tree.addTransactionSumm(patterns[pat],tids[pat])
                if len(patterns)>=1:
                    for li_m in conditional_tree.generatePatterns(rec_pattern,glist,tally=tally):
                        yield li_m
            self.removeNode(j)

    generate_patterns = _deprecatedMethod('generatePatterns', 'generate_patterns')

from PAMI._candidatePatterns import CandidatePatternsMixin


class parallel3PGrowth(CandidatePatternsMixin, _ab._partialPeriodicPatterns):
    r"""Partial periodic pattern mining with a parallel 3P-growth algorithm on Apache Spark.

    parallel3PGrowth discovers the complete set of partial periodic
    patterns of a temporal database with Apache Spark [1]_. The partial periodic items are found with one
    map-reduce pass; every transaction is then split into conditional transactions that are sent to the partitions
    responsible for their items, each partition builds a local 3P-tree, and the trees are mined independently by
    the pattern growth of 3P-growth [2]_.

    Parameters
    ----------
    iFile : str or os.PathLike
        Input temporal database: a text file that Spark reads with ``textFile``, on the local disk or on any file
        system that Hadoop reaches (``hdfs://``, ``s3a://``, ``gs://``, ...). Every line is a timestamp (an int)
        followed by the items, separated by ``sep``. A data frame is not accepted.
    minPS : int, float or str
        Minimum periodic support (minPS). An int is a count; a float, or a str with a decimal point, is multiplied
        by the number of transactions, and a str without a decimal point is read as an int.
    maxPer : int, float or str
        Maximum inter-arrival time (period) of a periodic occurrence, in the unit of the timestamps. An int is used
        as it is; a float, or a str with a decimal point, is multiplied by the largest timestamp (the time span of
        the database).
    numWorkers : int, default=1
        Number of partitions into which the input is read (``numPartitions``, changed with
        :meth:`setPartitions`), and the number of local cores of a SparkContext that :meth:`mine` starts when no
        master is configured.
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
    numPartitions : int
        Number of partitions into which the input is read, and thus the number of local 3P-trees (set from
        ``numWorkers`` or with :meth:`setPartitions`).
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("parallel3PGrowth", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         largest timestamp); a str is read as a number.
       - ``numWorkers``: an int of at least 1 (workers).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``period`` (use ``maxPer``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    PPPGrowth : The sequential algorithm.
    PAMI.periodicFrequentPattern.basic.parallelPFPGrowth.parallelPFPGrowth : Parallel periodic-frequent patterns.

    Notes
    -----
    Let :math:`I` be a set of items and let a temporal database :math:`TDB` be a list of transactions
    :math:`(ts, Y)` with a timestamp :math:`ts` and :math:`Y \subseteq I`. Let :math:`TS^X = (ts_1, \ldots, ts_m)` be the
    ordered timestamps of the transactions that contain a pattern :math:`X`. The inter-arrival times of :math:`X` are
    :math:`iat_k = ts_{k+1} - ts_k` for :math:`1 \leq k < m`, and the periodic support of :math:`X` is
    :math:`PS(X) = |\{k : iat_k \leq maxPer\}|`, the number of periodic occurrences. :math:`X` is a partial periodic
    pattern if :math:`PS(X) \geq minPS`. Unlike the periodicity of a periodic-frequent pattern, a long gap only costs one
    periodic occurrence instead of disqualifying the pattern, and the gaps before the first and after the last
    occurrence are not counted. The periodic support is anti-monotone, so that a pattern whose periodic support is below
    minPS is never extended.

    In the running example (timestamps 1, 2, 3, 4 and 6) with period = 2, bread has the inter-arrival times 1, 1, 1 and 2
    (:math:`PS = 4`), milk has 1, 2 and 2 (:math:`PS = 3`), butter has 1 and 3 (:math:`PS = 1`), and {bread, milk} has
    :math:`PS = 3`.

    A 3P-tree is a prefix tree whose root is empty and whose every other node stores an item and the timestamps of
    the transactions that end at it. The algorithm needs PySpark and Java; when no SparkContext is active, one is
    started and stopped by :meth:`mine`. The Python workers must be able to import PAMI.

    The old docstring credits the program as "written by me under the supervision of Professor Rage Uday Kiran"
    without naming the author.

    How it works
    ------------
    parallel3PGrowth distributes the pattern growth of 3P-growth over the partitions of a Spark resilient
    distributed dataset (RDD): every partition receives the conditional transactions of the items for which it is
    responsible, builds a local 3P-tree and mines it independently. The algorithm has the following steps.

    1. *Partial periodic items.* A map-reduce pass emits the pair (item, timestamp) for every item of every
       transaction, concatenates the timestamps of every item and computes its periodic support from the sorted
       list. The items whose periodic support reaches minPS are collected on the driver and ranked in descending
       order of periodic support.
    2. *Conditional transactions.* Every transaction is reduced to the ranks of its partial periodic items, in
       ascending order. Scanning it from its last item, the item of rank :math:`r` is assigned to the partition
       :math:`r \bmod p`, where :math:`p` is the number of partitions, and the first time a partition is met the
       prefix of the transaction that ends at that item is sent to it with the timestamp; a transaction is thus
       sent at most once to every partition.
    3. *Local trees.* Every partition inserts its conditional transactions into a 3P-tree whose last node of every
       path stores the timestamps (``aggregateByKey``), and the partial trees of a partition are merged.
    4. *Local pattern growth.* Every partition processes the items of its tree in ascending order of periodic
       support, but outputs and extends only the items for which it is responsible. For such an item :math:`x`, the
       prefix paths of its nodes form the conditional pattern base, the items whose periodic support together with
       the pattern is below minPS are removed, and the conditional tree is mined recursively, as in 3P-growth. After
       every item, responsible or not, the timestamps of its nodes are appended to their parents and the nodes are
       deleted.
    5. *Output.* The patterns of all partitions are collected on the driver; their items are joined by a tab.

    *Correctness.* The prefix that a transaction sends to the partition of the item of rank :math:`r` is the longest
    prefix that ends at an item of that partition, so that it contains :math:`r` and every item of smaller rank, that
    is, every item by which 3P-growth can extend a pattern that ends with :math:`r`. The local tree of a partition
    therefore holds the complete conditional database of every item for which it is responsible, and every pattern
    is produced by exactly one partition. Pruning by minPS is safe, since the periodic support is anti-monotone.

    *Running example* (the database of the Examples, minPS = 2, maxPer = 2, one partition). The first pass gives
    bread :math:`PS = 4` and milk :math:`PS = 3`, of ranks 0 and 1, whereas butter (:math:`PS = 1`) and jam
    (:math:`PS = 0`) are removed. The single partition receives every reduced transaction, and its tree is the path
    bread, milk, whose node of milk stores 1, 2, 4 and 6 and whose node of bread stores 3. Milk yields {milk} (3),
    and its base {(bread): (1, 2, 4, 6)} yields {milk, bread} (3); after the removal of milk, bread yields {bread} (4).
    :meth:`getNumberOfCandidates` returns 5: the four items of the first pass and {milk, bread}. These numbers
    were obtained by running the module on Spark in local mode, and the patterns equal the output of
    :class:`PPPGrowth`.

    *Candidates.* Every item of the database is a candidate of the first pass, and every item :math:`y` of the
    conditional pattern base of a pattern :math:`P`, whose periodic support together with :math:`P` is computed and
    compared with minPS, is the candidate :math:`P \cup \{y\}`. Every partition returns its number of candidates
    with its patterns, so that :meth:`getNumberOfCandidates` does not depend on ``keepCandidates`` or on Spark's
    scheduling. The trees of this class order the items by decreasing periodic support, whereas those of
    :class:`PPPGrowth` order them by decreasing support (number of occurrences); the conditional pattern bases, and
    hence the two counts, therefore differ for some databases, although the patterns are the same.

    References
    ----------
    .. [1] C. Saideep, R. U. Kiran, K. Zettsu, C.-W. Wu, P. K. Reddy, M. Toyoda and M. Kitsuregawa, "Parallel
       mining of partial periodic itemsets in big data," in *Proc. IEA/AIE*, LNCS, 2020, pp. 807-819.
       https://doi.org/10.1007/978-3-030-55789-8_69
    .. [2] R. U. Kiran, H. Shang, M. Toyoda and M. Kitsuregawa, "Discovering partial periodic itemsets in temporal
       databases," in *Proc. SSDBM*, 2017, article 30, pp. 1-6. https://doi.org/10.1145/3085504.3085535

    Examples
    --------
    >>> with open("temporalDatabase.txt", "w") as f:
    ...     _ = f.write("1\tbread\tmilk\n2\tbread\tbutter\tmilk\n3\tbread\tbutter\n"
    ...                 "4\tbread\tmilk\tjam\n6\tbread\tbutter\tmilk\n")
    >>> from PAMI.partialPeriodicPattern.pyspark.parallel3PGrowth import parallel3PGrowth
    >>> miner = parallel3PGrowth("temporalDatabase.txt", minPS=2, maxPer=2)
    >>> miner.mine()  # doctest: +SKIP
    Partial Periodic Patterns were generated successfully using parallel3PGrowth algorithm
    >>> for pattern, value in sorted(miner.getPatterns().items()):  # doctest: +SKIP
    ...     print(repr(pattern), value)
    'bread' 4
    'milk' 3
    'milk\tbread' 3

    The data frame has the columns ``Patterns`` and ``periodicSupport``.

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.partialPeriodicPattern.pyspark.parallel3PGrowth inputFile outputFile minPS maxPer [numWorkers [sep]]
    """

    _periodicSupport = float()
    _period = float()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = 0
    _maxTS = 0
    _dbSize = 0

    numPartitions = 5

    @_renamedParameters('period')
    def __init__(self, iFile, minPS, maxPer, numWorkers=1, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        self._rankdup = {}
        super().__init__(iFile, minPS, maxPer, numWorkers, sep)
        # the input is read into numWorkers partitions (setPartitions changes it)
        self.numPartitions = int(numWorkers)
        # the thresholds as the user gave them: mine() converts them anew in every run
        self._minPSInput = minPS
        self._periodInput = maxPer

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):
        """Mine the complete set of partial periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of partial periodic patterns from the input database.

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
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minPS is None:
            raise Exception("Please enter the Minimum Period-Support")

        self._finalPatterns = {}
        APP_NAME = "parallel3PGrowth"
        # The database may be a local file or a file of HDFS or of an object store (s3a://, abfss://, gs://, ...);
        # see PAMI/_sparkStorage.py. The master is local[*] unless one is configured (spark-submit).
        self._iFile = _storage.normalize(self._iFile)
        sc, createdContext = _storage.sparkContext(APP_NAME, self.numPartitions, [self._iFile])

        self._startTime = _ab._time.time()

        sep = self._sep
        # a pattern is a set of items, so an item repeated within a transaction counts once
        data = sc.textFile(self._iFile, self.numPartitions).map(lambda x: [y for y in x.strip().split(sep) if y]) \
            .filter(lambda x: len(x) > 0).map(lambda x: [x[0], *dict.fromkeys(x[1:])])
        # a proportion (0.01 or "0.01") of minPS is a proportion of the number of transactions, and one of period a
        # proportion of the largest timestamp (the time span of the database), as in PPPGrowth
        if self._isProportion(self._periodInput):
            self._maxTS = data.map(lambda x: int(x[0])).max()
        if self._isProportion(self._minPSInput):
            self._dbSize = data.count()
        self._period = self._convert(self._periodInput, self._maxTS)
        self._minPS = self._convert(self._minPSInput, self._dbSize)
        # self.numPartitions = data.getNumPartitions()
        # numPartitions = 50
        freqItems, RecItems = self.getFrequentItems(data)
        # print(RecItems)

        trans = self.getFrequentItemsets(data, freqItems, self._period, self._minPS, dict(RecItems))
        a, self._minedPatterns = self._minedPatterns, None

        # print(type(a))
        for k, v in a:
            string = "\t".join(k)
            # print(string,":",v)
            self._finalPatterns[string] = v

        # print(self._finalPatterns)
        #     print(k,":",v)
        # trans.saveAsTextFile('temp')
        self._endTime = _ab._time.time()
        if createdContext:
            sc.stop()

        # self._creatingItemSets()
        # generatedItems, pfList = self._partialPeriodicOneItem()
        # _minPS, _period, _lno = self._minPS, self._period, len(self._Database)
        # updatedTransactions = self._updateTransactions(generatedItems)
        # for x, y in self._rank.items():
        #     self._rankdup[y] = x
        # info = {self._rank[k]: v for k, v in generatedItems.items()}
        # Tree = self._buildTree(updatedTransactions, info)
        # patterns = Tree._generatePatterns([])
        # self._finalPatterns = {}
        # for i in patterns:
        #     s = self._savePeriodic(i[0])
        #     self._finalPatterns[s] = i[1]
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Partial Periodic Patterns were generated successfully using parallel3PGrowth algorithm ")

    @staticmethod
    def _isProportion(value):
        """True when the value is a proportion (a float, or a string with a decimal point)."""
        return type(value) is float or (type(value) is str and '.' in value)

    def _convert(self, value, size):
        """
        To convert the given user specified value

        :param value: user specified value
        :param size: the quantity of which a proportion is taken (number of transactions or largest timestamp)
        :return: converted value
        """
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

    def _condTrans(self,cond_pat,cond_tids):
        """
        returns the condition pattern

        :param cond_pat : list
                condition pattern
        :param cond_tids : list
                condition tids

        :return: list
                returns the list of patterns
        """
        pat=[]
        tids=[]
        data1={}
        # print(cond_pat,cond_tids)
        for i in range(len(cond_pat)):
            for j in cond_pat[i]:
                if j in data1:
                    data1[j]=data1[j]+cond_tids[i]
                else:
                    data1[j]=cond_tids[i]

        up_dict={}
        for m in data1:
            up_dict[m]=self.getps(data1[m])
        up_dict={k: v for k,v in up_dict.items() if v>=self._minPS}
        count=0
        for p in cond_pat:
            p1=[v for v in p if v in up_dict]
            trans=sorted(p1, key= lambda x: (up_dict.get(x),-x), reverse=True)
            if len(trans)>0:
                pat.append(trans)
                tids.append(cond_tids[count])
            count+=1
        return pat,tids,up_dict

    cond_trans = _deprecatedMethod('_condTrans', 'cond_trans')

    def getps(self,tid_list):
        """Return the periodic support of a pattern from the timestamps of its occurrences.

        Parameters
        ----------
        tid_list : list of int
            Timestamps of the transactions that contain the pattern.

        Returns
        -------
        int
            The number of gaps between consecutive occurrences that are at most the period.
        """
        tid_list.sort()
        tids=tid_list
        cur=tids[0]
        pf=0
        for i in range(1,len(tids)):
            if tids[i]-cur<=self._period:
                pf+=1
            cur=tids[i]
        return pf


    def getPF(self,tid_list):
        """
        returns the periodic support

        :param tid_list : list.
                list of tids

        :return: int
                returns the periodic support
        """
        tid_list.sort()
        tids=tid_list
        cur=tids[0]
        pf=0
        for i in range(1,len(tids)):
            if tids[i]-cur<=self._period:
                pf+=1
            cur=tids[i]
        return pf

    def getFrequentItems(self,data):
        """
        returns the frequent items

        :param data : list
                list of transactions

        :return: list
                returns the list of frequent items
        """
        
        # t1 = time.time()
        singleItems = data.flatMap(lambda x: [(y,[int(x[0])]) for y in x[1:]])
        # every item of the database is a candidate: its periodic support is computed and compared with minPS
        allItems=singleItems.reduceByKey(lambda x,y: x + y).map(lambda c :(c[0],self.getPF(c[1])))
        minPS=self._minPS
        if self.keepCandidates:
            RecItems=allItems.collect()
            self._recordCandidates((item,) for item,_ in RecItems)
            RecItems=[c for c in RecItems if c[1]>=minPS]
        else:
            RecItems=[]
            for item,value in allItems.mapPartitions(lambda it: _keptAndCount(it,minPS)).collect():
                if item is None:
                    self._countCandidates(value)
                else:
                    RecItems.append((item,value))
        # RecItems=itemsWtTids.filter(lambda c : getPF(c[1])>=minPS)
        RecItemSorted=[x for (x,y) in sorted(RecItems,key=lambda x : -x[1])]
        # t2 = time.time()
        # print ("size one", t2-t1)
        return RecItemSorted, RecItems

    def getFrequentItemsets(self,data,perFreqItems,per,minPS, PSinfo):
        """
        returns the frequent itemsets

        :param data : list.
                list of transactions
        :param perFreqItems : list.
                list of frequent items
        :param per : int
                period
        :param minPS : int
                minimum periodic support
        :param PSinfo : dict
                dictionary to store the information

        :return: list
                returns the list of frequent itemsets

        """
        # t1 = time.time()
        rank = dict([(index, item) for (item,index) in enumerate(perFreqItems)]) 
        numPartitions = data.getNumPartitions()
        workByPartition = data.flatMap(lambda basket:self.genCondTransactions(basket[0], basket[1:],rank,numPartitions))
        # emptyTree =ppp.Tree()
        c=0
        inf={}
        # print(rank)
        # print(PSinfo)
        #v=len(perFreqItems)
        for i in rank:
            inf[rank[i]]=PSinfo[i]
            c+=1
        # print(inf)
        emptyTree = Tree()

        emptyTree.info=inf    
        emptyTree.period=per
        emptyTree.minPS=minPS
        forest = workByPartition.aggregateByKey(emptyTree,lambda tree,transaction: tree.addTransaction(transaction[1:], transaction[0]),lambda tree1,tree2: tree1.merge(tree2))
        keep=self.keepCandidates
        mined = forest.flatMap(lambda partId_bonsai: _minePartition(partId_bonsai,perFreqItems,numPartitions,keep))
        # the patterns and, in the records ('N', count, candidates), the candidates of the partitions
        self._minedPatterns=[]
        store=self._candidatePatterns
        for record in mined.collect():
            if record[0]=='N':
                store.count+=record[1]
                if store.patterns is not None:
                    for c in record[2]:
                        store.patterns.setdefault(c,None)
            else:
                self._minedPatterns.append((record[1],record[2]))
        itemsets = mined.filter(lambda record: record[0]=='P').map(lambda record: (record[1],record[2]))
        return itemsets
    
    def genCondTransactions(self,tid,basket, rank, nPartitions):
        """
        returns the conditional transactions

        :param tid : int
                tid of the transaction
        :param basket : list.
                list of items
        :param rank : dict
                dictionary to store the rank
        :param nPartitions : int
                number of partitions

        :return: list
                returns the list of conditional transactions
        
        """
        #translate into new id's using rank
        filtered = [rank[x] for x in basket if x in rank.keys()]
        #sort basket in ascending rank
        filtered = sorted(filtered)
        output = {}
        pc=0
        for i in range(len(filtered)-1, -1, -1):
            item = filtered[i]
            partition = self.getPartitionId(item, nPartitions)
            if partition not in output.keys():
                output[partition] = [int(tid)]+filtered[:i+1]
                pc+=1
                if pc==nPartitions:
                    break
        return [x for x in output.items()]

    def getPartitionId(self,key, nPartitions):
        return key % nPartitions
    
    def getMemoryUSS(self):
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """

        return self._memoryUSS

    def getMemoryRSS(self):
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """

        return self._memoryRSS

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self._endTime - self._startTime

    def getPatternsAsDataFrame(self):
        """Return the partial periodic patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the key of :meth:`getPatterns` with the tabs replaced by spaces) and
            ``periodicSupport``; without patterns the data frame is empty:

            * ``periodicSupport`` (int) -- periodic support of the pattern
        """

        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' ').strip(), b])
        return _ab._pd.DataFrame(data, columns=['Patterns', 'periodicSupport'])

    def save(self, outFile, fileFormat="csv"):
        """Write the partial periodic patterns to a file.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        fileFormat : str, default='csv'
            Format of the output file: ``'csv'``, ``'tsv'``, ``'txt'``, ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` or ``'xlsx'``.
        """
        if _storage.isRemote(outFile):
            # a file of HDFS or of an object store (s3a://, abfss://, gs://, ...): written here, then moved there
            _storage.saveRemote(lambda name: self.save(name, fileFormat), outFile, "parallel3PGrowth")
            self._oFile = _storage.normalize(outFile)
            return
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        self._oFile = outFile
        writer = open(self._oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s1 = x.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the partial periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the periodic support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of partial periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Partial Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())

    def setPartitions(self,nums):
        self.numPartitions = nums

def cond_trans(cond_pat,cond_tids,period,minPS,tested=None):
    """
    returns the condition pattern

    :param cond_pat : list
            condition pattern
    :param cond_tids : list
            condition tids
    :param period : int or float
            maximum time between two occurrences that counts as periodic
    :param minPS : int or float
            minimum periodic support
    :param tested : list or None
            if a list, the items whose periodic supports are computed (the candidates) are appended to it

    """
    
    pat=[]
    tids=[]
    data1={}
    # print(cond_pat,cond_tids)
    for i in range(len(cond_pat)):
        for j in cond_pat[i]:
            if j in data1:
                data1[j]=data1[j]+cond_tids[i]
            else:
                data1[j]=cond_tids[i]

    up_dict={}
    for m in data1:
        up_dict[m]=getps(data1[m],period)
    if tested is not None:
        tested.extend(up_dict)
    up_dict={k: v for k,v in up_dict.items() if v>=minPS}
    count=0
    for p in cond_pat:
        p1=[v for v in p if v in up_dict]
        trans=sorted(p1, key= lambda x: (up_dict.get(x),-x), reverse=True)
        if len(trans)>0:
            pat.append(trans)
            tids.append(cond_tids[count])
        count+=1
    return pat,tids,up_dict

def _minePartition(partId_bonsai,perFreqItems,numPartitions,keep):
    """
    Mines the local tree of one partition for the items that the partition is responsible for (rank modulo the
    number of partitions). Produces ('P', pattern, periodic support) for every pattern, then
    ('N', number of candidates, candidates), where the candidates are kept only if keep is True.
    """
    partId,tree=partId_bonsai
    tally=[0,[] if keep else None]
    for pattern,value in tree.generatePatterns([],perFreqItems,lambda x: x % numPartitions == partId,tally=tally):
        yield 'P',pattern,value
    yield 'N',tally[0],tally[1] or ()

def getps(tid_list,period):
    """
    
    returns the periodic support

    :param tid_list : list.
            list of tids
    :param period : int or float
            maximum time between two occurrences that counts as periodic

    """
    tid_list.sort()
    tids=tid_list
    cur=tids[0]
    pf=0
    for i in range(1,len(tids)):
        if tids[i]-cur<=period:
            pf+=1
        cur=tids[i]
    return pf


def getPF(tid_list,period):
    return getps(tid_list,period)

if __name__ == "__main__":
    # Spark pickles the methods of a class of __main__ by value, together with the globals of this module, which
    # fails; the class imported under its module name is pickled by reference
    from PAMI.partialPeriodicPattern.pyspark.parallel3PGrowth import parallel3PGrowth
    _ap = str()
    if len(_sys.argv) in (5, 6, 7):
        if len(_sys.argv) == 7:
            _ap = parallel3PGrowth(_sys.argv[1], _sys.argv[3], _sys.argv[4], _sys.argv[5], _sys.argv[6])
        elif len(_sys.argv) == 6:
            _ap = parallel3PGrowth(_sys.argv[1], _sys.argv[3], _sys.argv[4], _sys.argv[5])
        else:
            _ap = parallel3PGrowth(_sys.argv[1], _sys.argv[3], _sys.argv[4])
        _ap.mine()
        print("Total number of Partial Periodic Patterns:", len(_ap.getPatterns()))
        _ap.save(_sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.partialPeriodicPattern.pyspark.parallel3PGrowth inputFile outputFile minPS maxPer"
              " [numWorkers [sep]]")
        _sys.exit(1)
