"""PPGrowth: partial periodic pattern mining in multiple time series.

The algorithm is implemented by the class :class:`PPGrowth`.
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
     

"""

import pandas as pd
from deprecated import deprecated
from PAMI.partialPeriodicPatternInMultipleTimeSeries import abstract as _ab
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


def _countCandidates(tree, pattern, items):
    """Count the items of a conditional database whose measures were computed and compared with the thresholds.

    Each item y is the candidate pattern + (y,); the candidates are kept, by item name, only on request.
    """
    store = tree._store
    if store is None:
        return
    store.count += len(items)
    if store.patterns is not None:
        names = tree._names
        prefix = tuple(names[x] for x in pattern)
        for item in items:
            store.patterns.setdefault(prefix + (names[item],), None)

class _Node(object):
    """
    A class used to represent the node of frequentPatternTree

    :Attributes:

        item : int or None
            Storing item of a node
        timeStamps : list
            To maintain the timestamps of a database at the end of the branch
        parent : node
            To maintain the parent of every node
        children : list
            To maintain the children of a node

    :Methods:

        addChild(itemName)
            Storing the children to their respective parent nodes
        """

    def __init__(self, item, children):
        """
        Initializing the Node class

        :param item: Storing the item of a node
        :type item: int or None
        :param children: To maintain the children of a node
        :type children: dict
        """

        self.item = item
        self.children = children
        self.parent = None
        self.timeStamps = []

    def addChild(self, node):
        """
        To add the children to a node

        :param node: parent node in the tree
        """

        self.children[node.item] = node
        node.parent = self


class _Tree(object):
    """
    A class used to represent the frequentPatternGrowth tree structure


    :Attributes:

        root : Node
            Represents the root node of the tree
        summaries : dictionary
            Storing the nodes with same item name
        info : dictionary
            Stores the support of the items


    :Methods:

        addTransactions(Database)
            Creating transaction as a branch in frequentPatternTree
        getConditionalPatterns(Node)
            Generates the conditional patterns from tree for specific node
        conditionalTransaction(prefixPaths,Support)
            Takes the prefixPath of a node and support at child of the path and extract the frequent patterns from
            prefixPaths and generates prefixPaths with items which are frequent
        remove(Node)
            Removes the node from tree once after generating all the patterns respective to the node
        generatePatterns(Node)
            Starts from the root node of the tree and mines the periodic-frequent patterns

        """

    def __init__(self):
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # the candidate store of the miner and the item name of each rank; the miner sets them
        self._store = None
        self._names = None
        # the thresholds of the miner; the miner sets them and every conditional tree takes them from its parent
        self._periodicSupport = None
        self._period = None

    def addTransaction(self, transaction, tid):
        """
        Adding a transaction into tree

            :param transaction: To represent the complete database
            :type transaction: list
            :param tid: To represent the timestamp of a database
            :type tid: list
            :return: pfp-growth tree
        """

        currentNode = self.root
        for i in range(len(transaction)):
            if transaction[i] not in currentNode.children:
                newNode = _Node(transaction[i], {})
                currentNode.addChild(newNode)
                if transaction[i] in self.summaries:
                    self.summaries[transaction[i]].append(newNode)
                else:
                    self.summaries[transaction[i]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i]]
        currentNode.timeStamps = currentNode.timeStamps + tid

    def getConditionalPatterns(self, alpha, pattern=()):
        """
        Generates all the conditional patterns of a respective node

        :param alpha: To represent a Node in the tree
        :type alpha: Node
        :return: A tuple consisting of finalPatterns, conditional pattern base and information
        """
        finalPatterns = []
        finalSets = []
        for i in self.summaries[alpha]:
            set1 = i.timeStamps
            set2 = []
            while i.parent.item is not None:
                set2.append(i.parent.item)
                i = i.parent
            if len(set2) > 0:
                set2.reverse()
                finalPatterns.append(set2)
                finalSets.append(set1)
        finalPatterns, finalSets, info = self.conditionalDatabases(finalPatterns, finalSets, pattern)
        return finalPatterns, finalSets, info

    @staticmethod
    def generateTimeStamps(node):
        """
        To get the timestamps of a node

        :param node: A node in the tree
        :return: Timestamps of a node
        """

        finalTimeStamps = node.timeStamps
        return finalTimeStamps

    def removeNode(self, nodeValue):
        """
        Removing the node from tree

        :param nodeValue: To represent a node in the tree
        :type nodeValue: node
        :return: Tree with their nodes updated with timestamps
        """

        for i in self.summaries[nodeValue]:
            i.parent.timeStamps = i.parent.timeStamps + i.timeStamps
            del i.parent.children[nodeValue]

    def getTimeStamps(self, alpha):
        """
        To get all the timestamps of the nodes which share same item name

        :param alpha: Node in a tree
        :return: Timestamps of a  node
        """
        temporary = []
        for i in self.summaries[alpha]:
            temporary += i.timeStamps
        return temporary

    @staticmethod
    def getSupportAndPeriod(timeStamps, period):
        """
        To calculate the periodicity and support

        :param timeStamps: Timestamps of an item set
        :param period: the period: a gap of at most period between two consecutive timestamps is periodic
        :return: support, periodicity
        """

        # partial periodic model (Saideep et al., ICDMW 2019): the periodic support is the number of gaps
        # between consecutive timestamps of the pattern that are at most period; every row is one transaction,
        # so two rows sharing a timestamp give a gap of 0
        timeStamps.sort()
        sup = 0
        for j in range(1, len(timeStamps)):
            if timeStamps[j] - timeStamps[j - 1] <= period:
                sup += 1
        return [sup]

    def conditionalDatabases(self, conditionalPatterns, conditionalTimeStamps, pattern=()):
        """
        It generates the conditional patterns with periodic-frequent items

        :param conditionalPatterns: conditionalPatterns generated from conditionPattern method of a respective node
        :type conditionalPatterns: list
        :param conditionalTimeStamps: Represents the timestamps of a conditional patterns of a node
        :type conditionalTimeStamps: list
        :returns: Returns conditional transactions by removing non-periodic and non-frequent items
        """

        pat = []
        timeStamps = []
        data1 = {}
        for i in range(len(conditionalPatterns)):
            for j in conditionalPatterns[i]:
                if j in data1:
                    data1[j] = data1[j] + conditionalTimeStamps[i]
                else:
                    data1[j] = conditionalTimeStamps[i]
        updatedDictionary = {}
        for m in data1:
            updatedDictionary[m] = self.getSupportAndPeriod(data1[m], self._period)
        _countCandidates(self, pattern, data1)
        updatedDictionary = {k: v for k, v in updatedDictionary.items() if v[0] >= self._periodicSupport}
        count = 0
        for p in conditionalPatterns:
            p1 = [v for v in p if v in updatedDictionary]
            trans = sorted(p1, key=lambda x: (updatedDictionary.get(x)[0], -x), reverse=True)
            if len(trans) > 0:
                pat.append(trans)
                timeStamps.append(conditionalTimeStamps[count])
            count += 1
        return pat, timeStamps, updatedDictionary

    def generatePatterns(self, prefix):
        """
        Generates the patterns

        :param prefix: Forms the combination of items
        :type prefix: list
        :returns: yields patterns with their support and periodicity
        """

        for i in sorted(self.summaries, key=lambda x: (self.info.get(x)[0], -x)):
            pattern = prefix[:]
            pattern.append(i)
            yield pattern, self.info[i]
            patterns, timeStamps, info = self.getConditionalPatterns(i, pattern=pattern)
            conditionalTree = _Tree()
            conditionalTree._store, conditionalTree._names = self._store, self._names
            conditionalTree._periodicSupport, conditionalTree._period = self._periodicSupport, self._period
            conditionalTree.info = info.copy()
            for pat in range(len(patterns)):
                conditionalTree.addTransaction(patterns[pat], timeStamps[pat])
            if len(patterns) > 0:
                for q in conditionalTree.generatePatterns(pattern):
                    yield q
            self.removeNode(i)


from PAMI._candidatePatterns import CandidatePatternsMixin


class PPGrowth(CandidatePatternsMixin, _ab._partialPeriodicPatterns):
    r"""Partial periodic pattern mining in multiple time series with the PP-growth algorithm.

    PP-growth [1]_ discovers the complete set of partial periodic patterns in multiple, possibly irregular, time
    series. The time series are given as a temporal database in which the transaction of a timestamp holds the
    events of all series observed at that time. A pattern is partial periodic if the number of its inter-arrival
    times that are at most the period reaches the periodic support, so that irregular gaps are tolerated. PP-growth
    compresses the database into a prefix tree and grows the patterns from conditional trees.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame with the columns ``TS`` (int timestamps)
        and ``Transactions`` (lists of items). In a text file every line is one transaction,
        ``timestamp<sep>item<sep>item...``, with an integer timestamp; several lines may share a timestamp. Lines
        need not be sorted by timestamp. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx)
        is detected from its extension; any other extension is read as text.
    minPS : int, float or str
        Minimum periodic support (minPS). An int is used as it is, and a float is multiplied by the number of
        transactions (lines) of the database. A str is read as a float if it contains a decimal point and as an int
        otherwise.
    maxPer : int, float or str
        Period (per), in units of the timestamps. An int is used as it is, and a float is multiplied by the number
        of transactions (lines) of the database, not by the largest timestamp. A str is read as a float if it
        contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("PPGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``periodicSupport`` (use ``minPS``) and ``period`` (use ``maxPer``). They are
       still accepted, with a DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    GPFgrowth : Partial periodic-frequent patterns with a periodic-ratio.
    PFPGrowth : Periodic-frequent patterns over the whole database.

    Notes
    -----
    Let :math:`I` be a set of items. A temporal database :math:`TDB` is a list of transactions
    :math:`t_k = (ts_k, Y_k)`, where :math:`ts_k` is an integer timestamp and :math:`Y_k \subseteq I`; several
    transactions may share a timestamp. The ts-list :math:`TS^X = (ts^X_1, \ldots, ts^X_m)` of a pattern
    :math:`X \subseteq I` is the list of the timestamps of the transactions that contain :math:`X`, in increasing
    order and with repetition, and the support of :math:`X` is :math:`sup(X) = m`. The inter-arrival times of
    :math:`X` are :math:`ts^X_k - ts^X_{k-1}` for :math:`1 < k \leq m`; two transactions with the same timestamp
    give an inter-arrival time of 0. The periodic support :math:`ps(X)` is the number of inter-arrival times that
    are at most the user-specified period :math:`per`, and :math:`X` is a partial periodic pattern if
    :math:`ps(X) \geq minPS`. The periodic support is anti-monotone, which bounds the search space.

    The prefix tree of PP-growth is an FP-tree whose nodes store, instead of a count, the timestamps of the
    transactions whose path ends at the node. A candidate is a pattern whose periodic support the algorithm computes
    and compares with minPS.

    The running example of the temporal families is the five transactions of the frequent-pattern miners with the
    timestamps 1, 2, 3, 5 and 6, so that timestamp 4 is empty. With per = 1, bread (timestamps 1, 2, 3, 5, 6) has
    the inter-arrival times 1, 1, 2, 1, so that :math:`ps(bread) = 3`.

    The complete program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    PP-growth adapts the pattern growth of FP-growth to the periodic support: the nodes of the prefix tree keep
    timestamps, from which the inter-arrival times, and hence the periodic support, of every extension are computed.
    The algorithm has the following steps.

    1. *Periodic support of the items.* The items are renumbered in the order of their first occurrence, and one
       scan collects the ts-list of every item and computes its periodic support by counting the inter-arrival times
       that are at most per. The items with :math:`ps < minPS` are removed, and the remaining items are ranked in
       decreasing order of periodic support (ties in decreasing order of their number).
    2. *Construction of the prefix tree.* Every transaction, reduced to its partial periodic items and sorted by
       rank, is inserted as a path from the root, and its timestamp is appended to the last node of the path. A
       header table lists the nodes of every item.
    3. *Pattern growth.* The items of the tree of a suffix :math:`S` (initially empty) are processed in increasing
       order of periodic support, so that the item processed first is a leaf of every path. For an item :math:`x`,
       the pattern :math:`\{x\} \cup S` is output with its periodic support. The prefix paths of the nodes of
       :math:`x`, each with the timestamps of its node, form the conditional pattern base; the timestamps of the
       paths that contain an item :math:`y` form the ts-list of :math:`\{x, y\} \cup S`, whose periodic support is
       computed. The items below minPS are removed, and the remaining paths, sorted by decreasing local periodic
       support, form the conditional tree of :math:`\{x\} \cup S`, which is mined recursively.
    4. *Removal of a processed item.* After :math:`x` is processed, its nodes are deleted and their timestamps are
       appended to those of their parents, so that the next item again collects the timestamps of all the
       transactions that contain it.
    5. *Termination.* A branch ends when its conditional pattern base is empty, and the patterns, decoded into item
       names, are returned by :meth:`getPatterns` with their periodic support.

    *Pruning.* If :math:`X \subseteq Y`, then :math:`TS^Y` is a sub-list of :math:`TS^X`. Removing one timestamp
    from a ts-list replaces two inter-arrival times by their sum; the sum exceeds per whenever one of them does, so
    that the number of inter-arrival times at most per never increases. Hence :math:`ps(Y) \leq ps(X)`, and no
    superset of a pattern below minPS is a partial periodic pattern, which justifies the removal of such items at
    every level.

    *Candidates.* :meth:`getNumberOfCandidates` counts the items tested in step 1 and every extension whose
    periodic support is computed in a conditional pattern base of step 3.

    *Running example* (the database of the Examples, minPS = 2, per = 1). The items are numbered bread 0, milk 1,
    butter 2 and jam 3; their periodic supports are 3, 2, 1 and 0, so butter and jam are removed. The prefix tree
    has the path bread, milk, whose last node holds the timestamps 1, 2, 5 and 6, and the node bread with the
    timestamp 3. Milk is processed first: its conditional pattern base {(bread): 1, 2, 5, 6} gives (milk, bread) the
    inter-arrival times 1, 3 and 1, so that its periodic support is 2. After milk is removed, the node bread holds
    all five timestamps, and bread is output with the periodic support 3. Three patterns are found, and
    :meth:`getNumberOfCandidates` returns 5 (the four items and (milk, bread)).

    References
    ----------
    .. [1] C. Saideep, R. U. Kiran, K. Zettsu, P. Fournier-Viger, M. Kitsuregawa and P. K. Reddy, "Discovering periodic
       patterns in irregular time series," in *Proc. ICDM Workshops (ICDMW)*, 2019, pp. 1020-1028.
       https://doi.org/10.1109/ICDMW.2019.00147

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 5, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.partialPeriodicPatternInMultipleTimeSeries.PPGrowth import PPGrowth
    >>> miner = PPGrowth(db, minPS=2, maxPer=1)
    >>> miner.mine()
    Periodic Frequent patterns were generated successfully using PPGrowth algorithm
    >>> for pattern, ps in sorted(miner.getPatterns().items()):
    ...     print(pattern.split(), ps)
    ['bread'] 3
    ['milk'] 2
    ['milk', 'bread'] 2

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns`` and
    ``minPS``:

    >>> miner.save("partialPeriodicPatterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (3, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minPS`` and ``maxPer`` and writes
    the patterns to ``outputFile``; the optional ``sep`` is the separator of a line:

    .. code-block:: console

       $ python -m PAMI.partialPeriodicPatternInMultipleTimeSeries.PPGrowth inputFile outputFile periodicSupport period [sep]
    """
    _startTime = float()
    _endTime = float()
    _periodicSupport = str()
    _period = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = 0

    @_renamedParameters('periodicSupport', 'period')
    def __init__(self, iFile, minPS, maxPer, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        self._rankedUp = {}
        super().__init__(iFile, minPS, maxPer, sep)

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, (str, _ab._pd.DataFrame)):
            if isinstance(self._iFile, str) and _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._Database.append(temp)
            else:
                try:
                    _dbIO.checkColumns(self._iFile, type(self).__name__, 'temporal', cells=True)
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            self._Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _periodicFrequentOneItem(self):
        """
        Calculates the support of each item in the database and assign ranks to the items
        by decreasing support and returns the frequent items list

        :returns: return the one-length periodic frequent patterns
        """
        timeStamps = {}
        for tr in self._Database:
            for item in dict.fromkeys(tr[1:]):
                timeStamps.setdefault(item, []).append(int(tr[0]))
        self._recordCandidates((self._changeDic[item],) for item in timeStamps)
        data = {k: _Tree.getSupportAndPeriod(v, self._period) for k, v in timeStamps.items()}
        data = {k: v for k, v in data.items() if v[0] >= self._periodicSupport}
        pfList = [k for k, v in sorted(data.items(), key=lambda x: (x[1][0], x[0]), reverse=True)]
        self._rank = dict([(index, item) for (item, index) in enumerate(pfList)])
        return data, pfList

    def _updateDatabases(self, dict1):
        """
        Remove the items which are not frequent from database and updates the database with rank of items

        :param dict1: frequent items with support
        :type dict1: dictionary
        :return: Sorted and updated transactions
            """
        list1 = []
        for tr in self._Database:
            list2 = [int(tr[0])]
            for i in range(1, len(tr)):
                if tr[i] in dict1:
                    list2.append(self._rank[tr[i]])
            if len(list2) >= 2:
                basket = list2[1:]
                basket.sort()
                list2[1:] = basket[0:]
                list1.append(list2)
        return list1

    @staticmethod
    def _buildTree(data, info):
        """
        It takes the database and support of an each item and construct the main tree by setting root node as a null

        :param data: it represents the one Databases in database
        :type data: list
        :param info: it represents the support of each item
        :type info: dictionary
        :return: returns root node of tree
        """

        rootNode = _Tree()
        rootNode.info = info.copy()
        for i in range(len(data)):
            set1 = [data[i][0]]
            rootNode.addTransaction(data[i][1:], set1)
        return rootNode

    def _savePeriodic(self, itemSet,change):
        """
        To convert the ranks of items in to their original item names

        :param itemSet: frequent pattern
        :return: frequent pattern with original item names
        """
        t1 = str()
        for i in itemSet:
            t1 = str(t1) + change[(self._rankedUp[i])] + "\t"
        return t1

    def _convert(self, value):
        """
        To convert the given user specified value

        :param value: user specified value
        :return: converted value
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (len(self._Database) * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (len(self._Database) * value)
            else:
                value = int(value)
        return value

    def _convertNumber(self):
        """
        To convert the given number
        """
        changeDic={}
        rechangeDic={}
        newDatabase=[]
        count=0
        for i in self._Database:
            line=[int(i[0])]
            for j in i[1:]:
                if j not in changeDic:
                    changeDic[j]=count
                    rechangeDic[count]=j
                    line.append(count)
                    count=count+1
                else:
                    line.append(changeDic[j])
            newDatabase.append(line)
        self._Database=newDatabase
        return rechangeDic

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):
        """Mine the complete set of partial periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """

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
        self._startTime = _ab._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._periodicSupport is None:
            raise Exception("Please enter the Periodic Support")
        self._creatingItemSets()
        # a pattern is a set of items, so an item repeated within a transaction counts once
        self._Database = [[line[0], *dict.fromkeys(line[1:])] for line in self._Database if line]
        changeDic = self._convertNumber()
        self._changeDic = changeDic
        # convert from the user's inputs, so that a second mine() gives the same result; a threshold that no
        # pattern can reach (or an empty database) gives no patterns instead of an exception
        if not hasattr(self, '_periodicSupportInput'):
            self._periodicSupportInput, self._periodInput = self._periodicSupport, self._period
        self._periodicSupport = self._convert(self._periodicSupportInput)
        self._period = self._convert(self._periodInput)

        generatedItems, pfList = self._periodicFrequentOneItem()
        updatedDatabases = self._updateDatabases(generatedItems)
        self._rankedUp={y:x for x, y in self._rank.items()}
        info = {self._rank[k]: v for k, v in generatedItems.items()}
        Tree = self._buildTree(updatedDatabases, info)
        Tree._store = self._candidateStore()
        Tree._periodicSupport, Tree._period = self._periodicSupport, self._period
        Tree._names = {rank: changeDic[item] for rank, item in self._rankedUp.items()}
        patterns = Tree.generatePatterns([])

        self._finalPatterns = {}
        self._finalPatterns={self._savePeriodic(i[0],changeDic):i[1][0] for i in patterns}
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Periodic Frequent patterns were generated successfully using PPGrowth algorithm ")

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
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``periodicSupport``:

            * ``periodicSupport`` (int) -- periodic support of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' ').strip(), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'periodicSupport'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the partial periodic patterns to a file.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        fileFormat : str, default='csv'
            Format of the output file: ``'csv'``, ``'tsv'``, ``'txt'``, ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` or ``'xlsx'``.
        """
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
            Maps each pattern (str, the items of the pattern, each followed by a tab) to the periodicsupport of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of partial periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Partial Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    if len(_ab._sys.argv) in (5, 6):
        _ap = PPGrowth(_ab._sys.argv[1], *_ab._sys.argv[3:])
        _ap.mine()
        print("Total number of Partial Periodic Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.partialPeriodicPatternInMultipleTimeSeries.PPGrowth inputFile outputFile periodicSupport period [sep]")
        _ab._sys.exit(1)
