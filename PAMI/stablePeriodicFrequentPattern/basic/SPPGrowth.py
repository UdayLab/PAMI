"""SPPGrowth: stable periodic-frequent pattern mining in temporal databases.

The algorithm is implemented by the class :class:`SPPGrowth`.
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


from PAMI.stablePeriodicFrequentPattern.basic import abstract as _ab
from deprecated import deprecated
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


class _Node:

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

class _Tree:
    def __init__(self):
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # the candidate store of the miner and the item name of each rank; the miner sets them
        self._store = None
        self._names = None
        # the thresholds of the miner and the last timestamp of the database; the miner sets them and every
        # conditional tree takes them from its parent
        self._minSup = None
        self._maxPer = None
        self._maxLa = None
        self._last = None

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

    def getSupportAndPeriod(self, timeStamps):
        """
        To calculate the periodicity and support

        :param timeStamps: Timestamps of an item set
        :return: support, periodicity
        """
        previous = 0
        la = 0
        tsList = sorted(timeStamps)
        laList = []
        for ts in tsList:
            la = max(0, la + ts - previous - self._maxPer)
            laList.append(la)
            previous = ts
        la = max(0, la + self._last - previous - self._maxPer)
        laList.append(la)

        maxla = max(laList)
        return len(timeStamps), maxla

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
            updatedDictionary[m] = self.getSupportAndPeriod(data1[m])
        _countCandidates(self, pattern, data1)
        updatedDictionary = {k: v for k, v in updatedDictionary.items() if v[0] >= self._minSup and v[1] <= self._maxLa}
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
            conditionalTree._minSup, conditionalTree._maxPer = self._minSup, self._maxPer
            conditionalTree._maxLa, conditionalTree._last = self._maxLa, self._last
            conditionalTree.info = info.copy()
            for pat in range(len(patterns)):
                conditionalTree.addTransaction(patterns[pat], timeStamps[pat])
            if len(patterns) > 0:
                for q in conditionalTree.generatePatterns(pattern):
                    yield q
            self.removeNode(i)

from PAMI._candidatePatterns import CandidatePatternsMixin


class SPPGrowth(CandidatePatternsMixin, _ab._stablePeriodicFrequentPatterns):
    r"""Stable periodic-frequent pattern mining with the SPP-growth algorithm.

    SPP-growth [1]_ discovers the complete set of stable periodic-frequent patterns in a temporal database: the
    patterns whose support is at least minSup and whose lability, the accumulated excess of their periods over
    maxPer, never exceeds maxLa. It compresses the database into a prefix tree and grows the patterns from
    conditional trees, in the manner of FP-growth; SPPEclat [2]_ finds the same patterns by a depth-first search
    over tid-lists.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame with the columns ``TS`` (int timestamps)
        and ``Transactions`` (lists of items). In a text file every line is one transaction,
        ``timestamp<sep>item<sep>item...``, with an integer timestamp; several lines may share a timestamp. Lines
        need not be sorted by timestamp. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx)
        is detected from its extension; any other extension is read as text.
    minSup : int, float or str
        Minimum support (minSup). An int is used as it is, and a float is multiplied by the number of transactions
        (lines) of the database. A str is read as a float if it contains a decimal point and as an int otherwise.
    maxPer : int, float or str
        Maximum period (maxPer), in units of the timestamps. An int is used as it is, and a float is multiplied by
        the number of transactions (lines) of the database, not by the largest timestamp. A str is read as a float
        if it contains a decimal point and as an int otherwise.
    maxLa : int, float or str
        Maximum lability (maxLa), in units of the timestamps. An int is used as it is, and a float is multiplied by
        the number of transactions (lines) of the database, not by the largest timestamp. A str is read as a float
        if it contains a decimal point and as an int otherwise.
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
    SPPList : dict of str to list of int
        The stable periodic-frequent items found by the first scan of the last call of :meth:`mine`: every item is
        mapped to its support and its largest lability, in decreasing order of support.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("SPPGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``maxLa``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``inputFile`` (use ``iFile``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    SPPEclat : Depth-first search over tid-lists.
    TSPIN : The k stable periodic patterns of highest support.

    Notes
    -----
    Let :math:`I` be a set of items. A temporal database :math:`TDB` is a list of transactions
    :math:`t_k = (ts_k, Y_k)`, where :math:`ts_k` is an integer timestamp and :math:`Y_k \subseteq I`; several
    transactions may share a timestamp. The ts-list :math:`TS^X = (ts^X_1, \ldots, ts^X_m)` of a pattern
    :math:`X \subseteq I` is the list of the timestamps of the transactions that contain :math:`X`, in increasing
    order and with repetition, and the support of :math:`X` is :math:`sup(X) = m`.

    The periods of :math:`X` are :math:`per_1 = ts^X_1 - ts_{initial}`, :math:`per_k = ts^X_k - ts^X_{k-1}` for
    :math:`1 < k \leq m`, and :math:`per_{m+1} = ts_{final} - ts^X_m`, where :math:`ts_{initial} = 0` and
    :math:`ts_{final}` is the largest timestamp of the database; two transactions with the same timestamp give a
    period of 0. The lability of :math:`X` accumulates the excess of its periods over the user-specified maximum
    period: :math:`la_0 = 0` and :math:`la_k = \max(0, la_{k-1} + per_k - maxPer)`; the largest lability of
    :math:`X` is :math:`maxla(X) = \max_k la_k`. :math:`X` is stable if :math:`maxla(X) \leq maxLa`, so that a few
    long periods are tolerated as long as they are compensated by short ones, whereas the periodic-frequent model
    rejects any period above maxPer. Both support and the stability condition are anti-monotone, which bounds the
    search space.

    The running example of the temporal families is the five transactions of the frequent-pattern miners with the
    timestamps 1, 2, 3, 5 and 6, so that timestamp 4 is empty. With maxPer = 2, butter (timestamps 2, 3, 6) has the
    periods 2, 1, 3, 0 and the labilities 0, 0, 1, 0, so that :math:`maxla(butter) = 1`.

    The SPP-tree is a prefix tree whose root is empty and whose every other node stores an item; the last node of
    the path of a transaction (its tail node) stores the timestamps of the transactions that end there. The
    conditional pattern base of an item :math:`x` is the list of the prefix paths of the nodes of :math:`x`, each
    with the timestamps of its node.

    The complete program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    SPP-growth adapts FP-growth to the stable periodic-frequent model: the tree keeps timestamps instead of counts,
    so that both the support and the largest lability of a pattern are computed from its conditional pattern base.
    The algorithm has the following steps.

    1. *Preparation.* Every line is one transaction: empty lines are dropped, the repeated items of a line are
       removed, and the transactions are sorted by timestamp.
    2. *Stable periodic-frequent items.* One scan computes, for every item, its support and its largest lability
       incrementally from the timestamp of its previous occurrence, and closes the last period at the largest
       timestamp. The items whose support is below minSup or whose largest lability exceeds maxLa are removed,
       since every superset :math:`Y` of a pattern :math:`X` satisfies :math:`sup(Y) \leq sup(X)` and
       :math:`maxla(Y) \geq maxla(X)` (merging two consecutive periods never decreases the lability). The kept
       items, stored in :attr:`SPPList`, are ranked by decreasing support, ties in reverse order of name.
    3. *Construction of the SPP-tree.* Every transaction, reduced to the kept items and sorted by rank, is
       inserted as a path from the root, and its timestamp is appended to the tail node. A header table lists the
       nodes of every item.
    4. *Pattern growth.* The items of a tree are processed from the least frequent. For an item :math:`x` of the
       tree of a suffix :math:`S`, the pattern :math:`\{x\} \cup S` is output with its support and largest
       lability. The timestamps of an item :math:`y` in the conditional pattern base of :math:`x` are those of
       :math:`\{y, x\} \cup S`; the items whose support is below minSup or whose largest lability exceeds maxLa
       are removed, and the remaining paths form the conditional tree of :math:`\{x\} \cup S`, which is mined
       recursively. The nodes of :math:`x` are then removed from the tree, and their timestamps are moved to their
       parents, so that the tail-node invariant holds for the remaining items.
    5. *Termination.* A branch ends when a conditional pattern base has no item that passes both tests. The ranks
       are decoded into item names, and every pattern is returned by :meth:`getPatterns` with each item followed by a tab, the
       least frequent item first.

    *Invariant.* The timestamps stored in the subtree of a node are exactly those of the transactions of the
    (conditional) database whose prefix is the path from the root to the node; hence the timestamps of the nodes of
    an item are the ts-list of that item together with the suffix.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2, maxLa = 1). The first scan gives
    bread (support 5, maxla 0), milk (4, 1), butter (3, 1) and jam (1, 3), so jam is removed. The SPP-tree has the
    path bread, milk, butter, with the timestamps 1 and 5 at milk and 2 and 6 at butter, and a second branch bread,
    butter with the timestamp 3 at butter. The conditional pattern base of butter is {(bread, milk): 2, 6;
    (bread): 3}: bread has the timestamps 2, 3, 6 (support 3, maxla 1) and is kept, whereas milk has the timestamps
    2, 6 (support 2) and is removed, which yields (butter, bread). After the nodes of butter are removed, milk holds
    the timestamps 1, 2, 5, 6, and its conditional pattern base yields (milk, bread) with support 4 and maxla 1.
    Five patterns are found.

    References
    ----------
    .. [1] P. Fournier-Viger, P. Yang, J. C.-W. Lin and R. U. Kiran, "Discovering stable periodic-frequent patterns in
       transactional data," in *Proc. IEA/AIE*, LNCS, 2019, pp. 230-244.
       https://doi.org/10.1007/978-3-030-22999-3_21
    .. [2] H. N. Dao, P. Ravikumar, P. Likitha, B. V. V. Raj, R. U. Kiran, Y. Watanobe and I. Paik, "Towards efficient
       discovery of stable periodic patterns in big columnar temporal databases," in *Proc. IEA/AIE*, LNCS, vol.
       13343, 2022, pp. 831-843. https://doi.org/10.1007/978-3-031-08530-7_70

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 5, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.stablePeriodicFrequentPattern.basic.SPPGrowth import SPPGrowth
    >>> miner = SPPGrowth(db, minSup=3, maxPer=2, maxLa=1)
    >>> miner.mine()
    Stable Periodic Frequent patterns were generated successfully using SPPGrowth algorithm
    >>> for pattern, (support, la) in sorted(miner.getPatterns().items()):
    ...     print(pattern.split(), support, la)
    ['bread'] 5 0
    ['butter'] 3 1
    ['butter', 'bread'] 3 1
    ['milk'] 4 1
    ['milk', 'bread'] 4 1

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``,
    ``Support`` and ``Lability`` (the largest lability):

    >>> miner.save("stablePeriodicFrequentPatterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (5, 3)

    From a terminal, the program reads ``iFile``, mines it with ``minSup``, ``maxPer`` and ``maxLa`` and writes
    the patterns to ``outputFile``; the optional ``sep`` is the separator of a line:

    .. code-block:: console

       $ python -m PAMI.stablePeriodicFrequentPattern.basic.SPPGrowth inputFile outputFile minSup maxPer maxLa [sep]
    """
    _startTime = float()
    _endTime = float()
    _minSup = str()
    _maxPer = float()
    _maxLa = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = 0

    @_renamedParameters('inputFile')
    def __init__(self, iFile, minSup, maxPer, maxLa, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        self._rankedUp = {}
        self.SPPList = {}
        super().__init__(iFile, minSup, maxPer, maxLa, sep)
        self._iFile = iFile
        self._minSup = minSup
        self._maxPer = maxPer
        self._maxLa = maxLa
        self._minSupInput, self._maxPerInput, self._maxLaInput = minSup, maxPer, maxLa
        self._sep = sep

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
        # every line is one transaction: drop the empty lines and the repeated items of a line, and order the
        # transactions by timestamp (a stable sort keeps the order of the lines that share a timestamp)
        self._Database = [[row[0]] + list(dict.fromkeys(row[1:])) for row in self._Database if row]
        self._Database.sort(key=lambda row: int(row[0]))

    def _periodicFrequentOneItem(self):
        """
        Calculates the support of each item in the database and assign ranks to the items by decreasing support and returns the frequent items list

        :returns: return the one-length periodic frequent patterns
        """
        tidLast = {}
        la = {}
        self.SPPList = {}
        self._last = int(self._Database[-1][0]) if self._Database else 0
        for transaction in self._Database:
            ts = int(transaction[0])
            for item in transaction[1:]:
                if item not in self.SPPList:
                    la[item] = max(0, ts - self._maxPer)
                    self.SPPList[item] = [1, la[item]]
                else:
                    s = self.SPPList[item][0] + 1
                    la[item] = max(0, la[item] + ts - tidLast.get(item) - self._maxPer)
                    self.SPPList[item] = [s, max(la[item], self.SPPList[item][1])]
                tidLast[item] = ts
        for item in self.SPPList:
            la[item] = max(0, la[item] + self._last - tidLast[item] - self._maxPer)
            self.SPPList[item][1] = max(la[item], self.SPPList[item][1])
        self._recordCandidates((item,) for item in self.SPPList)
        self.SPPList = {k: v for k, v in self.SPPList.items() if v[0] >= self._minSup and v[1] <= self._maxLa}
        self.SPPList = {k: v for k, v in sorted(self.SPPList.items(), key=lambda x: x[1][0], reverse=True)}
        data = self.SPPList
        pfList = [k for k, v in sorted(data.items(), key=lambda x: (x[1][0], x[0]), reverse=True)]
        self._rank = dict([(index, item) for (item, index) in enumerate(pfList)])
        #print(len(pfList))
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
        It takes the database and support of each item and construct the main tree by setting root node as a null

        :param data: it represents the one Database in database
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

    def _savePeriodic(self, itemSet):
        """
        To convert the ranks of items in to their original item names

        :param itemSet: frequent pattern.
        :return: frequent pattern with original item names
        """
        t1 = str()
        for i in itemSet:
            t1 = t1 + self._rankedUp[i] + "\t"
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

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):
        """Mine the complete set of stable periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """

        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of stable periodic-frequent patterns from the input database.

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
        if self._minSup is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)
        self._maxPer = self._convert(self._maxPerInput)
        self._maxLa = self._convert(self._maxLaInput)
        self._rankedUp = {}
        generatedItems, pfList = self._periodicFrequentOneItem()
        updatedDatabases = self._updateDatabases(generatedItems)
        for x, y in self._rank.items():
            self._rankedUp[y] = x
        info = {self._rank[k]: v for k, v in generatedItems.items()}
        Tree = self._buildTree(updatedDatabases, info)
        Tree._store, Tree._names = self._candidateStore(), self._rankedUp
        Tree._minSup, Tree._maxPer, Tree._maxLa, Tree._last = self._minSup, self._maxPer, self._maxLa, self._last
        patterns = Tree.generatePatterns([])
        self._finalPatterns = {}
        for i in patterns:
            sample = self._savePeriodic(i[0])
            self._finalPatterns[sample] = i[1]
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Stable Periodic Frequent patterns were generated successfully using SPPGrowth algorithm ")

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
        """Return the stable periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Support``, ``Lability``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Lability`` (int) -- largest lability of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            # the key is a str whose items are each followed by a tab: join the items by a space, without a trailing one
            data.append([a.strip('\t').replace('\t', ' '), b[0], b[1]])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Lability'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the stable periodic-frequent patterns to a file.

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
        with open(self._oFile, 'w+') as writer:
            for x, y in self._finalPatterns.items():
                s1 = x.strip() + ":" + str(y[0]) + ":" + str(y[1])
                writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the stable periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern each followed by a tab) to the support and the largest lability of the pattern (a list for an item, a tuple for a longer pattern) (list or tuple of int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of stable periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Stable Periodic  Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    if len(_ab._sys.argv) in (6, 7):
        _ap = SPPGrowth(_ab._sys.argv[1], *_ab._sys.argv[3:])
        _ap.mine()
        print("Total number of Stable Periodic Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.stablePeriodicFrequentPattern.basic.SPPGrowth inputFile outputFile minSup maxPer maxLa [sep]")
        _ab._sys.exit(1)
