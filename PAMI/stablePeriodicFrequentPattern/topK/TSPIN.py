"""TSPIN: top-k stable periodic pattern mining in temporal databases.

The algorithm is implemented by the class :class:`TSPIN`.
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

from PAMI.stablePeriodicFrequentPattern.topK import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
from PAMI import _databaseIO as _dbIO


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
        A class used to represent the node of stablePeriodicFrequentPatternTree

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

    def __init__(self, item, children) -> None:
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

    def addChild(self, node) -> None:
        """
        To add the children to a node

        :param node: parent node in the tree
        """

        self.children[node.item] = node
        node.parent = self


class _Tree(object):
    """
    A class used to represent the stablePeriodic frequentPatternGrowth tree structure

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

    def __init__(self) -> None:
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # the candidate store of the miner and the item name of each rank; the miner sets them
        self._store = None
        self._names = None
        # the thresholds of the miner and the last timestamp of the database; the miner sets them and every
        # conditional tree takes them from its parent
        self._maxPer = None
        self._maxLa = None
        self._k = None
        self._last = None

    def addTransaction(self, transaction, tid) -> None:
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

    def getConditionalPatterns(self, alpha, minSup=0, pattern=()):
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
        finalPatterns, finalSets, info = self.conditionalDatabases(finalPatterns, finalSets, minSup, pattern)
        return finalPatterns, finalSets, info

    @staticmethod
    def generateTimeStamps(node) -> list:
        """
        To get the timestamps of a node

        :param node: A node in the tree
        :return: Timestamps of a node
        """

        finalTimeStamps = node.timeStamps
        return finalTimeStamps

    def removeNode(self, nodeValue) -> None:
        """ Removing the node from tree

        :param nodeValue: To represent a node in the tree
        :type nodeValue: node
        :return: Tree with their nodes updated with timestamps
        """

        for i in self.summaries[nodeValue]:
            i.parent.timeStamps = i.parent.timeStamps + i.timeStamps
            del i.parent.children[nodeValue]

    def getTimeStamps(self, alpha) -> list:
        """
        To get all the timestamps of the nodes which share same item name

        :param alpha: Node in a tree
        :return: Timestamps of a  node
        """
        temporary = []
        for i in self.summaries[alpha]:
            temporary += i.timeStamps
        return temporary

    def getSupportAndPeriod(self, timeStamps) -> tuple:
        """
        To calculate the periodicity and support

        :param timeStamps: Timestamps of an item set
        :return: support, periodicity
        """

        previous = 0
        la = 0
        maxLa = 0
        tsList = sorted(timeStamps)
        for ts in tsList:
            la = max(0, la + ts - previous - self._maxPer)
            maxLa = max(maxLa, la)
            previous = ts
        la = max(0, la + self._last - previous - self._maxPer)
        maxLa = max(maxLa, la)
        return len(timeStamps), maxLa

    def conditionalDatabases(self, conditionalPatterns, conditionalTimeStamps, minSup=0, pattern=()) -> tuple:
        """
        It generates the conditional patterns with periodic-frequent items

        :param conditionalPatterns: conditionalPatterns generated from conditionPattern method of a respective node
        :type conditionalPatterns: list
        :param conditionalTimeStamps: Represents the timestamps of a conditional patterns of a node
        :type conditionalTimeStamps: list
        :param minSup: a lower bound of the support of the k-th pattern: an item of lower support cannot extend the
                       prefix into a top-k pattern, since support is anti-monotone
        :type minSup: int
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
        updatedDictionary = {k: v for k, v in updatedDictionary.items() if v[0] >= minSup and v[1] <= self._maxLa}
        count = 0
        for p in conditionalPatterns:
            p1 = [v for v in p if v in updatedDictionary]
            trans = sorted(p1, key=lambda _x: (updatedDictionary.get(_x)[0], -_x), reverse=True)
            if len(trans) > 0:
                pat.append(trans)
                timeStamps.append(conditionalTimeStamps[count])
            count += 1
        return pat, timeStamps, updatedDictionary

    def generatePatterns(self, minSup, prefix, Qk) -> None:
        """
        Generates the patterns

        :param minSup: minimum support value
        :type minSup: float
        :param prefix: Forms the combination of items
        :type prefix: list
        :param Qk: patterns
        :returns: yields patterns with their support and periodicity
        """

        for i in sorted(self.summaries, key=lambda x_: (self.info.get(x_)[0], -x_)):
            pattern = prefix[:]
            pattern.append(i)
            if len(Qk) >= self._k:
                minSup = max(minSup, min(v[0] for v in Qk.values()))
            # a pattern (and, by the anti-monotonicity of support, every superset of it) whose support does not
            # exceed the k-th highest support found so far cannot enter the top-k patterns
            if len(Qk) < self._k or self.info[i][0] > minSup:
                Qk[tuple(pattern)] = self.info[i]
                if len(Qk) > self._k:
                    del Qk[min(Qk, key=lambda key: Qk[key][0])]
                if len(Qk) >= self._k:
                    minSup = max(minSup, min(v[0] for v in Qk.values()))
                patterns, timeStamps, info = self.getConditionalPatterns(i, minSup, pattern=pattern)
                conditionalTree = _Tree()
                conditionalTree._store, conditionalTree._names = self._store, self._names
                conditionalTree._maxPer, conditionalTree._maxLa = self._maxPer, self._maxLa
                conditionalTree._k, conditionalTree._last = self._k, self._last
                conditionalTree.info = info.copy()
                for pat in range(len(patterns)):
                    conditionalTree.addTransaction(patterns[pat], timeStamps[pat])
                if len(patterns) > 0:
                    conditionalTree.generatePatterns(minSup, pattern, Qk)
            self.removeNode(i)


from PAMI._candidatePatterns import CandidatePatternsMixin


class TSPIN(CandidatePatternsMixin, _ab._stablePeriodicFrequentPatterns):
    r"""Top-k stable periodic pattern mining with the TSPIN algorithm.

    TSPIN (Top-k Stable Periodic pattern mINer) [1]_ discovers the k stable periodic patterns of highest support in
    a temporal database, so that the user need not choose a minimum support. A pattern is stable if its lability,
    the accumulated excess of its periods over maxPer, never exceeds maxLa. TSPIN grows the patterns from a prefix
    tree, as SPPGrowth does, and raises the support threshold dynamically to the k-th highest support found so far.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame with the columns ``TS`` (int timestamps)
        and ``Transactions`` (lists of items). In a text file every line is one transaction,
        ``timestamp<sep>item<sep>item...``, with an integer timestamp; several lines may share a timestamp. Lines
        need not be sorted by timestamp. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx)
        is detected from its extension; any other extension is read as text.
    maxPer : int, float or str
        Maximum period (maxPer), in units of the timestamps. An int is used as it is, and a float is multiplied by
        the number of transactions (lines) of the database, not by the largest timestamp. A str is read as a float
        if it contains a decimal point and as an int otherwise.
    maxLa : int, float or str
        Maximum lability (maxLa), in units of the timestamps. An int is used as it is, and a float is multiplied by
        the number of transactions (lines) of the database, not by the largest timestamp. A str is read as a float
        if it contains a decimal point and as an int otherwise.
    k : int or str
        Number of patterns to find (k). A str without a decimal point is read as an int. A float is multiplied by
        the number of transactions, which yields a float that cannot be used as an index, so that a float k raises a
        TypeError.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("TSPIN", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``maxLa``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``k``: an int of at least 1 (the number of patterns to find).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    SPPGrowth : All stable periodic-frequent patterns for a given minSup.
    SPPEclat : The same by depth-first search over tid-lists.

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
    periods 2, 1, 3, 0 and the labilities 0, 0, 1, 0, so that :math:`maxla(butter) = 1`. The top-k stable periodic
    patterns are the k stable patterns of highest support.

    The SPP-tree is a prefix tree whose root is empty and whose every other node stores an item; the tail node of
    the path of a transaction stores the timestamps of the transactions that end there. The internal minimum support
    is the k-th highest support among the patterns found so far, which TSPIN raises during the search.

    The complete program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    TSPIN performs the pattern growth of SPP-growth while it keeps the k best patterns found so far and uses the
    smallest of their supports as an internal minimum support, which increases as better patterns are found. The
    algorithm has the following steps.

    1. *Preparation.* Every line is one transaction: empty lines are dropped, the repeated items of a line are
       removed, and the transactions are sorted by timestamp.
    2. *Stable items.* One scan computes the support and the largest lability of every item, and the items whose
       largest lability exceeds maxLa are removed, since :math:`maxla(Y) \geq maxla(X)` for every superset
       :math:`Y` of :math:`X`.
    3. *Initial bound.* Since every stable item is itself a stable pattern, the k-th highest support of the items,
       :math:`\sigma`, is a lower bound of the support of the k-th pattern of the result; the items of support
       below :math:`\sigma` are removed at once, and :math:`\max(1, \sigma)` is the initial internal minimum
       support. The remaining items are ranked by decreasing support.
    4. *Construction of the SPP-tree.* Every transaction, reduced to the remaining items and sorted by rank, is
       inserted as a path from the root, and its timestamp is appended to the tail node.
    5. *Pattern growth with a dynamic threshold.* The items of a tree are processed from the least frequent. A
       pattern :math:`\{x\} \cup S` enters the result, a dictionary of at most k patterns, if fewer than k
       patterns are kept or its support exceeds the internal minimum support; when the result then holds k + 1
       patterns, one of smallest support is removed, and the internal minimum support becomes the smallest support
       kept. Only an accepted pattern is extended: its conditional pattern base is reduced to the items whose
       support is at least the internal minimum support and whose largest lability is at most maxLa, and the
       conditional tree is mined recursively. A rejected pattern is not extended, since by the anti-monotonicity
       of support none of its supersets can exceed the internal minimum support either.
    6. *Termination.* The search ends when every tree has been processed; the result holds the k stable patterns
       of highest support, each returned by :meth:`getPatterns` with its items followed by a space.

    *Deviation.* Since a pattern must exceed the internal minimum support strictly once k patterns are kept, of
    several patterns that tie at the k-th support only the first ones found are kept; the result therefore has
    exactly k patterns when at least k stable patterns exist, but the choice among ties depends on the order of the
    search.

    *Running example* (the database of the Examples, maxPer = 2, maxLa = 1, k = 3). The first scan gives bread
    (support 5, maxla 0), milk (4, 1), butter (3, 1) and jam (1, 3), so jam is removed, and the third highest
    support, 3, is the initial bound. Butter is accepted, and its conditional pattern base yields (butter, bread)
    with support 3. Milk is accepted as the third pattern, which sets the internal minimum support to 3; (milk,
    bread), with support 4, then replaces butter, and bread, with support 5, replaces (butter, bread). The result is
    bread, milk and (milk, bread).

    References
    ----------
    .. [1] P. Fournier-Viger, Y. Wang, P. Yang, J. C.-W. Lin, U. Yun and R. U. Kiran, "TSPIN: mining top-k stable
       periodic patterns," *Applied Intelligence*, vol. 52, no. 6, pp. 6917-6938, 2022.
       https://doi.org/10.1007/s10489-020-02181-6

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 5, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.stablePeriodicFrequentPattern.topK.TSPIN import TSPIN
    >>> miner = TSPIN(db, maxPer=2, maxLa=1, k=3)
    >>> miner.mine()
    Top-K Stable Periodic patterns were generated successfully using TSPIN algorithm
    >>> for pattern, (support, la) in sorted(miner.getPatterns().items()):
    ...     print(pattern.split(), support, la)
    ['bread'] 5 0
    ['milk'] 4 1
    ['milk', 'bread'] 4 1

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``,
    ``Support`` and ``Lability`` (the largest lability):

    >>> miner.save("topKStablePeriodicPatterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (3, 3)

    From a terminal, the program reads ``inputFile``, mines it with ``maxPer``, ``maxLa`` and ``k`` and writes the
    patterns to ``outputFile``; the optional ``sep`` is the separator of a line:

    .. code-block:: console

       $ python -m PAMI.stablePeriodicFrequentPattern.topK.TSPIN inputFile outputFile maxPer maxLa k [sep]
    """
    _startTime = float()
    _endTime = float()
    _maxLa = str()
    _maxPer = float()
    _k = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = 0

    def __init__(self, iFile, maxPer, maxLa, k, sep='\t'):
        self._SPPList = {}
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        self._rankedUp = {}
        super().__init__(iFile, maxPer, maxLa, k, sep)

    def _creatingItemSets(self) -> None:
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
                    temp = [x__ for x__ in temp if x__]
                    self._Database.append(temp)
            else:
                try:
                    count = 0
                    _dbIO.checkColumns(self._iFile, type(self).__name__, 'temporal', cells=True)
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            count += 1
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [item for item in temp if item]
                            self._Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
        # every line is one transaction: drop the empty lines and the repeated items of a line, and order the
        # transactions by timestamp (a stable sort keeps the order of the lines that share a timestamp)
        self._Database = [[row[0]] + list(dict.fromkeys(row[1:])) for row in self._Database if row]
        self._Database.sort(key=lambda row: int(row[0]))

    def _periodicFrequentOneItem(self) -> Tuple[Dict[str, List[int]], List[str]]:
        """
        Calculates the support of each item in the database and assign ranks to the items by decreasing support and returns the frequent items list

        :returns: return the one-length periodic frequent patterns
        """
        self._SPPList = {}
        tidLast = {}
        la = {}
        self._last = int(self._Database[-1][0]) if self._Database else 0
        for transaction in self._Database:
            ts = int(transaction[0])
            for item in transaction[1:]:
                if item not in self._SPPList:
                    la[item] = max(0, ts - self._maxPer)
                    self._SPPList[item] = [1, la[item]]
                else:
                    s = self._SPPList[item][0] + 1
                    la[item] = max(0, la[item] + ts - tidLast.get(item) - self._maxPer)
                    self._SPPList[item] = [s, max(la[item], self._SPPList[item][1])]
                tidLast[item] = ts
        for item in self._SPPList:
            la[item] = max(0, la[item] + self._last - tidLast[item] - self._maxPer)
            self._SPPList[item][1] = max(la[item], self._SPPList[item][1])
        self._recordCandidates((item,) for item in self._SPPList)
        self._SPPList = {k: v for k, v in self._SPPList.items() if v[1] <= self._maxLa}
        self._SPPList = {k: v for k, v in sorted(self._SPPList.items(), key=lambda _x_: (_x_[1][0]), reverse=True)}
        data = self._SPPList
        pfList = [k for k, v in data.items()]
        self._rank = dict([(index, item) for (item, index) in enumerate(pfList)])
        return data, pfList

    def _updateDatabases(self, dict1: Dict[str, List[int]]) -> List[List[int]]:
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
    def _buildTree(data: List[List[int]], info: Dict[int, List[int]]) -> _Tree:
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

    def _savePeriodic(self, itemSet: List[str]) -> str:
        """
        To convert the ranks of items in to their original item names

        :param itemSet: frequent pattern.
        :return: frequent pattern with original item names
        """
        t1 = str()
        for i in itemSet:
            t1 = t1 + self._rankedUp[i] + " "
        return t1

    def _convert(self, value: Union[int, float, str]) -> Union[int, float]:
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

    def startMine(self) -> None:
        """Mine the complete set of top-k stable periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of top-k stable periodic patterns from the input database.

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
        if self._maxLa is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        if not hasattr(self, '_inputs'):
            self._inputs = (self._maxLa, self._maxPer, self._k)
        self._maxLa = self._convert(self._inputs[0])
        self._maxPer = self._convert(self._inputs[1])
        # k is a number of patterns: a float (a proportion of the database size) is rounded down to an int
        self._k = int(self._convert(self._inputs[2]))
        generatedItems, pfList = self._periodicFrequentOneItem()
        # every stable item is a pattern, so the k-th highest support of the items is a lower bound of the support
        # of the k-th pattern: the items (and so the patterns) of lower support are removed at once
        supports = sorted((v[0] for v in generatedItems.values()), reverse=True)
        bound = supports[self._k - 1] if 0 < self._k <= len(supports) else 0
        generatedItems = {item: v for item, v in generatedItems.items() if v[0] >= bound}
        pfList = [item for item in pfList if item in generatedItems]
        self._rank = dict([(index, item) for (item, index) in enumerate(pfList)])
        updatedDatabases = self._updateDatabases(generatedItems)
        self._rankedUp = {}
        for X, Y in self._rank.items():
            self._rankedUp[Y] = X
        info = {self._rank[k]: v for k, v in generatedItems.items()}
        Tree = self._buildTree(updatedDatabases, info)
        Tree._store, Tree._names = self._candidateStore(), self._rankedUp
        Tree._maxPer, Tree._maxLa, Tree._k, Tree._last = self._maxPer, self._maxLa, self._k, self._last
        patterns = {}
        Tree.generatePatterns(max(1, bound), [], patterns)
        self._finalPatterns = {}
        for X, Y in patterns.items():
            sample = self._savePeriodic(X)
            self._finalPatterns[sample] = Y
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Top-K Stable Periodic patterns were generated successfully using TSPIN algorithm ")

    def getMemoryUSS(self) -> float:
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """

        return self._memoryUSS

    def getMemoryRSS(self) -> float:
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """

        return self._memoryRSS

    def getRuntime(self) -> float:
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self._endTime - self._startTime

    def getPatternsAsDataFrame(self) -> _ab._pd.DataFrame:
        """Return the top-k stable periodic patterns as a data frame, one row per pattern.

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
            # the key is a str whose items are each followed by a space: drop the trailing space
            data.append([a.rstrip(' '), b[0], b[1]])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Lability'])
        return dataFrame

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the top-k stable periodic patterns to a file.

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
            for X_, Y_ in self._finalPatterns.items():
                s1 = X_ + ":" + str(Y_[0]) + ":" + str(Y_[1])
                writer.write("%s \n" % s1)

    def getPatterns(self) -> dict:
        """Return the top-k stable periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, each followed by a space) to the support and the largest lability of the pattern (a list for an item, a tuple for a longer pattern) (list or tuple of int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of top-k stable periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())



if __name__ == "__main__":
    if len(_ab._sys.argv) in (6, 7):
        _ap = TSPIN(_ab._sys.argv[1], *_ab._sys.argv[3:])
        _ap.mine()
        print("Total number of Top-K Stable Periodic Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.stablePeriodicFrequentPattern.topK.TSPIN inputFile outputFile maxPer maxLa k [sep]")
        _ab._sys.exit(1)
