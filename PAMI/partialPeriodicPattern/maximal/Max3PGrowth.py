"""Max3PGrowth: maximal partial periodic pattern mining in temporal databases.

The algorithm is implemented by the class :class:`Max3PGrowth`.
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

import sys as _sys
import validators as _validators
from urllib.request import urlopen as _urlopen
from PAMI.partialPeriodicPattern.maximal import abstract as _abstract
import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters




class _Node(object):
    """
    A class used to represent the node of frequentPatternTree

    :Attributes:

        item : int
            storing item of a node
        timeStamps : list
            To maintain the timestamps of Database at the end of the branch
        parent : node
            To maintain the parent of every node
        children : list
            To maintain the children of node

    :Methods:

        addChild(itemName)
            storing the children to their respective parent nodes
    """

    def __init__(self, item, children):
        self.item = item
        self.children = children
        self.parent = None
        self.timeStamps = []

    def _addChild(self, node):
        """
        To add the children details to the parent node children list

        :param node: children node
        :return: adding to parent node children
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
            storing the nodes with same item name
        info : dictionary
            stores the support of items

    :Methods:

        addTransaction(Database)
            creating Database as a branch in frequentPatternTree
        getConditionPatterns(Node)
            generates the conditional patterns from tree for specific node
        conditionalTransaction(prefixPaths,Support)
            takes the prefixPath of a node and support at child of the path and extract the frequent items from
            prefixPaths and generates prefixPaths with items which are frequent
        remove(Node)
            removes the node from tree once after generating all the patterns respective to the node
        generatePatterns(Node)
            starts from the root node of the tree and mines the frequent patterns
    """

    def __init__(self, miner=None):
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # the miner that builds the tree: its thresholds, the names of the ranked items and its store of candidates
        # (kept per miner, so that two miners can run at the same time)
        self.miner = miner

    def _addTransaction(self, transaction, tid):
        """
        adding transaction into database

        :param transaction: transactions in a database
        :param tid: timestamp of the transaction in database
        :return: pftree
        """
        currentNode = self.root
        for i in range(len(transaction)):
            if transaction[i] not in currentNode.children:
                newNode = _Node(transaction[i], {})
                currentNode._addChild(newNode)
                if transaction[i] in self.summaries:
                    self.summaries[transaction[i]].append(newNode)
                else:
                    self.summaries[transaction[i]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i]]
        currentNode.timeStamps = currentNode.timeStamps + tid

    def _getConditionalPatterns(self, alpha, pattern=()):
        """
        to get the conditional patterns of a node

        :param alpha: node in the tree
        :return: conditional patterns of a node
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
        finalPatterns, finalSets, info = _conditionalTransactions(finalPatterns, finalSets, pattern, self.miner)
        return finalPatterns, finalSets, info

    def _removeNode(self, nodeValue):
        """
        removes the leaf node by pushing its timestamps to parent node

        :param nodeValue: node of a tree
        :return:
        """
        for i in self.summaries[nodeValue]:
            i.parent.timeStamps = i.parent.timeStamps + i.timeStamps
            del i.parent.children[nodeValue]
            #i = None

    def _getTimeStamps(self, alpha):
        """
        to get all the timestamps related to a node in tree

        :param alpha: node of a tree
        :return: timestamps of a node
        """
        temp = []
        for i in self.summaries[alpha]:
            temp += i.timeStamps
        return temp

    def _generatePatterns(self, prefix, _patterns, maximalTree):
        """
        To generate the maximal periodic frequent patterns

        :param prefix: an empty list of itemSet to form the combinations
        :return: maximal periodic frequent patterns
        """

        for i in sorted(self.summaries, key=lambda x: (self.info.get(x), -x)):
            pattern = prefix[:]
            pattern.append(i)
            condPattern, timeStamps, info = self._getConditionalPatterns(i, pattern)
            conditionalTree = _Tree(self.miner)
            conditionalTree.info = info.copy()
            head = pattern[:]
            tail = []
            for k in info:
                tail.append(k)
            sub = head + tail
            if maximalTree._checkerSub(sub) == 1:
                for pat in range(len(condPattern)):
                    conditionalTree._addTransaction(condPattern[pat], timeStamps[pat])
                if len(condPattern) >= 1:
                    conditionalTree._generatePatterns(pattern, _patterns, maximalTree)
                else:
                    maximalTree._addTransaction(pattern)
                    _patterns[tuple(pattern)] = self.info[i]
            self._removeNode(i)


class _MNode(object):
    """
    A class used to represent the node of frequentPatternTree


    :Attributes:

        item : int
            storing item of a node
        children : list
            To maintain the children of node

    :Methods:

        addChild(itemName)
            storing the children to their respective parent nodes
    """

    def __init__(self, item, children):
        self.item = item
        self.children = children

    def _addChild(self, node):
        """
        To add the children details to parent node children variable

        :param node: children node
        :return: adding children node to parent node
        """
        self.children[node.item] = node
        node.parent = self


class _MPTree(object):
    """
    A class used to represent the node of frequentPatternTree

    :Attributes:

        root : node
            the root of a tree
        summaries : dict
            to store the items with same name into dictionary

    :Methods:

        checkerSub(itemSet)
            to check of subset of itemSet is present in tree
    """

    def __init__(self):
        self.root = _Node(None, {})
        self.summaries = {}

    def _addTransaction(self, transaction):
        """
        to add the transaction in maximal tree

        :param transaction: resultant periodic frequent pattern
        :return: maximal tree
        """
        currentNode = self.root
        transaction.sort()
        for i in range(len(transaction)):
            if transaction[i] not in currentNode.children:
                newNode = _MNode(transaction[i], {})
                currentNode._addChild(newNode)
                if transaction[i] in self.summaries:
                    self.summaries[transaction[i]].insert(0, newNode)
                else:
                    self.summaries[transaction[i]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i]]

    def _checkerSub(self, items):
        """
        To check subset present of items in the maximal tree

        :param items: the pattern to check for subsets
        :return: 1
        """
        items.sort(reverse=True)
        item = items[0]
        if item not in self.summaries:
            return 1
        else:
            if len(items) == 1:
                return 0
        for t in self.summaries[item]:
            cur = t.parent
            i = 1
            while cur.item is not None:
                if items[i] == cur.item:
                    i += 1
                    if i == len(items):
                        return 0
                cur = cur.parent
        return 1


#maximalTree = _MPTree()


def _getPeriodAndSupport(timeStamps, period):
    """
    To calculate the periodicity and support of a pattern with their respective timeStamps

    :param timeStamps: timeStamps
    :param period: the maximum inter-arrival time of a periodic occurrence
    :return: Support and periodicity
    """
    timeStamps.sort()
    per = 0
    for i in range(len(timeStamps) - 1):
        j = i + 1
        if abs(timeStamps[j] - timeStamps[i]) <= period:
            per += 1
    return per


def _conditionalTransactions(condPatterns, condTimeStamps, pattern=(), miner=None):
    """
    To calculate the timestamps of conditional items in conditional patterns

    :param condPatterns: conditional patterns of node
    :param condTimeStamps: timeStamps of a conditional patterns
    :param miner: the miner, whose thresholds, item names and store of candidates are used
    :return: removing items with low periodicSupport or periodicity and sort the conditional transactions
    """
    pat = []
    timeStamps = []
    data1 = {}
    for i in range(len(condPatterns)):
        for j in condPatterns[i]:
            if j in data1:
                data1[j] = data1[j] + condTimeStamps[i]
            else:
                data1[j] = condTimeStamps[i]
    # the periodic support of every item of the conditional database is computed and tested: each is a candidate
    # pattern + [m]
    candidates = miner._candidatePatterns
    candidates.count += len(data1)
    if candidates.patterns is not None:
        base = tuple(miner._pfList[x] for x in pattern)
        for m in data1:
            candidates.patterns.setdefault(base + (miner._pfList[m],), None)
    updatedDict = {}
    for m in data1:
        updatedDict[m] = _getPeriodAndSupport(data1[m], miner._period)
    updatedDict = {k: v for k, v in updatedDict.items() if v >= miner._periodicSupport}
    count = 0
    for p in condPatterns:
        p1 = [v for v in p if v in updatedDict]
        trans = sorted(p1, key=lambda x: (updatedDict.get(x), -x), reverse=True)
        if len(trans) > 0:
            pat.append(trans)
            timeStamps.append(condTimeStamps[count])
        count += 1
    return pat, timeStamps, updatedDict


from PAMI._candidatePatterns import CandidatePatternsMixin


class Max3PGrowth(CandidatePatternsMixin, _abstract._partialPeriodicPatterns):
    r"""Maximal partial periodic pattern mining with the Max-3P-growth algorithm.

    Max-3P-growth discovers the maximal partial periodic patterns of a temporal database: the partial periodic
    patterns that have no partial periodic proper superset. It applies the maximal-pattern search of MaxPF-growth
    [1]_ to the periodic support, as in [2]_: the pattern growth of 3P-growth, with a maximal-pattern tree that
    skips the branches whose patterns are subsets of a maximal pattern already found.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction: its timestamp (an int) followed by its items, all separated by ``sep``. A data frame has a
        column ``TS`` with the timestamps and a column ``Transactions`` with the items of each transaction, as a
        list or as a string joined by ``sep``. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or
        xlsx) is detected from its extension; any other extension is read as text.
    minPS : int, float or str
        Minimum periodic support (minPS): the least number of inter-arrival times of the pattern that are at most
        ``maxPer``. An int is a count; a float, or a str with a decimal point, is multiplied by the number of
        transactions, and a str without a decimal point is read as an int.
    maxPer : int, float or str
        Maximum inter-arrival time (period) of a periodic occurrence, in the unit of the timestamps. An int is used
        as it is; a float, or a str with a decimal point, is multiplied by the largest timestamp.
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file, and of the items of a string in the
        ``Transactions`` column of a data frame. It does not change the output: the keys of :meth:`getPatterns` are
        the items, each followed by a tab.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("Max3PGrowth", ...)``,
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
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``periodicSupport`` (use ``minPS``) and ``period`` (use ``maxPer``). They are
       still accepted, with a DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    PPPClose : Closed partial periodic patterns.
    PPPGrowth : All partial periodic patterns.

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

    Here the threshold minPS is the parameter ``minPS``. A partial periodic pattern :math:`X` is maximal
    if no :math:`Y \supset X` is partial periodic. The maximal-pattern tree (MP-tree) is a prefix tree of the maximal
    patterns found so far, each inserted with its items in ascending order of rank.

    The program was written by P.Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    Max3PGrowth is the pattern growth of 3P-growth in which a branch of the search is skipped as soon as all the
    patterns it can produce are subsets of a maximal pattern already found. The algorithm has the following steps.

    1. *Single items.* One scan of the database computes the periodic support of every item, incrementally from the
       difference between the timestamps of two consecutive occurrences; the transactions are scanned in ascending
       order of timestamp, so that the input need not be sorted. The items below minPS are removed, and the others are ranked in descending
       order of periodic support.
    2. *Construction of the tree.* Every transaction, reduced to the ranked items and sorted by rank, is inserted as
       a path from the root, and its timestamp is appended to the last node of the path; a table maps every item to
       its nodes.
    3. *Pattern growth with a look-ahead.* The items of the tree of a pattern :math:`P` are processed in ascending
       order of periodic support. For an item :math:`x`, the prefix paths of its nodes, with their timestamps, form
       the conditional pattern base, from which the items whose periodic support together with
       :math:`P \cup \{x\}` is below minPS are removed. If :math:`P \cup \{x\}`, together with all the remaining
       items of the base, is a subset of a pattern of the MP-tree, the branch is skipped, since every pattern that
       it can produce is a subset of a partial periodic pattern and thus not maximal.
    4. *Maximal patterns.* Otherwise, a non-empty base is built into the conditional tree of :math:`P \cup \{x\}`,
       which is mined recursively, whereas an empty base means that :math:`P \cup \{x\}` has no partial periodic
       extension; it is then inserted into the MP-tree and output with its periodic support.
    5. *Removal of a node.* After :math:`x` has been processed, the timestamps of its nodes are appended to their
       parents and the nodes are deleted, so that the items processed next see the timestamps of every transaction
       that contains them.

    *Pruning.* The periodic support is anti-monotone, so that removing the items below minPS from a conditional
    base loses no partial periodic pattern. Since the branch of :math:`x` produces only patterns that contain
    :math:`x` and items of its base, the look-ahead of step 3 discards only patterns that are subsets of a maximal
    pattern already found. Conversely, no pattern found after a pattern :math:`X` of step 4 contains :math:`X`, since
    the items processed later in a tree never include an item whose nodes have been removed; as :math:`X` has passed
    the look-ahead, it is a subset of no earlier pattern either, which implies that it is maximal.

    *Running example* (the database of the Examples, periodicSupport = 2, period = 2). The first scan gives bread
    :math:`PS = 4` and milk :math:`PS = 3`, whereas butter (:math:`PS = 1`) and jam (:math:`PS = 0`) are removed.
    The tree is the path bread, milk, whose node of milk stores the timestamps 1, 2, 4 and 6 and whose node of
    bread stores 3. Milk is processed first: its base {(bread): (1, 2, 4, 6)} gives bread a periodic support of 3,
    the MP-tree is empty, and in the conditional tree the base of bread is empty, so {milk, bread} is inserted into
    the MP-tree with periodic support 3. After the removal of milk, {bread} has an empty base and is a subset of
    {milk, bread}, so it is skipped, and one maximal pattern is output.
    :meth:`getNumberOfCandidates` returns 5: the four items of the first scan and {milk, bread}.

    References
    ----------
    .. [1] R. U. Kiran, Y. Watanobe, B. Chaudhury, K. Zettsu, M. Toyoda and M. Kitsuregawa, "Discovering maximal
       periodic-frequent patterns in very large temporal databases," in *Proc. IEEE DSAA*, 2020, pp. 11-20.
       https://doi.org/10.1109/DSAA49011.2020.00013
    .. [2] P. Likitha, P. Veena, R. U. Kiran, Y. Watanobe and K. Zettsu, "Discovering maximal partial periodic
       patterns in very large temporal databases," in *Proc. IEEE Big Data*, 2021, pp. 1460-1469.
       https://doi.org/10.1109/BigData52589.2021.9671556

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.partialPeriodicPattern.maximal.Max3PGrowth import Max3PGrowth
    >>> miner = Max3PGrowth(db, minPS=2, maxPer=2)
    >>> miner.mine()
    Maximal Partial Periodic Frequent patterns were generated successfully using MAX-3PGrowth algorithm
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread\tmilk\t' 3

    >>> miner.getPatternsAsDataFrame().shape
    (1, 2)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.partialPeriodicPattern.maximal.Max3PGrowth inputFile outputFile periodicSupport period [sep]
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
    _maximalTree = str()

    @_renamedParameters('periodicSupport', 'period')
    def __init__(self, iFile, minPS, maxPer, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        self._rankDup = {}
        self._patterns = {}
        self._pfList = {}
        super().__init__(iFile, minPS, maxPer, sep)

    def _creatingitemSets(self):
        """
        Storing the complete Databases of the database/input file in a database variable

        :rtype: storing transactions into Database variable
        """

        self._Database = []
        self._lno = 0
        if isinstance(self._iFile, (str, _abstract._pd.DataFrame)):
            if isinstance(self._iFile, str) and _validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    self._lno += 1
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        self._Database.append(temp)
            else:
                try:
                    _dbIO.checkColumns(self._iFile, type(self).__name__, 'temporal', cells=True)
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            self._lno += 1
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                self._Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
        # a pattern is a set of items, so an item repeated within a transaction counts once
        self._Database = [[tr[0], *dict.fromkeys(tr[1:])] for tr in self._Database]

    def _periodicFrequentOneItem(self):
        """
        calculates the support of each item in the dataset and assign the ranks to the items
        by decreasing support and returns the frequent items list

        :rtype: return the one-length periodic frequent patterns
        """
        self._pfList = {}
        data = {}
        # the periodic support is counted from consecutive occurrences, so the transactions are scanned in
        # ascending order of timestamp, whatever the order of the input (a stable sort keeps equal timestamps)
        for tr in sorted(self._Database, key=lambda tr: int(tr[0])):
            for i in range(1, len(tr)):
                if tr[i] not in data:
                    data[tr[i]] = [0, int(tr[0]), 1]
                else:
                    lp = abs(int(tr[0]) - data[tr[i]][1])
                    if lp <= self._period:
                        data[tr[i]][0] += 1
                    data[tr[i]][1] = int(tr[0])
                    data[tr[i]][2] += 1
        # the first scan computes the periodic support of every item of the database: each is a candidate
        self._recordCandidates((item,) for item in data)
        data = {k: v[0] for k, v in data.items() if v[0] >= self._periodicSupport}
        self._pfList = [k for k, v in sorted(data.items(), key=lambda x: x[1], reverse=True)]
        self._rank = dict([(index, item) for (item, index) in enumerate(self._pfList)])
        return data

    def _updateDatabases(self, dict1):
        """
        Remove the items which are not frequent from Databases and updates the Databases with rank of items

        :param dict1: frequent items with support
        :type dict1: dictionary
        :rtype: sorted and updated transactions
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

    def _buildTree(self, data, info):
        """
        it takes the Databases and support of each item and construct the main tree with setting root node as null

        :param data: it represents the one Databases in database
        :type data: list
        :param info: it represents the support of each item
        :type info: dictionary
        :rtype: returns root node of tree
        """

        rootNode = _Tree(self)
        rootNode.info = info.copy()
        for i in range(len(data)):
            set1 = [data[i][0]]
            rootNode._addTransaction(data[i][1:], set1)
        return rootNode

    def _convert(self, value, size=None):
        """
        To convert the given user specified value

        :param value: user specified value
        :return: converted value
        """
        # a count (minSup, minPS) is a proportion of the number of transactions, a time (maxPer, period)
        # of the largest timestamp: the caller passes that size
        if size is None:
            size = len(self._Database)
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

    def _convertItems(self, itemSet):
        """

        to convert the maximal pattern items with their original item names

        :param itemSet: maximal periodic frequent pattern
        :return: pattern with original item names
        """
        t1 = []
        for i in itemSet:
            t1.append(self._pfList[i])
        return t1

    def startMine(self) -> None:
        """Mine the complete set of maximal partial periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of maximal partial periodic patterns from the input database.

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
        self._startTime = _abstract._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._periodicSupport is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingitemSets()
        # convert from the user's inputs, so that a second mine() gives the same result; a threshold that no
        # pattern can reach (or an empty database) gives no patterns instead of an exception
        if not hasattr(self, '_periodicSupportInput'):
            self._periodicSupportInput, self._periodInput = self._periodicSupport, self._period
        self._periodicSupport = self._convert(self._periodicSupportInput)
        # a float period is a fraction of the largest timestamp, since periods are measured in its unit
        self._period = self._convert(self._periodInput, max((int(line[0]) for line in self._Database if line), default=0))
        generatedItems = self._periodicFrequentOneItem()
        updatedDatabases = self._updateDatabases(generatedItems)
        self._rankDup = {}
        for x, y in self._rank.items():
            self._rankDup[y] = x
        info = {self._rank[k]: v for k, v in generatedItems.items()}
        Tree = self._buildTree(updatedDatabases, info)
        self._patterns = {}
        self._maximalTree = _MPTree()
        Tree._generatePatterns([], self._patterns, self._maximalTree)
        self._finalPatterns = {}
        for x, y in self._patterns.items():
            st = str()
            x = self._convertItems(x)
            for k in x:
                st = st + k + "\t"
            self._finalPatterns[st] = y
        self._endTime = _abstract._time.time()
        process = _abstract._psutil.Process(_abstract._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Maximal Partial Periodic Frequent patterns were generated successfully using MAX-3PGrowth algorithm ")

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
        """Return the maximal partial periodic patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the items of the pattern joined by a space) and ``periodicSupport``:

            * ``periodicSupport`` (int) -- periodic support of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' ').rstrip(' '), b])
        dataFrame = _abstract._pd.DataFrame(data, columns=['Patterns', 'periodicSupport'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the maximal partial periodic patterns to a file.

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
        """Return the maximal partial periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, each followed by a tab) to the periodic support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of maximal partial periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Maximal Partial Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_sys.argv) == 5 or len(_sys.argv) == 6:
        if len(_sys.argv) == 6:
            _ap = Max3PGrowth(_sys.argv[1], _sys.argv[3], _sys.argv[4], _sys.argv[5])
        if len(_sys.argv) == 5:
            _ap = Max3PGrowth(_sys.argv[1], _sys.argv[3], _sys.argv[4])
        _ap.mine()
        print("Total number of Maximal Partial Periodic Patterns:", len(_ap.getPatterns()))
        _ap.save(_sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.partialPeriodicPattern.maximal.Max3PGrowth inputFile outputFile periodicSupport period [sep]")
        _sys.exit(1)
