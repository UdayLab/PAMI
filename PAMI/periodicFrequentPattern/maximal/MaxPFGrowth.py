"""MaxPFGrowth: maximal periodic-frequent pattern mining in temporal databases.

The algorithm is implemented by the class :class:`MaxPFGrowth`.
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


from PAMI.periodicFrequentPattern.maximal import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator

from PAMI.periodicFrequentPattern.basic import abstract as _ab
import pandas as pd
from deprecated import deprecated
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
    def __init__(self, item: int, children: list) -> None:
        self.item = item
        self.children = children
        self.parent = None
        self.timeStamps = []

    def addChild(self, node) -> None:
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
    def __init__(self) -> None:
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # the candidate store of the miner and the item name of each rank; the miner sets them
        self._store = None
        self._names = None
        # the thresholds of the miner and the last timestamp of the database; the miner sets them
        self._minSup = None
        self._maxPer = None
        self._lno = None

    def addTransaction(self, transaction: List[Any], tid: List[int]) -> None:
        """
        adding transaction into database

        :param transaction: transactions in a database
        :param tid: timestamp of the transaction in database
        :return: pftree
        """
        currentNode = self.root
        for i_ in range(len(transaction)):
            if transaction[i_] not in currentNode.children:
                newNode = _Node(transaction[i_], {})
                currentNode.addChild(newNode)
                if transaction[i_] in self.summaries:
                    self.summaries[transaction[i_]].append(newNode)
                else:
                    self.summaries[transaction[i_]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i_]]
        currentNode.timeStamps = currentNode.timeStamps + tid

    def getConditionalPatterns(self, alpha: Any, pattern=()) -> Tuple[List[List[Any]], List[List[int]], Dict[Any, List[int]]]:
        """
        to get the conditional patterns of a node

        :param alpha: node in the tree
        :return: conditional patterns of a node
        """
        finalPatterns = []
        finalSets = []
        for i__ in self.summaries[alpha]:
            set1 = i__.timeStamps
            set2 = []
            while i__.parent.item is not None:
                set2.append(i__.parent.item)
                i__ = i__.parent
            if len(set2) > 0:
                set2.reverse()
                finalPatterns.append(set2)
                finalSets.append(set1)
        finalPatterns, finalSets, info = _conditionalTransactions(finalPatterns, finalSets, self._minSup, self._maxPer,
                                                                  self._lno, self, pattern)
        return finalPatterns, finalSets, info

    def removeNode(self, nodeValue: Any) -> None:
        """
        removes the leaf node by pushing its timestamps to parent node

        :param nodeValue: node of a tree
        :return: None
        """
        for _i in self.summaries[nodeValue]:
            _i.parent.timeStamps = _i.parent.timeStamps + _i.timeStamps
            del _i.parent.children[nodeValue]
            _i = None

    def getTimeStamps(self, alpha: Any) -> List[int]:
        """
        to get all the timestamps related to a node in tree

        :param alpha: node of a tree
        :return: timestamps of a node
        """
        temp = []
        for j in self.summaries[alpha]:
            temp += j.timeStamps
        return temp

    def generatePatterns(self, prefix: List[Any], patterns: Dict[Tuple[Any], Tuple[int, int]], maximalTree: Any) -> None:
        """
        To generate the maximal periodic frequent patterns

        :param prefix: an empty list of itemSet to form the combinations
        :param patterns: dictionary of patterns
        :param maximalTree: maximal Tree
        :return: maximal periodic frequent patterns
        """
        # mine items in the reverse of their order in the tree branches (support, then item), so
        # that every node is processed after its descendants; info[x] is [support, periodicity]
        for _i__ in sorted(self.summaries, key=lambda x: (self.info.get(x)[0], -x)):
            pattern = prefix[:]
            pattern.append(_i__)
            condPattern, timeStamps, info = self.getConditionalPatterns(_i__, pattern)
            conditionalTree = _Tree()
            conditionalTree._store, conditionalTree._names = self._store, self._names
            conditionalTree._minSup, conditionalTree._maxPer, conditionalTree._lno = self._minSup, self._maxPer, self._lno
            conditionalTree.info = info.copy()
            head = pattern[:]
            tail = []
            for k in info:
                tail.append(k)
            sub = head + tail
            if maximalTree.checkerSub(sub) == 1:
                for pat in range(len(condPattern)):
                    conditionalTree.addTransaction(condPattern[pat], timeStamps[pat])
                if len(condPattern) >= 1:
                    conditionalTree.generatePatterns(pattern, patterns, maximalTree)
                else:
                    maximalTree.addTransaction(pattern)
                    patterns[tuple(pattern)] = self.info[_i__]
            self.removeNode(_i__)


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
    def __init__(self, item: Any, children: Dict[Any, Any]) -> None:
        self.item = item
        self.children = children

    def addChild(self, node: Any) -> None:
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

        addTransaction(itemSet)
            the generated periodic-frequent pattern is added into maximal-tree
        checkerSub(itemSet)
            to check of subset of itemSet is present in tree
    """
    def __init__(self) -> None:
        self.root = _MNode(None, {})
        self.summaries = {}

    def addTransaction(self, transaction: List[Any]) -> None:
        """
        to add the transaction in maximal tree

        :param transaction: resultant periodic frequent pattern
        :return: maximal tree
        """
        currentNode = self.root
        transaction.sort()
        for k in range(len(transaction)):
            if transaction[k] not in currentNode.children:
                newNode = _MNode(transaction[k], {})
                currentNode.addChild(newNode)
                if transaction[k] in self.summaries:
                    self.summaries[transaction[k]].insert(0, newNode)
                else:
                    self.summaries[transaction[k]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[k]]

    def checkerSub(self, items: List[Any]) -> int:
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
            k_ = 1
            while cur.item is not None:
                if items[k_] == cur.item:
                    k_ += 1
                    if k_ == len(items):
                        return 0
                cur = cur.parent
        return 1


def _getPeriodAndSupport(timeStamps: List[int], maxPer: Union[int, float], lno: int) -> List[Union[int, float]]:
    """
    To calculate the periodicity and support of a pattern with their respective timeStamps

    :param timeStamps: timeStamps
    :param maxPer: the maximum periodicity
    :param lno: the last timestamp of the database
    :return: Support and periodicity
    """
    timeStamps.sort()
    cur = 0
    per = 0
    sup = 0
    for j in range(len(timeStamps)):
        per = max(per, timeStamps[j] - cur)
        if per > maxPer:
            return [0, 0]
        cur = timeStamps[j]
        sup += 1
    per = max(per, abs(lno - cur))
    return [sup, per]


def _conditionalTransactions(condPatterns: List[List[int]], condTimeStamps: List[List[int]], minSup: Union[int, float],
                             maxPer: Union[int, float], lno: int, tree=None, pattern=()) -> Tuple[List[List[int]], List[List[int]], Dict[int, Tuple[int, float]]]:
    """
    To calculate the timestamps of conditional items in conditional patterns

    :param condPatterns: conditional patterns of node
    :param condTimeStamps: timeStamps of a conditional patterns
    :param minSup: the minimum support
    :param maxPer: the maximum periodicity
    :param lno: the last timestamp of the database
    :return: removing items with low minSup or periodicity and sort the conditional transactions
    """
    pat = []
    timeStamps = []
    data1 = {}
    for cond in range(len(condPatterns)):
        for j in condPatterns[cond]:
            if j in data1:
                data1[j] = data1[j] + condTimeStamps[cond]
            else:
                data1[j] = condTimeStamps[cond]
    updatedDict = {}
    for m in data1:
        updatedDict[m] = _getPeriodAndSupport(data1[m], maxPer, lno)
    if tree is not None:
        _countCandidates(tree, pattern, data1)
    updatedDict = {k: v for k, v in updatedDict.items() if v[0] >= minSup and v[1] <= maxPer}
    count = 0
    for p in condPatterns:
        p1 = [v for v in p if v in updatedDict]
        trans = sorted(p1, key=lambda x: (updatedDict.get(x)[0], -x), reverse=True)
        if len(trans) > 0:
            pat.append(trans)
            timeStamps.append(condTimeStamps[count])
        count += 1
    return pat, timeStamps, updatedDict


from PAMI._candidatePatterns import CandidatePatternsMixin


class MaxPFGrowth(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Maximal periodic-frequent pattern mining with the MaxPF-growth algorithm.

    MaxPF-growth [1]_ discovers the maximal periodic-frequent patterns of a temporal database: the periodic-frequent
    patterns that have no periodic-frequent proper superset. They are the smallest set from which every
    periodic-frequent pattern can be derived (as a subset), but the supports and periodicities of the subsets are
    lost. The search is the pattern growth of PF-growth, with a second tree that stores the maximal patterns found
    so far.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction: its timestamp (an int) followed by its items, all separated by ``sep``. A data frame has a
        column ``TS`` with the timestamps and a column ``Transactions`` with the items of each transaction, as a
        list or as a string joined by ``sep``. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or
        xlsx) is detected from its extension; any other extension is read as text.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions; a float, or a str with a decimal point, is
        multiplied by the number of transactions, and a str without a decimal point is read as an int.
    maxPer : int, float or str
        Maximum periodicity (maxPer), in the unit of the timestamps. An int is used as it is; a float, or a str with
        a decimal point, is multiplied by the largest timestamp (the time span, since periods are measured in
        timestamp units).
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file, and of the items of a string in the
        ``Transactions`` column of a data frame. It does not change the output: the keys of :meth:`getPatterns` are
        the items, each followed by a space.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("MaxPFGrowth", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         largest timestamp); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    CPFPMiner : Closed periodic-frequent patterns.
    PFPGrowth : All periodic-frequent patterns.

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

    A periodic-frequent pattern :math:`X` is maximal if no :math:`Y \supset X` is periodic-frequent. The
    maximal-pattern tree (MP-tree) is a prefix tree that stores the maximal patterns found so far, each as a path
    of item ranks in ascending order.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    MaxPF-growth is the pattern growth of PF-growth combined with a subset test against the MP-tree, which skips
    every branch whose patterns are all subsets of a maximal pattern already found. The algorithm has the
    following steps.

    1. *Support and periodicity of the items.* One scan computes the support and the periodicity of every item;
       the items with support at least minSup and periodicity at most maxPer are ranked in descending order of
       support (ties in descending order of name).
    2. *Construction of the PF-tree.* The ranked items of every transaction are inserted as a path, and the
       timestamp of the transaction is appended to the tail node of the path.
    3. *Conditional databases.* The items of a tree are processed in ascending order of support. For an item
       :math:`x` of the tree of a suffix :math:`S`, the prefix paths of the nodes of :math:`x`, with their
       timestamps, form the conditional database of :math:`P = \{x\} \cup S`; the items whose collected
       timestamps fail minSup or maxPer are removed, since by the anti-monotonicity of support and periodicity
       none of their supersets is periodic-frequent.
    4. *Subset pruning.* Let :math:`T` be the set of the items that remain in the conditional database. Every
       periodic-frequent pattern of the branch of :math:`P` is a subset of :math:`P \cup T`; hence, if
       :math:`P \cup T` is a subset of a pattern of the MP-tree, the branch contains no new maximal pattern and is
       skipped.
    5. *Maximal patterns.* Otherwise, if the conditional database is empty, :math:`P` has no periodic-frequent
       extension in this branch; it is inserted into the MP-tree and output with the support and periodicity of
       :math:`x`. If it is not empty, the conditional tree is built and mined recursively.
    6. *Removal of the item.* After :math:`x` has been processed, its nodes are removed and their timestamps are
       appended to their parents, as in PF-growth++.

    *Invariant.* The MP-tree contains exactly the patterns output so far, and a pattern is inserted only after the
    test of step 4 has shown that it, together with every item that could still extend it, is not a subset of a
    pattern already in the MP-tree.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2). The first scan keeps bread (support
    5, periodicity 2) and milk (4, 2), and the tree is the path bread:{3}, milk:{1, 2, 4, 6}. Milk is processed
    first; its conditional database {(bread):{1, 2, 4, 6}} keeps bread, the set {milk, bread} is not in the empty
    MP-tree, and the recursion on (milk, bread) finds an empty conditional database, so that {bread, milk} is
    inserted into the MP-tree and output with support 4 and periodicity 2. For bread, the set {bread} is a subset
    of {bread, milk}, so that its branch is skipped. One maximal pattern is found.

    References
    ----------
    .. [1] R. U. Kiran, Y. Watanobe, B. Chaudhury, K. Zettsu, M. Toyoda and M. Kitsuregawa, "Discovering maximal
       periodic-frequent patterns in very large temporal databases," in *Proc. IEEE DSAA*, 2020, pp. 11-20.
       https://doi.org/10.1109/DSAA49011.2020.00013

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.periodicFrequentPattern.maximal.MaxPFGrowth import MaxPFGrowth
    >>> miner = MaxPFGrowth(db, minSup=3, maxPer=2)
    >>> miner.mine()
    Maximal Periodic Frequent patterns were generated successfully using MAX-PFPGrowth algorithm
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread milk ' [4, 2]

    >>> miner.getPatternsAsDataFrame().shape
    (1, 3)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.periodicFrequentPattern.maximal.MaxPFGrowth inputFile outputFile minSup maxPer [sep]
    """
    _startTime = float()
    _endTime = float()
    _minSup = str()
    _maxPer = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = 0
    _maximalTree = str()

    def __init__(self, iFile: Any, minSup: Union[int, float, str], maxPer: Union[int, float, str], sep: str='\t') -> None:
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        self._rankedUp = {}
        self._patterns = {}
        super().__init__(iFile, minSup, maxPer, sep)

    def _creatingItemSets(self) -> None:
        """
        Storing the complete Databases of the database/input file in a database variable
        :rtype: storing transactions into Database variable
        :return: None
        """
        self._Database = []
        if isinstance(self._iFile, (str, _ab._pd.DataFrame)):
            if isinstance(self._iFile, str) and _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [item.rstrip() for item in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        self._Database.append(temp)
            else:
                try:
                    _dbIO.checkColumns(self._iFile, type(self).__name__, 'temporal', cells=True)
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [item_.rstrip() for item_ in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                self._Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
        # a pattern is a set of items, so an item repeated within a transaction counts once
        self._Database = [[tr[0], *dict.fromkeys(tr[1:])] for tr in self._Database]

    def _periodicFrequentOneItem(self) -> Dict[Any, List[Union[int, float]]]:
        """
        calculates the support of each item in the dataset and assign the ranks to the items
        by decreasing support and returns the frequent items list

        :rtype: return the one-length periodic frequent patterns

        """
        data = {}
        for tr in self._Database:
            for tr1 in range(1, len(tr)):
                if tr[tr1] not in data:
                    data[tr[tr1]] = [int(tr[0]), int(tr[0]), 1]
                else:
                    data[tr[tr1]][0] = max(data[tr[tr1]][0], (int(tr[0]) - data[tr[tr1]][1]))
                    data[tr[tr1]][1] = int(tr[0])
                    data[tr[tr1]][2] += 1
        for key in data:
            data[key][0] = max(data[key][0], abs(self._lno - data[key][1]))
        self._recordCandidates((item,) for item in data)
        data = {k: [v[2], v[0]] for k, v in data.items() if v[0] <= self._maxPer and v[2] >= self._minSup}
        pfList = [k for k, v in sorted(data.items(), key=lambda x: (x[1][0], x[0]), reverse=True)]
        self._rank = dict([(index, item) for (item, index) in enumerate(pfList)])
        return data

    def _updateDatabases(self, dict1: Dict[Any, List[Union[int, float]]]) -> List[List[Union[int, float]]]:
        """
        Remove the items which are not frequent from Databases and updates the Databases with rank of items

        :param dict1: frequent items with support
        :type dict1: dictionary
        :rtype: sorted and updated transactions
        """
        list1 = []
        for tr in self._Database:
            list2 = [int(tr[0])]
            for ij in range(1, len(tr)):
                if tr[ij] in dict1:
                    list2.append(self._rank[tr[ij]])
            if len(list2) >= 2:
                basket = list2[1:]
                basket.sort()
                list2[1:] = basket[0:]
                list1.append(list2)
        return list1

    @staticmethod
    def _buildTree(data: List[List[Union[int, float]]], info: Dict[Any, List[Union[int, float]]]) -> Any:
        """
        it takes the Databases and support of each item and construct the main tree with setting root node as null

        :param data: it represents the one Databases in database
        :type data: list
        :param info: it represents the support of each item
        :type info: dictionary
        :rtype: returns root node of tree
        """

        rootNode = _Tree()
        rootNode.info = info.copy()
        for num_ in range(len(data)):
            set1 = [data[num_][0]]
            rootNode.addTransaction(data[num_][1:], set1)
        return rootNode

    def _savePeriodic(self, itemSet: List[Any]) -> List[Any]:
        """
        To convert the ranks of items in to their original item names

        :param itemSet: frequent pattern.
        :return: frequent pattern with original item names
        """
        t1 = []
        for _ in itemSet:
            t1.append(self._rankedUp[_])
        return t1

    def _convert(self, value: Union[int, float, str], size=None) -> Union[int, float]:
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

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self) -> None:
        """Mine the complete set of maximal periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """

        self._resetCandidatePatterns()
        self._patterns = {}
        self._startTime = _ab._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minSup is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        self._lno = max((int(tr[0]) for tr in self._Database), default=0)
        self._minSup = self._convert(self._minSupInput)
        self._maxPer = self._convert(self._maxPerInput, self._lno)
        # the periodicity of a pattern ends at the last timestamp of the database, not at the number of rows
        _generatedItems = self._periodicFrequentOneItem()
        _updatedDatabases = self._updateDatabases(_generatedItems)
        self._rankedUp = {}
        for x, y in self._rank.items():
            self._rankedUp[y] = x
        _info = {self._rank[k]: v for k, v in _generatedItems.items()}
        _Tree_ = self._buildTree(_updatedDatabases, _info)
        _Tree_._store, _Tree_._names = self._candidateStore(), self._rankedUp
        _Tree_._minSup, _Tree_._maxPer, _Tree_._lno = self._minSup, self._maxPer, self._lno
        self._finalPatterns = {}
        self._maximalTree = _MPTree()
        _Tree_.generatePatterns([], self._patterns, self._maximalTree)
        for x, y in self._patterns.items():
            pattern = str()
            x = self._savePeriodic(x)
            for i__ in x:
                pattern = pattern + i__ + " "
            self._finalPatterns[pattern] = y
        self._endTime = _ab._time.time()
        _process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = _process.memory_full_info().uss
        self._memoryRSS = _process.memory_info().rss
        print("Maximal Periodic Frequent patterns were generated successfully using MAX-PFPGrowth algorithm ")

    def mine(self) -> None:
        """Mine the complete set of maximal periodic-frequent patterns from the input database.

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
        self._patterns = {}
        self._startTime = _ab._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minSup is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        self._lno = max((int(tr[0]) for tr in self._Database), default=0)
        self._minSup = self._convert(self._minSupInput)
        self._maxPer = self._convert(self._maxPerInput, self._lno)
        # the periodicity of a pattern ends at the last timestamp of the database, not at the number of rows
        _generatedItems = self._periodicFrequentOneItem()
        _updatedDatabases = self._updateDatabases(_generatedItems)
        self._rankedUp = {}
        for x, y in self._rank.items():
            self._rankedUp[y] = x
        _info = {self._rank[k]: v for k, v in _generatedItems.items()}
        __Tree = self._buildTree(_updatedDatabases, _info)
        __Tree._store, __Tree._names = self._candidateStore(), self._rankedUp
        __Tree._minSup, __Tree._maxPer, __Tree._lno = self._minSup, self._maxPer, self._lno
        self._finalPatterns = {}
        self._maximalTree = _MPTree()
        __Tree.generatePatterns([], self._patterns, self._maximalTree)
        for x, y in self._patterns.items():
            pattern = str()
            x = self._savePeriodic(x)
            for _i_ in x:
                pattern = pattern + _i_ + " "
            self._finalPatterns[pattern] = y
        self._endTime = _ab._time.time()
        _process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = _process.memory_full_info().uss
        self._memoryRSS = _process.memory_info().rss
        print("Maximal Periodic Frequent patterns were generated successfully using MAX-PFPGrowth algorithm ")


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
        """Return the maximal periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the key of :meth:`getPatterns` without its trailing space) and ``Support``,
            ``Periodicity``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Periodicity`` (int) -- largest period of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.rstrip(' '), b[0], b[1]])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])
        return dataFrame

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the maximal periodic-frequent patterns to a file.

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
            s1 = x.replace(' ', '\t').strip() + ":" + str(y[0]) + ":" + str(y[1])
            writer.write("%s \n" % s1)

    def getPatterns(self) -> Dict[str, Tuple[int, int]]:
        """Return the maximal periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, each followed by a space) to the list ``[support, periodicity]`` of the pattern (list of int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of maximal periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Maximal Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = MaxPFGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = MaxPFGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Maximal Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.periodicFrequentPattern.maximal.MaxPFGrowth inputFile outputFile minSup maxPer [sep]")
        _ab._sys.exit(1)
