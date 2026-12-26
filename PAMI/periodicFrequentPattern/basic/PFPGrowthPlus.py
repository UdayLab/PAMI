"""PFPGrowthPlus: periodic-frequent pattern mining in temporal databases.

The algorithm is implemented by the class :class:`PFPGrowthPlus`.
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

from PAMI.periodicFrequentPattern.basic import abstract as _ab
import pandas as pd
from deprecated import deprecated

from PAMI.periodicFrequentPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
from PAMI import _databaseIO as _dbIO

_maxPer = float()
_minSup = float()
_lno = int()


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
            To maintain the timestamps of transaction at the end of the branch
        parent : node
            To maintain the parent of every node
        children : list
            To maintain the children of node

    :Methods:

        addChild(itemName)
            storing the children to their respective parent nodes
    """

    def __init__(self, item, children) -> None:
        self.item = item
        self.children = children
        self.parent = None
        self.timeStamps = []

    def addChild(self, node) -> None:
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

        addTransaction(transaction)
            creating transaction as a branch in frequentPatternTree
        getConditionalPatterns(Node)
            generates the conditional patterns from tree for specific node
        conditionalTransactions(prefixPaths,Support)
            takes the prefixPath of a node and support at child of the path and extract the frequent items from
            prefixPaths and generates prefixPaths with items which are frequent
        remove(Node)
            removes the node from tree once after generating all the patterns respective to the node
        generatePatterns(Node)
            tarts from the root node of the tree and mines the periodic-frequent patterns
    """

    def __init__(self) -> None:
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # the candidate store of the miner and the item name of each rank; the miner sets them
        self._store = None
        self._names = None

    def addTransaction(self, transaction, tid) -> None:
        """
        adding transaction into tree

        :param transaction : it represents the one transaction in database
        :type transaction : list
        :param tid : represents the timestamp of transaction
        :type tid : list
        :return: None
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

    def getConditionalPatterns(self, alpha, pattern=()) -> Tuple[List[List], List[List], Dict]:
        """
        generates all the conditional patterns of respective node

        :param alpha : it represents the Node in tree
        :type alpha : Node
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
        finalPatterns, finalSets, info = self.conditionalTransactions(finalPatterns, finalSets, pattern)
        return finalPatterns, finalSets, info

    @staticmethod
    def generateTimeStamps(node) -> List:
        finalTimeStamps = node.timeStamps
        return finalTimeStamps

    def removeNode(self, nodeValue):
        """
        removing the node from tree

        :param nodeValue : it represents the node in tree
        type nodeValue : node
        """
        for i in self.summaries[nodeValue]:
            i.parent.timeStamps = i.parent.timeStamps + i.timeStamps
            del i.parent.children[nodeValue]

    def getTimeStamps(self, alpha):
        """
        to get all the timestamps related to a node in tree

        :param alpha: node of a tree
        :return: timestamps of a node
        """
        temporary = []
        for i in self.summaries[alpha]:
            temporary += i.timeStamps
        return temporary

    @staticmethod
    def getSupportAndPeriod(timeStamps):
        """
        calculates the support and periodicity with list of timestamps

        :param timeStamps : timestamps of a pattern.
        :type timeStamps : list
        """
        global _maxPer, _lno
        timeStamps.sort()
        cur = 0
        per = 0
        sup = 0
        for j in range(len(timeStamps)):
            per = max(per, timeStamps[j] - cur)
            if per > _maxPer:
                return [0, 0]
            cur = timeStamps[j]
            sup += 1
        per = max(per, _lno - cur)
        return [sup, per]

    def conditionalTransactions(self, conditionalPatterns, conditionalTimeStamps, pattern=()):
        """
        It generates the conditional patterns with periodic frequent items

        :param conditionalPatterns : conditionalPatterns generated from conditionalPattern method for respective node
        type conditionalPatterns : list
        :param conditionalTimeStamps : represents the timestamps of conditional patterns of a node
        :type conditionalTimeStamps : list
        """
        global _maxPer, _minSup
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
        updatedDictionary = {k: v for k, v in updatedDictionary.items() if v[0] >= _minSup and v[1] <= _maxPer}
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
        generates the patterns

        :param prefix : forms the combination of items
        :type prefix : list
        """
        for i in sorted(self.summaries, key=lambda x: (self.info.get(x)[0], -x)):
            pattern = prefix[:]
            pattern.append(i)
            yield pattern, self.info[i]
            patterns, timeStamps, info = self.getConditionalPatterns(i, pattern=pattern)
            conditionalTree = _Tree()
            conditionalTree._store, conditionalTree._names = self._store, self._names
            conditionalTree.info = info.copy()
            for pat in range(len(patterns)):
                conditionalTree.addTransaction(patterns[pat], timeStamps[pat])
            if len(patterns) > 0:
                for q in conditionalTree.generatePatterns(pattern):
                    yield q
            self.removeNode(i)


from PAMI._candidatePatterns import CandidatePatternsMixin


class PFPGrowthPlus(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Periodic-frequent pattern mining with the PF-growth++ algorithm.

    PF-growth++ [1]_ discovers the complete set of periodic-frequent patterns in a temporal database with the
    pattern growth of PF-growth, but adds local periodicity pruning: while the periods of an item are computed in a
    conditional database, the computation stops as soon as one period exceeds maxPer, so that an aperiodic item is
    discarded without scanning all its timestamps.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("PFPGrowthPlus", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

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
    PFPGrowth : PF-growth without local periodicity pruning.
    PSGrowth : Pattern growth over period summaries.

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

    A PF-tree is a prefix tree whose root is empty and whose every other node stores an item; the last node of
    the path of a transaction (its tail node) stores the timestamp of the transaction. Local periodicity pruning
    rests on the observation that :math:`per(X) > maxPer` is established as soon as one period exceeds maxPer,
    since the periodicity is the largest period.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    PF-growth++ follows the pattern growth of PF-growth over a PF-tree whose timestamps are kept in the tail nodes,
    and it computes every periodicity incrementally, so that an aperiodic item is rejected at its first period
    that exceeds maxPer. The algorithm has the following steps.

    1. *Support and periodicity of the items.* One scan keeps, for every item, its support, its last timestamp
       and its largest period so far. An item that first occurs after the timestamp maxPer is never entered, and
       an item is deleted as soon as a gap between two of its consecutive timestamps exceeds maxPer; the period
       :math:`ts_{fin} - ts_m` is added at the end. The items with support at least minSup and periodicity at
       most maxPer are ranked in descending order of support (ties in descending order of name).
    2. *Construction of the PF-tree.* The ranked items of every transaction are inserted as a path from the root,
       and the timestamp of the transaction is appended to the tail node of the path. The nodes of every item are
       listed in a header table.
    3. *Pattern growth.* The items are processed in ascending order of support. For an item :math:`x` of the tree
       of a suffix :math:`S`, the pattern :math:`\{x\} \cup S` is output with the support and periodicity of
       :math:`x` in that tree. The prefix paths of the nodes of :math:`x`, each with the timestamps of its node,
       form the conditional database; the timestamps that it collects for an item :math:`y` are those of
       :math:`\{y, x\} \cup S`. Their periods are computed in ascending order of time, and the computation stops
       at the first period above maxPer; the items whose support is below minSup or whose computation stopped
       are removed, since by the anti-monotonicity of support and periodicity no superset of them can be
       periodic-frequent. The remaining items form the conditional tree, which is mined recursively.
    4. *Removal of the item.* After the conditional tree of :math:`x` has been mined, every node of :math:`x`,
       which is a leaf at that moment, is removed and its timestamps are appended to its parent, so that the
       tail-node timestamps of the remaining tree again describe the transactions without :math:`x`.
    5. *Termination.* A branch ends when a conditional database is empty. The patterns are decoded into item
       names, each followed by a tab, and returned by :meth:`getPatterns`.

    *Invariant.* Before an item :math:`x` is processed, all items that follow it in the rank order have been
    removed, so that the nodes of :math:`x` are leaves and the timestamps below them are exactly those of the
    transactions of the conditional database that contain their prefix paths together with :math:`x`.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2, :math:`ts_{fin} = 6`). In the first
    scan, jam first occurs at timestamp 4 > maxPer and is never entered, and butter is deleted at timestamp 6,
    whose gap of 3 from timestamp 3 exceeds maxPer; bread (support 5, periodicity 2) and milk (4, 2) remain. The
    tree is the path bread:{3}, milk:{1, 2, 4, 6}. Milk is processed first and output; its conditional database
    {(bread):{1, 2, 4, 6}} yields (milk, bread) with support 4 and periodicity 2. Milk is then removed, so that
    the node of bread holds {1, 2, 3, 4, 6}, and bread is output with support 5 and periodicity 2.

    References
    ----------
    .. [1] R. U. Kiran, M. Kitsuregawa and P. K. Reddy, "Efficient discovery of periodic-frequent patterns in very
       large databases," *Journal of Systems and Software*, vol. 112, pp. 110-121, 2016.
       https://doi.org/10.1016/j.jss.2015.10.035

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.periodicFrequentPattern.basic.PFPGrowthPlus import PFPGrowthPlus
    >>> miner = PFPGrowthPlus(db, minSup=3, maxPer=2)
    >>> miner.mine()
    periodic-frequent patterns were generated successfully using PFPGrowth++ algorithm
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread\t' [5, 2]
    'milk\t' [4, 2]
    'milk\tbread\t' [4, 2]

    Every item of a key is followed by a tab. As a data frame, with the columns ``Patterns``, ``Support`` and
    ``Periodicity``:

    >>> miner.getPatternsAsDataFrame().shape
    (3, 3)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.periodicFrequentPattern.basic.PFPGrowthPlus inputFile outputFile minSup maxPer [sep]
    """

    _minSup = str()
    _maxPer = str()
    _startTime = float()
    _endTime = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []
    _rank = {}
    _rankedUp = {}
    _lno = 0

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        :return: None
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
                    if temp:
                        self._Database.append(temp)
            else:
                try:
                    _dbIO.checkColumns(self._iFile, type(self).__name__, 'temporal', cells=True)
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                self._Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

        # the last timestamp of the database ends the periodicity of every pattern
        self._lno = max((int(x[0]) for x in self._Database), default=0)

    def _periodicFrequentOneItem(self) -> Tuple[Dict, List]:
        """
        calculates the support of each item in the dataset and assign the ranks to the items
        by decreasing support and returns the frequent items list

        """
        data = {}
        for tr in self._Database:
            n = int(tr[0])
            for i in range(1, len(tr)):
                if n <= self._maxPer:
                    if tr[i] not in data:
                        data[tr[i]] = [int(tr[0]), int(tr[0]), 1]
                    else:
                        data[tr[i]][0] = max(data[tr[i]][0], (int(tr[0]) - data[tr[i]][1]))
                        data[tr[i]][1] = int(tr[0])
                        data[tr[i]][2] += 1
                else:
                    if tr[i] in data:
                        lp = abs(n - data[tr[i]][1])
                        if lp > self._maxPer:
                            del data[tr[i]]
                        else:
                            data[tr[i]][0] = max(data[tr[i]][0], lp)
                            data[tr[i]][1] = int(tr[0])
                            data[tr[i]][2] += 1
        for key in data:
            data[key][0] = max(data[key][0], self._lno - data[key][1])
        # an item first seen after maxPer, or deleted when a period exceeds maxPer, was tested and rejected too
        self._recordCandidates((item,) for item in dict.fromkeys(i for tr in self._Database for i in tr[1:]))
        data = {k: [v[2], v[0]] for k, v in data.items() if v[0] <= self._maxPer and v[2] >= self._minSup}
        genList = [k for k, v in sorted(data.items(), key=lambda x: (x[1][0], x[0]), reverse=True)]
        self._rank = dict([(index, item) for (item, index) in enumerate(genList)])
        # genList=[k for k,v in sorted(data.items(),key=lambda x: (x[1][0],x[0]),reverse=True)]
        return data, genList

    def _updateTransactions(self, dict1) -> List:  
        """
        remove the items which are not frequent from transactions and updates the transactions with rank of items

        :param dict1 : frequent items with support
        :type dict1 : dictionary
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
    def _buildTree(data, info) -> _Tree:
        """
        It takes the transactions and support of each item and construct the main tree with setting root node as null

        :param data : it represents the one transaction in database
        :type data : list
        :param info : it represents the support of each item
        :type info : dictionary
        """
        rootNode = _Tree()
        rootNode.info = info.copy()
        for i in range(len(data)):
            set1 = [data[i][0]]
            rootNode.addTransaction(data[i][1:], set1)
        return rootNode

    def _savePeriodic(self, itemSet) -> str:
        """
        To convert item ranks into original item names

        :param itemSet: periodic-frequent pattern
        :return: original itemSet
        """
        t1 = str()
        for i in itemSet:
            t1 = t1 + self._rankedUp[i] + "\t"
        return t1

    def _convert(self, value, size=None) -> Union[int, float]:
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
    
    def mine(self) -> None:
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
        global _minSup, _maxPer, _lno
        self._startTime = _ab._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minSup is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)
        self._maxPer = self._convert(self._maxPerInput, self._lno)
        _minSup, _maxPer, _lno = self._minSup, self._maxPer, self._lno
        generatedItems, pfList = self._periodicFrequentOneItem()
        updatedTransactions = self._updateTransactions(generatedItems)
        self._rankedUp = {}
        for x, y in self._rank.items():
            self._rankedUp[y] = x
        info = {self._rank[k]: v for k, v in generatedItems.items()}
        Tree = self._buildTree(updatedTransactions, info)
        Tree._store, Tree._names = self._candidateStore(), self._rankedUp
        patterns = Tree.generatePatterns([])
        self._finalPatterns = {}
        for i in patterns:
            x = self._savePeriodic(i[0])
            self._finalPatterns[x] = i[1]
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryRSS = float()
        self._memoryUSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("periodic-frequent patterns were generated successfully using PFPGrowth++ algorithm ")

    def startMine(self) -> None:
        """Mine the complete set of periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()
        # global _minSup, _maxPer, _lno
        # self._startTime = _ab._time.time()
        # if self._iFile is None:
        #     raise Exception("Please enter the file path or file name:")
        # if self._minSup is None:
        #     raise Exception("Please enter the Minimum Support")
        # self._creatingItemSets()
        # self._minSup = self._convert(self._minSup)
        # self._maxPer = self._convert(self._maxPer)
        # _minSup, _maxPer, _lno = self._minSup, self._maxPer, len(self._Database)
        # generatedItems, pfList = self._periodicFrequentOneItem()
        # updatedTransactions = self._updateTransactions(generatedItems)
        # for x, y in self._rank.items():
        #     self._rankedUp[y] = x
        # info = {self._rank[k]: v for k, v in generatedItems.items()}
        # Tree = self._buildTree(updatedTransactions, info)
        # patterns = Tree.generatePatterns([])
        # self._finalPatterns = {}
        # for i in patterns:
        #     x = self._savePeriodic(i[0])
        #     self._finalPatterns[x] = i[1]
        # self._endTime = _ab._time.time()
        # process = _ab._psutil.Process(_ab._os.getpid())
        # self._memoryRSS = float()
        # self._memoryUSS = float()
        # self._memoryUSS = process.memory_full_info().uss
        # self._memoryRSS = process.memory_info().rss
        # print("periodic-frequent patterns were generated successfully using PFPGrowth++ algorithm ")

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
        """Return the periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the key of :meth:`getPatterns` without its trailing tab) and ``Support``,
            ``Periodicity``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Periodicity`` (int) -- largest period of the pattern
        """

        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.rstrip('\t'), b[0], b[1]])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])
        return dataframe

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the periodic-frequent patterns to a file.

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
            s1 = x + ":" + str(y[0]) + ":" + str(y[1])
            #s1 = x.replace(' ','\t').strip() + ":" + str(y[0]) + ":" + str(y[1])
            writer.write("%s \n" % s1)

    def getPatterns(self) -> Dict[str, Tuple[int, int]]:
        """Return the periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, each followed by a tab) to the list ``[support, periodicity]`` of the pattern (list of int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = PFPGrowthPlus(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = PFPGrowthPlus(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.periodicFrequentPattern.basic.PFPGrowthPlus inputFile outputFile minSup maxPer [sep]")
        _ab._sys.exit(1)
