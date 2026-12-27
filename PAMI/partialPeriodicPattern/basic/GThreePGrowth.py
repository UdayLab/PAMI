"""GThreePGrowth: partial periodic pattern mining with a relative periodic support in temporal databases.

The algorithm is implemented by the class :class:`GThreePGrowth`.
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

from pandas.core.arrays import period
import deprecated
from PAMI.partialPeriodicPattern.basic import Gabstract as _abstract
from typing import List, Dict, Tuple, Set, Union, Any, Generator
import validators as _validators
from urllib.request import urlopen as _urlopen
import sys as _sys
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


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

    def __init__(self, item: int, children: list)-> None:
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
            starts from the root node of the tree and mines the frequent patterns

    """

    def __init__(self, miner=None) -> None:
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # the miner that builds the tree: its thresholds, the supports of the items, the names of the ranked items
        # and its store of candidates (kept per miner, so that two miners can run at the same time)
        self.miner = miner

    def _addTransaction(self, transaction: list, tid: list) -> None:
        """
        adding transaction into tree

        :param transaction : it represents the one transactions in database
        :type transaction : list
        :param tid : represents the timestamp of transaction
        :type tid : list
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

    def _getConditionalPatterns(self, alpha, pattern) -> Tuple[list, list, dict]:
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
        finalPatterns, finalSets, info = self._conditionalTransactions(finalPatterns, finalSets, pattern)
        return finalPatterns, finalSets, info

    def _generateTimeStamps(self, node) -> list:
        finalTs = node.timeStamps
        return finalTs

    def _removeNode(self, nodeValue) -> None:
        """
        removing the node from tree

        :param nodeValue : it represents the node in tree
        :type nodeValue : node
        """
        for i in self.summaries[nodeValue]:
            i.parent.timeStamps = i.parent.timeStamps + i.timeStamps
            del i.parent.children[nodeValue]

    def _getTimeStamps(self, alpha) -> list:
        """
        Returns the timeStamps of a node

        :param alpha: node of tree
        :return: timeStamps of a node

        """
        temporary = []
        for i in self.summaries[alpha]:
            temporary += i.timeStamps
        return temporary

    def _getPeriodicSupport(self, timeStamps, pattern) -> List[float]:
        """
        calculates the support and periodicity with list of timestamps

        :param timeStamps : timestamps of a pattern
        :type timeStamps : list
        """
        timeStamps.sort()
        per = 0
        sup = 0
        for i in range(len(timeStamps) - 1):
            j = i + 1
            if abs(timeStamps[j] - timeStamps[i]) <= self.miner._period:
                per += 1
            sup += 1
        l = []
        for i in pattern:
            l.append(self.miner._frequentList[i])
        # a pattern with an item of support 1 has no gap, hence no periodic occurrence
        rs = per / (min(l) - 1) if min(l) > 1 else 0
        return [per, rs]

    def _conditionalTransactions(self, conditionalPatterns, conditionalTimeStamps, temp) -> Tuple[list, list, dict]:
        """
        It generates the conditional patterns with periodic frequent items

        :param conditionalPatterns : conditional_patterns generated from condition_pattern method for
                                        respective node
        :type conditionalPatterns : list
        :param conditionalTimeStamps : represents the timestamps of conditional patterns of a node
        :type conditionalTimeStamps : list
        """
        miner = self.miner
        patterns = []
        timeStamps = []
        data1 = {}
        for i in range(len(conditionalPatterns)):
            for j in conditionalPatterns[i]:
                if j in data1:
                    data1[j] = data1[j] + conditionalTimeStamps[i]
                else:
                    data1[j] = conditionalTimeStamps[i]
        # the periodic support of every item of the conditional database is computed and tested: each is a
        # candidate temp + [m]
        candidates = miner._candidatePatterns
        candidates.count += len(data1)
        if candidates.patterns is not None:
            base = tuple(miner._rankdup[x] for x in temp)
            for m in data1:
                candidates.patterns.setdefault(base + (miner._rankdup[m],), None)
        updatedDictionary = {}
        for m in data1:
            updatedDictionary[m] = self._getPeriodicSupport(data1[m], temp + [m])
        updatedDictionary = {k: v for k, v in updatedDictionary.items() if v[0] >= miner._minPS}
        count = 0
        for p in conditionalPatterns:
            p1 = [v for v in p if v in updatedDictionary]
            trans = sorted(p1, key=lambda x: (updatedDictionary.get(x), -x), reverse=True)
            if len(trans) > 0:
                patterns.append(trans)
                timeStamps.append(conditionalTimeStamps[count])
            count += 1
        return patterns, timeStamps, updatedDictionary

    def _generatePatterns(self, prefix) -> Generator[Tuple[list, dict], None, None]:
        """generates the patterns

        :param prefix : forms the combination of items
        :type prefix : list
        """
        minPS, relativePS = self.miner._minPS, self.miner._relativePS
        for i in sorted(self.summaries, key=lambda x: (self.info.get(x), -x)):
            pattern = prefix[:]
            pattern.append(i)
            # only the periodic support is anti-monotone: a pattern below relativePS is not reported, but its
            # supersets can still reach relativePS, so that it is extended whenever it reaches minPS
            if self.info[i][0] >= minPS:
                if self.info[i][1] >= relativePS:
                    yield pattern, self.info[i]
                patterns, timeStamps, info = self._getConditionalPatterns(i, pattern)
                conditionalTree = _Tree(self.miner)
                conditionalTree.info = info.copy()
                for pat in range(len(patterns)):
                    conditionalTree._addTransaction(patterns[pat], timeStamps[pat])
                if len(patterns) > 0:
                    for q in conditionalTree._generatePatterns(pattern):
                        yield q
            self._removeNode(i)


from PAMI._candidatePatterns import CandidatePatternsMixin


class GThreePGrowth(CandidatePatternsMixin, _abstract._partialPeriodicPatterns):
    r"""Partial periodic pattern mining with a relative periodic support (generalized 3P-growth).

    GThreePGrowth extends 3P-growth [1]_ with a second threshold, the relative periodic support, which divides the
    periodic support of a pattern by the number of gaps of its least frequent item. A pattern is reported if its
    periodic support reaches minPS and its relative periodic support reaches relativePS, so that patterns made of a
    frequent and a rare item are judged relative to the rare item.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction: its timestamp (an int) followed by its items, all separated by ``sep``. A data frame has a
        column ``TS`` with the timestamps and a column ``Transactions`` with the items of each transaction, as a
        list or as a string joined by ``sep``. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or
        xlsx) is detected from its extension; any other extension is read as text.
    minPS : int, float or str
        Minimum periodic support (minPS). An int is a count; a float, or a str with a decimal point, is multiplied
        by the number of transactions; a str ending in ``%`` is a percentage of the number of transactions
        (``'40%'`` is 0.4 times it), and any other str is read as an int.
    maxPer : int, float or str
        Maximum inter-arrival time (period) of a periodic occurrence, in the unit of the timestamps. An int is used
        as it is; a float, a str with a decimal point or a str ending in ``%`` is a proportion of the largest
        timestamp, and any other str is read as an int.
    relativePS : float
        Minimum relative periodic support, in [0, 1]; False is 0.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GThreePGrowth", ...)``,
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
       - ``relativePS``: a number in (0, 1].
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``period`` (use ``maxPer``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    PPPGrowth : 3P-growth without the relative periodic support.
    PPP_ECLAT : Depth-first search over timestamp sets.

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

    The relative periodic support of a pattern :math:`X` is
    :math:`RPS(X) = PS(X) / (\min_{i \in X} sup(i) - 1)`, where :math:`sup(i)` is the number of transactions that
    contain the item :math:`i`; it is 0 if an item of :math:`X` has support 1, and single items are given
    :math:`RPS = 1`. A pattern is reported if :math:`PS(X) \geq minPS` and :math:`RPS(X) \geq relativePS`. The
    value of a single item in :meth:`getPatterns` is ``[PS, 1, support]`` and that of a longer pattern is
    ``[PS, RPS]``. A candidate is a pattern whose periodic support the algorithm computes and compares with
    minPS.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    The algorithm is the pattern growth of 3P-growth over a prefix tree whose timestamps are kept in the last node
    of every transaction; the relative periodic support only filters the output. The algorithm has the following
    steps.

    1. *Single items.* One scan of the database computes, for every item, its support and its periodic support,
       the latter incrementally from the difference between the timestamps of two consecutive occurrences; the
       transactions are scanned in ascending order of timestamp, so that the input need not be sorted. The items
       whose periodic support is below
       minPS are removed, and the others are ranked in descending order of periodic support (ties in descending
       order of support).
    2. *Construction of the tree.* Every transaction, reduced to the ranked items and sorted by rank, is inserted as
       a path from the root, and its timestamp is appended to the last node of the path; a table maps every item to
       its nodes.
    3. *Pattern growth.* The items of the tree of a pattern :math:`P` (initially empty) are processed in ascending
       order of periodic support. For an item :math:`x` with :math:`PS(P \cup \{x\}) \geq minPS`, the pattern
       :math:`P \cup \{x\}` is reported if its relative periodic support reaches relativePS, and the prefix paths of
       the nodes of :math:`x`, each with the timestamps of its node, form its conditional pattern base. For every
       item :math:`y` of the base, :math:`PS(P \cup \{x, y\})` and :math:`RPS(P \cup \{x, y\})` are computed from
       the timestamps of the paths that contain :math:`y`; the items with :math:`PS < minPS` are removed, and the
       remaining paths form the conditional tree of :math:`P \cup \{x\}`, which is mined recursively.
    4. *Removal of a node.* After :math:`x` has been processed, the timestamps of its nodes are appended to their
       parents and the nodes are deleted, so that the items processed next see the timestamps of every transaction
       that contains them.

    *Pruning.* Since the periodic support is anti-monotone, an extension below minPS has no partial periodic
    superset, and its subtree is pruned. The relative periodic support is not anti-monotone, because the
    denominator :math:`\min_{i \in X} sup(i) - 1` can decrease when an item is added; a pattern that reaches minPS
    but not relativePS is therefore not reported but is still extended, so that its supersets that reach both
    thresholds are found.

    *Invariant.* When an item :math:`x` is processed, the timestamps stored in its nodes are exactly the timestamps
    of the transactions of the current conditional database that contain :math:`x`, since every item below
    :math:`x` on a path has already been removed and has passed its timestamps up.

    *Running example* (the database of the Examples, minPS = 2, maxPer = 2, relativePS = 0.5). The first scan
    gives bread :math:`PS = 4` (support 5), milk :math:`PS = 3` (support 4), butter :math:`PS = 1` and jam
    :math:`PS = 0`, so butter and jam are removed. The tree is the path bread, milk, in which the node of milk
    stores the timestamps 1, 2, 4 and 6 and the node of bread stores 3. Milk is processed first and reported as
    ``[3, 1, 4]``; its conditional pattern base {(bread): (1, 2, 4, 6)} gives
    :math:`PS(\{milk, bread\}) = 3` and :math:`RPS = 3 / (4 - 1) = 1.0`, so that {milk, bread} is reported. After
    the removal of milk the node of bread stores all five timestamps, and bread is reported as ``[4, 1, 5]``.
    :meth:`getNumberOfCandidates` returns 5: the four items of the first scan and {milk, bread}.

    References
    ----------
    .. [1] R. U. Kiran, H. Shang, M. Toyoda and M. Kitsuregawa, "Discovering partial periodic itemsets in temporal
       databases," in *Proc. SSDBM*, 2017, article 30, pp. 1-6. https://doi.org/10.1145/3085504.3085535

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.partialPeriodicPattern.basic.GThreePGrowth import GThreePGrowth
    >>> miner = GThreePGrowth(db, minPS=2, maxPer=2, relativePS=0.5)
    >>> miner.mine()
    Partial Periodic Patterns were generated successfully using Generalized 3PGrowth algorithm
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread ' [4, 1, 5]
    'milk ' [3, 1, 4]
    'milk bread ' [3, 1.0]

    {bread, milk} has :math:`PS = 3` and :math:`RPS = 3 / (4 - 1) = 1.0`. The data frame has the columns
    ``Patterns`` and ``periodicSupport``, the latter holding the lists:

    >>> miner.getPatternsAsDataFrame().shape
    (3, 2)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.partialPeriodicPattern.basic.GThreePGrowth inputFile outputFile minPS maxPer relativePS [sep]
    """
    _minPS = float()
    _period = float()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = 0

    @_renamedParameters('period')
    def __init__(self, iFile, minPS, maxPer, relativePS, sep='\t'):
        self._relativePS = {}
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        self._rankdup = {}
        super().__init__(iFile, minPS, maxPer, relativePS, sep)

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, (str, _abstract._pd.DataFrame)):
            if isinstance(self._iFile, str) and _validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        self._Database.append(temp)
                self._lno = len(self._Database)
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
                    self._lno = len(self._Database)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
        # a pattern is a set of items, so an item repeated within a transaction counts once
        self._Database = [[tr[0], *dict.fromkeys(tr[1:])] for tr in self._Database]

    def _partialPeriodicOneItem(self) -> Tuple[dict, List[str]]:
        """
        calculates the support of each item in the dataset and assign the ranks to the items
        by decreasing support and returns the frequent items list

        """
        data = {}
        # convert from the user's inputs, so that a second mine() gives the same result
        if not hasattr(self, '_minPSInput'):
            self._minPSInput, self._periodInput = self._minPS, self._period
        # a float period is a fraction of the largest timestamp, since periods are measured in its unit
        self._period = self._convert(self._periodInput, max((int(line[0]) for line in self._Database if line), default=0))
        self._minPS = self._convert(self._minPSInput)
        self._relativePS = float(self._relativePS)
        self._frequentList = {}
        # the periodic support is counted from consecutive occurrences, so the transactions are scanned in
        # ascending order of timestamp, whatever the order of the input (a stable sort keeps equal timestamps)
        for tr in sorted(self._Database, key=lambda tr: int(tr[0])):
            for i in range(1, len(tr)):
                if tr[i] not in data:
                    data[tr[i]] = [0, int(tr[0]), 1]
                else:
                    lp = int(tr[0]) - data[tr[i]][1]
                    if lp <= self._period:
                        data[tr[i]][0] += 1
                    data[tr[i]][1] = int(tr[0])
                    data[tr[i]][2] += 1
        # the first scan computes the periodic support of every item of the database: each is a candidate
        self._recordCandidates((item,) for item in data)
        data = {k: [v[0], 1, v[2]] for k, v in data.items() if v[0] >= self._minPS}
        pfList = [k for k, v in sorted(data.items(), key=lambda x: x[1], reverse=True)]
        self._rank = dict([(index, item) for (item, index) in enumerate(pfList)])
        for x, y in self._rank.items():
            self._frequentList[y] = data[x][2]
        return data, pfList

    def _updateTransactions(self, dict1) -> List[list]:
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

    def _buildTree(self, data, info) -> str:
        """
        it takes the transactions and support of each item and construct the main tree with setting root
                            node as null

        :param data : it represents the one transactions in database
        :type data : list
        :param info : it represents the support of each item
        :type info : dictionary
        """
        rootNode = _Tree(self)
        rootNode.info = info.copy()
        for i in range(len(data)):
            set1 = [data[i][0]]
            rootNode._addTransaction(data[i][1:], set1)
        return rootNode

    def _savePeriodic(self, itemset) -> str:
        """
        To convert the pattern with its original item name

        :param itemset: partial periodic pattern.
        :return: pattern with original item name
        """
        temp = str()
        for i in itemset:
            temp = temp + self._rankdup[i] + " "
        return temp

    def _convert(self, value, size=None) -> float:
        """
        To convert the given user specified value

        :param value: user specified value
        :param size: the number that a proportion is multiplied by (default: the number of transactions)
        :return: converted value
        """
        # a count (minPS) is a proportion of the number of transactions, a time (period) of the largest
        # timestamp: the caller passes that size
        if size is None:
            size = len(self._Database)
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (size * value)
        if type(value) is str:
            if value.endswith('%'):
                value = (size * float(value[:-1]) / 100)
            elif '.' in value:
                value = (size * float(value))
            else:
                value = int(value)
        return value

    def startMine(self) -> None:
        """Mine the complete set of partial periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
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
        self._startTime = float()
        self._startTime = _abstract._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minPS is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        generatedItems, pfList = self._partialPeriodicOneItem()
        updatedTransactions = self._updateTransactions(generatedItems)
        self._rankdup = {}
        for x, y in self._rank.items():
            self._rankdup[y] = x
        info = {self._rank[k]: v for k, v in generatedItems.items()}
        Tree = self._buildTree(updatedTransactions, info)
        patterns = Tree._generatePatterns([])
        self._finalPatterns = {}
        for i in patterns:
            s = self._savePeriodic(i[0])
            self._finalPatterns[s] = i[1]
        self._endTime = float()
        self._endTime = _abstract._time.time()
        process = _abstract._psutil.Process(_abstract._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Partial Periodic Patterns were generated successfully using Generalized 3PGrowth algorithm ")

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

    def getPatternsAsDataFrame(self):
        """Return the partial periodic patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the items of the pattern joined by a space) and ``periodicSupport``:

            * ``periodicSupport`` (list) -- ``[PS, 1, support]`` or ``[PS, RPS]``
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.rstrip(' '), b])
        dataFrame = _abstract._pd.DataFrame(data, columns=['Patterns', 'periodicSupport'])
        return dataFrame

    def save(self, outFile: str, fileFormat: str = "csv"):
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
            s1 = x + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the partial periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, each followed by a space) to ``[PS, 1, support]`` for a single item and ``[PS, RPS]`` (int, float) for a longer pattern (list).
        """
        return self._finalPatterns
    def printResults(self) -> None:
        """Print the number of partial periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Partial Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())



if __name__ == "__main__":
    _ap = str()
    if len(_sys.argv) == 6 or len(_sys.argv) == 7:
        if len(_sys.argv) == 7:
            _ap = GThreePGrowth(_sys.argv[1], _sys.argv[3], _sys.argv[4], _sys.argv[5], _sys.argv[6])
        if len(_sys.argv) == 6:
            _ap = GThreePGrowth(_sys.argv[1], _sys.argv[3], _sys.argv[4], _sys.argv[5])
        _ap.mine()
        _Patterns = _ap.getPatterns()
        print("Total number of Partial Periodic Patterns:", len(_Patterns))
        _ap.save(_sys.argv[2])
        _memUSS = _ap.getMemoryUSS()
        print("Total Memory in USS:", _memUSS)
        _memRSS = _ap.getMemoryRSS()
        print("Total Memory in RSS", _memRSS)
        _run = _ap.getRuntime()
        print("Total ExecutionTime in seconds:", _run)
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.partialPeriodicPattern.basic.GThreePGrowth inputFile outputFile minPS maxPer relativePS [sep]")
        _sys.exit(1)
