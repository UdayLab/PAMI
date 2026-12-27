"""EPCPGrowth: periodic-correlated pattern mining in temporal databases.

The algorithm is implemented by the class :class:`EPCPGrowth`.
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


import sys

from PAMI.periodicCorrelatedPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
import pandas as pd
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

    def __init__(self) -> None:
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # the candidate store of the miner and the item name of each rank; the miner sets them
        self._store = None
        self._names = None
        # the thresholds of the miner, the last timestamp of the database and the [support, periodicity] of each
        # ranked item; the miner sets them and every conditional tree takes them from its parent
        self._minSup = None
        self._minAllConf = None
        self._maxPer = None
        self._maxPerAllConf = None
        self._lno = None
        self._frequentList = None

    def _inherit(self, tree) -> None:
        """Take the candidate store, the item names and the thresholds of ``tree``."""
        self._store, self._names = tree._store, tree._names
        self._minSup, self._minAllConf = tree._minSup, tree._minAllConf
        self._maxPer, self._maxPerAllConf = tree._maxPer, tree._maxPerAllConf
        self._lno, self._frequentList = tree._lno, tree._frequentList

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

    def getConditionalPatterns(self, alpha, pattern) -> tuple:
        """
        Generates all the conditional patterns of a respective node

        :param alpha: To represent a Node in the tree
        :type alpha: Node
        :param pattern: pattern
        :type pattern: list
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
    def generateTimeStamps(node) -> list:
        """
        To get the timestamps of a node

        :param node: A node in the tree
        :return: Timestamps of a node
        """

        finalTimeStamps = node.timeStamps
        return finalTimeStamps

    def removeNode(self, nodeValue) -> None:
        """
        Removing the node from tree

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

    def getSupportAndPeriod(self, timeStamps, pattern) -> list:
        """
        To calculate the periodicity and support

        :param timeStamps: Timestamps of an item set
        :param pattern: pattern
        :return: support, periodicity
        """

        timeStamps.sort()
        cur = 0
        per = list()
        sup = 0
        for j in range(len(timeStamps)):
            per.append(timeStamps[j] - cur)
            cur = timeStamps[j]
            sup += 1
        # the last period ends at the last timestamp of the database (_lno holds it), not at the number of rows
        per.append(self._lno - cur)
        if len(per) == 0:
            return [0, 0, 0, 0]
        l = []
        for i in pattern:
            l.append(self._frequentList[i][0])
        l1 = []
        for i in pattern:
            l1.append(self._frequentList[i][1])
        conf = sup/max(l)
        perConf = max(per)/min(l1) if min(l1) > 0 else float('inf')
        #print(pattern, timeStamps, l, l1, sup, max(per), conf, perConf)
        return [sup, max(per), conf, perConf]

    def conditionalDatabases(self, conditionalPatterns: list, conditionalTimeStamps: list, pattern) -> tuple:
        """
        It generates the conditional patterns with periodic-frequent items

        :param conditionalPatterns: conditionalPatterns generated from conditionPattern method of a respective node
        :type conditionalPatterns: list
        :param conditionalTimeStamps: Represents the timestamps of a conditional patterns of a node
        :type conditionalTimeStamps: list
        :param pattern: pattern
        :type pattern: list
        :returns: Returns conditional transactions by removing non-periodic and non-frequent items
        """
        #temp = pattern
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
            updatedDictionary[m] = self.getSupportAndPeriod(data1[m], pattern + [m])
        _countCandidates(self, pattern, data1)
        updatedDictionary = {k: v for k, v in updatedDictionary.items() if v[0] >= self._minSup and v[1] <= self._maxPer}
        count = 0
        for p in conditionalPatterns:
            p1 = [v for v in p if v in updatedDictionary]
            trans = sorted(p1, key=lambda x: (updatedDictionary.get(x)[0], -x), reverse=True)
            if len(trans) > 0:
                pat.append(trans)
                timeStamps.append(conditionalTimeStamps[count])
            count += 1
        return pat, timeStamps, updatedDictionary

    def generatePatterns(self, prefix: list) -> Generator:
        """
        Generates the patterns

        :param prefix: Forms the combination of items
        :type prefix: list
        :returns: yields patterns with their support and periodicity
        """
        for i in sorted(self.summaries, key=lambda x: (self.info.get(x)[0], -x)):
            pattern = prefix[:]
            pattern.append(i)
            #print(pattern, self.info[i][0], self.info[i][1], self.info[i][2], self.info[i][3])
            if self.info[i][0] >= self._minSup and self.info[i][1] <= self._maxPer and self.info[i][2] >= self._minAllConf and self.info[i][3] <= self._maxPerAllConf:
                yield pattern, self.info[i]
                patterns, timeStamps, info = self.getConditionalPatterns(i, pattern)
                conditionalTree = _Tree()
                conditionalTree._inherit(self)
                conditionalTree.info = info.copy()
                for pat in range(len(patterns)):
                    conditionalTree.addTransaction(patterns[pat], timeStamps[pat])
                if len(patterns) > 0:
                    for q in conditionalTree.generatePatterns(pattern):
                        yield q
            self.removeNode(i)


from PAMI._candidatePatterns import CandidatePatternsMixin


class EPCPGrowth(CandidatePatternsMixin, _ab._periodicCorrelatedPatterns):
    r"""Periodic-correlated pattern mining with the EPCP-growth algorithm.

    EPCP-growth (Extended Periodic-Correlated Pattern growth) [1]_ discovers the complete set of periodic-correlated
    patterns in a temporal database: the periodic-frequent patterns whose items are also correlated, both in their
    occurrences (all-confidence) and in their periodic behaviour (periodic-all-confidence). The two correlation
    measures remove the patterns that are periodic-frequent only because they contain a frequent item. EPCP-growth
    compresses the database into a prefix tree and grows the patterns from conditional trees.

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
    minAllConf : float or str
        Minimum all-confidence (minAllConf), in [0, 1]; it is converted with ``float``.
    maxPer : int, float or str
        Maximum periodicity (maxPer), in units of the timestamps. An int is used as it is, and a float is multiplied
        by the number of transactions (lines) of the database, not by the largest timestamp. A str is read as a
        float if it contains a decimal point and as an int otherwise.
    maxPerAllConf : float or str
        Maximum periodic-all-confidence (maxPerAllConf), at least 1; it is converted with ``float``.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("EPCPGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``minAllConf``: a number in (0, 1].
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``maxPerAllConf``: a number in [1, inf).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    PFPGrowth : Periodic-frequent patterns without the correlation measures.
    CoMine : Correlated patterns in transactional databases.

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
    period of 0. The periodicity of :math:`X` is its largest period, :math:`per(X) = \max_k per_k`. The
    all-confidence of :math:`X` is :math:`allConf(X) = sup(X) / \max_{i \in X} sup(\{i\})`, and its
    periodic-all-confidence is :math:`perAllConf(X) = per(X) / \min_{i \in X} per(\{i\})`. :math:`X` is a
    periodic-correlated pattern if :math:`sup(X) \geq minSup`, :math:`per(X) \leq maxPer`,
    :math:`allConf(X) \geq minAllConf` and :math:`perAllConf(X) \leq maxPerAllConf`. All four conditions are
    anti-monotone, so that a pattern that violates one of them is not extended.

    The running example of the temporal families is the five transactions of the frequent-pattern miners with the
    timestamps 1, 2, 3, 5 and 6, so that timestamp 4 is empty. For the pattern {bread, milk}, the support is 4, the
    periodicity is 3 (from 2 to 5), :math:`allConf = 4 / 5 = 0.8` and :math:`perAllConf = 3 / \min(2, 3) = 1.5`.

    The complete program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    EPCP-growth extends the pattern growth of PFP-growth: the database is compressed into a prefix tree whose nodes
    at the end of a transaction keep its timestamps, and every pattern is grown from the conditional tree of its
    suffix, in which the four measures are computed from ts-lists. The algorithm has the following steps.

    1. *Preprocessing.* Every line is one transaction; repeated items of a line are dropped, and the transactions are
       ordered by timestamp (a stable sort), so that :math:`ts_{final}` is the timestamp of the last transaction.
    2. *Periodic-frequent items.* One scan computes the support and the periodicity of every item. The items with
       :math:`sup(\{i\}) < minSup` or :math:`per(\{i\}) > maxPer` are removed, since by anti-monotonicity no
       superset of them is periodic-correlated; a single item has all-confidence and periodic-all-confidence 1. The
       remaining items are ranked in descending order of support, and their support and periodicity are kept for the
       two correlation measures.
    3. *Construction of the prefix tree.* Every transaction, reduced to its ranked items in increasing rank, is
       inserted as a path from the root, and its timestamp is appended to the ts-list of the last node of the path; a
       header table lists the nodes of every item.
    4. *Pattern growth.* The items of the tree of a suffix :math:`S` (initially empty) are visited in ascending order of
       support. For an item :math:`x`, the pattern :math:`X = \{x\} \cup S` is output and extended only if it
       satisfies all four conditions, which is safe since each condition is anti-monotone: :math:`sup` does not
       increase and :math:`\max_{i \in X} sup(\{i\})` does not decrease with a superset, so that :math:`allConf`
       does not increase, whereas :math:`per` does not decrease and :math:`\min_{i \in X} per(\{i\})` does not
       increase, so that :math:`perAllConf` does not decrease. To extend :math:`X`, the prefix paths of the nodes of
       :math:`x` form its conditional pattern base; the ts-list of every item :math:`y` of the base is the
       concatenation of the ts-lists of the paths that contain it, from which the four measures of
       :math:`\{y\} \cup X` are computed. The items whose support is below minSup or whose periodicity exceeds
       maxPer are removed from the base, the remaining paths form the conditional tree of :math:`X`, whose items carry
       their four measures, and the conditional tree is mined recursively. The two correlation measures are tested
       only when :math:`\{y\} \cup X` itself is visited.
    5. *Removal of a visited item.* After an item has been processed, its nodes are removed from the tree and their
       ts-lists are appended to their parents, so that the ts-lists of the remaining items hold the timestamps of the
       transactions that contained the removed item.
    6. *Termination.* A branch ends when a conditional pattern base is empty. The patterns are decoded into item
       names, joined by a tab, and returned by :meth:`getPatterns` with their support, periodicity, all-confidence and
       periodic-all-confidence.

    *Candidates.* :meth:`getNumberOfCandidates` counts every item of the first scan and every extension
    :math:`\{y\} \cup X` whose support is computed in a conditional pattern base, whether or not it is kept.

    *Running example* (the database of the Examples, minSup = 3, minAllConf = 0.7, maxPer = 3, maxPerAllConf = 1.5).
    The first scan gives bread with support 5 and periodicity 2, milk with 4 and 3, butter with 3 and 3, and jam with
    support 1, which is removed. Butter is visited first and output; its conditional pattern base is the path (bread,
    milk) with the ts-list (2, 6) and the path (bread) with (3), so that milk, with support 2, is removed, and
    {butter, bread} has support 3, periodicity 3, all-confidence 3 / 5 = 0.6 and periodic-all-confidence 1.5; since
    0.6 < minAllConf, it is neither output nor extended. After the removal of butter, the ts-list of bread in the base
    of milk is (1, 2, 5, 6), so that {milk, bread} has support 4, periodicity 3, all-confidence 0.8 and
    periodic-all-confidence 1.5 and is output. With bread, four patterns are found. The candidates are the four
    items, (butter, bread), (butter, milk) and (milk, bread), so that :meth:`getNumberOfCandidates` returns 7.

    References
    ----------
    .. [1] J. N. Venkatesh, R. U. Kiran, P. K. Reddy and M. Kitsuregawa, "Discovering periodic-correlated patterns in
       temporal databases," in *Transactions on Large-Scale Data- and Knowledge-Centered Systems XXXVIII*, LNCS,
       vol. 11250, pp. 146-172, 2018. https://doi.org/10.1007/978-3-662-58384-5_6

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 5, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.periodicCorrelatedPattern.basic.EPCPGrowth import EPCPGrowth
    >>> miner = EPCPGrowth(db, minSup=3, minAllConf=0.7, maxPer=3, maxPerAllConf=1.5)
    >>> miner.mine()
    Correlated Periodic-Frequent patterns were generated successfully using EPCPGrowth algorithm
    >>> for pattern, (support, per, allConf, perAllConf) in sorted(miner.getPatterns().items()):
    ...     print(pattern.split(), support, per, allConf, perAllConf)
    ['bread'] 5 2 1 1
    ['butter'] 3 3 1 1
    ['milk'] 4 3 1 1
    ['milk', 'bread'] 4 3 0.8 1.5

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``,
    ``Support``, ``Periodicity``, ``allConf`` and ``maxPerAllConf``:

    >>> miner.save("periodicCorrelatedPatterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (4, 5)

    From a terminal, the program reads ``inputFile``, mines it with the four thresholds and writes the patterns to
    ``outputFile``; the optional ``sep`` is the separator of a line:

    .. code-block:: console

       $ python -m PAMI.periodicCorrelatedPattern.basic.EPCPGrowth inputFile outputFile minSup minAllConf maxPer maxPerAllConf [sep]
    """
    _startTime = float()
    _endTime = float()
    _minSup = str()
    _minAllCOnf = float()
    _maxPer = float()
    _maxPerAllConf = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = 0

    def __init__(self, iFile, minSup, minAllConf, maxPer, maxPerAllConf, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        self._rankedUp = {}
        super().__init__(iFile, minSup, minAllConf, maxPer, maxPerAllConf, sep)
        self._minSupInput, self._maxPerInput = minSup, maxPer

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

    def _periodicFrequentOneItem(self) -> tuple:
        """
        Calculates the support of each item in the database and assign ranks to the items
        by decreasing support and returns the frequent items list

        :returns: return the one-length periodic frequent patterns
        """
        data = {}
        for tr in self._Database:
            for i in range(1, len(tr)):
                if tr[i] not in data:
                    data[tr[i]] = [int(tr[0]), int(tr[0]), 1]
                else:
                    data[tr[i]][0] = max(data[tr[i]][0], (int(tr[0]) - data[tr[i]][1]))
                    data[tr[i]][1] = int(tr[0])
                    data[tr[i]][2] += 1
        for key in data:
            data[key][0] = max(data[key][0], self._lno - data[key][1])
        self._recordCandidates((item,) for item in data)
        data = {k: [v[2], v[0], 1, 1] for k, v in data.items() if v[0] <= self._maxPer and v[2] >= self._minSup}
        pfList = [k for k, v in sorted(data.items(), key=lambda x_: (x_[1][0], x_[0]), reverse=True)]
        self._rank = dict([(index, item) for (item, index) in enumerate(pfList)])
        for x, y in self._rank.items():
            self._frequentList[y] = data[x]
        return data, pfList

    def _updateDatabases(self, dict1) -> list:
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
    def _buildTree(data, info) -> _Tree:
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

    def _savePeriodic(self, itemSet) -> str:
        """
        To convert the ranks of items in to their original item names

        :param itemSet: frequent pattern.
        :return: frequent pattern with original item names
        """
        t1 = str()
        for i in itemSet:
            t1 = t1 + self._rankedUp[i] + "\t"
        return t1

    def _convert(self, value) -> float:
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
        """Mine the complete set of periodic-correlated patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of periodic-correlated patterns from the input database.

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
        self._minAllConf = float(self._minAllConf)
        self._maxPer = self._convert(self._maxPerInput)
        self._maxPerAllConf = float(self._maxPerAllConf)
        # _lno is the last (largest) timestamp of the database, where the last period of every pattern ends
        self._lno = int(self._Database[-1][0]) if self._Database else 0
        self._frequentList = {}
        generatedItems, pfList = self._periodicFrequentOneItem()
        updatedDatabases = self._updateDatabases(generatedItems)
        self._rankedUp = {}
        for x, y in self._rank.items():
            self._rankedUp[y] = x
        info = {self._rank[k]: v for k, v in generatedItems.items()}
        Tree = self._buildTree(updatedDatabases, info)
        Tree._store, Tree._names = self._candidateStore(), self._rankedUp
        Tree._minSup, Tree._minAllConf, Tree._maxPer = self._minSup, self._minAllConf, self._maxPer
        Tree._maxPerAllConf, Tree._lno, Tree._frequentList = self._maxPerAllConf, self._lno, self._frequentList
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
        print("Correlated Periodic-Frequent patterns were generated successfully using EPCPGrowth algorithm ")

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

    def getPatternsAsDataFrame(self) -> pd.DataFrame:
        """Return the periodic-correlated patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Support``, ``Periodicity``, ``allConf``, ``maxPerAllConf``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Periodicity`` (int) -- largest period of the pattern
            * ``allConf`` (float) -- all-confidence of the pattern
            * ``maxPerAllConf`` (float) -- periodic-all-confidence of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b[0], b[1], b[2], b[3]])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity', 'allConf', 'maxPerAllConf'])
        return dataFrame

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the periodic-correlated patterns to a file.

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
                s1 = x.strip() + ":" + str(y[0]) + ":" + str(y[1]) + ":" + str(y[2]) + ":" + str(y[3])
                writer.write("%s \n" % s1)

    def getPatterns(self) -> dict:
        """Return the periodic-correlated patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, each followed by a tab) to the list ``[support, periodicity, allConf, perAllConf]`` of the pattern (list).
        """
        return self._finalPatterns
    
    def printResults(self) -> None:
        """Print the number of periodic-correlated patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Correlated Periodic-Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())
        

if __name__ == "__main__":
    if len(_ab._sys.argv) in (7, 8):
        _ap = EPCPGrowth(_ab._sys.argv[1], *_ab._sys.argv[3:])
        _ap.mine()
        print("Total number of Correlated Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.periodicCorrelatedPattern.basic.EPCPGrowth inputFile outputFile minSup minAllConf maxPer maxPerAllConf [sep]")
        _ab._sys.exit(1)
