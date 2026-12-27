"""WFRIMiner: weighted frequent regular pattern mining in temporal databases.

The algorithm is implemented by the class :class:`WFRIMiner`.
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

from PAMI.weightedFrequentRegularPattern.basic import abstract as _fp
import pandas as pd
from deprecated import deprecated
from typing import List, Dict
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


_fp._sys.setrecursionlimit(20000)


class _Node:
    """
    A class used to represent the node of frequentPatternTree

    :Attributes:

        itemId: int
            storing item of a node

        counter: int
            To maintain the support of node

        parent: node
            To maintain the parent of node

        children: list
            To maintain the children of node

    :Methods:

        addChild(node)
            Updates the nodes children list and parent for the given node

    """

    def __init__(self, item: int, children: dict) -> None:
        """
        Initializing the Node class

        :param item: Storing the item of a node
        :type item: int or None
        :param children: To maintain the children of a node
        :type children: dict
        :return: None
        """

        self.item = item
        self.children = children
        self.parent = None
        self.timeStamps = []

    def addChild(self, node) -> None:
        """
        To add the children to a node

        :param node: parent node in the tree
        :return: None
        """

        self.children[node.item] = node
        node.parent = self


class _Tree:
    """
    A class used to represent the frequentPatternGrowth tree structure

    :Attributes:

        root : Node
            The first node of the tree set to Null.

        summaries : dictionary
            Stores the nodes itemId which shares same itemId

        info : dictionary
            frequency of items in the transactions

    :Methods:
        addTransaction(transaction, freq)
            adding items of  transactions into the tree as nodes and freq is the count of nodes
        getFinalConditionalPatterns(node)
            getting the conditional patterns from fp-tree for a node
        getConditionalPatterns(patterns, frequencies)
            sort the patterns by removing the items with lower minSup
        generatePatterns(prefix)
            generating the patterns from fp-tree
    """

    def __init__(self, miner=None) -> None:
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # the miner that builds the tree: its thresholds, the weights of the ranked items, the last timestamp, the
        # names of the ranked items and its store of candidates (kept per miner, so that two miners can run at once)
        self.miner = miner

    def addTransaction(self, transaction: list, tid: list) -> None:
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
        :param pattern: prefix of the pattern
        :type alpha: list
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

    def getSupportAndPeriod(self, timeStamps: list, pattern: list) -> list:
        """
        To calculate the periodicity and support

        :param timeStamps: Timestamps of an item set
        :type timeStamps: list
        :param pattern: pattern to evaluate the weighted frequent regular or not
        :type pattern: list
        :return: support, periodicity
        """
        # the last (largest) timestamp of the database is where the last period of every pattern ends
        miner = self.miner
        timeStamps.sort()
        cur = 0
        per = list()
        sup = 0
        for j in range(len(timeStamps)):
            per.append(timeStamps[j] - cur)
            cur = timeStamps[j]
            sup += 1
        per.append(miner._lastTimestamp - cur)
        l = int()
        for i in pattern:
            l = l + miner._rankWeights[i]
        wf = (l / (len(pattern))) * sup
        if len(per) == 0:
            return [0, 0]
        return [sup, max(per), wf]

    def conditionalDatabases(self, conditionalPatterns: list, conditionalTimeStamps: list, pattern: list) -> tuple:
        """
        It generates the conditional patterns with periodic-frequent items

        :param conditionalPatterns: conditionalPatterns generated from conditionPattern method of a respective node
        :type conditionalPatterns: list
        :param conditionalTimeStamps: Represents the timestamps of a conditional patterns of a node
        :type conditionalTimeStamps: list
        :param pattern: prefix of the pattern
        :type pattern: list
        :returns: Returns conditional transactions by removing non-periodic and non-frequent items
        """
        miner = self.miner
        pat = []
        timeStamps = []
        data1 = {}
        for i in range(len(conditionalPatterns)):
            for j in conditionalPatterns[i]:
                if j in data1:
                    data1[j] = data1[j] + conditionalTimeStamps[i]
                else:
                    data1[j] = conditionalTimeStamps[i]
        # the measures of every item of the conditional database are computed and tested: each is a candidate
        # pattern + [m]
        candidates = miner._candidatePatterns
        candidates.count += len(data1)
        if candidates.patterns is not None:
            base = tuple(miner._rankDup[x] for x in pattern)
            for m in data1:
                candidates.patterns.setdefault(base + (miner._rankDup[m],), None)
        updatedDictionary = {}
        for m in data1:
            updatedDictionary[m] = self.getSupportAndPeriod(data1[m], pattern + [m])
        # the weighted support is not anti-monotone, so the items are pruned with an anti-monotone upper bound of the
        # weighted support of every superset (support times the largest item weight) and with the regularity
        updatedDictionary = {k: v for k, v in updatedDictionary.items() if v[0] * miner._maxWeight >= miner._WS and v[1] <= miner._regularity}
        count = 0
        for p in conditionalPatterns:
            p1 = [v for v in p if v in updatedDictionary]
            trans = sorted(p1, key=lambda x: (updatedDictionary.get(x)[0], -x), reverse=True)
            if len(trans) > 0:
                pat.append(trans)
                timeStamps.append(conditionalTimeStamps[count])
            count += 1
        return pat, timeStamps, updatedDictionary

    def generatePatterns(self, prefix: list) -> None:
        """
        Generates the patterns

        :param prefix: Forms the combination of items
        :type prefix: list
        :returns: yields patterns with their support and periodicity
        """
        WS = self.miner._WS
        for i in sorted(self.summaries, key=lambda x: (self.info.get(x)[0], -x)):
            pattern = prefix[:]
            pattern.append(i)
            # every item of the tree satisfies the regularity and the upper bound of the weighted support, so the
            # search goes on below it; the pattern itself is reported only if its weighted support reaches WS
            if self.info[i][2] >= WS:
                yield pattern, self.info[i]
            patterns, timeStamps, info = self.getConditionalPatterns(i, pattern)
            conditionalTree = _Tree(self.miner)
            conditionalTree.info = info.copy()
            for pat in range(len(patterns)):
                conditionalTree.addTransaction(patterns[pat], timeStamps[pat])
            if len(patterns) > 0:
                for q in conditionalTree.generatePatterns(pattern):
                    yield q
            self.removeNode(i)


from PAMI._candidatePatterns import CandidatePatternsMixin


class WFRIMiner(CandidatePatternsMixin, _fp._weightedFrequentRegularPatterns):
    r"""Weighted frequent regular pattern mining with the WFRIM algorithm.

    WFRIM (Weighted-Frequent-Regular Itemset Miner) [1]_ discovers the complete set of weighted frequent regular
    patterns in a temporal database whose items carry weights (for example, prices or importance): the patterns
    whose weighted support reaches WS and whose largest period is at most the regularity. The weights let rare but
    important items form patterns that support alone would discard. WFRIM compresses the database into a prefix tree
    (the WFRI-tree) and grows the patterns from conditional trees.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame with the columns ``TS`` (int timestamps)
        and ``Transactions`` (lists of items). In a text file every line is one transaction,
        ``timestamp<sep>item<sep>item...``, with an integer timestamp; several lines may share a timestamp. Lines
        need not be sorted by timestamp. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx)
        is detected from its extension; any other extension is read as text.
    wFile : str or pandas.DataFrame
        Weights of the items: the name or URL of a file whose every line is ``item<sep>weight``, or a data frame
        with the columns ``items`` and ``weight``. An item without a weight has weight 0.
    minWS : int, float or str
        Minimum weighted support (WS). An int is used as it is, and a float is multiplied by the number of
        transactions (lines) of the database. A str is read as a float if it contains a decimal point and as an int
        otherwise.
    maxPer : int, float or str
        Maximum periodicity (regularity), in units of the timestamps. An int is used as it is, and a
        float is multiplied by the number of transactions (lines) of the database, not by the largest timestamp. A
        str is read as a float if it contains a decimal point and as an int otherwise.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("WFRIMiner", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``wFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minWS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``_wFile`` (use ``wFile``), ``WS`` (use ``minWS``) and ``regularity`` (use
       ``maxPer``). They are still accepted, with a DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    EPCPGrowth : Periodic patterns with correlation measures.
    PFPGrowth : Periodic-frequent patterns without weights.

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
    period of 0. The periodicity of :math:`X` is its largest period, :math:`per(X) = \max_k per_k`. Each item
    :math:`i` has a weight :math:`w(i)`, the weight of :math:`X` is the average
    :math:`w(X) = \sum_{i \in X} w(i) / |X|`, and its weighted support is :math:`ws(X) = w(X) \cdot sup(X)`.
    :math:`X` is a weighted frequent regular pattern if :math:`ws(X) \geq WS` and :math:`per(X) \leq regularity`.

    The weighted support is not anti-monotone, since adding an item of large weight can raise the average weight.
    Every line is one transaction; repeated items of a line are dropped, and the lines are ordered by timestamp.

    The running example of the temporal families is the five transactions of the frequent-pattern miners with the
    timestamps 1, 2, 3, 5 and 6, so that timestamp 4 is empty. With the weights bread 0.6, milk 0.8, butter 0.9 and
    jam 0.5, the pattern {bread, milk} has support 4, periodicity 3 and weighted support
    :math:`(0.6 + 0.8) / 2 \cdot 4 = 2.8`.

    The complete program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    WFRIM grows the patterns from a WFRI-tree, a prefix tree whose nodes keep the timestamps of the transactions that
    end at them, and replaces the weighted support, which is not anti-monotone, by an anti-monotone upper bound for the
    pruning. The algorithm has the following steps.

    1. *Items.* One scan of the database computes the support and the periodicity of every item. Let
       :math:`w_{max}` be the largest weight of an item of the database (an item without a weight has the weight 0).
       The items with :math:`per(i) > regularity` or :math:`sup(i) \cdot w_{max} < WS` are removed, and the remaining
       items are ranked in descending order of support.
    2. *Construction of the WFRI-tree.* Every transaction, reduced to its remaining items in rank order, is inserted as
       a path from the root, and the last node of the path stores the timestamp of the transaction.
    3. *Pattern growth.* The items of a (conditional) tree of a suffix :math:`S` are visited in increasing order of
       support. For each item :math:`x`, the pattern :math:`\{x\} \cup S` is reported if its weighted support reaches
       WS. The prefix paths of the nodes of :math:`x`, with the timestamps below them, form its conditional pattern
       base, in which the support, the periodicity and the weighted support of :math:`\{y, x\} \cup S` are computed
       for every item :math:`y`. The items with :math:`sup \cdot w_{max} < WS` or :math:`per > regularity` are removed,
       the remaining paths form the conditional tree of :math:`\{x\} \cup S`, which is mined recursively, and the nodes
       of :math:`x` are then removed, their timestamps being passed to their parents.

    *Pruning.* Since :math:`w(X) \leq w_{max}` and the support is anti-monotone, :math:`ws(Y) \leq sup(Y) \cdot w_{max}
    \leq sup(X) \cdot w_{max}` for every superset :math:`Y` of :math:`X`; a pattern whose bound is below WS therefore
    has no weighted frequent superset. The periodicity is anti-monotone as well, since a superset occurs at a subset of
    the timestamps. A pattern that passes both tests but whose weighted support is below WS is extended without being
    reported.

    *Invariant.* After the nodes below a node have been removed, the timestamps of the node are those of all the
    transactions of the conditional database whose prefix is the path to the node, so that the supports, periodicities
    and weighted supports computed from a conditional pattern base are exact.

    *Termination.* A branch ends when a conditional pattern base is empty. :meth:`getNumberOfCandidates` counts the
    items of the first scan and every item of a conditional pattern base whose measures are computed.

    *Running example* (the database and weights of the Examples, WS = 2.5, regularity = 3). Here :math:`w_{max} = 0.9`.
    jam has the periodicity 5 and is removed, whereas bread (support 5, periodicity 2), milk (4, 3) and butter (3, 3)
    pass both tests. The conditional pattern base of butter holds the paths (bread, milk) with the timestamps 2 and 6
    and (bread) with the timestamp 3; milk has the periodicity 4 there and is removed, and (butter, bread) has the
    weighted support :math:`(0.9 + 0.6) / 2 \cdot 3 = 2.25`, so that it is extended but not reported. The base of milk
    yields (milk, bread) with support 4, periodicity 3 and weighted support 2.8, and four patterns are reported.
    :meth:`getNumberOfCandidates` returns 7: the four items, (butter, bread), (butter, milk) and (milk, bread).

    References
    ----------
    .. [1] K. Klangwisan and K. Amphawan, "Mining weighted-frequent-regular itemsets from transactional database," in
       *Proc. 9th International Conference on Knowledge and Smart Technology (KST)*, 2017, pp. 66-71.
       https://doi.org/10.1109/KST.2017.7886090

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 5, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> weights = pd.DataFrame({"items": ["bread", "milk", "butter", "jam"], "weight": [0.6, 0.8, 0.9, 0.5]})
    >>> from PAMI.weightedFrequentRegularPattern.basic.WFRIMiner import WFRIMiner
    >>> miner = WFRIMiner(db, weights, minWS=0.5, maxPer=3)
    >>> miner.mine()
    Weighted Frequent Regular patterns were generated successfully using WFRIM algorithm
    >>> for pattern, (support, per, ws) in sorted(miner.getPatterns().items()):
    ...     print(pattern.split(), support, per, round(ws, 2))
    ['bread'] 5 2 3.0
    ['butter'] 3 3 2.7
    ['milk'] 4 3 3.2
    ['milk', 'bread'] 4 3 2.8

    WS = 0.5 is a proportion: the threshold is :math:`0.5 \cdot 5 = 2.5`. The patterns can also be written to a
    file, or returned as a data frame with the columns ``Patterns``, ``Support``, ``Periodicity`` and
    ``Weighted Support``:

    >>> miner.save("weightedFrequentRegularPatterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (4, 4)

    From a terminal, the program reads ``inputFile`` and the weights in ``weightFile``, mines them with ``minWS`` and
    ``maxPer`` and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of a line:

    .. code-block:: console

       $ python -m PAMI.weightedFrequentRegularPattern.basic.WFRIMiner inputFile outputFile weightFile WS regularity [sep]
    """

    _startTime = float()
    _endTime = float()
    _WS = str()
    _regularity = str()
    _wFile = " "
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = 0

    @_renamedParameters('_wFile', 'WS', 'regularity')
    def __init__(self, iFile, wFile, minWS, maxPer, sep='\t') -> None:
        self._weight = {}
        self._finalPatterns = {}
        self._Database = []
        self._mapSupport = {}
        self._tree = _Tree()
        self._rank = {}
        self._rankDup = {}
        super().__init__(iFile, wFile, minWS, maxPer, sep)
        self._WSInput, self._regularityInput = minWS, maxPer

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable

        :return: None
        """
        self._Database = []
        self._weight = {}
        if isinstance(self._wFile, _fp._pd.DataFrame):
            _dbIO.checkColumns(self._wFile, 'WFRIMiner', 'weight', columns=('items', 'weight'), argument='wFile')
            _items, _weights = [], []
            if self._wFile.empty:
                print("its empty..")
            i = self._wFile.columns.values.tolist()
            if 'items' in i:
                _items = self._wFile['items'].tolist()
            if 'weight' in i:
                _weights = self._wFile['weight'].tolist()
            for i in range(len(_items)):
                self._weight[_items[i]] = _weights[i]

            # print(self.Database)
        if isinstance(self._iFile, (str, _fp._pd.DataFrame)):
            if isinstance(self._iFile, str) and _fp._validators.url(self._iFile):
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

        if isinstance(self._wFile, str):
            if _fp._validators.url(self._wFile):
                data = _dbIO.openUrl(self._wFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._weight[temp[0]] = float(temp[1])
            else:
                try:
                    with _dbIO.openDatabase(self._wFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            self._weight[temp[0]] = float(temp[1])
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _convert(self, value) -> float:
        """
        To convert the type of user specified minSup value

        :param value: user specified minSup value
        :return: converted type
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

    def _frequentOneItem(self) -> List[str]:
        """
        Generating One frequent items sets

        :return: list
        """
        self._mapSupport = {}
        self._lastTimestamp = int(self._Database[-1][0]) if self._Database else 0
        for tr in self._Database:
            for i in range(1, len(tr)):
                if tr[i] not in self._mapSupport:
                    self._mapSupport[tr[i]] = [int(tr[0]), int(tr[0]), 1]
                else:
                    self._mapSupport[tr[i]][0] = max(self._mapSupport[tr[i]][0], (int(tr[0]) - self._mapSupport[tr[i]][1]))
                    self._mapSupport[tr[i]][1] = int(tr[0])
                    self._mapSupport[tr[i]][2] += 1
        for key in self._mapSupport:
            self._mapSupport[key][0] = max(self._mapSupport[key][0], self._lastTimestamp - self._mapSupport[key][1])
        for x in self._mapSupport:
            if self._weight.get(x) is None:
                self._weight[x] = 0
        # largest weight of the items of the database: support * _maxWeight bounds the weighted support of a pattern
        # and of all its supersets from above
        self._maxWeight = max([self._weight[x] for x in self._mapSupport], default=0)
        # the first scan computes the support and periodicity of every item of the database: each is a candidate
        self._recordCandidates((item,) for item in self._mapSupport)
        self._mapSupport = {k: [v[2], v[0]] for k, v in self._mapSupport.items() if v[0] <= self._regularity}
        self._mapSupport = {k: v for k, v in self._mapSupport.items() if v[0] * self._maxWeight >= self._WS}
        for x, y in self._mapSupport.items():
            temp = self._weight[x] * y[0]
            self._mapSupport[x].append(temp)
        genList = [k for k, v in sorted(self._mapSupport.items(), key=lambda x: x[1], reverse= True)]
        self._rank = dict([(index, item) for (item, index) in enumerate(genList)])
        # the weights of the ranked items, by rank
        self._rankWeights = {y: self._weight[x] for x, y in self._rank.items()}
        return genList

    def _updateTransactions(self, itemSet) -> List[List[int]]:
        """
        Updates the items in transactions with rank of items according to their support

        :Example: oneLength = {'a':7, 'b': 5, 'c':'4', 'd':3}
                  rank = {'a':0, 'b':1, 'c':2, 'd':3}

        :param itemSet: list of one-frequent items
        :return: None
        """
        list1 = []
        for tr in self._Database:
            list2 = [int(tr[0])]
            for i in range(1, len(tr)):
                if tr[i] in itemSet:
                    list2.append(self._rank[tr[i]])
            if len(list2) >= 2:
                basket = list2[1:]
                basket.sort()
                list2[1:] = basket[0:]
                list1.append(list2)
        return list1

    def _buildTree(self, transactions, info) -> _Tree:
        """
        Builds the tree with updated transactions

        :param transactions: updated transactions
        :param info: support details of each item in transactions
        :return: transactions compressed in fp-tree

        """
        rootNode = _Tree(self)
        rootNode.info = info.copy()
        for i in range(len(transactions)):
            set1 = [transactions[i][0]]
            rootNode.addTransaction(transactions[i][1:], set1)
        return rootNode

    def _savePeriodic(self, itemSet) -> str:
        """
        The duplication items and their ranks

        :param itemSet: frequent itemSet that generated
        :return: patterns with original item names.

        """
        return "\t".join(self._rankDup[i] for i in itemSet)

    @deprecated(
        "'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of weighted frequent regular patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of weighted frequent regular patterns from the input database.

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
        self._startTime = _fp._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._WS is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        self._WS = self._convert(self._WSInput)
        self._regularity = self._convert(self._regularityInput)
        itemSet = self._frequentOneItem()
        updatedTransactions = self._updateTransactions(itemSet)
        self._rankDup = {}
        for x, y in self._rank.items():
            self._rankDup[y] = x
        info = {self._rank[k]: v for k, v in self._mapSupport.items()}
        _Tree = self._buildTree(updatedTransactions, info)
        patterns = _Tree.generatePatterns([])
        self._finalPatterns = {}
        for k in patterns:
            s = self._savePeriodic(k[0])
            self._finalPatterns[str(s)] = k[1]
        print("Weighted Frequent Regular patterns were generated successfully using WFRIM algorithm")
        self._endTime = _fp._time.time()
        self._memoryUSS = float()
        self._memoryRSS = float()
        process = _fp._psutil.Process(_fp._os.getpid())
        self._memoryRSS = float()
        self._memoryUSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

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

    def getPatternsAsDataFrame(self) -> _fp._pd.DataFrame:
        """Return the weighted frequent regular patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Support``, ``Periodicity``, ``Weighted Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Periodicity`` (int) -- largest period of the pattern
            * ``Weighted Support`` (float) -- weighted support of the pattern
        """

        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            # the key is a str whose items are joined by a tab: join them by a space
            data.append([a.strip('\t').replace('\t', ' '), b[0], b[1], b[2]])
        dataframe = _fp._pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity', 'Weighted Support'])
        return dataframe

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the weighted frequent regular patterns to a file.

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
                s1 = x.strip() + ":" + str(y)
                writer.write("%s \n" % s1)

    def getPatterns(self) -> Dict[str, float]:
        """Return the weighted frequent regular patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the list ``[support, periodicity, weighted support]`` of the pattern (list of int, int and float).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of weighted frequent regular patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Weighted Frequent Regular Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    if len(_fp._sys.argv) in (6, 7):
        _ap = WFRIMiner(_fp._sys.argv[1], *_fp._sys.argv[3:])
        _ap.mine()
        print("Total number of Weighted Frequent Regular Patterns:", len(_ap.getPatterns()))
        _ap.save(_fp._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.weightedFrequentRegularPattern.basic.WFRIMiner inputFile outputFile weightFile WS regularity [sep]")
        _fp._sys.exit(1)
