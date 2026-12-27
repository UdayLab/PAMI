"""WFIM: weighted frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`WFIM`.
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

from PAMI.weightedFrequentPattern.basic import abstract as _fp
from typing import List, Dict, Tuple, Union, Generator
import pandas as pd
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO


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

    def __init__(self, item: str, children: list) -> None:
        self.itemId = item
        self.counter = 1
        self.parent = None
        self.children = children

    def addChild(self, node: '_Node') -> None:
        """
        Retrieving the child from the tree

        :param node: Children node
        :type node: _Node
        :return: Updates the children nodes and parent nodes
        """
        self.children[node.itemId] = node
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

    def __init__(self) -> None:
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # thresholds and weights of the run, set by the miner and shared with the conditional trees
        self.minSup = 0
        self.minWeight = 0
        self.maxWeight = 0
        self.rankWeights = {}
        # the candidate store of the miner and the names of the ranked items, shared with the conditional trees
        self.candidates = None
        self.itemNames = None

    def addTransaction(self, transaction: List[str], count: int) -> None:
        """
        Adding transaction into tree

        :param transaction: it represents the one transaction in database
        :type transaction: list
        :param count: frequency of item
        :type count: int
        :return: None
        """
        # This method takes transaction as input and returns the tree
        currentNode = self.root
        for i in range(len(transaction)):
            if transaction[i] not in currentNode.children:
                newNode = _Node(transaction[i], {})
                newNode.freq = count
                currentNode.addChild(newNode)
                if transaction[i] in self.summaries:
                    self.summaries[transaction[i]].append(newNode)
                else:
                    self.summaries[transaction[i]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i]]
                currentNode.freq += count

    def getFinalConditionalPatterns(self, alpha: str, pattern: List[int] = None) -> Tuple[List[List[str]], List[int], Dict[str, int]]:
        """
        Generates the conditional patterns for a node

        :param alpha: node to generate conditional patterns
        :return: returns conditional patterns, frequency of each item in conditional patterns
        """
        finalPatterns = []
        finalFreq = []
        for i in self.summaries[alpha]:
            set1 = i.freq
            set2 = []
            while i.parent.itemId is not None:
                set2.append(i.parent.itemId)
                i = i.parent
            if len(set2) > 0:
                set2.reverse()
                finalPatterns.append(set2)
                finalFreq.append(set1)
        finalPatterns, finalFreq, info = self.getConditionalTransactions(finalPatterns, finalFreq, self.minSup,
                                                                         self.maxWeight, self.candidates, pattern,
                                                                         self.itemNames)
        return finalPatterns, finalFreq, info

    @staticmethod
    def getConditionalTransactions(ConditionalPatterns: List[List[str]], conditionalFreq: List[int], minSup: float,
                                   maxWeight: float, candidates=None, pattern=None,
                                   itemNames=None) -> Tuple[List[List[str]], List[int], Dict[str, int]]:
        """
        To calculate the frequency of items in conditional patterns and sorting the patterns

        :param ConditionalPatterns: paths of a node
        :param conditionalFreq: frequency of each item in the path
        :return: conditional patterns and frequency of each item in transactions
        """
        pat = []
        freq = []
        data1 = {}
        for i in range(len(ConditionalPatterns)):
            for j in ConditionalPatterns[i]:
                if j in data1:
                    data1[j] += conditionalFreq[i]
                else:
                    data1[j] = conditionalFreq[i]
        if candidates is not None and pattern is not None:
            # the support of every item of the conditional database is computed and tested: each is a candidate
            # pattern + [item]
            candidates.count += len(data1)
            if candidates.patterns is not None:
                base = tuple(itemNames[x] for x in pattern)
                for j in data1:
                    candidates.patterns.setdefault(base + (itemNames[j],), None)
        # the weighted support is not anti-monotone: an item is kept while support * MaxW, an anti-monotone upper
        # bound of the weighted support of every pattern that contains it, reaches minSup
        up_dict = {k: v for k, v in data1.items() if v * maxWeight >= minSup}
        count = 0
        for p in ConditionalPatterns:
            p1 = [v for v in p if v in up_dict]
            trans = sorted(p1, key=lambda x: (up_dict.get(x), -x), reverse=True)
            if len(trans) > 0:
                pat.append(trans)
                freq.append(conditionalFreq[count])
            count += 1
        return pat, freq, up_dict

    def generatePatterns(self, prefix: List[str]) -> Generator[Tuple[List[str], int], None, None]:
        """
        To generate the frequent patterns

        :param prefix: an empty list
        :return: Frequent patterns that are extracted from fp-tree
        """
        for i in sorted(self.summaries, key=lambda x: (self.info.get(x), -x)):
            pattern = prefix[:]
            pattern.append(i)
            support = self.info[i]
            weight = sum(self.rankWeights[x] for x in pattern) / len(pattern)
            # weighted frequent: weighted support (average weight * support) >= minSup, and not pruned by the
            # minimum-weight condition of WFIM (support < minSup and weight < minWeight)
            if weight * support >= self.minSup and not (support < self.minSup and weight < self.minWeight):
                yield pattern, support
            patterns, freq, info = self.getFinalConditionalPatterns(i, pattern)
            conditionalTree = _Tree()
            conditionalTree.info = info.copy()
            conditionalTree.minSup, conditionalTree.minWeight = self.minSup, self.minWeight
            conditionalTree.maxWeight, conditionalTree.rankWeights = self.maxWeight, self.rankWeights
            conditionalTree.candidates, conditionalTree.itemNames = self.candidates, self.itemNames
            for pat in range(len(patterns)):
                conditionalTree.addTransaction(patterns[pat], freq[pat])
            if len(patterns) > 0:
                for q in conditionalTree.generatePatterns(pattern):
                    yield q


from PAMI._candidatePatterns import CandidatePatternsMixin


class WFIM(CandidatePatternsMixin, _fp._weightedFrequentPatterns):
    r"""Weighted frequent pattern mining with the WFIM algorithm.

    WFIM (Weighted Frequent Itemset Mining) [1]_ discovers the weighted frequent patterns of a transactional database in
    which every item carries a weight that expresses its importance, e.g., its price. The weighted support of a pattern
    is its support multiplied by the average weight of its items. Since the weighted support is not anti-monotone, WFIM
    prunes with the support multiplied by the largest weight of the database, which bounds the weighted support of every
    superset, and grows the patterns from an FP-tree as FP-growth does.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame with a ``Transactions`` column.
        Each line of a file is one transaction, with its items separated by ``sep``.
    wFile : str, os.PathLike or pandas.DataFrame
        Weights of the items: the name or URL of a file whose lines are ``item<sep>weight``, or a data frame with
        the columns ``items`` and ``weights``. An item without a weight has weight 0.
    minSup : int, float or str
        Minimum weighted support (minSup). An int is a number of transactions, and a float is a proportion of the
        number of transactions; a str is read as a float if it contains a decimal point and as an int otherwise. The
        threshold is compared with the weighted support of a pattern.
    minWeight : int, float or str
        Minimum weight (minWeight), compared with the average weight of the items of a pattern.
    sep : str, default='\t'
        Separator of the items in a line of a text file, and of the items of a pattern in the output.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("WFIM", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``wFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``minWeight``: a number greater than 0.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    PAMI.frequentPattern.basic.FPGrowth.FPGrowth : Frequent patterns without weights.

    Notes
    -----
    Let :math:`I` be a set of items with a weight :math:`w(i) \geq 0` for each item, and let :math:`sup(X)` be the
    number of transactions that contain a pattern :math:`X \subseteq I`. The weight of :math:`X` is the average weight
    of its items, :math:`w(X) = \frac{1}{|X|} \sum_{i \in X} w(i)`, and its weighted support is
    :math:`wsup(X) = w(X) \cdot sup(X)`. :math:`X` is reported if

    .. math::

       wsup(X) \geq minSup \quad\text{and not}\quad (sup(X) < minSup \text{ and } w(X) < minWeight).

    Let :math:`MaxW` be the largest weight of an item of the database. The value stored with a pattern is its support,
    not its weighted support, and every item of a key is followed by a tab character, including the last one.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    WFIM grows the patterns from an FP-tree as FP-growth does, but it replaces the support test of the pruning by an
    anti-monotone upper bound of the weighted support. The algorithm has the following steps.

    1. *Support and MaxW.* One scan counts the support of every item and determines :math:`MaxW` over the items of
       the database (an item without a weight has weight 0). An item is kept only if
       :math:`sup(\{i\}) \cdot MaxW \geq minSup`, and the kept items are ranked in decreasing order of support,
       items of equal support in the order of their first occurrence in the database.
    2. *Construction of the FP-tree.* Every transaction, reduced to its kept items and sorted by rank, is inserted
       as a path of a prefix tree whose nodes store an item and a count, and a header table lists the nodes of
       every item.
    3. *Pattern growth.* The items of the tree of a suffix are visited in ascending order of support. For every
       item :math:`x`, the pattern :math:`X` formed by the suffix and :math:`x` is tested: it is output if
       :math:`wsup(X) \geq minSup` and not both :math:`sup(X) < minSup` and :math:`w(X) < minWeight`. The prefix
       paths of the nodes of :math:`x` form its conditional pattern base; an item of the base is kept if its local
       support times :math:`MaxW` reaches minSup, and the kept paths form the conditional FP-tree of :math:`X`,
       which is mined recursively whether or not :math:`X` was output.
    4. *Termination.* A branch ends when the conditional pattern base is empty after the pruning; the patterns are
       decoded into item names and returned by :meth:`getPatterns` with their support.

    *Pruning.* Since :math:`w(Y) \leq MaxW` and :math:`sup(Y) \leq sup(X)` for every :math:`Y \supseteq X`,
    :math:`wsup(Y) \leq sup(X) \cdot MaxW`; an item whose support times :math:`MaxW` is below minSup therefore belongs
    to no weighted frequent pattern of the branch. The weighted support itself is not anti-monotone, which is why a
    pattern below minSup is still extended. The published WFIM additionally restricts the weights to a
    user-specified weight range, which the code does not.

    *Running example* (the database and the weights of the Examples, minSup = 2, minWeight = 0.5). The supports are
    bread 5, milk 4, butter 3 and jam 1, and :math:`MaxW = 1.0`, so jam is removed (:math:`1 \cdot 1.0 < 2`). In the
    branch of butter, :math:`wsup(\{butter\}) = 3`; its conditional pattern base, {(bread, milk):2, (bread):1},
    keeps milk, since :math:`2 \cdot 1.0 \geq 2`, so (butter, milk), of weighted support 1.8, and
    (butter, milk, bread), of weighted support 1.6, are tested and rejected, whereas (butter, bread) has weighted
    support 2.4 and is output. In the branch of milk, {milk} (3.2) and (milk, bread) (2.8) are output, and finally
    {bread} (3.0); five patterns are found. :meth:`getNumberOfCandidates`
    returns 8: the four items, (butter, bread), (butter, milk), (butter, milk, bread) and (milk, bread).

    References
    ----------
    .. [1] U. Yun and J. J. Leggett, "WFIM: Weighted frequent itemset mining with a weight range and a minimum weight,"
       in *Proc. 2005 SIAM International Conference on Data Mining*, 2005, pp. 636-640.
       https://doi.org/10.1137/1.9781611972757.76

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> with open("weights.txt", "w") as f:
    ...     _ = f.write("bread\t0.6\nmilk\t0.8\nbutter\t1.0\njam\t0.9\n")
    >>> from PAMI.weightedFrequentPattern.basic.WFIM import WFIM
    >>> miner = WFIM(db, "weights.txt", minSup=2, minWeight=0.5)
    >>> miner.mine()
    Weighted Frequent patterns were generated successfully using WFIM algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern.split(), support)
    ['bread'] 5
    ['butter'] 3
    ['butter', 'bread'] 3
    ['milk'] 4
    ['milk', 'bread'] 4

    The pattern {butter, milk} occurs in two transactions with average weight 0.9, so that its weighted support 1.8
    is below minSup = 2, whereas {milk, bread} has weighted support 0.7 * 4 = 2.8.

    >>> miner.getPatternsAsDataFrame().shape
    (5, 2)

    From a terminal, the program reads ``inputFile`` and ``weightFile``, mines them with ``minSup`` and ``minWeight``
    and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.weightedFrequentPattern.basic.WFIM inputFile outputFile weightFile minSup minWeight [sep]
    """

    __startTime = float()
    __endTime = float()
    _minSup = str()
    _iFile = " "
    _oFile = " "
    _sep = " "
    __memoryUSS = float()
    __memoryRSS = float()
    __lno = 0

    def __init__(self, iFile: Union[str, pd.DataFrame], wFile: Union[str, pd.DataFrame], minSup: Union[int, float, str],
                 minWeight: Union[int, float, str], sep: str='\t') -> None:
        self.__finalPatterns = {}
        self.__Database = []
        self.__mapSupport = {}
        self.__tree = _Tree()
        self.__rank = {}
        self.__rankDup = {}
        super().__init__(iFile, wFile, minSup, minWeight, sep)
        self._minSupInput, self._minWeightInput = minSup, minWeight

    def __creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable

        :return: None
        """
        self.__Database = []
        if isinstance(self._iFile, _fp._pd.DataFrame):
            # a dataframe holds the transactions as lists of items or as strings joined by the separator
            self.__Database = _dbIO.readTransactionalDatabase(self._iFile, self._sep, type(self).__name__)
        if isinstance(self._iFile, str):
            if _fp._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self.__Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            # print(len(temp))
                            self.__Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _scanningWeights(self) -> None:
        """
        Storing the weights of the variables in input file in a weights variable

        :return: None
        """
        _weights = {}
        self._weights = _weights
        if isinstance(self._wFile, _fp._pd.DataFrame):
            _dbIO.checkColumns(self._wFile, 'WFIM', 'weight', columns=('items', 'weights'), argument='wFile')
            items, weights = [], []
            i = self._wFile.columns.values.tolist()
            if 'items' in i:
                items = self._wFile['items'].tolist()
            if 'weights' in i:
                weights = self._wFile['weights'].tolist()
            for i in range(len(weights)):
                _weights[items[i]] = float(weights[i])

            # print(self.Database)
        if isinstance(self._wFile, str):
            if _fp._validators.url(self._wFile):
                data = _dbIO.openUrl(self._wFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    # a weight is a number, read as in a file
                    _weights[temp[0]] = float(temp[1])
            else:
                try:
                    with _dbIO.openDatabase(self._wFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if len(temp) >= 2:
                                _weights[temp[0]] = float(temp[1])
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def __convert(self, value: Union[int, float, str]) -> Union[int, float]:
        """
        To convert the type of user specified minSup value.

        :param value: user specified minSup value
        :return: converted type
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (len(self.__Database) * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (len(self.__Database) * value)
            else:
                value = int(value)
        return value

    def __frequentOneItem(self) -> List[str]:
        """
        Generating One frequent items sets

        :return: list
        """
        _weights = self._weights
        self.__mapSupport = {}
        for tr in self.__Database:
            # dict.fromkeys drops repeated items in the order of the line, so that items of equal support are ranked
            # in the order of their first occurrence whatever the hash seed (a set would order them by string hash)
            for item in dict.fromkeys(tr):
                if item not in self.__mapSupport:
                    self.__mapSupport[item] = 1
                else:
                    self.__mapSupport[item] += 1
        # MaxW: the largest weight of the items of the database (an item without a weight has weight 0)
        self._maxWeight = max((_weights.get(item, 0) for item in self.__mapSupport), default=0)
        # the first scan computes the support of every item of the database: each is a candidate
        self._recordCandidates((item,) for item in self.__mapSupport)
        self.__mapSupport = {k: v for k, v in self.__mapSupport.items() if v * self._maxWeight >= self._minSup}
        genList = [k for k, v in sorted(self.__mapSupport.items(), key=lambda x: x[1], reverse=True)]
        self.__rank = dict([(index, item) for (item, index) in enumerate(genList)])
        return genList

    def __updateTransactions(self, itemSet: List[str]) -> List[List[int]]:
        """
        Updates the items in transactions with rank of items according to their support

        :Example: oneLength = {'a':7, 'b': 5, 'c':'4', 'd':3}
                    rank = {'a':0, 'b':1, 'c':2, 'd':3}

        :param itemSet: list of one-frequent items
        :return: list
        """
        list1 = []
        for tr in self.__Database:
            list2 = []
            for item in dict.fromkeys(tr):
                if item in self.__rank:
                    list2.append(self.__rank[item])
            if len(list2) >= 1:
                list2.sort()
                list1.append(list2)
        return list1

    @staticmethod
    def __buildTree(transactions: List[List[int]], info: Dict[int, int]) -> '_Tree':
        """
        Builds the tree with updated transactions

        :param transactions: updated transactions
        :param info: support details of each item in transactions.
        :return: Transactions compressed in fp-tree
        """
        rootNode = _Tree()
        rootNode.info = info.copy()
        for i in range(len(transactions)):
            rootNode.addTransaction(transactions[i], 1)
        return rootNode

    def __savePeriodic(self, itemSet: List[int]) -> str:
        """
        The duplication items and their ranks

        :param itemSet: frequent itemSet that generated
        :return: patterns with original item names.
        """
        temp = str()
        for i in itemSet:
            temp = temp + self.__rankDup[i] + "\t"
        return temp

    @deprecated(
        "'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of weighted frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of weighted frequent patterns from the input database.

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
        self.__startTime = _fp._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minSup is None:
            raise Exception("Please enter the Minimum Support")
        self.__creatingItemSets()
        self._scanningWeights()
        # minSup: a count or a fraction of the transactions; minWeight: a weight, compared with the average item weight
        self._minSup = self.__convert(self._minSupInput)
        self._minWeight = float(self._minWeightInput)
        itemSet = self.__frequentOneItem()
        updatedTransactions = self.__updateTransactions(itemSet)
        self.__rankDup = {}
        for x, y in self.__rank.items():
            self.__rankDup[y] = x
        info = {self.__rank[k]: v for k, v in self.__mapSupport.items()}
        __Tree = self.__buildTree(updatedTransactions, info)
        __Tree.minSup, __Tree.minWeight, __Tree.maxWeight = self._minSup, self._minWeight, self._maxWeight
        __Tree.rankWeights = {y: self._weights.get(x, 0) for x, y in self.__rank.items()}
        __Tree.candidates, __Tree.itemNames = self._candidatePatterns, self.__rankDup
        patterns = __Tree.generatePatterns([])
        self.__finalPatterns = {}
        for k in patterns:
            s = self.__savePeriodic(k[0])
            self.__finalPatterns[str(s)] = k[1]
        print("Weighted Frequent patterns were generated successfully using WFIM algorithm")
        self.__endTime = _fp._time.time()
        self.__memoryUSS = float()
        self.__memoryRSS = float()
        process = _fp._psutil.Process(_fp._os.getpid())
        self.__memoryUSS = process.memory_full_info().uss
        self.__memoryRSS = process.memory_info().rss


    def getMemoryUSS(self) -> float:
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """

        return self.__memoryUSS

    def getMemoryRSS(self) -> float:
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """

        return self.__memoryRSS

    def getRuntime(self) -> float:
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self.__endTime - self.__startTime

    def getPatternsAsDataFrame(self) -> pd.DataFrame:
        """Return the weighted frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern, separated by a space) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """

        dataframe = {}
        data = []
        for a, b in self.__finalPatterns.items():
            data.append([a.replace('\t', ' ').strip(), b])
        dataframe = _fp._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataframe

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the weighted frequent patterns to a file.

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
            for x, y in self.__finalPatterns.items():
                s1 = x.strip() + ":" + str(y)
                writer.write("%s \n" % s1)

    def getPatterns(self) -> Dict[str, int]:
        """Return the weighted frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, each followed by a tab character) to the support of the pattern (int).
        """
        return self.__finalPatterns

    def printResults(self) -> None:
        """Print the number of weighted frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Weighted Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())

        


if __name__ == "__main__":
    _ap = str()
    if len(_fp._sys.argv) == 6 or len(_fp._sys.argv) == 7:
        if len(_fp._sys.argv) == 7:
            _ap = WFIM(_fp._sys.argv[1], _fp._sys.argv[3], _fp._sys.argv[4], _fp._sys.argv[5], _fp._sys.argv[6])
        if len(_fp._sys.argv) == 6:
            _ap = WFIM(_fp._sys.argv[1], _fp._sys.argv[3], _fp._sys.argv[4], _fp._sys.argv[5])
        _ap.mine()
        print("Total number of Weighted Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_fp._sys.argv[2])
        print("Total Memory in USS:",  _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.weightedFrequentPattern.basic.WFIM inputFile outputFile weightFile minSup minWeight [sep]")
        _fp._sys.exit(1)
