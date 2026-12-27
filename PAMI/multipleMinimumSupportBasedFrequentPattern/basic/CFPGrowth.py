"""CFPGrowth: frequent pattern mining under multiple minimum supports in transactional databases.

The algorithm is implemented by the class :class:`CFPGrowth`.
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


from PAMI.multipleMinimumSupportBasedFrequentPattern.basic import abstract as _fp
from typing import List, Dict, Tuple, Generator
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

    def __init__(self, item: int, children: list) -> None:
        self.itemId = item
        self.counter = 1
        self.parent = None
        self.children = children

    def addChild(self, node) -> None:
        """
        Retrieving the child from the tree

        :param node: Children node.
        :type node: Node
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
        # MIS of every item (by rank) and the least MIS; set by the miner and shared with the conditional trees
        self.MIS = {}
        self.minMIS = 0
        # candidate store of the miner and the item name of every rank, shared with the conditional trees
        self.store = None
        self.names = None

    def addTransaction(self, transaction, count) -> None:
        """
        adding transaction into tree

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

    def getFinalConditionalPatterns(self, alpha, prefix=None) -> Tuple[List[List[int]], List[int], Dict[int, int]]:
        """
        generates the conditional patterns for a node

        :param alpha: node to generate conditional patterns
        :param prefix: the pattern (list of ranks) that ends with alpha, whose candidates are counted; None counts none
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
        # the candidates prefix + [y] of the paths are counted when the pattern of alpha is given
        store = None if prefix is None else self.store
        finalPatterns, finalFreq, info = self.getConditionalTransactions(finalPatterns, finalFreq, self.minMIS,
                                                                         store, prefix, self.names)
        return finalPatterns, finalFreq, info

    @staticmethod
    def getConditionalTransactions(ConditionalPatterns, conditionalFreq, minMIS, store=None, prefix=None,
                                   names=None) -> Tuple[List[List[int]], List[int], Dict[int, int]]:
        """
        To calculate the frequency of items in conditional patterns and sorting the patterns

        :param ConditionalPatterns: paths of a node
        :param conditionalFreq: frequency of each item in the path
        :param minMIS: the least MIS, below which no item of a frequent pattern can be
        :param store: candidate store of the miner, in which every item y of the paths is counted as the candidate
            prefix + [y] whose support is computed and tested
        :param prefix: the pattern (list of ranks) whose conditional paths are given
        :param names: item name of every rank, for the kept candidates
        :return: conditional patterns and frequency of each item in transactions
        """
        #global _minSup
        pat = []
        freq = []
        data1 = {}
        for i in range(len(ConditionalPatterns)):
            for j in ConditionalPatterns[i]:
                if j in data1:
                    data1[j] += conditionalFreq[i]
                else:
                    data1[j] = conditionalFreq[i]
        if store is not None:
            store.count += len(data1)
            if store.patterns is not None:
                base = tuple(names[r] for r in prefix)
                for j in data1:
                    store.patterns.setdefault(base + (names[j],), None)
        #up_dict = {k: v for k, v in data1.items() if v >= _minSup}
        # prune items whose support is below the smallest MIS: no itemset containing them can be frequent
        up_dict = {k: v for k, v in data1.items() if v >= minMIS}
        count = 0
        for p in ConditionalPatterns:
            p1 = [v for v in p if v in up_dict]
            trans = sorted(p1, key=lambda x: (up_dict.get(x), -x), reverse=True)
            if len(trans) > 0:
                pat.append(trans)
                freq.append(conditionalFreq[count])
            count += 1
        return pat, freq, up_dict

    def generatePatterns(self, prefix) -> Generator[Tuple[List[int], int], None, None]:
        """
        To generate the frequent patterns

        :param prefix: an empty list
        :return: Frequent patterns that are extracted from fp-tree
        """
        for i in sorted(self.summaries, key=lambda x: (self.info.get(x), -x)):
            pattern = prefix[:]
            pattern.append(i)
            sup = []
            for j in pattern:
                sup.append(self.MIS[j])
            if self.info[i] >= min(sup):
                yield pattern, self.info[i]
            patterns, freq, info = self.getFinalConditionalPatterns(i, pattern)
            conditionalTree = _Tree()
            conditionalTree.info = info.copy()
            conditionalTree.MIS = self.MIS
            conditionalTree.store = self.store
            conditionalTree.names = self.names
            conditionalTree.minMIS = self.minMIS
            for pat in range(len(patterns)):
                conditionalTree.addTransaction(patterns[pat], freq[pat])
            if len(patterns) > 0:
                for q in conditionalTree.generatePatterns(pattern):
                    yield q


from PAMI._candidatePatterns import CandidatePatternsMixin


class CFPGrowth(CandidatePatternsMixin, _fp._frequentPatterns):
    r"""Frequent pattern mining under multiple minimum supports with the CFP-growth algorithm.

    CFPGrowth discovers the complete set of frequent patterns in a transactional database in which every item has
    its own minimum item support (MIS) and a pattern must reach the least MIS of its items [1]_. It follows the
    pattern growth of FP-growth over a frequent-pattern tree, but, since the minimum support of a pattern depends
    on its items, the search space is pruned only with the least MIS of all items, and each pattern is checked
    against its own threshold when it is generated.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. A text file holds one transaction
        per line, the items separated by ``sep``; a data frame holds one transaction per row, as a list of items or
        as a string of items joined by ``sep``. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl
        or xlsx) is detected from its extension.
    MIS : str, os.PathLike or pandas.DataFrame
        Minimum item supports (MIS): the name or URL of a file with one line ``item<sep>MIS`` per item, or a data
        frame with the columns ``items`` and ``MIS``. An int MIS is a number of transactions, and a float a proportion of
        the number of transactions; a str (e.g. a value read from a file) is read as a float if it contains a decimal
        point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of the database file, and of the item and its MIS in a line of the MIS
        file.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("CFPGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``MIS``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    CFPGrowthPlus : CFP-growth++, which proposes tighter pruning of the search space.
    MSECLAT : Depth-first search over tid-sets.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`. Every item :math:`i` has a user-specified minimum item support :math:`MIS(i)`, and the minimum
    support of a pattern is the least MIS of its items, :math:`minSup(X) = \min_{i \in X} MIS(i)`. :math:`X` is a
    frequent pattern if :math:`sup(X) \geq minSup(X)`. A single threshold cannot find the patterns of rare items without
    generating too many patterns of frequent items (the rare item problem); item-specific thresholds avoid it. Since
    :math:`minSup(X)` decreases as items are added, the measure is not anti-monotone, and the search prunes only with the
    least MIS of all items (LMS), below which no pattern can be frequent.

    The items of a pattern key appear in the order of the growth, i.e., the suffix item first. The items of the
    database without an MIS value are ignored.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example

       The running example of the transactional miners: five transactions over the items bread, butter, jam and milk.

    The complete program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    The implementation applies the pattern growth of FP-growth with a single pruning threshold, the least MIS of all
    items, :math:`LMS = \min_{i \in I} MIS(i)`, and tests the item-specific threshold of a pattern only when the
    pattern is output. The algorithm has the following steps.

    1. *Support of the items.* One scan of the database counts the support of every item, an item repeated in a
       transaction being counted once. The items without an MIS value, and the items whose support is below the LMS,
       are removed; the remaining items are ranked in descending order of support.
    2. *Construction of the FP-tree.* Every transaction, reduced to the remaining items and sorted by rank, is
       inserted as a path from the root of a frequent-pattern tree (FP-tree), whose header table lists the nodes of
       every item.
    3. *Pattern growth.* The items of the FP-tree of a suffix :math:`S` (initially empty) are visited in ascending
       order of support. For an item :math:`x`, the pattern :math:`X = \{x\} \cup S` is output if
       :math:`sup(X) \geq minSup(X)`. The prefix paths of the nodes of :math:`x` form its conditional pattern base;
       the items whose local support is below the LMS are removed, and the remaining paths, sorted by local support,
       form the conditional FP-tree of :math:`X`, which is mined recursively.
    4. *Termination.* A branch ends when the conditional pattern base is empty; the patterns are decoded into item
       names and returned by :meth:`getPatterns`.

    *Pruning.* Since :math:`minSup(Y) \geq LMS` for every pattern :math:`Y` and the support is anti-monotone, an item
    :math:`y` with :math:`sup(\{y\} \cup X) < LMS` belongs to no frequent superset of :math:`\{y\} \cup X`, which
    implies that its removal loses no desired pattern. A pattern below its own :math:`minSup(X)` is nevertheless
    extended, because a superset with an item of lower MIS may still be frequent. The FP-tree is ordered by support
    rather than by descending MIS, as in the MIS-tree of [1]_; since the pruning uses the LMS only, the order does not
    affect the output.

    *Running example* (the database and MIS values of the Examples). The LMS is 2, and the supports are bread 5,
    milk 4, butter 3 and jam 1, so jam is removed. The FP-tree has the paths bread:5, milk:4, butter:2 and
    bread:5, butter:1. Butter (support 3, MIS 2) is output first; its conditional pattern base
    {(bread, milk):2, (bread):1} keeps both items, since their local supports 3 and 2 reach the LMS, which yields
    (butter, milk) with support 2 :math:`\geq \min(2, 4)`, (butter, milk, bread) with support 2 and (butter, bread)
    with support 3. Milk (support 4, MIS 4) yields (milk, bread) with support 4, and bread (support 5) is output
    last, so that seven patterns are found.

    References
    ----------
    .. [1] Y.-H. Hu and Y.-L. Chen, "Mining association rules with multiple minimum supports: a new mining
       algorithm and a support tuning mechanism," *Decision Support Systems*, vol. 42, no. 1, pp. 1-24, 2006.
       https://doi.org/10.1016/j.dss.2004.09.007

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> mis = pd.DataFrame({"items": ["bread", "milk", "butter", "jam"], "MIS": [4, 4, 2, 2]})
    >>> from PAMI.multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowth import CFPGrowth
    >>> miner = CFPGrowth(db, mis)
    >>> miner.mine()
    Frequent patterns were generated successfully using CFPGrowth algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), support)
    'bread\t' 5
    'butter\t' 3
    'butter\tbread\t' 3
    'butter\tmilk\t' 2
    'butter\tmilk\tbread\t' 2
    'milk\t' 4
    'milk\tbread\t' 4

    The pattern ``butter milk`` (support 2) is frequent because the MIS of butter is 2, whereas jam (support 1) is not;
    each item of a key is followed by a tab. The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns`` and
    ``Support``:

    >>> miner.save("frequentPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (7, 2)

    The MIS values can also be read from a text file with one ``item<sep>MIS`` line per item, e.g.
    ``CFPGrowth(db, "MIS.txt")``.

    From a terminal, the arguments are read in the following order:

    .. code-block:: console

       $ python -m PAMI.multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowth inputFile outputFile MISFile [sep]
    """

    __startTime = float()
    __endTime = float()
    _MIS = str
    _iFile = " "
    _oFile = " "
    _sep = " "
    __memoryUSS = float()
    __memoryRSS = float()
    __lno = 0

    def __init__(self, iFile, MIS, sep='\t') -> None:
        self.__finalPatterns = {}
        self.__Database = []
        self.__mapSupport = {}
        self.__tree = _Tree()
        self.__rank = {}
        self.__rankDup = {}
        super().__init__(iFile, MIS, sep)

    def __creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        :return: None
        """
        self.__Database = []
        if isinstance(self._iFile, _fp._pd.DataFrame):
            # the shared reader accepts a column of item lists or of strings of items joined by sep
            self.__Database = _dbIO.readTransactionalDatabase(self._iFile, self._sep, type(self).__name__)
        if isinstance(self._iFile, str):
            if _fp._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line = line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self.__Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line = line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            # print(temp)
                            self.__Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _getMISValues(self) -> None:
        """
        Storing the Minimum supports given by the user for each item in the database
        :reurtn: None
        """
        self._MISValues = {}
        if isinstance(self._MIS, _fp._pd.DataFrame):
            _dbIO.checkColumns(self._MIS, 'CFPGrowth', 'minimum support', columns=('items', 'MIS'), argument='MIS')
            items, MIS = [], []
            i = self._MIS.columns.values.tolist()
            if 'items' in i:
                items = self._MIS['items'].tolist()
            if 'MIS' in i:
                MIS = self._MIS['MIS'].tolist()
            for i in range(len(items)):
                self._MISValues[items[i]] = MIS[i]

        if isinstance(self._MIS, str):
            if _fp._validators.url(self._MIS):
                data = _dbIO.openUrl(self._MIS, self._sep)
                for line in data:
                    line = line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._MISValues[temp[0]] = temp[1]
            else:
                try:
                    with _dbIO.openDatabase(self._MIS, self._sep) as f:
                        for line in f:
                            line = line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            self._MISValues[temp[0]] = temp[1]
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def __convert(self, value) -> float:
        """
        to convert the type of user specified minSup value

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
        """
        self.__mapSupport = {}
        for tr in self.__Database:
            # an item repeated in a transaction is counted once
            tr = list(dict.fromkeys(tr))
            for i in range(len(tr)):
                if tr[i] not in self.__mapSupport:
                    self.__mapSupport[tr[i]] = 1
                else:
                    self.__mapSupport[tr[i]] += 1
        # for x, y in self.__mapSupport.items():
        #     print(x, y)
        # items without an MIS value are ignored, and items below the least MIS cannot be in a frequent pattern
        # the support of every item with an MIS value is computed and tested in the first scan
        self._recordCandidates((k,) for k in self.__mapSupport if k in self._MISValues)
        self.__mapSupport = {k: v for k, v in self.__mapSupport.items()
                             if k in self._MISValues and v >= min(self._MISValues.values())}
        # for x, y in self.__mapSupport.items():
        #     print(x, y)
        genList = [k for k, v in sorted(self.__mapSupport.items(), key=lambda x: x[1], reverse=True)]
        self.__rank = dict([(index, item) for (item, index) in enumerate(genList)])
        return genList

    def __updateTransactions(self, itemSet) -> List[List[int]]:
        """
        Updates the items in transactions with rank of items according to their support

        :Example: oneLength = {'a':7, 'b': 5, 'c':'4', 'd':3}
                    rank = {'a':0, 'b':1, 'c':2, 'd':3}

        :param itemSet: list of one-frequent items
        """
        list1 = []
        for tr in self.__Database:
            list2 = []
            # an item repeated in a transaction is counted once
            tr = list(dict.fromkeys(tr))
            for i in range(len(tr)):
                if tr[i] in itemSet:
                    list2.append(self.__rank[tr[i]])
            if len(list2) >= 1:
                list2.sort()
                list1.append(list2)
        return list1

    @staticmethod
    def __buildTree(transactions, info) -> _Tree:
        """
        Builds the tree with updated transactions

        :param transactions: updated transactions
        :param info: support details of each item in transactions.
        :return: transactions compressed in fp-tree

        """
        rootNode = _Tree()
        rootNode.info = info.copy()
        for i in range(len(transactions)):
            rootNode.addTransaction(transactions[i], 1)
        return rootNode

    def __savePeriodic(self, itemSet) -> str:
        """
        The duplication items and their ranks

        :param itemSet: frequent itemSet that generated
        :return: patterns with original item names.
        """
        temp = str()
        for i in itemSet:
            temp = temp + self.__rankDup[i] + "\t"
        return temp

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of frequent patterns from the input database.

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
        self.__creatingItemSets()
        self._getMISValues()
        # an MIS is a number of transactions (int) or a proportion of the database (float)
        self._MISValues = {k: _fp._convertMIS(v, len(self.__Database)) for k, v in self._MISValues.items()}
        self.__finalPatterns = {}
        self.__rankDup = {}
        # an empty database (or MIS file) has no patterns; min() below would fail on it
        if self.__Database and self._MISValues:
            itemSet = self.__frequentOneItem()
            updatedTransactions = self.__updateTransactions(itemSet)
            MIS = {}
            for x, y in self.__rank.items():
                MIS[y] = self._MISValues[x]
                self.__rankDup[y] = x
            info = {self.__rank[k]: v for k, v in self.__mapSupport.items()}
            __Tree = self.__buildTree(updatedTransactions, info)
            __Tree.MIS = MIS
            __Tree.minMIS = min(self._MISValues.values())
            __Tree.store = self._candidatePatterns
            __Tree.names = self.__rankDup
            patterns = __Tree.generatePatterns([])
            for k in patterns:
                s = self.__savePeriodic(k[0])
                self.__finalPatterns[str(s)] = k[1]
        print("Frequent patterns were generated successfully using CFPGrowth algorithm")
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
        """Return the frequent patterns as a data frame, one row per pattern.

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
        """Write the frequent patterns to a file.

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
        """Return the frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, each followed by a tab) to the support of the pattern (int).
        """
        return self.__finalPatterns

    def printResults(self) -> None:
        """Print the number of frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_fp._sys.argv) == 4 or len(_fp._sys.argv) == 5:
        if len(_fp._sys.argv) == 5:
            _ap = CFPGrowth(_fp._sys.argv[1], _fp._sys.argv[3], _fp._sys.argv[4])
        if len(_fp._sys.argv) == 4:
            _ap = CFPGrowth(_fp._sys.argv[1], _fp._sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_fp._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowth inputFile outputFile MISFile [sep]")
        _fp._sys.exit(1)
