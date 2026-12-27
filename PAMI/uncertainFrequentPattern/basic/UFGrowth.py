"""UFGrowth: frequent pattern mining in uncertain transactional databases.

The algorithm is implemented by the class :class:`UFGrowth`.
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

from PAMI.uncertainFrequentPattern.basic import abstract as _ab
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO


_ab._sys.setrecursionlimit(20000)



class _Item:
    """
    A class used to represent the item with probability in transaction of dataset

    :Attributes:

        item : int or word
          Represents the name of the item

        probability : float
          Represent the existential probability(likelihood presence) of an item
    """

    def __init__(self, item, probability):
        self.item = item
        self.probability = probability


class _Node(object):
    """
    A class used to represent a node of the uncertain frequent-pattern tree (UF-tree)

    :Attributes:

        itemid : str
            item of the node; -1 at the root
        probability : float
            existential probability of the item; two occurrences share a node only if their probabilities are equal
        counter : float
            sum of the weights of the occurrences that share the node: 1 per transaction in the tree of the
            database, and the probability of the suffix pattern in a conditional tree
        parent : _Node
            parent of the node
        child : list
            children of the node
        nodeLink : _Node
            next node of the same item
    """

    def __init__(self):
        self.itemid = -1
        self.counter = 0
        self.probability = 0
        self.child = []
        self.parent = None
        self.nodeLink = None

    def getChild(self, id1, probability):
        """
        Return the child of the node with the item id1 and the given probability, or None

        :param id1: item of the child
        :param probability: existential probability of the item
        :return: the child node or None
        """
        for i in self.child:
            if i.itemid == id1 and i.probability == probability:
                return i
        return None


class _Tree(object):
    """
    A class used to represent the uncertain frequent-pattern tree (UF-tree)

    :Attributes:

        root : _Node
            the root node of the tree
        headerList : list
            the frequent items of the tree in descending order of expected support
        mapItemNodes : dict
            first node of every item
        mapItemLastNodes : dict
            last node of every item

    :Methods:

        addTransaction(transaction, weight)
            inserts a path of (item, probability) pairs with a weight
        createHeaderList(mapSupport, min_sup)
            keeps the frequent items in descending order of expected support
    """

    def __init__(self):
        self.headerList = []
        self.mapItemNodes = {}
        self.mapItemLastNodes = {}
        self.root = _Node()

    def fixNodeLinks(self, item, newNode):
        """
        Append a new node to the node links of its item

        :param item: item of the node
        :param newNode: the new node
        """
        if item in self.mapItemLastNodes:
            self.mapItemLastNodes[item].nodeLink = newNode
        self.mapItemLastNodes[item] = newNode
        if item not in self.mapItemNodes:
            self.mapItemNodes[item] = newNode

    def addTransaction(self, transaction, weight=1):
        """
        Insert a transaction, a list of (item, probability) pairs, with the given weight

        :param transaction: the (item, probability) pairs in the order of the tree
        :type transaction: list
        :param weight: number of occurrences, or probability of the suffix pattern in a conditional tree
        :type weight: float
        """
        current = self.root
        for item, probability in transaction:
            child = current.getChild(item, probability)
            if child is None:
                child = _Node()
                child.itemid = item
                child.probability = probability
                child.parent = current
                current.child.append(child)
                self.fixNodeLinks(item, child)
            child.counter += weight
            current = child

    def createHeaderList(self, mapSupport, min_sup):
        """
        Keep the items whose expected support reaches min_sup, in descending order of expected support

        :param mapSupport: expected support of every item of the tree
        :type mapSupport: dict
        :param min_sup: minimum expected support
        """
        self.headerList = [k for k, v in sorted(mapSupport.items(), key=lambda x: x[1], reverse=True)
                           if v >= min_sup]


from PAMI._candidatePatterns import CandidatePatternsMixin


class UFGrowth(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Frequent pattern mining in uncertain transactional databases with the UF-growth algorithm.

    UF-growth [1]_ discovers the frequent patterns of an uncertain transactional database from the uncertain
    frequent-pattern tree (UF-tree), in which two transactions share a node only if their item has the same
    existential probability, so that the expected support can be computed from the tree without a
    verification scan. The patterns are grown from conditional UF-trees as in FP-growth. The old
    documentation of this class cited the PUF-tree paper [2]_.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input uncertain transactional database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction, ``item<sep>item...:probability<sep>probability...``: the items, a colon, and the existential
        probabilities of the items in the same order, e.g. ``a\tb:0.9\t0.8``. The format of a file (csv, tsv, txt,
        parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension is read as text.
        A data frame needs a column ``Transactions`` with the items of each transaction and a column
        ``uncertain`` with their probabilities (a list per row, or a str of values separated by ``sep``).
    minSup : int, float or str
        Minimum expected support (minSup). An int is an expected support, and a float is a proportion of the number
        of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items, and of the probabilities, in a line of a text file.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("UFGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not
         occur.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    PUFGrowth : Prefix-capped tree with exact verification.
    UVEclat : Depth-first search over probabilistic tid-lists.

    Notes
    -----
    Let :math:`I` be a set of items. An uncertain transactional database :math:`UDB` is a list of transactions,
    in which every transaction :math:`t_k` gives each of its items :math:`i` an existential probability
    :math:`p(i, t_k) \in (0, 1]`. Assuming that items occur independently, the probability that a pattern
    :math:`X \subseteq I` occurs in :math:`t_k` is :math:`P(X, t_k) = \prod_{i \in X} p(i, t_k)`, and the expected
    support of :math:`X` is

    .. math::

       expSup(X) = \sum_{t_k \in UDB,\ X \subseteq t_k} P(X, t_k).

    :math:`X` is a frequent pattern if :math:`expSup(X) \geq minSup`. Since :math:`P(X \cup \{i\}, t_k) \leq P(X, t_k)`,
    the expected support is anti-monotone, so that no superset of an infrequent pattern is frequent.

    The running example of the uncertain miners has six transactions over the items a, b and c:

    ====  ==========================
     tid   items (probability)
    ====  ==========================
     1     a (0.9), b (0.8), c (0.6)
     2     a (0.8), b (0.9)
     3     a (0.7), b (0.9), c (0.8)
     4     a (0.9), c (0.7)
     5     b (0.8), c (0.9)
     6     a (1.0), b (0.7)
    ====  ==========================

    The exact expected supports are :math:`expSup(a) = 4.3`, :math:`expSup(b) = 4.1`, :math:`expSup(c) = 3.0`,
    :math:`expSup(ab) = 2.77`, :math:`expSup(bc) = 1.92`, :math:`expSup(ac) = 1.73` and :math:`expSup(abc) = 0.936`, so
    that a, b, c and ab are frequent at minSup = 2.

    The uncertain frequent-pattern tree (UF-tree) is a prefix tree in which every node stores an item, an existential
    probability of the item and a weight; two occurrences of an item share a node only if they have the same prefix and
    the same probability.

    The keys of :meth:`getPatterns` are the items of a pattern, sorted and joined by a tab.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    UF-growth adapts FP-growth to uncertain data by keeping the existential probability in the nodes of the tree, so
    that every expected support it computes is exact and no verification scan is needed. The algorithm has the
    following steps.

    1. *Expected support of the items.* One scan of the database sums the probabilities of every item. The items with
       :math:`expSup(i) < minSup` are removed, since no superset of an infrequent item is frequent, and every item of
       the database is counted once as a candidate.
    2. *Construction of the UF-tree.* Every transaction, reduced to its frequent items and sorted in descending order
       of expected support (ties in order of name), is inserted as a path from the root with weight 1; a node is reused
       only if its item and its probability are equal to those of the occurrence, and its weight grows by 1. A header
       table links the nodes of every item.
    3. *Pattern growth.* The items of a (conditional) UF-tree of a suffix :math:`S` are visited in increasing order of
       expected support. For each item :math:`x`, the pattern :math:`\{x\} \cup S` is output with its expected support.
       Every node of :math:`x` with weight :math:`w` and probability :math:`p` contributes its prefix path with the
       weight :math:`w \cdot p`, and the expected support of an extension by an item :math:`y` of the path is the sum
       of :math:`w \cdot p \cdot p(y)` over these paths. Every such extension is a candidate.
    4. *Conditional UF-tree.* The items whose extension has an expected support below minSup are removed from the
       paths, and the remaining paths, with their weights, form the conditional UF-tree of :math:`\{x\} \cup S`, which
       is mined recursively.

    *Invariant.* The weight of a node of the conditional UF-tree of :math:`S` is the sum, over the transactions
    :math:`t_k` that the node represents, of :math:`P(S, t_k)`; therefore the computed expected supports are exact,
    and the pruning of step 4 is safe because the expected support is anti-monotone.

    *Termination.* A branch ends when a conditional UF-tree is empty. The frequent patterns are returned by
    :meth:`getPatterns`.

    *Running example* (the database of the Notes, minSup = 2). The first scan gives a 4.3, b 4.1 and c 3.0, and counts
    the three items as candidates. The prefix paths of c yield the extensions (c, a)
    with 1.73 and (c, b) with 1.92, both below minSup, so that the conditional tree of c is empty. The prefix paths of b
    yield (b, a) with 2.77, which is output; its conditional tree has no further item. With the three extensions,
    :meth:`getNumberOfCandidates` returns 6, and four frequent patterns are found.

    References
    ----------
    .. [1] C. K.-S. Leung, M. A. F. Mateo and D. A. Brajczuk, "A tree-based approach for frequent pattern mining from uncertain data," in *Proc. PAKDD*,
       LNCS 5012, 2008, pp. 653-661. https://doi.org/10.1007/978-3-540-68125-0_61
    .. [2] C. K.-S. Leung and S. K. Tanbeer, "PUF-tree: a compact tree structure for frequent pattern mining of uncertain data," in *Proc. PAKDD*,
       LNCS 7818, 2013, pp. 13-25. https://doi.org/10.1007/978-3-642-37453-1_2

    Examples
    --------
    >>> _ = open("uncertainDB.txt", "w").write(
    ...     "a\tb\tc:0.9\t0.8\t0.6\na\tb:0.8\t0.9\na\tb\tc:0.7\t0.9\t0.8\n"
    ...     "a\tc:0.9\t0.7\nb\tc:0.8\t0.9\na\tb:1.0\t0.7\n")
    >>> from PAMI.uncertainFrequentPattern.basic.UFGrowth import UFGrowth
    >>> miner = UFGrowth("uncertainDB.txt", minSup=2)
    >>> miner.mine()
    Frequent patterns were generated from uncertain databases successfully using UFGrowth algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), round(support, 2))
    'a' 4.3
    'a\tb' 2.77
    'b' 4.1
    'c' 3.0

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns`` and
    ``Support``:

    >>> miner.save("uncertainPatterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.uncertainFrequentPattern.basic.UFGrowth inputFile outputFile minSup [sep]
    """

    _startTime = float()
    _endTime = float()
    _minSup = str()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _maxPatternLength = 1000

    def __init__(self, iFile, minSup, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        self._mapSupport = {}
        super().__init__(iFile, minSup, sep)

    def _creatingItemSets(self) -> None:
        """
        Scans the dataset and stores the transactions into Database variable
        """
        self._Database = [[_Item(item, probability) for item, probability in transaction]
                          for transaction in _ab._readUncertainDatabase(self._iFile, self._sep,
                                                                        algorithm=type(self).__name__)]

    def _frequentOneItem(self):
        """
        Takes the self.Database and calculates the support of each item in the dataset and assign the ranks to the items by decreasing support and returns the frequent items list

        :param self.Database : it represents the one self.Database in database
        :type self.Database : list
        """
        mapSupport = {}
        for i in self._Database:
            for j in i:
                if j.item not in mapSupport:
                    mapSupport[j.item] = j.probability
                else:
                    mapSupport[j.item] += j.probability
        # the first scan computes the expected support of every distinct item: each is a candidate
        self._recordCandidates((item,) for item in mapSupport)
        mapSupport = {k: v for k, v in mapSupport.items() if v >= self._threshold.lower}
        plist = [k for k, v in sorted(mapSupport.items(), key=lambda x: x[1], reverse=True)]
        self.rank = dict([(index, item) for (item, index) in enumerate(plist)])
        return mapSupport, plist

    def _ufgrowth(self, tree, prefix, mapSupport):
        """
        Grow the patterns that end with the prefix from the UF-tree of the prefix

        :param tree: the UF-tree of the database, or the conditional UF-tree of the prefix
        :type tree: _Tree
        :param prefix: the items of the prefix
        :type prefix: list
        :param mapSupport: expected support of the prefix extended by every item of the tree
        :type mapSupport: dict
        """
        for item in reversed(tree.headerList):
            pattern = prefix + [item]
            support, reached = self._threshold.reaches(mapSupport[item], pattern)
            if not reached:
                continue   # no superset can be frequent
            self._saveItemset(pattern, support)
            if len(pattern) >= self._maxPatternLength:
                continue
            # the conditional pattern base: every path above a node of the item, weighted by the probability of
            # the pattern in the occurrences of the node
            prefixPaths = []
            mapSupportBeta = {}
            node = tree.mapItemNodes.get(item)
            while node is not None:
                weight = node.counter * node.probability
                path = []
                parent = node.parent
                while parent.itemid != -1:
                    path.append((parent.itemid, parent.probability))
                    mapSupportBeta[parent.itemid] = mapSupportBeta.get(parent.itemid, 0) + weight * parent.probability
                    parent = parent.parent
                if path:
                    path.reverse()
                    prefixPaths.append((path, weight))
                node = node.nodeLink
            # the expected support of every item of the conditional pattern base is computed and tested
            store = self._candidatePatterns
            store.count += len(mapSupportBeta)
            if store.patterns is not None:
                for other in mapSupportBeta:
                    store.patterns.setdefault(tuple(pattern) + (other,), None)
            treeBeta = _Tree()
            for path, weight in prefixPaths:
                path = [pair for pair in path if mapSupportBeta[pair[0]] >= self._threshold.lower]
                if path:
                    treeBeta.addTransaction(path, weight)
            if len(treeBeta.root.child) > 0:
                treeBeta.createHeaderList(mapSupportBeta, self._threshold.lower)
                self._ufgrowth(treeBeta, pattern, mapSupportBeta)

    def _saveItemset(self, pattern, support):
        """
        Store a frequent pattern with its expected support

        :param pattern: the items of the pattern
        :type pattern: list
        :param support: expected support of the pattern
        :type support: float
        """
        self._finalPatterns['\t'.join(sorted(pattern))] = support

    def _convert(self, value):
        """
        To convert the type of user specified minSup value

        :param value: user specified minSup value
        :return: converted type minSup value
        """
        return _ab._convertMinSup(value, len(self._Database))

    @deprecated(
        "'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()


    def mine(self):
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
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        self._minSup = self._convert(self._userMinSup)
        self._threshold = _ab._ExactMinSup(self._userMinSup, self._minSup, self._Database)
        self._finalPatterns = {}
        _mapSupport, plist = self._frequentOneItem()
        tree = _Tree()
        for i in self._Database:
            transaction = [j for j in i if j.item in _mapSupport]
            transaction.sort(key=lambda val: (-_mapSupport[val.item], val.item))
            tree.addTransaction([(j.item, j.probability) for j in transaction])
        tree.createHeaderList(_mapSupport, self._threshold.lower)
        self._ufgrowth(tree, [], _mapSupport)
        print("Frequent patterns were generated from uncertain databases successfully using UFGrowth algorithm")
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self.memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self.memoryRSS = process.memory_info().rss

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

        return self.memoryRSS

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self._endTime - self._startTime

    def getPatternsAsDataFrame(self):
        """Return the frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Support``:

            * ``Support`` (float) -- expected support of the pattern
        """

        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' ').strip(), b])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataframe

    def save(self, outFile, fileFormat="csv"):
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
        self.oFile = outFile
        writer = open(self.oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s1 = x.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, sorted and joined by a tab) to the support of the pattern (float).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Uncertain Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = UFGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = UFGrowth(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Uncertain Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:",  _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python UFGrowth.py inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
