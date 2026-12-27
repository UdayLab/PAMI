"""CUFPTree: frequent pattern mining in uncertain transactional databases.

The algorithm is implemented by the class :class:`CUFPTree`.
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

import pandas as pd
from deprecated import deprecated

from PAMI.uncertainFrequentPattern.basic import abstract as _ab
from typing import List, Tuple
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

    def __init__(self, item, probability) -> None:
        self.item = item
        self.probability = probability


class _Node(object):
    """
    A class used to represent the node of frequentPatternTree

    :Attributes:

        item : int
            storing item of a node

        probability : int
            To maintain the expected support of node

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
        self.probability = 1
        self.children = children
        self.parent = None

    def addChild(self, node) -> None:
        """
        This method adds a child node to the current node in the frequent pattern tree. It updates the children
        dictionary of the current node with the new child node and sets the parent of the child node to the current node.

        :param node: The child node to be added.
        :type node: _Node
        :return: None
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

        addTransaction(transaction)
            creating transaction as a branch in frequentPatternTree
        addConditionalPattern(prefixPaths, supportOfItems)
            construct the conditional tree for prefix paths
        conditionalPatterns(Node)
            generates the conditional patterns from tree for specific node
        conditionalTransactions(prefixPaths,Support)
            takes the prefixPath of a node and support at child of the path and extract the frequent items from
            prefixPaths and generates prefixPaths with items which are frequent
        remove(Node)
            removes the node from tree once after generating all the patterns respective to the node
        generatePatterns(Node)
            starts from the root node of the tree and mines the frequent patterns
    """

    def __init__(self, minSup=0, patterns=None) -> None:
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # the threshold and the store of candidates of the miner that builds the tree
        self.minSup = minSup
        self.patterns = {} if patterns is None else patterns

    def addTransaction(self, transaction) -> None:
        """
        adding transaction into tree

        :param transaction : it represents the one self.Database in database
        :type transaction : list
        :return: None
        """

        currentNode = self.root
        for i in range(len(transaction)):
            if transaction[i].item not in currentNode.children:
                newNode = _Node(transaction[i].item, {})
                l1 = i - 1
                lp = []
                while l1 >= 0:
                    lp.append(transaction[l1].probability)
                    l1 -= 1
                if len(lp) == 0:
                    newNode.probability = transaction[i].probability
                else:
                    newNode.probability = max(lp) * transaction[i].probability
                currentNode.addChild(newNode)
                if transaction[i].item in self.summaries:
                    self.summaries[transaction[i].item].append(newNode)
                else:
                    self.summaries[transaction[i].item] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i].item]
                l1 = i - 1
                lp = []
                while l1 >= 0:
                    lp.append(transaction[l1].probability)
                    l1 -= 1
                if len(lp) == 0:
                    currentNode.probability += transaction[i].probability
                else:
                    currentNode.probability += max(lp) * transaction[i].probability

    def addConditionalPattern(self, transaction, sup) -> None:
        """
        constructing conditional tree from prefixPaths

        :param transaction : it represents the one self.Database in database
        :type transaction : list
        :param sup : support of prefixPath taken at last child of the path
        :type sup : int
        :return: None
        """

        # This method takes transaction, support and constructs the conditional tree
        currentNode = self.root
        for i in range(len(transaction)):
            if transaction[i] not in currentNode.children:
                newNode = _Node(transaction[i], {})
                newNode.probability = sup
                currentNode.addChild(newNode)
                if transaction[i] in self.summaries:
                    self.summaries[transaction[i]].append(newNode)
                else:
                    self.summaries[transaction[i]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i]]
                currentNode.probability += sup

    def conditionalPatterns(self, alpha) -> Tuple[List, List, dict]:
        """
        generates all the conditional patterns of respective node

        :param alpha : it represents the Node in tree
        :type alpha : _Node
        :return: Tuple
        """

        # This method generates conditional patterns of node by traversing the tree
        finalPatterns = []
        sup = []
        for i in self.summaries[alpha]:
            s = i.probability
            set2 = []
            while i.parent.item is not None:
                set2.append(i.parent.item)
                i = i.parent
            if len(set2) > 0:
                set2.reverse()
                finalPatterns.append(set2)
                sup.append(s)
        finalPatterns, support, info = self.conditionalTransactions(finalPatterns, sup)
        return finalPatterns, support, info

    def removeNode(self, nodeValue) -> None:
        """
        removing the node from tree

        :param nodeValue : it represents the node in tree
        :type nodeValue : node
        :return: None
        """

        for i in self.summaries[nodeValue]:
            del i.parent.children[nodeValue]

    def conditionalTransactions(self, condPatterns, support) -> Tuple[List, List, dict]:
        """
        It generates the conditional patterns with frequent items

        :param condPatterns : conditionalPatterns generated from conditionalPattern method for respective node
        :type condPatterns : list
        :param support : the support of conditional pattern in tree
        :type support : int
        :return: Tuple consist of patterns,support and updated Dictionary
        :rtype: Tuple
        """
        minSup = self.minSup
        pat = []
        sup = []
        count = {}
        for i in range(len(condPatterns)):
            for j in condPatterns[i]:
                if j in count:
                    count[j] += support[i]
                else:
                    count[j] = support[i]
        updatedDict = {}
        updatedDict = {k: v for k, v in count.items() if v >= minSup}
        for count, p in enumerate(condPatterns):
            p1 = [v for v in p if v in updatedDict]
            trans = sorted(p1, key=lambda x: updatedDict[x], reverse=True)
            if len(trans) > 0:
                pat.append(trans)
                sup.append(support[count])
        return pat, sup, updatedDict

    def generatePatterns(self, prefix) -> None:
        """
        Generates the patterns

        :param prefix : forms the combination of items
        :type prefix : list
        :return: None
        """
        minSup = self.minSup
        for i in sorted(self.summaries, key=lambda x_: (self.info.get(x_))):
            pattern = prefix[:]
            pattern.append(i)
            s = 0
            for x in self.summaries[i]:
                s += x.probability
            self.patterns[tuple(pattern)] = self.info[i]
            if s >= minSup:
                patterns, support, info = self.conditionalPatterns(i)
                conditionalTree = _Tree(self.minSup, self.patterns)
                conditionalTree.info = info.copy()
                for pat in range(len(patterns)):
                    conditionalTree.addConditionalPattern(patterns[pat], support[pat])
                if len(patterns) > 0:
                    conditionalTree.generatePatterns(pattern)
            self.removeNode(i)

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI._parameterNames import deprecatedAttributes as _deprecatedAttributes


@_deprecatedAttributes(Database1='_database1', memoryRSS='_memoryRSS', memoryUSS='_memoryUSS', oFile='_oFile',
                       rank='_itemRank')
class CUFPTree(CandidatePatternsMixin, _ab._frequentPatterns):
  
    r"""Frequent pattern mining in uncertain transactional databases with the CUFP-tree algorithm.

    CUFP-tree [1]_ discovers the complete set of frequent patterns in an uncertain transactional database, in
    which each item of a transaction has an existential probability and the support of a pattern is its
    expected support. The patterns are grown from a compressed prefix tree whose nodes store upper bounds of
    the expected support, and the candidates are verified by an exact count. Like :class:`TUFP`, it reads the
    ``item(probability)`` file format; the other uncertain miners read ``items:probabilities``.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input uncertain transactional database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction, ``item(probability)<sep>item(probability)...``, e.g. ``a(0.9)\tb(0.8)``. The format of a file
        (csv, tsv, txt, parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension
        is read as text. A data frame needs a column ``Transactions`` with the items of each transaction written
        ``item(probability)``, or a column ``Transactions`` with the items and a column ``uncertain`` with their
        probabilities.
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
        and False does not keep them; None, the default, takes the default of the class, which is
        False. Their number, :meth:`getNumberOfCandidates`, is counted in either case.

    Attributes
    ----------
    timeout : float or None
        Time limit of one call of :meth:`mine`, in seconds; None means no limit.
    memoryLimitMB : float or None
        Limit of the resident memory of the process during :meth:`mine`, in mebibytes; None means no limit.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("CUFPTree", ...)``, which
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
    PUFGrowth : Prefix-capped tree (PUF-tree) with exact verification.
    TubeP : PUF-tree with a tighter bound for long patterns.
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

    The keys of :meth:`getPatterns` are the items of a pattern, joined by a tab, in the order of the
    conditional trees (suffix first).

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    As implemented, CUFP-tree grows the patterns from a prefix tree whose nodes store upper bounds of the expected support, and verifies
    every generated pattern by an exact count, so that the search is complete although the tree is not exact.
    The implementation deviates from [1]_: the tree is the prefix-capped tree of :class:`PUFGrowth`, and the
    CUFP-tree of [1]_, which stores the probabilities of the item combinations of a path in each node, is not built.
    The algorithm has the following steps.

    1. *Expected support of the items.* One scan of the database sums the probabilities of every item, which gives
       :math:`expSup(i)`. Since the expected support is anti-monotone, the items with :math:`expSup(i) < minSup` are
       removed, and the remaining items are ranked in decreasing order of expected support. Every frequent item is
       recorded as a candidate with its exact expected support.
    2. *Construction of the prefix-capped tree.* Every transaction with at least two frequent items, reduced to these
       items and sorted by rank, is inserted as a path from the root. The node of the item at position :math:`m` of
       the sorted transaction :math:`t_k` adds to its value the cap

       .. math::

          cap(i_m, t_k) = p(i_m, t_k) \cdot \max_{l < m} p(i_l, t_k),

       and the first node of the path adds :math:`p(i_1, t_k)`. A header table lists the nodes of every item.
    3. *Pattern growth.* The items of a (conditional) tree of a suffix :math:`S` are visited in increasing order of
       their bound. For each item :math:`x`, the pattern :math:`\{x\} \cup S` is recorded as a candidate, and the
       sum :math:`s(x)` of the values of the nodes of :math:`x` is computed. If :math:`s(x) \geq minSup`, the prefix
       paths of these nodes, each weighted by the value of its node, form the conditional pattern base of :math:`x`;
       the items whose summed weight in the base is below minSup are removed, and the remaining paths form the
       conditional tree of :math:`\{x\} \cup S`, which is mined recursively. The nodes of :math:`x` are then
       detached from the tree.
    4. *Verification.* A final scan of the database computes the exact expected support of every candidate with at
       least two items, and the candidates whose expected support reaches minSup are output.

    *Pruning.* Since every pattern :math:`X` with two or more items that ends with :math:`i_m` in :math:`t_k` contains
    some earlier item :math:`i_l`, :math:`P(X, t_k) \leq p(i_m, t_k) \cdot p(i_l, t_k) \leq cap(i_m, t_k)`. Hence the
    summed weight of an item :math:`y` in the conditional pattern base of :math:`x` is an upper bound of
    :math:`expSup(\{y, x\} \cup S)`, and removing the items whose bound is below minSup loses no frequent pattern.
    The upper bound, however, admits false positives, which the verification of step 4 removes.

    *Termination.* A branch ends when a conditional pattern base has no item whose bound reaches minSup; the search
    ends when every item of the initial tree has been visited. :meth:`getNumberOfCandidates` counts the frequent items
    and the generated patterns, that is, the patterns whose expected support is computed exactly.

    *Running example* (the database of the Notes, minSup = 2). The first scan gives :math:`expSup(a) = 4.3`,
    :math:`expSup(b) = 4.1` and :math:`expSup(c) = 3.0`, so that all three items are kept with the ranks a, b, c.
    The tree has the path a:4.3, b:2.77, c:1.26, the branch a:4.3, c:0.63 (transaction 4, :math:`0.7 \cdot 0.9`) and
    the path b:0.8, c:0.72 (transaction 5). The bound of c is :math:`1.26 + 0.63 + 0.72 = 2.61 \geq 2`, but in its
    conditional pattern base {(a, b):1.26, (a):0.63, (b):0.72} the bounds of a and b are 1.89 and 1.98, so that no
    pattern with c and another item is generated. The conditional pattern base of b is {(a):2.77}, which yields the
    candidate (b, a). The candidates are a, b, c and (b, a), so :meth:`getNumberOfCandidates` returns 4; the
    verification confirms :math:`expSup(ab) = 2.77`, and four frequent patterns are found.

    References
    ----------
    .. [1] C.-W. Lin and T.-P. Hong, "A new mining approach for uncertain databases using CUFP trees," *Expert Systems with Applications*, vol. 39,
       no. 4, pp. 4084-4093, 2012. https://doi.org/10.1016/j.eswa.2011.09.087

    Examples
    --------
    >>> _ = open("uncertainDB.txt", "w").write(
    ...     "a(0.9)\tb(0.8)\tc(0.6)\na(0.8)\tb(0.9)\na(0.7)\tb(0.9)\tc(0.8)\n"
    ...     "a(0.9)\tc(0.7)\nb(0.8)\tc(0.9)\na(1.0)\tb(0.7)\n")
    >>> from PAMI.uncertainFrequentPattern.basic.CUFPTree import CUFPTree
    >>> miner = CUFPTree("uncertainDB.txt", minSup=2)
    >>> miner.mine()
    Uncertain Frequent patterns were successfully generated using CUFPTree algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), round(support, 2))
    'a' 4.3
    'b' 4.1
    'b\ta' 2.77
    'c' 3.0

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns`` and
    ``Support``:

    >>> miner.save("uncertainPatterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.uncertainFrequentPattern.basic.CUFPTree inputFile outputFile minSup [sep]
    """

    _startTime = float()
    _endTime = float()
    _minSup = str()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _database1 = None

    def __init__(self, iFile, minSup, sep='\t') -> None:
        self._finalPatterns = {}
        self._Database = []
        super().__init__(iFile, minSup, sep)

    def _creatingItemSets(self) -> None:
        """
        Scans the uncertain transactional dataset

        :return: None
        """
        self._Database = [[_Item(item, probability) for item, probability in transaction]
                          for transaction in _ab._readUncertainDatabase(self._iFile, self._sep, bracketFormat=True,
                                                                        algorithm=type(self).__name__)]

    def _frequentOneItem(self) -> Tuple[dict, List]:
        """
        Takes the self.Database and calculates the support of each item in the dataset and assign the ranks to the items by decreasing support and returns the frequent items list

        :param self.Database : it represents the one self.Database in database
        :type self.Database : list
        :return: tuple
        """

        mapSupport = {}
        for i in self._Database:
            for j in i:
                if j.item not in mapSupport:
                    mapSupport[j.item] = j.probability
                else:
                    mapSupport[j.item] += j.probability
        mapSupport = {k: v for k, v in mapSupport.items() if v >= self._threshold.lower}
        plist = [k for k, v in sorted(mapSupport.items(), key=lambda x: x[1], reverse=True)]
        self._itemRank = dict([(index, item) for (item, index) in enumerate(plist)])
        return mapSupport, plist

    def _buildTree(self, data, info) -> '_Tree':
        """
        It takes the self.Database and support of each item and construct the main tree with setting root node as null

        :param data : it represents the one self.Database in database
        :type data : list
        :param info : it represents the support of each item
        :type info : dict
        :return: Dictionary
        """

        rootNode = _Tree(self._threshold.lower, self._candidates)
        rootNode.info = info.copy()
        for i in range(len(data)):
            rootNode.addTransaction(data[i])
        return rootNode

    def _updateTransactions(self, dict1) -> List:
        """
        Remove the items which are not frequent from self.Database and updates the self.Database with rank of items

        :param dict1 : frequent items with support
        :type dict1 : dictionary
        :return: list
        """

        list1 = []
        for tr in self._Database:
            list2 = []
            for i in range(0, len(tr)):
                if tr[i].item in dict1:
                    list2.append(tr[i])
            if len(list2) >= 2:
                basket = list2
                basket.sort(key=lambda val: self._itemRank[val.item])
                list2 = basket
                list1.append(list2)
        return list1

    @staticmethod
    def _check(i, x) -> int:
        """To check the presence of item or pattern in transaction."""

        # This method taken a transaction as input and returns the tree
        for m in x:
            k = 0
            for n in i:
                if m == n.item:
                    k += 1
            if k == 0:
                return 0
        return 1

    def _convert(self, value) -> float:
        """
        To convert the type of user specified minSup value

        :param value: user specified minSup value
        :return: converted type minSup value
        """
        return _ab._convertMinSup(value, len(self._Database))

    def _removeFalsePositives(self) -> None:
        """
        To remove the false positive patterns generated in frequent patterns.

        :return: patterns with accurate probability
        """
        self._recordCandidates(self._candidates)
        periods = {}
        for i in self._Database:
            for x, y in self._candidates.items():
                if len(x) == 1:
                    periods[x] = y
                else:
                    s = 1
                    check = self._check(i, x)
                    if check == 1:
                        for j in i:
                            if j.item in x:
                                s *= j.probability
                        if x in periods:
                            periods[x] += s
                        else:
                            periods[x] = s
        for x, y in periods.items():
            y, reached = self._threshold.reaches(y, x)
            if reached:
                sample = "\t".join(x)
                self._finalPatterns[sample] = y

    @deprecated(
        "'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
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
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        self._minSup = self._convert(self._userMinSup)
        self._threshold = _ab._ExactMinSup(self._userMinSup, self._minSup, self._Database)
        self._finalPatterns = {}
        mapSupport, plist = self._frequentOneItem()
        # the frequent items are patterns even if no transaction holds two of them, so that the tree omits them
        self._candidates = {(item,): support for item, support in mapSupport.items()}
        self._database1 = self._updateTransactions(mapSupport)
        info = {k: v for k, v in mapSupport.items()}
        Tree1 = self._buildTree(self._database1, info)
        Tree1.generatePatterns([])
        self._removeFalsePositives()
        print("Uncertain Frequent patterns were successfully generated using CUFPTree algorithm")
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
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

    def getPatternsAsDataFrame(self) -> _ab._pd.DataFrame:
        """Return the frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern separated by a space) and ``Support``:

            * ``Support`` (float) -- expected support of the pattern
        """

        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' ').strip(), b])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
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
        writer = open(self._oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s1 = x.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self) -> dict:
        """Return the frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the support of the pattern (float).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Uncertain Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = CUFPTree(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = CUFPTree(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Uncertain Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python CUFPTree.py inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
