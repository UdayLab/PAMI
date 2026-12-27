"""TubeP: frequent pattern mining in uncertain transactional databases.

The algorithm is implemented by the class :class:`TubeP`.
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

from PAMI.uncertainFrequentPattern.basic import abstract as _fp
from typing import List, Dict, Tuple, Set, Union, Any, Generator
import pandas as pd
from PAMI import _databaseIO as _dbIO


_fp._sys.setrecursionlimit(20000)


class _Item:
    """
    A class used to represent the item with probability in transaction of dataset

    :Attributes:

    item : int or word
            Represents the name of the item
    probability : float
            Represent the existential probability(likelihood presence) of an item
    """

    def __init__(self, item: int, probability: float) -> None:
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

    def __init__(self, item: int, children: list) -> None:
        self.item = item
        self.probability = 1
        self.prefixProbability = 1
        self.children = children
        self.parent = None

    def addChild(self, node) -> None:
        """
        This function is used to add a child
        """
        self.children[node.item] = node
        node.parent = self


def printTree(root) -> None:
    """
    To print the tree with root node through recursion

    :param root: root node of  tree
    :return: details of tree
    """
    for x, y in root.children.items():
        print(x, y.item, y.probability, y.parent.item, y.prefixProbability)
        printTree(y)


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
        addConditionalTransaction(prefixPaths, supportOfItems)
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

    def addTransaction(self, transaction: list) -> None:
        """
        Adding transaction into tree

        :param transaction : it represents the one transaction in database
        :type transaction : list
        """
        currentNode = self.root
        k = 0
        for i in range(len(transaction)):
            k += 1
            if transaction[i].item not in currentNode.children:
                newNode = _Node(transaction[i].item, {})
                newNode.k = k
                newNode.prefixProbability = transaction[i].probability
                l1 = i - 1
                temp = []
                while l1 >= 0:
                    temp.append(transaction[l1].probability)
                    l1 -= 1
                if len(temp) == 0:
                    newNode.probability = transaction[i].probability
                else:
                    newNode.probability = max(temp) * transaction[i].probability
                currentNode.addChild(newNode)
                if transaction[i].item in self.summaries:
                    self.summaries[transaction[i].item].append(newNode)
                else:
                    self.summaries[transaction[i].item] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i].item]
                currentNode.prefixProbability = max(transaction[i].probability, currentNode.prefixProbability)
                currentNode.k = k
                l1 = i - 1
                temp = []
                while l1 >= 0:
                    temp.append(transaction[l1].probability)
                    l1 -= 1
                if len(temp) == 0:
                    currentNode.probability += transaction[i].probability
                else:
                    nn = max(temp) * transaction[i].probability
                    currentNode.probability += nn

    def addConditionalTransaction(self, transaction: list, weights: list, probabilities: list) -> None:
        """
        Constructing conditional tree from prefixPaths

        :param transaction: the items of one prefix path, in the order of the conditional tree
        :type transaction: list
        :param weights: the weight that the path adds to the node of each item (same order)
        :type weights: list
        :param probabilities: the largest probability of each item on the path (same order)
        :type probabilities: list
        """
        currentNode = self.root
        k = 0
        for i in range(len(transaction)):
            k += 1
            if transaction[i] not in currentNode.children:
                newNode = _Node(transaction[i], {})
                newNode.k = k
                newNode.prefixProbability = probabilities[i]
                newNode.probability = weights[i]
                currentNode.addChild(newNode)
                if transaction[i] in self.summaries:
                    self.summaries[transaction[i]].append(newNode)
                else:
                    self.summaries[transaction[i]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i]]
                currentNode.k = k
                currentNode.prefixProbability = max(currentNode.prefixProbability, probabilities[i])
                currentNode.probability += weights[i]

    def conditionalPatterns(self, alpha, tighten: bool = False) -> Tuple:
        """
        Generates all the conditional patterns of respective node

        :param alpha : it represents the Node in tree
        :type alpha : _Node
        :param tighten: True if the patterns of the conditional tree have three or more items, so that the value of
            a node of alpha is multiplied, for every item on its prefix path, by the largest probability of that item
            at its node (the bound tube-P of the paper)
        :type tighten: bool
        """
        finalPatterns = []
        weights = []
        probabilities = []
        for i in self.summaries[alpha]:
            s = i.probability
            set2 = []
            w = []
            q = []
            while i.parent.item is not None:
                i = i.parent
                set2.append(i.item)
                w.append(s * i.prefixProbability if tighten else s)
                q.append(i.prefixProbability)
            if len(set2) > 0:
                set2.reverse()
                w.reverse()
                q.reverse()
                finalPatterns.append(set2)
                weights.append(w)
                probabilities.append(q)
        return self.conditionalTransactions(finalPatterns, weights, probabilities)

    def conditionalTransactions(self, condPatterns: list, weights: list, probabilities: list) -> Tuple:
        """
        It generates the conditional patterns with frequent items

        :param condPatterns: condPatterns generated from condition pattern method for respective node
        :type condPatterns: list
        :param weights: the weight of every item of every conditional pattern
        :type weights: list
        :param probabilities: the largest probability of every item of every conditional pattern
        :type probabilities: list
        """
        minSup = self.minSup
        pat = []
        wts = []
        prs = []
        data1 = {}
        for i in range(len(condPatterns)):
            for j, w in zip(condPatterns[i], weights[i]):
                if j in data1:
                    data1[j] += w
                else:
                    data1[j] = w
        updatedDict = {k: v for k, v in data1.items() if v >= minSup}
        for p, w, q in zip(condPatterns, weights, probabilities):
            kept = [(v, w1, q1) for v, w1, q1 in zip(p, w, q) if v in updatedDict]
            kept.sort(key=lambda x: updatedDict.get(x[0]), reverse=True)
            if len(kept) > 0:
                pat.append([v for v, _, _ in kept])
                wts.append([w1 for _, w1, _ in kept])
                prs.append([q1 for _, _, q1 in kept])
        return pat, wts, prs, updatedDict

    def removeNode(self, nodeValue) -> None:
        """
        Removing the node from tree

        :param nodeValue : it represents the node in tree
        :type nodeValue : node
        """
        for i in self.summaries[nodeValue]:
            del i.parent.children[nodeValue]

    def generatePatterns(self, prefix: list) -> None:
        """
        Generates the patterns

        :param prefix : forms the combination of items
        :type prefix : list
        """
        minSup = self.minSup
        for i in sorted(self.summaries, key=lambda x: (self.info.get(x))):
            pattern = prefix[:]
            pattern.append(i)
            # the summed value of the nodes of i bounds the expected support of the pattern (tube-P, Eq. 4.5 of [1])
            s = 0
            for x in self.summaries[i]:
                s += x.probability
            self.patterns[tuple(pattern)] = self.info[i]
            if s >= minSup:
                patterns, weights, probabilities, info = self.conditionalPatterns(i, len(pattern) >= 2)
                conditionalTree = _Tree(self.minSup, self.patterns)
                conditionalTree.info = info.copy()
                for pat in range(len(patterns)):
                    conditionalTree.addConditionalTransaction(patterns[pat], weights[pat], probabilities[pat])
                if len(patterns) > 0:
                    conditionalTree.generatePatterns(pattern)
            self.removeNode(i)


from PAMI._candidatePatterns import CandidatePatternsMixin


class TubeP(CandidatePatternsMixin, _fp._frequentPatterns):
    r"""Frequent pattern mining in uncertain transactional databases with the TubeP algorithm.

    The two algorithms of [1]_, TubeP and TubeS, discover the complete set of frequent patterns in an uncertain
    transactional database from a PUF-tree whose bounds are tightened for patterns of three or more items, so
    that fewer candidates are generated than by PUF-growth. TubeP bounds the probability of a long pattern by the cap
    times the largest existential probabilities, recorded at their nodes, of its items other than the last two.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("TubeP", ...)``, which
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
    TubeS : The same search with a bound from the second-largest probability.
    PUFGrowth : PUF-tree with the cap bound only.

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
    TubeP grows the patterns from a prefix tree whose nodes store upper bounds of the expected support, and verifies
    every generated pattern by an exact count, so that the search is complete although the tree is not exact.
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
       paths of these nodes, weighted by the value of their node (tightened as described below when
       :math:`\{x\} \cup S` has two or more items), form the conditional pattern base of :math:`x`;
       the items whose summed weight in the base is below minSup are removed, and the remaining paths form the
       conditional tree of :math:`\{x\} \cup S`, which is mined recursively. The nodes of :math:`x` are then
       detached from the tree.
    4. *Verification.* A final scan of the database computes the exact expected support of every candidate with at
       least two items, and the candidates whose expected support reaches minSup are output.

    *Bound of long patterns (tube-P).* Every node also stores a value :math:`q`, the largest probability of the
    item of the node over the transactions that share the node; a node of a conditional tree takes the largest
    :math:`q` of the nodes of the parent tree that are merged into it. When the conditional tree of a pattern
    :math:`X` with two or more items is built in step 3, a node of :math:`x` passes to each node :math:`y` of its
    prefix path its value multiplied by the :math:`q` of :math:`y`, instead of its value alone. The value that
    reaches :math:`y` is thus the cap of the last item of :math:`X \cup \{y\}` multiplied by the largest
    probabilities of the items of :math:`X \cup \{y\}` other than the last two, which is the bound tube-P of [1]_:
    for :math:`X = \{x_1, \ldots, x_k\}` ending with :math:`x_k` in :math:`t_k`, :math:`P(X, t_k) = p(x_k, t_k) \cdot
    p(x_{k-1}, t_k) \cdot \prod_{i \leq k-2} p(x_i, t_k) \leq cap(x_k, t_k) \cdot \prod_{i \leq k-2} p(x_i, t_k)`, and
    the maxima over the shared paths do not decrease the right-hand side. The bound is therefore at most the cap and
    never below the expected support, so that TubeP tests at most as many candidates as :class:`PUFGrowth` and finds
    the same patterns.

    *Pruning.* Since every pattern :math:`X` with two or more items that ends with :math:`i_m` in :math:`t_k` contains
    some earlier item :math:`i_l`, :math:`P(X, t_k) \leq p(i_m, t_k) \cdot p(i_l, t_k) \leq cap(i_m, t_k)`. Hence the
    summed weight of an item :math:`y` in the conditional pattern base of :math:`x` (the cap, or tube-P for three or more
    items) is an upper bound of :math:`expSup(\{y, x\} \cup S)`, and removing the items whose bound is below minSup loses no frequent pattern.
    The upper bound, however, admits false positives, which the verification of step 4 removes.

    *Termination.* A branch ends when a conditional pattern base has no item whose bound reaches minSup; the search
    ends when every item of the initial tree has been visited. :meth:`getNumberOfCandidates` counts the frequent items
    and the generated patterns, that is, the patterns whose expected support is computed exactly.

    *Running example* (the database of the Notes, minSup = 2). The first scan gives :math:`expSup(a) = 4.3`,
    :math:`expSup(b) = 4.1` and :math:`expSup(c) = 3.0`, so that all three items are kept with the ranks a, b, c.
    The tree has the path a:4.3, b:2.77, c:1.26, the branch a:4.3, c:0.63 (transaction 4, :math:`0.7 \cdot 0.9`) and
    the path b:0.8, c:0.72 (transaction 5). The bound of c is :math:`1.26 + 0.63 + 0.72 = 2.61 \geq 2`, but in its
    conditional pattern base {(a, b):1.26, (a):0.63, (b):0.72} the bounds of a and b are 1.89 and 1.98, so that no
    pattern with c and another item is generated (patterns of two items are bounded by the cap alone, so that the
    tightening of tube-P does not change this example). The conditional pattern base of b is {(a):2.77}, which yields the
    candidate (b, a). The candidates are a, b, c and (b, a), so :meth:`getNumberOfCandidates` returns 4; the
    verification confirms :math:`expSup(ab) = 2.77`, and four frequent patterns are found.

    References
    ----------
    .. [1] C. K.-S. Leung and R. K. MacKinnon, "Fast algorithms for frequent itemset mining from uncertain data," in *Proc. IEEE ICDM*,
       2014, pp. 893-898. https://doi.org/10.1109/ICDM.2014.146

    Examples
    --------
    >>> _ = open("uncertainDB.txt", "w").write(
    ...     "a\tb\tc:0.9\t0.8\t0.6\na\tb:0.8\t0.9\na\tb\tc:0.7\t0.9\t0.8\n"
    ...     "a\tc:0.9\t0.7\nb\tc:0.8\t0.9\na\tb:1.0\t0.7\n")
    >>> from PAMI.uncertainFrequentPattern.basic.TubeP import TubeP
    >>> miner = TubeP("uncertainDB.txt", minSup=2)
    >>> miner.mine()
    Uncertain Frequent patterns were generated successfully using TubeP algorithm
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

       $ python -m PAMI.uncertainFrequentPattern.basic.TubeP inputFile outputFile minSup [sep]
    """
    _startTime = float()
    _endTime = float()
    _minSup = str()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()

    def __init__(self, iFile, minSup, sep='\t') -> None:
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        super().__init__(iFile, minSup, sep)

    def _creatingItemSets(self) -> None:
        """
        Scans the dataset and stores the transactions into Database variable
        """
        self._Database = [[_Item(item, probability) for item, probability in transaction]
                          for transaction in _fp._readUncertainDatabase(self._iFile, self._sep,
                                                                        algorithm=type(self).__name__)]

    def _frequentOneItem(self) -> Tuple:
        """
        Takes the transactions and calculates the support of each item in the dataset and assign the ranks to the items by decreasing support and returns the frequent items list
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
        self._rank = dict([(index, item) for (item, index) in enumerate(plist)])
        return mapSupport, plist

    def _buildTree(self, data: list, info) -> _Tree:
        """
        It takes the transactions and support of each item and construct the main tree with setting root node as null

        :param data : it represents the one transaction in database
        :type data : list
        :param info : it represents the support of each item
        :type info : dictionary
        """
        rootNode = _Tree(self._threshold.lower, self._candidates)
        rootNode.info = info.copy()
        for i in range(len(data)):
            rootNode.addTransaction(data[i])
        return rootNode

    def _updateTransactions(self, dict1) -> List:
        """
        Remove the items which are not frequent from transactions and updates the transactions with rank of items

        :param dict1 : frequent items with support
        :type dict1 : dictionary
        """
        list1 = []
        for tr in self._Database:
            list2 = []
            for i in range(0, len(tr)):
                if tr[i].item in dict1:
                    list2.append(tr[i])
            if len(list2) >= 2:
                basket = list2
                basket.sort(key=lambda val: self._rank[val.item])
                list2 = basket
                list1.append(list2)
        return list1

    def _Check(self, i, x) -> int:
        """To check the presence of item or pattern in transaction."""
        for m in x:
            k = 0
            for n in i:
                if m == n.item:
                    k += 1
            if k == 0:
                return 0
        return 1

    def _convert(self, value) -> Union[int, float]:
        """
        To convert the type of user specified minSup value

        :param value: user specified minSup value
        :return: converted type minSup value
        """
        return _fp._convertMinSup(value, len(self._Database))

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
                    check = self._Check(i, x)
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
        self._startTime = _fp._time.time()
        self._creatingItemSets()
        self._minSup = self._convert(self._userMinSup)
        self._threshold = _fp._ExactMinSup(self._userMinSup, self._minSup, self._Database)
        self._finalPatterns = {}
        mapSupport, plist = self._frequentOneItem()
        # the frequent items are patterns even if no transaction holds two of them, so that the tree omits them
        self._candidates = {(item,): support for item, support in mapSupport.items()}
        transactions1 = self._updateTransactions(mapSupport)
        info = {k: v for k, v in mapSupport.items()}
        Tree1 = self._buildTree(transactions1, info)
        Tree1.generatePatterns([])
        self._removeFalsePositives()
        print("Uncertain Frequent patterns were generated successfully using TubeP algorithm")
        self._endTime = _fp._time.time()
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

    def getPatternsAsDataFrame(self) -> pd.DataFrame:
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
        self.oFile = outFile
        writer = open(self.oFile, 'w+')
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
    if len(_fp._sys.argv) == 4 or len(_fp._sys.argv) == 5:
        if len(_fp._sys.argv) == 5:
            _ap = TubeP(_fp._sys.argv[1], _fp._sys.argv[3], _fp._sys.argv[4])
        if len(_fp._sys.argv) == 4:
            _ap = TubeP(_fp._sys.argv[1], _fp._sys.argv[3])
        _ap.mine()
        print("Total number of  Uncertain Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_fp._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python TubeP.py inputFile outputFile minSup [sep]")
        _fp._sys.exit(1)
