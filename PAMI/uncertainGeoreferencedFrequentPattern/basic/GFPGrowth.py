"""GFPGrowth: geo-referenced frequent pattern mining in uncertain transactional databases.

The algorithm is implemented by the class :class:`GFPGrowth`.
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

from PAMI.uncertainGeoreferencedFrequentPattern.basic import abstract as _ab
import pandas as pd
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI.uncertainFrequentPattern.basic import abstract as _uncertain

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

    def __init__(self, item, children):
        self.item = item
        self.probability = 1
        self.children = children
        self.parent = None

    def addChild(self, node):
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

    def __init__(self, minSup=0, patterns=None, neighbours=None):
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # the threshold, the store of candidates and the (mutual) neighbours of the miner that builds the tree
        self.minSup = minSup
        self.patterns = {} if patterns is None else patterns
        self.neighbours = {} if neighbours is None else neighbours

    def addTransaction(self, transaction):
        """
        Adding transaction into tree

        :param transaction : it represents the one self.Database in database
        :type transaction : list
        """
        currentNode = self.root
        for i in range(len(transaction)):
            if transaction[i].item not in currentNode.children:
                newNode = _Node(transaction[i].item, {})
                nei = self.neighbours.get(transaction[i].item)
                l1 = i - 1
                lp = []
                while l1 >= 0:
                    if nei == None:
                        break
                    if transaction[l1].item in nei:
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

    def addConditionalPattern(self, transaction, sup):
        """
        constructing conditional tree from prefixPaths

        :param transaction : it represents the one self.Database in database
        :type transaction : list
        :param sup : support of prefixPath taken at last child of the path
        :type sup : int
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

    def conditionalPatterns(self, alpha):
        """
        Generates all the conditional patterns of respective node

        :param alpha : it represents the Node in tree
        :type alpha : _Node
        """

        # This method generates conditional patterns of node by traversing the tree
        finalPatterns = []
        sup = []
        for i in self.summaries[alpha]:
            j = i.item
            s = i.probability
            set2 = []
            while i.parent.item is not None:
                if self.neighbours.get(j) is not None:
                    #print(_neighbourList.get(j))
                    if i.parent.item in self.neighbours[j]:
                        set2.append(i.parent.item)
                i = i.parent
            if len(set2) > 0:
                set2.reverse()
                finalPatterns.append(set2)
                sup.append(s)
        finalPatterns, support, info = self.conditionalTransactions(finalPatterns, sup)
        return finalPatterns, support, info

    def removeNode(self, nodeValue):
        """
        Removing the node from tree

        :param nodeValue : it represents the node in tree
        :type nodeValue : node
        """

        for i in self.summaries[nodeValue]:
            del i.parent.children[nodeValue]

    def conditionalTransactions(self, condPatterns, support):
        """
        It generates the conditional patterns with frequent items

        :param condPatterns : conditionalPatterns generated from conditionalPattern method for respective node
        :type condPatterns : list
        :param support : the support of conditional pattern in tree
        :type support : int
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

    def generatePatterns(self, prefix):
        """
        Generates the patterns

        :param prefix : forms the combination of items
        :type prefix : list
        """

        minSup = self.minSup
        for i in sorted(self.summaries, key=lambda x: (self.info.get(x))):
            pattern = prefix[:]
            pattern.append(i)
            s = 0
            for x in self.summaries[i]:
                s += x.probability
            self.patterns[tuple(pattern)] = self.info[i]
            if s >= minSup:
                patterns, support, info = self.conditionalPatterns(i)
                conditionalTree = _Tree(self.minSup, self.patterns, self.neighbours)
                conditionalTree.info = info.copy()
                for pat in range(len(patterns)):
                    conditionalTree.addConditionalPattern(patterns[pat], support[pat])
                if len(patterns) > 0:
                    conditionalTree.generatePatterns(pattern)
            self.removeNode(i)


from PAMI._candidatePatterns import CandidatePatternsMixin


class GFPGrowth(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Geo-referenced frequent pattern mining in uncertain transactional databases with the GFP-growth algorithm.

    GFP-growth [1]_ discovers the frequent patterns of an uncertain geo-referenced transactional database whose
    items are spatial objects and whose patterns consist of neighbouring objects. The neighbourhood is read
    from a second file. The patterns are grown from a prefix-capped tree, as in PUF-growth, but a conditional
    pattern base keeps only the items that are neighbours of the item of the conditional tree, so that
    patterns of distant objects are never generated.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input uncertain transactional database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction, ``item<sep>item...:probability<sep>probability...``: the items, a colon, and the existential
        probabilities of the items in the same order, e.g. ``a\tb:0.9\t0.8``. The format of a file (csv, tsv, txt,
        parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension is read as text.
        A data frame needs a column ``Transactions`` with the items of each transaction and a column
        ``uncertain`` with their probabilities (a list per row, or a str of values separated by ``sep``).
    nFile : str or os.PathLike or pandas.DataFrame
        Neighbourhood file: the name or URL of a file in which every line is ``item<sep>neighbour<sep>neighbour...``,
        an item followed by the items that are its neighbours, or a data frame with the columns ``items`` and
        ``Neighbours`` (a list of the neighbours of the item in every row). An item without a line has no neighbours,
        and two items are neighbours only if each lists the other.
    minSup : int, float or str
        Minimum expected support (minSup). An int is an expected support, and a float is a proportion of the number
        of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items and probabilities in a line of the database, and of the items in a line of the
        neighbourhood file.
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
    rank : dict of str to int
        Rank of every item whose expected support reaches minSup, in descending order of expected support; set by
        :meth:`mine`.
    Database1 : list of list
        The transactions with at least two such items, sorted by rank, from which the tree was built; set by
        :meth:`mine`.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GFPGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not
         occur.
       - ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``item<sep>neighbour<sep>...``.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    PUFGrowth : The same tree without a neighbourhood constraint.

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

    Let :math:`N(i) \subseteq I` be the neighbours of item :math:`i`, two items being neighbours only if each lists
    the other. A geo-referenced frequent pattern is a frequent pattern whose items are pairwise neighbours. A
    candidate is a pattern whose expected support is computed exactly and compared with minSup.

    The keys of :meth:`getPatterns` are the items of a pattern, joined by a tab, suffix first;
    in :meth:`getPatternsAsDataFrame` they are separated by a space.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    GFP-growth generates candidates from a prefix-capped tree whose node values are upper bounds of the expected
    supports, restricts every conditional pattern base to the neighbours of its item, and verifies the candidates by
    an exact count. The algorithm has the following steps.

    1. *Expected support of the items.* One scan of the database sums the probabilities of every item; the items
       whose expected support is below minSup are removed, and the remaining items are ranked in descending order of
       expected support. Every remaining item is recorded as a candidate with its exact expected support.
    2. *Construction of the tree.* Every transaction with at least two remaining items, sorted by rank, is inserted
       as a path of a prefix tree with a header table. A node of item :math:`i` accumulates, over the transactions
       that pass through it, the cap :math:`p(i, t_k) \cdot \max_j p(j, t_k)`, where :math:`j` ranges over the earlier
       items of the path, or :math:`p(i, t_k)` if there is none. When a transaction creates the node, only the
       earlier items that are neighbours of :math:`i` are considered, whereas when it passes through an existing node
       all earlier items are considered; the second rule yields a cap that is never smaller, so that both remain
       upper bounds.
    3. *Pattern growth.* The items of a tree are visited in ascending order of their (capped) support. For an item
       :math:`x` and a suffix :math:`S`, the pattern :math:`\{x\} \cup S` is recorded as a candidate. If the sum of
       the caps of the nodes of :math:`x` reaches minSup, the prefix paths of these nodes, restricted to the
       neighbours of :math:`x`, form its conditional pattern base; the items whose capped local support is below
       minSup are removed, and the remaining paths form the conditional tree, which is mined recursively. The nodes
       of :math:`x` are then removed from the tree.
    4. *Verification.* A further scan computes the exact expected support of every candidate of two or more items.
       A candidate is output if its items are pairwise neighbours and its expected support reaches minSup, and the
       result is returned by :meth:`getPatterns`.

    *Pruning.* Since :math:`P(X, t_k) \leq p(x, t_k) \cdot \max_j p(j, t_k)` for every pattern :math:`X` of two or
    more items whose last item in the path is :math:`x`, the capped support of a pattern is not below its expected
    support; an item whose capped local support is below minSup therefore extends to no frequent pattern, and its
    removal is safe. The restriction to neighbours is safe because a pattern containing two items that are not
    neighbours is not a geo-referenced pattern.

    *Exactness.* Since the caps only bound the expected supports and a conditional pattern base checks the
    neighbourhood of its own item only, the candidates may contain false positives and items that are not pairwise
    neighbours; both are removed in step 4, so that the output is exact.

    *Running example* (the database of the Examples, minSup = 0.25 · 6 = 1.5). The expected supports of the items
    are a 4.3, b 4.1 and c 3.0, and the mutual neighbours are a and b, b and c. The tree has the nodes a (4.3), a-b
    (2.77), a-b-c (1.2), a-c (0.7), b (0.8) and b-c (0.72). The conditional pattern base of c keeps only b, its
    neighbour, with capped support 1.2 + 0.72 = 1.92, which gives the candidate (c, b); a is dropped, so that (c, a),
    whose expected support is 1.73, is never generated. The conditional pattern base of b gives (b, a) with capped
    support 2.77. The exact count confirms 1.92 and 2.77, so that the five candidates give five patterns, and
    :meth:`getNumberOfCandidates` returns 5.

    References
    ----------
    .. [1] P. Likhitha, P. Veena, R. U. Kiran and K. Zettsu, "Discovering geo-referenced frequent patterns in uncertain geo-referenced transactional
       databases," in *Proc. PAKDD*, LNCS 13937, 2023, pp. 29-41. https://doi.org/10.1007/978-3-031-33380-4_3

    Examples
    --------
    >>> _ = open("uncertainDB.txt", "w").write(
    ...     "a\tb\tc:0.9\t0.8\t0.6\na\tb:0.8\t0.9\na\tb\tc:0.7\t0.9\t0.8\n"
    ...     "a\tc:0.9\t0.7\nb\tc:0.8\t0.9\na\tb:1.0\t0.7\n")
    >>> _ = open("neighbours.txt", "w").write("a\tb\nb\ta\tc\nc\tb\n")
    >>> from PAMI.uncertainGeoreferencedFrequentPattern.basic.GFPGrowth import GFPGrowth
    >>> miner = GFPGrowth("uncertainDB.txt", "neighbours.txt", minSup=0.25)
    >>> miner.mine()
    Geo-Referenced Frequent patterns were generated from uncertain databases successfully using GFP algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), round(support, 2))
    'a' 4.3
    'b' 4.1
    'b\ta' 2.77
    'c' 3.0
    'c\tb' 1.92

    The pattern ``ac`` has expected support 1.73 but is not reported, since a and c are not neighbours.

    >>> miner.getPatternsAsDataFrame().shape
    (5, 2)

    From a terminal, the program reads ``inputFile`` and ``neighbourFile``, mines them with ``minSup`` and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.uncertainGeoreferencedFrequentPattern.basic.GFPGrowth inputFile outputFile neighbourFile minSup [sep]
    """


    _startTime = float()
    _endTime = float()
    _minSup = str()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    #Database1 = None


    def __init__(self, iFile, nFile, minSup, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        super().__init__(iFile, nFile, minSup, sep)

    def _creatingItemSets(self):
        """
        Scans the uncertain transactional dataset
        """
        self._Database = [[_Item(item, probability) for item, probability in transaction]
                          for transaction in _uncertain._readUncertainDatabase(self._iFile, self._sep,
                                                                               algorithm=type(self).__name__)]

    def _creatingNeighbours(self):
        """
        Scans the uncertain transactional dataset
        """
        listed = {}
        if isinstance(self._nFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._nFile, 'GFPGrowth', 'neighbourhood', argument='nFile')
            columns = self._nFile.columns.values.tolist()
            if 'items' in columns and 'Neighbours' in columns:
                for item, neighbours in zip(self._nFile['items'].tolist(), self._nFile['Neighbours'].tolist()):
                    listed[str(item)] = {str(n) for n in _uncertain._splitValues(neighbours, self._sep)}
        else:
            if isinstance(self._nFile, str) and _ab._validators.url(self._nFile):
                lines = [line.decode("utf-8") for line in _dbIO.openUrl(self._nFile, self._sep)]
            else:
                try:
                    with _dbIO.openDatabase(self._nFile, self._sep) as f:
                        lines = list(f)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
            for line in lines:
                temp = [i.strip() for i in line.split(self._sep)]
                temp = [x for x in temp if x]
                if temp:
                    listed[temp[0]] = set(temp[1:])
        # two items are neighbours only if each lists the other
        self._neighbourList = {item: [n for n in neighbours if item in listed.get(n, ())]
                               for item, neighbours in listed.items()}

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
        mapSupport = {k: v for k, v in mapSupport.items() if v >= self._threshold.lower}
        plist = [k for k, v in sorted(mapSupport.items(), key=lambda x: x[1], reverse=True)]
        self.rank = dict([(index, item) for (item, index) in enumerate(plist)])
        return mapSupport, plist

    def _buildTree(self, data, info):
        """
        It takes the self.Database and support of each item and construct the main tree with setting root node as null

        :param data : it represents the one self.Database in database
        :type data : list
        :param info : it represents the support of each item
        :type info : dictionary
        """

        rootNode = _Tree(self._threshold.lower, self._candidates, self._neighbourList)
        rootNode.info = info.copy()
        for i in range(len(data)):
            rootNode.addTransaction(data[i])
        return rootNode

    def _updateTransactions(self, dict1):
        """
        Remove the items which are not frequent from self.Database and updates the self.Database with rank of items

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
                basket.sort(key=lambda val: self.rank[val.item])
                list2 = basket
                list1.append(list2)
        return list1

    @staticmethod
    def _check(i, x):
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

    def _convert(self, value):
        """
        To convert the type of user specified minSup value

        :param value: user specified minSup value
        :return: converted type minSup value
        """
        return _uncertain._convertMinSup(value, len(self._Database))

    def _removeFalsePositives(self):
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
            # the items of a pattern must be pairwise neighbours
            if len(x) > 1 and any(b not in self._neighbourList.get(a, ()) for a, b in _ab._c(x, 2)):
                continue
            y, reached = self._threshold.reaches(y, x)
            if reached:
                sample = "\t".join(x)
                self._finalPatterns[sample] = y

    @deprecated(
        "'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of geo-referenced frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of geo-referenced frequent patterns from the input database.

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
        self._creatingNeighbours()
        self._minSup = self._convert(self._userMinSup)
        self._threshold = _uncertain._ExactMinSup(self._userMinSup, self._minSup, self._Database)
        self._finalPatterns = {}
        mapSupport, plist = self._frequentOneItem()
        # the frequent items are patterns even if no transaction holds two of them, so that the tree omits them
        self._candidates = {(item,): support for item, support in mapSupport.items()}
        self.Database1 = self._updateTransactions(mapSupport)
        info = {k: v for k, v in mapSupport.items()}
        Tree1 = self._buildTree(self.Database1, info)
        Tree1.generatePatterns([])
        self._removeFalsePositives()
        print("Geo-Referenced Frequent patterns were generated from uncertain databases successfully using GFP algorithm")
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
        """Return the geo-referenced frequent patterns as a data frame, one row per pattern.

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

    def save(self, outFile, fileFormat="csv"):
        """Write the geo-referenced frequent patterns to a file.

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
            s1 = x + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the geo-referenced frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the support of the pattern (float).
        """
        return self._finalPatterns
    
    def printResults(self):
        """Print the number of geo-referenced frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Patterns:", len(self.getPatterns()))
        memUSS = self.getMemoryUSS()
        print("Total Memory in USS:", memUSS)
        memRSS = self.getMemoryRSS()
        print("Total Memory in RSS", memRSS)
        run = self.getRuntime()
        print("Total ExecutionTime in seconds:", run)


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = GFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = GFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        _Patterns = _ap.getPatterns()
        print("Total number of Patterns:", len(_Patterns))
        _ap.save(_ab._sys.argv[2])
        _memUSS = _ap.getMemoryUSS()
        print("Total Memory in USS:", _memUSS)
        _memRSS = _ap.getMemoryRSS()
        print("Total Memory in RSS", _memRSS)
        _run = _ap.getRuntime()
        print("Total ExecutionTime in seconds:", _run)
    else:
        print("Usage: python GFPGrowth.py inputFile outputFile neighbourFile minSup [sep]")
        _ab._sys.exit(1)
