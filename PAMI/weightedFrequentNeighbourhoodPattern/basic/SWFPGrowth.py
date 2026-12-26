"""SWFPGrowth: spatial weighted frequent pattern mining in weighted transactional databases.

The algorithm is implemented by the class :class:`SWFPGrowth`.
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

from PAMI.weightedFrequentNeighbourhoodPattern.basic import abstract as _fp
import pandas as pd
from deprecated import deprecated
from typing import List, Dict, Tuple, Union, Iterable
from PAMI import _databaseIO as _dbIO

_fp._sys.setrecursionlimit(20000)


def _number(value: str) -> Union[int, float]:
    """Read a weight: an int if the text is an integer, and a float otherwise."""
    try:
        return int(value)
    except ValueError:
        return float(value)


class _WeightedItem:
    """
    A class used to represent the weight of the item

    :Attributes:

        item: str
            storing item of the frequent pattern

        weight: float
            stores the weight of the item

    """
    def __init__(self, item: str, weight: float) -> None:
        self.item = item
        self.weight = weight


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

    def __init__(self, item: str, children: Dict[str, '_Node']) -> None:
        self.itemId = item
        self.counter = 1
        self.weight = 0
        self.parent = None
        self.children = children

    def addChild(self, node: '_Node') -> None:
        """
        Retrieving the child from the tree

        :param node: Children node.
        :type node: Node
        :return: Updates the children nodes and parent nodes
        :return: None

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
            sort the patterns by removing the items with lower minWS
        generatePatterns(prefix)
            generating the patterns from fp-tree
    """

    def __init__(self, minWS: Union[int, float] = 0, rank: Dict[str, int] = None,
                 neighbourList: Dict[str, set] = None) -> None:
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # the state of one mining run, shared by the conditional trees of the run
        self.minWS = minWS
        self.rank = rank if rank is not None else {}
        self.neighbourList = neighbourList if neighbourList is not None else {}

    def addTransaction(self, transaction: List[_WeightedItem], count: int) -> None:
        """
        Adding transaction into tree

        :param transaction: it represents the one transaction in database
        :type transaction: list
        :param count: frequency of item
        :type count: int
        :return: None
        """

        # This method takes transaction as input and returns the tree
        _rank = self.rank
        currentNode = self.root
        for i in range(len(transaction)):
            wei = 0
            l1 = i
            while l1 >= 0:
                wei += transaction[l1].weight
                l1 -= 1
            if transaction[i].item not in currentNode.children:
                newNode = _Node(transaction[i].item, {})
                newNode.freq = count
                newNode.weight = wei
                currentNode.addChild(newNode)
                if _rank[transaction[i].item] in self.summaries:
                    self.summaries[_rank[transaction[i].item]].append(newNode)
                else:
                    self.summaries[_rank[transaction[i].item]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i].item]
                currentNode.freq += count
                currentNode.weight += wei

    def addConditionalPattern(self, transaction: List[_WeightedItem], count: int) -> None:
        """Insert a path of a conditional pattern base into the tree.

        Parameters
        ----------
        transaction : list of _Node
            The nodes of the path, in the order of the tree.
        count : int
            Weight of the branch from which the path was taken; every node of the path receives it.
        """
        # This method takes transaction as input and returns the tree
        _rank = self.rank
        currentNode = self.root
        for i in range(len(transaction)):
            # count is the weight of the branch this pattern was taken from. It is an upper bound on the
            # weighted sum of every itemset found in the branch, and every node of the pattern receives it.
            wei = count
            if transaction[i].itemId not in currentNode.children:
                newNode = _Node(transaction[i].itemId, {})
                newNode.freq = count
                newNode.weight = wei
                currentNode.addChild(newNode)
                if _rank[transaction[i].itemId] in self.summaries:
                    self.summaries[_rank[transaction[i].itemId]].append(newNode)
                else:
                    self.summaries[_rank[transaction[i].itemId]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i].itemId]
                currentNode.freq += count
                currentNode.weight += wei

    def printTree(self, root: _Node) -> None:
        """
        To print the details of tree

        :param root: root node of the tree
        :return: details of tree
        """
        if len(root.children) == 0:
            return
        else:
            for x, y in root.children.items():
                #print(y.itemId, y.parent.itemId, y.freq, y.weight)
                self.printTree(y)


    def getFinalConditionalPatterns(self, alpha: int) -> Tuple[List[List[_Node]], List[float], Dict[int, float]]:
        """
        Generates the conditional patterns for a node

        :param alpha: node to generate conditional patterns
        :return: returns conditional patterns, frequency of each item in conditional patterns
        """
        finalPatterns = []
        finalFreq = []
        _neighbourList = self.neighbourList
        for node in self.summaries[alpha]:
            set1 = node.weight
            set2 = []
            # every item above the node is compared with the neighbours of the item of this node
            neighbours = _neighbourList.get(node.itemId, ())
            i = node
            while i.parent.itemId is not None:
                if i.parent.itemId in neighbours:
                    set2.append(i.parent)
                i = i.parent
            if len(set2) > 0:
                set2.reverse()
                finalPatterns.append(set2)
                finalFreq.append(set1)
        finalPatterns, finalFreq, info = self.getConditionalTransactions(finalPatterns, finalFreq)
        return finalPatterns, finalFreq, info

    def getConditionalTransactions(self, ConditionalPatterns: List[List[_Node]], conditionalFreq: List[float]) -> Tuple[List[List[_Node]], List[float], Dict[int, float]]:
        """
        To calculate the frequency of items in conditional patterns and sorting the patterns

        :param ConditionalPatterns: paths of a node
        :param conditionalFreq: frequency of each item in the path
        :return: conditional patterns and frequency of each item in transactions
        """
        _rank, _minWS = self.rank, self.minWS
        pat = []
        freq = []
        data1 = {}
        for i in range(len(ConditionalPatterns)):
            for j in ConditionalPatterns[i]:
                if j.itemId in data1:
                    data1[j.itemId] += conditionalFreq[i]
                else:
                    data1[j.itemId] = conditionalFreq[i]
        up_dict = {k: v for k, v in data1.items() if v >= _minWS}
        count = 0
        for p in ConditionalPatterns:
            p1 = [v for v in p if v.itemId in up_dict]
            # the patterns hold the nodes of the tree, so the weight is looked up by the item of the node;
            # the rank of the item breaks the ties, which keeps one order of the items in every pattern
            trans = sorted(p1, key=lambda x: (up_dict.get(x.itemId), -_rank[x.itemId]), reverse=True)
            if len(trans) > 0:
                pat.append(trans)
                freq.append(conditionalFreq[count])
            count += 1
        up_dict = {_rank[k]: v for k, v in up_dict.items()}
        return pat, freq, up_dict

    def generatePatterns(self, prefix: List[int]) -> Iterable[Tuple[List[int], float]]:
        """
        To generate the frequent patterns

        :param prefix: an empty list
        :return: Frequent patterns that are extracted from fp-tree

        """
        for i in sorted(self.summaries, key=lambda x: (self.info.get(x))):
            pattern = prefix[:]
            pattern.append(i)
            yield pattern, self.info[i]
            patterns, freq, info = self.getFinalConditionalPatterns(i)
            conditionalTree = _Tree(self.minWS, self.rank, self.neighbourList)
            conditionalTree.info = info.copy()
            for pat in range(len(patterns)):
                conditionalTree.addConditionalPattern(patterns[pat], freq[pat])
            if len(patterns) > 0:
                for q in conditionalTree.generatePatterns(pattern):
                    yield q

from PAMI._candidatePatterns import CandidatePatternsMixin


class SWFPGrowth(CandidatePatternsMixin, _fp._weightedFrequentSpatialPatterns):
    r"""Spatial weighted frequent pattern mining with the SWFP-growth algorithm.

    SWFP-growth [1]_ discovers the spatial weighted frequent patterns in a weighted transactional database whose
    items are spatial objects: the sets of pairwise neighbouring items whose weighted sum, the total weight of the
    items of the pattern over the transactions that contain it, reaches minWS. Since the weighted sum is not
    anti-monotone (a superset can weigh more than its subsets), the algorithm prunes with an upper bound, the
    neighbourhood weighted sum of an item, and grows candidates from an FP-tree whose conditional pattern bases
    hold only neighbours; the weighted sum of every candidate is then counted in the database.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input weighted transactional database: the name or URL of a file in which every line holds the items of a
        transaction separated by ``sep``, a colon, and the weights of the items, in the same order and separated by
        ``sep``, e.g. ``Point(0 0)\tPoint(0 1):3\t2.5``; a weight is an int or, if it has a fractional part, a
        float. A data frame has a column ``Transactions`` and a column ``Weights`` whose rows are the lists of the
        items and of their weights; without ``Weights``, every row of ``Transactions`` is a line in the format of the
        file.
    nFile : str, os.PathLike or pandas.DataFrame
        Neighbourhood file: the name or URL of a file in which every line holds an item followed by its neighbours,
        separated by ``sep``, or a data frame with the columns ``items`` and ``Neighbours`` (a list of the
        neighbours of the item in every row).
    minWS : int, float or str
        Minimum weighted sum (minWS). An int is a weighted sum, and a float is multiplied by the number of
        transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("SWFPGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``item<sep>neighbour<sep>...``.
       - ``minWS``: a number greater than 0.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    FSPGrowth : Geo-referenced frequent patterns without weights.

    Notes
    -----
    Let :math:`I` be a set of items (spatial objects), let a weighted transactional database be a list of transactions
    in which every item :math:`i` of a transaction :math:`T` has a weight :math:`w(i, T)`, and let :math:`N(i)` be the
    neighbours of item :math:`i`. The weighted sum of a pattern :math:`X` is

    .. math::

       ws(X) = \sum_{T \supseteq X} \sum_{i \in X} w(i, T),

    and :math:`X` is a spatial weighted frequent pattern if :math:`ws(X) \geq minWS` and its items are pairwise
    neighbours. The neighbourhood weighted sum of an item, :math:`nws(i) = \sum_{T \ni i} \sum_{j \in T,\
    j \in N(i) \cup \{i\}} w(j, T)`, bounds the weighted sum of every pattern whose items are neighbours of :math:`i`.

    Two items are neighbours only if each lists the other in the neighbourhood file (the mutual rule), since the
    definition requires the items of a pattern to be neighbours of each other. A candidate is a pattern whose
    weighted sum the algorithm counts in the database and compares with minWS.

    The complete program was written by P.Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    SWFP-growth separates the generation of candidates from their test: an FP-tree whose nodes carry upper bounds of
    the weighted sum produces the pairwise-neighbouring candidates, and the exact weighted sum of every candidate is
    then counted in the database. The algorithm has the following steps.

    1. *Neighbourhood weighted sums.* After the neighbourhood file is read and made mutual, one scan of the database
       computes :math:`nws(i)` of every item. Since :math:`nws(i)` bounds the weighted sum of every pattern that
       contains :math:`i`, the items with :math:`nws(i) < minWS` are removed, and the remaining items are ranked in
       descending order of :math:`nws`.
    2. *Construction of the FP-tree.* Every transaction, reduced to the remaining items and sorted by rank, is
       inserted as a path from the root. A node of the item at position :math:`k` of the sorted transaction receives
       the weight of the prefix, :math:`w(i_1, T) + \ldots + w(i_k, T)`, so that the weight of a node is the sum of
       the prefix weights of the transactions whose paths pass through it. A header table lists the nodes of every
       item.
    3. *Generation of candidates.* The items of the tree of a suffix :math:`S` (initially empty) are processed in
       increasing order of their bound. For an item :math:`x`, the pattern :math:`\{x\} \cup S` is yielded as a
       candidate. Its conditional pattern base consists of the ancestors of the nodes of :math:`x` that are
       neighbours of :math:`x`, each path counted with the weight of its node; the bound of an item :math:`y` of the
       base is the sum of the weights of the paths that contain it, and the items whose bound is below minWS are
       removed before the paths, sorted by descending bound, are inserted into the conditional tree of
       :math:`\{x\} \cup S`, which is mined recursively. Every node of a conditional path receives the full weight
       of the path.
    4. *Test of the candidates.* For every candidate, the tid-maps of its items (the weight of the item in every
       transaction that contains it) are intersected, starting from the shortest, and the weighted sum of the
       candidate is accumulated over the transactions that contain all its items. The candidates whose weighted sum
       reaches minWS are the patterns returned by :meth:`getPatterns`.

    *Pruning.* Let :math:`x` be the last item of a candidate :math:`X` in the order of a path. In every transaction
    :math:`T \supseteq X`, the weights of the items of :math:`X` are part of the prefix weight of the node of
    :math:`x`, which implies that the sum of the path weights that contain :math:`X` is at least :math:`ws(X)`; this
    sum is the bound with which the item is tested in the conditional pattern base. Since a superset of :math:`X`
    occurs only on these paths, its bound is at most that of :math:`X`, so that removing an item whose bound is
    below minWS loses no pattern. Since a conditional tree of :math:`S` holds only the neighbours of every item of
    :math:`S`, every candidate is pairwise neighbouring.

    *Running example* (the database of the Examples, minWS = 8). The neighbourhood weighted sums are 24 for
    Point(1 0), 22 for Point(0 0), 21 for Point(0 1), 10 for Point(2 0) and 7 for Point(5 5), which is removed; the
    other items are ranked in this order. Point(2 0) is processed first, with the bound 10: its conditional pattern
    base holds only its neighbour Point(1 0), with the bound 11, which yields the candidate {Point(2 0),
    Point(1 0)}. Point(0 1) yields {Point(0 1), Point(0 0)} with the bound 18, {Point(0 1), Point(0 0), Point(1 0)}
    with 16 and {Point(0 1), Point(1 0)} with 19, and Point(0 0) yields {Point(0 0), Point(1 0)} with 14. The test
    of the nine candidates (the four items and five longer patterns, so that :meth:`getNumberOfCandidates` returns
    9) rejects Point(1 0), whose weighted sum is 6, Point(0 1) with 7 and {Point(2 0), Point(1 0)} with 4, which
    leaves the six patterns of the Examples.

    References
    ----------
    .. [1] R. U. Kiran, P. P. C. Reddy, K. Zettsu, M. Toyoda, M. Kitsuregawa and P. K. Reddy, "Discovering spatial
       weighted frequent itemsets in spatiotemporal databases," in *Proc. International Conference on Data Mining
       Workshops (ICDMW)*, 2019, pp. 987-996. https://doi.org/10.1109/ICDMW.2019.00143

    Examples
    --------
    The running example has seven weighted transactions over five locations. Two locations are neighbours when their
    Euclidean distance is at most 1.5, so that ``Point(0 0)``, ``Point(0 1)`` and ``Point(1 0)`` are pairwise
    neighbours, ``Point(2 0)`` is a neighbour of ``Point(1 0)`` only, and ``Point(5 5)`` has no neighbour.

    >>> A, B, C, F, D = "Point(0 0)", "Point(0 1)", "Point(1 0)", "Point(2 0)", "Point(5 5)"
    >>> transactions = [([A, B, C, F], [3, 2, 1, 1]), ([A, B, C], [2, 2, 1]), ([A, B, F], [1, 1, 4]),
    ...                 ([A, C, F, D], [2, 1, 1, 3]), ([B, C, D], [1, 2, 2]), ([A, F, D], [1, 2, 2]),
    ...                 ([A, B, C], [3, 1, 1])]
    >>> with open("geoWeightedDB.txt", "w") as f:
    ...     for items, weights in transactions:
    ...         _ = f.write("\t".join(items) + ":" + "\t".join(map(str, weights)) + "\n")
    >>> neighbours = {A: [B, C], B: [A, C], C: [A, B, F], F: [C], D: []}
    >>> with open("geoNeighbours.txt", "w") as f:
    ...     for item, near in neighbours.items():
    ...         _ = f.write("\t".join([item] + near) + "\n")
    >>> from PAMI.weightedFrequentNeighbourhoodPattern.basic.SWFPGrowth import SWFPGrowth
    >>> miner = SWFPGrowth("geoWeightedDB.txt", "geoNeighbours.txt", minWS=8)
    >>> miner.mine()
    Weighted Frequent patterns were generated successfully using SWFPGrowth algorithm
    >>> patterns = {tuple(sorted(p.strip("\t").split("\t"))): ws for p, ws in miner.getPatterns().items()}
    >>> for pattern, weightedSum in sorted(patterns.items()):
    ...     print(pattern, weightedSum)
    ('Point(0 0)',) 12
    ('Point(0 0)', 'Point(0 1)') 15
    ('Point(0 0)', 'Point(0 1)', 'Point(1 0)') 16
    ('Point(0 0)', 'Point(1 0)') 14
    ('Point(0 1)', 'Point(1 0)') 11
    ('Point(2 0)',) 8

    ``Point(0 1)`` alone weighs 7 and is not a pattern, whereas ``{Point(0 0), Point(0 1)}`` weighs 15; and
    ``{Point(0 0), Point(2 0)}``, which weighs 15, is not a pattern, since its items are not neighbours. The patterns
    can also be written to a file, or returned as a data frame with the columns ``Patterns`` and ``WeightedSum``:

    >>> miner.save("geoWeightedPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (6, 2)

    From a terminal, the program reads ``inputFile`` and ``neighbourFile``, mines them with ``minWS`` and writes the
    patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.weightedFrequentNeighbourhoodPattern.basic.SWFPGrowth inputFile outputFile neighbourFile minWS [sep]
    """

    __startTime = float()
    __endTime = float()
    _Weights = {}
    _minWS = str()
    __finalPatterns = {}
    _neighbourList = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    __memoryUSS = float()
    __memoryRSS = float()
    __Database = []
    __mapSupport = {}
    __lno = 0
    __tree = _Tree()
    __rank = {}
    __rankDup = {}

    def __init__(self, iFile: Union[str, _fp._pd.DataFrame], nFile: Union[str, _fp._pd.DataFrame], minWS: Union[int, float, str], sep='\t') -> None:
        super().__init__(iFile, nFile, minWS, sep)
        self._minWSInput = minWS  # the user's value, converted again at every call of mine()
        self.__finalPatterns = {}
        self.__rank = {}
        self.__rankDup = {}

    def __weightedTransaction(self, items: List[str], weights: List[str]) -> List[_WeightedItem]:
        """
        Pair the items of a transaction with their weights (an int or, for a fractional weight, a float)

        :param items: the items of the transaction
        :param weights: the weights of the items, in the same order
        :return: the weighted items of the transaction
        """
        items = [str(i).strip() for i in items]
        weights = [w if isinstance(w, (int, float)) else _number(str(w).strip()) for w in weights]
        if len(items) != len(weights):
            raise ValueError("A transaction has %d items but %d weights: %s" % (len(items), len(weights), items))
        return [_WeightedItem(items[i], weights[i]) for i in range(len(items)) if items[i]]

    def __parseLine(self, line: str) -> List[_WeightedItem]:
        """
        Parse a line ``items:weights``, in which the items and the weights are separated by the separator
        """
        line = line.strip().split(':')
        temp1 = [i.rstrip() for i in line[0].split(self._sep)]
        temp2 = [i.strip() for i in line[1].split(self._sep)]
        return self.__weightedTransaction(temp1, [w for w in temp2 if w])

    def __creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable

        :return: None
        """
        self._Database = []
        if isinstance(self._iFile, _fp._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'SWFPGrowth', 'weighted', columns=('Transactions',),
                               note=", and a column 'Weights' unless every cell of 'Transactions' is a line "
                                    "items:weights")
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                transactions = self._iFile['Transactions'].tolist()
                if 'Weights' in i:
                    # one transaction per row: a list of items (or a str joined by the separator) and its weights
                    for items, weights in zip(transactions, self._iFile['Weights'].tolist()):
                        if isinstance(items, str):
                            items = [x for x in items.split(self._sep) if x.strip()]
                        if isinstance(weights, str):
                            weights = [x for x in weights.split(self._sep) if x.strip()]
                        tr = self.__weightedTransaction(list(items), list(weights))
                        if tr:
                            self._Database.append(tr)
                else:
                    # one transaction per row, written as a line of the file: items:weights
                    for line in transactions:
                        if isinstance(line, str) and line.strip():
                            self._Database.append(self.__parseLine(line))
        if isinstance(self._iFile, str):
            if _fp._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line = line.decode("utf-8").strip()
                    if line:
                        self._Database.append(self.__parseLine(line))
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            if line.strip():
                                self._Database.append(self.__parseLine(line))
                except IOError:
                    raise

    def _scanNeighbours(self) -> None:
        """
        Scans the neighbors file and creates a dictionary of items and their corresponding neighbor lists. Two items
        are neighbours only if each lists the other, as the model requires that the items of a pattern are
        neighbours of each other.

        :return: None
        """
        self._readNeighbours()
        listed = {item: set(neighbours) for item, neighbours in self._neighbourList.items()}
        self._neighbourList = {item: [y for y in neighbours if item in listed.get(y, ())]
                               for item, neighbours in self._neighbourList.items()}

    def _readNeighbours(self) -> None:
        """
        Read the neighbourhood file into self._neighbourList (item -> list of the neighbours that it lists).

        :return: None
        """
        self._neighbourList = {}
        if isinstance(self._nFile, _fp._pd.DataFrame):
            _dbIO.checkColumns(self._nFile, 'SWFPGrowth', 'neighbourhood',
                               columns=(('items', 'item', 'Items', 'Item'), 'Neighbours'), argument='nFile')
            data, items = [], []
            if self._nFile.empty:
                print("its empty..")
            i = self._nFile.columns.values.tolist()
            itemColumn = next((c for c in ('items', 'item', 'Items', 'Item') if c in i), None)
            if itemColumn is not None:
                items = self._nFile[itemColumn].tolist()
            if 'Neighbours' in i:
                data = self._nFile['Neighbours'].tolist()
            for k in range(min(len(items), len(data))):
                near = data[k].split(self._sep) if isinstance(data[k], str) else data[k]
                self._neighbourList[str(items[k]).strip()] = [str(x).strip() for x in near if str(x).strip()]
            # print(self.Database)
        if isinstance(self._nFile, str):
            if _fp._validators.url(self._nFile):
                data = _dbIO.openUrl(self._nFile, self._sep)
                for line in data:
                    line = line.decode("utf-8")
                    temp = [i.strip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        self._neighbourList[temp[0]] = temp[1:]
            else:
                try:
                    with _dbIO.openDatabase(self._nFile, self._sep) as f:
                        for line in f:
                            temp = [i.strip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                self._neighbourList[temp[0]] = temp[1:]
                except IOError:
                    raise

    def __convert(self, value: Union[int, float, str]) -> Union[int, float]:
        """
        To convert the type of user specified minWS value

        :param value: user specified minWS value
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


    def __frequentOneItem(self) -> List[str]:
        """
        Generating One frequent items sets

        :return: None
        """

        self._mapSupport = {}
        for tr in self._Database:
            for i in tr:
                nn = [j for j in tr if j.item in self._neighbourList.get(i.item, ())]
                if i.item not in self._mapSupport:
                    self._mapSupport[i.item] = i.weight
                else:
                    self._mapSupport[i.item] += i.weight
                for k in nn:
                    self._mapSupport[i.item] += k.weight
        self._mapSupport = {k: v for k, v in self._mapSupport.items() if v >= self._minWS}
        genList = [k for k, v in sorted(self._mapSupport.items(), key=lambda x: x[1], reverse=True)]
        self.__rank = dict([(index, item) for (item, index) in enumerate(genList)])
        return genList

    def __updateTransactions(self, itemSet: List[str]) -> List[List[_WeightedItem]]:
        """
        Updates the items in transactions with rank of items according to their support

        :Example: oneLength = {'a':7, 'b': 5, 'c':'4', 'd':3}
                  rank = {'a':0, 'b':1, 'c':2, 'd':3}
        :param itemSet: list of one-frequent items
        :return: list
        """
        list1 = []
        for tr in self._Database:
            list2 = []
            for i in range(len(tr)):
                if tr[i].item in itemSet:
                    list2.append(tr[i])
            if len(list2) >= 1:
                basket = list2
                basket.sort(key=lambda val: self.__rank[val.item])
                list1.append(basket)
        return list1

    def __buildTree(self, transactions: List[List[_WeightedItem]], info: Dict[int, float]) -> _Tree:
        """
        Builds the tree with updated transactions

        :param transactions: updated transactions
        :param info: support details of each item in transactions.
        :return: transactions compressed in fp-tree.
        """
        rootNode = _Tree(self._minWS, self.__rank, self._neighbourList)
        rootNode.info = info.copy()
        for i in range(len(transactions)):
            rootNode.addTransaction(transactions[i], 1)
        return rootNode

    def __savePeriodic(self, itemSet: List[str]) -> str:
        """
        The duplication items and their ranks

        :param itemSet: frequent itemSet that generated
        :return: patterns with original item names.

        """
        return "\t".join(self.__rankDup[i] for i in itemSet)

    @deprecated(
         "'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of spatial weighted frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of spatial weighted frequent patterns from the input database.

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
        if self._minWSInput is None:
            raise Exception("Please enter the Minimum Support")
        self.__finalPatterns = {}
        self.__creatingItemSets()
        self._scanNeighbours()
        self._minWS = self.__convert(self._minWSInput)
        itemSet = self.__frequentOneItem()
        updatedTransactions = self.__updateTransactions(itemSet)
        info = {self.__rank[k]: v for k, v in self._mapSupport.items()}
        self.__rankDup = {}
        for x, y in self.__rank.items():
            self.__rankDup[y] = x
        self._neighbourList = {item: set(neighbours) for item, neighbours in self._neighbourList.items()}
        __Tree = self.__buildTree(updatedTransactions, info)
        patterns = __Tree.generatePatterns([])
        self.__finalPatterns = {}
        # The tree yields candidate itemsets with an upper bound on their weighted sum. The weighted sum
        # of a candidate is the sum of the weights of its items over the transactions that hold all of
        # them; it is counted here, and the candidates that reach minWS are the patterns.
        itemWeights = {}
        for tid, tr in enumerate(self._Database):
            for weightedItem in tr:
                itemWeights.setdefault(weightedItem.item, {})[tid] = weightedItem.weight
        for k in patterns:
            items = [self.__rankDup[rank] for rank in k[0]]
            self._recordCandidate(tuple(items))
            weights = sorted((itemWeights[item] for item in items), key=len)
            weightedSum = 0
            for tid, weight in weights[0].items():
                for other in weights[1:]:
                    if tid not in other:
                        break
                    weight += other[tid]
                else:
                    weightedSum += weight
            if weightedSum >= self._minWS:
                s = self.__savePeriodic(k[0])
                self.__finalPatterns[str(s)] = weightedSum
        print("Weighted Frequent patterns were generated successfully using SWFPGrowth algorithm")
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

    def getPatternsAsDataFrame(self) -> _fp._pd.DataFrame:
        """Return the spatial weighted frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``WeightedSum``:

            * ``WeightedSum`` (int or float) -- weighted sum of the pattern
        """

        dataframe = {}
        data = []
        for a, b in self.__finalPatterns.items():
            data.append([a.strip().replace('\t', ' '), b])
        dataframe = _fp._pd.DataFrame(data, columns=['Patterns', 'WeightedSum'])
        return dataframe

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the spatial weighted frequent patterns to a file.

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

    def getPatterns(self) -> Dict[str, float]:
        """Return the spatial weighted frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the weighted sum of the pattern (int, or float for fractional weights).
        """
        return self.__finalPatterns

    def printResults(self) -> None:
        """Print the number of spatial weighted frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Weighted Spatial Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_fp._sys.argv) == 5 or len(_fp._sys.argv) == 6:
        if len(_fp._sys.argv) == 6:
            _ap = SWFPGrowth(_fp._sys.argv[1], _fp._sys.argv[3], _fp._sys.argv[4], _fp._sys.argv[5])
        if len(_fp._sys.argv) == 5:
            _ap = SWFPGrowth(_fp._sys.argv[1], _fp._sys.argv[3], _fp._sys.argv[4])
        _ap.mine()
        print("Total number of Weighted Spatial Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_fp._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS",  _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: SWFPGrowth.py <inputFile> <outputFile> <neighbourFile> <minWS> [<separator>]")
        _fp._sys.exit(1)
