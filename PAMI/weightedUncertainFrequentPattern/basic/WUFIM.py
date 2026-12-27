"""WUFIM: weighted frequent pattern mining in uncertain transactional databases.

The algorithm is implemented by the class :class:`WUFIM`.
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
     along with this program.  If not, see `<https://www.gnu.org/licenses/>`_.    
"""

from PAMI.weightedUncertainFrequentPattern.basic import abstract as _ab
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

    def __init__(self, item, children: list) -> None:
        self.item = item
        self.probability = 1
        self.children = children
        self.parent = None

    def addChild(self, node) -> None:
        """
        This method is used to add a child node to the current node in the frequent pattern tree.

        :param node:The node to be added as a child
        :type node:_Node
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
            takes the prefixPath of a node and support at child of the path and extract the frequent items from prefixPaths and generates prefixPaths with items which are frequent
        remove(Node)
            removes the node from tree once after generating all the patterns respective to the node
        generatePatterns(Node)
            starts from the root node of the tree and mines the frequent patterns

    """

    def __init__(self, miner=None) -> None:
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # the miner that builds the tree: its thresholds, weights and store of candidates
        self.miner = miner

    def addTransaction(self, transaction) -> None:
        """
        Adding transaction into tree

        :param transaction: it represents the one self.Database in database
        :type transaction: list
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

    def conditionalPatterns(self, alpha) -> tuple:
        """
        generates all the conditional patterns of respective node

        :param alpha : it represents the Node in tree
        :type alpha : _Node
        :return: tuple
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
        Removing the node from tree

        :param nodeValue : it represents the node in tree
        :type nodeValue : node
        :return: None
        """

        for i in self.summaries[nodeValue]:
            del i.parent.children[nodeValue]

    def conditionalTransactions(self, condPatterns, support) -> tuple:
        """
        It generates the conditional patterns with frequent items

        :param condPatterns : conditionalPatterns generated from conditionalPattern method for respective node
        :type condPatterns : list
        :param support : the support of conditional pattern in tree
        :type support : int
        :return: tuple
        """
        _expSup = self.miner._supThreshold.lower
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
        updatedDict = {k: v for k, v in count.items() if v >= _expSup}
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

        miner = self.miner
        for i in sorted(self.summaries, key=lambda x: (self.info.get(x))):
            pattern = prefix[:]
            pattern.append(i)
            # the weighted expected support is not anti-monotone, since the average weight can grow with the
            # pattern; it is bounded by the largest weight times the expected support, which is anti-monotone
            if self.info.get(i) >= miner._supThreshold.lower and \
                    self.info.get(i) * miner._maxWeight >= miner._weightedThreshold.lower:
                miner._candidates[tuple(pattern)] = self.info.get(i)
                patterns, support, info = self.conditionalPatterns(i)
                conditionalTree = _Tree(miner)
                conditionalTree.info = info.copy()
                for pat in range(len(patterns)):
                    conditionalTree.addConditionalPattern(patterns[pat], support[pat])
                if len(patterns) > 0:
                    conditionalTree.generatePatterns(pattern)
            self.removeNode(i)

from PAMI._candidatePatterns import CandidatePatternsMixin


class WUFIM(CandidatePatternsMixin, _ab._weightedFrequentPatterns):
    r"""Weighted frequent pattern mining in uncertain transactional databases with the WUFIM algorithm.

    WUFIM [1]_ discovers the weighted frequent patterns of an uncertain transactional database, in which every
    item has a weight that expresses its importance in addition to its existential probabilities. A pattern
    must reach both a minimum expected support and a minimum weighted expected support. The patterns are
    grown from a prefix-capped tree, as in PUF-growth, and the candidates are verified by an exact count.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input uncertain transactional database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction, ``item<sep>item...:probability<sep>probability...``: the items, a colon, and the existential
        probabilities of the items in the same order, e.g. ``a\tb:0.9\t0.8``. The format of a file (csv, tsv, txt,
        parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension is read as text.
        A data frame needs a column ``Transactions`` with the items of each transaction and a column
        ``uncertain`` with their probabilities (a list per row, or a str of values separated by ``sep``).
    wFile : str, os.PathLike or pandas.DataFrame
        Weights of the items: the name or URL of a file in which every line is ``item<sep>weight``, or a data frame
        with the columns ``items`` and ``weights``. An item without a weight is not considered.
    expSup : int, float or str
        Minimum expected support (expSup). An int is an expected support, and a float is a proportion of the number
        of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    expWSup : int, float or str
        Minimum weighted expected support (expWSup), converted as expSup.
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
    rank : dict of str to int
        Rank of every item that passes the first scan, in descending order of expected support (0 is the
        largest), set by :meth:`mine`.
    Database1 : list of list
        The transactions reduced to the ranked items and sorted by rank, from which the tree is built, set by
        :meth:`mine`.
    memoryRSS : float
        Resident set size of the process after the last call of :meth:`mine`, in bytes (see :meth:`getMemoryRSS`).
    oFile : str or os.PathLike
        Name of the file written by the last call of :meth:`save` in a text format.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("WUFIM", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not
         occur.
       - ``wFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``expSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``expWSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    PUFGrowth : Uncertain frequent patterns without weights.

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

    The weight of a pattern is the average weight of its items, :math:`w(X) = \frac{1}{|X|}\sum_{i \in X} w(i)`,
    and its weighted expected support is :math:`wExpSup(X) = w(X) \cdot expSup(X)`. :math:`X` is a weighted frequent
    pattern if :math:`expSup(X) \geq expSup` and :math:`wExpSup(X) \geq expWSup`.

    Since the average weight can grow when an item is added, the weighted expected support is not anti-monotone. It
    is bounded by :math:`w_{max} \cdot expSup(X)`, where :math:`w_{max}` is the largest weight of the items whose expected
    support reaches expSup, and this bound is anti-monotone.

    A prefix-capped tree, as in PUF-growth, is a prefix tree in which a transaction :math:`t_k`, with its items in a
    fixed order :math:`i_1, i_2, \ldots`, adds to the node of :math:`i_j` the capped probability
    :math:`p(i_j, t_k) \cdot \max_{l < j} p(i_l, t_k)` (or :math:`p(i_1, t_k)` for :math:`j = 1`). Since
    :math:`P(X, t_k) \leq p(i_j, t_k) \cdot \max_{l < j} p(i_l, t_k)` for every pattern :math:`X` of two or more items
    whose last item is :math:`i_j`, the capped values summed over the prefix paths overestimate the expected support,
    so that they can prune but not confirm a pattern.

    The keys of :meth:`getPatterns` are the items of a pattern, joined by a tab, suffix first; in
    :meth:`getPatternsAsDataFrame` the items are separated by a space.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    WUFIM generates candidates by pattern growth over a prefix-capped tree, pruning with an anti-monotone upper
    bound of both thresholds, and confirms them with an exact count. The algorithm has the following steps.

    1. *Expected supports of the items.* One scan sums the probabilities of every item that has a weight. The
       items whose expected support is below expSup are removed; :math:`w_{max}` is the largest weight of the
       remaining items, and the items with :math:`w_{max} \cdot expSup(i) < expWSup` are also removed, since the
       bound covers every pattern that contains them. The remaining items are ranked in descending order of
       expected support and are candidates.
    2. *Construction of the tree.* Every transaction with at least two remaining items, sorted by rank, is
       inserted into the prefix-capped tree.
    3. *Pattern growth.* The items of a tree are processed in ascending order of their (estimated) expected
       support. A pattern :math:`\{x\} \cup S` is extended only if its estimate reaches expSup and the estimate
       times :math:`w_{max}` reaches expWSup; it is then recorded as a candidate, and the prefix paths of the
       nodes of :math:`x`, with the capped values, form the conditional database. The items whose summed capped
       value is below expSup are removed, which is safe because the capped value overestimates the expected
       support, and the rest form the conditional tree, which is mined recursively. The node of :math:`x` is
       then removed.
    4. *Verification.* A final scan computes the exact expected support of every candidate of two or more items,
       and a candidate is output if its expected support reaches expSup and its weighted expected support reaches
       expWSup. The number of the candidates is returned by :meth:`getNumberOfCandidates`, and, when the miner is
       constructed with ``keepCandidates=True``, the candidates themselves, including those that failed, by
       :meth:`getCandidatePatterns`.

    *Running example* (the files of the Examples, expSup = 2, expWSup = 0.25 of 6 transactions, that is, 1.5). The
    expected supports are a 4.3, b 4.1 and c 3.0, and :math:`w_{max} = 0.8`, so that every item passes. In the
    conditional database of c, the capped values give a the estimate 1.89 and b the estimate 1.98, both below expSup, so
    that c is not extended. In the conditional database of b, a has the estimate 2.77 (from the capped values 0.72,
    0.72, 0.63 and 0.70), and :math:`2.77 \cdot 0.8 \geq 1.5`, so that (b, a) becomes a candidate. The exact count
    confirms (b, a) with expected support 2.77 and weighted expected support :math:`0.65 \cdot 2.77 = 1.80`, so that
    four patterns are found and :meth:`getNumberOfCandidates` returns 4.

    References
    ----------
    .. [1] J. C.-W. Lin, W. Gan, P. Fournier-Viger and T.-P. Hong, "Efficient mining of weighted frequent itemsets in uncertain databases," in
       *Proc. MLDM*, LNCS 9729, 2016, pp. 236-250. https://doi.org/10.1007/978-3-319-41920-6_18

    Examples
    --------
    >>> _ = open("uncertainDB.txt", "w").write(
    ...     "a\tb\tc:0.9\t0.8\t0.6\na\tb:0.8\t0.9\na\tb\tc:0.7\t0.9\t0.8\n"
    ...     "a\tc:0.9\t0.7\nb\tc:0.8\t0.9\na\tb:1.0\t0.7\n")
    >>> _ = open("weights.txt", "w").write("a\t0.5\nb\t0.8\nc\t0.6\n")
    >>> from PAMI.weightedUncertainFrequentPattern.basic.WUFIM import WUFIM
    >>> miner = WUFIM("uncertainDB.txt", "weights.txt", expSup=2, expWSup=0.25)
    >>> miner.mine()
    Weighted Frequent patterns were generated  successfully using WUFIM algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), round(support, 2))
    'a' 4.3
    'b' 4.1
    'b\ta' 2.77
    'c' 3.0

    expWSup = 0.25 of the six transactions is 1.5. The weighted expected support of ``ab`` is
    :math:`0.65 \cdot 2.77 = 1.80`, and that of ``c`` is :math:`0.6 \cdot 3.0 = 1.80`.

    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the program reads ``inputFile`` and ``weightFile``, mines them and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.weightedUncertainFrequentPattern.basic.WUFIM inputFile outputFile weightFile expSup expWSup [sep]
    """
    _startTime = float()
    _endTime = float()
    _minSup = str()
    _iFile = " "
    _wFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _expSup = float()
    _expWSup = float()
    #Database1 = None

    def __init__(self, iFile, wFile, expSup, expWSup, sep='\t') -> None:
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        super().__init__(iFile, wFile, expSup, expWSup, sep)

    def _creatingItemSets(self) -> None:
        """
        Scans the uncertain transactional dataset

        :return: None
        """
        self._Database = [[_Item(item, probability) for item, probability in transaction]
                          for transaction in _uncertain._readUncertainDatabase(self._iFile, self._sep,
                                                                               algorithm=type(self).__name__)]

    def _scanningWeights(self) -> None:
        """
        Scans the uncertain transactional dataset

        :return: None
        """
        self._weights = {}
        if isinstance(self._wFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._wFile, 'WUFIM', 'weight', columns=('items', 'weights'), argument='wFile')
            weights, data = [], []
            if self._wFile.empty:
                print("its empty..")
            i = self._wFile.columns.values.tolist()
            if 'items' in i:
                data = self._wFile['items'].tolist()
            if 'weights' in i:
                weights = self._wFile['weights'].tolist()
            for k in range(len(data)):
                self._weights[str(data[k])] = float(weights[k])

            # print(self.Database)
        if isinstance(self._wFile, str):
            if _ab._validators.url(self._wFile):
                data = _dbIO.openUrl(self._wFile, self._sep)
                for line in data:
                    line = line.decode("utf-8")
                    temp = [i.strip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        self._weights[temp[0]] = float(temp[1])
            else:
                try:
                    with _dbIO.openDatabase(self._wFile, self._sep) as f:
                        for line in f:
                            temp = [i.strip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                self._weights[temp[0]] = float(temp[1])
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _frequentOneItem(self) -> tuple:
        """
        Takes the self.Database and calculates the support of each item in the dataset and assign the ranks to the items by decreasing support and returns the frequent items list

        :param self.Database : it represents the one self.Database in database
        :type self.Database : list
        :return: tuple
        """

        mapSupport = {}
        for i in self._Database:
            for j in i:
                if j.item in mapSupport:
                    mapSupport[j.item] += j.probability
                else:
                    mapSupport[j.item] = j.probability
        mapSupport = {k: v for k, v in mapSupport.items() if v >= self._supThreshold.lower}
        # an item whose expected support times the largest weight fails expWSup belongs to no pattern
        self._maxWeight = max((self._weights[k] for k in mapSupport), default=0)
        mapSupport = {k: v for k, v in mapSupport.items() if v * self._maxWeight >= self._weightedThreshold.lower}
        plist = [k for k, v in sorted(mapSupport.items(), key=lambda x: x[1], reverse=True)]
        self.rank = dict([(index, item) for (item, index) in enumerate(plist)])
        return mapSupport, plist

    def _buildTree(self, data, info) -> _Tree:
        """
        It takes the self.Database and support of each item and construct the main tree with setting root node as null

        :param data : it represents the one self.Database in database
        :type data : list
        :param info : it represents the support of each item
        :type info : dictionary
        :return: tree
        """

        rootNode = _Tree(self)
        rootNode.info = info.copy()
        for i in range(len(data)):
            rootNode.addTransaction(data[i])
        return rootNode

    def _updateTransactions(self, dict1) -> list:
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
                basket.sort(key=lambda val: self.rank[val.item])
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
        return _uncertain._convertMinSup(value, len(self._Database))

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
            weight = 0
            for i in x:
                weight += self._weights[i]
            weight = weight / len(x)
            y, reached = self._supThreshold.reaches(y, x)
            if not reached:
                continue
            exactWeight = sum(_uncertain._fs.decimal(self._weights[i]) for i in x) / len(x)
            _, reached = self._weightedThreshold.reaches(weight * y, x, exactWeight)
            if reached:
                sample = "\t".join(x)
                self._finalPatterns[sample] = y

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
        self._startTime = _ab._time.time()
        self._Database, self._weights = [], {}
        self._creatingItemSets()
        self._scanningWeights()
        # an item without a weight is not considered
        self._Database = [[j for j in transaction if j.item in self._weights] for transaction in self._Database]
        self._expSup = self._convert(self._userExpSup)
        self._expWSup = self._convert(self._userExpWSup)
        self._supThreshold = _uncertain._ExactMinSup(self._userExpSup, self._expSup, self._Database)
        self._weightedThreshold = _uncertain._ExactMinSup(self._userExpWSup, self._expWSup, self._Database)
        self._finalPatterns = {}
        self._candidates = {}
        mapSupport, plist = self._frequentOneItem()
        # the frequent items are candidates even if no transaction holds two of them, so that the tree omits them
        self._candidates = {(item,): support for item, support in mapSupport.items()}
        self.Database1 = self._updateTransactions(mapSupport)
        info = {k: v for k, v in mapSupport.items()}
        Tree1 = self._buildTree(self.Database1, info)
        Tree1.generatePatterns([])
        self._removeFalsePositives()
        print("Weighted Frequent patterns were generated  successfully using WUFIM algorithm")
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self.memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self.memoryRSS = process.memory_info().rss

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
        return self.memoryRSS

    def getRuntime(self) -> float:
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self._endTime - self._startTime

    def getPatternsAsDataFrame(self) -> pd.DataFrame:
        """Return the weighted frequent patterns as a data frame, one row per pattern.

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
        self.oFile = outFile
        writer = open(self.oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s1 = x.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self) -> dict:
        """Return the weighted frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the support of the pattern (float).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of weighted frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Weighted Uncertain Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 6 or len(_ab._sys.argv) == 7:
        if len(_ab._sys.argv) == 7:
            _ap = WUFIM(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5], _ab._sys.argv[6])
        if len(_ab._sys.argv) == 6:
            _ap = WUFIM(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        _ap.mine()
        print("Total number of Weighted Uncertain Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python WUFIM.py inputFile outputFile weightFile expSup expWSup [sep]")
        _ab._sys.exit(1)
