"""UPFPGrowthPlus: periodic-frequent pattern mining in uncertain temporal databases.

The algorithm is implemented by the class :class:`UPFPGrowthPlus`.
"""

__copyright__ = """
 Copyright (C)  2021 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU Affero General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU Affero General Public License for more details.

     You should have received a copy of the GNU Affero General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""


from PAMI.uncertainPeriodicFrequentPattern.basic import abstract as _ab
import pandas as pd

from PAMI.uncertainPeriodicFrequentPattern.basic import abstract as _ab
from PAMI import _databaseIO as _dbIO
from PAMI.uncertainFrequentPattern.basic import abstract as _uncertain



class _Item:
    """
    A class used to represent the item with probability in transaction of dataset

    :Attributes:

        item : int or string
          Represents the name of the item

        probability : float
          Represent the existential probability(likelihood presence) of an item
    """

    def __init__(self, item, probability):
        self.item = item
        self.probability = probability


def printTree(root):
    """
    To print the tree with nodes with item name, probability, timestamps, and second probability respectively.

    :param root: Node
    :return: print all Tree with nodes with items, probability, parent item, timestamps, second probability respectively.
    """
    for x, y in root.children.items():
        print(x, y.item, y.probability, y.parent.item, y.tids, y.secondProbability)
        printTree(y)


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
        self.secondProbability = 1
        self.p = 1
        self.children = children
        self.parent = None
        self.TimeStamps = []

    def addChild(self, node):
        """
        To add children details to parent node

        :param node: children node
        :return: update parent node children
        """
        self.children[node.item] = node
        node.parent = self


class _Tree(object):
    """
    A class used to represent the frequentPatternGrowth tree structure

    Attributes:

        root: Node
            Represents the root node of the tree

        summaries: dictionary
            storing the nodes with same item name

        info: dictionary
            stores the support of items


    :Methods:

        addTransaction(transaction)
            creating transaction as a branch in Tree
        addConditionalTransaction(prefixPaths, supportOfItems)
            construct the conditional tree for prefix paths
        getConditionalPatterns(Node)
            generates the conditional patterns from tree for specific node
        conditionalTransactions(prefixPaths,Support)
            takes the prefixPath of a node and support at child of the path and extract the frequent items from prefixPaths and generates prefixPaths with items which are frequent
        remove(Node)
            removes the node from tree once after generating all the patterns respective to the node
        generatePatterns(Node)
            starts from the root node of the tree and mines the frequent patterns

    """

    def __init__(self, minSup=0, maxPer=0, lno=0):
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        # the thresholds and the largest timestamp of the miner that builds the tree
        self.minSup = minSup
        self.maxPer = maxPer
        self.lno = lno
        # position of every item in the order of the paths of the tree
        self.rank = {}


    def addTransaction(self, transaction, tid):
        """
        Adding transaction into tree

        :param transaction : it represents the one transaction in database
        :type transaction : list
        :param tid : the timestamp of transaction
        :type tid : list
        """
        currentNode = self.root
        for i in range(len(transaction)):
            if transaction[i].item not in currentNode.children:
                newNode = _Node(transaction[i].item, {})
                newNode.secondProbability = transaction[i].probability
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
                currentNode.secondProbability = max(transaction[i].probability, currentNode.secondProbability)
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
        currentNode.TimeStamps = currentNode.TimeStamps + tid

    def addConditionalPatterns(self, path, timeStamps, cap):
        """
        Inserts one path of a conditional pattern base into the conditional tree

        :param path : the items of the path with their largest probabilities, in the order of the tree
        :type path : list of (item, probability)
        :param timeStamps : timestamps of the transactions of the path
        :type timeStamps : list
        :param cap : the bound of the path (see conditionalPatterns)
        :type cap : float
        """
        currentNode = self.root
        for item, probability in path:
            if item not in currentNode.children:
                newNode = _Node(item, {})
                newNode.probability = cap
                newNode.secondProbability = probability
                currentNode.addChild(newNode)
                self.summaries.setdefault(item, []).append(newNode)
                currentNode = newNode
            else:
                currentNode = currentNode.children[item]
                currentNode.probability += cap
                currentNode.secondProbability = max(probability, currentNode.secondProbability)
        currentNode.TimeStamps = currentNode.TimeStamps + timeStamps

    def conditionalPatterns(self, alpha, length):
        """
        Generates the conditional pattern base of an item

        The cutoff expected support (CES) of a k-pattern multiplies the prefixed item cap of its last item by the
        probabilities of k - 2 of its other items. The cap stands for the last item and one further item of the
        pattern, for which the second item of the suffix is taken; hence the probability of alpha enters the bound
        only if alpha is the third or a later item of the suffix.

        :param alpha : the item
        :type alpha : str
        :param length : the number of items of the pattern that ends with alpha, i.e., of the new suffix
        :type length : int
        """
        paths, timeStamps, caps = [], [], []
        for node in self.summaries[alpha]:
            cap = node.probability * node.secondProbability if length >= 3 else node.probability
            path, parent = [], node.parent
            while parent.item is not None:
                path.append((parent.item, parent.secondProbability))
                parent = parent.parent
            if path:
                path.reverse()
                paths.append(path)
                timeStamps.append(node.TimeStamps)
                caps.append(cap)
        return self.conditionalTransactions(paths, timeStamps, caps, length)

    def removeNode(self, nodeValue):
        """
        Removing the node from tree

        :param nodeValue : it represents the node in tree
        :type nodeValue : node
        """
        for i in self.summaries[nodeValue]:
            i.parent.TimeStamps = i.parent.TimeStamps + i.TimeStamps
            del i.parent.children[nodeValue]

    def getPeriodAndSupport(self, support, TimeStamps):
        """
        To calculate the periodicity of given timestamps

        :param support: support of pattern
        :param TimeStamps: timmeStamps of a pattern
        :return: support and period
        """
        _maxPer, _lno = self.maxPer, self.lno
        TimeStamps.sort()
        cur = 0
        per = 0
        sup = support
        for j in range(len(TimeStamps)):
            per = max(per, TimeStamps[j] - cur)
            if per > _maxPer:
                return [sup, per]
            cur = TimeStamps[j]
        per = max(per, _lno - cur)
        return [sup, per]

    def conditionalTransactions(self, paths, timeStamps, caps, length):
        """
        Keeps the items of a conditional pattern base whose extension of the suffix can be periodic-frequent

        :param paths : the paths of the base, each a list of (item, largest probability)
        :type paths : list
        :param timeStamps : the timestamps of each path
        :type timeStamps : list
        :param caps : the bound of each path
        :type caps : list
        :param length : the number of items of the suffix
        :type length : int
        """
        _minSup, _maxPer = self.minSup, self.maxPer
        stamps, bound = {}, {}
        for path, stamp, cap in zip(paths, timeStamps, caps):
            for item, probability in path:
                # the CES of the extension with this item; an extension to two items has no further factor
                ces = cap * probability if length >= 2 else cap
                if item in bound:
                    stamps[item] = stamps[item] + stamp
                    bound[item] += ces
                else:
                    stamps[item] = stamp
                    bound[item] = ces
        info = {}
        for item in bound:
            if bound[item] >= _minSup:
                measures = self.getPeriodAndSupport(bound[item], stamps[item])
                if measures[1] <= _maxPer:
                    info[item] = measures
        keptPaths, keptStamps, keptCaps = [], [], []
        for path, stamp, cap in zip(paths, timeStamps, caps):
            kept = sorted((x for x in path if x[0] in info), key=lambda x: (-info[x[0]][0], self.rank[x[0]]))
            if kept:
                keptPaths.append(kept)
                keptStamps.append(stamp)
                keptCaps.append(cap)
        return keptPaths, keptStamps, keptCaps, info

    def generatePatterns(self, prefix, periodic):
        """
        Generates the patterns

        :param prefix : forms the combination of items
        :type prefix : list
        :para periodic : occurring at intervals
        :type periodic : list
        """
        # the items are taken from the leaves up, so that the timestamps of a removed node reach its parent
        # before the parent is taken
        for i in sorted(self.summaries, key=lambda x: self.rank[x], reverse=True):
            pattern = prefix + [i]
            periodic[tuple(pattern)] = self.info[i]
            # the sum of the caps of the nodes bounds the expected support of every extension of the pattern
            if sum(node.probability for node in self.summaries[i]) >= self.minSup:
                paths, timeStamps, caps, info = self.conditionalPatterns(i, len(pattern))
                if paths:
                    conditionalTree = _Tree(self.minSup, self.maxPer, self.lno)
                    conditionalTree.info = info
                    order = sorted(info, key=lambda x: (-info[x][0], self.rank[x]))
                    conditionalTree.rank = {item: index for index, item in enumerate(order)}
                    for path, stamp, cap in zip(paths, timeStamps, caps):
                        conditionalTree.addConditionalPatterns(path, stamp, cap)
                    conditionalTree.generatePatterns(pattern, periodic)
            self.removeNode(i)


class UPFPGrowthPlus(_ab._periodicFrequentPatterns):
    r"""Periodic-frequent pattern mining in uncertain temporal databases with the UPFP-growth++ algorithm.

    UPFP-growth++ [1]_ discovers the periodic-frequent patterns of an uncertain temporal database with the
    search of UPFP-growth, but bounds the expected support of patterns of three or more items more tightly, by the
    cutoff expected support (CES), so that it never verifies more candidates than UPFP-growth and often fewer.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input uncertain temporal database: the name or URL of a file, or a data frame. In a text file every line is
        one transaction, ``timestamp<sep>item<sep>item...:probability<sep>probability...``, with an integer
        timestamp. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx) is detected from its
        extension; any other extension is read as text. A data frame has the columns ``Transactions`` (the items)
        and ``uncertain`` (their probabilities), each cell a list or a str of values separated by ``sep``, and may
        have a column ``TS`` (or ``Timestamp`` or ``Timestamps``, in any case) of the timestamps, which are 1, 2,
        ... without it.
    minSup : int, float or str
        Minimum expected support (minSup). An int is an expected support, and a float is a proportion of the number of
        transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    maxPer : int, float or str
        Maximum periodicity (maxPer), in units of the timestamps. An int is used as it is, and a float is a proportion
        of the largest timestamp. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the timestamp, the items and the probabilities in a line of a text file.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("UPFPGrowthPlus", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not
         occur; every line starts with an int timestamp, and the timestamps should not decrease from one line to the
         next; a DataFrame may omit the timestamp column, whose rows are then numbered 1, 2, 3 and so on.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         largest timestamp); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    UPFPGrowth : The same search with the cap bound only.

    Notes
    -----
    Let :math:`I` be a set of items. An uncertain temporal database is a list of transactions
    :math:`t_k = (ts_k, Y_k)` with an integer timestamp :math:`ts_k`, in which every item :math:`i \in Y_k` has an
    existential probability :math:`p(i, t_k)`. The expected support of a pattern :math:`X` is
    :math:`expSup(X) = \sum_{X \subseteq Y_k} \prod_{i \in X} p(i, t_k)`. Let :math:`ts^X_1 < \ldots < ts^X_m` be the
    timestamps of the transactions that contain :math:`X`; its periods are :math:`ts^X_1 - 0`,
    :math:`ts^X_{j} - ts^X_{j-1}` and :math:`ts_{max} - ts^X_m`, where :math:`ts_{max}` is the largest timestamp of the
    database, and its periodicity :math:`per(X)` is the largest period. :math:`X` is a periodic-frequent pattern if :math:`expSup(X) \geq minSup` and :math:`per(X) \leq maxPer`.

    The keys of :meth:`getPatterns` are the items of a pattern, joined by a tab, suffix first.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    *Output.* :meth:`getPatterns` maps each pattern (str, the items of the pattern joined by a tab) to the list
    ``[expected support, periodicity]`` of the pattern (list of float and int). :meth:`getPatternsAsDataFrame` returns
    the columns ``Patterns`` (the items of the pattern separated by a space) and ``Support``, ``Periodicity``:

    * ``Support`` (float) -- expected support of the pattern
    * ``Periodicity`` (int) -- periodicity (largest period) of the pattern

    How it works
    ------------
    UPFP-growth++ grows the patterns from a prefix-capped tree whose nodes store an upper bound of the expected support and the
    timestamps of the transactions that end at them, so that the periodicity is computed exactly during the search and
    only the expected support needs a final verification. The bound is the cutoff expected support of [1]_: for a pattern
    :math:`X = \{i_1, \ldots, i_k\}` with the last item :math:`i_k` in rank order,
    :math:`ces(X) = \sum_{X \subseteq Y_j} cap(i_k, t_j) \prod_{q} p(i_q, t_j)`, where the product runs over
    :math:`k - 2` of the other items of :math:`X` and :math:`cap(i_k, t_j)` is the probability of :math:`i_k` multiplied
    by the largest probability of an item before it in the transaction. The factors depend on the items of the
    pattern and not on the depth of a node in the tree.
    The algorithm has the following steps.

    1. *Items.* One scan of the database computes, for every item, its expected support and its periodicity, the
       largest gap between consecutive timestamps of the item, including the gap from 0 to the first timestamp and the
       gap from the last timestamp to the largest timestamp :math:`ts_{max}` of the database. The items with
       :math:`expSup(i) < minSup` or :math:`per(i) > maxPer` are removed, and the remaining items are ranked in
       descending order of expected support.
    2. *Construction of the tree.* Every transaction, reduced to its remaining items in rank order, is inserted as a
       path from the root. A node adds the cap :math:`p(i_m, t_k) \cdot \max_{l < m} p(i_l, t_k)` of its item (the
       first node of a path adds :math:`p(i_1, t_k)`) and keeps the largest probability of its item, and the last node of the path stores the timestamp of
       :math:`t_k`.
    3. *Pattern growth.* The items of a (conditional) tree of a suffix :math:`S` are visited from the lowest rank.
       For each item :math:`x`, the pattern :math:`\{x\} \cup S` is recorded as a candidate with its bound and
       periodicity, and, if the sum of the caps of the nodes of :math:`x` reaches minSup, the prefix paths of these
       nodes form the conditional pattern base of :math:`x`, each with the cap of its node and the timestamps below it;
       if :math:`\{x\} \cup S` has three or more items, the cap is multiplied by the largest probability of
       :math:`x` in the node. For every item :math:`y` of the base, the bound of :math:`\{y, x\} \cup S` is the sum of
       the caps of the paths with :math:`y`, each multiplied by the largest probability of :math:`y` in its node if
       :math:`S` is not empty. The item :math:`y` is kept only if the bound reaches minSup and the periodicity of the
       collected timestamps does not exceed maxPer, and the kept items form the conditional tree of
       :math:`\{x\} \cup S`, which is mined recursively. The nodes of :math:`x` are then removed, and their timestamps
       are passed to their parents.
    4. *Verification.* A final scan of the database computes the exact expected support of every candidate with two
       or more items, and the candidates whose expected support reaches minSup are output with their periodicity.

    *Pruning.* The bound is never below :math:`expSup(X)`: in every transaction, the cap is at least the product of the
    probabilities of the last item and of the one item left out of the product, and the largest probability in a node
    is at least the probability in each of its transactions. As a superset has at most the expected support of
    :math:`X`, no periodic-frequent superset is lost if :math:`ces(X) < minSup`. The periodicity is anti-monotone: a
    superset occurs in a subset of the transactions, so that its gaps can only grow. Hence neither condition removes
    a periodic-frequent pattern. The saving depends on the data: it is small if many transactions share a node, whose
    largest probability is then close to 1.

    *Invariant.* After the nodes below a node have been removed, the timestamps of the node are those of all the
    transactions of the conditional database whose prefix is the path to the node, so that the periodicity computed
    from a conditional pattern base is exact.

    *Running example* (the database of the Examples, minSup = 1, maxPer = 6). The first scan gives a (4.3, 2),
    b (4.1, 2) and c (3.0, 2). The conditional pattern base of c yields a with the summed cap 1.89 and b with 1.98, both
    with periodicity 2; within it, the base of (c, a) yields b with the bound 1.26 x 0.9 = 1.134 and the timestamps 1 and 3, so
    that the candidate (c, a, b) has the periodicity 3. The base of b yields (b, a) with 2.77 and periodicity 3. The
    seven candidates a, b, c, (c, a), (c, b), (b, a) and (c, a, b) are verified, so :meth:`getNumberOfCandidates`
    returns 7; the exact expected support of (c, a, b), 0.936, is below minSup, and six patterns are output.

    References
    ----------
    .. [1] P. Likhitha, P. Veena, R. U. Kiran, K. Zettsu, M. Toyoda and P. Fournier-Viger, "UPFP-growth++: an efficient algorithm to find
       periodic-frequent patterns in uncertain temporal databases," in *Proc. ICONIP 2022*, CCIS 1792, 2023, pp. 182-194.
       https://doi.org/10.1007/978-981-99-1642-9_16

    Examples
    --------
    >>> _ = open("uncertainTemporal.txt", "w").write(
    ...     "1\ta\tb\tc:0.9\t0.8\t0.6\n2\ta\tb:0.8\t0.9\n3\ta\tb\tc:0.7\t0.9\t0.8\n"
    ...     "4\ta\tc:0.9\t0.7\n5\tb\tc:0.8\t0.9\n6\ta\tb:1.0\t0.7\n")
    >>> from PAMI.uncertainPeriodicFrequentPattern.basic.UPFPGrowthPlus import UPFPGrowthPlus
    >>> miner = UPFPGrowthPlus("uncertainTemporal.txt", minSup=1, maxPer=6)
    >>> miner.mine()
    Periodic Frequent patterns were generated successfully using UPFP-Growth++ algorithm
    >>> for pattern, (support, periodicity) in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), round(support, 2), periodicity)
    'a' 4.3 2
    'b' 4.1 2
    'b\ta' 2.77 3
    'c' 3.0 2
    'c\ta' 1.73 2
    'c\tb' 1.92 2

    The patterns can also be returned as a data frame with the columns ``Patterns``, ``Support`` and
    ``Periodicity``:

    >>> miner.getPatternsAsDataFrame().shape
    (6, 3)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and ``maxPer`` and writes the patterns to ``outputFile``; the optional ``sep`` is the separator.:

    .. code-block:: console

       $ python -m PAMI.uncertainPeriodicFrequentPattern.basic.UPFPGrowthPlus inputFile outputFile minSup maxPer [sep]
    """
    _frameStyle = 'spacedStripped'
    _startTime = float()
    _endTime = float()
    _minSup = float()
    _maxPer = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = 0

    def __init__(self, iFile, minSup, maxPer, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        self._periodic = {}
        super().__init__(iFile, minSup, maxPer, sep)

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """

        self._Database = []
        for stamp, transaction in _ab._readUncertainTemporalDatabase(self._iFile, self._sep,
                                                                     algorithm=type(self).__name__):
            self._Database.append([stamp] + [_Item(item, probability) for item, probability in transaction])
        # the periods are differences of consecutive timestamps, so the transactions are read in their order
        self._Database.sort(key=lambda transaction: transaction[0])
        # the end of the database is its largest timestamp
        self._lno = max((transaction[0] for transaction in self._Database), default=0)


    def _PeriodicFrequentOneItems(self):
        """
        Takes the transactions and calculates the support of each item in the dataset and assign the ranks to the items by decreasing support and returns the frequent items list
        """
        mapSupport = {}
        for i in self._Database:
            n = int(i[0])
            for j in i[1:]:
                if j.item not in mapSupport:
                    mapSupport[j.item] = [j.probability, abs(0 - n), n]
                else:
                    mapSupport[j.item][0] += j.probability
                    mapSupport[j.item][1] = max(mapSupport[j.item][1], abs(n - mapSupport[j.item][2]))
                    mapSupport[j.item][2] = n
        for key in mapSupport:
            mapSupport[key][1] = max(mapSupport[key][1], self._lno - mapSupport[key][2])
        mapSupport = {k: [v[0], v[1]] for k, v in mapSupport.items() if
                      v[1] <= self._maxPer and v[0] >= self._threshold.lower}
        plist = [k for k, v in sorted(mapSupport.items(), key=lambda x: (x[1][0], x[0]), reverse=True)]
        self._rank = dict([(index, item) for (item, index) in enumerate(plist)])
        return mapSupport, plist

    def _buildTree(self, data, info):
        """
        It takes the transactions and support of each item and construct the main tree with setting root node as null

        :param data : it represents the one transaction in database
        :type data : list
        :param info : it represents the support of each item
        :type info : dictionary
        """
        rootNode = _Tree(self._threshold.lower, self._maxPer, self._lno)
        rootNode.info = info.copy()
        rootNode.rank = self._rank
        for i in range(len(data)):
            set1 = [data[i][0]]
            rootNode.addTransaction(data[i][1:], set1)
            #printTree(rootNode)
            #print("....")
        return rootNode

    def _updateTransactions(self, dict1):
        """
        Remove the items which are not frequent from transactions and updates the transactions with rank of items

        :param dict1 : frequent items with support
        :type dict1 : dictionary
        """
        list1 = []
        for tr in self._Database:
            list2 = [int(tr[0])]
            for i in range(1, len(tr)):
                if tr[i].item in dict1:
                    list2.append(tr[i])
            if len(list2) >= 2:
                basket = list2[1:]
                basket.sort(key=lambda val: self._rank[val.item])
                list2[1:] = basket[0:]
                list1.append(list2)
        return list1

    def _Check(self, i, x):
        """To check the presence of item or pattern in transaction."""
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
        To convert the given user specified value

        :param value: user specified value
        :return: converted value
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = float(value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
            else:
                value = int(value)
        return value

    def _removeFalsePositives(self):
        """
        To remove false positives in generated patterns

        :return: original patterns
        """
        self._recordCandidates(self._periodic)
        periods = {}
        for i in self._Database:
            for x, y in self._periodic.items():
                if len(x) == 1:
                    periods[x] = y
                else:
                    s = 1
                    check = self._Check(i[1:], x)
                    if check == 1:
                        for j in i[1:]:
                            if j.item in x:
                                s *= j.probability
                        if x in periods:
                            periods[x][0] += s
                        else:
                            periods[x] = [s, y[1]]
        count = 0
        for x, y in periods.items():
            y[0], reached = self._threshold.reaches(y[0], x)
            if reached:
                count += 1
                sample = "\t".join(x)
                self._finalPatterns[sample] = y
        #print("Total false patterns generated:", len(self._periodic) - count)

    def mine(self):
        """Mine the complete set of periodic-frequent patterns from the input database.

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
        self._minSup = _ab._convert(self._userMinSup, len(self._Database))
        self._threshold = _uncertain._ExactMinSup(self._userMinSup, self._minSup,
                                                  [transaction[1:] for transaction in self._Database])
        self._maxPer = _ab._convert(self._userMaxPer, self._lno)
        self._finalPatterns = {}
        mapSupport, plist = self._PeriodicFrequentOneItems()
        updatedTrans = self._updateTransactions(mapSupport)
        info = {k: v for k, v in mapSupport.items()}
        root = self._buildTree(updatedTrans, info)
        self._periodic = {}
        root.generatePatterns([], self._periodic)
        self._removeFalsePositives()
        print("Periodic Frequent patterns were generated successfully using UPFP-Growth++ algorithm")
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

    def save(self, outFile, fileFormat="csv"):
        """Write the periodic-frequent patterns to a file.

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
            s1 = x + ":" + str(y)
            writer.write("%s \n" % s1)


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = UPFPGrowthPlus(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = UPFPGrowthPlus(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        _Patterns = _ap.getPatterns()
        print("Total number of Patterns:", len(_Patterns))
        _ap.save(_ab._sys.argv[2])
        # print(ap.getPatternsAsDataFrame())
        _memUSS = _ap.getMemoryUSS()
        print("Total Memory in USS:", _memUSS)
        _memRSS = _ap.getMemoryRSS()
        print("Total Memory in RSS", _memRSS)
        _run = _ap.getRuntime()
        print("Total ExecutionTime in seconds:", _run)
    else:
        print("Usage: python UPFPGrowthPlus.py inputFile outputFile minSup maxPer [sep]")
        _ab._sys.exit(1)
