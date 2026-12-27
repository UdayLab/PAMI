"""UPFPGrowthPlus: periodic-frequent pattern mining in uncertain temporal databases.

The algorithm is implemented by the class :class:`UPFPGrowthPlus`.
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


from PAMI.uncertainPeriodicFrequentPattern.basic import abstract as _ab
import pandas as pd
from deprecated import deprecated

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
        k = 0
        for i in range(len(transaction)):
            k += 1
            if transaction[i].item not in currentNode.children:
                newNode = _Node(transaction[i].item, {})
                newNode.k = k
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
        currentNode.TimeStamps = currentNode.TimeStamps + tid

    def addConditionalPatterns(self, transaction, tid, sup, probability):
        """
        Constructing conditional tree from prefixPaths

        :param transaction : it represents the one transaction in database
        :type transaction : list
        :param tid : timestamps of a pattern or transaction in tree
        :param tid : list
        :param sup : support of prefixPath taken at last child of the path
        :type sup : int
        :para probability : highest existential probability value among all periodic-frequent items
        :type probability : list
        """
        currentNode = self.root
        k = 0
        for i in range(len(transaction)):
            k += 1
            if transaction[i] not in currentNode.children:
                newNode = _Node(transaction[i], {})
                newNode.k = k
                newNode.probability = sup
                newNode.secondProbability = probability
                currentNode.addChild(newNode)
                if transaction[i] in self.summaries:
                    self.summaries[transaction[i]].append(newNode)
                else:
                    self.summaries[transaction[i]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i]]
                currentNode.k = k
                currentNode.probability += sup
                currentNode.secondProbability = max(probability, currentNode.secondProbability)
        currentNode.TimeStamps = currentNode.TimeStamps + tid

    def conditionalPatterns(self, alpha):
        """
        Generates all the conditional patterns of respective node

        :param alpha : it represents the Node in tree
        :type alpha : Node
        """
        finalPatterns = []
        finalSets = []
        sup = []
        prob = []
        for i in self.summaries[alpha]:
            set1 = i.TimeStamps
            s = i.probability
            p = i.secondProbability
            set2 = []
            while i.parent.item is not None:
                set2.append(i.parent.item)
                i = i.parent
            if len(set2) > 0:
                set2.reverse()
                finalPatterns.append(set2)
                finalSets.append(set1)
                sup.append(s)
                prob.append(p)
        finalPatterns, finalSets, support, prob, info = self.conditionalTransactions(finalPatterns, finalSets, sup, prob)
        return finalPatterns, finalSets, support, prob, info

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

    def conditionalTransactions(self, conditionalPatterns, conditionalTimeStamps, support, probability):
        """
        It generates the conditional patterns with frequent items

        :param conditionalPatterns : conditional patterns generated from conditionalPatterns() method for respective node
        :type conditionalPatterns : list
        :param conditionalTimeStamps : timestamps of respective conditional timestamps
        :type conditionalTimeStamps : list
        :param support : the support of conditional pattern in tree
        :type support : list
        :para probability : highest existential probability value among all periodic-frequent items
        :type probability : list
        """
        _minSup, _maxPer = self.minSup, self.maxPer
        pat = []
        TimeStamps = []
        sup = []
        prob = []
        data1 = {}
        count = {}
        for i in range(len(conditionalPatterns)):
            for j in conditionalPatterns[i]:
                if j in data1:
                    data1[j] = data1[j] + conditionalTimeStamps[i]
                    count[j] += support[i]
                else:
                    data1[j] = conditionalTimeStamps[i]
                    count[j] = support[i]
        updatedDict = {}
        for m in data1:
            updatedDict[m] = self.getPeriodAndSupport(count[m], data1[m])
        updatedDict = {k: v for k, v in updatedDict.items() if v[0] >= _minSup and v[1] <= _maxPer}
        count = 0
        for p in conditionalPatterns:
            p1 = [v for v in p if v in updatedDict]
            trans = sorted(p1, key=lambda x: (-updatedDict.get(x)[0], self.rank[x]))
            if len(trans) > 0:
                pat.append(trans)
                TimeStamps.append(conditionalTimeStamps[count])
                sup.append(support[count])
                prob.append(probability[count])
            count += 1
        return pat, TimeStamps, sup, prob, updatedDict

    def generatePatterns(self, prefix, periodic):
        """
        Generates the patterns

        :param prefix : forms the combination of items
        :type prefix : list
        :para periodic : occurring at intervals
        :type periodic : list
        """
        _minSup = self.minSup
        # the items are taken from the leaves up, so that the timestamps of a removed node reach its parent
        # before the parent is taken
        for i in sorted(self.summaries, key=lambda x: self.rank[x], reverse=True):
            pattern = prefix[:]
            pattern.append(i)
            # the sum of the caps of the nodes bounds the expected support of every extension of the pattern; the
            # product of a cap with a power of the largest probability of the item, taken at a node deeper than two,
            # is not such a bound (it is smaller than the expected support of some 2-item extensions), so it is not
            # used for pruning
            s = 0
            for x in self.summaries[i]:
                s += x.probability
            periodic[tuple(pattern)] = self.info[i]
            if s >= _minSup:
                patterns, TimeStamps, support, probability, info = self.conditionalPatterns(i)
                conditionalTree = _Tree(self.minSup, self.maxPer, self.lno)
                conditionalTree.info = info.copy()
                order = sorted(info, key=lambda x: (-info[x][0], self.rank[x]))
                conditionalTree.rank = {item: index for index, item in enumerate(order)}
                for pat in range(len(patterns)):
                    conditionalTree.addConditionalPatterns(patterns[pat], TimeStamps[pat], support[pat], probability[pat])
                if len(patterns) > 0:
                    conditionalTree.generatePatterns(pattern, periodic)
            self.removeNode(i)


from PAMI._candidatePatterns import CandidatePatternsMixin


class UPFPGrowthPlus(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Periodic-frequent pattern mining in uncertain temporal databases with the UPFP-growth++ algorithm.

    UPFP-growth++ [1]_ discovers the periodic-frequent patterns of an uncertain temporal database with the
    search of UPFP-growth, but bounds the expected support of patterns of three or more items more tightly, so
    that fewer candidates are generated and verified.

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

    The keys of :meth:`getPatterns` are the items of a pattern, joined by a space, suffix first.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    UPFP-growth++ grows the patterns from a prefix-capped tree whose nodes store an upper bound of the expected support and the
    timestamps of the transactions that end at them, so that the periodicity is computed exactly during the search and
    only the expected support needs a final verification. The implementation deviates from [1]_: every node at depth :math:`k \geq 3` records the largest probability of its
    item, but the product of the cap with the :math:`(k - 2)`-th power of that probability, which an earlier version of
    the code used to prune, is smaller than the expected support of some extensions and missed patterns. The search
    therefore prunes with the sum of the caps, as :class:`UPFPGrowth` does, and generates the same candidates.
    The algorithm has the following steps.

    1. *Items.* One scan of the database computes, for every item, its expected support and its periodicity, the
       largest gap between consecutive timestamps of the item, including the gap from 0 to the first timestamp and the
       gap from the last timestamp to the largest timestamp :math:`ts_{max}` of the database. The items with
       :math:`expSup(i) < minSup` or :math:`per(i) > maxPer` are removed, and the remaining items are ranked in
       descending order of expected support.
    2. *Construction of the tree.* Every transaction, reduced to its remaining items in rank order, is inserted as a
       path from the root. A node adds the cap :math:`p(i_m, t_k) \cdot \max_{l < m} p(i_l, t_k)` of its item (the
       first node of a path adds :math:`p(i_1, t_k)`), and the last node of the path stores the timestamp of
       :math:`t_k`.
    3. *Pattern growth.* The items of a (conditional) tree of a suffix :math:`S` are visited from the lowest rank.
       For each item :math:`x`, the pattern :math:`\{x\} \cup S` is recorded as a candidate with its bound and
       periodicity, and, if the sum of the caps of the nodes of :math:`x` reaches minSup, the prefix paths of these
       nodes form the conditional pattern base of :math:`x`, each with the cap of its node and the timestamps below it.
       For every item :math:`y` of the base, the summed cap and the periodicity of the collected timestamps are
       computed; :math:`y` is kept only if the summed cap reaches minSup and the periodicity does not exceed maxPer, and
       the kept items form the conditional tree of :math:`\{x\} \cup S`, which is mined recursively. The nodes of
       :math:`x` are then removed, and their timestamps are passed to their parents.
    4. *Verification.* A final scan of the database computes the exact expected support of every candidate with two
       or more items, and the candidates whose expected support reaches minSup are output with their periodicity.

    *Pruning.* The summed cap of :math:`y` is an upper bound of :math:`expSup(\{y, x\} \cup S)`, since the probability
    of a pattern of two or more items in :math:`t_k` is at most the cap of its last item. The periodicity is
    anti-monotone: a superset occurs in a subset of the transactions, so that its gaps can only grow. Hence neither
    condition removes a periodic-frequent pattern.

    *Invariant.* After the nodes below a node have been removed, the timestamps of the node are those of all the
    transactions of the conditional database whose prefix is the path to the node, so that the periodicity computed
    from a conditional pattern base is exact.

    *Running example* (the database of the Examples, minSup = 1, maxPer = 6). The first scan gives a (4.3, 2),
    b (4.1, 2) and c (3.0, 2). The conditional pattern base of c yields a with the summed cap 1.89 and b with 1.98, both
    with periodicity 2; within it, the base of (c, a) yields b with the summed cap 1.26 and the timestamps 1 and 3, so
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
    'b a' 2.77 3
    'c' 3.0 2
    'c a' 1.73 2
    'c b' 1.92 2

    The patterns can also be returned as a data frame with the columns ``Patterns``, ``Support`` and
    ``Periodicity``:

    >>> miner.getPatternsAsDataFrame().shape
    (6, 3)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and ``maxPer`` and writes the patterns to ``outputFile``; the optional ``sep`` is the separator.:

    .. code-block:: console

       $ python -m PAMI.uncertainPeriodicFrequentPattern.basic.UPFPGrowthPlus inputFile outputFile minSup maxPer [sep]
    """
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
                sample = " ".join(x)
                self._finalPatterns[sample] = y
        #print("Total false patterns generated:", len(self._periodic) - count)

    @deprecated(
         "'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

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

        return self._memoryRSS

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """
        return self._endTime - self._startTime

    def getPatternsAsDataFrame(self):
        """Return the periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern separated by a space) and ``Support``, ``Periodicity``:

            * ``Support`` (float) -- expected support of the pattern
            * ``Periodicity`` (int) -- periodicity (largest period) of the pattern
        """

        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.strip(), b[0], b[1]])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])
        return dataframe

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

    def getPatterns(self):
        """Return the periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a space) to the list ``[expected support, periodicity]`` of the pattern (list of float and int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Uncertain Periodic-Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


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
