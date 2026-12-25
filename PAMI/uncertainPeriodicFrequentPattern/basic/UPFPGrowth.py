"""UPFPGrowth: periodic-frequent pattern mining in uncertain temporal databases.

The algorithm is implemented by the class :class:`UPFPGrowth`.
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
from PAMI.uncertainPeriodicFrequentPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Union
from PAMI import _databaseIO as _dbIO

#_minSup = float()
__maxPer = float()
__first = int()
#_last = int()
__lno = int()
global _lno, _maxPer, _minSup, _first, _last, periodic
#rank = {}
#periodic = {}

class _Item:
    """
    A class used to represent the item with probability in transaction of dataset

    :Attributes:

        item: int or word
            Represents the name of the item

        probability: float
            Represent the existential probability(likelihood presence) of an item
    """

    def __init__(self, item: str, probability: float) -> None:
        self.item = item
        self.probability = probability


class _Node(object):
    """
    A class used to represent the node of frequentPatternTree

    :Attributes:

        item: int
            storing item of a node

        probability: int
            To maintain the expected support of node

        parent: node
            To maintain the parent of every node

        children: list
            To maintain the children of node

        timeStamps: list
            To maintain the timeStamps of node

    :Methods:

        addChild(itemName)
            storing the children to their respective parent nodes
    """

    def __init__(self, item: str, children: Dict) -> None:
        self.item = item
        self.probability = 1
        self.children = children
        self.parent = None
        self.timeStamps = []

    def addChild(self, node: '_Node') -> None:
        """
        To add the children details to parent node

        :param node: children node
        :return: updated parent node children
        """
        self.children[node.item] = node
        node.parent = self


def _printTree(root) -> None:
    """
    To print the details of tree

    :param root: root node of the tree
    :return: details of tree
    """
    for x, y in root.children.items():
        print(x, y.item, y.probability, y.parent.item, y.timeStamps)
        _printTree(y)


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
        addTransactions(transaction)
            creating transaction as a branch in frequentPatternTree
        addConditionalTransaction(prefixPaths, supportOfItems)
            construct the conditional tree for prefix paths
        conditionalPatterns(Node)
            generates the conditional patterns from tree for specific node
        conditionalTransactions(prefixPaths,Support)
            takes the prefixPath of a node and support at child of the path and extract the frequent items from
            prefixPaths and generates prefixPaths with items which are frequent
        remove(Node)
            removes the node from tree once after generating all the patterns respective to the node generatePatterns(Node) starts from the root node of the tree and mines the frequent patterns
    """

    def __init__(self) -> None:
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}

    def addTransactions(self, transaction: List['_Item'], tid: int) -> None:
        """
        Adding transaction into tree

        :param transaction: it represents the one transaction in database
        :type transaction: list
        :param tid: the timestamp of transaction
        :type tid: list
        :return: None
        """
        currentNode = self.root
        for i in range(len(transaction)):
            if transaction[i].item not in currentNode.children:
                newNode = _Node(transaction[i].item, {})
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
                l1 = i - 1
                temp = []
                while l1 >= 0:
                    temp.append(transaction[l1].probability)
                    l1 -= 1
                if len(temp) == 0:
                    currentNode.probability += transaction[i].probability
                else:
                    currentNode.probability += max(temp) * transaction[i].probability
        currentNode.timeStamps = currentNode.timeStamps + tid

    def addConditionalTransaction(self, transaction: List[str], ts: List[int], sup: float) -> None:
        """
        Constructing conditional tree from prefixPaths

        :param transaction : it represents the one transaction in database
        :type transaction : list
        :param ts: timeStamp of a transaction
        :type ts: list
        :param sup : support of prefixPath taken at last child of the path
        :type sup : int
        :return: None
        """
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
        currentNode.timeStamps = currentNode.timeStamps + ts

    def getConditionalPatterns(self, alpha: str) -> Tuple[List[List[str]], List[List[int]], List[float], Dict[str, List[float]]]:
        """
        Generates all the conditional patterns of respective node.

        :param alpha : it represents the Node in tree
        :type alpha : Node
        :return: tuple
        """

        finalPatterns = []
        finalTimeStamps = []
        sup = []
        for i in self.summaries[alpha]:
            set1 = i.timeStamps
            s = i.probability
            set2 = []
            while i.parent.item is not None:
                set2.append(i.parent.item)
                i = i.parent
            if len(set2) > 0:
                set2.reverse()
                finalPatterns.append(set2)
                finalTimeStamps.append(set1)
                sup.append(s)
        finalPatterns, finalTimeStamps, support, info = self.conditionalTransactions(finalPatterns, finalTimeStamps,
                                                                                     sup)
        return finalPatterns, finalTimeStamps, support, info

    def removeNode(self, nodeValue: str) -> None:
        """
        Removing the node from tree

        :param nodeValue : it represents the node in tree
        :type nodeValue : node
        :return: None
        """
        for i in self.summaries[nodeValue]:
            i.parent.timeStamps = i.parent.timeStamps + i.timeStamps
            del i.parent.children[nodeValue]

    def getPeriodAndSupport(self, s: float, timeStamps: List[int]) -> List[float]:
        """
        Calculates the period and support of an item based on the given support value and list of timestamps.

        :param s: The support value.
        :type s: float
        :param timeStamps: A list of timestamps.
        :type timeStamps: List[int]
        :return: A list containing the support and period of the item.
        :rtype: List[float]
        """
        global _lno, _maxPer
        timeStamps.sort()
        cur = 0
        per = 0
        sup = s
        for j in range(len(timeStamps)):
            per = max(per, timeStamps[j] - cur)
            if per > _maxPer:
                return [0, 0]
            cur = timeStamps[j]
        per = max(per, _lno - cur)
        return [sup, per]

    def conditionalTransactions(self, condPatterns: List[List[str]], condTimeStamps: List[List[int]], support: List[float]) -> Tuple[List[List[str]], List[List[int]], List[float], Dict[str, List[float]]]:
        """
        It generates the conditional patterns with frequent items

        :param condPatterns : conditional patterns generated from getConditionalPatterns method for respective node
        :type condPatterns : list
        :param condTimeStamps: timeStamps of conditional transactions
        :type condTimeStamps: list
        :param support : the support of conditional pattern in tree
        :type support : list
        """
        global _minSup, _maxPer
        pat = []
        timeStamps = []
        sup = []
        data1 = {}
        count = {}
        for i in range(len(condPatterns)):
            for j in condPatterns[i]:
                if j in data1:
                    data1[j] = data1[j] + condTimeStamps[i]
                    count[j] += support[i]
                else:
                    data1[j] = condTimeStamps[i]
                    count[j] = support[i]
        updatedDict = {}
        for m in data1:
            updatedDict[m] = self.getPeriodAndSupport(count[m], data1[m])
        updatedDict = {k: v for k, v in updatedDict.items() if v[0] >= _minSup and v[1] <= _maxPer}
        count = 0
        for p in condPatterns:
            p1 = [v for v in p if v in updatedDict]
            trans = sorted(p1, key=lambda x: (updatedDict.get(x)[0]), reverse=True)
            if len(trans) > 0:
                pat.append(trans)
                timeStamps.append(condTimeStamps[count])
                sup.append(support[count])
            count += 1
        return pat, timeStamps, sup, updatedDict

    def generatePatterns(self, prefix: List[str], periodic: Dict) -> None:
        """
        Generates the patterns

        :param prefix : forms the combination of items
        :type prefix : list
        :param periodic: periodic patterns
        :type periodic: dictionary
        :return: None
        """

        global _minSup
        for i in sorted(self.summaries, key=lambda x: (self.info.get(x)[0])):
            pattern = prefix[:]
            pattern.append(i)
            s = 0
            for x in self.summaries[i]:
                s += x.probability
            periodic[tuple(pattern)] = self.info[i]
            if s >= _minSup:
                patterns, timeStamps, support, info = self.getConditionalPatterns(i)
                conditionalTree = _Tree()
                conditionalTree.info = info.copy()
                for pat in range(len(patterns)):
                    conditionalTree.addConditionalTransaction(patterns[pat], timeStamps[pat], support[pat])
                if len(patterns) > 0:
                    conditionalTree.generatePatterns(pattern, periodic)
            self.removeNode(i)


from PAMI._candidatePatterns import CandidatePatternsMixin


class UPFPGrowth(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Periodic-frequent pattern mining in uncertain temporal databases with the UPFP-growth algorithm.

    UPFP-growth [1]_ discovers the periodic-frequent patterns of an uncertain temporal database, the patterns
    whose expected support is at least minSup and whose occurrences are never more than maxPer timestamps
    apart. It grows the patterns from a prefix-capped tree that also stores timestamps, prunes an item when
    its cap sum or its periodicity fails a threshold, and verifies the expected support of the candidates by
    an exact count.

    Parameters
    ----------
    iFile : str or os.PathLike
        Input uncertain temporal database: the name or URL of a file. In a text file every line is one transaction,
        ``timestamp<sep>item<sep>item...:probability<sep>probability...``, with an integer timestamp. As
        implemented, the reader pairs the timestamp with the first probability and drops the last item of every line
        (see Notes). The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx) is detected from
        its extension; any other extension is read as text. The data-frame branch of the reader fails, so use a
        file.
    minSup : int, float or str
        Minimum expected support (minSup), used as it is: a float is an absolute expected support, not a proportion.
        A str is read as a float if it contains a decimal point and as an int otherwise.
    maxPer : int, float or str
        Maximum periodicity (maxPer), in units of the timestamps, used as it is. A str is read as a float if it
        contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the timestamp, the items and the probabilities in a line of a text file.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    UPFPGrowthPlus : The same search with a tighter bound for long patterns.

    Notes
    -----
    Let :math:`I` be a set of items. An uncertain temporal database is a list of transactions
    :math:`t_k = (ts_k, Y_k)` with an integer timestamp :math:`ts_k`, in which every item :math:`i \in Y_k` has an
    existential probability :math:`p(i, t_k)`. The expected support of a pattern :math:`X` is
    :math:`expSup(X) = \sum_{X \subseteq Y_k} \prod_{i \in X} p(i, t_k)`. Let :math:`ts^X_1 < \ldots < ts^X_m` be the
    timestamps of the transactions that contain :math:`X`; its periods are :math:`ts^X_1 - 0`,
    :math:`ts^X_{j} - ts^X_{j-1}` and :math:`n - ts^X_m`, where :math:`n` is the number of lines of the database (the
    implementation uses the number of lines, not the last timestamp), and its periodicity :math:`per(X)` is the largest
    period. :math:`X` is a periodic-frequent pattern if :math:`expSup(X) \geq minSup` and :math:`per(X) \leq maxPer`.

    The first scan computes the expected support and the periodicity of every item. The items that satisfy both
    thresholds are inserted, in descending order of expected support, into a prefix tree whose nodes accumulate the cap
    :math:`p(i, t_k) \cdot \max_{j < i} p(j, t_k)` and whose last node of each transaction keeps its timestamp. The
    patterns are grown from conditional trees; an item of a conditional tree is kept only if the sum of its caps reaches
    minSup and the periodicity of its timestamps does not exceed maxPer. A final scan replaces the bound by the exact
    expected support (the periodicity of a pattern is the one computed from the tree). The patterns that the search generated before their exact count, including those that failed, are returned by :meth:`getCandidatePatterns`.

    .. warning::

       As implemented, the reader takes the first token of a line (the timestamp) as an item: for the line
       ``1 a b c:0.9 0.8 0.6`` it reads the items ``1`` (0.9), ``a`` (0.8) and ``b`` (0.6), and drops ``c``. The
       timestamps therefore appear in the patterns, the probabilities are shifted by one item, and the last item of a
       line is never read. A second call of :meth:`mine` on the same object doubles the number of lines used for the
       last period. The example below shows this behaviour.

    The keys of :meth:`getPatterns` are the items of a pattern, each followed by a tab, suffix first.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] R. U. Kiran, P. Likhitha, M.-S. Dao, K. Zettsu and J. Zhang, "Discovering periodic-frequent patterns in uncertain temporal databases,"
       in *Proc. ICONIP*, CCIS 1516, 2021, pp. 710-718. https://doi.org/10.1007/978-3-030-92307-5_83

    Examples
    --------
    >>> _ = open("uncertainTemporal.txt", "w").write(
    ...     "1\ta\tb\tc:0.9\t0.8\t0.6\n2\ta\tb:0.8\t0.9\n3\ta\tb\tc:0.7\t0.9\t0.8\n"
    ...     "4\ta\tc:0.9\t0.7\n5\tb\tc:0.8\t0.9\n6\ta\tb:1.0\t0.7\n")
    >>> from PAMI.uncertainPeriodicFrequentPattern.basic.UPFPGrowth import UPFPGrowth
    >>> miner = UPFPGrowth("uncertainTemporal.txt", minSup=1, maxPer=6)
    >>> miner.mine()
    Periodic frequent patterns were generated successfully using UPFP algorithm
    >>> for pattern, (support, periodicity) in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), round(support, 2), periodicity)
    '6\t' 1.0 6
    'a\t' 4.0 2
    'b\t' 2.3 2
    'b\ta\t' 1.2 3

    The timestamp ``6`` is reported as a pattern and ``c`` is missing, as described in the warning. The patterns can
    also be returned as a data frame with the columns ``Patterns``, ``Support`` and ``Periodicity``:

    >>> miner.getPatternsAsDataFrame().shape
    (4, 3)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and ``maxPer`` and writes the patterns to ``outputFile``; the optional ``sep`` is the separator. The program calls :meth:`mine` twice and reports the result of the second call:

    .. code-block:: console

       $ python -m PAMI.uncertainPeriodicFrequentPattern.basic.UPFPGrowth inputFile outputFile minSup maxPer [sep]
    """
    _rank = {}
    _startTime = float()
    _endTime = float()
    _minSup = float()
    _maxPer = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []
    _lno = 0
    _periodic = {}

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable

        :return: None
        """
        self._Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            uncertain, data, ts = [], [], []
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile._columns.values.tolist()
            if 'TS' in i:
                ts = self._iFile['TS'].tolist()
            if 'Transactions' in i:
                data = self._iFile['Transactions'].tolist()
            if 'uncertain' in i:
                uncertain = self._iFile['uncertain'].tolist()
            for k in range(len(data)):
                tr = [ts[k]]
                for j in range(len(k)):
                    product = _Item(data[k][j], uncertain[k][j])
                    tr.append(product)
                self._Database.append(tr)
                self._lno += 1

            # print(self.Database)
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line = line.decode("utf-8")
                    line = line.strip()
                    line = [i for i in line.split(':')]
                    temp1 = [i.rstrip() for i in line[0].split(self._sep)]
                    temp2 = [i.rstrip() for i in line[1].split(self._sep)]
                    temp1 = [x for x in temp1 if x]
                    temp2 = [x for x in temp2 if x]
                    tr = [int(temp1[0])]
                    for i in range(len(temp1[1:])):
                        item = temp1[i]
                        probability = float(temp2[i])
                        product = _Item(item, probability)
                        tr.append(product)
                    self._lno += 1
                    self._Database.append(tr)
            else:
                try:
                    count = 0
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            #count += 1
                            line = line.strip()
                            line = [i for i in line.split(':')]
                            temp1 = [i.rstrip() for i in line[0].split(self._sep)]
                            temp2 = [i.rstrip() for i in line[1].split(self._sep)]
                            temp1 = [x for x in temp1 if x]
                            temp2 = [x for x in temp2 if x]
                            tr = [int(temp1[0])]
                            for i in range(len(temp1[1:])):
                                item = temp1[i]
                                probability = float(temp2[i])
                                product = _Item(item, probability)
                                tr.append(product)
                            self._lno += 1
                            self._Database.append(tr)
                except IOError:
                    print("File Not Found")

    def _periodicFrequentOneItem(self) -> Tuple[Dict, List]:
        """
        Takes the transactions and calculates the support of each item in the dataset and assign the ranks to the items by decreasing support and returns the frequent items list

        :return: Tuple
        """
        mapSupport = {}
        for i in self._Database:
            n = i[0]
            for j in i[1:]:
                if j.item not in mapSupport:
                    mapSupport[j.item] = [round(j.probability, 3), abs(0 - n), n]
                else:
                    mapSupport[j.item][0] += round(j.probability, 3)
                    mapSupport[j.item][1] = max(mapSupport[j.item][1], abs(n - mapSupport[j.item][2]))
                    mapSupport[j.item][2] = n
        for key in mapSupport:
            mapSupport[key][1] = max(mapSupport[key][1], self._lno - mapSupport[key][2])
        mapSupport = {k: [v[0], v[1]] for k, v in mapSupport.items() if v[1] <= self._maxPer and v[0] >= self._minSup}
        plist = [k for k, v in sorted(mapSupport.items(), key=lambda x: (x[1][0], x[0]), reverse=True)]
        self._rank = dict([(index, item) for (item, index) in enumerate(plist)])
        return mapSupport, plist

    def _check(self, i: List, x: List) -> int:
        """To check the presence of item or pattern in transaction."""

        for m in x:
            k = 0
            for n in i:
                if m == n.item:
                    k += 1
            if k == 0:
                return 0
        return 1

    def _getPeriodAndSupport(self, s: float, timeStamps: List[int]) -> List[float]:
        """
        To calculate periodicity of timeStamps

        :param s: support of a pattern
        :param timeStamps: timeStamps of a pattern
        :return: periodicity and Support
        """
        global __lno, _maxPer
        timeStamps.sort()
        cur = 0
        per = 0
        sup = s
        for j in range(len(timeStamps)):
            per = max(per, timeStamps[j] - cur)
            if per > _maxPer:
                return [0, 0]
            cur = timeStamps[j]
        per = max(per, _lno - cur)
        return [sup, per]

    def _buildTree(self, data: List[List], info: Dict) -> '_Tree':
        """It takes the transactions and support of each item and construct the main tree with setting root node as null."""
        rootNode = _Tree()
        rootNode.info = info.copy()
        for i in range(len(data)):
            set1 = [data[i][0]]
            rootNode.addTransactions(data[i][1:], set1)
        return rootNode

    def _updateTransactions(self, dict1: Dict) -> List[List]:
        """
        Remove the items which are not frequent from transactions and updates the transactions with rank of items

        :param dict1 : frequent items with support
        :type dict1 : dictionary
        :return: list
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

    def _convert(self, value: Union[int, float, str]) -> Union[int, float]:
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

    def _removeFalsePositives(self) -> None:
        """
        Removes the false positive patterns from the generated patterns.

        This method iterates through the database to identify false positive patterns and removes them from the
        generated patterns.

        :return: None
        """
        self._recordCandidates(self._periodic)
        periods = {}
        for i in self._Database:
            for x, y in self._periodic.items():
                if len(x) == 1:
                    periods[x] = y
                else:
                    s = 1
                    check = self._check(i[1:], x)
                    if check == 1:
                        for j in i[1:]:
                            if j.item in x:
                                s *= j.probability
                        if x in periods:
                            periods[x][0] += s
                        else:
                            periods[x] = [s, y[1]]
        for x, y in periods.items():
            if y[0] >= _minSup:
                sample = str()
                for i in x:
                    sample = sample + i + "\t"
                self._finalPatterns[sample] = y

    @deprecated(
          "It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
    def startMine(self) -> None:
        """Mine the complete set of periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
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
        global _lno, _maxPer, _minSup, _first, _last, periodic
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        self._finalPatterns = {}
        self._minSup = self._convert(self._minSup)
        self._maxPer = self._convert(self._maxPer)
        _minSup, _maxPer, _lno = self._minSup, self._maxPer, self._lno
        mapSupport, plist = self._periodicFrequentOneItem()
        updatedTrans = self._updateTransactions(mapSupport)
        info = {k: v for k, v in mapSupport.items()}
        Tree1 = self._buildTree(updatedTrans, info)
        self._periodic = {}
        Tree1.generatePatterns([], self._periodic)
        self._removeFalsePositives()
        print("Periodic frequent patterns were generated successfully using UPFP algorithm")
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

    def getPatternsAsDataFrame(self) -> '_ab._pd.DataFrame':
        """Return the periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern, each followed by a space) and ``Support``, ``Periodicity``:

            * ``Support`` (float) -- expected support of the pattern
            * ``Periodicity`` (int) -- periodicity (largest period) of the pattern
        """

        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b[0], b[1]])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])
        return dataframe

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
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
        self.oFile = outFile
        writer = open(self.oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s1 = x.strip() + ":" + str(y[0]) + ":" + str(y[1])
            writer.write("%s \n" % s1)

    def getPatterns(self) -> Dict[str, List[float]]:
        """Return the periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, each followed by a tab) to the list ``[expected support, periodicity]`` of the pattern (list of float and int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Uncertain Periodic-Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = UPFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = UPFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        _ap.mine()
        print("Total number of Uncertain Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
