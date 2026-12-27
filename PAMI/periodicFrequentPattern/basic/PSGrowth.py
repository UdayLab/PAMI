"""PSGrowth: periodic-frequent pattern mining in temporal databases.

The algorithm is implemented by the class :class:`PSGrowth`.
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

from PAMI.periodicFrequentPattern.basic import abstract as _ab
import pandas as pd
from deprecated import deprecated
from itertools import combinations as _combinations
from PAMI.periodicFrequentPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator  
from PAMI import _databaseIO as _dbIO

def _countCandidates(tree, pattern, items):
    """Count the items of a conditional database whose measures were computed and compared with the thresholds.

    Each item y is the candidate pattern + (y,); pattern holds item names and y a rank of tree._pfList. The
    candidates are kept only on request.
    """
    store = tree._store
    if store is None:
        return
    store.count += len(items)
    if store.patterns is not None:
        prefix = tuple(pattern)
        for item in items:
            store.patterns.setdefault(prefix + (tree._pfList[item],), None)


class _Interval(object):
    """
    To represent the timestamp interval of a node in summaries
    """

    def __init__(self, start, end, per, sup) -> None:
        self.start = start
        self.end = end
        self.per = per
        self.sup = sup


class _NodeSummaries(object):
    """
    To define the summaries of timeStamps of a node

    :Attributes:

        totalSummaries : list
            stores the summaries of timestamps

    :Methods:

        insert(timeStamps)
            inserting and merging the timestamps into the summaries of a node
    """

    def __init__(self, maxPer=None) -> None:
        self.totalSummaries = []
        # the maximum periodicity of the miner, which decides whether two intervals are merged
        self._maxPer = maxPer

    def insert(self, tid) -> List[_Interval]:
        """ To insert and merge the timeStamps into summaries of a node
            :param tid: timeStamps of a node
            :return: summaries of a node
        """
        k = self.totalSummaries[-1]
        diff = tid - k.end
        if diff <= self._maxPer:
            k.end = tid
            k.per = max(diff, k.per)
            #             print(k.per)
            k.sup += 1
        else:
            self.totalSummaries.append(_Interval(tid, tid, 0, 1))
        return self.totalSummaries


def _merge(summariesX, summariesY, maxPer) -> List[_Interval]:
    """
    To Merge the timeStamps

    :param summariesX:  TimeStamps of a one itemSet
    :param summariesY:  TimeStamps of a one itemSet
    :param maxPer: the maximum periodicity
    :return:  Merged timestamp of both itemSets
    """
    iter1 = 0
    iter2 = 0
    updatedSummaries = []
    l1 = len(summariesX)
    l2 = len(summariesY)
    while 1:
        if summariesX[iter1].start < summariesY[iter2].start:
            if summariesX[iter1].end < summariesY[iter2].start:
                diff = summariesY[iter2].start - summariesX[iter1].end
                if diff > maxPer:
                    updatedSummaries.append(_Interval(summariesX[iter1].start,
                                                     summariesX[iter1].end, summariesX[iter1].per,
                                                     summariesX[iter1].sup))
                    iter1 += 1
                    if iter1 >= l1:
                        ck = 1
                        break
                else:
                    per1 = max(diff, summariesX[iter1].per)
                    per1 = max(per1, summariesY[iter2].per)
                    updatedSummaries.append(
                        _Interval(summariesX[iter1].start, summariesY[iter2].end, per1,
                                 summariesX[iter1].sup + summariesY[iter2].sup))
                    iter1 += 1
                    iter2 += 1
                    if iter1 >= l1:
                        ck = 1
                        break

                    if iter2 >= l2:
                        ck = 2
                        break

            else:
                if summariesX[iter1].end > summariesY[iter2].end:
                    updatedSummaries.append(_Interval(summariesX[iter1].start, summariesX[iter1].end,
                                                     summariesX[iter1].per,
                                                     summariesX[iter1].sup + summariesY[iter2].sup))
                else:
                    per1 = max(summariesX[iter1].per, summariesY[iter2].per)
                    updatedSummaries.append(
                        _Interval(summariesX[iter1].start, summariesY[iter2].end, per1,
                                 summariesX[iter1].sup + summariesY[iter2].sup))
                iter1 += 1
                iter2 += 1
                if iter1 >= l1:
                    ck = 1
                    break

                if iter2 >= l2:
                    ck = 2
                    break
        else:
            if summariesY[iter2].end < summariesX[iter1].start:
                diff = summariesX[iter1].start - summariesY[iter2].end
                if diff > maxPer:
                    updatedSummaries.append(_Interval(summariesY[iter2].start, summariesY[iter2].end,
                                                     summariesY[iter2].per, summariesY[iter2].sup))
                    iter2 += 1
                    if iter2 >= l2:
                        ck = 2
                        break
                else:
                    per1 = max(diff, summariesY[iter2].per)
                    per1 = max(per1, summariesX[iter1].per)
                    updatedSummaries.append(
                        _Interval(summariesY[iter2].start, summariesX[iter1].end, per1,
                                 summariesY[iter2].sup + summariesX[iter1].sup))
                    iter2 += 1
                    iter1 += 1
                    if iter2 >= l2:
                        ck = 2
                        break

                    if iter1 >= l1:
                        ck = 1
                        break

            else:
                if summariesY[iter2].end > summariesX[iter1].end:
                    updatedSummaries.append(_Interval(summariesY[iter2].start, summariesY[iter2].end,
                                                     summariesY[iter2].per,
                                                     summariesY[iter2].sup + summariesX[iter1].sup))
                else:
                    per1 = max(summariesY[iter2].per, summariesX[iter1].per)
                    updatedSummaries.append(
                        _Interval(summariesY[iter2].start, summariesX[iter1].end, per1,
                                 summariesY[iter2].sup + summariesX[iter1].sup))
                iter2 += 1
                iter1 += 1
                if iter2 >= l2:
                    ck = 2
                    break

                if iter1 >= l1:
                    ck = 1
                    break
    if ck == 1:
        while iter2 < l2:
            updatedSummaries.append(summariesY[iter2])
            iter2 += 1
    else:
        while iter1 < l1:
            updatedSummaries.append(summariesX[iter1])
            iter1 += 1
    updatedSummaries = _update(updatedSummaries, maxPer)

    return updatedSummaries


def _update(updatedSummaries, maxPer) -> List[_Interval]:
    """ After updating the summaries with first, last, and period elements in summaries

    :param updatedSummaries: summaries that have been merged
    :param maxPer: the maximum periodicity
    :return: updated summaries of a node
    """
    summaries = [updatedSummaries[0]]
    cur = updatedSummaries[0]
    for i in range(1, len(updatedSummaries)):
        v = (updatedSummaries[i].start - cur.end)
        if cur.end > updatedSummaries[i].start or v <= maxPer:
            cur.end = max(updatedSummaries[i].end, cur.end)
            cur.sup += updatedSummaries[i].sup
            cur.per = max(cur.per, updatedSummaries[i].per)
            cur.per = max(cur.per, v)
        else:
            summaries.append(updatedSummaries[i])
        cur = summaries[-1]
    return summaries


class Node(object):
    """Node of the PS-tree, which stores the period summaries of its transactions."""

    def __init__(self, item, children, maxPer=None) -> None:
        """
        Initializing the Node class

        :param item: Storing the item of a node
        :type item: int
        :param children: To maintain the children of a node
        :type children: dict
        :param maxPer: the maximum periodicity, used to merge the period summaries of the node
        :type maxPer: int or float
        :return: None
        """
        self.item = item
        self.children = children
        self.parent = None
        self.timeStamps = _NodeSummaries(maxPer)

    def addChild(self, node) -> None:
        """
        Appends the children node details to a parent node

        :param node: children node
        :return: appending children node to parent node
        """
        self.children[node.item] = node
        node.parent = self


class _Tree(object):
    """

    A class used to represent the frequentPatternGrowth tree structure

    :Attributes:

        root : Node or None
            Represents the root node of the tree
        summaries : dictionary
            storing the nodes with same item name
        info : dictionary
            stores the support of items

    :Methods:

            addTransaction(Database)
                creating Database as a branch in frequentPatternTree
            addConditionalTransactions(prefixPaths, supportOfItems)
                construct the conditional tree for prefix paths
            getConditionalPatterns(Node)
                generates the conditional patterns from tree for specific node
            conditionalTransaction(prefixPaths,Support)
                takes the prefixPath of a node and support at child of the path and extract the frequent items from
                prefixPaths and generates prefixPaths with items which are frequent
            remove(Node)
                removes the node from tree once after generating all the patterns respective to the node
            generatePatterns(Node)
                starts from the root node of the tree and mines the periodic-frequent patterns

    """

    def __init__(self, minSup=None, maxPer=None, lno=None, pfList=None) -> None:
        # the thresholds of the miner, the last timestamp of the database and the item of each rank
        self._minSup = minSup
        self._maxPer = maxPer
        self._lno = lno
        self._pfList = pfList
        self.root = Node(None, {}, maxPer)
        self.summaries = {}
        self.info = {}
        # the candidate store of the miner; the miner sets it
        self._store = None

    def addTransaction(self, transaction, tid) -> None:
        """
        Adding transaction into the tree

        :param transaction: it represents the one transaction in a database
        :type transaction: list
        :param tid: represents the timestamp of a transaction
        :type tid: list
        :return: None
        """
        currentNode = self.root
        for i in range(len(transaction)):
            if transaction[i] not in currentNode.children:
                newNode = Node(transaction[i], {}, self._maxPer)
                currentNode.addChild(newNode)
                if transaction[i] in self.summaries:
                    self.summaries[transaction[i]].append(newNode)
                else:
                    self.summaries[transaction[i]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i]]
        if len(currentNode.timeStamps.totalSummaries) != 0:
            currentNode.timeStamps.insert(tid)
        else:
            currentNode.timeStamps.totalSummaries.append(_Interval(tid, tid, 0, 1))

    def addConditionalPatterns(self, transaction, tid) -> None:
        """
        To add the conditional transactions in to conditional tree

        :param transaction: conditional transaction list of a node
        :param tid: timestamp of a conditional transaction
        :return: the conditional tree of a node
        """
        currentNode = self.root
        for i in range(len(transaction)):
            if transaction[i] not in currentNode.children:
                newNode = Node(transaction[i], {}, self._maxPer)
                currentNode.addChild(newNode)
                if transaction[i] in self.summaries:
                    self.summaries[transaction[i]].append(newNode)
                else:
                    self.summaries[transaction[i]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i]]
        if len(currentNode.timeStamps.totalSummaries) != 0:
            currentNode.timeStamps.totalSummaries = _merge(currentNode.timeStamps.totalSummaries, tid, self._maxPer)
        else:
            currentNode.timeStamps.totalSummaries = tid

    def getConditionalPatterns(self, alpha, pattern=()) -> Tuple[List[List[int]], List[List[_Interval]], Dict[int, Tuple[int, int]]]:
        """
        To mine the conditional patterns of a node

        :param alpha: starts from the leaf node of a tree
        :return: the conditional patterns of a node
        """
        finalPatterns = []
        finalSets = []
        for i in self.summaries[alpha]:
            set1 = i.timeStamps.totalSummaries
            set2 = []
            while i.parent.item is not None:
                set2.append(i.parent.item)
                i = i.parent
            if len(set2) > 0:
                set2.reverse()
                finalPatterns.append(set2)
                finalSets.append(set1)
        finalPatterns, finalSets, info = conditionalTransactions(finalPatterns, finalSets, self._minSup, self._maxPer,
                                                                 self._lno, self, pattern)
        return finalPatterns, finalSets, info

    def removeNode(self, nodeValue) -> None:
        """
        to remove the node from the tree by pushing the timeStamps of leaf node to the parent node

        :param nodeValue: name of node to be deleted
        :return: removes the node from the tree
        """
        for i in self.summaries[nodeValue]:
            if len(i.parent.timeStamps.totalSummaries) != 0:
                i.parent.timeStamps.totalSummaries = _merge(i.parent.timeStamps.totalSummaries,
                                                           i.timeStamps.totalSummaries, self._maxPer)
            else:
                i.parent.timeStamps.totalSummaries = i.timeStamps.totalSummaries
            del i.parent.children[nodeValue]
            del i
        del self.summaries[nodeValue]

    def getTimeStamps(self, alpha) -> List[_Interval]:
        """
        To get the timeStamps of a respective node

        :param alpha: name of node for the timeStamp
        :return: timeStamps of a node
        """
        temp = []
        for i in self.summaries[alpha]:
            temp += i.timeStamps
        return temp

    def check(self) -> int:
        """
        To the total number of child and their summaries
        :return: int
        """
        k = self.root
        while len(k.children) != 0:
            if len(k.children) > 1:
                return 1
            if len(k.children) != 0 and len(k.timeStamps.totalSummaries) > 0:
                return 1
            for j in k.children:
                v = k.children[j]
                k = v
        return -1

    def generatePatterns(self, prefix):
        """
        Generating the patterns from the tree

        :param prefix: empty list to form the combinations
        :return: returning the periodic-frequent patterns from the tree
        """
        for i in sorted(self.summaries, key=lambda x: (self.info.get(x)[0], -x)):
            pattern = prefix[:]
            pattern.append(self._pfList[i])
            yield pattern, self.info[i]
            patterns, timeStamps, info = self.getConditionalPatterns(i, pattern)
            conditionalTree = _Tree(self._minSup, self._maxPer, self._lno, self._pfList)
            conditionalTree._store = self._store
            conditionalTree.info = info.copy()
            for pat in range(len(patterns)):
                conditionalTree.addConditionalPatterns(patterns[pat], timeStamps[pat])
            find = conditionalTree.check()
            if find == 1:
                del patterns, timeStamps, info
                for cp in conditionalTree.generatePatterns(pattern):
                    yield cp
            else:
                if len(conditionalTree.info) != 0:
                    # Every conditional transaction ends at the leaf of this single path, so each item
                    # of the path occurs in all of them and has the same support and periodicity.
                    # Concatenating the summaries of different branches unmerged gave out-of-order
                    # intervals, for which getPeriodAndSupport returned [0, 0].
                    inf = list(conditionalTree.info[patterns[0][0]])
                    patterns[0].reverse()
                    upp = []
                    for jm in patterns[0]:
                        upp.append(self._pfList[jm])
                    allSubsets = _subLists(upp)
                    # print(upp,inf)
                    for pa in allSubsets:
                        yield pattern + pa, inf
                del patterns, timeStamps, info
                del conditionalTree
            self.removeNode(i)


def _subLists(itemSet) -> List[List[int]]:
    """
    Forms all the subsets of given itemSet

    :param itemSet: itemSet or a list of periodic-frequent items
    :return: subsets of itemSet
    """
    subs = []
    for i in range(1, len(itemSet) + 1):
        temp = [list(x) for x in _combinations(itemSet, i)]
        if len(temp) > 0:
            subs.extend(temp)

    return subs


def getPeriodAndSupport(timeStamps, maxPer, lno) -> List[int]:
    """
    Calculates the period and support of list of timeStamps

    :param timeStamps: timeStamps of a  pattern or item
    :param maxPer: the maximum periodicity
    :param lno: the last timestamp of the database
    :return: support and periodicity
    """
    cur = 0
    per = 0
    sup = 0
    for j in range(len(timeStamps)):
        per = max(per, timeStamps[j].start - cur)
        per = max(per, timeStamps[j].per)
        if per > maxPer:
            return [0, 0]
        cur = timeStamps[j].end
        sup += timeStamps[j].sup
    per = max(per, lno - cur)
    return [sup, per]


def conditionalTransactions(patterns, timestamp, minSup, maxPer, lno, tree=None, pattern=()) -> Tuple[List[List[int]], List[List[_Interval]], Dict[int, Tuple[int, int]]]:
    """
    To sort and update the conditional transactions by removing the items which fails frequency
    and periodicity conditions

    :param patterns: conditional patterns of a node
    :param timestamp: timeStamps of a conditional pattern
    :param minSup: the minimum support
    :param maxPer: the maximum periodicity
    :param lno: the last timestamp of the database
    :return: conditional transactions with their respective timeStamps
    """
    pat = []
    timeStamps = []
    data1 = {}
    for i in range(len(patterns)):
        for j in patterns[i]:
            if j in data1:
                data1[j] = _merge(data1[j], timestamp[i], maxPer)
            else:
                data1[j] = timestamp[i]

    updatedDict = {}
    for m in data1:
        updatedDict[m] = getPeriodAndSupport(data1[m], maxPer, lno)
    if tree is not None:
        _countCandidates(tree, pattern, data1)
    updatedDict = {k: v for k, v in updatedDict.items() if v[0] >= minSup and v[1] <= maxPer}
    count = 0
    for p in patterns:
        p1 = [v for v in p if v in updatedDict]
        trans = sorted(p1, key=lambda x: (updatedDict.get(x)[0], -x), reverse=True)
        if len(trans) > 0:
            pat.append(trans)
            timeStamps.append(timestamp[count])
        count += 1
    return pat, timeStamps, updatedDict


from PAMI._candidatePatterns import CandidatePatternsMixin


class PSGrowth(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Periodic-frequent pattern mining with the PS-growth algorithm.

    PS-growth [1]_ discovers the complete set of periodic-frequent patterns in a temporal database with a
    pattern-growth search whose tree nodes store period summaries instead of timestamp lists. A period summary
    is an interval of consecutive occurrences whose gaps are at most maxPer, kept with its first and last
    timestamp, its largest gap and its number of occurrences, which reduces the memory of the tree on long
    databases.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction: its timestamp (an int) followed by its items, all separated by ``sep``. A data frame has a
        column ``TS`` with the timestamps and a column ``Transactions`` with the items of each transaction, as a
        list or as a string joined by ``sep``. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or
        xlsx) is detected from its extension; any other extension is read as text.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions; a float, or a str with a decimal point, is
        multiplied by the number of transactions, and a str without a decimal point is read as an int.
    maxPer : int, float or str
        Maximum periodicity (maxPer), in the unit of the timestamps. An int is used as it is; a float, or a str with
        a decimal point, is multiplied by the largest timestamp (the time span, since periods are measured in
        timestamp units).
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file, and of the items of a string in the
        ``Transactions`` column of a data frame. It does not change the output: the keys of :meth:`getPatterns` are
        the items, each followed by a tab.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("PSGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         largest timestamp); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    PFPGrowth : Pattern growth over timestamp lists.
    PFPGrowthPlus : PF-growth with local periodicity pruning.

    Notes
    -----
    Let :math:`I` be a set of items. A temporal database :math:`TDB` is a list of transactions :math:`(ts, Y)`,
    in which :math:`ts` is a timestamp and :math:`Y \subseteq I`. Let :math:`TS^X = (ts_1, \ldots, ts_m)` be the ordered
    timestamps of the transactions that contain a pattern :math:`X \subseteq I`. The support of :math:`X` is
    :math:`sup(X) = m`. The periods of :math:`X` are :math:`ts_1 - ts_{ini}`, :math:`ts_k - ts_{k-1}` for
    :math:`1 < k \leq m`, and :math:`ts_{fin} - ts_m`, where :math:`ts_{ini} = 0` and :math:`ts_{fin}` is the largest
    timestamp of :math:`TDB`; the periodicity :math:`per(X)` is the largest period. :math:`X` is a periodic-frequent
    pattern if :math:`sup(X) \geq minSup` and :math:`per(X) \leq maxPer`. Since the support cannot increase and the
    periodicity cannot decrease when a pattern is extended, an infrequent or aperiodic pattern is never extended.

    In the running example (the timestamps 1, 2, 3, 4 and 6), :math:`TS^{butter} = (2, 3, 6)` has the periods 2, 1, 3
    and 0, so that butter is frequent at minSup = 3 but not periodic at maxPer = 2, whereas bread (periodicity 2), milk
    (periodicity 2) and {bread, milk} (support 4, periodicity 2) are periodic-frequent.

    A period summary of a list of timestamps is a tuple :math:`(ts_s, ts_e, p, c)` that stands for :math:`c`
    consecutive timestamps from :math:`ts_s` to :math:`ts_e` whose gaps are all at most maxPer, :math:`p` being
    the largest of these gaps. A PS-tree is a prefix tree whose tail node of every transaction stores the period
    summaries of the timestamps of the transactions that end there.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    PS-growth is the pattern growth of PF-growth in which every list of timestamps is replaced by its period
    summaries, so that a run of regular occurrences costs one tuple instead of one entry per transaction. The
    algorithm has the following steps.

    1. *Support and periodicity of the items.* One scan computes the support and the periodicity of every item;
       the items with support at least minSup and periodicity at most maxPer are ranked in descending order of
       support (ties in descending order of name).
    2. *Construction of the PS-tree.* The ranked items of every transaction are inserted as a path. The timestamp
       of the transaction is merged into the summaries of the tail node: it extends the last summary if its gap
       from :math:`ts_e` is at most maxPer, and it opens a new summary otherwise.
    3. *Pattern growth.* The items of a tree are processed in ascending order of support. For an item :math:`x`,
       the pattern :math:`\{x\} \cup S` is output, and the summaries of the nodes of :math:`x` are merged into the
       prefix paths, two intervals being fused when they overlap or their gap is at most maxPer. The support of an
       item :math:`y` of the conditional database is the sum of the counts of its merged summaries, and the
       periodicity test stops at the first start gap, inner gap or kept gap above maxPer. The items that fail
       minSup or maxPer are removed, since by the anti-monotonicity of support and periodicity none of their
       supersets is periodic-frequent, and the rest form the conditional tree.
    4. *Single paths.* When a conditional tree is a single path, every combination of its items, with the
       suffix, is output with the support of the first item of the path, without further recursion.
    5. *Removal of the item.* After :math:`x` has been mined, its nodes are removed and their summaries are
       merged into those of their parents.
    6. *Exact periodicity.* The merged summaries give the exact support, and a pattern passes maxPer on them
       exactly when it is periodic; however, when intervals of different branches overlap in time, the gap kept
       for the fused interval is only an upper bound of the periodicity. Therefore, deviating from [1]_, which
       reports the periodicity of the summaries, the code recomputes the periodicity of every output pattern from
       the intersection of the row sets of its items in the database.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2, :math:`ts_{fin} = 6`). The first
    scan keeps bread (support 5, periodicity 2) and milk (4, 2). The tree is the path bread, milk; the tail node
    bread holds the summary (3, 3, 0, 1) of the transaction at timestamp 3, and the tail node milk the single
    summary (1, 6, 2, 4) of the timestamps 1, 2, 4 and 6. Milk is output first; its conditional database is the
    single path (bread) with the summary (1, 6, 2, 4), so that (milk, bread) is output with support 4 and
    periodicity 2. Milk is removed, the summaries of bread fuse into (1, 6, 2, 5), and bread is output with
    support 5 and periodicity 2.

    References
    ----------
    .. [1] A. Anirudh, R. U. Kiran, P. K. Reddy and M. Kitsuregawa, "Memory efficient mining of periodic-frequent
       patterns in transactional databases," in *Proc. IEEE SSCI*, 2016, pp. 1-8.
       https://doi.org/10.1109/SSCI.2016.7849926

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.periodicFrequentPattern.basic.PSGrowth import PSGrowth
    >>> miner = PSGrowth(db, minSup=3, maxPer=2)
    >>> miner.mine()
    Periodic-Frequent patterns were generated successfully using PS-Growth algorithm
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread\t' [5, 2]
    'milk\t' [4, 2]
    'milk\tbread\t' [4, 2]

    >>> miner.getPatternsAsDataFrame().shape
    (3, 3)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.periodicFrequentPattern.basic.PSGrowth inputFile outputFile minSup maxPer [sep]
    """

    _startTime = float()
    _endTime = float()
    _minSup = str()
    _maxPer = str()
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
        super().__init__(iFile, minSup, maxPer, sep)

    def _convert(self, value, size=None) -> float:
        """
        To convert the given user specified value

        :param value: user specified value
        :return: converted value
        """
        # a count (minSup, minPS) is a proportion of the number of transactions, a time (maxPer, period)
        # of the largest timestamp: the caller passes that size
        if size is None:
            size = len(self._Database)
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (size * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (size * value)
            else:
                value = int(value)
        return value

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        :return: None
        """
        self._Database = []
        if isinstance(self._iFile, (str, _ab._pd.DataFrame)):
            if isinstance(self._iFile, str) and _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        self._Database.append(temp)
            else:
                try:
                    _dbIO.checkColumns(self._iFile, type(self).__name__, 'temporal', cells=True)
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                self._Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
        # a pattern is a set of items, so an item repeated within a transaction counts once
        self._Database = [[tr[0], *dict.fromkeys(tr[1:])] for tr in self._Database]

    def _OneLengthItems(self):
        """
        Storing the complete values of a database/input file into a database variable
        """
        data = {}
        # the periodicity of a pattern ends at the last timestamp of the database, not at the number of rows
        self._lno = max((int(tr[0]) for tr in self._Database), default=0)
        for tr in self._Database:
            for i in range(1, len(tr)):
                if tr[i] not in data:
                    data[tr[i]] = [int(tr[0]), int(tr[0]), 1]
                else:
                    data[tr[i]][0] = max(data[tr[i]][0], (int(tr[0]) - data[tr[i]][1]))
                    data[tr[i]][1] = int(tr[0])
                    data[tr[i]][2] += 1
        for key in data:
            data[key][0] = max(data[key][0], self._lno - data[key][1])
        self._minSup = self._convert(self._minSupInput)
        self._maxPer = self._convert(self._maxPerInput, self._lno)
        self._recordCandidates((item,) for item in data)
        data = {k: [v[2], v[0]] for k, v in data.items() if v[0] <= self._maxPer and v[2] >= self._minSup}
        genList = [k for k, v in sorted(data.items(), key=lambda x: (x[1][0], x[0]), reverse=True)]
        self._rank = dict([(index, item) for (item, index) in enumerate(genList)])
        return data, genList

    def _buildTree(self, info, sampleDict) -> _Tree:
        """
        it takes the Databases and support of each item and construct the main tree with setting root node as null

        :param info: it represents the support of each item
        :type info: dictionary
        :param sampleDict: One length periodic-frequent patterns in a dictionary
        :type sampleDict: dict
        :return: Returns the root node of the tree
        """
        rootNode = _Tree(self._minSup, self._maxPer, self._lno, self._pfList)
        rootNode.info = info.copy()
        k = 0
        for line in self._Database:
            k += 1
            tr = line
            list2 = [int(tr[0])]
            for i in range(1, len(tr)):
                if tr[i] in sampleDict:
                    list2.append(self._rank[tr[i]])
            if len(list2) >= 2:
                basket = list2[1:]
                basket.sort()
                list2[1:] = basket[0:]
                rootNode.addTransaction(list2[1:], list2[0])
        return rootNode

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self) -> None:
        """Mine the complete set of periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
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
        self._startTime = _ab._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minSup is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        OneLengthPeriodicItems, self._pfList = self._OneLengthItems()
        info = {self._rank[k]: v for k, v in OneLengthPeriodicItems.items()}
        Tree = self._buildTree(info, OneLengthPeriodicItems)
        Tree._store = self._candidateStore()
        patterns = Tree.generatePatterns([])
        # The period summaries give the exact support, and a pattern passes maxPer on them exactly when it is
        # periodic, but the largest gap that they keep for intervals of different branches that overlap in time is
        # only an upper bound of the periodicity. The periodicity of a reported pattern is therefore computed from
        # the timestamps of its transactions.
        rows = {}
        for row, tr in enumerate(self._Database):
            for item in tr[1:]:
                if item in OneLengthPeriodicItems:
                    rows.setdefault(item, set()).add(row)
        self._finalPatterns = {}
        for i in patterns:
            sample = str()
            for k in i[0]:
                sample = sample + k + "\t"
            self._finalPatterns[sample] = [i[1][0], self._periodicity(i[0], rows)]
        self._endTime = _ab._time.time()
        self._memoryUSS = float()
        self._memoryRSS = float()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Periodic-Frequent patterns were generated successfully using PS-Growth algorithm ")

    def _periodicity(self, pattern, rows) -> int:
        """
        Periodicity of a pattern, computed from the timestamps of the transactions that contain it

        :param pattern: items of the pattern
        :param rows: the rows of the database that contain each item
        :return: the largest period of the pattern
        """
        sets = sorted((rows[item] for item in pattern), key=len)
        common = set.intersection(*sets)
        stamps = sorted(int(self._Database[row][0]) for row in common)
        return max(b - a for a, b in zip([0] + stamps, stamps + [self._lno]))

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
        """Return the periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the key of :meth:`getPatterns` without its trailing tab) and ``Support``,
            ``Periodicity``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Periodicity`` (int) -- largest period of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.rstrip('\t'), b[0], b[1]])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])
        return dataFrame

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
        self._oFile = outFile
        writer = open(self._oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s1 = x + ":" + str(y[0]) + ":" + str(y[1])
            #s1 = x.replace(' ', '\t').strip() + ":" + str(y[0]) + ":" + str(y[1])
            writer.write("%s \n" % s1)

    def getPatterns(self) -> dict:
        """Return the periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, each followed by a tab) to the list ``[support, periodicity]`` of the pattern (list of int).
        """
        return self._finalPatterns

    def printResults(self)-> None:
        """Print the number of periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = PSGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = PSGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.periodicFrequentPattern.basic.PSGrowth inputFile outputFile minSup maxPer [sep]")
        _ab._sys.exit(1)
