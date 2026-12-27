"""PPPGrowth: partial periodic pattern mining in temporal databases.

The algorithm is implemented by the class :class:`PPPGrowth`.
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


from PAMI.partialPeriodicPattern.basic import abstract as _abstract
from typing import List, Dict, Tuple, Set, Union, Any, Iterable, Generator
import validators as _validators
from urllib.request import urlopen as _urlopen
import sys as _sys
import pandas as pd
import numpy as np
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters

class _Node(object):
    """
    A class used to represent the node of frequentPatternTree

    :**Attributes**:    - **item** (*int or None*) -- *Storing item of a node.*
                        - **timeStamps** (*list*) -- *To maintain the timestamps of a database at the end of the branch.*
                        - **parent** (*list*) -- *To maintain the parent of every node.*
                        - **children** (*list*) -- *To maintain the children of a node.*

    :**Methods**:    -**addChild(itemName)** -- *Storing the children to their respective parent nodes.*
    """

    def __init__(self, item, locations, parent=None):
        self.item = item
        self.locations = locations
        self.parent = parent
        self.children = {}

    def addChild(self, item, locations):
        """
        This method takes an item and locations as input, adds a new child node
        if the item does not already exist among the current node's children, or
        updates the locations of the existing child node if the item is already present.

        :param item: Represents the distinct item to be added as a child node.
        :type item: Any
        :param locations: Represents the locations associated with the item.
        :type locations: list
        :return: The child node associated with the item.
        :rtype: _Node
        """
        if item not in self.children:
            self.children[item] = _Node(item, locations, self)
        else:
            self.children[item].locations = locations + self.children[item].locations
            
        return self.children[item]

    def traverse(self):
        """
        This method constructs a transaction by traversing from the current node to the root node, collecting items along the way.

        :return: A tuple containing the transaction and the locations associated with the current node.
        :rtype: tuple(list, Any)
        """
        transaction = []
        locs = self.locations
        node = self.parent
        while node.parent is not None:
            transaction.append(node.item)
            node = node.parent
        return transaction[::-1], locs


from PAMI._candidatePatterns import CandidatePatternsMixin


class PPPGrowth(CandidatePatternsMixin, _abstract._partialPeriodicPatterns):
    r"""Partial periodic pattern mining with the 3P-growth algorithm.

    3P-growth [1]_ discovers the complete set of partial periodic patterns in a temporal database: the patterns
    that recur at least minPS times with an inter-arrival time of at most ``maxPer``, even if they are not periodic
    over the whole database. It stores the transactions in a prefix tree whose nodes keep timestamps and grows the
    patterns from conditional trees, as PF-growth does for periodic-frequent patterns.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction: its timestamp (an int) followed by its items, all separated by ``sep``. A data frame has a
        column ``TS`` with the timestamps and a column ``Transactions`` with the items of each transaction, as a
        list or as a string joined by ``sep``. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or
        xlsx) is detected from its extension; any other extension is read as text.
    minPS : int, float or str
        Minimum periodic support (minPS): the least number of inter-arrival times of the pattern that are at most
        ``maxPer``. An int is a count; a float, or a str with a decimal point, is multiplied by the number of
        transactions, and a str without a decimal point is read as an int.
    maxPer : int, float or str
        Maximum inter-arrival time (period) of a periodic occurrence, in the unit of the timestamps. An int is used
        as it is; a float, or a str with a decimal point, is multiplied by the largest timestamp.
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file, and of the items of a string in the
        ``Transactions`` column of a data frame. It does not change the output: the keys of :meth:`getPatterns` are
        the items joined by a tab.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("PPPGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         largest timestamp); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``period`` (use ``maxPer``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    PPP_ECLAT : Depth-first search over timestamp sets.
    GThreePGrowth : 3P-growth with a relative periodic support.
    parallel3PGrowth : 3P-growth on Apache Spark.

    Notes
    -----
    Let :math:`I` be a set of items and let a temporal database :math:`TDB` be a list of transactions
    :math:`(ts, Y)` with a timestamp :math:`ts` and :math:`Y \subseteq I`. Let :math:`TS^X = (ts_1, \ldots, ts_m)` be the
    ordered timestamps of the transactions that contain a pattern :math:`X`. The inter-arrival times of :math:`X` are
    :math:`iat_k = ts_{k+1} - ts_k` for :math:`1 \leq k < m`, and the periodic support of :math:`X` is
    :math:`PS(X) = |\{k : iat_k \leq maxPer\}|`, the number of periodic occurrences. :math:`X` is a partial periodic
    pattern if :math:`PS(X) \geq minPS`. Unlike the periodicity of a periodic-frequent pattern, a long gap only costs one
    periodic occurrence instead of disqualifying the pattern, and the gaps before the first and after the last
    occurrence are not counted. The periodic support is anti-monotone, so that a pattern whose periodic support is below
    minPS is never extended.

    In the running example (timestamps 1, 2, 3, 4 and 6) with period = 2, bread has the inter-arrival times 1, 1, 1 and 2
    (:math:`PS = 4`), milk has 1, 2 and 2 (:math:`PS = 3`), butter has 1 and 3 (:math:`PS = 1`), and {bread, milk} has
    :math:`PS = 3`.

    A 3P-tree (partial periodic pattern tree) is a prefix tree whose root is empty and whose every other node
    stores an item and a list of timestamps. The conditional database of a pattern :math:`X` is the multiset of the
    transactions that contain :math:`X`, restricted to the items that precede the items of :math:`X` in the order of
    the tree, each with its timestamp. A candidate is a pattern whose periodic support the algorithm computes and
    compares with minPS.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    3P-growth partitions the search space by suffix items, as FP-growth does, but keeps timestamps instead of
    counts in its tree, so that the periodic support of every extension is computed from the timestamps of a
    conditional database without a further scan of the input. The algorithm has the following steps.

    1. *Timestamps of the items.* One scan of the database records the timestamp list of every item, from which its
       periodic support is computed. Since the periodic support is anti-monotone, the items whose periodic support is
       below minPS are removed, and every remaining item is output as a pattern.
    2. *Construction of the 3P-tree.* Every transaction, reduced to the remaining items and sorted in descending
       order of support (ties broken by the item name), is inserted as a path from the root, and a table maps every
       item to its nodes. Every node stores the timestamps of all the transactions whose path passes through it, so
       that the timestamp list of a node is that of the pattern formed by the items on its path; unlike the trees of
       :class:`GThreePGrowth` and :class:`Max3PGrowth`, which keep the timestamps only in the last node of every
       transaction, no timestamps are pushed to a parent when a node is processed.
    3. *Pattern growth.* For every item :math:`x` of the tree of a pattern :math:`P` (initially empty), the prefix
       paths of the nodes of :math:`x`, each with the timestamps of its node, form the conditional database of
       :math:`P \cup \{x\}`. The concatenated timestamps of the paths that contain an item :math:`y` are
       :math:`TS^{P \cup \{x, y\}}`, so that :math:`PS(P \cup \{x, y\})` is computed from them. Every :math:`y` with
       :math:`PS(P \cup \{x, y\}) \geq minPS` yields a pattern; the other items are removed, since no superset of a
       pattern below minPS reaches minPS.
    4. *Recursion.* The paths of the conditional database, reduced to the kept items and sorted in descending order
       of their number of timestamps, form the conditional tree of :math:`P \cup \{x\}`, which is mined in the same
       way. A branch ends when its conditional database has no item that reaches minPS.
    5. *Output.* The items of every pattern are joined by a tab in the order in which they were added, and
       :meth:`getPatterns` returns each pattern with its periodic support.

    *Invariant.* The timestamp list of every node of a (conditional) tree is the list of the timestamps of the
    transactions of its conditional database that contain the items of its path. Since the conditional database of
    :math:`P \cup \{x\}` holds only the items that precede :math:`x` on the paths of the tree, the branches of two
    items of a tree produce disjoint sets of patterns, which implies that every pattern is produced exactly once.

    *Running example* (the database of the Examples, minPS = 2, maxPer = 2). The first scan gives the timestamp
    lists bread (1, 2, 3, 4, 6) with :math:`PS = 4`, milk (1, 2, 4, 6) with :math:`PS = 3`, butter (2, 3, 6) with
    :math:`PS = 1` and jam (4) with :math:`PS = 0`, so butter and jam are removed. The tree is the single path
    bread, milk, whose nodes store (1, 2, 3, 4, 6) and (1, 2, 4, 6). The conditional database of bread is empty,
    and that of milk is {(bread): (1, 2, 4, 6)}, in which bread has the inter-arrival times 1, 2 and 2, which yields
    (milk, bread) with periodic support 3. The conditional tree of milk has no further extension, so that three
    patterns are found. :meth:`getNumberOfCandidates` returns 5: the four items of the first scan and
    (milk, bread).

    References
    ----------
    .. [1] R. U. Kiran, H. Shang, M. Toyoda and M. Kitsuregawa, "Discovering partial periodic itemsets in temporal
       databases," in *Proc. SSDBM*, 2017, article 30, pp. 1-6. https://doi.org/10.1145/3085504.3085535

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.partialPeriodicPattern.basic.PPPGrowth import PPPGrowth
    >>> miner = PPPGrowth(db, minPS=2, maxPer=2)
    >>> miner.mine()
    Partial Periodic Patterns were generated successfully using 3PGrowth algorithm
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread' 4
    'milk' 3
    'milk\tbread' 3

    The values are periodic supports. The data frame has the columns ``Patterns`` and ``Periodicity``; the latter
    holds the periodic support:

    >>> miner.getPatternsAsDataFrame().shape
    (3, 2)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.partialPeriodicPattern.basic.PPPGrowth inputFile outputFile minPS maxPer [sep]
    """
    _minPS = float()
    _period = float()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = 0
    #_maxTS = None

    @_renamedParameters('period')
    def __init__(self, iFile, minPS, maxPer, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        self._rankdup = {}
        super().__init__(iFile, minPS, maxPer, sep)

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        :return: None
        """
        self._Database = []
        if isinstance(self._iFile, (str, pd.DataFrame)):
            if isinstance(self._iFile, str) and _validators.url(self._iFile):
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


    def _convert(self, value: Union[int, float, str], size=None) -> Union[int, float]:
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
        # a float is a fraction of the number of transactions (rows), not of the last timestamp
        if type(value) is float:
            value = (size * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (size * value)
            else:
                value = int(value)
        return value


    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self) -> None:
        """Mine the complete set of partial periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """

        self._resetCandidatePatterns()
        self.mine()

    def _getPerSup(self, arr):
        if len(arr) < 2:
            return 0
        sorted_arr = sorted(arr)
        count = 0
        for i in range(1, len(sorted_arr)):
            if sorted_arr[i] - sorted_arr[i-1] <= self._period:
                count += 1
        return count
    

    def _construct(self, items, data):

        """
        This method filters the items based on the minimum support (minSup) and
        maximum period (maxPer). It then constructs a tree structure from the
        filtered items and data.

        :param items: A dictionary where keys are items and values are lists of timestamps.
        :type items: dict
        :param data: The dataset used to construct the tree, where each entry is a list with
                     an index followed by items.
        :type data: list of lists
        :param minSup: The minimum support threshold.
        :type minSup: int
        :param maxPer: The maximum period threshold.
        :type maxPer: int or float
        :param maxTS: The maximum timestamp.
        :type maxTS: int or float
        :param patterns: A dictionary to store the patterns discovered during the construction.
        :type patterns: dict
        :return: A tuple containing the root node of the constructed tree and a dictionary
                 of item nodes.
        :rtype: tuple(_Node, dict)
        """


        # the first scan computes the periodic support of every item of the database: each is a candidate
        self._recordCandidates((item,) for item in items)
        items = {k: v for k, v in items.items() if self._getPerSup(v) >= self._minPS}

        #tested ok
        for item, ts in items.items():
            self._finalPatterns[tuple([item])] = self._getPerSup(ts)

        root = _Node([], None, None)
        itemNodes = {}
        for line in data:
            currNode = root
            index = int(line[0])
            line = line[1:]
            # items of equal support are ordered by name: every transaction must use the same order of items
            line = sorted([item for item in line if item in items], key = lambda x: (len(items[x]), x), reverse = True)
            for item in line:
                currNode = currNode.addChild(item, [index])   # heavy
                if item in itemNodes:
                    itemNodes[item].add(currNode)
                else:
                    itemNodes[item] = set([currNode])

        return root, itemNodes

    
    def _recursive(self, root, itemNode):
        """
        This method recursively constructs a pattern tree from the given root node,
        filtering items based on the minimum support (minSup) and maximum period (maxPer).
        It updates the patterns dictionary with the discovered patterns.

        :param root: The current root node of the pattern tree.
        :type root: _Node
        :param itemNode: A dictionary where keys are items and values are sets of nodes
                         associated with those items.
        :type itemNode: dict
        :param minSup: The minimum support threshold.
        :type minSup: int
        :param maxPer: The maximum period threshold.
        :type maxPer: int or float
        :param patterns: A dictionary to store the patterns discovered during the recursion.
        :type patterns: dict
        :param maxTS: The maximum timestamp.
        :type maxTS: int or float
        """

        for item in itemNode:
            newRoot = _Node(root.item + [item], None, None)

            itemLocs = {}
            transactions = {}
            for node in itemNode[item]:
                transaction, locs = node.traverse()
                if len(transaction) < 1:
                    continue
                # transactions.append((transaction, locs))
                if tuple(transaction) in transactions:
                    transactions[tuple(transaction)].extend(locs)
                else:
                    transactions[tuple(transaction)] = locs

                for item in transaction:
                    if item in itemLocs:
                        itemLocs[item] += locs
                    else:
                        itemLocs[item] = list(locs)

            # Precompute getMaxPer results for itemLocs
            # maxPerResults = {item: self._getMaxPer(itemLocs[item], maxTS) for item in itemLocs if len(itemLocs[item]) >= minSup}
            maxPerResults = {item: self._getPerSup(itemLocs[item]) for item in itemLocs}
            # the periodic support of every item of the conditional database is computed and tested: each is a
            # candidate newRoot.item + [item]
            store = self._candidatePatterns
            store.count += len(maxPerResults)
            if store.patterns is not None:
                for y in maxPerResults:
                    store.patterns.setdefault(tuple(newRoot.item + [y]), None)

            # Filter itemLocs based on minSup and maxPer
            itemLocs = {k: len(v) for k, v in itemLocs.items() if maxPerResults[k] >= self._minPS}

            # Iterate over filtered itemLocs
            for item in itemLocs:
                self._finalPatterns[tuple(newRoot.item + [item])] = maxPerResults[item]
            
            if not itemLocs:
                continue

            newItemNodes = {}

            for transaction, locs in transactions.items():
                transaction = sorted([item for item in transaction if item in itemLocs], key = lambda x: itemLocs[x], reverse = True)
                if len(transaction) < 1:
                    continue
                currNode = newRoot
                for item in transaction:
                    currNode = currNode.addChild(item, locs)
                    if item in newItemNodes:
                        newItemNodes[item].add(currNode)
                    else:
                        newItemNodes[item] = set([currNode])

            self._recursive(newRoot, newItemNodes)


    def mine(self) -> None:
        """Mine the complete set of partial periodic patterns from the input database.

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
        self._startTime = _abstract._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minPS is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()

        self._maxTS = 0
        items = {}
        for line in self._Database:
            index = int(line[0])
            self._maxTS = max(self._maxTS, index)
            for item in line[1:]:
                if item not in items:
                    items[item] = []
                items[item].append(index)

        # convert from the user's inputs, so that a second mine() gives the same result
        if not hasattr(self, '_minPSInput'):
            self._minPSInput, self._periodInput = self._minPS, self._period
        self._minPS = self._convert(self._minPSInput)
        self._period = self._convert(self._periodInput, self._maxTS)
        self._finalPatterns = {}

        root, itemNodes = self._construct(items, self._Database)
        self._recursive(root, itemNodes)

        newPattern = {}
        for k, v in self._finalPatterns.items():
            newPattern["\t".join([str(x) for x in k])] = v

        self._finalPatterns = newPattern


        self._endTime = _abstract._time.time()
        process = _abstract._psutil.Process(_abstract._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Partial Periodic Patterns were generated successfully using 3PGrowth algorithm ")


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

    def getPatternsAsDataFrame(self) -> _abstract._pd.DataFrame:
        """Return the partial periodic patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the key of :meth:`getPatterns`) and ``periodicSupport``:

            * ``periodicSupport`` (int) -- periodic support of the pattern
        """

        # dataFrame = {}
        # data = []
        # for a, b in self._finalPatterns.items():
        #     data.append([a.replace('\t', ' '), b])
        #     dataFrame = _abstract._pd.DataFrame(data, columns=['Patterns', 'periodicSupport'])
        # return dataFrame
        #dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a, b])
        dataFrame = pd.DataFrame(data, columns=['Patterns', 'periodicSupport'])
        return dataFrame

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the partial periodic patterns to a file.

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

    def getPatterns(self) -> Dict[str, int]:
        """Return the partial periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the periodic support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of partial periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Partial Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_sys.argv) == 5 or len(_sys.argv) == 6:
        if len(_sys.argv) == 6:
            _ap = PPPGrowth(_sys.argv[1], _sys.argv[3], _sys.argv[4], _sys.argv[5])
        if len(_sys.argv) == 5:
            _ap = PPPGrowth(_sys.argv[1], _sys.argv[3], _sys.argv[4])
        _ap.mine()
        print("Total number of Partial Periodic Patterns:", len(_ap.getPatterns()))
        _ap.save(_sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.partialPeriodicPattern.basic.PPPGrowth inputFile outputFile minPS maxPer [sep]")
        _sys.exit(1)
