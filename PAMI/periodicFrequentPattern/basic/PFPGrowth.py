"""PFPGrowth: periodic-frequent pattern mining in temporal databases.

The algorithm is implemented by the class :class:`PFPGrowth`.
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
from typing import Dict, Tuple
import pandas as pd
from deprecated import deprecated
import numpy as np
from PAMI import _databaseIO as _dbIO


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
            self.children[item] = _Node(item, list(locations), self)
        else:
            self.children[item].locations.extend(locations)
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


class PFPGrowth(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Periodic-frequent pattern mining with the PF-growth algorithm.

    PF-growth [1]_ discovers the complete set of periodic-frequent patterns in a temporal database, i.e., the patterns
    that occur in at least minSup transactions and whose largest gap between consecutive occurrences is at most
    maxPer. It compresses the periodic-frequent items of every transaction into a prefix tree, the periodic-frequent
    tree (PF-tree), whose nodes keep the timestamps of the transactions, and grows the patterns recursively from the
    conditional trees of the items without generating candidates.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("PFPGrowth", ...)``, which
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
    PFPGrowthPlus : PF-growth with local periodicity pruning.
    PSGrowth : Pattern growth over period summaries.
    PFECLAT : Depth-first search over timestamp lists.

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

    A PF-tree is a prefix tree whose root is empty and whose every other node stores an item and the list of the
    timestamps of the transactions whose sorted periodic-frequent items begin with the path from the root to the
    node. The conditional database of an item :math:`x` with respect to a suffix :math:`S` is the multiset of the
    prefix paths of the nodes of :math:`x` in the tree of :math:`S`, each with the timestamps of its node.
    :math:`ts_{fin}` is the largest timestamp of the input.

    The program was written by P. Likhitha and revised by Tarun Sreepada under the supervision of Professor Rage
    Uday Kiran.

    How it works
    ------------
    PF-growth partitions the search space by suffix: every pattern is grown from the conditional database of its
    last item, so that the support and the periodicity of an extension are computed from timestamp lists that are
    collected from the tree instead of from the database. The algorithm has the following steps.

    1. *Timestamps of the items.* One scan of the database collects the list of timestamps of every item; the items
       whose support is below minSup or whose periodicity exceeds maxPer are removed, and the remaining items are
       output as periodic-frequent patterns of length one.
    2. *Construction of the PF-tree.* The periodic-frequent items of every transaction are sorted in descending
       order of support (ties in descending order of name) and inserted as a path from the root. Unlike the
       PF-tree of [1]_, which keeps the timestamps only in the last node of a path, this implementation appends
       the timestamp of the transaction to every node of the path, so that the list of a node is already the
       list of the transactions that contain its prefix path. A header table lists the nodes of every item.
    3. *Pattern growth.* For every item :math:`x` of the tree of a suffix :math:`S`, the prefix paths of the nodes
       of :math:`x` form the conditional database of :math:`\{x\} \cup S`, in which identical paths are merged and
       their timestamps concatenated. The timestamps collected for an item :math:`y` of these paths are
       :math:`TS^{\{y, x\} \cup S}`, so that the support and periodicity of the extension are exact. The items
       with fewer than minSup timestamps, or whose periodicity exceeds maxPer, are removed, since by the
       anti-monotonicity of support and periodicity no superset of an infrequent or aperiodic pattern is
       periodic-frequent. The remaining items are output and, sorted by descending local support, form the
       conditional tree, which is mined recursively.
    4. *Termination.* A branch ends when no item of a conditional database is periodic-frequent. The patterns are
       decoded into item names joined by a tab and returned by :meth:`getPatterns`.

    *Invariant.* In every (conditional) tree, the timestamp list of a node equals the set of timestamps of the
    transactions of the conditional database that contain the path from the root to the node; since a
    conditional tree of :math:`\{x\} \cup S` holds only items that precede :math:`x` in the order of the tree of
    :math:`S`, every periodic-frequent pattern is generated exactly once.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2, :math:`ts_{fin} = 6`). The first
    scan gives bread (support 5, periodicity 2), milk (4, 2), butter (3, 3) and jam (1, 4), so that butter and
    jam are removed. The PF-tree is the single path bread:{1, 2, 3, 4, 6}, milk:{1, 2, 4, 6}. The node of bread
    has an empty prefix path, whereas the conditional database of milk is {(bread):{1, 2, 4, 6}}, in which bread
    has the support 4 and the periods 1, 1, 2, 2 and 0; hence (milk, bread) is periodic-frequent with
    periodicity 2, and its conditional tree yields no further pattern. Three patterns are found.

    References
    ----------
    .. [1] S. K. Tanbeer, C. F. Ahmed, B.-S. Jeong and Y.-K. Lee, "Discovering periodic-frequent patterns in
       transactional databases," in *Proc. PAKDD*, LNCS, 2009, pp. 242-253.
       https://doi.org/10.1007/978-3-642-01307-2_24

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth
    >>> miner = PFPGrowth(db, minSup=3, maxPer=2)
    >>> miner.mine()
    Periodic Frequent patterns were generated successfully using PFPGrowth algorithm
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread' [5, 2]
    'milk' [4, 2]
    'milk\tbread' [4, 2]

    The keys are str (the items joined by a tab) and the values are lists ``[support, periodicity]``. Butter is
    frequent but not periodic, so it is not reported. The patterns can also be written to a file, or returned as a
    data frame with the columns ``Patterns``, ``Support`` and ``Periodicity``:

    >>> miner.save("periodicFrequentPatterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (3, 3)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.periodicFrequentPattern.basic.PFPGrowth inputFile outputFile minSup maxPer [sep]
    """
    _startTime = float()
    _endTime = float()
    _minSup = str()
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
        self._rankedUp = {}
        super().__init__(iFile, minSup, maxPer, sep)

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

    def _convert(self, value, size=None) -> int:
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

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def _getMaxPer(self, arr, maxTS):
        """
        This method appends `0` and `maxTS` to the input array, sorts the array,
        and then computes the differences between consecutive elements.

        :param arr: The input array of elements.
        :type arr: numpy.ndarray
        :param maxTS: The maximum timestamp to be appended to the array.
        :type maxTS: int or float
        :return: None
        """
        arr = np.append(arr, [0, maxTS])
        arr = np.sort(arr)
        arr = np.diff(arr)

        return int(np.max(arr))

    def _construct(self, items, data, minSup, maxPer, maxTS, patterns):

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

        # maxPerItems = {k: self.getMaxPer(v, maxTS) for k, v in items.items() if len(v) >= minSup}

        self._recordCandidates((item,) for item in items)
        items = {k: v for k, v in items.items() if len(v) >= minSup and self._getMaxPer(v, maxTS) <= maxPer}

        #tested ok
        for item, ts in items.items():
            # pat = "\t".join(item)
            # self.patCount += 1
            # patterns[pat] = (len(ts), self.getMaxPer(ts, maxTS))
            patterns[tuple([item])] = [len(ts), self._getMaxPer(ts, maxTS)]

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


    def _recursive(self, root, itemNode, minSup, maxPer, patterns, maxTS):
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

            # the support of every item of the conditional database is computed: each is a candidate
            store = self._candidatePatterns
            store.count += len(itemLocs)
            if store.patterns is not None:
                for y in itemLocs:
                    store.patterns.setdefault(tuple(newRoot.item + [y]), None)
            # Precompute getMaxPer results for itemLocs
            maxPerResults = {item: self._getMaxPer(itemLocs[item], maxTS) for item in itemLocs if len(itemLocs[item]) >= minSup}

            # Filter itemLocs based on minSup and maxPer
            itemLocs = {k: len(v) for k, v in itemLocs.items() if k in maxPerResults and maxPerResults[k] <= maxPer}

            # Iterate over filtered itemLocs
            for item in itemLocs:
                # pat = "\t".join([str(x) for x in newRoot.item + [item]])
                # self.patCount += 1
                # patterns[pat] = [itemLocs[item], maxPerResults[item]]
                patterns[tuple(newRoot.item + [item])] = [itemLocs[item], maxPerResults[item]]
            
            if not itemLocs:
                continue

            newItemNodes = {}

            for transaction, locs in transactions.items():
                transaction = sorted([item for item in transaction if item in itemLocs], key=lambda x: (-itemLocs[x], x))
                if len(transaction) < 1:
                    continue
                currNode = newRoot
                for item in transaction:
                    currNode = currNode.addChild(item, locs)
                    if item in newItemNodes:
                        newItemNodes[item].add(currNode)
                    else:
                        newItemNodes[item] = set([currNode])

            self._recursive(newRoot, newItemNodes, minSup, maxPer, patterns, maxTS)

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
        # Mining uses tuple keys; discard the previous run's serialized keys.
        self._finalPatterns = {}
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minSup is None:
            raise Exception("Please enter the Minimum Support")
        if self._maxPer is None:
            raise Exception("Please enter the Maximum Periodicity")
        if self._sep is None:
            raise Exception("Default separator is tab space, please enter the separator if you have different separator in the input file")

        self._creatingItemSets()
        # the periodicity of a pattern ends at the last timestamp of the database, not at the number of rows
        self._lno = max((int(line[0]) for line in self._Database if line), default=0)
        self._minSup = self._convert(self._minSupInput)
        self._maxPer = self._convert(self._maxPerInput, self._lno)

        items = {}

        # tested ok
        for line in self._Database:
            index = int(line[0])
            for item in line[1:]:
                if item not in items:
                    items[item] = []
                items[item].append(index)

        root, itemNodes = self._construct(items, self._Database, self._minSup, self._maxPer, self._lno, self._finalPatterns)

        self._recursive(root, itemNodes, self._minSup, self._maxPer, self._finalPatterns, self._lno)

        newPattern = {}
        for k, v in self._finalPatterns.items():
            newPattern["\t".join([str(x) for x in k])] = v

        self._finalPatterns = newPattern
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Periodic Frequent patterns were generated successfully using PFPGrowth algorithm ")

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
            Columns ``Patterns`` (str, the key of :meth:`getPatterns`) and ``Support``, ``Periodicity``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Periodicity`` (int) -- largest period of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a, b[0], b[1]])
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

    def getPatterns(self) -> Dict[str, Tuple[int, int]]:
        """Return the periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the list ``[support, periodicity]`` of the pattern (list of int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = PFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = PFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.periodicFrequentPattern.basic.PFPGrowth inputFile outputFile minSup maxPer [sep]")
        _ab._sys.exit(1)
