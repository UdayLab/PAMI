"""HDSHUIM: spatial high utility pattern mining in high-dimensional spatiotemporal utility databases.

The algorithm is implemented by the class :class:`HDSHUIM`.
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

from PAMI.highUtilitySpatialPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO

class _Element:
    """
    A class represents an Element of a utility list as used by the HDSHUIM algorithm.

    :Attributes:

        ts : int
            keep tact of transaction id
        snu : int
            Spatial non-closed itemSet utility
        remainingUtility : int
            Spatial non-closed remaining utility
        pu : int
            prefix utility
        prevPos: int
            position of previous item in the list
    """

    def __init__(self, ts: int, snu: int, remainingUtility: int, pu: int, prevPos: int) -> None:
        self.ts = ts
        self.snu = snu
        self.remainingUtility = remainingUtility
        self.pu = pu
        self.prevPos = prevPos


class _CUList:
    """
        A class represents a UtilityList as used by the HDSHUIM algorithm.

    :Attributes:

        item: int
            item 
        sumSnu: long
            the sum of item utilities
        sumRemainingUtility: long
            the sum of remaining utilities
        sumCu : long
            the sum of closed utilities
        sumCru: long
            the sum of closed remaining utilities
        sumCpu: long
            the sum of closed prefix utilities
        elements: list
            the list of elements 

    :Methods:

        addElement(element)
            Method to add an element to this utility list and update the sums at the same time.

    """

    def __init__(self, item: str) -> None:
        self.item = item
        self.sumSnu = 0
        self.sumRemainingUtility = 0
        self.sumCu = 0
        self.sumCru = 0
        self.sumCpu = 0
        self.elements = []

    def addElements(self, element: _Element) -> None:
        """
        A method to add new element to CUList

        :param element: element to be added to CUList
        :type element: Element
        :return: None
        """
        self.sumSnu += element.snu
        self.sumRemainingUtility += element.remainingUtility
        self.elements.append(element)


class _Pair:
    """
    A class represent an item and its utility in a transaction
    """

    def __init__(self) -> None:
        self.item = 0
        self.utility = 0


from PAMI._candidatePatterns import CandidatePatternsMixin


class HDSHUIM(CandidatePatternsMixin, _ab._utilityPatterns):
    r"""Spatial high utility pattern mining with the HDSHUI-miner algorithm.

    HDSHUI-miner (High-Dimensional Spatial High Utility Itemset miner) [1]_ discovers the complete set of spatial
    high utility itemsets (SHUIs) in a spatiotemporal utility database with many items. Instead of projected
    databases it uses compact utility lists (CULs), as HMiner does, and it bounds the search with the probable
    maximum utility (PMU), which it computes from the neighbourhood file, so that the input needs no ``pmus``
    section. Extensions are restricted to the common neighbours of the items of a prefix.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input spatiotemporal utility database: the name of a file, or a pandas DataFrame. Each line of a text file is
        one transaction of the form ``items:transactionUtility:utilities``, in which ``items`` and ``utilities`` are
        lists separated by ``sep`` and ``transactionUtility`` is the sum of the utilities of the transaction, e.g.
        ``bread milk:5:3 2`` for ``sep=' '``. A fourth section (``pmus``) is allowed and ignored. Files in the parquet,
        feather, json, jsonl and xlsx formats are converted to lines of this form, and the format is detected from the
        extension. The columns ``Transactions``, ``UtilitySum`` and ``Utilities`` (and ``PMUs``, which is ignored) of a
        DataFrame are looked up by their names, whereas a DataFrame whose value columns have other names is read by
        position, in the order of the sections of a line.
    nFile : str or os.PathLike
        Neighbourhood file: each line lists an item followed by its neighbours, separated by ``sep``, e.g. ``bread
        milk butter jam``. An item without a line has no neighbours.
    minUtil : int or float
        Minimum utility (minUtil), compared with the sum of the utilities of a pattern; it is used as given, so that
        it must be a number.
    sep : str, default='\t'
        Separator of the items and of the utilities in a line of the input files.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("HDSHUIM", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
       - ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``item<sep>neighbour<sep>...``.
       - ``minUtil``: a number greater than 0 (a utility).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    SHUIM : Spatial high utility itemsets with projected databases.
    TKSHUIM : The k spatial itemsets of highest utility.
    HMiner : Compact utility lists without a spatial constraint.

    Notes
    -----
    Let :math:`I` be a set of items and let a utility database :math:`UDB` be a list of transactions. Every
    transaction :math:`T \subseteq I` stores, for each item :math:`i \in T`, a positive utility :math:`u(i, T)`, such as
    the quantity of the item multiplied by its unit price. The utility of an itemset :math:`X \subseteq T` in :math:`T`
    is :math:`u(X, T) = \sum_{i \in X} u(i, T)`, and the utility of :math:`X` in the database is
    :math:`u(X) = \sum_{T \in UDB,\, X \subseteq T} u(X, T)`. The transaction utility of :math:`T` is
    :math:`tu(T) = \sum_{i \in T} u(i, T)`, and the transaction-weighted utility (TWU) of :math:`X` is
    :math:`TWU(X) = \sum_{T \in UDB,\, X \subseteq T} tu(T)`. An itemset :math:`X` is a high utility itemset (HUI) if
    :math:`u(X) \geq minUtil`, where minUtil is the user-specified minimum utility. Utility is neither monotone nor
    anti-monotone, so that a superset of a low-utility itemset may be a HUI. However,
    :math:`u(Y) \leq TWU(Y) \leq TWU(X)` for every :math:`Y \supseteq X`, which implies that no superset of an itemset
    whose TWU is below minUtil is a HUI (the transaction-weighted downward-closure property).

    A neighbourhood file assigns to every item :math:`i` a set of neighbours :math:`N(i)`, for example the
    items whose locations lie within a user-specified maximum distance (maxDist) of the location of :math:`i`. An itemset
    :math:`X` is spatial if every two items of :math:`X` are neighbours, and a spatial itemset is a spatial high utility
    itemset (SHUI) if :math:`u(X) \geq minUtil`. The probable maximum utility of :math:`i` in :math:`T` is
    :math:`pmu(i, T) = u(i, T) + \sum_{j \in T \cap N(i)} u(j, T)`, and its sum over the transactions,
    :math:`PMU(i) = \sum_{T \ni i} pmu(i, T)`, bounds the utility of every spatial itemset that contains :math:`i`, since
    all other items of such an itemset are neighbours of :math:`i`. PMU therefore replaces the TWU of non-spatial
    miners and is a tighter bound.

    The running example of the utility miners has five transactions over the items bread, milk, butter and jam,
    whose unit prices are 1, 2, 4 and 5:

    ===  ===================================  =====
    TID  items with their utilities           tu(T)
    ===  ===================================  =====
    1    bread (3), milk (2)                  5
    2    bread (1), butter (8), milk (4)      13
    3    bread (2), butter (4)                6
    4    bread (1), milk (2), jam (10)        13
    5    bread (2), butter (4), milk (6)      12
    ===  ===================================  =====

    In the spatial running example, :math:`N(bread) = \{milk, butter, jam\}`, :math:`N(milk) = \{bread, jam\}`,
    :math:`N(butter) = \{bread\}` and :math:`N(jam) = \{bread, milk\}`. Since butter and milk are not neighbours,
    {butter, milk} and {bread, butter, milk} are not spatial, and at minUtil = 20 the SHUIs are {bread, milk} (21) and
    {bread, butter} (21). For example, :math:`pmu(bread, T_2) = 1 + 8 + 4 = 13` and
    :math:`pmu(butter, T_2) = 8 + 1 = 9`.

    The top-k variant of this problem is solved by :class:`~PAMI.highUtilitySpatialPattern.topk.TKSHUIM.TKSHUIM` [2]_.

    The complete program was written by B. Sai Chitra under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    HDSHUI-miner performs a depth-first search of the itemset lattice in which every itemset is represented by its
    compact utility list (CUL), and every extension is restricted to the common neighbourhood of the items of the
    itemset. The algorithm has the following steps.

    1. *Probable maximum utility.* The neighbourhood file is read into a set :math:`N(i)` per item, and one scan of
       the database adds, for every item :math:`i` of a transaction :math:`T`, the utility :math:`u(i, T)` to
       :math:`PMU(i)` and to :math:`PMU(j)` of every neighbour :math:`j \in T \cap N(i)`. For a symmetric
       neighbourhood relation this is the PMU of the Notes; the ``pmus`` section of the input, if any, is ignored.
       The items with :math:`PMU(i) < minUtil` are discarded, since no spatial itemset that contains them can reach
       minUtil, and the others are ordered by ascending PMU (ties by name).
    2. *Compact utility lists.* A second scan reduces every transaction to the remaining items in that order. The
       CUL of an item holds one element per distinct reduced transaction, with the utility of the item and its
       remaining utility, the sum of the utilities of the items after it; transactions with the same items are
       merged into one element by a hash table. The same scan fills the estimated utility co-occurrence structure
       (EUCS), the TWU of every pair of items computed from the reduced transactions.
    3. *Depth-first search.* For every itemset :math:`X` of a list of CULs, whose last item lies in the common
       neighbourhood of the prefix, the utility :math:`u(X)` is the sum of the utilities of its elements plus its
       closed utility (see step 4), and :math:`X` is output if :math:`u(X) \geq minUtil`. Every itemset that the
       search reaches is a candidate.
    4. *Construction of the extensions.* If :math:`u(X)` plus the remaining utility of :math:`X` is at least
       minUtil (U-Prune), the CULs of :math:`X \cup \{y\}` are built for the later items :math:`y` that are
       neighbours of the last item of :math:`X` and lie in the common neighbourhood of :math:`X`. An extension is
       discarded if the EUCS value of its last two items is below minUtil, or if the utility plus remaining utility
       of :math:`X`, reduced by the transactions of :math:`X` that lack :math:`y`, falls below minUtil (LA-Prune).
       A transaction that contains every surviving extension adds its utilities to the closed sums of the
       extensions instead of to a new element, as in HMiner, so that the lists stay short. The search recurses on
       the surviving lists with the common neighbourhood :math:`N_X \cap N(y)`.
    5. *Termination.* A branch ends when no extension survives. The patterns, their items written in ascending
       order of PMU and separated by a tab, and their utilities are returned by :meth:`getPatterns`.

    *Pruning conditions.* The remaining utility of :math:`X` counts every item after the last item of :math:`X`,
    which implies that :math:`u(X)` plus it bounds the utility of every superset of :math:`X` in the search
    subtree, and the TWU of a pair bounds the utility of every itemset that contains the pair. Neither bound
    discards a SHUI, and the neighbourhood restriction discards only itemsets that are not spatial.

    *Running example* (minUtil = 20). Step 1 gives PMU(butter) = 21, PMU(milk) = 31, PMU(bread) = 49 and
    PMU(jam) = 13, so jam is discarded and the order is butter, milk, bread. The candidate {butter} has utility 16
    and remaining utility 15; since 31 is at least minUtil it is extended by its only neighbour, bread, whose EUCS
    value with butter is 31, which yields {butter, bread} with utility 21. Likewise {milk} (utility 14, remaining
    utility 7) yields {milk, bread} (21), whereas {bread} (9) has no remaining utility. The candidates are these
    five itemsets, so :meth:`getNumberOfCandidates` returns 5, and two SHUIs are found.

    References
    ----------
    .. [1] R. U. Kiran, P. Veena, P. Ravikumar, B. V. V. Raj, M.-S. Dao, K. Zettsu and S. C. Bommisetti,
       "HDSHUI-miner: a novel algorithm for discovering spatial high-utility itemsets in high-dimensional
       spatiotemporal databases," *Applied Intelligence*, vol. 53, no. 8, pp. 8536-8561, 2023.
       https://doi.org/10.1007/s10489-022-04436-w
    .. [2] P. Pallikila, P. Veena, R. U. Kiran, R. Avatar, S. Ito, K. Zettsu and P. K. Reddy, "Discovering top-k
       spatial high utility itemsets in very large quantitative spatiotemporal databases," in *Proc. IEEE
       International Conference on Big Data (Big Data)*, 2021, pp. 4925-4935.
       https://doi.org/10.1109/BigData52589.2021.9671912

    Examples
    --------
    >>> rows = ["bread milk:5:3 2:5 5", "bread butter milk:13:1 8 4:13 9 5", "bread butter:6:2 4:6 6",
    ...         "bread milk jam:13:1 2 10:13 13 13", "bread butter milk:12:2 4 6:12 6 8"]
    >>> with open("spatialUtilityDatabase.txt", "w") as f:
    ...     _ = f.write("\n".join(rows) + "\n")
    >>> neighbours = ["bread milk butter jam", "milk bread jam", "butter bread", "jam bread milk"]
    >>> with open("neighbours.txt", "w") as f:
    ...     _ = f.write("\n".join(neighbours) + "\n")
    >>> from PAMI.highUtilitySpatialPattern.basic.HDSHUIM import HDSHUIM
    >>> miner = HDSHUIM("spatialUtilityDatabase.txt", "neighbours.txt", minUtil=20, sep=" ")
    >>> miner.mine()
    Spatial High Utility patterns were generated successfully using HDSHUIM algorithm
    >>> for pattern, utility in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), repr(utility))
    'butter\tbread' '21'
    'milk\tbread' '21'

    The utilities are strings. The patterns can also be written to a file, or
    returned as a data frame with the columns ``Patterns`` and ``Utility``:

    >>> miner.save("spatialHighUtilityPatterns.txt", fileFormat="txt")  # doctest: +SKIP
    >>> list(miner.getPatternsAsDataFrame().columns)
    ['Patterns', 'Utility']

    From a terminal, the program reads ``inputFile`` and ``neighbourFile``, mines them with the integer
    ``minUtil`` and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the
    items:

    .. code-block:: console

       $ python -m PAMI.highUtilitySpatialPattern.basic.HDSHUIM inputFile outputFile neighbourFile minUtil [sep]
    """

    _startTime = float()
    _endTime = float()
    _minSup = str()
    _maxPer = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _nFile = " "
    _minUtil = 0
    _memoryUSS = float()
    _memoryRSS = float()
    _sep = "\t"

    def __init__(self, iFile: str, nFile: str, minUtil: int, sep: str="\t") -> None:
        super().__init__(iFile, nFile, minUtil, sep)
        #self.oFile = None
        self._startTime = 0
        self._endTime = 0
        self._huiCount = 0
        self._candidates = 0
        self._mapOfPMU = {}
        self._mapFMAP = {}
        self._neighbors = {}
        self._finalPatterns = {}

    @staticmethod
    def _itemKey(item):
        """
        A key that orders the names of the items: numbers first, by their value, then the other names as text

        :param item: name of an item
        :return: the key of the item
        :rtype: tuple
        """
        try:
            return 0, int(item), ''
        except (TypeError, ValueError):
            return 1, 0, str(item)

    def _compareItems(self, o1: Any, o2: Any) -> int:
        """
        A Function that sort all FFI-list in ascending order of Support

        :param o1: First FFI-list

        :type o1: _FFList

        :param o2: Second FFI-list

        :type o1: _FFList

        :return: Comparision Value

        :rtype: int
        """
        compare = self._mapOfPMU[o1.item] - self._mapOfPMU[o2.item]
        if compare == 0:
            key1, key2 = self._itemKey(o1.item), self._itemKey(o2.item)
            return (key1 > key2) - (key1 < key2)
        else:
            return compare

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of spatial high utility patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()



    def mine(self) -> None:
        """Mine the complete set of spatial high utility patterns from the input database.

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
        minUtil = self._minUtil
        self._startTime = _ab._time.time()
        self._huiCount = 0
        self._candidates = 0
        self._mapOfPMU = {}
        self._mapFMAP = {}
        self._neighbors = {}
        self._finalPatterns = {}
        with _dbIO.openDatabase(self._nFile, self._sep) as file1:
            for line in file1:
                line = line.split("\n")[0]
                parts = line.split(self._sep)
                parts = [i.strip() for i in parts]
                item = parts[0]
                neigh1 = list()
                for i in range(1, len(parts)):
                    neigh1.append(parts[i])
                self._neighbors[item] = set(neigh1)
        # the columns of a DataFrame are looked up by name, as EFIM looks them up
        with _dbIO.openDatabase(_dbIO.sectionColumns(self._iFile, 'HDSHUIM', 'utility', _dbIO.UTILITY,
                                                     optional=('PMUs',)),
                                self._sep) as file:
            for line in file:
                if not line.strip():
                    continue
                parts = line.split(":")
                itemString = (parts[0].split("\n")[0]).split(self._sep)
                utilityString = (parts[2].split("\n")[0]).split(self._sep)
                transUtility = int(parts[1])
                trans1 = set()
                for i in range(0, len(itemString)):
                    trans1.add(itemString[i])
                for i in range(0, len(itemString)):
                    item = itemString[i]
                    twu = self._mapOfPMU.get(item)
                    if twu is None:
                        twu = int(utilityString[i])
                    else:
                        twu += int(utilityString[i])
                    self._mapOfPMU[item] = twu
                    if self._neighbors.get(item) is None:
                        continue
                    neighbours2 = trans1.intersection(self._neighbors.get(item))
                    for item2 in neighbours2:
                        if self._mapOfPMU.get(item2) is None:
                            self._mapOfPMU[item2] = int(utilityString[i])
                        else:
                            self._mapOfPMU[item2] += int(utilityString[i])

        listOfCUList = []
        hashTable = {}
        mapItemsToCUList = {}
        for item in self._mapOfPMU.keys():
            if self._mapOfPMU.get(item) >= minUtil:
                uList = _CUList(item)
                mapItemsToCUList[item] = uList
                listOfCUList.append(uList)
        listOfCUList.sort(key=_ab._functools.cmp_to_key(self._compareItems))
        ts = 1
        # the columns of a DataFrame are looked up by name, as EFIM looks them up
        with _dbIO.openDatabase(_dbIO.sectionColumns(self._iFile, 'HDSHUIM', 'utility', _dbIO.UTILITY,
                                                     optional=('PMUs',)),
                                self._sep) as file:
            for line in file:
                if not line.strip():
                    continue
                parts = line.split(":")
                items = (parts[0].split("\n")[0]).split(self._sep)
                utilities = (parts[2].split("\n")[0]).split(self._sep)
                ru = 0
                newTwu = 0
                txKey = []
                revisedTrans = []
                for i in range(0, len(items)):
                    pair = _Pair()
                    pair.item = items[i]
                    pair.utility = int(utilities[i])
                    if self._mapOfPMU.get(pair.item) >= minUtil:
                        revisedTrans.append(pair)
                        txKey.append(pair.item)
                        newTwu += pair.utility
                revisedTrans.sort(key=_ab._functools.cmp_to_key(self._compareItems))
                txKey1 = tuple(txKey)
                if len(revisedTrans) > 0:
                    if txKey1 not in hashTable.keys():
                        hashTable[txKey1] = len(mapItemsToCUList[revisedTrans[len(revisedTrans) - 1].item].elements)
                        for i in range(len(revisedTrans) - 1, -1, -1):
                            pair = revisedTrans[i]
                            cuListOfItems = mapItemsToCUList.get(pair.item)
                            element = _Element(ts, pair.utility, ru, 0, 0)
                            if i > 0:
                                element.prevPos = len(mapItemsToCUList[revisedTrans[i - 1].item].elements)
                            else:
                                element.prevPos = -1
                            cuListOfItems.addElements(element)
                            ru += pair.utility
                    else:
                        pos = hashTable[txKey1]
                        ru = 0
                        for i in range(len(revisedTrans) - 1, -1, -1):
                            cuListOfItems = mapItemsToCUList[revisedTrans[i].item]
                            cuListOfItems.elements[pos].snu += revisedTrans[i].utility
                            cuListOfItems.elements[pos].remainingUtility += ru
                            cuListOfItems.sumSnu += revisedTrans[i].utility
                            cuListOfItems.sumRemainingUtility += ru
                            ru += revisedTrans[i].utility
                            pos = cuListOfItems.elements[pos].prevPos
                # EUCS
                for i in range(len(revisedTrans) - 1, -1, -1):
                    pair = revisedTrans[i]
                    mapFMAPItem = self._mapFMAP.get(pair.item)
                    if mapFMAPItem is None:
                        mapFMAPItem = {}
                        self._mapFMAP[pair.item] = mapFMAPItem
                    for j in range(i + 1, len(revisedTrans)):
                        pairAfter = revisedTrans[j]
                        twuSUm = mapFMAPItem.get(pairAfter.item)
                        if twuSUm is None:
                            mapFMAPItem[pairAfter.item] = newTwu
                        else:
                            mapFMAPItem[pairAfter.item] = twuSUm + newTwu
                ts += 1
        exNeighbours = set(self._mapOfPMU.keys())
        # print(self.Neighbours)
        self._ExploreSearchTree([], listOfCUList, exNeighbours, minUtil)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Spatial High Utility patterns were generated successfully using HDSHUIM algorithm")

    def _ExploreSearchTree(self, prefix: List[str], uList: List[_CUList], exNeighbours: set, minUtil: int) -> None:
        """
        A method to find all high utility itemSets
        :parm prefix: it represents all items in prefix
        :type prefix :list
        :parm uList:projected Utility list.
        :type uList: list
        :parm exNeighbours: keep track of common Neighbours
        :type exNeighbours: set
        :parm minUtil:user minUtil
        :type minUtil:int
        :return: None
        """
        for i in range(0, len(uList)):
            x = uList[i]
            self._recordCandidate(tuple(prefix) + (x.item,))
            if x.item not in exNeighbours:
                continue
            self._candidates += 1
            sortedPrefix = [0] * (len(prefix) + 1)
            sortedPrefix = prefix[0:len(prefix) + 1]
            sortedPrefix.append(x.item)
            if (x.sumSnu + x.sumCu >= minUtil) and (x.item in exNeighbours):
                self._saveItemSet(prefix, len(prefix), x.item, x.sumSnu + x.sumCu)
            if x.sumSnu + x.sumCu + x.sumRemainingUtility + x.sumCru >= minUtil:  # U-Prune # and (x.item in exNeighbours)):
                ULIST = []
                for j in range(i, len(uList)):
                    if (uList[j].item in exNeighbours) and (self._neighbors.get(x.item) is not None) and (
                            uList[j].item in self._neighbors.get(x.item)):
                        ULIST.append(uList[j])
                exULs = self._constructCUL(x, ULIST, -1, minUtil, len(sortedPrefix), exNeighbours)
                if self._neighbors.get(x.item) is not None and exNeighbours is not None:
                    set1 = exNeighbours.intersection(self._neighbors.get(x.item))
                    if exULs is None or set1 is None:
                        continue
                    self._ExploreSearchTree(sortedPrefix, exULs, set1, minUtil)

    def _constructCUL(self, x: _Element, compactUList: List[_CUList], st: int, minUtil: int, length: int, exNeighbours: set) -> List[_CUList]:
        """
        A method to construct CUL's database
        :parm x: Compact utility list
        :type x: Node
        :parm compactUList:list of Compact utility lists.
        :type compactUList:list
        :parm st: starting pos of compactUList
        :type st:int
        :parm minUtil: user minUtil
        :type minUtil:int
        :parm length: length of x
        :type length:int
        :parm exNeighbours: common Neighbours
        :type exNeighbours: set
        :return: projected database of list X
        :rtype: list or set
        """
        exCul = []
        lau = []
        cUtil = []
        eyTs = []
        for i in range(0, len(compactUList)):
            uList = _CUList(compactUList[i].item)
            exCul.append(uList)
            lau.append(0)
            cUtil.append(0)
            eyTs.append(0)
        sz = len(compactUList) - (st + 1)
        exSZ = sz
        for j in range(st + 1, len(compactUList)):
            mapOfTWUF = self._mapFMAP[x.item]
            if mapOfTWUF is not None:
                twuf = mapOfTWUF.get(compactUList[j].item)
                if twuf is not None and twuf < minUtil or (not (exCul[j].item in exNeighbours)):
                    exCul[j] = None
                    exSZ = sz - 1
                else:
                    uList = _CUList(compactUList[j].item)
                    exCul[j] = uList
                    eyTs[j] = 0
                    lau[j] = x.sumCu + x.sumCru + x.sumSnu + x.sumRemainingUtility
                    cUtil[j] = x.sumCu + x.sumCru
        hashTable = {}
        for ex in x.elements:
            newT = []
            for j in range(st + 1, len(compactUList)):
                if exCul[j] is None:
                    continue
                eyList = compactUList[j].elements
                while eyTs[j] < len(eyList) and eyList[eyTs[j]].ts < ex.ts:
                    eyTs[j] = eyTs[j] + 1
                if eyTs[j] < len(eyList) and eyList[eyTs[j]].ts == ex.ts:
                    newT.append(j)
                else:
                    lau[j] = lau[j] - ex.snu - ex.remainingUtility
                    if lau[j] < minUtil:
                        exCul[j] = None
                        exSZ = exSZ - 1
            if len(newT) == exSZ:
                self._updateClosed(x, compactUList, st, exCul, newT, ex, eyTs, length)
            else:
                if len(newT) == 0:
                    continue
                ru = 0
                newT1 = tuple(newT)
                if newT1 not in hashTable.keys():
                    hashTable[newT1] = len(exCul[newT[len(newT) - 1]].elements)
                    for i in range(len(newT) - 1, -1, -1):
                        cuListOfItems = exCul[newT[i]]
                        y = compactUList[newT[i]].elements[eyTs[newT[i]]]
                        element = _Element(ex.ts, ex.snu + y.snu - ex.pu, ru, ex.snu, 0)
                        if i > 0:
                            element.prevPos = len(exCul[newT[i - 1]].elements)
                        else:
                            element.prevPos = -1
                        cuListOfItems.addElements(element)
                        ru += y.snu - ex.pu
                else:
                    dPrevPos = hashTable[newT1]
                    self._updateElement(x, compactUList, st, exCul, newT, ex, dPrevPos, eyTs)
            for j in range(st + 1, len(compactUList)):
                cUtil[j] = cUtil[j] + ex.snu + ex.remainingUtility
        filter_compactUList = []
        for j in range(st + 1, len(compactUList)):
            if cUtil[j] < minUtil or exCul[j] is None:
                continue
            else:
                if length > 1:
                    exCul[j].sumCu += compactUList[j].sumCu + x.sumCu - x.sumCpu
                    exCul[j].sumCru += compactUList[j].sumCru
                    exCul[j].sumCpu += x.sumCu
                filter_compactUList.append(exCul[j])
        return filter_compactUList

    def _updateClosed(self, x: _Element, compactUList: List[_CUList], st: int, exCul: List[_CUList], newT: List[int], ex: _Element, eyTs: List[int], length: int) -> None:
        """
        A method to update closed values
        :parm x: Compact utility list.
        :type x: list
        :parm compactUList:list of Compact utility lists.
        :type compactUList:list
        :parm st: starting pos of compactUList
        :type st:int
        :parm newT:transaction to be updated
        :type newT:list
        :parm ex: element ex
        :type ex:element
        :parm eyTs:list of tss
        :type eyTs:ts
        :parm length: length of x
        :type length:int
        :return: None
        """
        remainingUtility = 0
        for j in range(len(newT) - 1, -1, -1):
            ey = compactUList[newT[j]]
            eyy = ey.elements[eyTs[newT[j]]]
            exCul[newT[j]].sumCu += ex.snu + eyy.snu - ex.pu
            exCul[newT[j]].sumCru += remainingUtility
            exCul[newT[j]].sumCpu += ex.snu
            remainingUtility = remainingUtility + eyy.snu - ex.pu

    def _updateElement(self, z: _Element, compactUList: List[_CUList], st: int, exCul: List[_CUList], newT: List[int], ex: _Element, duPrevPos: int, eyTs: List[int]) -> None:
        """
        A method to updates vales for duplicates
        :parm z: Compact utility list
        :type z: list
        :parm compactUList:list of Compact utility lists
        :type compactUList:list
        :parm st: starting pos of compactUList
        :type st:int
        :parm exCul:list of compactUList
        :type exCul:list
        :parm newT:transaction to be updated
        :type newT:list
        :parm ex: element ex
        :type ex:element
        :parm duPrevPos: position of z in exCul
        :type duPrevPos:int
        :parm eyTs:list of tss
        :type eyTs:ts
        :return: None
        """
        remainingUtility = 0
        pos = duPrevPos
        for j in range(len(newT) - 1, -1, -1):
            ey = compactUList[newT[j]]
            eyy = ey.elements[eyTs[newT[j]]]
            exCul[newT[j]].elements[pos].snu += ex.snu + eyy.snu - ex.pu
            exCul[newT[j]].sumSnu += ex.snu + eyy.snu - ex.pu
            exCul[newT[j]].elements[pos].remainingUtility += remainingUtility
            exCul[newT[j]].sumRemainingUtility += remainingUtility
            exCul[newT[j]].elements[pos].pu += ex.snu
            remainingUtility = remainingUtility + eyy.snu - ex.pu
            pos = exCul[newT[j]].elements[pos].prevPos

    def _saveItemSet(self, prefix: List[str], prefixLen: int, item: str, utility: int) -> None:
        """
         A method to save itemSets
        :parm prefix: it represents all items in prefix
        :type prefix :list
        :parm item:item
        :type item: int
        :parm utility:utility of itemSet
        :type utility:int
        :return: None
        """
        self._huiCount += 1
        res = str()
        for i in range(0, prefixLen):
            res += str(prefix[i]) + "\t"
        res += str(item)
        res1 = str(utility)
        self._finalPatterns[res] = res1

    def getPatternsAsDataFrame(self) -> Dict[str, str]:
        """Return the spatial high utility patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Utility``:

            * ``Utility`` (str) -- utility of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Utility'])
        return dataFrame

    def getPatterns(self) -> Dict[str, str]:
        """Return the spatial high utility patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab character) to the utility of the pattern (str).
        """
        return self._finalPatterns

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the spatial high utility patterns to a file.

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
            patternsAndSupport = x.strip() + ":" + str(y)
            writer.write("%s \n" % patternsAndSupport)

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

    def printResults(self) -> None:
        """Print the number of spatial high utility patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Spatial High Utility Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:  # to  include a user specified separator
            _ap = HDSHUIM(_ab._sys.argv[1], _ab._sys.argv[3], int(_ab._sys.argv[4]), _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:  # to consider "\t" as a separator
            _ap = HDSHUIM(_ab._sys.argv[1], _ab._sys.argv[3], int(_ab._sys.argv[4]))
        _ap.mine()
        print("Total number of Spatial High-Utility Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.highUtilitySpatialPattern.basic.HDSHUIM inputFile outputFile neighbourFile minUtil [sep]")
        _ab._sys.exit(1)
