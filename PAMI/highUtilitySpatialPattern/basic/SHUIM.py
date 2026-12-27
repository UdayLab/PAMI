"""SHUIM: spatial high utility pattern mining in spatiotemporal utility databases.

The algorithm is implemented by the class :class:`SHUIM`.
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
from typing import List, Dict, Tuple, Set, Union, Any, Generator, Optional, TypeVar
from functools import cmp_to_key as _cmpToKey
import pandas as pd
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO


class _Transaction:
    """
    A class to store Transaction of a database

    :Attributes:

        items: list
            A list of items in transaction 
        utilities: list
            A list of utilities of items in transaction
        transactionUtility: int
            represent total sum of all utilities in the database
        pmus: list
            represent the pmu (probable maximum utility) of each element in the transaction
        prefixUtility:
            prefix Utility values of item
        offset:
            an offset pointer, used by projected transactions
    :Methods:

        projectedTransaction(offsetE):
            A method to create new Transaction from existing till offsetE
        getItems():
            return items in transaction
        getUtilities():
            return utilities in transaction
        getPmus():
            return pmus in transaction
        getLastPosition():
            return last position in a transaction
        removeUnpromisingItems():
            A method to remove items with low Utility than minUtil
        insertionSort():
            A method to sort all items in the transaction
    """
    offset = 0
    prefixUtility = 0
    Self = TypeVar("Self", bound="_Transaction")
    
    def __init__(self, items: List[int], utilities: List[int], transactionUtility: int, pmus: Optional[List[int]]=None) -> None:
        self.items = items
        self.utilities = utilities
        self.transactionUtility = transactionUtility
        if pmus is not None:
            self.pmus = pmus

    def projectTransaction(self, offsetE: int) -> Self:
        """
        A method to create new Transaction from existing till offsetE

        :param offsetE: an offset over the original transaction for projecting the transaction
        :type offsetE: int
        """
        new_transaction = _Transaction(self.items, self.utilities, self.transactionUtility)
        utilityE = self.utilities[offsetE]
        new_transaction.prefixUtility = self.prefixUtility + utilityE
        new_transaction.transactionUtility = self.transactionUtility - utilityE
        for i in range(self.offset, offsetE):
            new_transaction.transactionUtility -= self.utilities[i]
        new_transaction.offset = offsetE + 1
        return new_transaction

    def getItems(self) -> List[int]:
        """
        A method to return items in transaction
        """
        return self.items

    def getPmus(self) -> List[int]:
        """
        A method to return pmus in transaction
        :return: pmus in transaction
        :rtype: list
        """
        return self.pmus

    def getUtilities(self) -> List[int]:
        """
        A method to return utilities in transaction
        :return: utilities in transaction
        :rtype: list
        """
        return self.utilities

    # get the last position in this transaction
    def getLastPosition(self) -> int:
        """
        A method to return last position in a transaction
        :return: last position in a transaction
        :rtype: int
        """
        return len(self.items) - 1

    def removeUnpromisingItems(self, oldNamesToNewNames: Dict[int, int]) -> None:
        """
        A method to remove items with low Utility than minUtil

        :param oldNamesToNewNames: A map represent old names to new names

        :type oldNamesToNewNames: map

        :return: None
        """
        tempItems = []
        tempUtilities = []
        for idx, item in enumerate(self.items):
            if item in oldNamesToNewNames:
                tempItems.append(oldNamesToNewNames[item])
                tempUtilities.append(self.utilities[idx])
            else:
                self.transactionUtility -= self.utilities[idx]
        self.items = tempItems
        self.utilities = tempUtilities
        self.insertionSort()

    def insertionSort(self) -> None:
        """
        A method to sort items in order
        :return: None
        """
        for i in range(1, len(self.items)):
            key = self.items[i]
            utilityJ = self.utilities[i]
            j = i - 1
            while j >= 0 and key < self.items[j]:
                self.items[j + 1] = self.items[j]
                self.utilities[j + 1] = self.utilities[j]
                j -= 1
            self.items[j + 1] = key
            self.utilities[j + 1] = utilityJ


class _Dataset:
    """
    A class represent the list of transactions in this dataset

    :Attributes:

        transactions :
            the list of transactions in this dataset
        maxItem:
            the largest item name
        
    :methods:

        createTransaction(line):
            Create a transaction object from a line from the input file
        getMaxItem():
            return Maximum Item
        getTransactions():
            return transactions in database

    """
    maxItem = 0
    
    def __init__(self, datasetpath: str, sep: str) -> None:
        self.strToInt = {}
        self.intToStr = {}
        self.cnt = 1
        self.sep = sep
        self.transactions = []
        # the columns of a DataFrame are looked up by name, as EFIM looks them up
        datasetpath = _dbIO.sectionColumns(datasetpath, 'SHUIM', 'utility',
                                           _dbIO.UTILITY + ('PMUs',),
                                           note=", 'PMUs' holding the probable maximum utilities")
        with _dbIO.openDatabase(datasetpath, sep) as f:
            lines = f.readlines()
            for line in lines:
                if not line.strip():
                    continue
                self.transactions.append(self.createTransaction(line))
        f.close()

    def createTransaction(self, line: str) -> _Transaction:
        """
        A method to create Transaction from dataset given

        :param line: represent a single line of database
        :type line: string
        :return : Transaction.
        :rtype: Transaction
        """
        trans_list = line.strip().split(':')
        transactionUtility = int(trans_list[1])
        itemsString = trans_list[0].strip().split(self.sep)
        utilityString = trans_list[2].strip().split(self.sep)
        pmuString = trans_list[3].strip().split(self.sep)
        items = []
        utilities = []
        pmus = []
        for idx, item in enumerate(itemsString):
            if self.strToInt.get(item) is None:
                self.strToInt[item] = self.cnt
                self.intToStr[self.cnt] = item
                self.cnt += 1
            item_int = self.strToInt.get(item)
            if item_int > self.maxItem:
                self.maxItem = item_int
            items.append(item_int)
            utilities.append(int(utilityString[idx]))
            pmus.append(int(pmuString[idx]))
        return _Transaction(items, utilities, transactionUtility, pmus)

    def getMaxItem(self) -> int:
        """
        A method to return name of the largest item

        :return: the largest item in the list

        :rtype: int
        """
        return self.maxItem

    def getTransactions(self) -> List[_Transaction]:
        """
        A method to return transactions from database

        :return: the list of transactions stored in the database

        :rtype: list
        """
        return self.transactions


from PAMI._candidatePatterns import CandidatePatternsMixin


class SHUIM(CandidatePatternsMixin, _ab._utilityPatterns):
    r"""Spatial high utility pattern mining with the SHUIM algorithm.

    SHUIM (Spatial High Utility Itemset Miner) discovers the complete set of spatial high utility itemsets (SHUIs),
    i.e., the high utility itemsets whose items are pairwise neighbours, in a spatiotemporal utility database [1]_.
    It follows the projection-based depth-first search of EFIM, but bounds the search with the probable maximum
    utility (PMU) and with subtree utilities that count only neighbouring items, and it extends an itemset only by
    items that are neighbours of all its items [2]_.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input spatiotemporal utility database: the name of a file, or a pandas DataFrame. Each line of a text file is
        one transaction of the form ``items:transactionUtility:utilities:pmus``, in which ``items``, ``utilities`` and
        ``pmus`` are lists separated by ``sep``, ``transactionUtility`` is the sum of the utilities of the transaction
        and ``pmus`` holds the probable maximum utility of every item (see Notes), e.g. ``bread milk:5:3 2:5 5`` for
        ``sep=' '``. The fourth section is required. Files in the parquet, feather, json, jsonl and xlsx formats are
        converted to lines of this form, and the format is detected from the extension. The columns ``Transactions``,
        ``UtilitySum``, ``Utilities`` and ``PMUs`` of a DataFrame are looked up by their names, whereas a DataFrame
        whose value columns have other names is read by position, in the order of the sections of a line.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("SHUIM", ...)``, which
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
    HDSHUIM : Spatial high utility itemsets with compact utility lists.
    TKSHUIM : The k spatial itemsets of highest utility.
    SHUFIM : Spatial high utility itemsets with a support constraint.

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

    The complete program was written by Pradeep Pallikila under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    SHUIM explores the itemsets in a depth-first search over projected databases, as EFIM does, and it restricts
    every extension of an itemset to the common neighbourhood of its items, so that only spatial itemsets are ever
    generated. The algorithm has the following steps.

    1. *Probable maximum utility of the items.* One scan of the database sums the ``pmus`` section of every
       transaction into :math:`PMU(i)` for every item :math:`i`; the input file must therefore hold
       :math:`pmu(i, T)`, which the program does not recompute. Since :math:`PMU(i)` bounds the utility of every
       spatial itemset that contains :math:`i`, the items with :math:`PMU(i) < minUtil` are removed from the
       transactions, whose transaction utilities are reduced accordingly.
    2. *Renaming and sorting.* The remaining items are renamed 1, 2, ... in ascending order of PMU, the items of
       every transaction are sorted by their new names, the transactions are sorted so that identical ones are
       adjacent, and empty transactions are dropped.
    3. *Subtree utilities.* A second scan computes the spatial subtree utility of every item :math:`i`, the sum
       over the transactions of :math:`u(i, T)` and of the utilities of the items after :math:`i` in :math:`T` that
       are neighbours of :math:`i`. Only the items whose subtree utility is at least minUtil are explored as the
       first item of an itemset (the primary items), whereas all items that passed step 1 may still extend one
       (the secondary items).
    4. *Depth-first search.* For an itemset :math:`P` and a primary item :math:`e`, the :math:`(P \cup \{e\})`-
       projected database is built from the transactions that contain :math:`e`, keeping the items after :math:`e`
       and the prefix utility :math:`u(P \cup \{e\}, T)`; identical projected transactions are merged by adding
       their utilities. The sum of the prefix utilities is :math:`u(P \cup \{e\})`, and the itemset is output if it
       is at least minUtil. Every such itemset is a candidate.
    5. *Pruning of the extensions.* The extensions of :math:`P \cup \{e\}` are the later secondary items that lie in
       the common neighbourhood :math:`CN = \bigcap_{x \in P \cup \{e\}} N(x)`; for each item :math:`z`, a scan of
       the projected database computes its local utility, the probable maximum utility of :math:`z` in the projected
       database (the sum of :math:`u(P \cup \{e\}, T)`, :math:`u(z, T)` and the utilities of the items of the projected
       transaction that lie in :math:`CN \cap N(z)`), and its subtree utility (the prefix utility plus the utilities of
       :math:`z` and of its later neighbours that lie in :math:`CN`). Since every other item of a spatial extension of
       :math:`P \cup \{e, z\}` is a neighbour of :math:`z` in :math:`CN`, both values bound the utility of every
       such itemset of the subtree, so that an item whose local utility is below minUtil is discarded, and an item
       whose subtree utility is below minUtil is kept only as a secondary item.
    6. *Termination.* A branch ends when no primary item remains. The patterns, their items written in the order
       of the search and separated by a tab, and their utilities are returned by :meth:`getPatterns`.

    *Invariant.* Every itemset reached by the search is spatial, since each of its items was a neighbour of all the
    items before it, and the items of every projected database follow the last item of the prefix in ascending
    order of PMU, which implies that every itemset is generated at most once.

    *Running example* (minUtil = 20). Step 1 gives PMU(bread) = 49, PMU(milk) = 31, PMU(butter) = 21 and
    PMU(jam) = 13, so jam is removed and butter, milk and bread are renamed 1, 2 and 3. The spatial subtree
    utilities are 21 for butter (milk is not a neighbour of butter, so that only bread is added), 21 for milk and
    9 for bread, so that butter and milk are the primary items. The candidates {butter} (16) and {milk} (14) are
    below minUtil; the only extension of either is bread, which yields {butter, bread} and {milk, bread}, both of
    utility 21. :meth:`getNumberOfCandidates` therefore returns 4, and two SHUIs are found.

    References
    ----------
    .. [1] R. U. Kiran, K. Zettsu, M. Toyoda, P. Fournier-Viger, P. K. Reddy and M. Kitsuregawa, "Discovering
       spatial high utility itemsets in spatiotemporal databases," in *Proc. 31st International Conference on
       Scientific and Statistical Database Management (SSDBM)*, 2019, pp. 49-60.
       https://doi.org/10.1145/3335783.3335789
    .. [2] R. U. Kiran, P. Veena, P. Ravikumar, B. V. V. Raj, M.-S. Dao, K. Zettsu and S. C. Bommisetti,
       "HDSHUI-miner: a novel algorithm for discovering spatial high-utility itemsets in high-dimensional
       spatiotemporal databases," *Applied Intelligence*, vol. 53, no. 8, pp. 8536-8561, 2023.
       https://doi.org/10.1007/s10489-022-04436-w

    Examples
    --------
    >>> rows = ["bread milk:5:3 2:5 5", "bread butter milk:13:1 8 4:13 9 5", "bread butter:6:2 4:6 6",
    ...         "bread milk jam:13:1 2 10:13 13 13", "bread butter milk:12:2 4 6:12 6 8"]
    >>> with open("spatialUtilityDatabase.txt", "w") as f:
    ...     _ = f.write("\n".join(rows) + "\n")
    >>> neighbours = ["bread milk butter jam", "milk bread jam", "butter bread", "jam bread milk"]
    >>> with open("neighbours.txt", "w") as f:
    ...     _ = f.write("\n".join(neighbours) + "\n")
    >>> from PAMI.highUtilitySpatialPattern.basic.SHUIM import SHUIM
    >>> miner = SHUIM("spatialUtilityDatabase.txt", "neighbours.txt", minUtil=20, sep=" ")
    >>> miner.mine()
    Spatial High Utility patterns were generated successfully using SHUIM algorithm
    >>> for pattern, utility in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), repr(utility))
    'butter\tbread' 21
    'milk\tbread' 21

    The utilities are ints. The patterns can also be written to a file, or
    returned as a data frame with the columns ``Patterns`` and ``Utility``:

    >>> miner.save("spatialHighUtilityPatterns.txt", fileFormat="txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (2, 2)

    From a terminal, the program reads ``inputFile`` and ``neighbourFile``, mines them with the integer
    ``minUtil`` and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the
    items:

    .. code-block:: console

       $ python -m PAMI.highUtilitySpatialPattern.basic.SHUIM inputFile outputFile neighbourFile minUtil [sep]
    """
    _candidateCount = 0
    _maxMemory = 0
    _startTime = float()
    _endTime = float()
    _minSup = str()
    _maxPer = float()
    _iFile = " "
    _oFile = " "
    _nFile = " "
    _sep = "\t"
    _minUtil = 0
    _memoryUSS = float()
    _memoryRSS = float()
    #_dataset = None
    #_patternCount = None
    
    def __init__(self, iFile: str, nFile: str, minUtil: int, sep: str="\t") -> None:
        self._temp = [0] * 5000
        self._highUtilityItemSets = []
        self._utilityBinArrayLU = {}
        self._utilityBinArraySU = {}
        self._oldNamesToNewNames = {}
        self._newNamesToOldNames = {}
        self._strToInt = {}
        self._intToStr = {}
        self._Neighbours = {}
        self._finalPatterns = {}
        super().__init__(iFile, nFile, minUtil, sep)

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
        self._startTime = _ab._time.time()
        self._patternCount = 0
        self._finalPatterns = {}
        self._candidateCount = 0
        self._utilityBinArrayLU = {}
        self._utilityBinArraySU = {}
        self._oldNamesToNewNames = {}
        self._newNamesToOldNames = {}
        self._Neighbours = {}
        self._temp = [0] * 5000
        self._maxMemory = 0
        self._dataset = _Dataset(self._iFile, self._sep)
        with _dbIO.openDatabase(self._nFile, self._sep) as o:
            lines = o.readlines()
            for line in lines:
                line = line.split("\n")[0]
                line_split = line.split(self._sep)
                line_split = [i.strip() for i in line_split]
                item = self._dataset.strToInt.get(line_split[0])
                lst = []
                for i in range(1, len(line_split)):
                    lst.append(self._dataset.strToInt.get(line_split[i]))
                self._Neighbours[item] = lst
        o.close()
        #print(len(self._Neighbours))
        InitialMemory = _ab._psutil.virtual_memory()[3]
        self._useUtilityBinArrayToCalculateLocalUtilityFirstTime(self._dataset)
        itemsToKeep = []
        for key in self._utilityBinArrayLU.keys():
            if self._utilityBinArrayLU[key] >= self._minUtil:
                itemsToKeep.append(key)
        itemsToKeep = sorted(itemsToKeep, key=lambda x: self._utilityBinArrayLU[x])
        currentName = 1
        for idx, item in enumerate(itemsToKeep):
            self._oldNamesToNewNames[item] = currentName
            self._newNamesToOldNames[currentName] = item
            itemsToKeep[idx] = currentName
            currentName += 1
        for transaction in self._dataset.getTransactions():
            transaction.removeUnpromisingItems(self._oldNamesToNewNames)
        self._sortDatabase(self._dataset.getTransactions())
        emptyTransactionCount = 0
        for transaction in self._dataset.getTransactions():
            if len(transaction.getItems()) == 0:
                emptyTransactionCount += 1
        self._dataset.transactions = self._dataset.transactions[emptyTransactionCount:]
        self._useUtilityBinArrayToCalculateSubtreeUtilityFirstTime(self._dataset)
        itemsToExplore = []
        for item in itemsToKeep:
            if self._utilityBinArraySU[item] >= self._minUtil:
                itemsToExplore.append(item)
        commonitems = []
        for i in range(self._dataset.maxItem):
            commonitems.append(i)
        self._backtrackingEFIM(self._dataset.getTransactions(), itemsToKeep, itemsToExplore, 0)
        finalMemory = _ab._psutil.virtual_memory()[3]
        memory = (finalMemory - InitialMemory) / 10000
        if memory > self._maxMemory:
            self._maxMemory = memory
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Spatial High Utility patterns were generated successfully using SHUIM algorithm")

    def _backtrackingEFIM(self, transactionsOfP: List[_Transaction], itemsToKeep: List[int], itemsToExplore: List[int], prefixLength: int) -> None:
        """
        A method to mine the SHUIs Recursively

        :param transactionsOfP: the list of transactions containing the current prefix P
        :type transactionsOfP: list
        :param itemsToKeep: the list of secondary items in the p-projected database
        :type itemsToKeep: list
        :param itemsToExplore: the list of primary items in the p-projected database
        :type itemsToExplore: list
        :param prefixLength: current prefixLength
        :type prefixLength: int
        :return: None
        """
        self._candidateCount += len(itemsToExplore)
        for idx, e in enumerate(itemsToExplore):
            initialMemory = _ab._psutil.virtual_memory()[3]
            transactionsPe = []
            utilityPe = 0
            previousTransaction = transactionsOfP[0]
            consecutiveMergeCount = 0
            for transaction in transactionsOfP:
                items = transaction.getItems()
                if e in items:
                    positionE = items.index(e)
                    if transaction.getLastPosition() == positionE:
                        utilityPe += transaction.getUtilities()[positionE] + transaction.prefixUtility
                    else:
                        projectedTransaction = transaction.projectTransaction(positionE)
                        utilityPe += projectedTransaction.prefixUtility
                        if previousTransaction == transactionsOfP[0]:
                            previousTransaction = projectedTransaction
                        elif self._isEqual(projectedTransaction, previousTransaction):
                            if consecutiveMergeCount == 0:
                                items = previousTransaction.items[previousTransaction.offset:]
                                utilities = previousTransaction.utilities[previousTransaction.offset:]
                                itemsCount = len(items)
                                positionPrevious = 0
                                positionProjection = projectedTransaction.offset
                                while positionPrevious < itemsCount:
                                    utilities[positionPrevious] += projectedTransaction.utilities[positionProjection]
                                    positionPrevious += 1
                                    positionProjection += 1
                                previousTransaction.prefixUtility += projectedTransaction.prefixUtility
                                sumUtilities = previousTransaction.prefixUtility
                                previousTransaction = _Transaction(items, utilities, previousTransaction.transactionUtility + projectedTransaction.transactionUtility)
                                previousTransaction.prefixUtility = sumUtilities
                            else:
                                positionPrevious = 0
                                positionProjected = projectedTransaction.offset
                                itemsCount = len(previousTransaction.items)
                                while positionPrevious < itemsCount:
                                    previousTransaction.utilities[positionPrevious] += projectedTransaction.utilities[
                                        positionProjected]
                                    positionPrevious += 1
                                    positionProjected += 1
                                previousTransaction.transactionUtility += projectedTransaction.transactionUtility
                                previousTransaction.prefixUtility += projectedTransaction.prefixUtility
                            consecutiveMergeCount += 1
                        else:
                            transactionsPe.append(previousTransaction)
                            previousTransaction = projectedTransaction
                            consecutiveMergeCount = 0
                    transaction.offset = positionE
            if previousTransaction != transactionsOfP[0]:
                transactionsPe.append(previousTransaction)
            self._temp[prefixLength] = self._newNamesToOldNames[e]
            self._recordCandidate(tuple(self._dataset.intToStr[item] for item in self._temp[:prefixLength + 1]))
            if utilityPe >= self._minUtil:
                self._output(prefixLength, utilityPe)
            neighbourhoodList = self._calculateNeighbourIntersection(prefixLength)
            self._useUtilityBinArraysToCalculateUpperBounds(transactionsPe, idx, itemsToKeep, neighbourhoodList)
            newItemsToKeep = []
            newItemsToExplore = []
            for l in range(idx + 1, len(itemsToKeep)):
                itemK = itemsToKeep[l]
                if self._utilityBinArraySU[itemK] >= self._minUtil:
                    if itemK in neighbourhoodList:
                        newItemsToExplore.append(itemK)
                        newItemsToKeep.append(itemK)
                elif self._utilityBinArrayLU[itemK] >= self._minUtil:
                    if itemK in neighbourhoodList:
                        newItemsToKeep.append(itemK)
            self._backtrackingEFIM(transactionsPe, newItemsToKeep, newItemsToExplore, prefixLength + 1)
            finalMemory = _ab._psutil.virtual_memory()[3]
            memory = (finalMemory - initialMemory) / 10000
            if self._maxMemory < memory:
                self._maxMemory = memory

    def _useUtilityBinArraysToCalculateUpperBounds(self, transactionsPe: List[_Transaction], j: int, itemsToKeep: List[int], neighbourhoodList: List[int]) -> None:
        """
        A method to  calculate the subtree utility and local utility of all items that can extend itemSet P U {e}

        :param transactionsPe: transactions the projected database for P U {e}
        :type transactionsPe: list
        :param j:the position of j in the list of promising items
        :type j:int
        :param itemsToKeep :the list of promising items
        :type itemsToKeep: list
        :return: None
        """
        for i in range(j + 1, len(itemsToKeep)):
            item = itemsToKeep[i]
            self._utilityBinArrayLU[item] = 0
            self._utilityBinArraySU[item] = 0
        commonNeighbours = set(neighbourhoodList)
        for transaction in transactionsPe:
            items = transaction.getItems()
            utilities = transaction.getUtilities()
            length = len(items)
            i = length - 1
            while i >= transaction.offset:
                item = items[i]
                if item in itemsToKeep:
                    # the other items of a spatial extension of P U {e} that contains item are neighbours of item
                    # in the common neighbourhood of P U {e}: those after item bound the subtree utility, and those
                    # of the whole projected transaction bound the local utility, which is the probable maximum
                    # utility of item in the projected database
                    remainingUtility = 0
                    neighbourUtility = 0
                    if self._newNamesToOldNames[item] in self._Neighbours:
                        item_neighbours = self._Neighbours[self._newNamesToOldNames[item]]
                        for k in range(transaction.offset, length):
                            transaction_item = items[k]
                            if transaction_item in commonNeighbours and \
                                    self._newNamesToOldNames[transaction_item] in item_neighbours:
                                neighbourUtility += utilities[k]
                                if k >= i:
                                    remainingUtility += utilities[k]
                    remainingUtility += utilities[i]
                    neighbourUtility += utilities[i]
                    self._utilityBinArraySU[item] += remainingUtility + transaction.prefixUtility
                    self._utilityBinArrayLU[item] += neighbourUtility + transaction.prefixUtility
                i -= 1

    def _calculateNeighbourIntersection(self, prefixLength: int) -> List[int]:
        """
        A method to find common Neighbours

        :param prefixLength: the prefix itemSet

        :type prefixLength:int

        :return: the common neighbours

        :rtype: list
        """
        intersectionList = self._Neighbours.get(self._temp[0])
        for i in range(1, prefixLength + 1):
            intersectionList = self._intersection(self._Neighbours[self._temp[i]], intersectionList)
        finalIntersectionList = []
        if intersectionList is None:
            return finalIntersectionList
        for item in intersectionList:
            if item in self._oldNamesToNewNames:
                finalIntersectionList.append(self._oldNamesToNewNames[item])
        return finalIntersectionList
    
    def _output(self, tempPosition: int, utility: int) -> None:
        """
        A method save all high-utility itemSet to file or memory depending on what the user chose

        :param tempPosition: position of last item
        :type tempPosition : int
        :param utility: total utility of itemSet
        :type utility: int
        :return: None
        """
        self._patternCount += 1
        s1 = str()
        for i in range(0, tempPosition + 1):
            s1 += self._dataset.intToStr.get((self._temp[i]))
            if i != tempPosition:
                s1 += "\t"
        self._finalPatterns[s1] = utility

    def _isEqual(self, transaction1: _Transaction, transaction2: _Transaction) -> bool:
        """
        A method to Check if two transaction are identical

        :param  transaction1: the first transaction.
        :type  transaction1: Transaction
        :param  transaction2:   the second transaction.
        :type  transaction2: Transaction
        :return : whether both are identical or not
        :rtype: bool
        """

        length1 = len(transaction1.items) - transaction1.offset
        length2 = len(transaction2.items) - transaction2.offset
        if length1 != length2:
            return False
        position1 = transaction1.offset
        position2 = transaction2.offset
        while position1 < len(transaction1.items):
            if transaction1.items[position1] != transaction2.items[position2]:
                return False
            position1 += 1
            position2 += 1
        return True
    
    def _intersection(self, lst1: List[int], lst2: List[int]) -> List[int]:
        """
        A method that return the intersection of 2 list

        :param  lst1: items neighbour to item1
        :type lst1: list
        :param lst2: items neighbour to item2
        :type lst2: list
        :return :intersection of two lists
        :rtype : list
        """
        temp = set(lst2)
        lst3 = [value for value in lst1 if value in temp]
        return lst3

    def _useUtilityBinArrayToCalculateSubtreeUtilityFirstTime(self, dataset: _Dataset) -> None:
        """
        Scan the initial database to calculate the subtree utility of each item using a utility-bin array

        :param dataset: the transaction database

        :type dataset: Dataset

        :return: None
        """
        for transaction in dataset.getTransactions():
            items = transaction.getItems()
            utilities = transaction.getUtilities()
            for idx, item in enumerate(items):
                if item not in self._utilityBinArraySU:
                    self._utilityBinArraySU[item] = 0
                if self._newNamesToOldNames[item] not in self._Neighbours:
                    self._utilityBinArraySU[item] += utilities[idx]
                    continue
                i = idx + 1
                sumSu = utilities[idx]
                while i < len(items):
                    if self._newNamesToOldNames[items[i]] in self._Neighbours[self._newNamesToOldNames[item]]:
                        sumSu += utilities[i]
                    i += 1
                self._utilityBinArraySU[item] += sumSu

    def _sortDatabase(self, transactions: List[_Transaction]) -> None:
        """
        A Method to sort transaction in the order of PMU

        :param transactions: transaction of items
        :type transactions: Transaction
        :return: sorted transaction.
        :rtype: Transaction
        """
        cmp_items = _cmpToKey(self._sortTransaction)
        transactions.sort(key=cmp_items)

    def _sortTransaction(self, trans1: _Transaction, trans2: _Transaction) -> int:
        """
        A Method to sort transaction in the order of PMU

        :param trans1: the first transaction.
        :type trans1: Transaction
        :param trans2:the second transaction.
        :type trans2: Transaction
        :return: sorted transaction.
        :rtype: int
        """
        trans1_items = trans1.getItems()
        trans2_items = trans2.getItems()
        pos1 = len(trans1_items) - 1
        pos2 = len(trans2_items) - 1
        if len(trans1_items) < len(trans2_items):
            while pos1 >= 0:
                sub = trans2_items[pos2] - trans1_items[pos1]
                if sub != 0:
                    return sub
                pos1 -= 1
                pos2 -= 1
            return -1
        elif len(trans1_items) > len(trans2_items):
            while pos2 >= 0:
                sub = trans2_items[pos2] - trans1_items[pos1]
                if sub != 0:
                    return sub
                pos1 -= 1
                pos2 -= 1
            return 1
        else:
            while pos2 >= 0:
                sub = trans2_items[pos2] - trans1_items[pos1]
                if sub != 0:
                    return sub
                pos1 -= 1
                pos2 -= 1
            return 0

    def _useUtilityBinArrayToCalculateLocalUtilityFirstTime(self, dataset: _Dataset) -> None:
        """
        A method to scan the database using utility bin array to calculate the pmus

        :param dataset: the transaction database.

        :type dataset: database

        :return: None
        """
        for transaction in dataset.getTransactions():
            for idx, item in enumerate(transaction.getItems()):
                if item in self._utilityBinArrayLU:
                    self._utilityBinArrayLU[item] += transaction.getPmus()[idx]
                else:
                    self._utilityBinArrayLU[item] = transaction.getPmus()[idx]

    def getPatternsAsDataFrame(self) -> pd.DataFrame:
        """Return the spatial high utility patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Utility``:

            * ``Utility`` (int) -- utility of the pattern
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
            Maps each pattern (str, the items of the pattern joined by a tab character) to the utility of the pattern (int).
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
        self._oFile = outFile
        writer = open(self._oFile, 'w+')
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
        return self._endTime-self._startTime

    def printResults(self) -> None:
        """Print the number of spatial high utility patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Spatial High Utility Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == '__main__':
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = SHUIM(_ab._sys.argv[1], _ab._sys.argv[3], int(_ab._sys.argv[4]), _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = SHUIM(_ab._sys.argv[1], _ab._sys.argv[3], int(_ab._sys.argv[4]))
        _ap.mine()
        print("Total number of Spatial High Utility Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.highUtilitySpatialPattern.basic.SHUIM inputFile outputFile neighbourFile minUtil [sep]")
        _ab._sys.exit(1)
