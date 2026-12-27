"""TKSHUIM: top-k spatial high utility pattern mining in spatiotemporal utility databases.

The algorithm is implemented by the class :class:`TKSHUIM`.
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

from PAMI.highUtilitySpatialPattern.topk.abstract import *
from functools import cmp_to_key
import heapq
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod

class Transaction:
    """
    A class to store Transaction of a database

    :Attributes:

        items: list
            A list of items in transaction 
        utilities: list
            A list of utilites of items in transaction
        transactionUtility: int
            represent total sum of all utilities in the database
        pmus: list
            represent the pmu (probable maximum utility) of each element in the transaction
        prefixutility:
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
    
    def __init__(self, items, utilities, transactionUtility, pmus=None):
        self.items = items
        self.utilities = utilities
        self.transactionUtility = transactionUtility
        if pmus is not None:
            self.pmus = pmus

    def projectTransaction(self, offsetE):
        """
        A method to create new Transaction from existing till offsetE

        :param offsetE: an offset over the original transaction for projecting the transaction
        :type offsetE: int
        """
        new_transaction = Transaction(self.items, self.utilities, self.transactionUtility)
        utilityE = self.utilities[offsetE]
        new_transaction.prefixUtility = self.prefixUtility + utilityE
        new_transaction.transactionUtility = self.transactionUtility - utilityE
        for i in range(self.offset, offsetE):
            new_transaction.transactionUtility -= self.utilities[i]
        new_transaction.offset = offsetE + 1
        return new_transaction

    def getItems(self):
        """
        A method to return items in transaction
        """
        return self.items

    def getPmus(self):
        """
        A method to return pmus in transaction
        """
        return self.pmus

    def getUtilities(self):
        """
        A method to return utilities in transaction
        """
        return self.utilities

    # get the last position in this transaction
    def getLastPosition(self):
        """
        A method to return last position in a transaction
        """
        return len(self.items) - 1

    def removeUnpromisingItems(self, oldNamesToNewNames):
        """
        A method to remove items with low Utility than minUtil

        :param oldNamesToNewNames: A map represent old namses to new names
        :type oldNamesToNewNames: map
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

    def insertionSort(self):
        """
        A method to sort items in order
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


class Dataset:
    """
    A class represent the list of transactions in this dataset

    :Attributes:

    transactions:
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

    
    def __init__(self, datasetpath, sep):
        self.strToint = {}
        self.intTostr = {}
        self.cnt = 1
        self.sep = sep
        self.transactions = []
        self.maxItem = 0
        # the columns of a DataFrame are looked up by name, as EFIM looks them up, and the PMUs may be left out
        datasetpath = _dbIO.sectionColumns(datasetpath, 'TKSHUIM', 'utility', _dbIO.UTILITY, optional=('PMUs',),
                                           note=", and may have a column 'PMUs'")
        with _dbIO.openDatabase(datasetpath, sep) as f:
            lines = f.readlines()
            for line in lines:
                if not line.strip():
                    continue
                self.transactions.append(self.createTransaction(line))
        f.close()

    def createTransaction(self, line):
        """Create a transaction from one line of the input file.

        Parameters
        ----------
        line : str
            A line of the form ``items:transactionUtility:utilities[:pmus]``.

        Returns
        -------
        Transaction
            The transaction, with the items renamed to consecutive integers.
        """
        #pmuString = None
        trans_list = line.strip().split(':')
        transactionUtility = int(trans_list[1])
        itemsString = trans_list[0].strip().split(self.sep)
        utilityString = trans_list[2].strip().split(self.sep)
        if len(trans_list) == 4:
            pmuString = trans_list[3].strip().split(self.sep)
        items = []
        utilities = []
        pmus = []
        for idx, item in enumerate(itemsString):
            if self.strToint.get(item) is None:
                self.strToint[item] = self.cnt
                self.intTostr[self.cnt] = item
                self.cnt += 1
            item_int = self.strToint.get(item)
            if item_int > self.maxItem:
                self.maxItem = item_int
            items.append(item_int)
            utilities.append(int(utilityString[idx]))
            if len(trans_list) == 4:
                pmus.append(int(pmuString[idx]))
        return Transaction(items, utilities, transactionUtility, pmus)

    def getMaxItem(self):
        """
        A method to return name of the largest item
        """
        return self.maxItem

    def getTransactions(self):
        """
        A method to return transactions from database
        """
        return self.transactions


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI._parameterNames import deprecatedAttributes as _deprecatedAttributes


@_deprecatedAttributes(Neighbours='_neighbours', candidateCount='_candidateCount', dataset='_dataset',
                       heapList='_heapList', intTostr='_intToStr', maxMemory='_maxMemory', minUtil='_minUtil',
                       newNamesToOldNames='_newNamesToOldNames', oldNamesToNewNames='_oldNamesToNewNames',
                       strToint='_strToInt', temp='_temp', utilityBinArrayLU='_utilityBinArrayLU',
                       utilityBinArraySU='_utilityBinArraySU')
class TKSHUIM(CandidatePatternsMixin, utilityPatterns):
    r"""Top-k spatial high utility pattern mining with the TKSHUIM algorithm.

    TKSHUIM (Top-K Spatial High Utility Itemset Miner) [1]_ discovers the k spatial itemsets of highest utility in a
    spatiotemporal utility database. Choosing minUtil for SHUIM requires knowledge of the data, whereas k is easier
    to set. TKSHUIM keeps the best k itemsets found so far in a priority queue and raises an internal minUtil to the
    utility of the k-th itemset, which then prunes the search of SHUIM.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input spatiotemporal utility database: the name of a file, or a pandas DataFrame. Each line of a text file is
        one transaction of the form ``items:transactionUtility:utilities:pmus``, in which ``items``, ``utilities`` and
        ``pmus`` are lists separated by ``sep``, ``transactionUtility`` is the sum of the utilities of the transaction
        and ``pmus`` holds the probable maximum utility of every item (see Notes), e.g. ``bread milk:5:3 2:5 5`` for
        ``sep=' '``. The fourth section may be left out. Files in the parquet, feather, json, jsonl and xlsx formats are
        converted to lines of this form, and the format is detected from the extension. The columns ``Transactions``,
        ``UtilitySum`` and ``Utilities``, and optionally ``PMUs``, of a DataFrame are looked up by their names, whereas
        a DataFrame whose value columns have other names is read by position, in the order of the sections of a line.
    nFile : str or os.PathLike
        Neighbourhood file: each line lists an item followed by its neighbours, separated by ``sep``, e.g. ``bread
        milk butter jam``. An item without a line has no neighbours.
    k : int
        Number of spatial itemsets of highest utility to find.
    sep : str, default='\t'
        Separator of the items and of the utilities in a line of the input files.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("TKSHUIM", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
       - ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``item<sep>neighbour<sep>...``.
       - ``k``: an int of at least 1 (the number of patterns to find).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    SHUIM : All spatial high utility itemsets for a given minUtil.
    HDSHUIM : Spatial high utility itemsets with compact utility lists.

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

    The top-k SHUIs are the k spatial itemsets of highest utility; ties at the k-th utility may be broken arbitrarily.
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

    For k = 4 the top-k SHUIs are {bread, milk} (21), {bread, butter} (21), {butter} (16) and {milk} (14).

    The complete program was written by Pradeep Pallikila under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    TKSHUIM runs the projection-based depth-first search of SHUIM with an internal minimum utility that starts at
    0 and is raised, while the search proceeds, to the utility of the k-th best spatial itemset found so far. The
    algorithm has the following steps.

    1. *First scan and threshold raising.* One scan of the database computes the PMU of every item from the
       utilities and the neighbourhood file (the ``pmus`` section of the input is ignored) and, in a utility
       matrix, the utility of every item and of every pair of neighbouring items. The singletons and pairs whose
       utility exceeds the internal minUtil are inserted into a min-heap of capacity k; whenever the heap holds
       more than k itemsets, the smallest are removed and minUtil becomes the smallest utility left in it.
    2. *Pruning of the items.* The items whose PMU is below the raised minUtil are removed, the remaining items
       are renamed in ascending order of PMU and the transactions are sorted, as in SHUIM. The heap is then
       emptied, whereas minUtil keeps its value; the search refills the heap.
    3. *Depth-first search.* For every itemset :math:`P \cup \{e\}`, the :math:`(P \cup \{e\})`-projected database
       is built and its utility is the sum of the prefix utilities; it is a candidate, and it is inserted into the
       heap if its utility is at least minUtil, which may raise minUtil again.
    4. *Pruning of the extensions.* The extensions are the later items in the common neighbourhood of the itemset;
       those whose local utility is below the current minUtil are discarded and those whose subtree utility is
       below it are not explored, as in SHUIM. An item whose bound is 0 does not occur in the projected database
       and is discarded as well, so that an itemset that does not occur in the database is never reported, even
       while fewer than k itemsets have been found and minUtil is still 0.
    5. *Termination.* The search ends when no primary item remains, and the at most k itemsets of the heap, their
       items separated by a tab, are returned by :meth:`getPatterns` with their utilities.

    *Correctness of the raised threshold.* When minUtil is set to the smallest utility of a full heap, the database
    contains k distinct spatial itemsets whose utility is at least minUtil, so that the utility of the k-th
    spatial itemset of highest utility is at least minUtil. Pruning with it therefore removes only itemsets that
    cannot belong to the top k, and since the threshold never decreases, every itemset of the top k is reached and
    re-inserted by the search after the heap is emptied in step 2.

    *Running example* (k = 4). The first scan inserts {bread} (9), {bread, milk} (21), {bread, butter} (21),
    {bread, jam} (11), {milk} (14), {milk, jam} (12) and {butter} (16), so that minUtil rises to 14 and the heap
    holds {milk}, {butter}, {bread, butter} and {bread, milk}. Since PMU(jam) = 13 is below 14, jam is removed;
    butter, milk and bread are renamed 1, 2 and 3. The search tests {butter} (16), {butter, bread} (21), {milk}
    (14) and {milk, bread} (21), whereas bread, whose subtree utility is 9, is not explored, so that
    :meth:`getNumberOfCandidates` returns 4 and these four itemsets are the result.

    References
    ----------
    .. [1] P. Pallikila, P. Veena, R. U. Kiran, R. Avatar, S. Ito, K. Zettsu and P. K. Reddy, "Discovering top-k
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
    >>> from PAMI.highUtilitySpatialPattern.topk.TKSHUIM import TKSHUIM
    >>> miner = TKSHUIM("spatialUtilityDatabase.txt", "neighbours.txt", k=4, sep=" ")
    >>> miner.mine()
    TOP-K mining process is completed by TKSHUIM
    >>> for pattern, utility in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), repr(utility))
    'butter' 16
    'butter\tbread' 21
    'milk' 14
    'milk\tbread' 21

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns`` and
    ``Utility``:

    >>> miner.save("topKSpatialHighUtilityPatterns.txt", fileFormat="txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the program reads ``inputFile`` and ``neighbourFile``, mines the ``k`` patterns of highest
    utility and writes them to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.highUtilitySpatialPattern.topk.TKSHUIM inputFile outputFile neighbourFile k [sep]
    """

    def __init__(self, iFile, nFile, k, sep="\t"):
        super().__init__(iFile, nFile, k, sep)
        self._candidateCount = 0
        self._temp = [0] * 5000
        self._maxMemory = 0
        self._minUtil = 0
        self._utilityBinArrayLU = {}
        self._utilityBinArraySU = {}
        self._oldNamesToNewNames = {}
        self._newNamesToOldNames = {}
        self._strToInt = {}
        self._intToStr = {}
        self._neighbours = {}
        self._heapList = []

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of top-k spatial high utility patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of top-k spatial high utility patterns from the input database.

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
        self._startTime = time.time()
        self._finalPatterns = {}
        self._candidateCount = 0
        self._utilityBinArrayLU = {}
        self._utilityBinArraySU = {}
        self._oldNamesToNewNames = {}
        self._newNamesToOldNames = {}
        self._neighbours = {}
        self._temp = [0] * 5000
        self._maxMemory = 0
        self._minUtil = 0
        self._heapList = []
        self._dataset = Dataset(self._iFile, self._sep)
        with _dbIO.openDatabase(self._nFile, self._sep) as o:
            lines = o.readlines()
            for line in lines:
                line = line.split("\n")[0]
                line_split = line.split(self._sep)
                item = self._dataset.strToint.get(line_split[0])
                lst = []
                for i in range(1, len(line_split)):
                    lst.append(self._dataset.strToint.get(line_split[i]))
                self._neighbours[item] = lst
        o.close()
        InitialMemory = psutil.virtual_memory()[3]
        self.useUtilityBinArrayToCalculateLocalUtilityFirstTime(self._dataset)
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
        self.sortDatabase(self._dataset.getTransactions())
        emptyTransactionCount = 0
        for transaction in self._dataset.getTransactions():
            if len(transaction.getItems()) == 0:
                emptyTransactionCount += 1
        self._dataset.transactions = self._dataset.transactions[emptyTransactionCount:]
        self.useUtilityBinArrayToCalculateSubtreeUtilityFirstTime(self._dataset)
        self._heapList = []
        itemsToExplore = []
        for item in itemsToKeep:
            if self._utilityBinArraySU[item] >= self._minUtil:
                itemsToExplore.append(item)
        commonitems = []
        for i in range(self._dataset.maxItem):
            commonitems.append(i)
        self.backtrackingEFIM(self._dataset.getTransactions(), itemsToKeep, itemsToExplore, 0)
        finalMemory = psutil.virtual_memory()[3]
        memory = (finalMemory - InitialMemory) / 10000
        if memory > self._maxMemory:
            self._maxMemory = memory
        self._endTime = time.time()
        process = psutil.Process(os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        for item in self._heapList:
            self._finalPatterns[item[1]] = item[0]
        print('TOP-K mining process is completed by TKSHUIM')

    def backtrackingEFIM(self, transactionsOfP, itemsToKeep, itemsToExplore, prefixLength):
        """
        A method to mine the TKSHUIs Recursively

        :param transactionsOfP: the list of transactions containing the current prefix P
        :type transactionsOfP: list
        :param itemsToKeep: the list of secondary items in the p-projected database
        :type itemsToKeep: list
        :param itemsToExplore: the list of primary items in the p-projected database
        :type itemsToExplore: list
        :param prefixLength: current prefixLength
        :type prefixLength: int
        """
        self._candidateCount += len(itemsToExplore)
        for idx, e in enumerate(itemsToExplore):
            initialMemory = psutil.virtual_memory()[3]
            transactionsPe = []
            utilityPe = 0
            if len(transactionsOfP) == 0:
                break 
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
                                previousTransaction = Transaction(items, utilities, previousTransaction.transactionUtility + projectedTransaction.transactionUtility)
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
            self._recordCandidate(tuple(self._dataset.intTostr[item] for item in self._temp[:prefixLength + 1]))
            if utilityPe >= self._minUtil:
                self.output(prefixLength, utilityPe)
            neighbourhoodList = self.calculateNeighbourIntersection(prefixLength)
            self.useUtilityBinArraysToCalculateUpperBounds(transactionsPe, idx, itemsToKeep, neighbourhoodList)
            newItemsToKeep = []
            newItemsToExplore = []
            for l in range(idx + 1, len(itemsToKeep)):
                itemK = itemsToKeep[l]
                # a bound of 0 means that the item does not occur in the projected database, so that no itemset of
                # the database extends P U {e} with it; it is discarded even while minUtil is still 0
                if self._utilityBinArraySU[itemK] >= self._minUtil and self._utilityBinArraySU[itemK] > 0:
                    if itemK in neighbourhoodList:
                        newItemsToExplore.append(itemK)
                        newItemsToKeep.append(itemK)
                elif self._utilityBinArrayLU[itemK] >= self._minUtil and self._utilityBinArrayLU[itemK] > 0:
                    if itemK in neighbourhoodList:
                        newItemsToKeep.append(itemK)
            self.backtrackingEFIM(transactionsPe, newItemsToKeep, newItemsToExplore, prefixLength + 1)
            finalMemory = psutil.virtual_memory()[3]
            memory = (finalMemory - initialMemory) / 10000
            if self._maxMemory < memory:
                self._maxMemory = memory

    def useUtilityBinArraysToCalculateUpperBounds(self, transactionsPe, j, itemsToKeep, neighbourhoodList):
        """Compute the subtree and local utilities of the items that can extend the current itemset.

        Parameters
        ----------
        transactionsPe : list of Transaction
            The projected database of the current itemset.
        j : int
            Position of the last item of the itemset in ``itemsToKeep``.
        itemsToKeep : list of int
            The promising items.
        neighbourhoodList : list of int
            The common neighbours of the items of the itemset.
        """
        for i in range(j + 1, len(itemsToKeep)):
            item = itemsToKeep[i]
            self._utilityBinArrayLU[item] = 0
            self._utilityBinArraySU[item] = 0
        for transaction in transactionsPe:
            length = len(transaction.getItems())
            i = length - 1
            while i >= transaction.offset:
                item = transaction.getItems()[i]
                if item in itemsToKeep:
                    remainingUtility = 0
                    if self._newNamesToOldNames[item] in self._neighbours:
                        item_neighbours = self._neighbours[self._newNamesToOldNames[item]]
                        for k in range(i, length):
                            transaction_item = transaction.getItems()[k]
                            if self._newNamesToOldNames[transaction_item] in item_neighbours \
                                    and transaction_item in neighbourhoodList:
                                remainingUtility += transaction.getUtilities()[k]

                    remainingUtility += transaction.getUtilities()[i]
                    self._utilityBinArraySU[item] += remainingUtility + transaction.prefixUtility
                    self._utilityBinArrayLU[item] += transaction.transactionUtility + transaction.prefixUtility
                i -= 1

    def calculateNeighbourIntersection(self, prefixLength):
        """Return the common neighbours of the items of the current itemset.

        Parameters
        ----------
        prefixLength : int
            Index of the last item of the itemset in the internal buffer.

        Returns
        -------
        list of int
            The renamed items that are neighbours of every item of the itemset.
        """
        intersectionList = self._neighbours.get(self._temp[0])
        for i in range(1, prefixLength+1):
            intersectionList = self.intersection(self._neighbours[self._temp[i]], intersectionList)
        finalIntersectionList = []
        if intersectionList is None:
            return finalIntersectionList
        for item in intersectionList:
            if item in self._oldNamesToNewNames:
                finalIntersectionList.append(self._oldNamesToNewNames[item])
        return finalIntersectionList
    
    def output(self, tempPosition, utility):
        """Insert the current itemset with its utility into the priority queue of the top-k itemsets.

        Parameters
        ----------
        tempPosition : int
            Index of the last item of the itemset in the internal buffer.
        utility : int
            Utility of the itemset.
        """
        s1 = str()
        for i in range(0, tempPosition+1):
            s1 += self._dataset.intTostr.get((self._temp[i]))
            if i != tempPosition:
                s1 += "\t"
        self.additemset(s1, utility)

    def _isEqual(self, transaction1, transaction2):
        """Return whether two projected transactions hold the same items after their offsets.

        Parameters
        ----------
        transaction1, transaction2 : Transaction
            The transactions to compare.

        Returns
        -------
        bool
            True if the remaining items are equal.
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

    is_equal = _deprecatedMethod('_isEqual', 'is_equal')
    
    def intersection(self, lst1, lst2):
        """Return the items of ``lst1`` that also occur in ``lst2``.

        Parameters
        ----------
        lst1, lst2 : list
            The lists to intersect.

        Returns
        -------
        list
            The common items, in the order of ``lst1``.
        """
        temp = set(lst2)
        lst3 = [value for value in lst1 if value in temp]
        return lst3

    def useUtilityBinArrayToCalculateSubtreeUtilityFirstTime(self, dataset):
        """
        Scan the initial database to calculate the subtree utility of each item using a utility-bin array

        :param dataset: the transaction database
        :type dataset: Dataset
        """
        for transaction in dataset.getTransactions():
            items = transaction.getItems()
            utilities = transaction.getUtilities()
            for idx, item in enumerate(items):
                if item not in self._utilityBinArraySU:
                    self._utilityBinArraySU[item] = 0
                if self._newNamesToOldNames[item] not in self._neighbours:
                    self._utilityBinArraySU[item] += utilities[idx]
                    continue
                i = idx + 1
                sumSu = utilities[idx]
                while i < len(items):
                    if self._newNamesToOldNames[items[i]] in self._neighbours[self._newNamesToOldNames[item]]:
                        sumSu += utilities[i]
                    i += 1
                self._utilityBinArraySU[item] += sumSu

    def sortDatabase(self, transactions):
        """
        A Method to sort transaction in the order of PMU

        :param transactions: transaction of items
        :type transactions: Transaction
        :return: sorted transaction
        :rtype: Transaction
        """
        cmp_items = cmp_to_key(self._sortTransaction)
        transactions.sort(key=cmp_items)

    def _sortTransaction(self, trans1, trans2):
        """Compare two transactions for sorting, by their items from the last to the first.

        Parameters
        ----------
        trans1, trans2 : Transaction
            The transactions to compare.

        Returns
        -------
        int
            A negative number, zero or a positive number, as ``functools.cmp_to_key`` expects.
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

    sort_transaction = _deprecatedMethod('_sortTransaction', 'sort_transaction')

    def useUtilityBinArrayToCalculateLocalUtilityFirstTime(self, dataset):
        """
        A method to scan the database using utility bin array to calculate the pmus

        :param dataset: the transaction database.
        :type dataset: database
        """
        utilityMatrix = defaultdict(lambda: defaultdict(int))
        for transaction in dataset.getTransactions():
            for idx, item in enumerate(transaction.getItems()):
                pmu = transaction.getUtilities()[idx]
                if item in self._neighbours:
                    neighbors = self._neighbours[item]
                    for idn, item1 in enumerate(transaction.getItems()):
                        if item1 in neighbors:
                            pmu += transaction.getUtilities()[idn]
                if item in self._utilityBinArrayLU:
                    # self._utilityBinArrayLU[item] += transaction.getPmus()[idx]
                    self._utilityBinArrayLU[item] += pmu
                else:
                    # self._utilityBinArrayLU[item] = transaction.getPmus()[idx]
                    self._utilityBinArrayLU[item] = pmu
                utilityMatrix[item][item] += transaction.getUtilities()[idx]
                if item in self._neighbours:
                    neighbors = self._neighbours[item]
                    utility = transaction.getUtilities()[idx]
                    for i, itemj in enumerate(transaction.getItems()):
                        if (itemj != item) and (itemj in neighbors):
                            utilityMatrix[item][itemj] += (utility + transaction.getUtilities()[i])

        for item in utilityMatrix.keys():
            for itemj in utilityMatrix[item].keys():
                if itemj >= item:
                    val = utilityMatrix[item][itemj]
                    if val != 0 and val > self._minUtil:
                        if itemj == item:
                            itemset = self._dataset.intTostr[item]
                        else:
                            itemset = self._dataset.intTostr[item] + "\t" + self._dataset.intTostr[itemj]
                        self.additemset(itemset, val)

    def additemset(self, itemset, utility):
        """
        adds the itemset to the priority queue

        :param itemset: the itemset to be added

        :type itemset: str

        :param utility: utility matrix for the itemset to be added

        :type utility: numpy.array
        """
        heapq.heappush(self._heapList, (utility, itemset))
        if len(self._heapList) > self._k:
            while len(self._heapList) > self._k:
                heapq.heappop(self._heapList)
                if len(self._heapList) == 0:
                    break
            self._minUtil = heapq.nsmallest(1, self._heapList)[0][0]

    def getPatternsAsDataFrame(self):
        """Return the top-k spatial high utility patterns as a data frame, one row per pattern.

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
        dataFrame = pd.DataFrame(data, columns=['Patterns', 'Utility'])

        return dataFrame
    
    def getPatterns(self):
        """Return the top-k spatial high utility patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab character) to the utility of the pattern (int).
        """
        return self._finalPatterns

    def save(self, outFile, fileFormat="csv"):
        """Write the top-k spatial high utility patterns to a file.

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
        return self._endTime-self._startTime

    def printResults(self):
        """Print the number of top-k spatial high utility patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Top K Spatial  High Utility Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())

if __name__ == '__main__':
    _ap = str()
    if len(sys.argv) == 5 or len(sys.argv) == 6:
        if len(sys.argv) == 6:
            _ap = TKSHUIM(sys.argv[1], sys.argv[3], int(sys.argv[4]), sys.argv[5])
        if len(sys.argv) == 5:
            _ap = TKSHUIM(sys.argv[1], sys.argv[3], int(sys.argv[4]))
        _ap.mine()
        print("Top K Spatial  High Utility Patterns:", len(_ap.getPatterns()))
        _ap.save(sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS",  _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.highUtilitySpatialPattern.topk.TKSHUIM inputFile outputFile neighbourFile k [sep]")
        sys.exit(1)
