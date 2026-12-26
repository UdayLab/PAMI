"""EFIM: high utility pattern mining in transactional utility databases.

The algorithm is implemented by the class :class:`EFIM`.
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

from PAMI.highUtilityPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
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
        prefixUtility:
            prefix Utility values of item
        offset:
            an offset pointer, used by projected transactions
    :Methods:

        projectedTransaction(offsetE):
            A method to create new Transaction from existing starting from offsetE until the end
        getItems():
            return items in transaction
        getUtilities():
            return utilities in transaction
        getLastPosition():
            return last position in a transaction
        removeUnpromisingItems():
            A method to remove items which are having low values when compared with minUtil
        insertionSort():
            A method to sort all items in the transaction
    """
    offset = 0
    prefixUtility = 0

    def __init__(self, items: list, utilities: list, transactionUtility: int) -> None:
        self.items = items
        self.utilities = utilities
        self.transactionUtility = transactionUtility

    def projectTransaction(self, offsetE: int) -> '_Transaction':
        """
        A method to create new Transaction from existing transaction starting from offsetE until the end
        :param offsetE: an offset over the original transaction for projecting the transaction
        :type offsetE: int
        :return: a new transaction after projecting the transaction starting from offsetE until the end of the transaction
        :rtype: _Transaction
        """
        new_transaction = _Transaction(self.items, self.utilities, self.transactionUtility)
        utilityE = self.utilities[offsetE]
        new_transaction.prefixUtility = self.prefixUtility + utilityE
        new_transaction.transactionUtility = self.transactionUtility - utilityE
        for i in range(self.offset, offsetE):
            new_transaction.transactionUtility -= self.utilities[i]
        new_transaction.offset = offsetE + 1
        return new_transaction

    def getItems(self) -> list:
        """
        A method to return items in transaction
        :return: list of items in transaction after projecting the transaction starting from offsetE until the end of the transaction
        :rtype: list
        """
        return self.items

    def getUtilities(self) -> list:
        """
        A method to return utilities in transaction
        :return: list of utilities in transaction
        :rtype: list
        """
        return self.utilities

    def getLastPosition(self) -> int:
        """
        A method to return last position in a transaction
        :return: last position in a transaction after projecting the transaction starting from offsetE until the end of the transaction
        :rtype: int
        """

        return len(self.items) - 1

    def removeUnpromisingItems(self, oldNamesToNewNames: dict) -> None:
        """
        A method to remove items which are not present in the map passed to the function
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
    transactions = []
    maxItem = 0
    
    def __init__(self,datasetPath: Union[str, _ab._pd.DataFrame], sep: str) -> None:
        self.strToInt = {}
        self.intToStr = {}
        self.transactions = []
        self.maxItem = 0
        self.cnt = 1
        self.sep = sep
        self.createItemsets(datasetPath)
        self.Database = []

    def createItemsets(self, datasetPath: Union[str, _ab._pd.DataFrame]) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        :param datasetPath: It represents the peth for the dataset
        :type datasetPath: str
        :return: None
        """

        if isinstance(datasetPath, _ab._pd.DataFrame):
            _dbIO.checkColumns(datasetPath, 'EFIM', 'utility')
            utilities, data, transactionUtility = [], [], []
            if datasetPath.empty:
                print("its empty..")
            i = datasetPath.columns.values.tolist()
            if 'Transactions' in i:
                data = datasetPath['Transactions'].tolist()
            if 'Utilities' in i:
                utilities = datasetPath['Utilities'].tolist()
            if 'UtilitySum' in i:
                transactionUtility = datasetPath['UtilitySum'].tolist()
            for k in range(len(data)):
                self.transactions.append(self.createTransaction(data[k], utilities[k], transactionUtility[k]))
        if isinstance(datasetPath, str):
            if _ab._validators.url(datasetPath):
                data = _dbIO.openUrl(datasetPath, self.sep)
                for line in data:
                    if not line.strip():
                        continue
                    line = line.decode("utf-8")
                    trans_list = line.strip().split(':')
                    transactionUtility = int(trans_list[1])
                    itemsString = trans_list[0].strip().split(self.sep)
                    itemsString = [x for x in itemsString if x]
                    utilityString = trans_list[2].strip().split(self.sep)
                    utilityString = [x for x in utilityString if x]
                    self.transactions.append(self.createTransaction(itemsString, utilityString, transactionUtility))
            else:
                try:
                    with _dbIO.openDatabase(datasetPath, self.sep) as f:
                        for line in f:
                            if not line.strip():
                                continue
                            trans_list = line.strip().split(':')
                            transactionUtility = int(trans_list[1])
                            itemsString = trans_list[0].strip().split(self.sep)
                            itemsString = [x for x in itemsString if x]
                            utilityString = trans_list[2].strip().split(self.sep)
                            utilityString = [x for x in utilityString if x]
                            self.transactions.append(
                                self.createTransaction(itemsString, utilityString, transactionUtility))

                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def createTransaction(self, itemsString: list, utilityString: list, transactionUtility: int) -> '_Transaction':
        """
        A method to create Transaction from dataset given
        :param itemsString: List of strings representing transactions
        :type itemsString: list
        :param utilityString: List of strings representing utility
        :type utilityString: list
        :param transactionUtility: Integer representing transaction utility
        :type transactionUtility: int
        :return: created Transaction from the given dataset
        :rtype: _Transaction
        """


        '''trans_list = line.strip().split(':')
        transactionUtility = int(trans_list[1])
        itemsString = trans_list[0].strip().split(self.sep)
        itemsString = [x for x in itemsString if x]
        utilityString = trans_list[2].strip().split(self.sep)
        utilityString = [x for x in utilityString if x]'''
        items = []
        utilities = []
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
        return _Transaction(items, utilities, transactionUtility)

    def getMaxItem(self) -> int:
        """
        A method to return name of the largest item
        :return: the largest item
        :rtype: int
        """
        return self.maxItem

    def getTransactions(self) -> list:
        """
        A method to return transactions from database
        :return: the list of transactions from database
        :rtype: list
        """
        return self.transactions


from PAMI._candidatePatterns import CandidatePatternsMixin


class EFIM(CandidatePatternsMixin, _ab._utilityPatterns):
    r"""High utility pattern mining with the EFIM algorithm.

    EFIM (EFficient high-utility Itemset Mining) [1]_ discovers the complete set of high utility itemsets (HUIs) in a
    transactional utility database by a depth-first search over projected databases. It bounds the search with two
    upper bounds that are tighter than the transaction-weighted utility (TWU), namely the local utility and the
    subtree utility, computes both in linear time with utility-bin arrays, and merges identical projected
    transactions, which reduces the size of the projected databases.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input utility database: the name or URL of a file, or a data frame. Each line of a text file is one
        transaction of the form ``items:transactionUtility:utilities``, in which ``items`` and ``utilities`` are
        lists separated by ``sep`` and ``transactionUtility`` is the sum of the utilities of the transaction, e.g.
        ``bread milk:5:3 2`` for ``sep=' '``. Files in the parquet, feather, json, jsonl and xlsx formats are
        converted to lines of this form, and the format is detected from the extension. A data frame has the columns
        ``Transactions`` (lists of items), ``Utilities`` (lists of utilities) and ``UtilitySum`` (transaction
        utilities).
    minUtil : int
        Minimum utility (minUtil), compared with the sum of the utilities of a pattern. The value is converted with
        ``int``.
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

    oFile : str or None
        Name of the file written by the latest call of :meth:`save` in a text format; None before such a call.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("EFIM", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
       - ``minUtil``: a number greater than 0 (a utility).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    HMiner : Compact utility lists with transaction merging.
    UPGrowth : Two-phase mining over the UP-tree.
    efimParallel : EFIM with a level-wise search that can run in parallel.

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

    The local utility of an item :math:`z` with respect to an itemset :math:`\alpha` is
    :math:`lu(\alpha, z) = \sum_{T \ni \alpha \cup \{z\}} [u(\alpha, T) + re(\alpha, T)]`, where :math:`re(\alpha, T)` is
    the utility of the items that follow :math:`\alpha` in the processing order of :math:`T`. The subtree utility
    :math:`su(\alpha, z)` sums :math:`u(\alpha, T) + u(z, T)` and the utilities of the items after :math:`z` in the
    transactions that contain :math:`\alpha \cup \{z\}`. An item with :math:`su(\alpha, z) \geq minUtil` is a primary item
    and is used to extend :math:`\alpha`; an item with :math:`lu(\alpha, z) \geq minUtil` is a secondary item and is kept
    in the projected database.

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

    For example, :math:`u(\{bread, milk\}) = 5 + 5 + 3 + 8 = 21` and
    :math:`TWU(\{bread, milk\}) = 5 + 13 + 13 + 12 = 43`. At minUtil = 20 the HUIs are {bread, milk} (21),
    {bread, butter} (21), {butter, milk} (22) and {bread, butter, milk} (25). No single item is a HUI, since the largest
    utility of an item is :math:`u(\{butter\}) = 16`, which shows that utility is not anti-monotone.

    The complete program was written by Pradeep Pallikila under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    EFIM explores the itemset lattice depth-first in a fixed total order of the items, and evaluates the extensions of
    a prefix :math:`\alpha` in the :math:`\alpha`-projected database, whose transactions keep only the items that follow
    the last item of :math:`\alpha`. The algorithm has the following steps.

    1. *TWU of the items.* One scan of the database computes the TWU of every item in a utility-bin array (a
       dictionary from an item to a value). The items whose TWU is below minUtil are removed from every transaction,
       and their utilities are subtracted from its transaction utility, since no HUI contains them. The remaining
       items are renamed 1, 2, ... in ascending order of TWU, and the items of every transaction are sorted by these
       names, which is the processing order of the search.
    2. *Sorting of the database and the first bounds.* The transactions are sorted by a total order that compares
       their items from the last to the first, so that transactions with the same items are adjacent; empty
       transactions are dropped, and the transactions with the same items are merged into one, whose utilities and
       transaction utility are the sums of theirs. A second scan fills the utility-bin array of the subtree utility
       :math:`su(\emptyset, z)` of every item :math:`z`. The items with :math:`su(\emptyset, z) \geq minUtil` are the
       primary items of the first level, whereas every item kept in step 1 is a secondary item.
    3. *Projection and transaction merging.* For a prefix :math:`\alpha` and each of its primary items :math:`e`, one
       scan of the :math:`\alpha`-projected database sums, over the transactions that contain :math:`e`, their prefix
       utility :math:`u(\alpha, T)` and :math:`u(e, T)`, which gives :math:`u(\alpha \cup \{e\})`. The part of each such
       transaction after :math:`e` becomes a transaction of the :math:`(\alpha \cup \{e\})`-projected database with the
       prefix utility :math:`u(\alpha \cup \{e\}, T)`; a transaction in which :math:`e` is the last item contributes
       its utility but is not projected. Consecutive projected transactions with the same items are merged into one,
       whose utilities, prefix utility and transaction utility are the sums of theirs. Every
       :math:`\alpha \cup \{e\}` is a candidate, and it is output as a HUI if its utility is at least minUtil.
    4. *Upper bounds and pruning.* One scan of the :math:`(\alpha \cup \{e\})`-projected database computes, with the
       two utility-bin arrays, :math:`su(\alpha \cup \{e\}, z)` and :math:`lu(\alpha \cup \{e\}, z)` for every secondary
       item :math:`z` after :math:`e`. An item with :math:`su \geq minUtil` becomes a primary item of the next level,
       an item with only :math:`lu \geq minUtil` stays a secondary item, and every other item is discarded. The
       pruning is safe, since :math:`u(Y) \leq su(\alpha, z)` for every itemset :math:`Y` that extends
       :math:`\alpha \cup \{z\}` with items after :math:`z`, and :math:`u(Y) \leq lu(\alpha, z)` for every extension
       :math:`Y` of :math:`\alpha` that contains :math:`z` [1]_, which implies that no HUI is lost.
    5. *Recursion and termination.* The search recurses on every :math:`\alpha \cup \{e\}` whose projected database is
       not empty, and a branch ends when it has no primary item. The HUIs, with their items in the processing order
       (ascending TWU), are returned by :meth:`getPatterns`.

    *Invariant.* Every transaction of the :math:`\alpha`-projected database contains :math:`\alpha`, holds only items
    that follow the last item of :math:`\alpha` in the processing order and stores :math:`u(\alpha, T)` as its prefix
    utility; every itemset is therefore enumerated at most once, as an extension of its prefix in that order.

    *Running example* (the database of the Examples, minUtil = 20). The TWUs are bread 49, milk 43, butter 31 and
    jam 13, so jam is removed (the transaction utility of transaction 4 falls from 13 to 3), and the processing order
    is butter, milk, bread. Transactions 2 and 5 then hold the same items, and so do transactions 1 and 4, so that
    the sorted database is merged into three transactions: (milk 4, bread 4), (butter 12, milk 10, bread 3) and
    (butter 4, bread 2). The subtree utilities are butter 31, milk 21 and bread 9, so butter and milk are
    the primary items of the first level and bread is only a secondary item. The {butter}-projected database has two
    transactions, (milk 10, bread 3), from the merged transactions 2 and 5, and (bread 2), from transaction 3;
    although :math:`u(\{butter\}) = 16` is below minUtil, milk and bread are both primary items, which yields
    {butter, milk} (22), {butter, bread} (21) and, in the {butter, milk}-projected database, {butter, milk, bread}
    (25). The {milk}-projected database merges its two transactions into (bread 7), and :math:`u(\{milk\}) = 14`,
    whereas {milk, bread} has utility 21. The candidates are {butter}, {milk} and these four extensions, so
    :meth:`getNumberOfCandidates` returns 6, and four HUIs are found.

    References
    ----------
    .. [1] S. Zida, P. Fournier-Viger, J. C.-W. Lin, C.-W. Wu and V. S. Tseng, "EFIM: a fast and memory efficient
       algorithm for high-utility itemset mining," *Knowledge and Information Systems*, vol. 51, no. 2,
       pp. 595-625, 2017. https://doi.org/10.1007/s10115-016-0986-0

    Examples
    --------
    >>> rows = ["bread milk:5:3 2", "bread butter milk:13:1 8 4", "bread butter:6:2 4",
    ...         "bread milk jam:13:1 2 10", "bread butter milk:12:2 4 6"]
    >>> with open("utilityDatabase.txt", "w") as f:
    ...     _ = f.write("\n".join(rows) + "\n")
    >>> from PAMI.highUtilityPattern.basic.EFIM import EFIM
    >>> miner = EFIM("utilityDatabase.txt", minUtil=20, sep=" ")
    >>> miner.mine()
    High Utility patterns were generated successfully using EFIM algorithm
    >>> for pattern, utility in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), repr(utility))
    'butter\tbread' 21
    'butter\tmilk' 22
    'butter\tmilk\tbread' 25
    'milk\tbread' 21

    The keys of :meth:`getPatterns` are the items joined by a tab, and the utilities are ints. The patterns can also
    be written to a file, or returned as a data frame with the columns ``Patterns`` and ``Utility``:

    >>> miner.save("highUtilityPatterns.txt", fileFormat="txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the program reads ``inputFile``, mines it with the integer ``minUtil`` and writes the
    patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.highUtilityPattern.basic.EFIM inputFile outputFile minUtil [sep]
    """

    _highUtilityitemSets = []
    _candidateCount = 0
    _utilityBinArrayLU = {}
    _utilityBinArraySU = {}
    _oldNamesToNewNames = {}
    _newNamesToOldNames = {}
    _strToInt = {}
    _intToStr = {}
    _Neighbours = {}
    _temp = [0] * 5000
    _patternCount = int()
    _maxMemory = 0
    #_startTime = float()
    _endTime = float()
    _finalPatterns = {}
    _iFile = " "
    _nFile = " "
    _lno = 0
    _sep = "\t"
    _minUtil = 0
    _memoryUSS = float()
    _memoryRSS = float()
    _startTime = _ab._time.time()

    def __init__(self, iFile, minUtil, sep="\t") -> None:
        super().__init__(iFile, minUtil, sep)
        self.oFile = None
        self._dataset = None
        self._sep = sep
        self._highUtilityitemSets = []
        self._candidateCount = 0
        self._utilityBinArrayLU = {}
        self._utilityBinArraySU = {}
        self._oldNamesToNewNames = {}
        self._newNamesToOldNames = {}
        self._strToInt = {}
        self._intToStr = {}
        self._Neighbours = {}
        self._temp = [0] * 5000
        self._patternCount = 0
        self._maxMemory = 0
        self._endTime = float()
        self._finalPatterns = {}
        self._lno = 0
        self._memoryUSS = float()
        self._memoryRSS = float()

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of high utility patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of high utility patterns from the input database.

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
        self._candidateCount = 0
        self._utilityBinArrayLU = {}
        self._utilityBinArraySU = {}
        self._oldNamesToNewNames = {}
        self._newNamesToOldNames = {}
        self._temp = [0] * 5000
        self._patternCount = 0
        self._finalPatterns = {}
        self._dataset = _Dataset(self._iFile, self._sep)
        self._useUtilityBinArrayToCalculateLocalUtilityFirstTime(self._dataset)
        self._minUtil = int(self._minUtil)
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
        self._dataset.transactions = self._mergeIdenticalTransactions(
            self._dataset.transactions[emptyTransactionCount:])
        self._useUtilityBinArrayToCalculateSubtreeUtilityFirstTime(self._dataset)
        itemsToExplore = []
        for item in itemsToKeep:
            if self._utilityBinArraySU[item] >= self._minUtil:
                itemsToExplore.append(item)
        self._backTrackingEFIM(self._dataset.getTransactions(), itemsToKeep, itemsToExplore, 0)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("High Utility patterns were generated successfully using EFIM algorithm")

    def _backTrackingEFIM(self, transactionsOfP: list, itemsToKeep: list, itemsToExplore: list, prefixLength: int) -> None:
        """
        A method to mine the HUIs Recursively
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
        # the primary items are a subsequence of the secondary items, so that the position of each primary item
        # among the secondary items is found by advancing one pointer
        positionInKeep = -1
        for e in itemsToExplore:
            positionInKeep += 1
            while itemsToKeep[positionInKeep] != e:
                positionInKeep += 1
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
            self._useUtilityBinArraysToCalculateUpperBounds(transactionsPe, positionInKeep, itemsToKeep)
            newItemsToKeep = []
            newItemsToExplore = []
            # the extensions of P U {e} are the secondary items after e
            for l in range(positionInKeep + 1, len(itemsToKeep)):
                itemK = itemsToKeep[l]
                if self._utilityBinArraySU[itemK] >= self._minUtil:
                    newItemsToExplore.append(itemK)
                    newItemsToKeep.append(itemK)
                elif self._utilityBinArrayLU[itemK] >= self._minUtil:
                    newItemsToKeep.append(itemK)
            if len(transactionsPe) != 0:
                self._backTrackingEFIM(transactionsPe, newItemsToKeep, newItemsToExplore, prefixLength + 1)

    @staticmethod
    def _mergeIdenticalTransactions(transactions: list) -> list:
        """
        Merge the identical transactions of the sorted database into one, as EFIM does before the first projection
        :param transactions: the transactions, sorted so that transactions with the same items are adjacent
        :type transactions: list
        :return: the transactions, each with the summed utilities of the identical transactions it replaces
        :rtype: list
        """
        merged = []
        for transaction in transactions:
            if merged and merged[-1].items == transaction.items:
                previous = merged[-1]
                previous.utilities = [x + y for x, y in zip(previous.utilities, transaction.utilities)]
                previous.transactionUtility += transaction.transactionUtility
            else:
                merged.append(transaction)
        return merged

    def _useUtilityBinArraysToCalculateUpperBounds(self, transactionsPe: list, j: int, itemsToKeep: list) -> None:
        """
        A method to  calculate the subtree utility and local utility of all items that can extend itemSet P U {e}
        :param transactionsPe: transactions the projected database for P U {e}
        :type transactionsPe: list
        :param j: the position of e in the list of secondary items itemsToKeep
        :type j:int
        :param itemsToKeep :the list of promising items
        :type itemsToKeep: list
        :return: None
        """
        extensions = set(itemsToKeep[j + 1:])
        for item in extensions:
            self._utilityBinArrayLU[item] = 0
            self._utilityBinArraySU[item] = 0
        for transaction in transactionsPe:
            sumRemainingUtility = 0
            i = len(transaction.getItems()) - 1
            while i >= transaction.offset:
                item = transaction.getItems()[i]
                if item in extensions:
                    sumRemainingUtility += transaction.getUtilities()[i]
                    self._utilityBinArraySU[item] += sumRemainingUtility + transaction.prefixUtility
                    self._utilityBinArrayLU[item] += transaction.transactionUtility + transaction.prefixUtility
                i -= 1

    def _output(self, tempPosition: int, utility: int) -> None:
        """
        Method to print high utility items
        :param tempPosition: position of last item
        :type tempPosition : int
        :param utility: total utility of itemSet
        :type utility: int
        :return: None
        """
        self._patternCount += 1
        s1 = str()
        for i in range(0, tempPosition+1):
            s1 += self._dataset.intToStr.get((self._temp[i]))
            if i != tempPosition:
                s1 += "\t"
        self._finalPatterns[s1] = utility

    def _isEqual(self, transaction1: '_Transaction', transaction2: '_Transaction') -> bool:
        """
         A method to Check if two transaction are identical
         :param  transaction1: the first transaction
         :type  transaction1: Trans
         :param  transaction2:    the second transaction
         :type  transaction2: Trans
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

    def _useUtilityBinArrayToCalculateSubtreeUtilityFirstTime(self, dataset: '_Dataset') -> None:
        """
        Scan the initial database to calculate the subtree utility of each item using a utility-bin array
        :param dataset: the transaction database
        :type dataset: list
        :return: None
        """
        for transaction in dataset.getTransactions():
            sumSU = 0
            i = len(transaction.getItems()) - 1
            while i >= 0:
                item = transaction.getItems()[i]
                sumSU += transaction.getUtilities()[i]
                if item in self._utilityBinArraySU.keys():
                    self._utilityBinArraySU[item] += sumSU
                else:
                    self._utilityBinArraySU[item] = sumSU
                i -= 1

    def _sortDatabase(self, transactions: list) -> None:
        """
        A Method to sort transactions
        :param transactions: transaction of items
        :type transactions: Transaction
        :return: None
        """
        cmp_items = _ab._functools.cmp_to_key(self.sort_transaction)
        transactions.sort(key=cmp_items)

    def sort_transaction(self, trans1: '_Transaction', trans2: '_Transaction') -> int:
        """
        A Method to sort transaction
        :param trans1: the first transaction
        :type trans1: Trans
        :param trans2:the second transaction
        :type trans2: Trans
        :return: sorted transaction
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

    def _useUtilityBinArrayToCalculateLocalUtilityFirstTime(self, dataset: '_Dataset') -> None:
        """
        A method to calculate local utility of single itemset
        :param dataset: the transaction database
        :type dataset: dataset
        :return: None
        """
        for transaction in dataset.getTransactions():
            for item in transaction.getItems():
                if item in self._utilityBinArrayLU:
                    self._utilityBinArrayLU[item] += transaction.transactionUtility
                else:
                    self._utilityBinArrayLU[item] = transaction.transactionUtility

    def getPatternsAsDataFrame(self) -> '_pd.DataFrame':
        """Return the high utility patterns as a data frame, one row per pattern.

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
    
    def getPatterns(self) -> dict:
        """Return the high utility patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab character) to the utility of the pattern (int).
        """
        return self._finalPatterns

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the high utility patterns to a file.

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
        return self._endTime-self._startTime

    def printResults(self) -> None:
        """Print the number of high utility patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of High Utility Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == '__main__':
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:    #includes separator
            _ap = EFIM(_ab._sys.argv[1], int(_ab._sys.argv[3]), _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:    #takes "\t" as a separator
            _ap = EFIM(_ab._sys.argv[1], int(_ab._sys.argv[3]))
        _ap.mine()
        print("Total number of High Utility Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS",  _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.highUtilityPattern.basic.EFIM inputFile outputFile minUtil [sep]")
        _ab._sys.exit(1)
