"""RHUIM: relative high utility pattern mining in transactional utility databases.

The algorithm is implemented by the class :class:`RHUIM`.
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

import pandas as pd
from deprecated import deprecated
from PAMI.relativeHighUtilityPattern.basic import abstract as _ab
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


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
            an offset pointer, used by projected transaction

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
        :return: list
        """
        return self.items

    def getUtilities(self) -> list:
        """
        A method to return utilities in transaction
        :return: list
        """
        return self.utilities

    def getLastPosition(self) -> int:
        """
        A method to return last position in a transaction
        :return: int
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

    def __init__(self, datasetPath: str, sep: str) -> None:
        self.transactions = []
        self.strToInt = {}
        self.intToStr = {}
        self.cnt = 1
        self.sep = sep
        self.createItemSets(datasetPath)

    def createItemSets(self, datasetPath: str) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        :return: None
        """
        self.transactions = []
        itemsets, utilities, utilityValues = [], [], []
        if isinstance(datasetPath, _ab._pd.DataFrame):
            _dbIO.checkColumns(datasetPath, 'RHUIM', 'utility')
            utilities, data, utilityValues = [], [], []
            if datasetPath.empty:
                print("its empty..")
            i = datasetPath.columns.values.tolist()
            if 'Transactions' in i:
                itemsets = datasetPath['Transactions'].tolist()
            if 'Utilities' in i:
                utilities = datasetPath['Utilities'].tolist()
            if 'UtilitySum' in i:
                utilityValues = datasetPath['UtilitySum'].tolist()
            for k in range(len(itemsets)):
                self.transactions.append(self.createTransaction(itemsets[k], utilities[k], utilityValues[k]))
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

    def createTransaction(self, itemSet: list, utilities: list, utilitySum: int) -> _Transaction:
        """
        A method to create Transaction from dataset given
            
        :Attributes:

        :param itemSet: represent a transactions itemset in database
        :type itemSet: list
        :param utilities: utility values of respective transaction itemSets
        :type utilities: list
        :param utilitySum: represent the sum of utility Sum
        :type utilitySum: int
        :return : Transaction.
        :rtype: Transaction
        """
        transactionUtility = utilitySum
        itemsString = itemSet
        utilityString = utilities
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
        :return; int
        """
        return self.maxItem

    def getTransactions(self) -> list:
        """
        A method to return transactions from database
        :return: list
        """
        return self.transactions


from PAMI._candidatePatterns import CandidatePatternsMixin


class RHUIM(CandidatePatternsMixin, _ab._utilityPatterns):
    r"""Relative high utility pattern mining with the RHUIM algorithm.

    RHUIM (Relative High Utility Itemset Miner) [1]_ discovers the complete set of relative high utility itemsets
    (RHUIs) in a transactional utility database. A high utility itemset may owe its utility to one item of high
    utility, whereas the items of an RHUI also earn a large share of their own utilities together, which the utility
    ratio measures. RHUIM extends the projection-based search of EFIM with bounds on this ratio, so that both
    constraints prune the search space.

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
    minUR : float or str
        Minimum utility ratio (minUR), in percent: an itemset is kept if 100 times its utility ratio is at least
        minUR. A str is converted with ``float``.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("RHUIM", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
       - ``minUtil``: a number greater than 0 (a utility).
       - ``minUR``: a number in (0, 100] (percent).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    EFIM : High utility itemsets without the ratio constraint.
    GPUEFIM : Relative high utility itemsets on a GPU (:mod:`PAMI.relativeHighUtilityPattern.parallel.cuREFIM`).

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

    The utility ratio of an itemset :math:`X` with at least two items is
    :math:`ur(X) = u(X) / \sum_{i \in X} u(\{i\})`, the share of the utility of its items that the items earn together;
    it lies in (0, 1] and, like the all-confidence of frequent patterns, does not depend on the transactions that contain
    none of the items (it is null-invariant). In this implementation the ratio of a single item is 1. An itemset is an RHUI if
    :math:`u(X) \geq minUtil` and :math:`100 \cdot ur(X) \geq minUR`.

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

    At minUtil = 20 and minUR = 70, the RHUIs are {bread, milk} (ratio 21/23 = 0.913), {bread, butter} (21/25 = 0.84)
    and {butter, milk} (22/30 = 0.733), whereas {bread, butter, milk} (25/39 = 0.641) fails minUR.

    The complete program was written by Pradeep Pallikila under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    RHUIM performs the depth-first search of EFIM over projected databases, using transaction merging and the
    local and subtree utilities as upper bounds, and it additionally divides these bounds by the summed item
    utilities of each extension so that minUR prunes the search as well. The algorithm has the following steps.

    1. *Local utility of the items.* One scan of the database computes, with a utility-bin array, the TWU (the
       local utility at the root) of every item. The items whose TWU is below minUtil are removed from the
       transactions, since no superset of them is a HUI, and the remaining items are renamed in ascending order of
       TWU, which fixes the order :math:`\succ` in which the patterns are extended.
    2. *Sorting and subtree utility.* The transactions are sorted so that identical transactions are adjacent, and
       empty transactions are dropped. A second utility-bin scan computes the utility :math:`u(\{i\})` of every
       item and its subtree utility :math:`su(\{i\})`, the sum, over the transactions that contain :math:`i`, of the
       utility of :math:`i` and of the items that follow it. The tests of step 4 are applied with the empty prefix,
       for which :math:`U_i = u(\{i\})`: an item is a primary item of the root if :math:`su(\{i\}) \geq minUtil` and
       :math:`100 \cdot su(\{i\}) / u(\{i\}) \geq minUR`, and a secondary item if its TWU satisfies the same two
       conditions.
    3. *Projection and merging.* For every primary item :math:`e` of a prefix :math:`P`, the transactions of
       :math:`P` that contain :math:`e` are projected onto the items after :math:`e`, and consecutive projected
       transactions with the same items are merged by adding their utilities. The utility :math:`u(P \cup \{e\})` is
       accumulated during the projection, and :math:`P \cup \{e\}` is the candidate whose utility and utility ratio
       are tested; it is output if :math:`u(P \cup \{e\}) \geq minUtil` and
       :math:`100 \cdot ur(P \cup \{e\}) \geq minUR`.
    4. *Bounds of the extensions.* A utility-bin scan of the projected database computes, for every secondary item
       :math:`k` after :math:`e`, the local utility :math:`lu(P \cup \{e\}, k)` and the subtree utility
       :math:`su(P \cup \{e\}, k)`. With :math:`U_k = \sum_{i \in P \cup \{e, k\}} u(\{i\})`, the item :math:`k` becomes
       a primary item if :math:`su \geq minUtil` and :math:`100 \cdot su / U_k \geq minUR`, and it remains a
       secondary item if the same two conditions hold for :math:`lu`; otherwise it is removed from the branch.
    5. *Recursion and termination.* The search recurses on :math:`P \cup \{e\}` with the new primary and secondary
       items, and a branch ends when it has no primary item.

    *Pruning.* The bounds are safe because, for every extension :math:`Z` of :math:`P \cup \{e, k\}` in the order
    :math:`\succ`, :math:`u(Z) \leq su(P \cup \{e\}, k) \leq lu(P \cup \{e\}, k)`, as in EFIM, whereas the
    denominator of :math:`ur(Z)` is at least :math:`U_k`, since it adds the utilities of more items. Hence
    :math:`ur(Z) \leq su / U_k`, and an item that fails either condition cannot complete an RHUI. At the root both
    ratio bounds are at least 1, since :math:`su(\{i\}) \geq u(\{i\})`, so that the ratio test prunes there only
    if minUR exceeds 100, in which case no itemset is an RHUI.

    *Running example* (the database of the Examples, minUtil = 20, minUR = 70). The TWUs are bread 49, milk 43,
    butter 31 and jam 13, so jam is removed and the order is butter, milk, bread. The subtree utilities are butter 31,
    milk 21 and bread 9, so butter and milk are the primary items. In the projection of {butter}, milk has subtree
    utility 25 and ratio bound :math:`25 / (16 + 14) = 0.83`, and bread has 21 and :math:`21 / (16 + 9) = 0.84`; both
    are explored, yielding {butter, milk} (22, 0.733) and {butter, bread} (21, 0.84). In the projection of
    {butter, milk}, bread has subtree utility 25 but ratio bound :math:`25 / 39 = 0.64`, so {butter, milk, bread} is
    pruned without being tested. The projection of {milk} yields {milk, bread} (21, 0.913). The candidates are
    {butter}, {milk} and these three pairs, so :meth:`getNumberOfCandidates` returns 5.

    References
    ----------
    .. [1] R. U. Kiran, P. Pallikila, J. M. Luna, P. Fournier-Viger, M. Toyoda and P. K. Reddy, "Discovering
       relative high utility itemsets in very large transactional databases using null-invariant measure,"
       in *Proc. IEEE International Conference on Big Data (Big Data)*, 2021, pp. 252-262.
       https://doi.org/10.1109/BigData52589.2021.9672064

    Examples
    --------
    >>> rows = ["bread milk:5:3 2", "bread butter milk:13:1 8 4", "bread butter:6:2 4",
    ...         "bread milk jam:13:1 2 10", "bread butter milk:12:2 4 6"]
    >>> with open("utilityDatabase.txt", "w") as f:
    ...     _ = f.write("\n".join(rows) + "\n")
    >>> from PAMI.relativeHighUtilityPattern.basic.RHUIM import RHUIM
    >>> miner = RHUIM("utilityDatabase.txt", minUtil=20, minUR=70, sep=" ")
    >>> miner.mine()
    Relative High Utility patterns were generated successfully using RHUIM algorithm
    >>> for pattern, (utility, ratio) in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), utility, round(ratio, 3))
    'butter\tbread' 21 0.84
    'butter\tmilk' 22 0.733
    'milk\tbread' 21 0.913

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``, ``Utility``
    and ``UtilityRatio``:

    >>> miner.save("relativeHighUtilityPatterns.txt", fileFormat="txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (3, 3)

    From a terminal, the program reads ``inputFile``, mines it with the integer ``minUtil`` and the
    float ``minUR`` and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of
    the items:

    .. code-block:: console

       $ python -m PAMI.relativeHighUtilityPattern.basic.RHUIM inputFile outputFile minUtil minUR [sep]
    """

    _candidateCount = 0
    _patternCount = int()
    _maxMemory = 0
    _startTime = float()
    _endTime = float()
    _iFile = " "
    oFile = " "
    _nFile = " "
    _lno = 0
    _sep = "\t"
    _minUtil = 0
    _minUR = 0
    _memoryUSS = float()
    _memoryRSS = float()
    _dataset = None

    def __init__(self, iFile: str, minUtil: int, minUR: float, sep: str = "\t") -> None:
        self._temp = [0] * 5000
        self._relativeHighUtilityItemSets = []
        self._utilityBinArrayLU = {}
        self._utilityBinArraySU = {}
        self._oldNamesToNewNames = {}
        self._newNamesToOldNames = {}
        self._singleItemSetsUtilities = {}
        self._strToInt = {}
        self._intToStr = {}
        self._finalPatterns = {}
        super().__init__(iFile, minUtil, minUR, sep)

    def startMine(self) -> None:
        """Mine the complete set of relative high utility patterns.

        Kept for compatibility; it calls :meth:`mine`.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of relative high utility patterns from the input database.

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
        self._dataset = _Dataset(self._iFile, self._sep)
        self._finalPatterns = {}
        self._useUtilityBinArrayToCalculateLocalUtilityFirstTime(self._dataset)
        self._minUtil = int(self._minUtil)
        self._minUR = float(self._minUR)
        _minUtil = self._minUtil
        _minUR = self._minUR
        self._singleItemSetsUtilities = _ab._defaultdict(int)
        itemsToKeep = []
        for key in self._utilityBinArrayLU.keys():
            if self._utilityBinArrayLU[key] >= _minUtil:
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
        self._useUtilityBinArrayToCalculateSubtreeUtilityFirstTime(self._dataset)
        # the ratio test of the extensions is applied at the root as well: with an empty prefix, the summed utility
        # of the items of an extension of {item} is at least u({item})
        rootItemsToKeep = []
        itemsToExplore = []
        for item in itemsToKeep:
            singleUtility = self._singleItemSetsUtilities[item]
            if self._utilityBinArraySU[item] >= _minUtil and \
                    self._utilityBinArraySU[item] / singleUtility * 100 >= _minUR:
                itemsToExplore.append(item)
                rootItemsToKeep.append(item)
            # at the root the local utility is the TWU, stored under the name of the item before the renaming
            elif self._utilityBinArrayLU[self._newNamesToOldNames[item]] / singleUtility * 100 >= _minUR:
                rootItemsToKeep.append(item)
        itemsToKeep = rootItemsToKeep
        utilitySum = 0
        self._backTrackingRHUIM(self._dataset.getTransactions(), itemsToKeep, itemsToExplore, 0, utilitySum)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Relative High Utility patterns were generated successfully using RHUIM algorithm")

    def _backTrackingRHUIM(self, transactionsOfP: list, itemsToKeep: list, itemsToExplore: list, prefixLength: int,
                           utilitySumP: int) -> None:
        """
        A method to mine the RHUIs Recursively

        :Attributes:

        :param transactionsOfP: the list of transactions containing the current prefix P
        :type transactionsOfP: list
        :param itemsToKeep: the list of secondary items in the p-projected database
        :type itemsToKeep: list
        :param itemsToExplore: the list of primary items in the p-projected database
        :type itemsToExplore: list
        :param prefixLength: current prefixLength
        :type prefixLength: int
        :param utilitySumP: a variable to hold sum of utilities of all items in P
        :type utilitySumP int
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
            utilitySumPe = utilitySumP + self._singleItemSetsUtilities[e]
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
                                previousTransaction = _Transaction(items, utilities,
                                                                   previousTransaction.transactionUtility + projectedTransaction.transactionUtility)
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
            utility_ratio_pe = float(utilityPe / utilitySumPe)
            if (utilityPe >= self._minUtil) and (utility_ratio_pe * 100 >= self._minUR):
                self._output(prefixLength, utilityPe, utility_ratio_pe)
            self._useUtilityBinArraysToCalculateUpperBounds(transactionsPe, positionInKeep, itemsToKeep)
            newItemsToKeep = []
            newItemsToExplore = []
            # the extensions of P U {e} are the secondary items after e
            for l in range(positionInKeep + 1, len(itemsToKeep)):
                itemK = itemsToKeep[l]
                utility_sum_pek = utilitySumPe + self._singleItemSetsUtilities[itemK]
                subtree_utility_ratio = float(self._utilityBinArraySU[itemK] / utility_sum_pek)
                local_utility_ratio = float(self._utilityBinArrayLU[itemK] / utility_sum_pek)
                if self._utilityBinArraySU[itemK] >= self._minUtil and subtree_utility_ratio * 100 >= self._minUR:
                    newItemsToExplore.append(itemK)
                    newItemsToKeep.append(itemK)
                elif self._utilityBinArrayLU[itemK] >= self._minUtil and local_utility_ratio * 100 >= self._minUR:
                    newItemsToKeep.append(itemK)
            if len(transactionsPe) != 0:
                self._backTrackingRHUIM(transactionsPe, newItemsToKeep, newItemsToExplore, prefixLength + 1,
                                        utilitySumPe)

    def _useUtilityBinArraysToCalculateUpperBounds(self, transactionsPe: list, j: int, itemsToKeep: list) -> None:
        """
        A method to  calculate the subtree utility and local utility of all items that can extend itemSet P U {e}

        :Attributes:

        :param transactionsPe: transactions the projected database for P U {e}
        :type transactionsPe: list or Dataset
        :param j: the position of e in the list of secondary items itemsToKeep
        :type j:int
        :param itemsToKeep :the list of promising items
        :type itemsToKeep: list or Dataset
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

    def _output(self, tempPosition: int, utility: int, utilityRatio: float) -> None:
        """
         Method to print relative high utility itemSet

         :Attributes:

         :param tempPosition: position of last item 
         :type tempPosition : int 
         :param utility: total utility of itemSet
         :type utility: int
         :param utilityRatio: utility ratio of an itemSet
         :type utilityRatio: float
         :return: None
        """
        self._patternCount += 1
        s1 = str()
        for i in range(0, tempPosition + 1):
            s1 += self._dataset.intToStr.get((self._temp[i]))
            if i != tempPosition:
                s1 += "\t"
        self._finalPatterns[s1] = [utility, utilityRatio]

    def _isEqual(self, transaction1: _Transaction, transaction2: _Transaction) -> bool:
        """
         A method to Check if two transaction are identical

         :Attributes:

         :param  transaction1: the first transaction.
         :type  transaction1: Transaction
         :param  transaction2:   The second transaction.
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

    def _useUtilityBinArrayToCalculateSubtreeUtilityFirstTime(self, dataset: _Dataset) -> None:
        """
        Scan the initial database to calculate the subtree utility of each item using a utility-bin array

        :Attributes:

        :param dataset: the transaction database
        :type dataset: Dataset
        :return: None
        """
        for transaction in dataset.getTransactions():
            sumSU = 0
            i = len(transaction.getItems()) - 1
            while i >= 0:
                item = transaction.getItems()[i]
                currentUtility = transaction.getUtilities()[i]
                sumSU += currentUtility
                self._singleItemSetsUtilities[item] += currentUtility
                if item in self._utilityBinArraySU.keys():
                    self._utilityBinArraySU[item] += sumSU
                else:
                    self._utilityBinArraySU[item] = sumSU
                i -= 1

    def sortDatabase(self, transactions: list) -> None:
        """
        A Method to sort transaction

        :Attributes:

        :param transactions: transaction of items
        :type transactions: list
        :return: sorted transactions.
        :rtype: Transactions or list
        """
        cmp_items = _ab._functools.cmp_to_key(self._sortTransaction)
        transactions.sort(key=cmp_items)

    def _sortTransaction(self, trans1: _Transaction, trans2: _Transaction) -> int:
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

    def _useUtilityBinArrayToCalculateLocalUtilityFirstTime(self, dataset: _Dataset) -> None:
        """
        A method to calculate local utility of single itemSets

        :Attributes:

        :param dataset: the transaction database.
        :type dataset: database
        :return: None

        """
        for transaction in dataset.getTransactions():
            for item in transaction.getItems():
                if item in self._utilityBinArrayLU:
                    self._utilityBinArrayLU[item] += transaction.transactionUtility
                else:
                    self._utilityBinArrayLU[item] = transaction.transactionUtility

    def getPatternsAsDataFrame(self) -> _ab._pd.DataFrame:
        """Return the relative high utility patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Utility``, ``UtilityRatio``:

            * ``Utility`` (int) -- utility of the pattern
            * ``UtilityRatio`` (float) -- utility ratio of the pattern
        """
        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b[0], b[1]])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Utility', 'UtilityRatio'])

        return dataFrame

    def getPatterns(self) -> dict:
        """Return the relative high utility patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab character) to the utility and the utility ratio of the pattern (list of an int and a float).
        """
        return self._finalPatterns

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the relative high utility patterns to a file.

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
            patternsAndSupport = x.strip() + ":" + str(y[0]) + ":" + str(y[1])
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
        """Print the number of relative high utility patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Relative Utility Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == '__main__':
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:  #includes separator
            _ap = RHUIM(_ab._sys.argv[1], int(_ab._sys.argv[3]), float(_ab._sys.argv[4]), _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:  #takes "\t" as a separator
            _ap = RHUIM(_ab._sys.argv[1], int(_ab._sys.argv[3]), float(_ab._sys.argv[4]))
        _ap.mine()
        print("Total number of Relative High Utility Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.relativeHighUtilityPattern.basic.RHUIM inputFile outputFile minUtil minUR [sep]")
        _ab._sys.exit(1)
