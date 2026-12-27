"""SHUFIM: spatial high utility-frequent pattern mining in spatiotemporal utility databases.

The algorithm is implemented by the class :class:`SHUFIM`.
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
from PAMI.highUtilityGeoreferencedFrequentPattern.basic import abstract as _ab
from functools import cmp_to_key as _comToKey
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO

class _Transaction:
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
        support:
            maintains the support of the transaction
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
        getSupport():
            returns the support of the transaction
    """
    offset = 0
    prefixUtility = 0
    support = 1
    
    def __init__(self, items, utilities, transactionUtility, pmus=None):
        self.items = items
        self.utilities = utilities
        self.transactionUtility = transactionUtility
        if pmus is not None:
            self.pmus = pmus
        self.support = 1

    def projectTransaction(self, offsetE):
        """
        A method to create new Transaction from existing till offsetE
        :param offsetE: an offset over the original transaction for projecting the transaction
        :type offsetE: int
        """
        newTransaction = _Transaction(self.items, self.utilities, self.transactionUtility)
        utilityE = self.utilities[offsetE]
        newTransaction.prefixUtility = self.prefixUtility + utilityE
        newTransaction.transactionUtility = self.transactionUtility - utilityE
        newTransaction.support = self.support
        for i in range(self.offset, offsetE):
            newTransaction.transactionUtility -= self.utilities[i]
        newTransaction.offset = offsetE + 1
        return newTransaction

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

    def getSupport(self):
        """
        A method to return support of a transaction (number of transactions in the original database having the items present in this transaction)
        """
        return self.support

    def removeUnpromisingItems(self, oldNamesToNewNames):
        """
        A method to remove items with low Utility than minUtil
        :param oldNamesToNewNames: A map represent old names to new names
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
    
    def __init__(self, datasetPath, sep):
        self.strToInt = {}
        self.intToStr = {}
        self.cnt = 1
        self.sep = sep
        self.transactions = []
        self.createItemSets(datasetPath)

    def createItemSets(self, datasetPath):
        """
        Storing the complete transactions of the database/input file in a database variable

        :param datasetPath: Path to the input file

        :type datasetPath: str
        """
        pmuString = None
        if isinstance(datasetPath, _ab._pd.DataFrame):
            _dbIO.checkColumns(datasetPath, 'SHUFIM', 'utility')
            utilities, data, utilitySum, pmuString = [], [], [], []
            if datasetPath.empty:
                print("its empty..")
            i = datasetPath.columns.values.tolist()
            if 'Transactions' in i:
                data = datasetPath['Transactions'].tolist()
            if 'Utilities' in i:
                utilities = datasetPath['Utilities'].tolist()
            if 'UtilitySum' in i:
                utilitySum = datasetPath['UtilitySum'].tolist()
            if 'pmuString' in i:
                pmuString = datasetPath['pmuString'].tolist()
            for k in range(len(data)):
                pmus = pmuString[k] if pmuString else None
                self.transactions.append(self.createTransaction(data[k], utilities[k], utilitySum[k], pmus))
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
                    if len(trans_list) == 4:
                        pmuString = trans_list[3].strip().split(self.sep)
                        pmuString = [x for x in pmuString if x]
                    self.transactions.append(self.createTransaction(itemsString, utilityString, transactionUtility, pmuString))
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
                            if len(trans_list) == 4:
                                pmuString = trans_list[3].strip().split(self.sep)
                                pmuString = [x for x in pmuString if x]
                            self.transactions.append(
                                self.createTransaction(itemsString, utilityString, transactionUtility, pmuString))
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def createTransaction(self, items, utilities, utilitySum, pmustring):
        """
        A method to create Transaction from dataset given
        :param items: represent a utility items in a transaction
        :type items: list
        :param utilities: represent utility of an item in transaction
        :type utilities: list
        :param utilitySum: represent utility sum of  transaction
        :type utilitySum: int
        :param pmustring: represent a pmustring in a given dataset
        :type pmustring: str
        """
        transactionUtility = utilitySum
        itemsString = items
        utilityString = utilities
        pmuString = pmustring
        items = []
        utilities = []
        pmus = []
        for idx, item in enumerate(itemsString):
            if (self.strToInt).get(item) is None:
                self.strToInt[item] = self.cnt
                self.intToStr[self.cnt] = item
                self.cnt += 1
            itemInt = self.strToInt.get(item)
            if itemInt > self.maxItem:
                self.maxItem = itemInt
            items.append(itemInt)
            utilities.append(int(utilityString[idx]))
            if pmuString != None:
                pmus.append(int(pmuString[idx]))
        if pmuString == None:
            pmus = None
        return _Transaction(items, utilities, transactionUtility, pmus)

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


class SHUFIM(CandidatePatternsMixin, _ab._utilityPatterns):
    r"""Spatial high utility-frequent pattern mining with the SHUFIM algorithm.

    SHUFIM (Spatial High Utility Frequent Itemset Miner) [1]_ discovers the complete set of spatial high
    utility-frequent itemsets (SHUFIs), i.e., the spatial itemsets whose utility reaches minUtil and whose support
    reaches minSup, in a spatiotemporal utility database. It combines the support constraint of HUFIM with the
    neighbourhood constraint of SHUIM, so that a pattern must be frequent, valuable and spatially close.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input spatiotemporal utility database: the name or URL of a file, or a data frame. Each line of a text file is one
        transaction of the form ``items:transactionUtility:utilities:pmus``, in which ``items``, ``utilities`` and
        ``pmus`` are lists separated by ``sep``, ``transactionUtility`` is the sum of the utilities of the
        transaction and ``pmus`` holds the probable maximum utility of every item (see Notes), e.g. ``bread milk:5:3
        2:5 5`` for ``sep=' '``. The fourth section may be left out, since the PMU is computed from the
        neighbourhood file. Files in the parquet, feather, json, jsonl and xlsx formats are converted to lines of
        this form, and the format is detected from the extension. A data frame has the columns ``Transactions``
        (lists of items), ``Utilities`` (lists of utilities), ``UtilitySum`` (transaction utilities) and, optionally,
        ``pmuString`` (lists of PMUs).
    nFile : str or os.PathLike
        Neighbourhood file: each line lists an item followed by its neighbours, separated by ``sep``, e.g. ``bread
        milk butter jam``. An item without a line has no neighbours.
    minUtil : int
        Minimum utility (minUtil), compared with the sum of the utilities of a pattern. The value is converted with
        ``int``.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float is multiplied by the number of
        transactions (a proportion if it lies in (0, 1)). A str is read as a float if it contains a decimal point
        and as an int otherwise.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("SHUFIM", ...)``, which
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
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    HUFIM : High utility-frequent itemsets without a spatial constraint.
    SHUIM : Spatial high utility itemsets without a support constraint.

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

    The support of :math:`X`, :math:`sup(X)`, is the number of transactions that contain :math:`X`, and a spatial itemset
    is a SHUFI if :math:`u(X) \geq minUtil` and :math:`sup(X) \geq minSup`. Since every transaction that contains a
    superset of :math:`X` contains :math:`X`, support is anti-monotone: no superset of an infrequent itemset is frequent.
    For an order :math:`\prec` of the items, the neighbourhood suffix utility of an item :math:`i` is
    :math:`nsu(i) = u(\{i\}) + \sum_{j \in N(i),\, i \prec j} u(\{j\})`.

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

    At minUtil = 20 and minSup = 2 the SHUFIs are {bread, milk} (utility 21, support 4) and {bread, butter} (21, 3).

    The complete program was written by Pradeep Pallikila under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    SHUFIM runs the projection-based depth-first search of SHUIM, to which it adds the support of every itemset as a
    second pruning measure. The algorithm has the following steps.

    1. *First scan.* One scan of the database computes the support, the utility and the PMU of every item, the
       PMU from the utilities and the neighbourhood file (the ``pmus`` section of the input is ignored). The
       items whose PMU is below minUtil or whose support is below minSup are removed, since no SHUFI contains them.
    2. *Ordering.* The remaining items are renamed 1, 2, ... in descending order of utility, which deviates from the
       ascending PMU order of SHUIM, and the transactions are reduced, sorted and stripped of empty ones.
    3. *Primary items.* An item starts a branch of the search only if its neighbourhood suffix utility and its
       spatial subtree utility (as in SHUIM) are both at least minUtil. Since every item of a spatial itemset whose
       first item is :math:`i` is a later neighbour of :math:`i`, and :math:`u(X) \leq \sum_{j \in X} u(\{j\})`,
       :math:`nsu(i)` bounds the utility of every such itemset.
    4. *Depth-first search.* For every itemset :math:`P \cup \{e\}` the projected database is built, identical
       projected transactions are merged together with their counts, and one pass yields the utility and the
       support of the itemset. The itemset is a candidate, and it is output if its utility is at least minUtil and
       its support is at least minSup.
    5. *Pruning of the extensions.* An itemset whose support is below minSup is not extended, by the
       anti-monotonicity of support. Otherwise, its extensions are the later items in the common neighbourhood of its
       items, filtered by their local and subtree utilities exactly as in SHUIM.
    6. *Termination.* A branch ends when no primary item remains. :meth:`getPatterns` returns every SHUFI, its items
       in the order of the search separated by a tab, with the list [utility, support].

    *Invariant.* Every itemset reached by the search is spatial, and the items of a projected database follow the
    last item of the prefix in the order of step 2, so that every itemset is generated at most once.

    *Running example* (minUtil = 20, minSup = 2). The first scan gives the supports bread 5, milk 4, butter 3 and
    jam 1, the utilities 9, 14, 16 and 10 and the PMUs 49, 31, 21 and 13, so jam is removed, and butter, milk and
    bread are renamed 1, 2 and 3. The neighbourhood suffix utilities are 16 + 9 = 25 for butter, 14 + 9 = 23 for
    milk and 9 for bread, so that only butter and milk start a branch. The candidates are {butter} (16, 3),
    {butter, bread} (21, 3), {milk} (14, 4) and {milk, bread} (21, 4), so :meth:`getNumberOfCandidates` returns 4,
    and the two itemsets of length two are the SHUFIs.

    References
    ----------
    .. [1] P. P. C. Reddy, R. U. Kiran, K. Zettsu, M. Toyoda, P. K. Reddy and M. Kitsuregawa, "Discovering spatial
       high utility frequent itemsets in spatiotemporal databases," in *Big Data Analytics (BDA 2019)*, LNCS,
       pp. 287-306, 2019. https://doi.org/10.1007/978-3-030-37188-3_17

    Examples
    --------
    >>> rows = ["bread milk:5:3 2:5 5", "bread butter milk:13:1 8 4:13 9 5", "bread butter:6:2 4:6 6",
    ...         "bread milk jam:13:1 2 10:13 13 13", "bread butter milk:12:2 4 6:12 6 8"]
    >>> with open("spatialUtilityDatabase.txt", "w") as f:
    ...     _ = f.write("\n".join(rows) + "\n")
    >>> neighbours = ["bread milk butter jam", "milk bread jam", "butter bread", "jam bread milk"]
    >>> with open("neighbours.txt", "w") as f:
    ...     _ = f.write("\n".join(neighbours) + "\n")
    >>> from PAMI.highUtilityGeoreferencedFrequentPattern.basic.SHUFIM import SHUFIM
    >>> miner = SHUFIM("spatialUtilityDatabase.txt", "neighbours.txt", minUtil=20, minSup=2, sep=" ")
    >>> miner.mine()
    Spatial High Utility Frequent Itemsets generated successfully using SHUFIM algorithm
    >>> for pattern, (utility, support) in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), utility, support)
    'butter\tbread' 21 3
    'milk\tbread' 21 4

    The patterns can be written to a file, or returned as a data frame with the columns ``Patterns``, ``Utility`` and
    ``Support``:

    >>> miner.save("spatialHighUtilityFrequentPatterns.txt", fileFormat="txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (2, 3)

    From a terminal, the program reads ``inputFile`` and ``neighbourFile``, mines them with the integer
    ``minUtil`` and ``minSup`` (a string, read as described above) and writes the patterns to
    ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.highUtilityGeoreferencedFrequentPattern.basic.SHUFIM inputFile outputFile neighbourFile minUtil minSup [sep]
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
    
    def __init__(self, iFile, nFile, minUtil, minSup, sep="\t"):
        self._temp = [0] * 5000
        self._utilityBinArrayLU = {}
        self._utilityBinArraySU = {}
        self._oldNamesToNewNames = {}
        self._newNamesToOldNames = {}
        self._singleItemSetsSupport = {}
        self._singleItemSetsUtility = {}
        self._strToint = {}
        self._intTostr = {}
        self._Neighbours = {}
        self._finalPatterns = {}
        super().__init__(iFile, nFile, minUtil, minSup, sep)
        self._userMinSup = minSup

    def _convert(self, value):
        """
        To convert the type of user specified minSup value

        :param value: user specified minSup value
        :type value: int o float or str
        :return: converted type
        :rtype: float
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (len(self._dataset.getTransactions()) * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (len(self._dataset.getTransactions()) * value)
            else:
                value = int(value)
        return value

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of spatial high utility-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of spatial high utility-frequent patterns from the input database.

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
        self._singleItemSetsSupport = _ab._defaultdict(int)
        self._singleItemSetsUtility = _ab._defaultdict(int)
        self._minUtil = int(self._minUtil)
        self._minSup = self._convert(self._userMinSup)
        with _dbIO.openDatabase(self._nFile, self._sep) as o:
            lines = o.readlines()
            for line in lines:
                line = line.split("\n")[0]
                line_split = line.split(self._sep)
                item = self._dataset.strToInt.get(line_split[0])
                lst = []
                for i in range(1, len(line_split)):
                    lst.append(self._dataset.strToInt.get(line_split[i]))
                self._Neighbours[item] = lst
        o.close()
        InitialMemory = _ab._psutil.virtual_memory()[3]
        self._useUtilityBinArrayToCalculateLocalUtilityFirstTime(self._dataset)
        _itemsToKeep = []
        for key in self._utilityBinArrayLU.keys():
            if self._utilityBinArrayLU[key] >= self._minUtil and self._singleItemSetsSupport[key] >= self._minSup:
                _itemsToKeep.append(key)
        # sorting items in decreasing order of their utilities
        _itemsToKeep = sorted(_itemsToKeep, key=lambda x: self._singleItemSetsUtility[x], reverse=True)
        _currentName = 1
        for idx, item in enumerate(_itemsToKeep):
            self._oldNamesToNewNames[item] = _currentName
            self._newNamesToOldNames[_currentName] = item
            _itemsToKeep[idx] = _currentName
            _currentName += 1
        for transaction in self._dataset.getTransactions():
            transaction.removeUnpromisingItems(self._oldNamesToNewNames)
        self._sortDatabase(self._dataset.getTransactions())
        _emptyTransactionCount = 0
        for transaction in self._dataset.getTransactions():
            if len(transaction.getItems()) == 0:
                _emptyTransactionCount += 1
        self._dataset.transactions = self._dataset.transactions[_emptyTransactionCount:]
        # calculating neighborhood suffix utility values
        _secondary = []
        for idx, item in enumerate(_itemsToKeep):
            _cumulativeUtility = self._singleItemSetsUtility[self._newNamesToOldNames[item]]
            if self._newNamesToOldNames[item] in self._Neighbours:
                neighbors = [self._oldNamesToNewNames[y] for y in self._Neighbours[self._newNamesToOldNames[item]] if y in self._oldNamesToNewNames]
                for i in range(idx+1, len(_itemsToKeep)):
                    _nextItem = _itemsToKeep[i]
                    if _nextItem in neighbors:
                        _cumulativeUtility += self._singleItemSetsUtility[self._newNamesToOldNames[_nextItem]]
            if _cumulativeUtility >= self._minUtil:
                _secondary.append(item)
        self._useUtilityBinArrayToCalculateSubtreeUtilityFirstTime(self._dataset)
        _itemsToExplore = []
        for item in _secondary:
            if self._utilityBinArraySU[item] >= self._minUtil:
                _itemsToExplore.append(item)
        _commonitems = []
        for i in range(self._dataset.maxItem):
            _commonitems.append(i)
        self._backtrackingEFIM(self._dataset.getTransactions(), _itemsToKeep, _itemsToExplore, 0)
        _finalMemory = _ab._psutil.virtual_memory()[3]
        memory = (_finalMemory - InitialMemory) / 10000
        if memory > self._maxMemory:
            self._maxMemory = memory
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print('Spatial High Utility Frequent Itemsets generated successfully using SHUFIM algorithm')

    def _backtrackingEFIM(self, transactionsOfP, itemsToKeep, itemsToExplore, prefixLength):
        """
        A method to mine the SHUFIs Recursively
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
            initialMemory = _ab._psutil.virtual_memory()[3]
            transactionsPe = []
            utilityPe = 0
            supportPe = 0
            previousTransaction = []
            consecutiveMergeCount = 0
            for transaction in transactionsOfP:
                items = transaction.getItems()
                if e in items:
                    positionE = items.index(e)
                    if transaction.getLastPosition() == positionE:
                        utilityPe += transaction.getUtilities()[positionE] + transaction.prefixUtility
                        supportPe += transaction.getSupport()
                    else:
                        projectedTransaction = transaction.projectTransaction(positionE)
                        utilityPe += projectedTransaction.prefixUtility
                        if previousTransaction == []:
                            previousTransaction = projectedTransaction
                        elif self._isEqual(projectedTransaction, previousTransaction):
                            if consecutiveMergeCount == 0:
                                items = previousTransaction.items[previousTransaction.offset:]
                                utilities = previousTransaction.utilities[previousTransaction.offset:]
                                support = previousTransaction.getSupport()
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
                                previousTransaction.support = support
                                previousTransaction.support += projectedTransaction.getSupport()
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
                                previousTransaction.support += projectedTransaction.getSupport()
                            consecutiveMergeCount += 1
                        else:
                            transactionsPe.append(previousTransaction)
                            supportPe += previousTransaction.getSupport()
                            previousTransaction = projectedTransaction
                            consecutiveMergeCount = 0
                    transaction.offset = positionE
            if previousTransaction != []:
                transactionsPe.append(previousTransaction)
                supportPe += previousTransaction.getSupport()
            self._temp[prefixLength] = self._newNamesToOldNames[e]
            self._recordCandidate(tuple(self._dataset.intToStr[item] for item in self._temp[:prefixLength + 1]))
            if utilityPe >= self._minUtil and supportPe >= self._minSup:
                self._output(prefixLength, utilityPe, supportPe)
            if supportPe >= self._minSup:
                neighbourhoodList = self._calculateNeighbourIntersection(prefixLength)
                #print(neighbourhoodList)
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

    def _useUtilityBinArraysToCalculateUpperBounds(self, transactionsPe, j, itemsToKeep, neighbourhoodList):
        """
        A method to  calculate the subtree utility and local utility of all items that can extend itemSet P U {e}

        :Attributes:

        :param transactionsPe: transactions the projected database for P U {e}
        :type transactionsPe: list
        :param j:the position of j in the list of promising items
        :type j:int
        :param itemsToKeep :the list of promising items
        :type itemsToKeep: list
        :param neighbourhoodList : the list of promising items that can extend itemSet P U {e}
        :type neighbourhoodList: list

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
                    if self._newNamesToOldNames[item] in self._Neighbours:
                        itemNeighbours = self._Neighbours[self._newNamesToOldNames[item]]
                        for k in range(i, length):
                            transaction_item = transaction.getItems()[k]
                            if self._newNamesToOldNames[transaction_item] in itemNeighbours and transaction_item in neighbourhoodList:
                                remainingUtility += transaction.getUtilities()[k]

                    remainingUtility += transaction.getUtilities()[i]
                    self._utilityBinArraySU[item] += remainingUtility + transaction.prefixUtility
                    self._utilityBinArrayLU[item] += transaction.transactionUtility + transaction.prefixUtility
                i -= 1

    def _calculateNeighbourIntersection(self, prefixLength):
        """
        A method to find common Neighbours
        :param prefixLength: the prefix itemSet
        :type prefixLength:int
        """
        intersectionList = self._Neighbours.get(self._temp[0])
        for i in range(1, prefixLength+1):
            intersectionList = self._intersection(self._Neighbours[self._temp[i]], intersectionList)
        finalIntersectionList = []
        if intersectionList is None:
            return finalIntersectionList
        for item in intersectionList:
            if item in self._oldNamesToNewNames:
                finalIntersectionList.append(self._oldNamesToNewNames[item])
        return finalIntersectionList
    
    def _output(self, tempPosition, utility, support):
        """
         A method save all high-utility itemSet to file or memory depending on what the user chose
         :param tempPosition: position of last item
         :type tempPosition : int 
         :param utility: total utility of itemSet
         :type utility: int
         :param support: support of an itemSet
         :type support: int
         """
        self._patternCount += 1
        s1 = str()
        for i in range(0, tempPosition+1):
            s1 += self._dataset.intToStr.get((self._temp[i]))
            if i != tempPosition:
                s1 += "\t"
        self._finalPatterns[s1] = [utility, support]

    def _isEqual(self, transaction1, transaction2):
        """
        A method to Check if two transaction are identical
        :param  transaction1: the first transaction
        :type  transaction1: Trans
        :param  transaction2:   the second transaction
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
    
    def _intersection(self, lst1, lst2):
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

    def _useUtilityBinArrayToCalculateSubtreeUtilityFirstTime(self, dataset):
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

    def _sortDatabase(self, transactions):
        """
        A Method to sort transaction in the order of PMU
        :param transactions: transaction of items
        :type transactions: Transaction
        :return: sorted transaction
        :rtype: Trans
        """
        cmp_items = _comToKey(self._sortTransaction)
        transactions.sort(key=cmp_items)

    def _sortTransaction(self, trans1, trans2):
        """
        A Method to sort transaction in the order of PMU
        :param trans1: the first transaction
        :type trans1: Trans
        :param trans2:the second transaction
        :type trans2: Trans
        :return: sorted transaction
        :rtype: Trans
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

    def _useUtilityBinArrayToCalculateLocalUtilityFirstTime(self, dataset):
        """
        A method to scan the database using utility bin array to calculate the pmus
        :param dataset: the transaction database
        :type dataset: dataset
        """
        for transaction in dataset.getTransactions():
            for idx, item in enumerate(transaction.getItems()):
                self._singleItemSetsSupport[item] += 1
                self._singleItemSetsUtility[item] += transaction.getUtilities()[idx]
                pmu = transaction.getUtilities()[idx]
                if item in self._Neighbours:
                    neighbors = self._Neighbours[item]
                    for jdx, other in enumerate(transaction.getItems()):
                        if other in neighbors:
                            pmu += transaction.getUtilities()[jdx]
                if item in self._utilityBinArrayLU:
                    # self._utilityBinArrayLU[item] += transaction.getPmus()[idx]
                    self._utilityBinArrayLU[item] += pmu
                else:
                    # self._utilityBinArrayLU[item] = transaction.getPmus()[idx]
                    self._utilityBinArrayLU[item] = pmu

    def getPatternsAsDataFrame(self):
        """Return the spatial high utility-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Utility``, ``Support``:

            * ``Utility`` (int) -- utility of the pattern
            * ``Support`` (int) -- number of transactions that contain the pattern
        """
        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b[0], b[1]])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Utility', 'Support'])

        return dataFrame
    
    def getPatterns(self):
        """Return the spatial high utility-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab character) to the utility and the support of the pattern (list of two int).
        """
        return self._finalPatterns

    def save(self, outFile, fileFormat="csv"):
        """Write the spatial high utility-frequent patterns to a file.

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
        """Print the number of spatial high utility-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Spatial High Utility Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())

if __name__ == '__main__':
    _ap = str()
    if len(_ab._sys.argv) == 6 or len(_ab._sys.argv) == 7:
        if len(_ab._sys.argv) == 7:
            _ap = SHUFIM(_ab._sys.argv[1], _ab._sys.argv[3], int(_ab._sys.argv[4]), _ab._sys.argv[5], _ab._sys.argv[6])
        if len(_ab._sys.argv) == 6:
            _ap = SHUFIM(_ab._sys.argv[1], _ab._sys.argv[3], int(_ab._sys.argv[4]), _ab._sys.argv[5])
        _ap.mine()
        print("Total number of Spatial High Utility Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.highUtilityGeoreferencedFrequentPattern.basic.SHUFIM inputFile outputFile neighbourFile minUtil minSup [sep]")
        _ab._sys.exit(1)
