"""FPFPMiner: fuzzy periodic-frequent pattern mining in fuzzy temporal databases.

The algorithm is implemented by the class :class:`FPFPMiner`.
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


from PAMI.fuzzyPeriodicFrequentPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters
from PAMI.fuzzyFrequentPattern.basic import abstract as _fuzzy


class _FFList:
    """
    A class represent a Fuzzy List of an element
    :Attributes:

        item : int
            the item name
        sumLUtil : float
            the sum of utilities of a fuzzy item in database
        sumRUtil : float
            the sum of resting values of a fuzzy item in database
        elements : list
            list of elements contain tid,Utility and resting values of element in each transaction
        maxPeriod : int
            it represents the max period of a item

    :Methods:

        addElement(element)
            Method to add an element to this fuzzy list and update the sums at the same time.
        printElement(e)
            Method to print elements

    """

    def __init__(self, itemName: str) -> None:
        self.item = itemName
        self.sumLUtil = 0.0
        self.sumRUtil = 0.0
        self.elements = []
        self.maxPeriod = 0

    def addElement(self, element) -> None:
        """
        A Method that add a new element to FFList

        :param element: an element to be added to FFList
        :type element: Element
        :return: None
        """
        self.sumLUtil += element.lUtils
        self.sumRUtil += element.rUtils
        self.elements.append(element)
        self.maxPeriod = max(self.maxPeriod, element.period)

    def printElement(self) -> None:
        """
        A Method to Print elements in the FFList
        :return: None
        """
        for ele in self.elements:
            print(ele.tid, ele.lUtils, ele.rUtils, ele.period)


class _Element:
    """
        A class represents an Element of a fuzzy list

        :Attributes:

        tid : int
            number of the transaction, in the order of the timestamps
        lUtils: float
            the utility of a fuzzy item in the transaction
        rUtils : float
            the resting value of a fuzzy item in the transaction
        period: int
            represent the period of the element
        ts : int
            timestamp of the transaction
    """

    def __init__(self, tid: int, iUtil: float, rUtil: float, period: int, ts: int = None) -> None:
        self.tid = tid
        self.lUtils = iUtil
        self.rUtils = rUtil
        self.period = period
        self.ts = tid if ts is None else ts


class _Pair:
    """
    A class to store item name and quantity together.
    """

    def __init__(self) -> None:
        self.item = 0
        self.quantity = 0


from PAMI._candidatePatterns import CandidatePatternsMixin


class FPFPMiner(CandidatePatternsMixin, _ab._fuzzyPeriodicFrequentPatterns):
    r"""Fuzzy periodic-frequent pattern mining with the FPFP-Miner algorithm.

    FPFP-Miner [1]_ discovers the fuzzy periodic-frequent patterns of a fuzzy temporal database: the patterns whose
    fuzzy support reaches minSup and whose largest period, the longest time between two consecutive occurrences
    (including the start and the end of the database), does not exceed maxPer. It searches the patterns depth-first over
    fuzzy lists that store the transaction, its timestamp, the degree and a resting value of every occurrence, and prunes with both the
    resting values and the periodicity.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input fuzzy temporal database, whose membership degrees are given (the miner applies no membership
        function): the name or URL of a file, or a data frame. Each line of a text file is one transaction, written
        as ``ts<sep>labels:degrees``: an integer timestamp, the fuzzy items (labels ``item.region``, such as
        ``milk.L``) separated by ``sep``, a colon, and their membership degrees in the same order. A data frame has
        the columns ``TS`` (integer timestamps), ``Transactions`` (lists of labels) and ``fuzzyValues`` (lists of
        degrees). The transactions need not be sorted by timestamp, and several may share a timestamp.
    minSup : int, float or str
        Minimum fuzzy support (minSup), a sum of membership degrees. An int is used as it is, and a float is
        multiplied by the number of transactions. A str is read as a float (and multiplied) if it contains a decimal
        point and as an int otherwise.
    maxPer : int, float or str
        Maximum periodicity (maxPer), in the unit of the timestamps. An int is used as it is, and a float is
        multiplied by the number of transactions. A str is read as a float (and multiplied) if it contains a decimal
        point and as an int otherwise.
    sep : str, default='\t'
        Separator of the labels and of the degrees in a line of a text file.
    numRegions : int, default=1
        Number of fuzzy regions kept per item. The label of a fuzzy item is split at its last ``.`` into the item
        and the region, and for every item only the k regions with the largest fuzzy support (scalar cardinality)
        are kept; the other regions are deleted before mining. k=1 keeps the representative region of every item; a
        k smaller than 1 keeps every region. A pattern never contains two regions of one item.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("FPFPMiner", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries a membership in [0, 1]; every line starts with an int timestamp, and the
         timestamps should not decrease from one line to the next.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``numRegions``: an int of at least 0 (fuzzy regions kept per item; 0 keeps every region).
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``period`` (use ``maxPer``) and ``k`` (use ``numRegions``). They are still
       accepted, with a DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    FFIMiner : Fuzzy frequent patterns without time.
    FPPFPMiner : Fuzzy partial periodic-frequent patterns.
    cuFPFPMiner : Level-wise GPU version.

    Notes
    -----
    Let :math:`I` be a set of items, each of which is described by a set of fuzzy regions (linguistic terms, such as L,
    M and H for low, middle and high). A fuzzy item :math:`i.R` is an item together with one of its regions. In a fuzzy
    database :math:`FDB` every transaction :math:`T` assigns a membership degree :math:`\mu_{i.R}(T) \in (0, 1]` to each
    of its fuzzy items. A pattern :math:`X` is a set of fuzzy items; it occurs in :math:`T` if all its fuzzy items occur
    in :math:`T`, and its degree in :math:`T` is the minimum of their degrees (the minimum t-norm), :math:`\mu_X(T) =
    \min_{i.R \in X} \mu_{i.R}(T)`. The fuzzy support of :math:`X` is the sum of its degrees over the transactions in
    which it occurs,

    .. math:: fsup(X) = \sum_{T \in FDB,\; X \subseteq T} \mu_X(T).

    Since :math:`\mu_{X \cup Y}(T) \leq \mu_X(T)`, the fuzzy support is anti-monotone: no superset of a pattern whose
    fuzzy support is below minSup can reach minSup.

    Let :math:`ts_1 \leq ts_2 \leq \dots \leq ts_m` be the timestamps of the :math:`m` transactions in which a pattern
    :math:`X` occurs, one for each transaction (a timestamp shared by two such transactions appears twice, with the
    period 0 between them), and let :math:`ts_{max}` be the largest timestamp of the database. The periods of :math:`X` are :math:`ts_1 - 0`,
    the inter-arrival times :math:`ts_{j+1} - ts_j`, and :math:`ts_{max} - ts_m`; the periodicity :math:`per(X)` is the
    largest of them. Since a superset of :math:`X` occurs in a subset of these transactions, its periodicity is not
    smaller, so that the periodicity is monotone and a pattern with :math:`per(X) > maxPer` is not extended. :math:`X`
    is a fuzzy periodic-frequent pattern if :math:`fsup(X) \geq minSup` and :math:`per(X) \leq maxPer`.

    A fuzzy list of a pattern :math:`X` is the list of the transactions in which :math:`X` occurs, each stored as an
    element that holds the number of the transaction, its timestamp, the degree :math:`\mu_X(T)` and a resting value, defined below. A candidate is
    a pattern whose fuzzy support and periodicity the algorithm computes and compares with minSup and maxPer.

    The running example of this class adds the timestamps 1, 2, 3, 5 and 6 to the running example of the fuzzy families.

    The program was written by Sai Chitra.B under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    FPFP-Miner performs a depth-first search of the itemset lattice in which every pattern is represented by its
    fuzzy list, so that the database is scanned only twice. The algorithm has the following steps.

    1. *Fuzzy support of the fuzzy items.* One scan of the database sums the degrees of every fuzzy item. The label
       of every fuzzy item is split at its last ``.`` into the item and the region, and for every item only the
       ``numRegions`` regions with the largest fuzzy support are kept (``k=1`` is the maximum scalar cardinality strategy of
       the fuzzy-mining literature: one representative region per item). The fuzzy items whose fuzzy support is
       below minSup are removed, since by anti-monotonicity no superset of them can reach minSup, and the others
       are sorted in ascending order of fuzzy support (ties in order of name).
    2. *Fuzzy lists of the fuzzy items.* The transactions are numbered in the order of their timestamps (stably,
       so that the transactions that share a timestamp keep the input order). A second scan visits them in this
       order, sorts every transaction in the order of step 1 and appends an element, keyed by the number of the
       transaction, to the fuzzy list of each of its fuzzy items. The resting value :math:`rest_{i.R}(T)` of a
       fuzzy item :math:`i.R` in :math:`T` is the largest degree of the fuzzy items that follow it in the sorted
       transaction (0 if none follows), the remaining maximal degree of the fuzzy-list of FFI-Miner. The period of
       an element is the difference of its timestamp and the timestamp of the previous element (0 for the first
       one), and the period from the last element to the last timestamp of the database :math:`ts_{max}` closes
       the list, so that the largest period of the list is :math:`per(X)`.
    3. *Depth-first search.* For every fuzzy list :math:`X` of the current level, in the sorted order, the pattern is a
       candidate. If :math:`fsup(X) < minSup` or :math:`per(X) > maxPer`, the pattern is neither output nor
       extended: the first condition is safe by the anti-monotonicity of the fuzzy support, and the second since
       every superset of :math:`X` occurs in a subset of its transactions, so that its periodicity is not smaller.
       Otherwise :math:`X` is output, and if the sum :math:`\sum_{T} rest_X(T) \geq minSup` of its resting values,
       those of its last fuzzy item, it is joined with every later fuzzy list :math:`Y` of the level whose item
       differs from the items of :math:`X` (a pattern holds at most one region of an item). The join intersects
       the two lists on the numbers of the transactions by binary search, takes the minimum of the two degrees, keeps the resting value of :math:`Y` and
       recomputes the periods. Since every fuzzy item of an extension :math:`X \cup Z` follows the last fuzzy item
       of :math:`X` and the degree of a pattern is the minimum of the degrees of its fuzzy items,
       :math:`\mu_{X \cup Z}(T) \leq rest_X(T)`; the sum of the resting values therefore bounds the fuzzy support
       of every extension, so that a pattern whose sum is below minSup has no fuzzy periodic-frequent extension. The
       joined lists form the next level, which is mined recursively.
    4. *Termination.* A branch ends when a level is empty. The patterns, keyed by their fuzzy items joined by a
       tab, are returned by :meth:`getPatterns` with their fuzzy support and periodicity.

    *Invariant.* Every fuzzy list of a level holds the patterns that extend one prefix by one fuzzy item that
    follows the prefix in the sorted order, which implies that every pattern is generated at most once.

    *Running example* (the database of the Examples, minSup = 1, maxPer = 3). The first scan gives the fuzzy
    supports a.L 2.6, a.M 1.4, b.M 2.2, b.H 1.8, c.L 3.8 and c.M 1.2; with ``k=1`` only a.L, b.M and c.L are kept,
    in the order b.M, a.L, c.L. The three items are output, since their periodicities are 3, 3 and 2. The fuzzy
    list of b.M, whose resting values sum to 3.4, is joined with a.L and c.L: {b.M, a.L} occurs at the timestamps
    1, 2 and 6 with fuzzy support 1.2, and its period 6 - 2 = 4 exceeds maxPer, so that it is neither output nor
    extended, whereas {b.M, c.L} has fuzzy support 2.0 and periodicity 3. The join of a.L with c.L gives
    {a.L, c.L} with fuzzy support 2.2 and periodicity 3. Thus :meth:`getNumberOfCandidates` returns 6 (three items
    and three pairs), and five patterns are found.

    References
    ----------
    .. [1] R. U. Kiran, C. Saideep, P. Ravikumar, K. Zettsu, M. Toyoda, M. Kitsuregawa and P. K. Reddy, "Discovering
       fuzzy periodic-frequent patterns in quantitative temporal databases," in *Proc. IEEE International Conference on
       Fuzzy Systems (FUZZ-IEEE)*, 2020, pp. 1-8. https://doi.org/10.1109/FUZZ48607.2020.9177579

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({
    ...     "TS": [1, 2, 3, 5, 6],
    ...     "Transactions": [["a.L", "a.M", "b.M", "b.H", "c.L"],
    ...                      ["a.L", "a.M", "b.M", "b.H", "c.L", "c.M"],
    ...                      ["a.L", "a.M", "c.L", "c.M"],
    ...                      ["b.M", "b.H", "c.L"],
    ...                      ["a.L", "a.M", "b.M", "c.L", "c.M"]],
    ...     "fuzzyValues": [[0.8, 0.2, 0.6, 0.4, 1.0],
    ...                     [0.6, 0.4, 0.2, 0.8, 0.4, 0.6],
    ...                     [0.8, 0.2, 0.6, 0.4],
    ...                     [0.4, 0.6, 1.0],
    ...                     [0.4, 0.6, 1.0, 0.8, 0.2]]})
    >>> from PAMI.fuzzyPeriodicFrequentPattern.basic.FPFPMiner import FPFPMiner
    >>> miner = FPFPMiner(db, minSup=1, maxPer=3)
    >>> miner.mine()
    >>> for pattern, (support, periodicity) in sorted(miner.getPatterns().items()):
    ...     print(pattern.split("\t"), round(support, 2), periodicity)
    ['a.L'] 2.6 3
    ['a.L', 'c.L'] 2.2 3
    ['b.M'] 2.2 3
    ['b.M', 'c.L'] 2.0 3
    ['c.L'] 3.8 2

    The pattern ``{b.M, a.L}`` has a fuzzy support of 1.2 but occurs only at the timestamps 1, 2 and 6, so that its
    periodicity, 4, exceeds maxPer.

    >>> miner.getPatternsAsDataFrame().shape
    (5, 3)

    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.fuzzyPeriodicFrequentPattern.basic.FPFPMiner inputFile outputFile minSup maxPer [sep]
    """
    _startTime = float()
    _endTime = float()
    _minSup = float()
    _maxPer = float()
    _iFile = " "
    _oFile = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _sep = " "

    @_renamedParameters('period', k='numRegions')
    def __init__(self, iFile: Union[str, _ab._pd.DataFrame], minSup: Union[int, float], maxPer: Union[int, float], sep: str = "\t", numRegions: int = 1) -> None:
        self._Database = []
        self._transactions = []
        self._fuzzyValues = []
        self._ts = []
        super().__init__(iFile, minSup, maxPer, sep)
        self._oFile = ""
        self._BufferSize = 200
        self._itemSetBuffer = []
        self._mapItemSum = {}
        self._k = numRegions
        self._minSupInput = minSup
        self._maxPerInput = maxPer
        self._finalPatterns = {}
        self._joinsCnt = 0
        self._itemsCnt = 0
        self._startTime = float()
        self._endTime = float()
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._dbLen = 0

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

    def _compareItems(self, o1, o2) -> int:
        """
        A Function that sort all FFI-list in ascending order of Support

        :param o1: First FFI-list

        :type o1: _FFList

        :param o2: Second FFI-list

        :type o1: _FFList

        :return: Comparision Value

        :rtype: int
        """
        compare = self._mapItemSum[o1.item] - self._mapItemSum[o2.item]
        if compare == 0:
            key1, key2 = self._itemKey(o1.item), self._itemKey(o2.item)
            return (key1 > key2) - (key1 < key2)
        else:
            return compare

    def _convert(self, value) -> float:
        """
        To convert the given user specified value

        :param value: user specified value

        :type value: int or float or str

        :return: converted value

        :rtype: float
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (self._dbLen * value)
        if type(value) is str:
            if '.' in value:
                value = (self._dbLen * float(value))
            else:
                value = int(value)
        return value

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable

        :return: None
        """
        data, self._transactions, self._fuzzyValues, self._ts = [], [], [], []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'FPFPMiner', 'fuzzy temporal')
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'TS' in i:
                self._ts = self._iFile['TS'].tolist()
            if 'Transactions' in i:
                self._transactions = self._iFile['Transactions'].tolist()
            if 'fuzzyValues' in i:
                self._fuzzyValues = self._iFile['fuzzyValues'].tolist()
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                count = 0
                for line in data:
                    if not line.strip():
                        continue
                    line = line.decode("utf-8")
                    line = line.split("\n")[0]
                    parts = line.split(":")
                    parts[0] = parts[0].strip()
                    parts[1] = parts[1].strip()
                    items = parts[0].split(self._sep)
                    quantities = parts[1].split(self._sep)
                    self._ts.append(int(items[0]))
                    self._transactions.append([x for x in items[1:]])
                    self._fuzzyValues.append([float(x) for x in quantities])
                    count += 1
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        count = 0
                        for line in f:
                            if not line.strip():
                                continue
                            line = line.split("\n")[0]
                            parts = line.split(":")
                            parts[0] = parts[0].strip()
                            parts[1] = parts[1].strip()
                            items = parts[0].split(self._sep)
                            quantities = parts[1].split(self._sep)
                            self._ts.append(int(items[0]))
                            self._transactions.append([x for x in items[1:]])
                            self._fuzzyValues.append([float(x) for x in quantities])
                            count += 1
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of fuzzy periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of fuzzy periodic-frequent patterns from the input database.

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
        self._creatingItemSets()
        self._finalPatterns = {}
        self._mapItemSum, self._itemSetBuffer, self._dbLen = {}, [], 0
        self._lastTS = max(map(int, self._ts), default=0)
        for line in range(len(self._transactions)):
            self._dbLen += 1
            items = self._transactions[line]
            quantities = self._fuzzyValues[line]
            for i in range(0, len(items)):
                item = items[i]
                if item in self._mapItemSum:
                    self._mapItemSum[item] += quantities[i]
                else:
                    self._mapItemSum[item] = quantities[i]

        exactSums = _fuzzy._exactLabelSums(self._transactions, self._fuzzyValues)
        if self._k >= 1:
            # the default, 1, keeps the region of maximum scalar cardinality
            kept = _fuzzy._rankedRegions(self._mapItemSum, self._k, self._dbLen, exactSums).values()
            kept = {label for labels in kept for label in labels}
            self._mapItemSum = {label: support for label, support in self._mapItemSum.items() if label in kept}

        listOfFFIList = []
        mapItemsToFFLIST = {}
        self._minSup = self._convert(self._minSupInput)
        self._maxPer = self._convert(self._maxPerInput)
        self._threshold = _fuzzy._ExactMinSup(self._minSupInput, self._minSup, self._dbLen)
        for item in self._threshold.frequentLabels(self._mapItemSum, exactSums):
            fUList = _FFList(item)
            mapItemsToFFLIST[(item,)] = fUList
            listOfFFIList.append(fUList)
        listOfFFIList.sort(key=_ab._functools.cmp_to_key(self._compareItems))
        # the transactions are numbered in the order of their timestamps (stably, so that the transactions that share a
        # timestamp keep the input order); the elements are keyed by this number, which identifies a transaction even
        # when timestamps repeat, and keep the timestamp for the periods
        order = sorted(range(len(self._transactions)), key=lambda line: int(self._ts[line]))
        for tid, line in enumerate(order):
            ts = int(self._ts[line])
            items = self._transactions[line]
            quantities = self._fuzzyValues[line]
            revisedTransaction = []
            for i in range(0, len(items)):
                pair = _Pair()
                pair.item = items[i]
                item = pair.item
                pair.quantity = quantities[i]
                if (item,) in mapItemsToFFLIST:
                    if pair.quantity > 0:
                        revisedTransaction.append(pair)
            revisedTransaction.sort(key=_ab._functools.cmp_to_key(self._compareItems))
            # the resting value of a fuzzy item: the largest degree of the fuzzy items that follow it in the sorted
            # transaction (0 if none follows), the remaining maximal degree of FFI-Miner
            remainingMax = 0
            for i in range(len(revisedTransaction) - 1, -1, -1):
                pair = revisedTransaction[i]
                remainingUtility = remainingMax
                remainingMax = max(remainingMax, pair.quantity)
                if mapItemsToFFLIST.get(tuple([pair.item])) is not None:
                    FFListOfItem = mapItemsToFFLIST[tuple([pair.item])]
                    # the first period starts at timestamp 0, as in _construct
                    lastTS = FFListOfItem.elements[-1].ts if FFListOfItem.elements else 0
                    FFListOfItem.addElement(_Element(tid, pair.quantity, remainingUtility, ts - lastTS, ts))
        for fUList in listOfFFIList:
            self._closePeriods(fUList)
        self._FPFPMining(self._itemSetBuffer, 0, listOfFFIList)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

    @staticmethod
    def _baseItem(label):
        """Return the item of a fuzzy item label, the part before its last ``.``."""
        label = str(label)
        return label.rsplit('.', 1)[0] if '.' in label else label

    def _closePeriods(self, fUList: _FFList) -> None:
        """Include the period from the last occurrence to the last timestamp of the database."""
        if fUList.elements:
            fUList.maxPeriod = max(fUList.maxPeriod, self._lastTS - fUList.elements[-1].ts)

    def _FPFPMining(self, prefix, prefixLen, fsFim):

        """
        Generates FPFP from prefix

        :param prefix: the prefix patterns of FPFP
        :type prefix: len
        :param prefixLen: the length of prefix
        :type prefixLen: int
        :param fsFim: the Fuzzy list of prefix itemSets
        :type fsFim: list
        """
        for i in range(0, len(fsFim)):
            X = fsFim[i]
            self._recordCandidate(tuple(prefix[:prefixLen]) + (X.item,))
            if X.maxPeriod > self._maxPer:
                continue   # no superset can be periodic
            support, reached = self._threshold.reaches(X.sumLUtil, lambda: [e.lUtils for e in X.elements])
            if not reached:
                continue   # no superset can be frequent
            self._WriteOut(prefix, prefixLen, X.item, support, X.maxPeriod)
            if X.sumRUtil >= self._threshold.lower:
                exULs = []
                for j in range(i + 1, len(fsFim)):
                    Y = fsFim[j]
                    if self._baseItem(Y.item) == self._baseItem(X.item):
                        # a pattern holds at most one region of an item
                        continue
                    exULs.append(self._construct(X, Y))
                    self._joinsCnt += 1
                self._itemSetBuffer[prefixLen:] = [X.item]
                self._FPFPMining(self._itemSetBuffer, prefixLen + 1, exULs)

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

    def _construct(self, px: _FFList, py: _FFList) -> _FFList:
        """
        A function to construct a new Fuzzy item set from 2 fuzzy itemSets

        :param px:the item set px
        :type px:FFI-List
        :param py:item set py
        :type py:FFI-List
        :return :the item set of pxy(px and py)
        :rtype :FFI-List
        """
        pxyUL = _FFList(py.item)
        prev = 0
        for ex in px.elements:
            ey = self._findElementWithTID(py, ex.tid)
            if ey is None:
                continue
            eXY = _Element(ex.tid, min([ex.lUtils, ey.lUtils], key=lambda x: float(x)), ey.rUtils, ex.ts - prev, ex.ts)
            pxyUL.addElement(eXY)
            prev = ex.ts
        self._closePeriods(pxyUL)
        return pxyUL

    def _findElementWithTID(self, UList, tid) -> _Element:
        """
        To find element with same tid as given

        :param UList: fuzzy list
        :type UList: FFI-List
        :param tid:transaction id
        :type tid: int
        :return: element eith tid as given
        :rtype: element if exist or None
        """
        List_ = UList.elements
        first = 0
        last = len(List_) - 1
        while first <= last:
            mid = (first + last) >> 1
            if List_[mid].tid < tid:
                first = mid + 1
            elif List_[mid].tid > tid:
                last = mid - 1
            else:
                return List_[mid]
        return None

    def _WriteOut(self, prefix: List[int], prefixLen: int, item: int, sumLUtil: float, period: int) -> None:
        """
        To Store the patten

        :param prefix: prefix of itemSet
        :type prefix: list
        :param prefixLen: length of prefix
        :type prefixLen: int
        :param item: the last item
        :type item: int
        :param sumLUtil: sum of utility of itemSet
        :type sumLUtil: float
        :param period: represent the period of itemSet
        :type period: int
        :return: None
        """
        self._itemsCnt += 1
        res = ""
        for i in range(0, prefixLen):
            res += str(prefix[i]) +  "\t"
        res += str(item)
        #res1 = str(sumLUtil) + " : " + str(period)
        self._finalPatterns[res] = [sumLUtil, period]

    def getPatternsAsDataFrame(self) -> _ab._pd.DataFrame:
        """Return the fuzzy periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the fuzzy items of the pattern joined by a space) and ``Support``, ``Periodicity``:

            * ``Support`` (float) -- fuzzy support of the pattern
            * ``Periodicity`` (int) -- largest period of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b[0], b[1]])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])
        return dataFrame

    def getPatterns(self) -> Dict[str, str]:
        """Return the fuzzy periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the labels of the fuzzy items of the pattern joined by a tab) to the list [fuzzy support, periodicity] of the pattern (list).
        """
        return self._finalPatterns

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the fuzzy periodic-frequent patterns to a file.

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
            patternsAndSupport = x.strip() + ":" + str(y[0]) + ":" + str(y[1])
            writer.write("%s \n" % patternsAndSupport)

    def printResults(self) -> None:
        """Print the number of fuzzy periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Fuzzy Periodic-Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _a = _ab._sys.argv
    if len(_a) in (5, 6):
        _ap = FPFPMiner(_a[1], _a[3], _a[4], _a[5] if len(_a) == 6 else "\t")
        _ap.mine()
        _ap.save(_a[2])
        _ap.printResults()
    else:
        print("Usage: python -m PAMI.fuzzyPeriodicFrequentPattern.basic.FPFPMiner inputFile outputFile minSup maxPer [sep]")
        _ab._sys.exit(1)
