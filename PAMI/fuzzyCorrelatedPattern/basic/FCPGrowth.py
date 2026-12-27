"""FCPGrowth: correlated fuzzy frequent pattern mining in quantitative transactional databases.

The algorithm is implemented by the class :class:`FCPGrowth`.
"""

from PAMI.fuzzyCorrelatedPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters
from PAMI.fuzzyFrequentPattern.basic import abstract as _fuzzy


class _FFList:
    """
    A class represent a Fuzzy List of an element

    :Attributes:

        item: int
            the item name
        sumIUtil: float
            the sum of utilities of a fuzzy item in database
        sumRUtil: float
            the sum of resting values of a fuzzy item in database
        elements: list
            a list of elements contain tid,Utility and resting values of element in each transaction

    :Methods:

        addElement(element)
            Method to add an element to this fuzzy list and update the sums at the same time.
        printElement(e)
            Method to print elements            

    """

    def __init__(self, itemName: str, region: str) -> None:
        self.item = itemName
        self.region = region
        self.sumIUtil = 0.0
        self.sumRUtil = 0.0
        self.elements = []

    def addElement(self, element: 'Element') -> None:
        """
        A Method that add a new element to FFList

        :param element: an element to be added to FFList
        :param element: Element
        """

        self.sumIUtil += element.IUtils
        self.sumRUtil += element.RUtils
        self.elements.append(element)


class Element:
    """Entry of a fuzzy list: a transaction, the degree of the pattern in it and its resting value."""

    def __init__(self, tid: int, IUtil: float, RUtil: float) -> None:
        self.tid = tid
        self.IUtils = IUtil
        self.RUtils = RUtil


class _Regions:
    """
    A class calculate the region value

    :Attributes:

        low : int
            low region value
        middle: int
            middle region value
        high : int
            high region values
    """

    def __init__(self, item: str, quantity: int, regionsNumber: int, mapOfRegions: Dict) -> None:
        self.low = 0
        self.middle = 0
        self.high = 0
        if regionsNumber == 3:
            if quantity <= 0:
                pass
            elif quantity <= 1:
                self.low = 1
            elif quantity <= 11:
                # the degrees are the doubles nearest to their exact values, as in cuFCPGrowth
                if quantity != int(quantity):
                    quantity = _fuzzy._fs.decimal(quantity)
                if quantity < 6:
                    self.low = float((6 - quantity) / 5)
                    self.middle = float((quantity - 1) / 5)
                else:
                    self.middle = float((11 - quantity) / 5)
                    self.high = float((quantity - 6) / 5)
            else:
                self.high = 1
            # a region is counted only in the transactions in which its degree is positive
            for region, degree in (('L', self.low), ('M', self.middle), ('H', self.high)):
                if degree > 0:
                    mapOfRegions[(item, region)] = mapOfRegions.get((item, region), 0) + 1


class _Pair:

    """
    A class to store item and it's quantity together
    """

    def __init__(self) -> None:
        """
        A Class to Store item and its quantity together
        """
        self.item = 0
        self.quantity = 0
        self.region = 'N'


from PAMI._candidatePatterns import CandidatePatternsMixin


class FCPGrowth(CandidatePatternsMixin, _ab._corelatedFuzzyFrequentPatterns):
    r"""Correlated fuzzy frequent pattern mining with the FCPGrowth algorithm.

    FCPGrowth discovers the correlated fuzzy frequent patterns of a quantitative transactional database, in the model of
    fuzzy correlation rules [1]_. Unlike the other fuzzy miners, it reads quantities and applies membership functions
    itself: every quantity is fuzzified into the regions low (L), middle (M) and high (H), the ``numRegions`` regions of every
    item with the largest fuzzy support are kept, and a pattern is reported if its fuzzy support reaches minSup and its
    all-confidence ratio reaches minAllConf.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input quantitative transactional database: the name or URL of a file, or a data frame. Each line of a file
        is ``items:quantities``, the items separated by ``sep``, a colon, and their quantities in the same order,
        separated by ``sep``. A data frame has the columns ``Transactions`` (lists of items) and ``fuzzyValues``
        (lists of quantities).
    minSup : int, float or str
        Minimum fuzzy support (minSup), a sum of membership degrees. An int is used as it is, and a float is
        multiplied by the number of transactions. A str is read as a float (and multiplied) if it contains a decimal
        point and as an int otherwise.
    minAllConf : float or str
        Minimum all-confidence ratio (minAllConf), in [0, 1]; converted with ``float()``.
    sep : str, default='\t'
        Separator of the items and of the quantities in a line of a file.
    numRegions : int, default=1
        Number of fuzzy regions kept per item: for every item, only the k regions (of L, M and H) with the largest
        fuzzy support are kept. A k smaller than 1 keeps the three regions. A pattern never contains two regions of
        one item.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("FCPGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries a membership in [0, 1].
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``minAllConf``: a number in (0, 1].
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``numRegions``: an int of at least 0 (fuzzy regions kept per item; 0 keeps every region).
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``k`` (use ``numRegions``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    FFIMiner : Fuzzy frequent patterns from given membership degrees.
    cuFCPGrowth : Level-wise GPU version.

    Notes
    -----
    The quantity :math:`q` of an item is fuzzified into the regions L, M and H by the fixed membership functions of the
    code:

    .. list-table::
       :header-rows: 1

       * - quantity
         - :math:`\mu_L(q)`
         - :math:`\mu_M(q)`
         - :math:`\mu_H(q)`
       * - :math:`0 < q \leq 1`
         - 1
         - 0
         - 0
       * - :math:`1 < q < 6`
         - :math:`1.2 - 0.2q`
         - :math:`0.2q - 0.2`
         - 0
       * - :math:`6 \leq q \leq 11`
         - 0
         - :math:`2.2 - 0.2q`
         - :math:`0.2q - 1.2`
       * - :math:`q > 11`
         - 0
         - 0
         - 1
       * - :math:`q \leq 0`
         - 0
         - 0
         - 0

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

    Let :math:`n(i.R)` be the number of transactions in which the degree of the fuzzy item :math:`i.R` is positive.
    The ratio of a pattern is computed as

    .. math:: ratio(X) = \frac{fsup(X)}{\max(1, \max_{i.R \in X} n(i.R))},

    and :math:`X` is reported if :math:`fsup(X) \geq minSup` and :math:`ratio(X) \geq minAllConf`. A pattern contains
    at most one region of each item, also when ``numRegions`` is 2 or more.

    The running example of this class is the quantitative form of the running example of the fuzzy families. A
    candidate is a pattern whose fuzzy list the algorithm visits and whose fuzzy support it compares with minSup.

    The program was written by B.Sai Chitra under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    FCPGrowth fuzzifies the quantities, keeps the dominant regions of every item and grows the patterns depth-first
    over fuzzy lists, in the manner of FFI-Miner, testing the all-confidence ratio only when a pattern is output.
    The algorithm has the following steps.

    1. *Fuzzification.* A first scan applies the membership functions to every quantity, accumulates the fuzzy
       support of every region of every item and counts :math:`n(i.R)`, the number of transactions in which the
       degree of :math:`i.R` is positive (for all three regions, also those that are not kept later).
    2. *Selection of regions.* For every item the ``numRegions`` regions with the largest fuzzy support are kept (ties in the
       order L, M, H); a kept fuzzy item whose fuzzy support is below minSup is discarded, which is safe since the
       fuzzy support is anti-monotone. The remaining fuzzy items are sorted in ascending order of fuzzy support.
    3. *Fuzzy lists.* A second scan builds the fuzzy list of every remaining fuzzy item: for every transaction in
       which its degree is positive, the transaction identifier, the degree :math:`\mu_{i.R}(T)` and the resting
       value :math:`r(i.R, T)`, which is the sum of the degrees of :math:`i.R` and of all the fuzzy items that follow
       it in the order of step 2 in :math:`T`.
    4. *Depth-first search.* For every fuzzy list :math:`X` of the current level (a candidate), :math:`X` is output
       if :math:`fsup(X) \geq minSup` and :math:`ratio(X) \geq minAllConf`. If the sum of its resting values reaches
       minSup, :math:`X` is joined with every later fuzzy list :math:`Y` of the level that is not a region of an item
       of :math:`X`; the join intersects the transactions by binary search, takes the minimum of the two degrees and
       the resting value of :math:`Y`, and the joined lists are mined recursively.
    5. *Termination.* A branch ends when its level is empty; the output patterns are returned by
       :meth:`getPatterns` with their fuzzy support and ratio.

    *Pruning.* For every extension :math:`X \cup Y`, :math:`\mu_{X \cup Y}(T) \leq \mu_Y(T) \leq r(X, T)`, which
    implies :math:`fsup(X \cup Y) \leq \sum_{T} r(X, T)`; a pattern whose resting values sum to less than minSup
    therefore has no extension that reaches minSup. Whereas FFI-Miner excludes the degree of the item itself from the
    remaining value, the resting value of the code includes it, so that the bound is safe but looser. The ratio is not
    anti-monotone, and it is used only to filter the output, never to prune.

    *Invariant.* The fuzzy list of a pattern holds exactly the transactions that contain all its fuzzy items, with
    the degree of the pattern in each, and every pattern is visited once, as an extension in the order of step 2.

    *Running example* (the database of the Examples, minSup = 1, minAllConf = 0.4). The region sums are a: L 2.6,
    M 1.4; b: M 2.2, H 1.8; c: L 3.8, M 1.2, so with ``k = 1`` the kept fuzzy items are b.M, a.L and c.L, in this
    order. The counts are :math:`n(a.L) = 4`, :math:`n(b.M) = 4` and :math:`n(c.L) = 5`. The resting values of b.M
    sum to 7.2, so b.M is extended to (b.M, a.L), of fuzzy support 1.2 and ratio 1.2 / 4 = 0.3, which is not output,
    and to (b.M, c.L), of fuzzy support 2.0 and ratio 0.4, which is output; (b.M, a.L, c.L) has fuzzy support 1.2
    and ratio 0.24. Finally (a.L, c.L) has fuzzy support 2.2 and ratio 0.44. Seven candidates are visited, so
    :meth:`getNumberOfCandidates` returns 7, and five patterns are output.

    References
    ----------
    .. [1] N. P. Lin and H.-E. Chueh, "Fuzzy correlation rules mining," in *Proc. 6th WSEAS International Conference
       on Applied Computer Science*, Hangzhou, China, 2007, pp. 13-18.
       https://www.wseas.us/e-library/conferences/2007hangzhou/papers/560-305.pdf

    Examples
    --------
    >>> _ = open("quantitativeDB.txt", "w").write(
    ...     "a\tb\tc:2\t8\t1\n" "a\tb\tc:3\t10\t4\n" "a\tc:2\t3\n" "b\tc:9\t1\n" "a\tb\tc:4\t6\t2\n")
    >>> from PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth import FCPGrowth
    >>> miner = FCPGrowth("quantitativeDB.txt", minSup=1, minAllConf=0.4)
    >>> miner.mine()
    Fuzzy Correlated Patterns Successfully generated using FCPGrowth algorithms
    >>> for pattern, (support, ratio) in sorted(miner.getPatterns().items()):
    ...     print(pattern.split("\t"), round(support, 2), round(ratio, 2))
    ['a.L'] 2.6 0.65
    ['a.L', 'c.L'] 2.2 0.44
    ['b.M'] 2.2 0.55
    ['b.M', 'c.L'] 2.0 0.4
    ['c.L'] 3.8 0.76

    >>> miner.getPatternsAsDataFrame().shape
    (5, 3)

    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth inputFile outputFile minSup minAllConf [sep]
    """
    _startTime = float()
    _endTime = float()
    _minSup = str()
    _iFile = " "
    _oFile = " "
    _minAllConf = 0.0
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()

    @_renamedParameters(k='numRegions')
    def __init__(self, iFile: str, minSup: int, minAllConf: float, sep: str="\t", numRegions: int = 1) -> None:
        self._Database = []
        super().__init__(iFile, minSup, minAllConf, sep)
        self._k = numRegions
        self._temp = {}
        self._mapItemRegionSum = {}
        self._itemsCnt = 0
        self._mapItemsLowSum = {}
        self._mapItemsMidSum = {}
        self._mapItemsHighSum = {}
        self._mapItemSum = {}
        self._mapItemRegions = {}
        self._joinsCnt = 0
        self._BufferSize = 200
        self._itemSetBuffer = []
        self._finalPatterns = {}
        self._dbLen = 0
        self._transactions = []
        self._fuzzyValues = []

    def _compareItems(self, o1: _FFList, o2: _FFList) -> int:
        """
        A Function that sort all FFI-list in ascending order of Support

        :param o1: First FFI-list

        :type o1: _FFList

        :param o2: Second FFI-list

        :type o1: _FFList

        :return: Comparision Value

        :rtype: int
        """
        compare = self._mapItemSum[(o1.item, o1.region)] - self._mapItemSum[(o2.item, o2.region)]
        if compare == 0:
            # return int(o1.item) - int(o2.item)
            return 1
        else:
            return compare

    def _findElementWithTID(self, uList: _FFList, tid: int) -> Element:
        """
        To find element with same tid as given

        :param uList: fuzzyList
        :type uList: FFI-List
        :param tid: transaction id
        :type tid: int
        :return: element eith tid as given
        :rtype: element if exists or None
        """
        List_ = uList.elements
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

    def _convert(self, value: Union[int, float, str]) -> float:
        """
        To convert the given user specified value

        :param value: user specified value

        :return: converted value

        :rtype: float
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (len(self._transactions) * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (len(self._transactions) * value)
            else:
                value = int(value)
        return value
    
    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable

        :return: None
        """
        self._transactions, self._fuzzyValues = [], []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'FCPGrowth', 'fuzzy')
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                self._transactions = self._iFile['Transactions'].tolist()
            if 'fuzzyValues' in i:
                self._fuzzyValues = self._iFile['fuzzyValues'].tolist()
            # print(self.Database)
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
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
                    self._transactions.append([x for x in items])
                    self._fuzzyValues.append([x for x in quantities])
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            if not line.strip():
                                continue
                            line = line.split("\n")[0]
                            parts = line.split(":")
                            items = parts[0].strip().split(self._sep)
                            quantities = parts[1].strip().split(self._sep)
                            self._transactions.append([x for x in items])
                            self._fuzzyValues.append([x for x in quantities])
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of correlated fuzzy frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()


    def mine(self) -> None:
        """Mine the complete set of correlated fuzzy frequent patterns from the input database.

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
        self._temp = {}
        self._mapItemRegionSum = {}
        self._itemsCnt = 0
        self._mapItemsLowSum = {}
        self._mapItemsMidSum = {}
        self._mapItemsHighSum = {}
        self._mapItemSum = {}
        self._mapItemRegions = {}
        self._joinsCnt = 0
        self._itemSetBuffer = []
        self._finalPatterns = {}
        self._creatingItemSets()
        self._dbLen = len(self._transactions)
        for tr in range(len(self._transactions)):
            items = self._transactions[tr]
            quantities = self._fuzzyValues[tr]
            for i in range(0, len(items)):
                item = items[i]
                regions = _Regions(item, float(quantities[i]), 3, self._mapItemRegionSum)
                if item in self._mapItemsLowSum.keys():
                    low = self._mapItemsLowSum[item]
                    low += regions.low
                    self._mapItemsLowSum[item] = low
                else:
                    self._mapItemsLowSum[item] = regions.low
                if item in self._mapItemsMidSum.keys():
                    mid = self._mapItemsMidSum[item]
                    mid += regions.middle
                    self._mapItemsMidSum[item] = mid
                else:
                    self._mapItemsMidSum[item] = regions.middle
                if item in self._mapItemsHighSum.keys():
                    high = self._mapItemsHighSum[item]
                    high += regions.high
                    self._mapItemsHighSum[item] = high
                else:
                    self._mapItemsHighSum[item] = regions.high
        listOfFFIList = []
        mapItemsToFFLIST = {}
        minSup = _fuzzy._ExactMinSup(self._minSup, self._convert(self._minSup), self._dbLen,
                                     max(map(len, self._transactions), default=0))
        # the threshold as given, for an exact comparison of the ratios that are too close to it
        self._minAllConfInput = self._minAllConf
        self._minAllConf = float(self._minAllConf)
        sums = {}
        for item in self._mapItemsLowSum:
            sums[(item, 'L')] = self._mapItemsLowSum[item]
            sums[(item, 'M')] = self._mapItemsMidSum[item]
            sums[(item, 'H')] = self._mapItemsHighSum[item]
        # the regions of every item in descending order of fuzzy support; a tie keeps the order L, M, H
        ranked = _fuzzy._rankedRegions(sums, self._k, self._dbLen, self._exactRegionSums, lambda label: label[0])
        sums = {label: sums[label] for labels in ranked.values() for label in labels}
        frequent = set(minSup.frequentLabels(sums, self._exactRegionSums))
        for item, labels in ranked.items():
            self._mapItemRegions[item] = [region for _, region in labels]
            for label in labels:
                self._mapItemSum[label] = sums[label]
                if label in frequent:
                    fuList = _FFList(*label)
                    mapItemsToFFLIST[label] = fuList
                    listOfFFIList.append(fuList)
        listOfFFIList.sort(key=_ab._functools.cmp_to_key(self._compareItems))
        tid = 0
        for tr in range(len(self._transactions)):
            items = self._transactions[tr]
            quantities = self._fuzzyValues[tr]
            revisedTransaction = []
            for i in range(0, len(items)):
                item = items[i]
                regions = _Regions(item, float(quantities[i]), 3, self._temp)
                regionValue = {'L': regions.low, 'M': regions.middle, 'H': regions.high}
                for region in self._mapItemRegions.get(item, []):
                    if (item, region) in mapItemsToFFLIST:
                        pair = _Pair()
                        pair.item = item
                        pair.region = region
                        pair.quantity = regionValue[region]
                        if pair.quantity > 0:
                            revisedTransaction.append(pair)
            revisedTransaction.sort(key=_ab._functools.cmp_to_key(self._compareItems))
            remainUtil = 0
            for i in range(len(revisedTransaction) - 1, -1, -1):
                pair = revisedTransaction[i]
                remainUtil += pair.quantity
                if pair.quantity > remainUtil:
                    remainingUtility = pair.quantity
                else:
                    remainingUtility = remainUtil
                if mapItemsToFFLIST.get((pair.item, pair.region)) is not None:
                    FFListOfItem = mapItemsToFFLIST[(pair.item, pair.region)]
                    element = Element(tid, pair.quantity, remainingUtility)
                    FFListOfItem.addElement(element)
            tid += 1
        self._FSFIMining(self._itemSetBuffer, 0, listOfFFIList, minSup)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Fuzzy Correlated Patterns Successfully generated using FCPGrowth algorithms")

    def _FSFIMining(self, prefix: List[_FFList], prefixLen: int, FSFIM: List[_FFList],
                    minSup: _fuzzy._ExactMinSup) -> None:
        """
        Generates FFSI from prefix

        :param prefix: the prefix patterns of FFSI
        :type prefix: len
        :param prefixLen: the length of prefix
        :type prefixLen: int
        :param FSFIM: the Fuzzy list of prefix itemSets
        :type FSFIM: list
        :param minSup: the comparison with the minimum support
        :type minSup: _ExactMinSup
        """
        for i in range(0, len(FSFIM)):
            X = FSFIM[i]
            self._recordCandidate(tuple((item.item, item.region) for item in prefix[:prefixLen]) + ((X.item, X.region),))
            X.sumIUtil, reached = minSup.reaches(X.sumIUtil, lambda: [e.IUtils for e in X.elements])
            if reached:
                ratio, reached = self._reachesRatio(prefix[:prefixLen], X)
                if reached:
                    self._WriteOut(prefix, prefixLen, X, ratio)
            if X.sumRUtil >= minSup.lower:
                exULs = []
                for j in range(i + 1, len(FSFIM)):
                    Y = FSFIM[j]
                    if Y.item == X.item:
                        # a pattern holds at most one region of an item
                        continue
                    exULs.append(self._construct(X, Y))
                    self._joinsCnt += 1
                self._itemSetBuffer[prefixLen:] = [X]
                self._FSFIMining(self._itemSetBuffer, prefixLen + 1, exULs, minSup)

    def _exactRegionSums(self, labels) -> Dict:
        """
        Compute the exact fuzzy supports of some regions in one scan of the database.

        :param labels: set of pairs (item, region)
        :return: dict that maps every pair to its fuzzy support (a Fraction)
        """
        degrees = {label: [] for label in labels}
        items = {item for item, _ in labels}
        for transaction, quantities in zip(self._transactions, self._fuzzyValues):
            for item, quantity in zip(transaction, quantities):
                if item in items:
                    regions = _Regions(item, float(quantity), 3, {})
                    for region, degree in (('L', regions.low), ('M', regions.middle), ('H', regions.high)):
                        if (item, region) in degrees:
                            degrees[(item, region)].append(degree)
        return {label: _fuzzy._fs.exactSupport(values) for label, values in degrees.items()}

    def _reachesRatio(self, prefix: List[_FFList], X: _FFList) -> Tuple:
        """
        Compare the ratio of a pattern with minAllConf, exactly when it is within its rounding error.

        :param prefix: the fuzzy items of the pattern before its last one
        :param X: the fuzzy list of the pattern
        :return: the ratio and whether it reaches minAllConf
        """
        ratio = self._getRatio(prefix, X)
        # an upper bound of the bound of _fuzzySupport.reachesRatio, which avoids most of its calls
        if abs(ratio - self._minAllConf) > (self._dbLen + 8) * 2.0 ** -51 * (ratio + self._minAllConf):
            return ratio, ratio >= self._minAllConf
        return _fuzzy._fs.reachesRatio(X.sumIUtil, self._denominator(prefix, X), self._minAllConfInput, self._dbLen,
                                       lambda: [e.IUtils for e in X.elements])

    def _construct(self, px: _FFList, py: _FFList) -> _FFList:
        """
        A function to construct a new Fuzzy itemSet from 2 fuzzy itemSets

        :param px:the itemSet px
        :type px:FFI-List
        :param py:itemSet py
        :type py:FFI-List
        :return :the itemSet of pxy(px and py)
        :rtype :FFI-List
        """
        pxyUL = _FFList(py.item, py.region)
        for ex in px.elements:
            ey = self._findElementWithTID(py, ex.tid)
            if ey is None:
                continue
            eXY = Element(ex.tid, min([ex.IUtils, ey.IUtils], key=lambda x: float(x)), ey.RUtils)
            pxyUL.addElement(eXY)
        return pxyUL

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

    def _getRatio(self, prefix: List[_FFList], item: _FFList) -> float:
        """
        Method to calculate the ration of itemSet

        :param prefix: prefix of itemSet
        :type prefix: list
        :param item: the last item
        :type item: FFList
        :return : correlated ratio
        :rtype: float
        """
        return item.sumIUtil / self._denominator(prefix, item)

    def _denominator(self, prefix: List[_FFList], item: _FFList) -> int:
        """
        Return the denominator of the ratio: the largest number of transactions of a fuzzy item of the pattern.

        :param prefix: prefix of itemSet
        :type prefix: list
        :param item: the last item
        :type item: FFList
        """
        res = 1   # an int, so that a Fraction divided by it stays exact
        for i in prefix:
            if self._mapItemRegionSum.get((i.item, i.region)) is not None and res < self._mapItemRegionSum[(i.item, i.region)]:
                res = self._mapItemRegionSum[(i.item, i.region)]
        if self._mapItemRegionSum.get((item.item, item.region)) is not None and res < self._mapItemRegionSum[
            (item.item, item.region)]:
            res = self._mapItemRegionSum[(item.item, item.region)]
        return res

    def _WriteOut(self, prefix: List[_FFList], prefixLen: int, item: _FFList, ratio: float) -> None:
        """
        To Store the patten

        :param prefix: prefix of itemSet
        :type prefix: list
        :param prefixLen: length of prefix
        :type prefixLen: int
        :param item: the last item
        :type item: FFList
        :param ratio: the ratio of itemSet
        :type ratio: float
        :return: None
        """
        self._itemsCnt += 1
        res = ""
        for i in range(0, prefixLen):
            res += str(prefix[i].item) + "." + str(prefix[i].region) + '\t'
        res += str(item.item) + "." + str(item.region)
        #res1 = str(item.sumIUtil) + " : " + str(ratio) + "\n"
        self._finalPatterns[res] = [item.sumIUtil, ratio]

    def getPatterns(self) -> Dict[str, List[float]]:
        """Return the correlated fuzzy frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the fuzzy items of the pattern, written ``item.region`` and joined by a tab) to the list [fuzzy support, all-confidence ratio] of the pattern (list of float).
        """
        return self._finalPatterns

    def getPatternsAsDataFrame(self) -> _ab._pd.DataFrame:
        """Return the correlated fuzzy frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the fuzzy items of the pattern joined by a space) and ``Support``, ``Confidence``:

            * ``Support`` (float) -- fuzzy support of the pattern
            * ``Confidence`` (float) -- all-confidence ratio of the pattern
        """
        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b[0], b[1]])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Confidence'])
        return dataframe

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the correlated fuzzy frequent patterns to a file.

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
        """Print the number of correlated fuzzy frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Fuzzy Correlated Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())

if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = FCPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], float(_ab._sys.argv[4]), _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = FCPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], float(_ab._sys.argv[4]))
        _ap.mine()
        print("Total number of Fuzzy Correlated Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:",  _ap.getMemoryUSS())
        print("Total Memory in RSS",  _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth inputFile outputFile minSup minAllConf [sep]")
        _ab._sys.exit(1)
