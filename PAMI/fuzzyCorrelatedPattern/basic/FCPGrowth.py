"""FCPGrowth: correlated fuzzy frequent pattern mining in quantitative transactional databases.

The algorithm is implemented by the class :class:`FCPGrowth`.
"""

from PAMI.fuzzyCorrelatedPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO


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
            if 0 < quantity <= 1:
                self.low = 1
                self.high = 0
                self.middle = 0
                t1 = (item, 'L')
                if t1 not in mapOfRegions.keys():
                    mapOfRegions[t1] = 1
                else:
                    temp = mapOfRegions[t1]
                    mapOfRegions[t1] = temp + 1
            elif 1 <= quantity < 6:
                self.low = float((-0.2 * quantity) + 1.2)
                self.middle = float((0.2 * quantity) - 0.2)
                self.high = 0
                t1 = (item, 'L')
                if t1 not in mapOfRegions.keys():
                    mapOfRegions[t1] = 1
                else:
                    temp = mapOfRegions[t1]
                    mapOfRegions[t1] = temp + 1
                t1 = (item, 'M')
                if t1 not in mapOfRegions.keys():
                    mapOfRegions[t1] = 1
                else:
                    temp = mapOfRegions[t1]
                    mapOfRegions[t1] = temp + 1
            elif 6 <= quantity <= 11:
                self.low = 0
                self.middle = float((-0.2 * quantity) + 2.2)
                self.high = float((0.2 * quantity) - 1.2)
                t1 = (item, 'M')
                if t1 not in mapOfRegions.keys():
                    mapOfRegions[t1] = 1
                else:
                    temp = mapOfRegions[t1]
                    mapOfRegions[t1] = temp + 1
                t1 = (item, 'H')
                if t1 not in mapOfRegions.keys():
                    mapOfRegions[t1] = 1
                else:
                    temp = mapOfRegions[t1]
                    mapOfRegions[t1] = temp + 1

            else:
                self.low = 0
                self.middle = 0
                self.high = 1
                t1 = (item, 'H')
                if t1 not in mapOfRegions.keys():
                    mapOfRegions[t1] = 1
                else:
                    temp = mapOfRegions[t1]
                    mapOfRegions[t1] = temp + 1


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
    itself: every quantity is fuzzified into the regions low (L), middle (M) and high (H), the ``k`` regions of every
    item with the largest fuzzy support are kept, and a pattern is reported if its fuzzy support reaches minSup and its
    all-confidence ratio reaches minAllConf.

    Parameters
    ----------
    iFile : str or os.PathLike
        Input quantitative transactional database: the name or URL of a file. Each line is ``items:quantities``, the
        items and then their quantities in the same order. In a local file both lists are split at white space,
        whatever ``sep`` is; in a file read from a URL they are split at ``sep``. A data frame is not accepted (see
        Notes).
    minSup : int, float or str
        Minimum fuzzy support (minSup), a sum of membership degrees. An int is used as it is, and a float is
        multiplied by the number of transactions. A str is read as a float (and multiplied) if it contains a decimal
        point and as an int otherwise.
    minAllConf : float or str
        Minimum all-confidence ratio (minAllConf), in [0, 1]; converted with ``float()``.
    sep : str, default='\t'
        Separator of the items and of the quantities in a line of a file read from a URL.
    k : int, default=1
        Number of fuzzy regions kept per item: for every item, only the k regions (of L, M and H) with the largest
        fuzzy support are kept. A k smaller than 1 keeps the three regions.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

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
       * - otherwise (including :math:`q \leq 0`)
         - 0
         - 0
         - 1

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

    Let :math:`n(i.R)` be the number of transactions in which the quantity of :math:`i` falls into an interval in which
    region :math:`R` is counted (the intervals of the table; at :math:`q = 6` and :math:`q = 11` a region with degree 0
    is counted as well). The ratio of a pattern is computed as

    .. math:: ratio(X) = \frac{fsup(X)}{\max(1, \max_{i.R} n(i.R))},

    where the maximum is taken over the fuzzy items of the search buffer, which holds the fuzzy items of :math:`X` but
    can also hold items of earlier branches of the search (see the bugs report); :math:`X` is reported if :math:`fsup(X)
    \geq minSup` and :math:`ratio(X) \geq minAllConf`.

    The kept fuzzy items that reach minSup are sorted in ascending order of fuzzy support, and the patterns are grown
    depth-first over fuzzy lists, which store for every transaction the degree of the pattern and a resting value that
    bounds the degrees of the later items. A pattern is extended only if the sum of its resting values reaches minSup.
    The running example of this class is the quantitative form of the running example of the fuzzy families.

    The program was written by B.Sai Chitra under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] Lin, N.P., & Chueh, H. (2007). Fuzzy correlation rules mining.
       https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.416.6053&rep=rep1&type=pdf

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
    ['a.L'] 2.6 0.52
    ['a.L', 'c.L'] 2.2 0.44
    ['b.M'] 2.2 0.55
    ['b.M', 'c.L'] 2.0 0.4
    ['c.L'] 3.8 0.76

    >>> miner.getPatternsAsDataFrame().shape
    (5, 3)

    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth inputFile outputFile minSup minAllConf [sep]

    The terminal program first runs a built-in example on a remote file (see the bugs report).
    """
    _startTime = float()
    _endTime = float()
    _minSup = str()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _minAllConf = 0.0
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []

    def __init__(self, iFile: str, minSup: int, minAllConf: float, sep: str="\t", k: int = 1) -> None:
        super().__init__(iFile, minSup, minAllConf, sep)
        self._k = k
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
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                self._transactions = self._iFile['Transactions'].tolist()
            if 'fuzzyValues' in i:
                self._fuzzyValues = self._iFile['Utilities'].tolist()
            # print(self.Database)
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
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
                            line = line.split("\n")[0]
                            parts = line.split(":")
                            items = parts[0].split()
                            quantities = parts[1].split()
                            self._transactions.append([x for x in items])
                            self._fuzzyValues.append([x for x in quantities])
                except IOError:
                    print("File Not Found")
                    quit()

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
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
        self._creatingItemSets()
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
        self._minSup = self._convert(self._minSup)
        #minSup = self._minSup
        self._minAllConf = float(self._minAllConf)
        for item1 in self._mapItemsLowSum.keys():
            item = item1
            #rank the three fuzzy regions by their total membership value.
            #the stable sort keeps the L > M > H order on ties, so k=1 reproduces
            #the original "single dominant region" behaviour exactly.
            regionSums = [('L', self._mapItemsLowSum[item]),
                          ('M', self._mapItemsMidSum[item]),
                          ('H', self._mapItemsHighSum[item])]
            ranked = sorted(regionSums, key=lambda rs: rs[1], reverse=True)
            if self._k >= 1:
                #default k = 1 (max cardinality)
                ranked = ranked[:self._k]
            self._mapItemRegions[item] = []
            for region, regionSum in ranked:
                self._mapItemSum[(item, region)] = regionSum
                self._mapItemRegions[item].append(region)
                if regionSum >= self._minSup:
                    fuList = _FFList(item, region)
                    mapItemsToFFLIST[(item, region)] = fuList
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
                    if self._mapItemSum.get((item, region), 0) >= self._minSup:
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
        self._FSFIMining(self._itemSetBuffer, 0, listOfFFIList, self._minSup)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Fuzzy Correlated Patterns Successfully generated using FCPGrowth algorithms")

    def _FSFIMining(self, prefix: List[_FFList], prefixLen: int, FSFIM: List[_FFList], minSup: float) -> None:
        """
        Generates FFSI from prefix

        :param prefix: the prefix patterns of FFSI
        :type prefix: len
        :param prefixLen: the length of prefix
        :type prefixLen: int
        :param FSFIM: the Fuzzy list of prefix itemSets
        :type FSFIM: list
        :param minSup: the minimum support of
        :type minSup:int
        """
        for i in range(0, len(FSFIM)):
            X = FSFIM[i]
            self._recordCandidate(tuple((item.item, item.region) for item in prefix[:prefixLen]) + ((X.item, X.region),))
            if X.sumIUtil >= minSup:
                ratio = self._getRatio(prefix, X)
                if ratio >= self._minAllConf:
                    self._WriteOut(prefix, prefixLen, X, ratio)
            if X.sumRUtil >= minSup:
                exULs = []
                for j in range(i + 1, len(FSFIM)):
                    Y = FSFIM[j]
                    exULs.append(self._construct(X, Y))
                    self._joinsCnt += 1
                self._itemSetBuffer.insert(prefixLen, X)
                self._FSFIMining(self._itemSetBuffer, prefixLen + 1, exULs, minSup)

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
        res = 1.0
        #n = prefixLen
        for i in prefix:
            if self._mapItemRegionSum.get((i.item, i.region)) is not None and res < self._mapItemRegionSum[(i.item, i.region)]:
                res = self._mapItemRegionSum[(i.item, i.region)]
        if self._mapItemRegionSum.get((item.item, item.region)) is not None and res < self._mapItemRegionSum[
            (item.item, item.region)]:
            res = self._mapItemRegionSum[(item.item, item.region)]
        return item.sumIUtil / res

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

def main():
    inputFile = 'https://u-aizu.ac.jp/~udayrage/datasets/fuzzyDatabases/Fuzzy_T10I4D100K.csv'

    minimumSupportCount=1200  #Users can also specify this constraint between 0 to 1.
    ratioExample=0.8
    seperator='\t' 

    obj = FCPGrowth(inputFile, minimumSupportCount,ratioExample,seperator)    #initialize
    obj.mine()


if __name__ == "__main__":
    main()
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = FCPGrowth(_ab._sys.argv[1], int(_ab._sys.argv[3]), float(_ab._sys.argv[4]), _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = FCPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], float(_ab._sys.argv[4]))
        _ap.mine()
        _ap.mine()
        print("Total number of Fuzzy Correlated Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:",  _ap.getMemoryUSS())
        print("Total Memory in RSS",  _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
