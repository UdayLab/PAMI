"""F3PMiner: fuzzy partial periodic pattern mining in quantitative irregular multiple time series.

The algorithm is implemented by the class :class:`F3PMiner`.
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

from PAMI.fuzzyPartialPeriodicPatterns.basic import abstract as _ab
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


class _FFList:
    """
     A class represent a Fuzzy List of an element

    :Attributes:

         item : int
             the item name
         sumIUtil : float
             the sum of utilities of an fuzzy item in database
         sumRUtil : float
             the sum of resting values of a fuzzy item in database
         elements : list
             a list of elements contain tid,Utility and resting values of element in each transaction

    :Methods:

        addElement(element)
            Method to add an element to this fuzzy list and update the sums at the same time.
        printElement(e)
            Method to print elements

    """

    def __init__(self, itemName):
        self.item = itemName
        self.sumIUtil = 0.0
        self.elements = []

    def addElement(self, element):
        """
        A Method that add a new element to FFList

        :param element: an element to be added to FFList
        :type element: Element
        """
        self.sumIUtil += element.iUtils
        self.elements.append(element)

    def printElement(self):
        """
        A method to print elements
        """
        for ele in self.elements:
            print(ele.tid, ele.iUtils, ele.rUtils)


class _Element:
    """
    A class represents an Element of a fuzzy list

    :Attributes:

        tid : int
            keep tact of transaction id
        iUtils : float
            the utility of an fuzzy item in the transaction
        rUtils : float
            the  resting value of an fuzzy item in the transaction
    """

    def __init__(self, tid, iUtil):
        self.tid = tid
        self.iUtils = iUtil


class _Pair:
    """
    A class to store item and it's quantity together
    """

    def __init__(self):
        self.item = 0
        self.quantity = 0


from PAMI._candidatePatterns import CandidatePatternsMixin


class F3PMiner(CandidatePatternsMixin, _ab._fuzzyPartialPeriodicPatterns):
    r"""Fuzzy partial periodic pattern mining with the F3P-Miner algorithm.

    F3P-Miner [1]_ discovers the fuzzy partial periodic patterns of a fuzzy irregular multiple time series that is split
    into periods: the sets of timed fuzzy events whose fuzzy support over the periods reaches minSup. It reads the
    degrees of the events (it applies no membership function), keeps the ``numRegions`` strongest regions of every timed item and
    grows the patterns depth-first over fuzzy lists.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input database: the name or URL of a file, or a data frame. Each line of a text file is one transaction (a
        period of the series), written ``times:labels:degrees``: the time of every event, the fuzzy item of every
        event (``item.region``) and its membership degree, each list separated by ``sep`` and in the same order.
        Every event becomes the label ``(time,item.region)``; if an event occurs twice in a line, the larger of its
        degrees is used. A data frame has the columns ``Transactions`` (lists of labels, used as they are) and
        ``fuzzyValues`` (lists of degrees).
    minSup : int, float or str
        Minimum fuzzy support (minSup), a sum of membership degrees. An int is used as it is, and a float is
        multiplied by the number of transactions. A str is read as a float (and multiplied) if it contains a decimal
        point and as an int otherwise.
    sep : str, default='\t'
        Separator of the labels and of the degrees in a line of a text file.
    numRegions : int, default=1
        Number of fuzzy regions kept per timed item. A label is split at its last ``.`` into the timed item, such as
        ``(1,a``, and the region, and for every timed item only the k regions with the largest fuzzy support are
        kept. A k smaller than 1 keeps every region. A pattern never contains two regions of one timed item.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("F3PMiner", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries a membership in [0, 1].
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``numRegions``: an int of at least 0 (fuzzy regions kept per item; 0 keeps every region).
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``k`` (use ``numRegions``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    cuF3PMiner : Level-wise GPU version.
    FPPFPMiner : Fuzzy partial periodic-frequent patterns in temporal databases.

    Notes
    -----
    Every line of the input is one transaction, and every event of a line is the fuzzy item ``(t,i.R)``, the fuzzy item
    :math:`i.R` at the time :math:`t`; two events match only if they have the same time and the same fuzzy item. When
    each line holds one period of an irregular multiple time series and :math:`t` is the position within the period, a
    pattern is a set of events that recurs in the periods, and its fuzzy support is the sum over the periods of its
    degree, that is, its fuzzy periodic-support. The code computes

    .. math:: fsup(X) = \sum_{T,\; X \subseteq T} \min_{e \in X} \mu_e(T),

    and reports :math:`X` if :math:`fsup(X) \geq minSup`; no other periodicity measure (such as a maximum period) is
    computed.

    The fuzzy list of a pattern :math:`X` is the list of pairs :math:`(T, \min_{e \in X} \mu_e(T))` over the
    transactions :math:`T` that contain :math:`X`, so that :math:`fsup(X)` is the sum of its degrees. The supports
    in :meth:`getPatterns` are strings.

    The program was written by PALLA Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    F3P-Miner is a depth-first search over fuzzy lists: the fuzzy list of an extension is computed from the lists
    of the two patterns that generate it, so that the database is scanned only to build the lists of the
    events. The algorithm has the following steps.

    1. *Fuzzy supports of the events.* One scan merges repeated events of a transaction (keeping the larger
       degree) and sums the degrees of every event.
    2. *Selection of regions.* The label of every event is split at its last ``.`` into the timed item and the
       region, and only the ``numRegions`` regions of each timed item with the largest fuzzy support are kept (``k=1`` is
       the maximum scalar cardinality strategy of the fuzzy-mining literature: one representative region per
       item).
    3. *Fuzzy lists.* The events whose fuzzy support reaches minSup are sorted in ascending order of fuzzy
       support (ties in ascending order of label), and a second scan builds the fuzzy list of each of them.
    4. *Depth-first search.* Each member :math:`X` of a class is a candidate; if
       :math:`fsup(X) \geq minSup`, it is output, and it is joined with every later member :math:`Y` that is not
       a region of the same timed item: the fuzzy list of :math:`X \cup Y` keeps the transactions common to both
       lists with the smaller degree. The joins form the class of :math:`X`, which is searched recursively.
       Since :math:`\min_{e \in X \cup Y} \mu_e(T) \leq \min_{e \in X} \mu_e(T)` and the transactions of
       :math:`X \cup Y` are among those of :math:`X`, the fuzzy support is anti-monotone, which implies that a
       pattern below minSup has no superset that reaches it and is not extended.
    5. *Termination.* A branch ends at an empty class or at a pattern below minSup.

    *Running example* (the file of the Examples, minSup = 1, k = 1). The fuzzy supports are (1,a.L) 2.2, (2,b.M)
    1.2, (2,c.L) 2.6 and (3,c.L) 0.4; every timed item has a single region, so that no region is removed, and
    (3,c.L) fails minSup. The order is (2,b.M), (1,a.L), (2,c.L). The join of (2,b.M) and (1,a.L) has the degrees
    0.6 and 0.2 in the first two transactions, a fuzzy support of 0.8, and is not extended, whereas
    (2,b.M) with (2,c.L) reaches 0.6 + 0.4 = 1.0 and (1,a.L) with (2,c.L) reaches 0.8 + 0.6 = 1.4. Five patterns
    are found, and :meth:`getNumberOfCandidates` returns 6 (three events and three joins).

    References
    ----------
    .. [1] P. Veena, P. Likhitha, R. U. Kiran, J. M. Luna, P. Fournier-Viger and K. Zettsu, "Discovering fuzzy partial
       periodic patterns in quantitative irregular multiple time series," in *Proc. IEEE International Conference on
       Fuzzy Systems (FUZZ-IEEE)*, 2023, pp. 1-7. https://doi.org/10.1109/FUZZ52849.2023.10309773

    Examples
    --------
    >>> _ = open("fuzzyTimeSeries.txt", "w").write(
    ...     "1\t2\t2:a.L\tb.M\tc.L:0.8\t0.6\t1.0\n"
    ...     "1\t2\t3:a.L\tb.M\tc.L:0.6\t0.2\t0.4\n"
    ...     "1\t2:a.L\tc.L:0.8\t0.6\n"
    ...     "2\t2:b.M\tc.L:0.4\t1.0\n")
    >>> from PAMI.fuzzyPartialPeriodicPatterns.basic.F3PMiner import F3PMiner
    >>> miner = F3PMiner("fuzzyTimeSeries.txt", minSup=1)
    >>> miner.mine()
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern.split("\t"), round(float(support), 2))
    ['(1,a.L)'] 2.2
    ['(1,a.L)', '(2,c.L)'] 1.4
    ['(2,b.M)'] 1.2
    ['(2,b.M)', '(2,c.L)'] 1.0
    ['(2,c.L)'] 2.6

    >>> miner.getPatternsAsDataFrame().shape
    (5, 2)

    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.fuzzyPartialPeriodicPatterns.basic.F3PMiner inputFile outputFile minSup [sep]
    """
    
    _startTime = float()
    _endTime = float()
    _minSup = str()
    _iFile = " "
    _oFile = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _sep = "\t"

    @_renamedParameters(k='numRegions')
    def __init__(self, iFile, minSup, sep="\t", numRegions=1):
        super().__init__(iFile, minSup, sep)
        self._k = numRegions
        self._startTime = 0
        self._endTime = 0
        self._itemsCnt = 0
        self._mapItemSum = {}
        self._mapItemRegions = {}
        self._joinsCnt = 0
        self._BufferSize = 200
        self._itemSetBuffer = []
        self._transactions = []
        self._fuzzyValues = []
        self._ts = []
        self._finalPatterns = {}
        self._dbLen = 0

    def _compareItems(self, o1, o2):
        """
        A Function that sort all ffi-list in ascending order of Support

        :param o1: First FFI-list
        :type o1: _FFList
        :param o2: Second FFI-list
        :type o2: _FFList
        :return: Comparison Value
        :rtype: int
        """
        compare = self._mapItemSum[o1.item] - self._mapItemSum[o2.item]
        if compare == 0:
            if o1.item < o2.item:
                return -1
            elif o1.item > o2.item:
                return 1
            else:
                return 0
        else:
            return compare

    def _convert(self, value):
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
                value = float(value)
                value = (self._dbLen * value)
            else:
                value = int(value)
        return value

    def _creatingItemsets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._transactions, self._fuzzyValues, self._Database, self._ts = [], [], [], []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'F3PMiner', 'fuzzy')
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
                    line = line.decode("utf-8").strip()
                    parts = line.split(":")
                    times = [x for x in parts[0].strip().split(self._sep) if x]
                    items = [x for x in parts[1].strip().split(self._sep) if x]
                    quantities = [float(x) for x in parts[2].strip().split(self._sep) if x]
                    self._ts.append(times)
                    self._transactions.append(["(" + t + "," + i + ")" for t, i in zip(times, items)])
                    self._fuzzyValues.append(quantities)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            if not line.strip():
                                continue
                            line = line.strip()
                            parts = line.split(":")
                            parts[0] = parts[0].strip()
                            parts[1] = parts[1].strip()
                            parts[2] = parts[2].strip()
                            times = parts[0].split(self._sep)
                            items = parts[1].split(self._sep)
                            quantities = parts[2].split(self._sep)
                            #print(times, items, quantities)
                            _time = [x for x in times if x]
                            items = [x for x in items if x]
                            quantities = [float(x) for x in quantities if x]
                            tempList = []
                            for k in range(len(_time)):
                                ite = "(" + _time[k] + "," + items[k] + ")"
                                tempList.append(ite)
                            self._ts.append([x for x in times])
                            self._transactions.append([x for x in tempList])
                            self._fuzzyValues.append([x for x in quantities])
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of fuzzy partial periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of fuzzy partial periodic patterns from the input database.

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
        self._dbLen = 0
        self._itemsCnt = 0
        self._joinsCnt = 0
        self._mapItemSum = {}
        self._mapItemRegions = {}
        self._itemSetBuffer = []
        self._finalPatterns = {}
        self._creatingItemsets()
        for line in range(len(self._transactions)):
            # an event that occurs twice in a line keeps its larger degree
            degrees = {}
            for item, degree in zip(self._transactions[line], self._fuzzyValues[line]):
                degrees[item] = max(degrees.get(item, degree), degree)
            self._transactions[line] = list(degrees)
            self._fuzzyValues[line] = list(degrees.values())
        for line in range(len(self._transactions)):
            items = self._transactions[line]
            quantities = self._fuzzyValues[line]
            self._dbLen += 1
            for i in range(0, len(items)):
                item = items[i]
                if item in self._mapItemSum:
                    self._mapItemSum[item] += quantities[i]
                else:
                    self._mapItemSum[item] = quantities[i]

        if self._k >= 1:
            #default k = 1 (max cardinality)
            labelsByBaseItem = {}
            for label in self._mapItemSum:
                baseItem = label.rsplit('.', 1)[0] if '.' in label else label
                labelsByBaseItem.setdefault(baseItem, []).append(label)
            for baseItem, labels in labelsByBaseItem.items():
                if len(labels) <= self._k:
                    continue
                ranked = sorted(labels, key=lambda lbl: self._mapItemSum[lbl], reverse=True)
                for lbl in ranked[self._k:]:
                    del self._mapItemSum[lbl]

        listOfffilist = []
        mapItemsToFFLIST = {}
        minSup = self._convert(self._minSup)
        for item1 in self._mapItemSum.keys():
            item = item1
            # print(type(self._mapItemSum[item]))
            if self._mapItemSum[item] >= minSup:
                fuList = _FFList(item)
                mapItemsToFFLIST[item] = fuList
                listOfffilist.append(fuList)
        listOfffilist.sort(key=_ab._functools.cmp_to_key(self._compareItems))
        tid = 0
        for line in range(len(self._transactions)):
            items = self._transactions[line]
            quantities = self._fuzzyValues[line]
            revisedTransaction = []
            for i in range(0, len(items)):
                pair = _Pair()
                pair.item = items[i]
                pair.quantity = quantities[i]
                item = pair.item
                if self._mapItemSum.get(item, 0) >= minSup:
                    if pair.quantity > 0:
                        revisedTransaction.append(pair)
            revisedTransaction.sort(key=_ab._functools.cmp_to_key(self._compareItems))
            for i in range(len(revisedTransaction) - 1, -1, -1):
                pair = revisedTransaction[i]
                if mapItemsToFFLIST.get(pair.item) is not None:
                    FFListOfItem = mapItemsToFFLIST[pair.item]
                    element = _Element(tid, pair.quantity)
                    FFListOfItem.addElement(element)
            tid += 1
        self._F3PMining(self._itemSetBuffer, 0, listOfffilist, minSup)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

    @staticmethod
    def _baseItem(label):
        """Return the timed item of an event label, the part before its last ``.``."""
        return label.rsplit('.', 1)[0] if '.' in label else label

    def _F3PMining(self, prefix, prefixLen, FSFIM, minSup):
        """
        Generates ffi from prefix

        :param prefix: the prefix patterns of ffi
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
            self._recordCandidate(tuple(prefix[:prefixLen]) + (X.item,))
            exULs = []
            if X.sumIUtil >= minSup:
                self._WriteOut(prefix, prefixLen, X.item, X.sumIUtil)
                for j in range(i + 1, len(FSFIM)):
                    Y = FSFIM[j]
                    if self._baseItem(Y.item) == self._baseItem(X.item):
                        # a pattern holds at most one region of a timed item
                        continue
                    exULs.append(self._construct(X, Y))
                    self._joinsCnt += 1
                self._itemSetBuffer[prefixLen:] = [X.item]
                self._F3PMining(self._itemSetBuffer, prefixLen + 1, exULs, minSup)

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
        return self._endTime - self._startTime

    def _construct(self, px, py):
        """
        A function to construct a new Fuzzy itemSet from 2 fuzzy itemSets

        :param px:the itemSet px
        :type px:ffi-List
        :param py:itemSet py
        :type py:ffi-List
        :return :the itemSet of pxy(px and py)
        :rtype :ffi-List
        """
        pxyUL = _FFList(py.item)
        for ex in px.elements:
            ey = self._findElementWithTID(py, ex.tid)
            if ey is None:
                continue
            eXY = _Element(ex.tid, min([ex.iUtils, ey.iUtils], key=lambda x: float(x)))
            pxyUL.addElement(eXY)
        return pxyUL

    def _findElementWithTID(self, uList, tid):
        """
        To find element with same tid as given

        :param uList: fuzzyList
        :type uList: ffi-List
        :param tid: transaction id
        :type tid: int
        :return: element  tid as given
        :rtype: element if exit or None
        """
        List = uList.elements
        first = 0
        last = len(List) - 1
        while first <= last:
            mid = (first + last) >> 1
            if List[mid].tid < tid:
                first = mid + 1
            elif List[mid].tid > tid:
                last = mid - 1
            else:
                return List[mid]
        return None

    def _WriteOut(self, prefix, prefixLen, item, sumIUtil):
        """
        To Store the patten

        :param prefix: prefix of itemSet
        :type prefix: list
        :param prefixLen: length of prefix
        :type prefixLen: int
        :param item: the last item
        :type item: int
        :param sumIUtil: sum of utility of itemSet
        :type sumIUtil: float

        """
        self._itemsCnt += 1
        res = ""
        for i in range(0, prefixLen):
            res += str(prefix[i]) + "\t"
        res += str(item)
        res1 = str(sumIUtil)
        self._finalPatterns[res] = res1

    def getPatternsAsDataFrame(self):
        """Return the fuzzy partial periodic patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the events of the pattern joined by a space) and ``Support``:

            * ``Support`` (str) -- fuzzy support of the pattern, as a string
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataFrame

    def getPatterns(self):
        """Return the fuzzy partial periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the events ``(time,item.region)`` of the pattern joined by a tab) to the fuzzy support of the pattern (str).
        """
        return self._finalPatterns

    def save(self, outFile, fileFormat="csv"):
        """Write the fuzzy partial periodic patterns to a file.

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

    def printResults(self):
        """Print the number of fuzzy partial periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Fuzzy Partial Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = F3PMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = F3PMiner(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        _ap.save(_ab._sys.argv[2])
        _ap.printResults()
    else:
        print("Usage: python -m PAMI.fuzzyPartialPeriodicPatterns.basic.F3PMiner inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)

