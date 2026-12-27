"""STEclat: geo-referenced partial periodic pattern mining in geo-referenced temporal databases.

The algorithm is implemented by the class :class:`STEclat`.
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


from PAMI.georeferencedPartialPeriodicPattern.basic import abstract as _ab
from deprecated import deprecated


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


class STEclat(CandidatePatternsMixin, _ab._partialPeriodicSpatialPatterns):
    r"""Geo-referenced partial periodic pattern mining with the STEclat algorithm.

    STEclat (spatiotemporal ECLAT) [1]_ discovers geo-referenced partial periodic patterns in a geo-referenced
    temporal database: sets of neighbouring items whose periodic support, the number of consecutive occurrences
    that are at most maxPer apart, reaches minPS. In contrast to periodic-frequent patterns, which require every
    inter-arrival time to be at most maxPer, a partial periodic pattern may occur irregularly at some times. The
    search is the depth-first search of ECLAT over the lists of timestamps of the items.

    Parameters
    ----------
    iFile : str or os.PathLike or pandas.DataFrame
        Input geo-referenced temporal database: the name or URL of a file, or a data frame. In a file every line is
        a transaction whose first value is an integer timestamp, followed by the items, all separated by ``sep``;
        the format (csv, tsv, txt, parquet, feather, json, jsonl or xlsx) is detected from the extension. A data
        frame has the columns ``TS`` (integer timestamps; a list such as ``[1]`` is read as its first element) and
        ``Transactions`` (lists of items). Blank lines are skipped. The transactions need not be sorted by
        timestamp, and several may share a timestamp.
    nFile : str, os.PathLike or pandas.DataFrame
        Neighbourhood file: the name or URL of a file in which every line holds an item followed by its neighbours,
        separated by ``sep``, or a data frame with a column ``Neighbours`` whose rows are lists that start with the
        item and continue with its neighbours.
    minPS : int, float or str
        Minimum periodic support (minPS). An int is a number of periodic occurrences, and a float in (0, 1] is a
        proportion of the number of transactions. A str is read as a float if it contains a decimal point and as an
        int otherwise.
    maxPer : int, float or str
        Maximum inter-arrival time (maxPer), in units of the timestamps. A float in (0, 1] is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of a text file, and of the items of a pattern in the output.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("STEclat", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``item<sep>neighbour<sep>...``.
       - ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``maxIAT`` (use ``maxPer``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    GPFPMiner : Geo-referenced periodic-frequent patterns.
    FSPGrowth : Geo-referenced frequent patterns.

    Notes
    -----
    Let :math:`I` be a set of items (spatial objects), let a geo-referenced temporal database be a list of
    transactions :math:`(ts, Y)` with a timestamp :math:`ts` and an itemset :math:`Y \subseteq I`, and let :math:`N(i)`
    be the neighbours of item :math:`i`. Let :math:`ts_1 \leq ts_2 \leq \dots \leq ts_k` be the timestamps of the
    :math:`k \geq 1` transactions that contain a pattern :math:`X`, one for each transaction, so that a timestamp
    shared by two transactions appears twice. An inter-arrival time :math:`ts_{j+1} - ts_j` is periodic if it is
    at most maxPer (an inter-arrival time of 0, between two transactions that share a timestamp, is periodic), and
    the periodic support of :math:`X` is the number of periodic inter-arrival times,

    .. math::

       ps(X) = |\{j : 1 \leq j < k,\ ts_{j+1} - ts_j \leq maxPer\}|.

    :math:`X` is a geo-referenced partial periodic pattern if :math:`ps(X) \geq minPS` and its items are pairwise
    neighbours, that is, :math:`j \in N(i)` for every two distinct items :math:`i, j \in X`. A pattern occurs in
    at least one transaction, so that with minPS = 0 the patterns are the itemsets of pairwise neighbours that
    occur in the database. Since the transactions of a superset are a subset of those of :math:`X`, the periodic
    support is anti-monotone.

    Two items are neighbours only if each lists the other in the neighbourhood file (mutual rule), as the
    definition requires.

    The complete program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    STEclat is the depth-first search of ECLAT over the transaction lists of the items, in which a pattern is
    extended only by items that are neighbours of its items. The algorithm has the following steps.

    1. *Neighbourhoods.* The neighbourhood file is read, and the neighbours of every item are restricted to the
       items that list it in turn.
    2. *Periodic supports of the items.* The transactions are numbered in the order of their timestamps (stably,
       so that the transactions that share a timestamp keep the input order), and one scan collects the list of
       the transactions that contain every item; the periodic support of an item is computed from the timestamps
       of its transactions, in the same way as that of a longer pattern, and every item is a candidate. The items
       with :math:`ps \geq minPS` are sorted in descending order of periodic support.
    3. *Equivalence classes.* For every item :math:`x`, the candidates :math:`\{x, y\}` are formed with the later
       items :math:`y` that are neighbours of :math:`x`; the transaction list of a candidate is the intersection of
       the two lists of transactions, and the candidates that occur in a transaction and have
       :math:`ps \geq minPS` form the class of :math:`x`.
    4. *Recursion.* Within a class, two members are joined only if the item of the second is a neighbour of the
       item of the first, so that every pattern is a set of pairwise neighbours, and the joins that occur in a
       transaction and reach minPS form the next class. Since the transactions of a superset are a subset of those of :math:`X`, and removing
       a transaction merges two inter-arrival times into one that is periodic only if both were, the periodic
       support is anti-monotone, which implies that a rejected candidate has no superset that reaches minPS.
       After its class has been searched, every member is saved if it reaches minPS.
    5. *Termination.* The search ends when every item has been processed; the patterns are returned as tuples
       of items with their periodic supports.

    *Running example* (the files of the Examples, minPS = 2, maxPer = 2). The periodic supports are
    ``Point(0 0)`` 5, ``Point(0 1)`` 4, ``Point(1 0)`` 4, ``Point(2 0)`` 3 and ``Point(5 5)`` 2, so that every
    item is kept. ``Point(0 0)`` with ``Point(0 1)`` occurs at the timestamps 1, 2, 3 and 7 (periodic support 2),
    and ``Point(0 0)`` with ``Point(1 0)`` at 1, 2, 4 and 7 (periodic support 2); their join, the three mutual
    neighbours, occurs at 1, 2 and 7 and has the periodic support 1, so that it is rejected. ``Point(0 1)`` with
    ``Point(1 0)`` has the periodic support 2, whereas ``Point(1 0)`` with ``Point(2 0)``, at the timestamps 1
    and 4, has 0. Eight patterns are found, and :meth:`getNumberOfCandidates` returns 10 (five items and five
    joins).

    References
    ----------
    .. [1] R. U. Kiran, C. Saideep, K. Zettsu, M. Toyoda, M. Kitsuregawa and P. K. Reddy, "Discovering partial
       periodic spatial patterns in spatiotemporal databases," in *Proc. IEEE International Conference on Big
       Data (Big Data)*, 2019, pp. 233-238. https://doi.org/10.1109/BigData47090.2019.9005693

    Examples
    --------
    The running example has seven transactions with the timestamps 1 to 7 over five locations. Two locations are
    neighbours when their Euclidean distance is at most 1.5, so that ``Point(0 0)``, ``Point(0 1)`` and
    ``Point(1 0)`` are pairwise neighbours, ``Point(2 0)`` is a neighbour of ``Point(1 0)`` only, and ``Point(5 5)``
    has no neighbour. Each line of the database starts with its timestamp, and each line of the neighbourhood file
    with an item followed by its neighbours:

    >>> A, B, C, F, D = "Point(0 0)", "Point(0 1)", "Point(1 0)", "Point(2 0)", "Point(5 5)"
    >>> transactions = [[A, B, C, F], [A, B, C], [A, B, F], [A, C, F, D], [B, C, D], [A, F, D], [A, B, C]]
    >>> with open("geoTemporalDB.txt", "w") as f:
    ...     for ts, items in enumerate(transactions, start=1):
    ...         _ = f.write("\t".join([str(ts)] + items) + "\n")
    >>> neighbours = {A: [B, C], B: [A, C], C: [A, B, F], F: [C], D: []}
    >>> with open("geoNeighbours.txt", "w") as f:
    ...     for item, near in neighbours.items():
    ...         _ = f.write("\t".join([item] + near) + "\n")
    >>> from PAMI.georeferencedPartialPeriodicPattern.basic.STEclat import STEclat
    >>> miner = STEclat("geoTemporalDB.txt", "geoNeighbours.txt", minPS=2, maxPer=2)
    >>> miner.mine()
    Geo-referenced partial periodic patterns were generated successfully using STEclat algorithm
    >>> patterns = {tuple(sorted(p)): ps for p, ps in miner.getPatterns().items()}
    >>> for pattern, periodicSupport in sorted(patterns.items()):
    ...     print(pattern, periodicSupport)
    ('Point(0 0)',) 5
    ('Point(0 0)', 'Point(0 1)') 2
    ('Point(0 0)', 'Point(1 0)') 2
    ('Point(0 1)',) 4
    ('Point(0 1)', 'Point(1 0)') 2
    ('Point(1 0)',) 4
    ('Point(2 0)',) 3
    ('Point(5 5)',) 2

    ``Point(0 0)`` occurs at the timestamps 1, 2, 3, 4, 6 and 7, whose five inter-arrival times are all at most 2.
    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns`` and
    ``periodicSupport``:

    >>> miner.save("geoPartialPeriodicPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (8, 2)

    From a terminal, the program reads ``inputFile`` and ``neighbourFile``, mines them with ``minPS`` and ``maxPer``
    and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.georeferencedPartialPeriodicPattern.basic.STEclat inputFile outputFile neighbourFile minPS maxPer [sep]
    """

    _maxIAT = " "
    _minPS = " "
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _nFile = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _sep = "\t"
    _lno = 0

    @_renamedParameters('maxIAT')
    def __init__(self, iFile, nFile, minPS, maxPer, sep="\t"):
        self._finalPatterns = {}
        self._Database = []
        super().__init__(iFile, nFile, minPS, maxPer,  sep)
        self._NeighboursMap = {}
        # the user's thresholds, converted again at every call of mine()
        self._minPSInput = minPS
        self._maxIATInput = maxPer

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            data, ts = [], []
            if self._iFile.empty:
                print("its empty..")
            # the timestamp may be named as the other temporal miners read it: TS, Timestamp, ...
            _dbIO.checkColumns(self._iFile, 'STEclat', 'temporal', columns=(_dbIO.TIMESTAMP, 'Transactions'))
            ts = self._iFile[_dbIO.findColumn(self._iFile, _dbIO.TIMESTAMP)].tolist()
            data = self._iFile['Transactions'].tolist()
            for i in range(len(data)):
                stamp = ts[i]
                if isinstance(stamp, (list, tuple)) or (hasattr(stamp, '__len__') and hasattr(stamp, 'dtype')):
                    stamp = stamp[0]
                tr = [stamp]
                tr = tr + list(data[i])
                self._Database.append(tr)

        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line = line.decode("utf-8")
                    temp = [i.strip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        self._Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            temp = [i.strip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                self._Database.append(temp)
                except IOError:
                    raise

    # function to get frequent one pattern
    def _frequentOneItem(self):
        """
        Generating one frequent patterns
        """
        self._tidList = {}
        self._maxIAT = self._convert(self._maxIATInput)
        # the transactions are numbered in the order of their timestamps (stably, so that transactions that share a
        # timestamp keep the input order); a list of transaction numbers identifies the transactions that contain a
        # pattern even when timestamps repeat, and the timestamps are kept for the inter-arrival times
        order = sorted(range(len(self._Database)), key=lambda line: int(self._Database[line][0]))
        self._timestamps = [int(self._Database[line][0]) for line in order]
        for tid, line in enumerate(order):
            for si in dict.fromkeys(self._Database[line][1:]):
                self._tidList.setdefault(si, []).append(tid)
        self._minPS = self._convert(self._minPSInput)
        # the items are measured in the same way as the longer patterns
        self._mapSupport = {k: self._getPeriodicSupport(v) for k, v in self._tidList.items()}
        self._mapSupport = {k: v for k, v in self._mapSupport.items() if v >= self._minPS}
        plist = [key for key, value in sorted(self._mapSupport.items(), key=lambda x: x[1], reverse=True)]
        self._recordCandidates((item,) for item in self._tidList)
        return plist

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
            value = (len(self._Database) * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (len(self._Database) * value)
            else:
                value = int(value)
        return value

    def _getPeriodicSupport(self, timeStamps):
        """
        calculates the periodic support of a pattern from the transactions that contain it

        :param timeStamps: the numbers of the transactions that contain a pattern, in increasing order
        :type timeStamps: list
        """
        ts = self._timestamps
        per = 0
        for i in range(len(timeStamps) - 1):
            if ts[timeStamps[i + 1]] - ts[timeStamps[i]] <= self._maxIAT:
                per += 1
        return per

    def _save(self, prefix, suffix, tidSetX):
        """
        Saves the patterns that satisfy the periodic frequent property.

        :param prefix: the prefix of a pattern
        :type prefix: list or None
        :param suffix: the suffix of a patterns
        :type suffix: list
        :param tidSetX: the timestamp of a patterns
        :type tidSetX: list

        """
        if prefix is None:
            prefix = suffix
        else:
            prefix = prefix + suffix
        val = self._getPeriodicSupport(tidSetX)
        if val >= self._minPS:
            self._finalPatterns[tuple(prefix)] = val

    def _Generation(self, prefix, itemSets, tidSets):
        """
        Generates the patterns that satisfy the periodic frequent property.

        :param prefix: the prefix of a pattern
        :type prefix: list or None
        :param itemSets: the item sets of a patterns
        :type itemSets: list
        :param tidSets: the timestamp of a patterns
        :type tidSets: list
        """
        if len(itemSets) == 1:
            i = itemSets[0]
            tidi = tidSets[0]
            self._save(prefix, [i], tidi)
            return
        for i in range(len(itemSets)):
            itemI = itemSets[i]
            if itemI is None:
                continue
            tidSetX = tidSets[i]
            classItemSets = []
            classTidSets = []
            itemSetX = [itemI]
            neighboursItemsI = self._getNeighbourItems(itemI)
            for j in range(i + 1, len(itemSets)):
                itemJ = itemSets[j]
                # the members of a class are neighbours of the prefix; itemI and itemJ must be neighbours as well
                if itemJ not in neighboursItemsI:
                    continue
                tidSetJ = tidSets[j]
                self._recordCandidate(tuple(prefix) + (itemI, itemJ))
                y = sorted(set(tidSetX).intersection(tidSetJ))
                val = self._getPeriodicSupport(y)
                # a join that occurs in no transaction is not a pattern, even when minPS is 0
                if y and val >= self._minPS:
                    classItemSets.append(itemJ)
                    classTidSets.append(y)
            newprefix = list(set(itemSetX)) + prefix
            self._Generation(newprefix, classItemSets, classTidSets)
            self._save(prefix, list(set(itemSetX)), tidSetX)

    def _getNeighbourItems(self, keySet):
        """
        A function to get Neighbours of an item

        :param keySet: an item (a str, or a value of another type such as an int in a data frame) or an itemset
        :type keySet: object or tuple
        :return: set of common neighbours
        :rtype: set
        """
        itemNeighbours = self._NeighboursMap.keys()
        if not isinstance(keySet, tuple):
            if self._NeighboursMap.get(keySet) is None:
                return []
            itemNeighbours = list(set(itemNeighbours).intersection(set(self._NeighboursMap.get(keySet))))
        if isinstance(keySet, tuple):
            keySet = list(keySet)
            for j in range(0, len(keySet)):
                i = keySet[j]
                itemNeighbours = list(set(itemNeighbours).intersection(set(self._NeighboursMap.get(i))))
        return itemNeighbours

    def mapNeighbours(self):
        """
        A function to map items to their Neighbours. Two items are neighbours only if each lists the other, as the
        model requires that the items of a pattern are neighbours of each other.
        """
        self._readNeighbours()
        listed = {item: set(neighbours) for item, neighbours in self._NeighboursMap.items()}
        self._NeighboursMap = {item: [y for y in neighbours if item in listed.get(y, ())]
                               for item, neighbours in self._NeighboursMap.items()}

    def _readNeighbours(self):
        """
        Read the neighbourhood file into self._NeighboursMap (item -> list of the neighbours that it lists).
        """
        self._NeighboursMap = {}
        if isinstance(self._nFile, _ab._pd.DataFrame):
            data = []
            if self._nFile.empty:
                print("its empty..")
            _dbIO.checkColumns(self._nFile, 'STEclat', 'neighbourhood', columns=('Neighbours',), argument='nFile',
                               note=', each cell a list of an item followed by its neighbours')
            data = self._nFile['Neighbours'].tolist()
            for i in data:
                i = list(i)
                if i:
                    self._NeighboursMap[i[0]] = i[1:]
        if isinstance(self._nFile, str):
            if _ab._validators.url(self._nFile):
                data = _dbIO.openUrl(self._nFile, self._sep)
                for line in data:
                    line = line.decode("utf-8")
                    temp = [i.strip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        self._NeighboursMap[temp[0]] = temp[1:]
            else:
                try:
                    with _dbIO.openDatabase(self._nFile, self._sep) as f:
                        for line in f:
                            temp = [i.strip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                self._NeighboursMap[temp[0]] = temp[1:]
                except IOError:
                    raise

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of geo-referenced partial periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """

        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of geo-referenced partial periodic patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.


        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """

        # global items_sets, endTime, startTime
        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        self._creatingItemSets()
        self.mapNeighbours()
        self._finalPatterns = {}
        plist = self._frequentOneItem()
        for i in range(len(plist)):
            itemX = plist[i]
            tidSetX = self._tidList[itemX]
            itemSetX = [itemX]
            itemSets = []
            tidSets = []
            neighboursItems = self._getNeighbourItems(plist[i])
            for j in range(i + 1, len(plist)):
                if not plist[j] in neighboursItems:
                    continue
                itemJ = plist[j]
                tidSetJ = self._tidList[itemJ]
                self._recordCandidate((itemX, itemJ))
                y1 = sorted(set(tidSetX).intersection(tidSetJ))
                val = self._getPeriodicSupport(y1)
                # a join that occurs in no transaction is not a pattern, even when minPS is 0
                if y1 and val >= self._minPS:
                    itemSets.append(itemJ)
                    tidSets.append(y1)
            self._Generation(itemSetX, itemSets, tidSets)
            self._save(None, itemSetX, tidSetX)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Geo-referenced partial periodic patterns were generated successfully using STEclat algorithm")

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

    def getPatternsAsDataFrame(self):
        """Return the geo-referenced partial periodic patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``periodicSupport``:

            * ``periodicSupport`` (int) -- periodic support of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            pat = " ".join(str(i) for i in a)
            data.append([pat, b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'periodicSupport'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the geo-referenced partial periodic patterns to a file.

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
        with open(self._oFile, 'w+') as writer:
            for x, y in self._finalPatterns.items():
                pat = ""
                for i in x:
                    pat += str(i) + '\t'
                patternsAndSupport = pat.strip() + ": " + str(y)
                writer.write("%s \n" % patternsAndSupport)

    def getPatterns(self):
        """Return the geo-referenced partial periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to the periodicsupport of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of geo-referenced partial periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Spatial Partial Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 6 or len(_ab._sys.argv) == 7:
        if len(_ab._sys.argv) == 7:
            _ap = STEclat(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5], _ab._sys.argv[6])
        if len(_ab._sys.argv) == 6:
            _ap = STEclat(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        _ap.mine()
        print("Total number of Spatial Partial Periodic Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  _ap.getRuntime())
    else:
        print("Usage: STEclat.py <inputFile> <outputFile> <neighbourFile> <minPS> <maxPer> [<separator>]")
        _ab._sys.exit(1)



