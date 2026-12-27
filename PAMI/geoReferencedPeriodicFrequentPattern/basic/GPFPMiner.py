"""GPFPMiner: geo-referenced periodic-frequent pattern mining in geo-referenced temporal databases.

The algorithm is implemented by the class :class:`GPFPMiner`.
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

from  PAMI.geoReferencedPeriodicFrequentPattern.basic import abstract as _ab
from deprecated import deprecated


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class GPFPMiner(CandidatePatternsMixin, _ab._geoReferencedPeriodicFrequentPatterns):
    r"""Geo-referenced periodic-frequent pattern mining with the GPFPMiner algorithm.

    GPFPMiner discovers the complete set of geo-referenced periodic-frequent patterns in a geo-referenced temporal
    database [1]_: the sets of pairwise neighbouring items that occur in at least minSup transactions and whose
    periodicity, the largest time between two consecutive occurrences, is at most maxPer. It extends ECLAT: the
    items are stored with the lists of the transactions that contain them, and two members of an equivalence class are joined only if
    they are neighbours. Unlike the geo-referenced frequent-pattern miners, it also requires that a pattern
    occurs regularly in time.

    Parameters
    ----------
    iFile : str or os.PathLike or pandas.DataFrame
        Input geo-referenced temporal database: the name or URL of a file, or a data frame. In a file every line is
        a transaction whose first value is an integer timestamp, followed by the items, all separated by ``sep``;
        the format (csv, tsv, txt, parquet, feather, json, jsonl or xlsx) is detected from the extension. A data
        frame has the columns ``TS`` (integer timestamps; a list such as ``[1]`` is read as its first element) and
        ``Transactions`` (lists of items). The lines need not be sorted by timestamp, and several lines may share
        a timestamp, since the transactions, not their timestamps, are intersected in the joins.
    nFile : str, os.PathLike or pandas.DataFrame
        Neighbourhood file: the name or URL of a file in which every line holds an item followed by its neighbours,
        separated by ``sep``, or a data frame with a column ``Neighbours`` whose rows are lists that start with the
        item and continue with its neighbours.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1] is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    maxPer : int, float or str
        Maximum periodicity (maxPer), in units of the timestamps. A float in (0, 1] is a proportion of the number of
        transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GPFPMiner", ...)``, which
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
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    STEclat : Geo-referenced partial periodic patterns.
    FSPGrowth : Geo-referenced frequent patterns.

    Notes
    -----
    Let :math:`I` be a set of items (spatial objects), let a geo-referenced temporal database :math:`TDB` be a list of
    transactions :math:`(ts, Y)` with a timestamp :math:`ts` and an itemset :math:`Y \subseteq I`, and let
    :math:`N(i)` be the neighbours of item :math:`i`. Let :math:`TS^X = \langle ts_1 \leq ts_2 \leq \dots \leq
    ts_k \rangle` be the timestamps of the transactions that contain a pattern :math:`X`, one for each transaction,
    so that a timestamp shared by two such transactions appears twice. The support of :math:`X` is
    :math:`sup(X) = k`, the number of transactions that contain it, and its periodicity is

    .. math::

       per(X) = \max(ts_1 - 0, ts_2 - ts_1, \dots, ts_k - ts_{k-1}, ts_{max} - ts_k),

    where :math:`ts_{max}` is the last (largest) timestamp of the database. :math:`X` is a geo-referenced
    periodic-frequent pattern if :math:`sup(X) \geq minSup`, :math:`per(X) \leq maxPer` and its items are pairwise
    neighbours.

    Two items are neighbours only if each lists the other in the neighbourhood file (the mutual rule), as the
    definition requires. Both measures are anti-monotone: for :math:`X \subseteq Y`, the transactions that
    contain :math:`Y` are a subset of those that contain :math:`X`, so that :math:`sup(Y) \leq sup(X)` and :math:`per(Y) \geq per(X)`.

    The complete program was written by P.RaviKumar under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    GPFPMiner searches the itemset lattice depth-first over equivalence classes, as ECLAT does, with the list of
    transactions of every pattern, and restricts every join to neighbouring items. The algorithm has the following
    steps.

    1. *Neighbourhood.* The neighbourhood file is read into a dictionary from every item to its neighbours, and a
       neighbour is kept only if it lists the item as well (the mutual rule).
    2. *Transactions of the items.* The transactions are numbered in the order of their timestamps (stably, so
       that the transactions that share a timestamp keep the input order), and one scan records the list of the
       transactions that contain every item and the last timestamp :math:`ts_{max}` of the database; the support
       and the periodicity of every item are computed from the timestamps of its transactions. The items whose
       support is below minSup or whose periodicity exceeds maxPer are removed, since no superset of such an item
       satisfies the threshold, and the remaining items are sorted in descending order of support (ties in
       descending order of name).
    3. *First-level classes.* For every item :math:`x`, every later item :math:`y` that is a neighbour of
       :math:`x` is joined with it: the transactions of :math:`\{x, y\}` are the intersection of the two lists, and
       :math:`y` enters the class of :math:`x` only if the intersection holds at least minSup transactions and the
       periodicity of :math:`\{x, y\}` is at most maxPer.
    4. *Depth-first growth.* Within the class of a prefix :math:`P`, a member :math:`a` is joined with a later
       member :math:`b` only if :math:`b` is a neighbour of :math:`a`; the join is kept only if the intersection of
       their transaction lists reaches minSup and its periodicity is at most maxPer, and the class of
       :math:`P \cup \{a\}` is searched recursively. Since support and periodicity are anti-monotone, a join that
       fails either threshold is never extended.
    5. *Periodicity test.* When the class of a pattern has been searched, the pattern itself is stored if its
       support reaches minSup and its periodicity, computed from the timestamps of its transactions with the gaps
       to 0 and to :math:`ts_{max}`, is at most maxPer. The computation stops at the first gap that exceeds maxPer.
    6. *Termination.* The search ends when every class has been searched, and :meth:`getPatterns` maps every
       pattern to its support and periodicity.

    *Invariant.* Every member of the class of a prefix :math:`P` is a neighbour of every item of :math:`P`, since
    it was a neighbour of the item added last and a member of every earlier class; the items of every reported
    pattern are therefore pairwise neighbours.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 3, :math:`ts_{max} = 7`). Point(5 5) has
    support 3 but first occurs at timestamp 4, so it is removed; the order of the other items is Point(0 0) (6),
    Point(1 0) (5), Point(0 1) (5) and Point(2 0) (4). Point(1 0) joins the class of Point(0 0) with the timestamps
    {1, 2, 4, 7} and the periodicity 3, whereas {Point(0 0), Point(0 1)}, with the timestamps {1, 2, 3, 7}, has the
    periodicity 4 and is pruned by maxPer, so that the class holds one member and {Point(0 0), Point(1 0)} is
    stored without a further join. In the class of Point(1 0), the join with Point(2 0) has the timestamps {1, 4} and
    is pruned by minSup, whereas {Point(1 0), Point(0 1)}, with {1, 2, 5, 7}, has periodicity 3 and is stored.
    Point(2 0) is not a neighbour of Point(0 1). :meth:`getNumberOfCandidates` returns 9 (the five items and four
    joins), and six patterns are found.

    References
    ----------
    .. [1] P. Ravikumar, R. U. Kiran, P. Likhitha, T. Chandrasekhar, Y. Watanobe and K. Zettsu, "Discovering
       geo-referenced periodic-frequent patterns in geo-referenced time series databases," in *Proc. IEEE 9th
       International Conference on Data Science and Advanced Analytics (DSAA)*, 2022, pp. 1-10.
       https://doi.org/10.1109/DSAA54385.2022.10032391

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
    >>> from PAMI.geoReferencedPeriodicFrequentPattern.basic.GPFPMiner import GPFPMiner
    >>> miner = GPFPMiner("geoTemporalDB.txt", "geoNeighbours.txt", minSup=3, maxPer=3)
    >>> miner.mine()
    Spatial Periodic Frequent patterns were generated successfully using GPFPMiner algorithm
    >>> patterns = {tuple(sorted(p)): v for p, v in miner.getPatterns().items()}
    >>> for pattern, (support, periodicity) in sorted(patterns.items()):
    ...     print(pattern, support, periodicity)
    ('Point(0 0)',) 6 2
    ('Point(0 0)', 'Point(1 0)') 4 3
    ('Point(0 1)',) 5 2
    ('Point(0 1)', 'Point(1 0)') 4 3
    ('Point(1 0)',) 5 2
    ('Point(2 0)',) 4 2

    ``{Point(0 0), Point(0 1)}`` occurs at the timestamps 1, 2, 3 and 7, so that its periodicity 4 exceeds maxPer,
    and ``Point(5 5)`` first occurs at timestamp 4. The patterns can also be written to a file, or returned as a data
    frame with the columns ``Patterns``, ``Support`` and ``Period``:

    >>> miner.save("geoPeriodicFrequentPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (6, 3)

    From a terminal, the program reads ``inputFile`` and ``neighbourFile``, mines them with ``minSup`` and ``maxPer``
    and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.geoReferencedPeriodicFrequentPattern.basic.GPFPMiner inputFile outputFile neighbourFile minSup maxPer [sep]
    """

    _minSup = " "
    _maxPer = " "
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _nFile = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _sep = "\t"
    _lno = 0

    def __init__(self, iFile, nFile, minSup, maxPer, sep="\t"):
        self._finalPatterns = {}
        self._Database = []
        super().__init__(iFile, nFile, minSup, maxPer, sep)
        self._NeighboursMap = {}
        # the user's thresholds, converted again at every call of mine()
        self._minSupInput = minSup
        self._maxPerInput = maxPer
        self._maxTS = 0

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
            _dbIO.checkColumns(self._iFile, 'GPFPMiner', 'temporal', columns=(_dbIO.TIMESTAMP, 'Transactions'))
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
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        self._Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line = line.rstrip()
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

        # the transactions are numbered in the order of their timestamps (stably, so that the transactions that share a
        # timestamp keep the input order); the lists of the patterns hold these numbers, which identify the
        # transactions even when timestamps repeat, and the timestamps are kept for the periods
        lines = [i for i in self._Database if i]
        self._lno = len(lines)
        lines.sort(key=lambda i: int(i[0]))
        self._timestamps = [int(i[0]) for i in lines]
        self._maxTS = max(self._timestamps, default=0)
        candidate = {}
        for tid, i in enumerate(lines):
            for j in dict.fromkeys(i[1:]):
                candidate.setdefault(j, []).append(tid)
        self._minSup = self._convert(self._minSupInput)
        self._maxPer = self._convert(self._maxPerInput)
        self._recordCandidates((item,) for item in candidate)
        # the support and the periodicity of every item, from the timestamps of its transactions with the gaps to 0
        # and to the last timestamp; since both measures are anti-monotone, an item that fails either threshold is
        # removed
        measures = {k: self._getSupportAndPeriod(v) for k, v in candidate.items()}
        self._tidList = {k: v for k, v in candidate.items()
                         if measures[k][0] >= self._minSup and measures[k][1] <= self._maxPer}
        plist = [key for key, value in sorted(((k, measures[k][0]) for k in self._tidList),
                                              key=lambda x: (x[1], x[0]), reverse=True)]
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

    def _getSupportAndPeriod(self, timeStamps):
        """
        calculates the support and periodicity from the transactions that contain a pattern

        :param timeStamps: the numbers of the transactions that contain a pattern, in increasing order
        :type timeStamps: list
        """
        cur = 0
        per = 0
        sup = 0
        for tid in timeStamps:
            ts = self._timestamps[tid]
            per = max(per, ts - cur)
            if per > self._maxPer:
                return [0, 0]
            cur = ts
            sup += 1
        per = max(per, self._maxTS - cur)
        return [sup, per]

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
        val = self._getSupportAndPeriod(tidSetX)
        if val[0] >= self._minSup and val[1] <= self._maxPer:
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
            tidI = tidSets[0]
            self._save(prefix, [i], tidI)
            return
        for i in range(len(itemSets)):
            itemX = itemSets[i]
            if itemX is None:
                continue
            tidSetX = tidSets[i]
            classItemSets = []
            classTidSets = []
            itemSetX = [itemX]
            neighboursItemsI = self._getNeighbourItems(itemSets[i])
            for j in range(i + 1, len(itemSets)):
                if not itemSets[j] in neighboursItemsI:
                    continue
                itemJ = itemSets[j]
                tidSetJ = tidSets[j]
                # the pattern that _Generation saves for this pair is newPrefix + [itemJ] (see below)
                self._recordCandidate((itemX,) + tuple(prefix) + (itemJ,))
                y = sorted(set(tidSetX).intersection(tidSetJ))
                if self._getSupportAndPeriod(y)[0] >= self._minSup:
                    classItemSets.append(itemJ)
                    classTidSets.append(y)
            newPrefix = list(set(itemSetX)) + prefix
            self._Generation(newPrefix, classItemSets, classTidSets)
            self._save(prefix, list(set(itemSetX)), tidSetX)

    def _getNeighbourItems(self, keySet):
        """
        A function to get Neighbours of a item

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
            _dbIO.checkColumns(self._nFile, 'GPFPMiner', 'neighbourhood', columns=('Neighbours',), argument='nFile',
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
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if not temp:      # skip blank lines (e.g. a trailing newline)
                        continue
                    self._NeighboursMap[temp[0]] = temp[1:]
            else:
                try:
                    with _dbIO.openDatabase(self._nFile, self._sep) as f:
                        for line in f:
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if not temp:      # skip blank lines (e.g. a trailing newline)
                                continue
                            self._NeighboursMap[temp[0]] = temp[1:]
                except IOError:
                    raise

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of geo-referenced periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """

        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of geo-referenced periodic-frequent patterns from the input database.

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
        self._lno = 0
        self._creatingItemSets()
        self.mapNeighbours()
        self._finalPatterns = {}
        # _frequentOneItem() converts minSup and maxPer; converting minSup here as well would
        # scale a float/percentage threshold twice (e.g. 0.5 -> 5 -> 50) and silently drop patterns.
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
                # the periodicity is anti-monotone, as the support is: a join that fails either threshold is not
                # extended (_getSupportAndPeriod gives the support 0 when a gap exceeds maxPer)
                if self._getSupportAndPeriod(y1)[0] >= self._minSup:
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
        print("Spatial Periodic Frequent patterns were generated successfully using GPFPMiner algorithm")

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
        """Return the geo-referenced periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a tab) and ``Support``, ``Period``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Period`` (int) -- periodicity of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            pat = "\t".join(str(i) for i in a)
            data.append([pat, b[0], b[1]])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Period'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the geo-referenced periodic-frequent patterns to a file.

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
                    pat += str(i) + "\t"
                patternsAndSupport = pat + ": " + str(y[0]) + ": " + str(y[1])
                writer.write("%s \n" % patternsAndSupport)

    def getPatterns(self):
        """Return the geo-referenced periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to a list ``[support, periodicity]`` of the pattern (list of int).
        """
        return self._finalPatterns
    
    def printResults(self):
        """Print the number of geo-referenced periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Spatial Periodic-Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 6 or len(_ab._sys.argv) == 7:
        if len(_ab._sys.argv) == 7:
            _ap = GPFPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5], _ab._sys.argv[6])
        if len(_ab._sys.argv) == 6:
            _ap = GPFPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        _ap.mine()
        print("Total number of Spatial Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: GPFPMiner.py <inputFile> <outputFile> <neighbourFile> <minSup> <maxPer> [<separator>]")
        _ab._sys.exit(1)

