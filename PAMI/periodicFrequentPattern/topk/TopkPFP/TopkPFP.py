"""TopkPFPGrowth: top-k periodic-frequent pattern mining in temporal databases.

The algorithm is implemented by the class :class:`TopkPFPGrowth`.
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

from PAMI.periodicFrequentPattern.topk.TopkPFP import abstract as _ab
import pandas as pd
from deprecated import deprecated


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class TopkPFPGrowth(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Top-k periodic-frequent pattern mining with the TopkPFPGrowth algorithm.

    TopkPFPGrowth discovers the k periodic patterns of a temporal database with the highest support, i.e., the k
    patterns of largest support among those whose periodicity is at most maxPer, which replaces the minimum
    support by the number of patterns wanted [1]_. The search is a depth-first search over transaction sets in
    which the k-th largest support found so far is the pruning bound.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction: its timestamp (an int) followed by its items, all separated by ``sep``. A data frame has a
        column ``TS`` with the timestamps and a column ``Transactions`` with the items of each transaction, as a
        list or as a string joined by ``sep``. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or
        xlsx) is detected from its extension; any other extension is read as text.
    k : int, float or str
        Number of patterns to find. A float, or a str with a decimal point, is multiplied by the number of
        transactions.
    maxPer : int, float or str
        Maximum periodicity (maxPer), in the unit of the timestamps. An int is used as it is; a float, or a str with
        a decimal point, is multiplied by the largest timestamp (the time span, since periods are measured in
        timestamp units).
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file, and of the items of a string in the
        ``Transactions`` column of a data frame. It does not change the output: the keys of :meth:`getPatterns` are
        the item of a single-item pattern, and the items, each followed by a space, of a longer pattern.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("TopkPFPGrowth", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``k``: an int of at least 1 (the number of patterns to find).
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         largest timestamp); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    kPFPMiner : Top-k by periodicity, without thresholds.
    PFPGrowth : All periodic-frequent patterns.

    Notes
    -----
    Let :math:`I` be a set of items. A temporal database :math:`TDB` is a list of transactions :math:`(ts, Y)`,
    in which :math:`ts` is a timestamp and :math:`Y \subseteq I`. Let :math:`TS^X = (ts_1, \ldots, ts_m)` be the ordered
    timestamps of the transactions that contain a pattern :math:`X \subseteq I`. The support of :math:`X` is
    :math:`sup(X) = m`. The periods of :math:`X` are :math:`ts_1 - ts_{ini}`, :math:`ts_k - ts_{k-1}` for
    :math:`1 < k \leq m`, and :math:`ts_{fin} - ts_m`, where :math:`ts_{ini} = 0` and :math:`ts_{fin}` is the largest
    timestamp of :math:`TDB`; the periodicity :math:`per(X)` is the largest period. :math:`X` is a periodic-frequent
    pattern if :math:`sup(X) \geq minSup` and :math:`per(X) \leq maxPer`. Since the support cannot increase and the
    periodicity cannot decrease when a pattern is extended, an infrequent or aperiodic pattern is never extended.

    The result is a set of k periodic patterns (patterns with :math:`per(X) \leq maxPer`) of largest support;
    when several patterns share the k-th support, the first one found is kept. The module name is ``TopkPFP`` but
    the class is ``TopkPFPGrowth``.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    TopkPFPGrowth is a depth-first search over tid-sets in which the smallest support among the k patterns held,
    :math:`sup_k`, acts as a minimum support that rises as better patterns are found. The algorithm has the
    following steps.

    1. *Periodic items.* One scan builds the tid-set (the rows) of every item; every item is a candidate. The
       items with periodicity at most maxPer are sorted in descending order of support (ties in descending order
       of name), and the first k of them form the initial top-k list. Until the list holds k patterns,
       :math:`sup_k = 1`.
    2. *Pruning of the items.* Only the items of the initial list are extended. Since a pattern cannot have a
       larger support than its items, an item outside the list can only form patterns whose support is at most
       the k-th support, which cannot replace a pattern of the list.
    3. *Equivalence classes.* For every item :math:`x`, the candidates :math:`\{x, y\}` with the later items
       :math:`y` are formed by intersecting the tid-sets, and a candidate is kept in the class of :math:`x` only
       if its support is at least :math:`sup_k` and its periodicity at most maxPer. Since support is
       anti-monotone and periodicity monotone along an extension, a rejected candidate has no superset that can
       enter the list.
    4. *Recursion and saving.* Each class is searched recursively; a member is tested again before it is
       extended, because :math:`sup_k` may have risen. After its class has been searched, a periodic member
       whose support is at least :math:`sup_k` enters the list if the list is not full, and otherwise replaces
       a pattern of the smallest support if its support is larger; :math:`sup_k` is then updated.
    5. *Termination.* The search ends when every class has been processed, and the k patterns are returned in
       descending order of support.

    *Invariant.* The list holds at most k periodic patterns, and :math:`sup_k` never decreases once the list is
    full, so that a branch pruned with an earlier bound would also be pruned with every later one.

    *Running example* (the database of the Examples, k = 3, maxPer = 2). Bread (support 5, periodicity 2) and
    milk (4, 2) are periodic, whereas butter (periodicity 3) and jam (periodicity 4) are not; the initial list is
    {bread, milk}, which is not full, so that :math:`sup_k = 1`. The candidate (bread, milk) has the timestamps
    {1, 2, 4, 6}, support 4 and periodicity 2; it fills the list, and :math:`sup_k` becomes 4.
    :meth:`getNumberOfCandidates` returns 5 (four items and one pair).

    References
    ----------
    .. [1] K. Amphawan, P. Lenca and A. Surarerks, "Mining top-k periodic-frequent pattern from transactional
       databases without support threshold," in *Proc. IAIT*, CCIS 55, 2009, pp. 18-29.
       https://doi.org/10.1007/978-3-642-10392-6_3

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.periodicFrequentPattern.topk.TopkPFP.TopkPFP import TopkPFPGrowth
    >>> miner = TopkPFPGrowth(db, k=3, maxPer=2)
    >>> miner.mine()
    TopK Periodic Frequent patterns were generated successfully
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread' [5, 2]
    'bread milk ' [4, 2]
    'milk' [4, 2]

    >>> miner.getPatternsAsDataFrame().shape
    (3, 3)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.periodicFrequentPattern.topk.TopkPFP.TopkPFP inputFile outputFile k maxPer [sep]
    """

    _startTime = float()
    _endTime = float()
    _k = int()
    _maxPer = " "
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = int()
    _minimum = int()

    def __init__(self, iFile, k, maxPer, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._tidList = {}
        self._mapSupport = {}
        super().__init__(iFile, k, maxPer, sep)
        self._kInput, self._maxPerInput = k, maxPer

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable

        """
        self._Database = []
        if isinstance(self._iFile, (str, _ab._pd.DataFrame)):
            if isinstance(self._iFile, str) and _ab._validators.url(self._iFile):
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
                    _dbIO.checkColumns(self._iFile, type(self).__name__, 'temporal', cells=True)
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                self._Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
        # a pattern is a set of items, so an item repeated within a transaction counts once
        self._Database = [[tr[0], *dict.fromkeys(tr[1:])] for tr in self._Database]

    def _convert(self, value, size=None):
        """
        To convert the given user specified value

        :param value: user specified value
        :return: converted value
        """
        # a count (minSup, minPS) is a proportion of the number of transactions, a time (maxPer, period)
        # of the largest timestamp: the caller passes that size
        if size is None:
            size = len(self._Database)
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (size * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (size * value)
            else:
                value = int(value)
        return value

    def _frequentOneItem(self):
        """
        Generating one frequent patterns.

        Every row is one transaction: the tid-list of an item holds the indexes of the rows containing it, so rows
        sharing a timestamp stay distinct transactions and a repeated timestamp gives a period of 0. The
        periodicity ends at the last timestamp of the database.
        """
        self._mapSupport = {}
        self._tidList = {}
        self._stamps = [int(line[0]) for line in self._Database]
        self._lno = max(self._stamps, default=0)
        for row, line in enumerate(self._Database):
            for si in line[1:]:
                self._tidList.setdefault(si, []).append(row)
        self._maxPer = self._convert(self._maxPerInput, self._lno)
        self._k = self._convert(self._kInput)
        for si, rows in self._tidList.items():
            val = self._getSupportAndPeriod(rows)
            if val[1] <= self._maxPer:
                self._mapSupport[si] = val
        plist = [key for key, value in sorted(self._mapSupport.items(), key=lambda x: (x[1][0], x[0]), reverse=True)]
        self._finalPatterns = {}
        for i in plist:
            if len(self._finalPatterns) >= self._k:
                break
            self._finalPatterns[i] = [self._mapSupport[i][0], self._mapSupport[i][1]]
        self._setMinimum()
        # an itemset is at most as frequent as each of its items, so an item outside the k most frequent ones can
        # only form itemsets that tie with the k-th support: they cannot change the top-k supports
        plist = list(self._finalPatterns.keys())
        self._recordCandidates((item,) for item in self._tidList)
        return plist

    def _setMinimum(self):
        """
        The support a new pattern must reach: the smallest support of the k patterns held once there are k of them,
        otherwise 1 (any pattern that occurs).
        """
        if self._finalPatterns and len(self._finalPatterns) >= self._k:
            self._minimum = min(v[0] for v in self._finalPatterns.values())
        else:
            self._minimum = 1

    def _getSupportAndPeriod(self, tidSet):
        """To calculate the periodicity and support

        :param tidSet: row indexes of the transactions containing an item set
        :return: support, periodicity
        """
        timeStamps = sorted(self._stamps[r] for r in tidSet)
        cur = 0
        per = 0
        for ts in timeStamps:
            per = max(per, ts - cur)
            cur = ts
        per = max(per, self._lno - cur)
        return [len(timeStamps), per]

    def _save(self, prefix, suffix, tidSetI):
        """Saves the patterns that satisfy the periodic frequent property, keeping the k most frequent ones.

        :param prefix: the prefix of a pattern
        :type prefix: list
        :param suffix: the suffix of a patterns
        :type suffix: list
        :param tidSetI: the row indexes of a pattern
        :type tidSetI: list
        """
        if prefix is None:
            prefix = suffix
        else:
            prefix = prefix + suffix
        val = self._getSupportAndPeriod(tidSetI)
        if val[0] < self._minimum or val[1] > self._maxPer:
            return
        sample = str()
        for i in prefix:
            sample = sample + i + " "
        if sample in self._finalPatterns:
            return
        if len(self._finalPatterns) < self._k:
            self._finalPatterns[sample] = val
        elif val[0] > self._minimum:
            # replace a pattern of the smallest support
            weakest = min(self._finalPatterns, key=lambda x: self._finalPatterns[x][0])
            del self._finalPatterns[weakest]
            self._finalPatterns[sample] = val
        else:
            return
        self._setMinimum()

    def _Generation(self, prefix, itemSets, tidSets):
        """
        Equivalence class is followed  and checks for the patterns generated for periodic-frequent patterns.

        :param prefix:  main equivalence prefix
        :type prefix: periodic-frequent item or pattern
        :param itemSets: patterns which are items combined with prefix and satisfying the periodicity
                            and frequent with their timestamps
        :type itemSets: list
        :param tidSets: row indexes of the items in the argument itemSets
        :type tidSets: list
        """
        if len(itemSets) == 1:
            i = itemSets[0]
            tidI = tidSets[0]
            self._save(prefix, [i], tidI)
            return
        for i in range(len(itemSets)):
            itemI = itemSets[i]
            tidSetI = tidSets[i]
            # support and periodicity are anti-monotone and the minimum only rises: test the class member again
            val = self._getSupportAndPeriod(tidSetI)
            if val[0] < self._minimum or val[1] > self._maxPer:
                continue
            classItemSets = []
            classTidSets = []
            itemSetX = [itemI]
            for j in range(i + 1, len(itemSets)):
                itemJ = itemSets[j]
                tidSetJ = tidSets[j]
                self._recordCandidate(tuple(prefix) + (itemI, itemJ))
                y = list(set(tidSetI).intersection(tidSetJ))
                if len(y) < self._minimum:
                    continue
                val = self._getSupportAndPeriod(y)
                if val[0] >= self._minimum and val[1] <= self._maxPer:
                    classItemSets.append(itemJ)
                    classTidSets.append(y)
            newPrefix = prefix + itemSetX
            if classItemSets:
                self._Generation(newPrefix, classItemSets, classTidSets)
            self._save(prefix, itemSetX, tidSetI)

    def mine(self):
        """Mine the complete set of top-k periodic-frequent patterns from the input database.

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
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._kInput is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        _plist = self._frequentOneItem()
        for i in range(len(_plist)):
            itemI = _plist[i]
            tidSetI = self._tidList[itemI]
            itemSetX = [itemI]
            itemSets = []
            tidSets = []
            for j in range(i + 1, len(_plist)):
                itemJ = _plist[j]
                tidSetJ = self._tidList[itemJ]
                self._recordCandidate((itemI, itemJ))
                y1 = list(set(tidSetI).intersection(tidSetJ))
                if len(y1) < self._minimum:
                    continue
                val = self._getSupportAndPeriod(y1)
                if val[0] >= self._minimum and val[1] <= self._maxPer:
                    itemSets.append(itemJ)
                    tidSets.append(y1)
            if itemSets:
                self._Generation(itemSetX, itemSets, tidSets)
        self._finalPatterns = dict(sorted(self._finalPatterns.items(), key=lambda x: x[1][0], reverse=True))
        print("TopK Periodic Frequent patterns were generated successfully")
        self._endTime = _ab._time.time()
        _process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryRSS = float()
        self._memoryUSS = float()
        self._memoryUSS = _process.memory_full_info().uss
        self._memoryRSS = _process.memory_info().rss

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):
        """Mine the complete set of top-k periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self.mine()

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
        """Return the top-k periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the key of :meth:`getPatterns` without its trailing space) and ``Support``,
            ``Periodicity``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Periodicity`` (int) -- largest period of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.rstrip(' '), b[0], b[1]])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the top-k periodic-frequent patterns to a file.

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
            patternsAndSupport = x.replace(' ', '\t') + ":" + f'{y[0]}:{y[1]}'
            writer.write("%s \n" % patternsAndSupport)

    def getPatterns(self):
        """Return the top-k periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern; the items of a longer pattern are each followed by a space) to the list ``[support, periodicity]`` of the pattern (list of int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of top-k periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Top K Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = TopkPFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = TopkPFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Top K Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:",  _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.periodicFrequentPattern.topk.TopkPFP.TopkPFP inputFile outputFile k maxPer [sep]")
        _ab._sys.exit(1)
