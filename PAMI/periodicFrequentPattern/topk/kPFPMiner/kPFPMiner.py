"""kPFPMiner: top-k periodic pattern mining in temporal databases.

The algorithm is implemented by the class :class:`kPFPMiner`.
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

from PAMI.periodicFrequentPattern.basic import abstract as _ab
import pandas as pd
from deprecated import deprecated

from PAMI.periodicFrequentPattern.topk.kPFPMiner import abstract as _ab


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


class kPFPMiner(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Top-k periodic pattern mining with the kPFPMiner algorithm.

    kPFPMiner [1]_ discovers the k patterns of a temporal database with the smallest periodicity, without a minimum
    support and without a maximum periodicity, which are difficult to choose. The search is a depth-first search
    over transaction sets in which the k-th smallest periodicity found so far is the pruning bound.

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
        transactions and rounded down.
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
    lno : int
        Largest timestamp of the database, set by :meth:`mine`; it ends the last period of every pattern.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("kPFPMiner", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``k``: an int of at least 1 (the number of patterns to find).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    TopkPFPGrowth : Top-k by support under a maximum periodicity.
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

    The result is a set of k patterns of smallest :math:`per(X)`; no minimum support is applied. When several
    patterns share the k-th periodicity, the first one found is kept. :meth:`getPatterns` maps each pattern to
    its periodicity (int), in ascending order of periodicity.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    kPFPMiner is a depth-first search over tid-sets in which the largest periodicity among the k patterns held,
    :math:`per_k`, serves as a bound that decreases as better patterns are found. The algorithm has the following
    steps.

    1. *Tid-sets of the items.* One scan builds the tid-set (the rows) of every item and computes its
       periodicity; every item is a candidate. The items are sorted in ascending order of periodicity (ties in
       ascending order of name), and the first k of them initialise the top-k list.
    2. *Pruning of the items.* An item whose periodicity is not below :math:`per_k` and that is not in the list
       is removed, since every pattern that contains it has a periodicity at least as large and therefore cannot
       enter the list.
    3. *Equivalence classes.* For every item :math:`x`, the candidates :math:`\{x, y\}` with the later items
       :math:`y` are formed by intersecting the tid-sets. Once the list holds k patterns, the periodicity of a
       candidate is computed with the bound :math:`per_k - 1`, its computation stopping at the first period
       above the bound, and a candidate is kept in the class of :math:`x` only if its periodicity is below
       :math:`per_k`. Since :math:`per(X \cup Y) \geq per(X)`, a rejected candidate has no superset that can
       enter the list, so that its branch is safely pruned.
    4. *Recursion and saving.* Each class is searched recursively in the same way; a member is tested again
       before it is extended, because :math:`per_k` may have decreased in the meantime. After its class has been
       searched, a member that is better than the k-th pattern replaces a pattern of the largest periodicity,
       and :math:`per_k` is updated.
    5. *Termination.* The search ends when every class has been processed, and the k patterns are returned in
       ascending order of periodicity.

    *Invariant.* The list holds at most k patterns, and :math:`per_k` never increases once the list is full, so
    that a branch pruned with an earlier bound would also be pruned with every later one.

    *Running example* (the database of the Examples, k = 3). The periodicities of the items are bread 2, milk 2,
    butter 3 and jam 4; the list starts with bread, milk and butter, so that :math:`per_k = 3` and jam is
    removed. The candidate (bread, milk), with the timestamps {1, 2, 4, 6} and periodicity 2, is kept, whereas
    (bread, butter), with the timestamps {2, 3, 6}, is stopped at the period 3. Saving (bread, milk) replaces
    butter and lowers :math:`per_k` to 2, after which (milk, butter), whose first period is 2, is rejected.
    :meth:`getNumberOfCandidates` returns 7 (four items and three pairs).

    References
    ----------
    .. [1] P. Likhitha, P. Ravikumar, R. U. Kiran and Y. Watanobe, "Discovering top-k periodic-frequent patterns in
       very large temporal databases," in *Proc. BDA*, LNCS 13773, 2022, pp. 200-210.
       https://doi.org/10.1007/978-3-031-24094-2_14

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.periodicFrequentPattern.topk.kPFPMiner.kPFPMiner import kPFPMiner
    >>> miner = kPFPMiner(db, k=3)
    >>> miner.mine()
    kPFPMiner has successfully generated top-k periodic patterns
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread' 2
    'bread milk ' 2
    'milk' 2

    As a data frame, with the columns ``Patterns`` and ``periodicity``:

    >>> miner.getPatternsAsDataFrame().shape
    (3, 2)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.periodicFrequentPattern.topk.kPFPMiner.kPFPMiner inputFile outputFile k [sep]
    """

    _startTime = float()
    _endTime = float()
    _k = int()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    lno = int()
    _maximum = int()

    def __init__(self, iFile, k, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._tidList = {}
        super().__init__(iFile, k, sep)
        self._kInput = k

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
                    
    def _getPerSup(self, tids, bound=None):
        """
        Periodicity of a pattern from the row indexes of the transactions containing it: the largest of its first
        timestamp, the gaps between its consecutive timestamps (0 for rows sharing a timestamp) and the gap from
        its last timestamp to the last timestamp of the database.

        :param tids: row indexes of the transactions containing the pattern
        :param bound: if given, stop and return a value above bound as soon as a period exceeds it
        :return: periodicity
        """
        stamps = self._stamps
        timeStamps = sorted(stamps[r] for r in tids)
        cur = 0
        per = 0
        for ts in timeStamps:
            if ts - cur > per:
                per = ts - cur
                if bound is not None and per > bound:
                    return per
            cur = ts
        return max(per, self.lno - cur)

    getPer_Sup = _deprecatedMethod('_getPerSup', 'getPer_Sup')

    def _bound(self):
        """
        The periodicity a new pattern must stay below: once k patterns are held, a pattern can enter the top-k
        only with a periodicity smaller than the largest one held, and since the periodicity of a superset is at
        least that of its subsets, a candidate at or above it prunes its whole branch. Until then any pattern is
        accepted.
        """
        if len(self._finalPatterns) >= self._k:
            return self._maximum - 1
        return None

    def _accept(self, per):
        """True if a pattern of periodicity per enters the top-k"""
        return len(self._finalPatterns) < self._k or per < self._maximum

    def _frequentOneItem(self):
        """
        Generating one frequent patterns.

        Every row is one transaction: the tid-list of an item holds the indexes of the rows containing it, so rows
        sharing a timestamp stay distinct transactions. The periodicity ends at the last timestamp of the database.
        """
        self._mapSupport = {}
        self._tidList = {}
        self._finalPatterns = {}
        self._stamps = [int(line[0]) for line in self._Database]
        self.lno = max(self._stamps, default=0)
        for row, line in enumerate(self._Database):
            for si in line[1:]:
                self._tidList.setdefault(si, []).append(row)
        for si, rows in self._tidList.items():
            self._mapSupport[si] = self._getPerSup(rows)
        self._recordCandidates((item,) for item in self._tidList)
        # items in increasing order of periodicity: the k first ones give the initial top-k
        plist = sorted(self._mapSupport, key=lambda x: (self._mapSupport[x], x))
        for i in plist[:self._k]:
            self._finalPatterns[i] = self._mapSupport[i]
        self._setMaximum()
        # an itemset is at least as periodic as each of its items: only items that can still enter the top-k
        # can be part of a pattern that enters it
        return [i for i in plist if i in self._finalPatterns or self._accept(self._mapSupport[i])]

    def _setMaximum(self):
        self._maximum = max(self._finalPatterns.values()) if self._finalPatterns else 0

    def _save(self, prefix, suffix, tidSetI, val=None):
        """Saves the patterns that satisfy the periodic frequent property, keeping the k least periodic ones.

        :param prefix: the prefix of a pattern
        :type prefix: list
        :param suffix: the suffix of a patterns
        :type suffix: list
        :param tidSetI: the row indexes of a pattern
        :type tidSetI: list
        :param val: its periodicity, if already known
        """
        if not tidSetI:
            return
        if prefix is None:
            prefix = suffix
        else:
            prefix = prefix + suffix
        if val is None:
            val = self._getPerSup(tidSetI)
        if not self._accept(val):
            return
        sample = str()
        for i in prefix:
            sample = sample + i + " "
        if sample in self._finalPatterns:
            return
        if len(self._finalPatterns) >= self._k:
            # replace a pattern of the largest periodicity
            weakest = max(self._finalPatterns, key=lambda x: self._finalPatterns[x])
            del self._finalPatterns[weakest]
        self._finalPatterns[sample] = val
        self._setMaximum()

    def _Generation(self, prefix, itemSets, tidSets):
        """Equivalence class is followed  and checks for the patterns generated for periodic-frequent patterns.

        :param prefix:  main equivalence prefix
        :type prefix: periodic-frequent item or pattern
        :param itemSets: patterns which are items combined with prefix and satisfying the periodicity and frequent with their timestamps
        :type itemSets: list
        :param tidSets: row indexes of the items in the argument itemSets
        :type tidSets: list
        """
        for i in range(len(itemSets)):
            itemI = itemSets[i]
            tidSetI = tidSets[i]
            # the bound only falls while mining: test the class member again before extending it
            per = self._getPerSup(tidSetI, self._bound())
            if not self._accept(per):
                continue
            classItemSets = []
            classTidSets = []
            setI = set(tidSetI)
            for j in range(i + 1, len(itemSets)):
                itemJ = itemSets[j]
                self._recordCandidate(tuple(prefix) + (itemI, itemJ))
                y = setI.intersection(tidSets[j])
                if y and self._accept(self._getPerSup(y, self._bound())):
                    classItemSets.append(itemJ)
                    classTidSets.append(y)
            if classItemSets:
                self._Generation(prefix + [itemI], classItemSets, classTidSets)
            self._save(prefix, [itemI], tidSetI, per)

    def _convert(self, value):
        """
        to convert the type of user specified minSup value

        :param value: user specified minSup value
        :return: converted type
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (len(self._Database) * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = ((len(self._Database)) * value)
            else:
                value = int(value)
        return value

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):
        """Mine the complete set of top-k periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self.mine()

    def mine(self):
        """Mine the complete set of top-k periodic patterns from the input database.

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
        # a proportional k gives a whole number of patterns, rounded down
        self._k = int(self._convert(self._kInput))
        plist = self._frequentOneItem()
        for i in range(len(plist)):
            itemI = plist[i]
            setI = set(self._tidList[itemI])
            itemSets = []
            tidSets = []
            for j in range(i + 1, len(plist)):
                itemJ = plist[j]
                self._recordCandidate((itemI, itemJ))
                y1 = setI.intersection(self._tidList[itemJ])
                if y1 and self._accept(self._getPerSup(y1, self._bound())):
                    itemSets.append(itemJ)
                    tidSets.append(y1)
            if itemSets:
                self._Generation([itemI], itemSets, tidSets)
        self._finalPatterns = dict(sorted(self._finalPatterns.items(), key=lambda x: x[1]))
        print("kPFPMiner has successfully generated top-k periodic patterns")
        self._endTime = _ab._time.time()
        self._memoryUSS = float()
        self._memoryRSS = float()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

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
        """Return the top-k periodic patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the items of the pattern joined by a space) and ``periodicity``:

            * ``periodicity`` (int) -- largest period of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.rstrip(' '), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'periodicity'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the top-k periodic patterns to a file.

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
            patternsAndSupport = x + ":" + str(y)
            writer.write("%s \n" % patternsAndSupport)

    def getPatterns(self):
        """Return the top-k periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern; the items of a longer pattern are each followed by a space) to the periodicity of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of top-k periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Top-k Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = kPFPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = kPFPMiner(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        _Patterns = _ap.getPatterns()
        print("Total number of top-k periodic frequent patterns:", len(_Patterns))
        _ap.save(_ab._sys.argv[2])
        _memUSS = _ap.getMemoryUSS()
        print("Total Memory in USS:", _memUSS)
        _memRSS = _ap.getMemoryRSS()
        print("Total Memory in RSS", _memRSS)
        _run = _ap.getRuntime()
        print("Total ExecutionTime in seconds:", _run)
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.periodicFrequentPattern.topk.kPFPMiner.kPFPMiner inputFile outputFile k [sep]")
        _ab._sys.exit(1)
