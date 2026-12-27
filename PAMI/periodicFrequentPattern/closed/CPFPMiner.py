"""CPFPMiner: closed periodic-frequent pattern mining in temporal databases.

The algorithm is implemented by the class :class:`CPFPMiner`.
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

from PAMI.periodicFrequentPattern.closed import abstract as _ab

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class CPFPMiner(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Closed periodic-frequent pattern mining with the CPFP-Miner algorithm.

    CPFP-Miner [1]_ discovers the closed periodic-frequent patterns of a temporal database: the periodic-frequent
    patterns that have no proper superset with the same support. They are a lossless summary of all
    periodic-frequent patterns, since a superset with the same support occurs at the same timestamps and therefore
    has the same periodicity. The search is a CHARM-style depth-first search over transaction sets.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction: its timestamp (an int) followed by its items, all separated by ``sep``. A data frame has a
        column ``TS`` with the timestamps and a column ``Transactions`` with the items of each transaction, as a
        list or as a string joined by ``sep``. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or
        xlsx) is detected from its extension; any other extension is read as text.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions; a float, or a str with a decimal point, is
        multiplied by the number of transactions, and a str without a decimal point is read as an int.
    maxPer : int, float or str
        Maximum periodicity (maxPer), in the unit of the timestamps. An int is used as it is; a float, or a str with
        a decimal point, is multiplied by the largest timestamp (the time span, since periods are measured in
        timestamp units).
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file, and of the items of a string in the
        ``Transactions`` column of a data frame. It does not change the output: the keys of :meth:`getPatterns` are
        the items in ascending order, each followed by a space.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("CPFPMiner", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         largest timestamp); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    MaxPFGrowth : Maximal periodic-frequent patterns.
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

    In the running example (the timestamps 1, 2, 3, 4 and 6), :math:`TS^{butter} = (2, 3, 6)` has the periods 2, 1, 3
    and 0, so that butter is frequent at minSup = 3 but not periodic at maxPer = 2, whereas bread (periodicity 2), milk
    (periodicity 2) and {bread, milk} (support 4, periodicity 2) are periodic-frequent.

    A periodic-frequent pattern :math:`X` is closed if no :math:`Y \supset X` has :math:`sup(Y) = sup(X)`. Let
    :math:`t(X)` be the tid-set of :math:`X`, the set of the rows of :math:`TDB` that contain :math:`X`; then
    :math:`t(X \cup Y) = t(X) \cap t(Y)`, and :math:`sup(Y) = sup(X)` for :math:`Y \supset X` holds exactly when
    :math:`t(Y) = t(X)`.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    CPFP-Miner performs the CHARM search over tid-sets, restricted to periodic-frequent patterns: it explores
    only closed candidates, by absorbing into a pattern every item whose tid-set contains that of the pattern.
    The algorithm has the following steps.

    1. *Tid-sets of the items.* One scan builds the tid-set of every item; every item is a candidate. The items
       with support at least minSup and periodicity at most maxPer are sorted in ascending order of support (ties
       in ascending order of name) and form the first equivalence class.
    2. *Equivalence classes.* For every member :math:`X` of a class and every later member :math:`Y`, the
       candidate :math:`X \cup Y` has the tid-set :math:`t(X) \cap t(Y)`; it is rejected if it is not
       periodic-frequent, which is safe since support and periodicity are anti-monotone. Otherwise the four
       properties of CHARM apply: if :math:`t(X) = t(Y)`, :math:`Y` is merged into :math:`X` and removed; if
       :math:`t(X) \subset t(Y)`, the items of :math:`Y` are added to :math:`X`, since every transaction of
       :math:`X` contains them; if :math:`t(X) \supset t(Y)`, :math:`Y` is removed and :math:`X \cup Y` enters
       the new class of :math:`X`; otherwise :math:`X \cup Y` enters the new class of :math:`X`. Items absorbed
       into :math:`X` are also added to the members already in its new class.
    3. *Recursion and saving.* The new class of :math:`X` is searched recursively, after which :math:`X`, with
       all absorbed items, is saved together with its support and periodicity.
    4. *Closure check.* The saved patterns are indexed by the size and the sum of their tid-sets, and a pattern
       whose tid-set equals that of a saved pattern is merged into it, so that every output pattern is the
       closure of its tid-set. Since a superset with the same tid-set has the same timestamps, it also has the
       same periodicity, which implies that the closed patterns lose no support or periodicity information.
    5. *Termination.* The search ends when the first class has been processed; the items of every pattern are
       sorted, joined by spaces and followed by a space.

    *Invariant.* Every member of a class is periodic-frequent and is stored with its exact tid-set, and the
    members of a class are in ascending order of support, so that a tid-set can only be contained in the tid-sets
    of later members.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2). The first scan keeps milk (rows
    {0, 1, 3, 4}, support 4, periodicity 2) and bread (all five rows, support 5, periodicity 2), in this order,
    whereas butter (periodicity 3) and jam (support 1) are removed. The candidate (milk, bread) has the tid-set
    of milk, which is contained in that of bread, so that bread is absorbed into milk and (bread, milk) is saved
    with support 4 and periodicity 2; bread is then saved alone with support 5. Milk is not output, since its
    closure is {bread, milk}. :meth:`getNumberOfCandidates` returns 5 (four items and one join).

    References
    ----------
    .. [1] P. Likhitha, P. Ravikumar, R. U. Kiran, Y. Hayamizu, K. Goda, M. Toyoda, K. Zettsu and S. Shrivastava,
       "Discovering closed periodic-frequent patterns in very large temporal databases," in *Proc. IEEE Big
       Data*, 2020, pp. 4700-4709. https://doi.org/10.1109/BigData50022.2020.9378215

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.periodicFrequentPattern.closed.CPFPMiner import CPFPMiner
    >>> miner = CPFPMiner(db, minSup=3, maxPer=2)
    >>> miner.mine()
    Closed periodic frequent patterns were generated successfully using CPFPMiner algorithm
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread ' [5, 2]
    'bread milk ' [4, 2]

    Milk is not closed, because {bread, milk} has the same support.

    >>> miner.getPatternsAsDataFrame().shape
    (2, 3)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.periodicFrequentPattern.closed.CPFPMiner inputFile outputFile minSup maxPer [sep]
    """

    _minSup = float()
    _maxPer = float()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _itemSetCount = 0
    _maxItemId = 0
    _tableSize = 10000
    _lno = 0

    def __init__(self, iFile, minSup, maxPer, sep='\t'):
        self._transaction = []
        self._hashing = {}
        self._mapSupport = {}
        self._tidList = {}
        super().__init__(iFile, minSup, maxPer, sep)
        self._finalPatterns = {}
        self._minSupInput, self._maxPerInput = minSup, maxPer
    
    def _convert(self, value, size=None):
        """
        To convert the given user specified value: an int is a count, a float a fraction of the number of transactions

        :param value: user specified value
        :return: converted value
        """
        # a count (minSup, minPS) is a proportion of the number of transactions, a time (maxPer, period)
        # of the largest timestamp: the caller passes that size
        if size is None:
            size = self._dbSize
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

    def _scanDatabase(self):
        """
        To scan the database and extract the 1-length periodic-frequent items.

        Every row is one transaction: the tid-set of an item holds the indexes of the rows containing it, so rows
        sharing a timestamp stay distinct transactions, support counts rows and a repeated timestamp gives a period
        of 0. The periodicity ends at the last timestamp of the database.

        :return: the 1-length periodic-frequent items in increasing order of support
        """
        Database = []
        if isinstance(self._iFile, (str, _ab._pd.DataFrame)):
            if isinstance(self._iFile, str) and _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        Database.append(temp)
            else:
                try:
                    _dbIO.checkColumns(self._iFile, type(self).__name__, 'temporal', cells=True)
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
        self._tidList = {}
        self._mapSupport = {}
        self._stamps = [int(line[0]) for line in Database]
        self._dbSize = len(Database)
        self._lno = max(self._stamps, default=0)
        for row, line in enumerate(Database):
            for item in line[1:]:
                self._tidList.setdefault(item, set()).add(row)
        self._minSup = self._convert(self._minSupInput)
        self._maxPer = self._convert(self._maxPerInput, self._lno)
        self._recordCandidates((item,) for item in self._tidList)
        for item, tids in self._tidList.items():
            val = self._getPeriodAndSupport(tids)
            if val[0] >= self._minSup and val[1] <= self._maxPer:
                self._mapSupport[item] = val
        self._tidList = {k: v for k, v in self._tidList.items() if k in self._mapSupport}
        return sorted(self._tidList, key=lambda x: (len(self._tidList[x]), x))

    def _getPeriodAndSupport(self, tidSet):
        """
        Calculates the support and periodicity of a tid-set (row indexes)

        :param tidSet: row indexes of the transactions containing the itemSet
        :return: [support, periodicity], or [0, 0] as soon as a period exceeds maxPer
        """
        timeStamps = sorted(self._stamps[r] for r in tidSet)
        cur = 0
        per = 0
        for ts in timeStamps:
            per = max(per, ts - cur)
            if per > self._maxPer:
                return [0, 0]
            cur = ts
        per = max(per, self._lno - cur)
        if per > self._maxPer:
            return [0, 0]
        return [len(timeStamps), per]

    def _isPeriodicFrequent(self, tidSet):
        """
        Support and periodicity are anti-monotone, so an itemset that fails either bound prunes all its supersets.

        :param tidSet: row indexes of the transactions containing the itemSet
        :return: [support, periodicity] if the itemSet is periodic-frequent, else None
        """
        if len(tidSet) < self._minSup:
            return None
        val = self._getPeriodAndSupport(tidSet)
        if val[0] < self._minSup or val[0] == 0:
            return None
        return val

    def _save(self, itemSet, tidSet, val):
        """
        Saves a periodic-frequent itemSet unless an itemSet with the same tid-set (its closure or a superset of it
        on the way to the closure) has already been saved. Itemsets with equal tid-sets are merged, so each saved
        entry is the closure of its tid-set.

        :param itemSet: the generated periodic-frequent itemSet
        :param tidSet: its row indexes
        :param val: its [support, periodicity]
        """
        key = (len(tidSet), sum(tidSet))
        entries = self._hashing.setdefault(key, [])
        for entry in entries:
            if entry[0] == tidSet:
                entry[1].update(itemSet)
                return
        entries.append((tidSet, set(itemSet), val))

    def _processEquivalenceClass(self, itemSets, tidSets):
        """
        CHARM search over one equivalence class. itemSets[i] is the full itemSet (prefix included) of member i and
        tidSets[i] its tid-set; members are in increasing order of support. For members X and Y with tid-sets t(X)
        and t(Y): t(X) == t(Y) merges Y into X and removes Y; t(X) < t(Y) adds Y to X (every transaction of X
        contains Y); t(X) > t(Y) removes Y and moves X | Y to the new class of X; otherwise X | Y goes to the new
        class of X. Each member is saved after its new class has been searched.

        :param itemSets: list of itemSets (lists of items)
        :param tidSets: list of tid-sets (sets of row indexes)
        """
        n = len(itemSets)
        for i in range(n):
            if itemSets[i] is None:
                continue
            itemSetX = list(itemSets[i])
            tidSetX = tidSets[i]
            classItemSets = []
            classTidSets = []
            for j in range(i + 1, n):
                if itemSets[j] is None:
                    continue
                itemSetJ = itemSets[j]
                tidSetJ = tidSets[j]
                self._recordCandidate(tuple(itemSetX) + tuple(x for x in itemSetJ if x not in itemSetX))
                y = tidSetX & tidSetJ
                if self._isPeriodicFrequent(y) is None:
                    continue
                if len(y) == len(tidSetX) and len(y) == len(tidSetJ):
                    itemSets[j] = None
                    newItems = [x for x in itemSetJ if x not in itemSetX]
                    itemSetX += newItems
                    for member in classItemSets:
                        member += [x for x in newItems if x not in member]
                elif len(y) == len(tidSetX):
                    newItems = [x for x in itemSetJ if x not in itemSetX]
                    itemSetX += newItems
                    for member in classItemSets:
                        member += [x for x in newItems if x not in member]
                elif len(y) == len(tidSetJ):
                    itemSets[j] = None
                    classItemSets.append(itemSetX + [x for x in itemSetJ if x not in itemSetX])
                    classTidSets.append(y)
                else:
                    classItemSets.append(itemSetX + [x for x in itemSetJ if x not in itemSetX])
                    classTidSets.append(y)
            if classItemSets:
                self._processEquivalenceClass(classItemSets, classTidSets)
            self._save(itemSetX, tidSetX, self._getPeriodAndSupport(tidSetX))

    def mine(self):
        """Mine the complete set of closed periodic-frequent patterns from the input database.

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
        self._finalPatterns = {}
        self._hashing = {}
        periodicFrequentItems = self._scanDatabase()
        self._processEquivalenceClass([[item] for item in periodicFrequentItems],
                                      [self._tidList[item] for item in periodicFrequentItems])
        for entries in self._hashing.values():
            for tidSet, itemSet, val in entries:
                self._finalPatterns[" ".join(sorted(itemSet)) + " "] = val
        self._itemSetCount = len(self._finalPatterns)
        self._hashing = {}
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Closed periodic frequent patterns were generated successfully using CPFPMiner algorithm ")

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):
        """Mine the complete set of closed periodic-frequent patterns.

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
        """Return the closed periodic-frequent patterns as a data frame, one row per pattern.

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
        """Write the closed periodic-frequent patterns to a file.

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
            s1 = x.replace(' ', '\t').strip() + ":" + str(y[0]) + ":" + str(y[1])
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the closed periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern in ascending order, each followed by a space) to the list ``[support, periodicity]`` of the pattern (list of int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of closed periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Closed Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())
        

if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = CPFPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = CPFPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Closed Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.periodicFrequentPattern.closed.CPFPMiner inputFile outputFile minSup maxPer [sep]")
        _ab._sys.exit(1)
