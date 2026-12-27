"""SPPEclat: stable periodic-frequent pattern mining in temporal databases.

The algorithm is implemented by the class :class:`SPPEclat`.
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
import pandas as pd
from deprecated import deprecated

from PAMI.stablePeriodicFrequentPattern.basic import abstract as _ab

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


class SPPEclat(CandidatePatternsMixin, _ab._stablePeriodicFrequentPatterns):
    r"""Stable periodic-frequent pattern mining with the SPP-ECLAT algorithm.

    SPP-ECLAT [1]_ discovers the complete set of stable periodic-frequent patterns in a temporal database: the
    patterns whose support is at least minSup and whose lability, the accumulated excess of their periods over
    maxPer, never exceeds maxLa [2]_. It searches the patterns depth-first over equivalence classes of patterns that
    share a prefix, with the transactions of each pattern stored as a list (the vertical layout), in the manner of
    ECLAT; SPPGrowth finds the same patterns by pattern growth over a prefix tree.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame with the columns ``TS`` (int timestamps)
        and ``Transactions`` (lists of items). In a text file every line is one transaction,
        ``timestamp<sep>item<sep>item...``, with an integer timestamp; several lines may share a timestamp. Lines
        need not be sorted by timestamp. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx)
        is detected from its extension; any other extension is read as text.
    minSup : int, float or str
        Minimum support (minSup). An int is used as it is, and a float is multiplied by the number of transactions
        (lines) of the database. A str is read as a float if it contains a decimal point and as an int otherwise.
    maxPer : int, float or str
        Maximum period (maxPer), in units of the timestamps. An int is used as it is, and a float is multiplied by
        the number of transactions (lines) of the database, not by the largest timestamp. A str is read as a float
        if it contains a decimal point and as an int otherwise.
    maxLa : int, float or str
        Maximum lability (maxLa), in units of the timestamps. An int is used as it is, and a float is multiplied by
        the number of transactions (lines) of the database, not by the largest timestamp. A str is read as a float
        if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("SPPEclat", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``maxLa``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``maxLA`` (use ``maxLa``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    SPPGrowth : Pattern growth over a prefix tree.
    TSPIN : The k stable periodic patterns of highest support.

    Notes
    -----
    Let :math:`I` be a set of items. A temporal database :math:`TDB` is a list of transactions
    :math:`t_k = (ts_k, Y_k)`, where :math:`ts_k` is an integer timestamp and :math:`Y_k \subseteq I`; several
    transactions may share a timestamp. The ts-list :math:`TS^X = (ts^X_1, \ldots, ts^X_m)` of a pattern
    :math:`X \subseteq I` is the list of the timestamps of the transactions that contain :math:`X`, in increasing
    order and with repetition, and the support of :math:`X` is :math:`sup(X) = m`.

    The periods of :math:`X` are :math:`per_1 = ts^X_1 - ts_{initial}`, :math:`per_k = ts^X_k - ts^X_{k-1}` for
    :math:`1 < k \leq m`, and :math:`per_{m+1} = ts_{final} - ts^X_m`, where :math:`ts_{initial} = 0` and
    :math:`ts_{final}` is the largest timestamp of the database; two transactions with the same timestamp give a
    period of 0. The lability of :math:`X` accumulates the excess of its periods over the user-specified maximum
    period: :math:`la_0 = 0` and :math:`la_k = \max(0, la_{k-1} + per_k - maxPer)`; the largest lability of
    :math:`X` is :math:`maxla(X) = \max_k la_k`. :math:`X` is stable if :math:`maxla(X) \leq maxLa`, so that a few
    long periods are tolerated as long as they are compensated by short ones, whereas the periodic-frequent model
    rejects any period above maxPer. Both support and the stability condition are anti-monotone, which bounds the
    search space.

    The running example of the temporal families is the five transactions of the frequent-pattern miners with the
    timestamps 1, 2, 3, 5 and 6, so that timestamp 4 is empty. With maxPer = 2, butter (timestamps 2, 3, 6) has the
    periods 2, 1, 3, 0 and the labilities 0, 0, 1, 0, so that :math:`maxla(butter) = 1`.

    An equivalence class of a pattern :math:`P` is the set of the patterns :math:`P \cup \{x\}` that extend
    :math:`P` by one item; the tid-list of a pattern is the list of the numbers of the transactions that contain it.
    A candidate is a pattern whose support and largest lability the algorithm computes and compares with minSup and
    maxLa.

    The complete program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    SPP-ECLAT stores the database in the vertical layout and grows the patterns depth-first by intersecting the
    tid-lists of the members of an equivalence class. The algorithm has the following steps.

    1. *Vertical database.* The transactions are sorted by timestamp and numbered from 0 in that order, and one scan
       builds the tid-list of every item; repeated items of a line are counted once. Since transaction numbers
       increase with the timestamps, the timestamps of a tid-list are in increasing order, and the periods and the
       labilities of a pattern are computed from it in one pass.
    2. *Stable periodic-frequent items.* An item is kept if its support is at least minSup and its largest lability
       is at most maxLa. Since every superset :math:`Y` of a pattern :math:`X` satisfies
       :math:`TS^Y \subseteq TS^X`, so that :math:`sup(Y) \leq sup(X)`, and merging two consecutive periods never
       decreases the lability, :math:`maxla(Y) \geq maxla(X)`; no superset of a rejected item is therefore a desired
       pattern. The kept items are ordered by decreasing support and form the class of the empty prefix.
    3. *Depth-first search.* For every member :math:`P \cup \{x\}` of a class, in that order, the pattern is output
       with its support and largest lability, and it is joined with every later member :math:`P \cup \{y\}`: the
       tid-list of :math:`P \cup \{x, y\}` is the intersection of the two tid-lists. The joined pattern is a
       candidate; it enters the class of :math:`P \cup \{x\}` only if its support is at least minSup and its
       largest lability is at most maxLa, and the class is then mined recursively.
    4. *Termination.* A branch ends when a class has no member that passes both tests; the patterns are returned by
       :meth:`getPatterns`, with the items of a pattern joined by a tab.

    *Invariant.* Every member of a class is a stable periodic-frequent pattern, and the later members of a class
    are the only items that may extend it, which implies that every pattern is enumerated exactly once.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2, maxLa = 1). The tid-lists give
    bread (timestamps 1, 2, 3, 5, 6; support 5, maxla 0), milk (1, 2, 5, 6; 4, 1), butter (2, 3, 6; 3, 1) and jam
    (5; 1, 3); jam fails both tests. In the class of bread, (bread, milk) has the timestamps 1, 2, 5, 6 (support 4,
    maxla 1) and (bread, butter) the timestamps 2, 3, 6 (support 3, maxla 1), so both are kept; their join,
    (bread, milk, butter), has the timestamps 2 and 6, whose support 2 is below minSup. In the class of milk,
    (milk, butter) has support 2 and maxla 2 and is rejected. The candidates are the three items,
    (bread, milk), (bread, butter), (bread, milk, butter) and (milk, butter), so :meth:`getNumberOfCandidates`
    returns 7, and five patterns are found.

    References
    ----------
    .. [1] H. N. Dao, P. Ravikumar, P. Likitha, B. V. V. Raj, R. U. Kiran, Y. Watanobe and I. Paik, "Towards efficient
       discovery of stable periodic patterns in big columnar temporal databases," in *Proc. IEA/AIE*, LNCS, vol.
       13343, 2022, pp. 831-843. https://doi.org/10.1007/978-3-031-08530-7_70
    .. [2] P. Fournier-Viger, P. Yang, J. C.-W. Lin and R. U. Kiran, "Discovering stable periodic-frequent patterns in
       transactional data," in *Proc. IEA/AIE*, LNCS, 2019, pp. 230-244.
       https://doi.org/10.1007/978-3-030-22999-3_21

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 5, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.stablePeriodicFrequentPattern.basic.SPPEclat import SPPEclat
    >>> miner = SPPEclat(db, minSup=3, maxPer=2, maxLa=1)
    >>> miner.mine()
    Stable Periodic Frequent patterns were generated successfully using SPPEclat algorithm
    >>> for pattern, (support, la) in sorted(miner.getPatterns().items()):
    ...     print(pattern.split("\t"), support, la)
    ['bread'] 5 0
    ['bread', 'butter'] 3 1
    ['bread', 'milk'] 4 1
    ['butter'] 3 1
    ['milk'] 4 1

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``,
    ``Support`` and ``Lability`` (the largest lability):

    >>> miner.save("stablePeriodicFrequentPatterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (5, 3)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup``, ``maxPer`` and ``maxLa`` and writes
    the patterns to ``outputFile``; the optional ``sep`` is the separator of a line:

    .. code-block:: console

       $ python -m PAMI.stablePeriodicFrequentPattern.basic.SPPEclat inputFile outputFile minSup maxPer maxLa [sep]
    """
    _iFile = " "
    _oFile = " "
    _minSup = str()
    _maxPer = str()
    _maxLa = float()
    _sep = " "
    _last = int()
    _startTime = float()
    _endTime = float()
    _memoryUSS = float()
    _memoryRSS = float()

    @_renamedParameters('maxLA')
    def __init__(self, iFile, minSup, maxPer,maxLa, sep='\t'):
        self._SPPList = {}
        self._itemList = []
        self._finalPatterns = {}
        self._tsList = {}
        self._Database = []
        super().__init__(iFile, minSup, maxPer, maxLa, sep)
        self._iFile = iFile
        self._minSup = minSup
        self._maxPer = maxPer
        self._maxLa = maxLa
        self._minSupInput, self._maxPerInput, self._maxLaInput = minSup, maxPer, maxLa
        self._sep = sep

    def _creatingItemsets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, (str, _ab._pd.DataFrame)):
            if isinstance(self._iFile, str) and _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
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
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                self._Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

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
                value = (len(self._Database) * value)
            else:
                value = int(value)
        return value

    def _createSPPList(self):
        """
        To find the stable periodic-frequent items and to mine the longer patterns from them.

        Every line of the database is one transaction: the support of a pattern is its number of transactions and
        its timestamps are taken with repetition (two transactions at one timestamp give a period of 0). The
        transactions are numbered in the order of their timestamps, so that the list of the transaction numbers of
        a pattern, kept in increasing order, gives its timestamps in increasing order.
        """
        self._SPPList = {}
        rows = sorted(((int(transaction[0]), transaction[1:]) for transaction in self._Database), key=lambda x: x[0])
        self._times = [ts for ts, _ in rows]
        self._last = self._times[-1] if self._times else 0
        tidList = {}
        for tid, (ts, items) in enumerate(rows):
            for item in dict.fromkeys(items):
                tidList.setdefault(item, []).append(tid)
        for item, tids in tidList.items():
            if len(tids) >= self._minSup:
                la = self._calculateLa(tids)
                if la <= self._maxLa:
                    self._SPPList[item] = [len(tids), la]
        items = sorted(self._SPPList, key=lambda x: self._SPPList[x][0], reverse=True)
        self._Generation([], [(item, tidList[item]) for item in items])

    def _Generation(self, prefix, candidates):
        """
        To generate the patterns using depth-first search over equivalence classes.

        :param prefix: items of the current prefix
        :param candidates: list of (item, transaction numbers of prefix + item) of the stable periodic-frequent
                           extensions of the prefix
        """
        for i, (item, tids) in enumerate(candidates):
            pattern = prefix + [item]
            self._recordCandidate(frozenset(pattern))
            self._finalPatterns['\t'.join(pattern)] = [len(tids), self._calculateLa(tids)]
            extensions = []
            for other, otherTids in candidates[i + 1:]:
                otherSet = set(otherTids)
                common = [t for t in tids if t in otherSet]
                if len(common) >= self._minSup and self._calculateLa(common) <= self._maxLa:
                    extensions.append((other, common))
                else:
                    self._recordCandidate(frozenset(pattern + [other]))
            if extensions:
                self._Generation(pattern, extensions)

    def _calculateLa(self, tids):
        """
        To calculate the largest lability of a pattern from its transaction numbers (in increasing order)
        """
        times = self._times
        previous = 0
        la = 0
        maxla = 0
        for tid in tids:
            ts = times[tid]
            la = max(0, la + ts - previous - self._maxPer)
            if la > maxla:
                maxla = la
            previous = ts
        la = max(0, la + self._last - previous - self._maxPer)
        return max(maxla, la)

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):
        """Mine the complete set of stable periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of stable periodic-frequent patterns from the input database.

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
        self._creatingItemsets()
        self._minSup = self._convert(self._minSupInput)
        self._maxPer = self._convert(self._maxPerInput)
        self._maxLa = self._convert(self._maxLaInput)
        self._finalPatterns = {}
        self._createSPPList()
        self._times = []
        self._endTime = _ab._time.time()
        self._memoryUSS = float()
        self._memoryRSS = float()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Stable Periodic Frequent patterns were generated successfully using SPPEclat algorithm ")


    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """
        return self._endTime - self._startTime

    def getPatterns(self):
        """Return the stable periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the support and the largest lability of the pattern as a list (list of int).
        """
        return self._finalPatterns

    def getMemoryUSS(self):
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """

        return self._memoryUSS

    def save(self, outFile, fileFormat="csv"):
        """Write the stable periodic-frequent patterns to a file.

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
                s1 = x.strip() + ":" + str(y[0]) + ":" + str(y[1])
                writer.write("%s \n" % s1)

    def getPatternsAsDataFrame(self):
        """Return the stable periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Support``, ``Lability``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Lability`` (int) -- largest lability of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b[0], b[1]])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Lability'])
        return dataFrame

    def getMemoryRSS(self):
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """

        return self._memoryRSS

    def printResults(self):
        """Print the number of stable periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Stable Periodic  Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())

if __name__ == "__main__":
    if len(_ab._sys.argv) in (6, 7):
        _ap = SPPEclat(_ab._sys.argv[1], *_ab._sys.argv[3:])
        _ap.mine()
        print("Total number of Stable Periodic Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.stablePeriodicFrequentPattern.basic.SPPEclat inputFile outputFile minSup maxPer maxLa [sep]")
        _ab._sys.exit(1)
