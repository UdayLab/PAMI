"""LPPMBreadth: local periodic pattern mining in temporal databases.

The algorithm is implemented by the class :class:`LPPMBreadth`.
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

from PAMI.localPeriodicPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
import pandas as pd
from deprecated import deprecated


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


def _rowsOfBits(bits: int) -> List[int]:
    """
    Row indexes, in increasing order, of the set bits of a bit vector (bit r stands for row r of the database).
    """
    s = bin(bits)[:1:-1]
    rows = []
    i = s.find('1')
    while i != -1:
        rows.append(i)
        i = s.find('1', i + 1)
    return rows


def _bitsOfRows(rows: List[int], size: int) -> int:
    """
    Bit vector of a list of row indexes.
    """
    vector = bytearray((size + 7) // 8)
    for r in rows:
        vector[r >> 3] |= 1 << (r & 7)
    return int.from_bytes(bytes(vector), 'little')


def _periodicTimeIntervals(stamps: List[int], tsMax: int, maxPer: float, maxSoPer: float, minDur: float) -> Set[Tuple[int, int]]:
    """
    Periodic time-intervals (PTL) of a pattern from its timestamps (Fournier-Viger et al., Information Sciences 2020).

    stamps are the timestamps of the transactions that contain the pattern, in increasing order and with repetition
    (two transactions with the same timestamp give a period of 0). An interval opens at ts_{k-1} when the period
    ts_k - ts_{k-1} is at most maxPer; while it is open the spillover is soPer = max(0, soPer + per - maxPer). When
    soPer exceeds maxSoPer, the interval closes at the last occurrence before that period. The period from the last
    occurrence to the last timestamp of the database (tsMax) is processed the same way, and an interval that is
    still open after it ends at tsMax. An interval is kept if its end minus its start is at least minDur; the
    reported end is the end used for this duration test.

    As in the earlier PAMI implementations, soPer is set to maxSoPer when an interval opens (before the opening
    period is added), so the spillover a pattern can absorb is built up by periods shorter than maxPer.
    """
    PTL = set()
    if not stamps:
        return PTL
    start = None
    soPer = 0
    tsPre = stamps[0]
    for ts in stamps[1:]:
        per = ts - tsPre
        if start is None:
            if per > maxPer:
                tsPre = ts
                continue
            start = tsPre
            soPer = maxSoPer
        soPer = max(0, soPer + per - maxPer)
        if soPer > maxSoPer:
            if tsPre - start >= minDur:
                PTL.add((start, tsPre))
            start = None
        tsPre = ts
    if start is not None:
        soPer = max(0, soPer + tsMax - tsPre - maxPer)
        if soPer > maxSoPer:
            if tsPre - start >= minDur:
                PTL.add((start, tsPre))
        elif tsMax - start >= minDur:
            PTL.add((start, tsMax))
    return PTL


def _patternItems(pattern: Union[Tuple[str, ...], str]) -> List[str]:
    """
    Items of a pattern key (a single item is stored as a string, an itemset as a tuple).
    """
    return [pattern] if isinstance(pattern, str) else list(pattern)


class LPPMBreadth(CandidatePatternsMixin, _ab._localPeriodicPatterns):

    r"""Local periodic pattern mining with the LPPM-breadth algorithm.

    LPPM-breadth [1]_ discovers the complete set of local periodic patterns in a temporal database: the patterns
    that are periodic and continuous in some time-intervals of the database whose lengths are not fixed in advance.
    It stores the rows of each pattern as a bit vector and explores the patterns by a breadth-first (level-wise)
    search, which generates all the patterns of one length before any longer pattern.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame with the columns ``TS`` (int timestamps)
        and ``Transactions`` (lists of items). In a text file every line is one transaction,
        ``timestamp<sep>item<sep>item...``, with an integer timestamp; several lines may share a timestamp. Lines
        need not be sorted by timestamp. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx)
        is detected from its extension; any other extension is read as text.
    maxPer : int, float or str
        Maximum period (maxPer), in units of the timestamps. An int is used as it is, and a float is multiplied by
        the number of transactions (lines) of the database, not by the largest timestamp. A str is read as a float
        if it contains a decimal point and as an int otherwise.
    maxSoPer : int, float or str
        Maximum spillover period (maxSoPer), in units of the timestamps. An int is used as it is, and a float is
        multiplied by the number of transactions (lines) of the database, not by the largest timestamp. A str is
        read as a float if it contains a decimal point and as an int otherwise.
    minDur : int, float or str
        Minimum duration of a periodic time-interval (minDur), in units of the timestamps. An int is used as it is,
        and a float is multiplied by the number of transactions (lines) of the database, not by the largest
        timestamp. A str is read as a float if it contains a decimal point and as an int otherwise.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("LPPMBreadth", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``maxSoPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``minDur``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    LPPMDepth : The same search in depth-first order.
    LPPGrowth : Pattern growth over a prefix tree.

    Notes
    -----
    Let :math:`I` be a set of items. A temporal database :math:`TDB` is a list of transactions
    :math:`t_k = (ts_k, Y_k)`, where :math:`ts_k` is an integer timestamp and :math:`Y_k \subseteq I`; several
    transactions may share a timestamp. The ts-list :math:`TS^X = (ts^X_1, \ldots, ts^X_m)` of a pattern
    :math:`X \subseteq I` is the list of the timestamps of the transactions that contain :math:`X`, in increasing
    order and with repetition, and the support of :math:`X` is :math:`sup(X) = m`. The period between two
    consecutive occurrences is :math:`per_k = ts^X_k - ts^X_{k-1}`, and the spillover of :math:`X` grows by the
    excess of every period over the user-specified maximum period:
    :math:`soPer_k = \max(0, soPer_{k-1} + per_k - maxPer)`. A periodic time-interval of :math:`X` is a maximal
    interval :math:`[ts_s, ts_e]` in which the spillover never exceeds the maximum spillover period maxSoPer and
    whose duration :math:`ts_e - ts_s` is at least minDur. :math:`X` is a local periodic pattern if its list of
    periodic time-intervals (PTL) is not empty. Unlike the periodic-frequent model, which requires periodicity over
    the whole database, the local model finds the intervals of variable length in which a pattern is periodic.

    An interval opens at :math:`ts^X_{k-1}` when :math:`per_k \leq maxPer`, and closes at the last occurrence before
    the period that makes the spillover exceed maxSoPer; the period from the last occurrence to the last timestamp
    of the database is processed in the same way, and an interval that is still open ends at that last timestamp. As
    in the earlier PAMI implementations, the spillover is set to maxSoPer (not 0) when an interval opens, so that
    the spillover a pattern can absorb is built up by periods shorter than maxPer.

    The running example of the temporal families is the five transactions of the frequent-pattern miners with the
    timestamps 1, 2, 3, 5 and 6, so that timestamp 4 is empty. With maxPer = 2, maxSoPer = 1 and minDur = 3, bread
    (timestamps 1, 2, 3, 5, 6) is periodic from 1 to 6, and jam (timestamp 5 only) has no periodic time-interval.

    The bit vector of a pattern has bit *r* set if row *r* of the database, in timestamp order, contains the
    pattern. The patterns of length :math:`k + 1` that share a prefix of length :math:`k` form an equivalence class.
    A candidate is a pattern whose bit vector the algorithm computes in order to test it.

    The complete program was written by So Nakamura under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    LPPM-breadth explores the itemset lattice level by level, with the rows of every pattern stored as a bit vector,
    so that the rows of an extension are obtained by one bitwise AND. The algorithm has the following steps.

    1. *Ts-lists of the items.* The transactions are sorted by timestamp, one scan records the rows that contain
       every item, and the PTL of every item is computed from its ts-list by one pass over its periods, in which the
       spillover is updated as defined in the Notes. The items with a non-empty PTL are output, encoded as bit
       vectors and sorted by name; they form the equivalence class of the empty prefix.
    2. *Extension within a class.* For every member :math:`P \cup \{x\}` of the class of a prefix :math:`P` and
       every later member :math:`P \cup \{y\}`, the candidate :math:`P \cup \{x, y\}` is tested: its bit vector is
       the AND of the vectors of the two members, the timestamps of its set bits form its ts-list, and its PTL is
       computed. A candidate with a non-empty PTL is output and joins the class of :math:`P \cup \{x\}`.
    3. *Level-wise search.* The classes of length :math:`k + 1` that have at least two members form the next level,
       and every class of a level is extended before any class of the next level, so that all the patterns of one
       length are generated before any longer pattern. A class with one member is not kept, since no pair of its
       members can be joined.
    4. *Termination.* The search stops when a level contains no class with two or more members. The method
       :meth:`getPatterns` returns every pattern found with its PTL.

    *Pruning.* Only local periodic patterns are extended, as in [1]_. If :math:`X \subseteq Y`, then :math:`TS^Y` is
    a sub-list of :math:`TS^X`, so that every period of :math:`Y` is a sum of consecutive periods of :math:`X`;
    since splitting a period never increases the spillover, the spillover of :math:`X` is bounded by that of
    :math:`Y`, which is the basis of the anti-monotonicity used by [1]_ to discard the supersets of a pattern that
    has no periodic time-interval. An empty AND is discarded without computing a PTL.

    *Invariant.* Every class of a level holds only local periodic patterns of the same length that share their
    prefix, each with the bit vector of its rows, and all of them are generated before the next level is formed.

    *Running example* (the database of the Examples, maxPer = 2, maxSoPer = 1, minDur = 3). The PTLs of the items
    are bread {(1, 6)}, butter {(2, 6)} and milk {(1, 6)}, whereas jam has none and is removed; the rows are bread
    {0, 1, 2, 3, 4}, butter {1, 2, 4} and milk {0, 1, 3, 4}. In the class of the empty prefix, the AND of bread and
    butter gives the rows {1, 2, 4}, that is, the timestamps 2, 3 and 6 and the PTL {(2, 6)}; bread and milk give
    the PTL {(1, 6)}; butter and milk give the rows {1, 4}, whose timestamps 2 and 6 have a period of 4 > maxPer, so
    that (butter, milk) is not local periodic. At the second level, the class of bread, {(bread, butter), (bread,
    milk)}, yields the candidate (bread, butter, milk) with the rows {1, 4}, which is likewise not local periodic.
    The candidates are the four items, the three pairs and the triple (bread, butter, milk), so
    :meth:`getNumberOfCandidates` returns 8, and five local periodic patterns are found.

    References
    ----------
    .. [1] P. Fournier-Viger, P. Yang, R. U. Kiran, S. Ventura and J. M. Luna, "Mining local periodic patterns in a
       discrete sequence," *Information Sciences*, vol. 544, pp. 519-548, 2021.
       https://doi.org/10.1016/j.ins.2020.09.044

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 5, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.localPeriodicPattern.basic.LPPMBreadth import LPPMBreadth
    >>> miner = LPPMBreadth(db, maxPer=2, maxSoPer=1, minDur=3)
    >>> miner.mine()
    >>> def items(p):
    ...     return [p] if isinstance(p, str) else list(p)
    >>> for pattern, ptl in sorted(miner.getPatterns().items(), key=lambda e: (len(items(e[0])), items(e[0]))):
    ...     print(" ".join(items(pattern)), sorted(ptl))
    bread [(1, 6)]
    butter [(2, 6)]
    milk [(1, 6)]
    bread butter [(2, 6)]
    bread milk [(1, 6)]

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns`` and
    ``PTL``:

    >>> miner.save("localPeriodicPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (5, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``maxPer``, ``maxSoPer`` and ``minDur`` and
    writes the patterns to ``outputFile``; the database must be tab-separated, since the command line takes no
    separator:

    .. code-block:: console

       $ python -m PAMI.localPeriodicPattern.basic.LPPMBreadth inputFile outputFile maxPer maxSoPer minDur [sep]
    """

    _localPeriodicPatterns__iFile = ' '
    _localPeriodicPatterns__oFile = ' '
    _localPeriodicPatterns__maxPer = str()
    _localPeriodicPatterns__maxSoPer = str()
    _localPeriodicPatterns__minDur = str()
    __tsMax = 0
    _localPeriodicPatterns__startTime = float()
    _localPeriodicPatterns__endTime = float()
    _localPeriodicPatterns__memoryUSS = float()
    _localPeriodicPatterns__memoryRSS = float()
    _localPeriodicPatterns__finalPatterns = {}
    __times = []
    _localPeriodicPatterns__sep = ' '
    __Database = []

    def __creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self.__Database = []
        if isinstance(self._localPeriodicPatterns__iFile, str) and _ab._validators.url(self._localPeriodicPatterns__iFile):
            data = _dbIO.openUrl(self._localPeriodicPatterns__iFile, self._localPeriodicPatterns__sep)
            for line in data:
                line.strip()
                line = line.decode("utf-8")
                temp = [i.rstrip() for i in line.split(self._localPeriodicPatterns__sep)]
                temp = [x for x in temp if x]
                self.__Database.append(temp)
        else:
            try:
                _dbIO.checkColumns(self._localPeriodicPatterns__iFile, type(self).__name__, 'temporal', cells=True)
                with _dbIO.openDatabase(self._localPeriodicPatterns__iFile, self._localPeriodicPatterns__sep) as f:
                    for line in f:
                        line.strip()
                        temp = [i.rstrip() for i in line.split(self._localPeriodicPatterns__sep)]
                        temp = [x for x in temp if x]
                        self.__Database.append(temp)
            except FileNotFoundError as error:
                raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def __init__(self, iFile: Any, maxPer: Union[int, float, str], maxSoPer: Union[int, float, str],
                 minDur: Union[int, float, str], sep: str = '\t') -> None:
        super().__init__(iFile, maxPer, maxSoPer, minDur, sep)
        # the user inputs are kept so that every run converts them afresh
        self._maxPerInput = maxPer
        self._maxSoPerInput = maxSoPer
        self._minDurInput = minDur

    def __convert(self, value: Union[int, float, str]) -> Union[int, float]:
        """
        Converts a user-specified threshold: an int is a count (of time units), a float a fraction of the number of
        transactions in the database.

        :param value: user specified threshold
        :type value: int or float or str
        :return: converted value
        :rtype: int or float
        """
        if type(value) is str:
            value = float(value) if '.' in value else int(value)
        if type(value) is float:
            value = len(self.__times) * value
        return value

    def __createTimeline(self) -> Dict[str, List[int]]:
        """
        Reads the timestamp of every transaction (rows are ordered by timestamp, a timestamp may repeat), the last
        timestamp of the database (tsMax), the converted thresholds, and the rows that contain each item.

        :return: the row indexes of each item
        :rtype: dict
        """
        rows = []
        for line in self.__Database:
            if line:
                rows.append((int(line[0]), line[1:]))
        rows.sort(key=lambda row: row[0])
        self.__times = [ts for ts, _ in rows]
        self.__tsMax = self.__times[-1] if self.__times else 0
        self._localPeriodicPatterns__maxPer = self.__convert(getattr(self, '_maxPerInput', self._localPeriodicPatterns__maxPer))
        self._localPeriodicPatterns__maxSoPer = self.__convert(getattr(self, '_maxSoPerInput', self._localPeriodicPatterns__maxSoPer))
        self._localPeriodicPatterns__minDur = self.__convert(getattr(self, '_minDurInput', self._localPeriodicPatterns__minDur))
        itemRows = {}
        for r, (_, items) in enumerate(rows):
            for item in items:
                tids = itemRows.setdefault(item, [])
                if not tids or tids[-1] != r:
                    tids.append(r)
        return itemRows

    def __calculatePTL(self, rows: List[int]) -> Set[Tuple[int, int]]:
        """
        Periodic time-intervals of a pattern from the (increasing) row indexes of the transactions that contain it.

        :param rows: row indexes
        :type rows: list
        :return: PTL
        :rtype: set
        """
        times = self.__times
        return _periodicTimeIntervals([times[r] for r in rows], self.__tsMax, self._localPeriodicPatterns__maxPer,
                                      self._localPeriodicPatterns__maxSoPer, self._localPeriodicPatterns__minDur)

    def __search(self, itemRows: Dict[str, List[int]]) -> None:
        """
        Finds the local periodic items and grows them into itemsets by intersecting bit vectors of rows
        (bit r stands for row r, whose timestamp is looked up to compute the periodic time-intervals).

        :param itemRows: row indexes of each item
        :type itemRows: dict
        """
        self._recordCandidates((item,) for item in itemRows)
        size = len(self.__times)
        members = []
        for item in sorted(itemRows):
            PTL = self.__calculatePTL(itemRows[item])
            if PTL:
                self._localPeriodicPatterns__finalPatterns[item] = PTL
                members.append((item, _bitsOfRows(itemRows[item], size)))
        if len(members) > 1:
            self.__LPPMBreadthSearch((), members)

    def __extend(self, pattern: Tuple[str, ...], bits: int, others: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
        """
        Extends a local periodic pattern by each of the later items of its equivalence class.

        :param pattern: local periodic pattern
        :param bits: bit vector of the rows that contain the pattern
        :param others: (item, bit vector of the rows of the prefix of pattern and the item) for the later items
        :return: (item, bit vector) of the items whose extension is a local periodic pattern
        """
        extensions = []
        for item, other in others:
            candidate = pattern + (item,)
            self._recordCandidate(candidate)
            both = bits & other
            if not both:
                continue
            PTL = self.__calculatePTL(_rowsOfBits(both))
            if PTL:
                self._localPeriodicPatterns__finalPatterns[candidate] = PTL
                extensions.append((item, both))
        return extensions

    def __LPPMBreadthSearch(self, prefix: Tuple[str, ...], members: List[Tuple[str, int]]) -> None:
        """
        Breadth-first search: mines the local periodic patterns level by level; the (k+1)-patterns of every
        equivalence class (patterns sharing a (k-1)-prefix) are generated before any (k+2)-pattern.

        :param prefix: local periodic pattern (empty at the start)
        :param members: (item, bit vector of the rows of prefix and the item) for each item whose extension of prefix
            is a local periodic pattern, in a fixed order
        """
        level = [(prefix, members)]
        while level:
            nextLevel = []
            for prefix, members in level:
                for i, (item, bits) in enumerate(members):
                    pattern = prefix + (item,)
                    extensions = self.__extend(pattern, bits, members[i + 1:])
                    if len(extensions) > 1:
                        nextLevel.append((pattern, extensions))
            level = nextLevel

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of local periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of local periodic patterns from the input database.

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
        self._localPeriodicPatterns__startTime = _ab._time.time()
        self._localPeriodicPatterns__finalPatterns = {}
        self.__creatingItemSets()
        itemRows = self.__createTimeline()
        self.__search(itemRows)
        self._localPeriodicPatterns__endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._localPeriodicPatterns__memoryUSS = process.memory_full_info().uss
        self._localPeriodicPatterns__memoryRSS = process.memory_info().rss

    def getMemoryUSS(self) -> float:
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """

        return self._localPeriodicPatterns__memoryUSS

    def getMemoryRSS(self) -> float:
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """

        return self._localPeriodicPatterns__memoryRSS

    def getRuntime(self) -> float:
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self._localPeriodicPatterns__endTime - self._localPeriodicPatterns__startTime

    def getPatternsAsDataFrame(self) -> pd.DataFrame:
        """Return the local periodic patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``PTL``:

            * ``PTL`` (set of tuple of int) -- periodic time-intervals ``(start, end)`` of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._localPeriodicPatterns__finalPatterns.items():
            data.append([' '.join(_patternItems(a)), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'PTL'])
        return dataFrame

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the local periodic patterns to a file.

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
        self._localPeriodicPatterns__oFile = outFile
        with open(self._localPeriodicPatterns__oFile, 'w+') as writer:
            for x, y in self._localPeriodicPatterns__finalPatterns.items():
                pat = '\t'.join(_patternItems(x)) + '\t:'
                for i in sorted(y):
                    pat = pat + str(i) + '\t'
                patternsAndPTL = pat.strip()
                writer.write("%s \n" % patternsAndPTL)

    def getPatterns(self) -> Dict[Union[Tuple[str, ...], str], Set[Tuple[int, int]]]:
        """Return the local periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str or tuple of str, a single item is a str and a longer pattern a tuple of its items) to the set of the periodic time-intervals ``(start, end)`` of the pattern (set of tuple of int).
        """
        return self._localPeriodicPatterns__finalPatterns

    def printResults(self) -> None:
        """Print the number of local periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Local Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    if len(_ab._sys.argv) in (6, 7):
        _ap = LPPMBreadth(_ab._sys.argv[1], *_ab._sys.argv[3:])
        _ap.mine()
        print("Total number of Local Periodic Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.localPeriodicPattern.basic.LPPMBreadth inputFile outputFile maxPer maxSoPer minDur [sep]")
        _ab._sys.exit(1)
