"""PFPMC: periodic-frequent pattern mining in temporal databases.

The algorithm is implemented by the class :class:`PFPMC`.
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
from itertools import groupby as _groupby
from operator import itemgetter as _itemgetter
from PAMI.periodicFrequentPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class PFPMC(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Periodic-frequent pattern mining with the PFPMC algorithm over diffsets.

    PFPMC discovers the complete set of periodic-frequent patterns [1]_ in a temporal database by an ECLAT-style
    level-wise search in which every pattern is reported with its diffset [2]_, the timestamps of the transactions
    that do not contain it. The support and the periodicity are computed from the transaction set of the pattern,
    which is the intersection of the sets of the two patterns that are joined.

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
        the items joined by a tab.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("PFPMC", ...)``, which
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
    PFECLAT : The same search that reports timestamp lists.
    PFPGrowth : Pattern growth over a PF-tree.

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

    The tid-set of a pattern :math:`X` is the set of the rows of :math:`TDB` that contain :math:`X`, and its
    diffset is the set of the timestamps of the rows that do not contain it. The value of a pattern in
    :meth:`getPatterns` is ``[support, periodicity, diffset]``, where the diffset is taken with respect to all
    transactions of the database. The old docstring gives no publication of PFPMC; the references are the model
    of periodic-frequent patterns and the diffset technique.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    PFPMC enumerates the candidates level by level, joining two patterns of a level that share all items but the
    last, and computes the support and the periodicity of each candidate from the intersection of the tid-sets of
    the two patterns. The algorithm has the following steps.

    1. *Tid-sets of the items.* One scan builds the tid-set of every item; every item is a candidate. The items
       with at least minSup rows and periodicity at most maxPer are output, in the order of their first
       occurrence in the database, together with their diffsets.
    2. *Join of a level.* Two patterns of a level are joined when their keys, split on the tab, agree except for
       the last item. The tid-set of the candidate is the intersection of the two tid-sets; a candidate below
       minSup is rejected at once, and otherwise its periodicity is computed with early termination, the scan of
       its periods stopping at the first period above maxPer. A candidate that passes both tests is output, with
       its diffset, and placed in the next level. Since support and periodicity are anti-monotone, no superset of
       a rejected candidate can be periodic-frequent, so that it is not extended.
    3. *Termination.* The next level is mined recursively and the search stops at an empty level.

    In contrast to the diffset technique of [2]_, the code does not compute the support from the diffsets: it
    intersects the (usually smaller) tid-sets and derives the diffset only for the patterns that are output, as
    the complement of the tid-set.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2). The first scan gives bread
    (support 5, periodicity 2, diffset :math:`\emptyset`) and milk (4, 2, {3}); butter (support 3) fails maxPer,
    since its period from timestamp 3 to 6 is 3, and jam (support 1) fails minSup. The only join, (bread, milk), has the
    tid-set of the timestamps {1, 2, 4, 6}, support 4, periodicity 2 and diffset {3}, after which the next level
    has a single pattern and the search stops. :meth:`getNumberOfCandidates` returns 5 (four items and one join).

    References
    ----------
    .. [1] S. K. Tanbeer, C. F. Ahmed, B.-S. Jeong and Y.-K. Lee, "Discovering periodic-frequent patterns in
       transactional databases," in *Proc. PAKDD*, LNCS, 2009, pp. 242-253.
       https://doi.org/10.1007/978-3-642-01307-2_24
    .. [2] M. J. Zaki and K. Gouda, "Fast vertical mining using diffsets," in *Proc. ACM SIGKDD*, 2003,
       pp. 326-335. https://doi.org/10.1145/956750.956788

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.periodicFrequentPattern.basic.PFPMC import PFPMC
    >>> miner = PFPMC(db, minSup=3, maxPer=2)
    >>> miner.mine()
    Periodic-Frequent patterns were generated successfully using PFPDiffset ECLAT algorithm
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread' [5, 2, set()]
    'bread\tmilk' [4, 2, {3}]
    'milk' [4, 2, {3}]

    Bread occurs in every transaction, so its diffset is empty; milk is missing only at timestamp 3.

    >>> miner.getPatternsAsDataFrame().shape
    (3, 3)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.periodicFrequentPattern.basic.PFPMC inputFile outputFile minSup maxPer [sep]
    """

    _iFile = " "
    _oFile = " "
    _sep = " "
    _dbSize = None
    _Database = None
    _minSup = str()
    _maxPer = str()
    _startTime = None
    _endTime = None
    _lastTid = int()
    _memoryUSS = float()
    _memoryRSS = float()

    # def _getPeriodic(self, tids: set) -> int:
    #     """
    #     To get  Periodic frequent patterns
    #
    #     :param tids: represents the timestamp of a transaction
    #     :type tids: set
    #     :return: None
    #     """
    #     tids = list(tids)
    #     tids.sort()
    #     temp = self._maxPer + 1
    #     diffs = []
    #     if self._lastTid in tids:
    #         tids.remove(self._lastTid)
    #     for k, g in _groupby(enumerate(tids), lambda ix: ix[0] - ix[1]):
    #         diffs.append(len(list(map(_itemgetter(1), g))))
    #     if len(diffs) < 1:
    #         return temp
    #     return max(diffs) + 1

    # def _getPeriodic(self, tids: set):
    #
    #     tids = list(tids)
    #     tids.sort()
    #     temp = self._maxPer + 1
    #     if self._lastTid in tids:
    #         tids.remove(self._lastTid)
    #     diffs = []
    #     # find the longest consecutive period
    #
    #     count = 0
    #     for i in range(len(tids) - 1):
    #         if tids[i + 1] == tids[i] + 1:
    #             count += 1
    #         else:
    #             diffs.append(count)
    #             count = 0
    #     if len(diffs) < 1:
    #         return temp
    #     return max(diffs) + 1

    def __init__(self, iFile, minSup, maxPer, sep='\t'):
        self._tidSet = set()
        self._finalPatterns = {}
        super().__init__(iFile, minSup, maxPer, sep)

    def _getPeriodic(self, tids: set):
        """
        Periodicity of a pattern from the rows (transactions) in which it occurs: the largest of its first timestamp,
        the gaps between its consecutive timestamps (0 for rows sharing a timestamp) and the gap from its last
        timestamp to the last timestamp of the database. Returns maxPer + 1 as soon as a gap exceeds maxPer.
        """
        if not tids:
            return self._lastTid
        tids = sorted(self._stamps[r] for r in tids)
        temp = self._maxPer + 1
        period = tids[0]
        if period > self._maxPer:
            return temp
        for i in range(len(tids) - 1):
            per = tids[i + 1] - tids[i]
            if per > period:
                period = per
                if period > self._maxPer:
                    return temp
        period = max(period, self._lastTid - tids[-1])
        if period > self._maxPer:
            return temp
        return period

    def _convert(self, value, size=None) -> float:
        """
        To convert the given user specified value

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

    def _creatingOneItemSets(self) -> list:
        """
        Storing the complete transactions of the database/input file in a database variable
        :return: list
        """
        #plist = []
        Database = []
        # a dataframe is read as the lines of a file by _dbIO.openDatabase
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
        #tid = 0
        self._tidSet = set()
        self._tids = {}  # {key: pattern, value: set of tids}; the diffset of a pattern is its complement in _tidSet
        itemsets = {}  # {key: item, value: list of tids}
        #periodicHelper = {}  # {key: item, value: [period, last_tid]}
        # every row is one transaction: tid-sets hold row indexes, so rows sharing a timestamp stay distinct
        # transactions, support counts rows and the timestamps of a pattern keep their repetitions
        self._stamps = []
        for row, line in enumerate(Database):
            self._stamps.append(int(line[0]))
            self._tidSet.add(row)
            for item in line[1:]:
                if item in itemsets:
                    itemsets[item].add(row)
                else:
                    itemsets[item] = {row}

        self._lno = max(self._stamps, default=0)

        self._dbSize = len(Database)
        self._lastTid = self._lno
        self._minSup = self._convert(self._minSupInput)
        self._maxPer = self._convert(self._maxPerInput, self._lno)
        del Database
        candidates = []
        self._recordCandidates((item,) for item in itemsets)
        for item, tids in itemsets.items():
            sup = len(tids)
            if sup < self._minSup:
                continue
            per = self._getPeriodic(tids)
            if per <= self._maxPer:
                diff = {self._stamps[r] for r in self._tidSet.difference(tids)}
                candidates.append(item)
                self._finalPatterns[item] = [sup, per, diff]
                self._tids[item] = tids
        return candidates

    def _generateDiffsetEclat(self, candidates: list) -> None:
        new_freqList = []
        for i in range(0, len(candidates)):
            item1 = candidates[i]
            i1_list = item1.split("\t")
            for j in range(i + 1, len(candidates)):
                item2 = candidates[j]
                i2_list = item2.split("\t")
                if i1_list[:-1] == i2_list[:-1]:
                    self._recordCandidate(tuple(i1_list + [i2_list[-1]]))
                    # diff(item1) | diff(item2) is the complement of tids(item1) & tids(item2); joining the
                    # (small) tidsets avoids building a near-database-sized diffset for every candidate
                    tids = self._tids[item1] & self._tids[item2]
                    union_supp = len(tids)
                    if union_supp < self._minSup:
                        continue
                    period = self._getPeriodic(tids)
                    if period <= self._maxPer:
                        union_DiffSet = {self._stamps[r] for r in self._tidSet.difference(tids)}
                        newKey = item1 + "\t" + i2_list[-1]
                        self._finalPatterns[newKey] = [union_supp, period, union_DiffSet]
                        self._tids[newKey] = tids
                        new_freqList.append(newKey)
                else:
                    break

        if len(new_freqList) > 0:
            self._generateDiffsetEclat(new_freqList)

    def mine(self) -> None:
        """Mine the complete set of periodic-frequent patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.


        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        # print(f"Optimized {type(self).__name__}")
        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        self._finalPatterns = {}
        frequentSets = self._creatingOneItemSets()
        self._generateDiffsetEclat(frequentSets)
        self._tids = {}
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryRSS = float()
        self._memoryUSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Periodic-Frequent patterns were generated successfully using PFPDiffset ECLAT algorithm ")

    def startMine(self) -> None:
        """Mine the complete set of periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()
        # # print(f"Optimized {type(self).__name__}")
        # self._startTime = _ab._time.time()
        # self._finalPatterns = {}
        # frequentSets = self._creatingOneItemSets()
        # self._generateDiffsetEclat(frequentSets)
        # self._endTime = _ab._time.time()
        # process = _ab._psutil.Process(_ab._os.getpid())
        # self._memoryRSS = float()
        # self._memoryUSS = float()
        # self._memoryUSS = process.memory_full_info().uss
        # self._memoryRSS = process.memory_info().rss
        # print("Periodic-Frequent patterns were generated successfully using PFPDiffset ECLAT algorithm ")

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

    def getPatternsAsDataFrame(self) -> _ab._pd.DataFrame:
        """Return the periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the key of :meth:`getPatterns`) and ``Support``, ``Periodicity``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Periodicity`` (int) -- largest period of the pattern
        """

        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a, b[0], b[1]])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])
        return dataframe

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the periodic-frequent patterns to a file.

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
            s1 = x + ":" + str(y[0]) + ":" + str(y[1])
            #s1 = x.replace(' ', '\t') + ":" + str(y[0]) + ":" + str(y[1])
            writer.write("%s \n" % s1)

    def getPatterns(self) -> dict:
        """Return the periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the list ``[support, periodicity, diffset]``, where ``diffset`` is the set of timestamps of the transactions that do not contain the pattern (list of int, int and set of int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = PFPMC(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = PFPMC(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.periodicFrequentPattern.basic.PFPMC inputFile outputFile minSup maxPer [sep]")
        _ab._sys.exit(1)
