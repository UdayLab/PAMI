"""PFECLAT: periodic-frequent pattern mining in temporal databases.

The algorithm is implemented by the class :class:`PFECLAT`.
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
import numpy as np

from PAMI.periodicFrequentPattern.basic import abstract as _ab


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class PFECLAT(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Periodic-frequent pattern mining with the PF-ECLAT algorithm.

    PF-ECLAT [1]_ discovers the complete set of periodic-frequent patterns in a temporal database by an ECLAT-style
    search over the vertical (columnar) layout of the database, in which each pattern is stored with the set of
    transactions that contain it. The transaction set of an extension is the intersection of the sets of two
    patterns with the same prefix, from which its support and periodicity are computed without rescanning the
    database.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("PFECLAT", ...)``, which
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
    PFPMC : The same search over diffsets.
    PFPGrowth : Pattern growth over a PF-tree.
    gPFMinerBit : The same search over bit vectors on a GPU.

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

    The tid-set of a pattern :math:`X` is the set of the rows (transactions) of :math:`TDB` that contain
    :math:`X`, so that :math:`sup(X)` is its size and :math:`TS^X` the sorted timestamps of its rows; two rows
    with the same timestamp remain distinct transactions. Besides the support and the periodicity, the value of
    a pattern in :meth:`getPatterns` contains the set of timestamps of the transactions that contain it; the data
    frame and the saved file contain only the support and the periodicity.

    The program was written by P. Likhitha and revised by Tarun Sreepada under the supervision of Professor Rage
    Uday Kiran.

    How it works
    ------------
    PF-ECLAT computes the support and the periodicity of a candidate from the intersection of the tid-sets of the
    two patterns that generate it, so that the database is scanned only once. The implementation enumerates the
    candidates level by level (breadth-first) rather than depth-first. The algorithm has the following steps.

    1. *Tid-sets of the items.* One scan builds the tid-set of every item. Every item is a candidate; the items
       with fewer than minSup rows are removed and the others are sorted in descending order of support.
    2. *Periodic-frequent items.* The periodicity of every remaining item is computed from the timestamps of its
       rows, and the items whose periodicity is at most maxPer form the first level and are output.
    3. *Join of a level.* Two patterns of a level whose items agree except for the last are joined into a
       candidate, whose tid-set is the intersection of their tid-sets. The candidate is kept, output and placed
       in the next level only if :math:`sup \geq minSup` and :math:`per \leq maxPer`. Since
       :math:`TS^{X \cup Y} \subseteq TS^X`, the support cannot increase and the periodicity cannot decrease
       along an extension, which implies that a rejected candidate has no periodic-frequent superset and is
       safely not joined again.
    4. *Termination.* The search stops when a level is empty, and the patterns are returned with their items
       joined by a tab.

    *Invariant.* Every pattern of level :math:`k` is a periodic-frequent :math:`k`-itemset whose items appear in
    the order of the first level, and the patterns with a common :math:`(k-1)`-prefix are consecutive in the
    level, so that every :math:`(k+1)`-candidate is generated exactly once, from its two :math:`k`-subsets that
    share its first :math:`k-1` items.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2). The first scan gives the
    supports bread 5, milk 4, butter 3 and jam 1, so that jam is removed. The periodicities are 2 for bread and
    milk and 3 for butter, whose period from timestamp 3 to timestamp 6 exceeds maxPer, so that the first level
    is (bread, milk). The only join, (bread, milk), has the timestamps {1, 2, 4, 6}, support 4 and
    periodicity 2, and it is the only pattern of the second level, so that the search stops. The candidates are
    the four items and (bread, milk), and :meth:`getNumberOfCandidates` returns 5.

    References
    ----------
    .. [1] P. Ravikumar, P. Likhitha, R. Uday Kiran, Y. Watanobe and K. Zettsu, "Towards efficient discovery of
       periodic-frequent patterns in columnar temporal databases," in *Proc. International Conference on Industrial,
       Engineering and Other Applications of Applied Intelligent Systems (IEA/AIE)*, LNCS, 2021,
       pp. 28-40. https://doi.org/10.1007/978-3-030-79457-6_3

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.periodicFrequentPattern.basic.PFECLAT import PFECLAT
    >>> miner = PFECLAT(db, minSup=3, maxPer=2)
    >>> miner.mine()
    Periodic-Frequent patterns were generated successfully using PFECLAT algorithm
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread' [5, 2, {1, 2, 3, 4, 6}]
    'bread\tmilk' [4, 2, {1, 2, 4, 6}]
    'milk' [4, 2, {1, 2, 4, 6}]

    >>> miner.getPatternsAsDataFrame().shape
    (3, 3)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.periodicFrequentPattern.basic.PFECLAT inputFile outputFile minSup maxPer [sep]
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
    _memoryUSS = float()
    _memoryRSS = float()

    def __init__(self, iFile, minSup, maxPer, sep='\t'):
        self._tidSet = set()
        self._finalPatterns = {}
        super().__init__(iFile, minSup, maxPer, sep)

    def _convert(self, value, size=None) -> float:
        """
        To convert the given user specified value

        :param value: user specified value
        :type value: int or float or str
        :return: converted value
        :rtype: int or float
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

    def _creatingItemSets(self) -> None:
        """

        Storing the complete transactions of the database/input file in a database variable

        :return: None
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

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def _getMaxPer(self, arr, maxTS):
        """
        Periodicity of a pattern from the row indexes of the transactions containing it: the largest of its first
        timestamp, the gaps between its consecutive timestamps (0 for rows sharing a timestamp) and the gap from its
        last timestamp to the last timestamp of the database.
        """
        if not arr:
            return maxTS

        sorted_arr = sorted(self._stamps[r] for r in arr)
        max_per = sorted_arr[0]
        
        for i in range(1, len(sorted_arr)):
            per = sorted_arr[i] - sorted_arr[i-1]
            if per > max_per:
                max_per = per
                
        last_per = maxTS - sorted_arr[-1]
        if last_per > max_per:
            max_per = last_per
            
        return max_per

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
        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        self._finalPatterns = {}
        frequentSets = self._creatingItemSets()

        # every row is one transaction, so tid-sets hold row indexes: rows that share a timestamp stay distinct
        # transactions, support counts rows, and the timestamps of a pattern keep their repetitions
        items = {}
        maxTS = 0
        self._stamps = []
        for row, line in enumerate(self._Database):
            index = int(line[0])
            self._stamps.append(index)
            maxTS = max(maxTS, index)
            for item in line[1:]:
                if tuple([item]) not in items:
                    items[tuple([item])] = set()
                items[tuple([item])].add(row)

        # a float minSup is a fraction of the number of transactions, a float maxPer of the largest timestamp
        self._dbSize = len(self._Database)

        self._minSup = self._convert(self._minSupInput)
        self._maxPer = self._convert(self._maxPerInput, maxTS)
        minSup = self._minSup
        maxPer = self._maxPer


        self._recordCandidates(items)
        items = {k: v for k, v in items.items() if len(v) >= minSup}
        items = {k: v for k, v in sorted(items.items(), key = lambda x: len(x[1]), reverse = True)}

        keys = []
        for item in list(items.keys()):
            per = self._getMaxPer(items[item], maxTS)
            if per <= maxPer:
                keys.append(item)
                self._finalPatterns[item] = [len(items[item]), per, {self._stamps[r] for r in items[item]}]

        while keys:
            newKeys = []
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    if keys[i][:-1] == keys[j][:-1] and keys[i][-1] != keys[j][-1]:
                        # print(keys[i], keys[j])
                        newKey = tuple(keys[i] + (keys[j][-1],))
                        self._recordCandidate(newKey)
                        intersect = items[keys[i]].intersection(items[keys[j]])
                        per = self._getMaxPer(intersect, maxTS)
                        sup = len(intersect)
                        if sup >= minSup and per <= maxPer:
                            items[newKey] = intersect
                            newKeys.append(newKey)
                            self._finalPatterns[newKey] = [sup, per, {self._stamps[r] for r in intersect}]
                    else:
                        break
            keys = newKeys

        newPattern = {}
        for k, v in self._finalPatterns.items():
            newPattern["\t".join([str(x) for x in k])] = v

        self._finalPatterns = newPattern

        # self._generateEclat(frequentSets)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryRSS = float()
        self._memoryUSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Periodic-Frequent patterns were generated successfully using PFECLAT algorithm ")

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
            Maps each pattern (str, the items of the pattern joined by a tab) to the list ``[support, periodicity, timestamps]``, where ``timestamps`` is the set of timestamps of the transactions that contain the pattern (list of int, int and set of int).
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
            _ap = PFECLAT(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = PFECLAT(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.periodicFrequentPattern.basic.PFECLAT inputFile outputFile minSup maxPer [sep]")
        _ab._sys.exit(1)
