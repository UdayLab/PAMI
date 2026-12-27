"""PPPClose: closed partial periodic pattern mining in temporal databases.

The algorithm is implemented by the class :class:`PPPClose`.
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



import sys as _sys
import validators as _validators
from urllib.request import urlopen as _urlopen
from PAMI.partialPeriodicPattern.closed import abstract as _abstract
import pandas as pd
from deprecated import deprecated

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


class PPPClose(CandidatePatternsMixin, _abstract._partialPeriodicPatterns):
    r"""Closed partial periodic pattern mining with the PPPClose algorithm.

    PPPClose discovers the closed partial periodic patterns of a temporal database: the partial periodic patterns
    [1]_ that have no proper superset with the same periodic support. The search is a depth-first search over
    transaction sets; closedness is checked when the search is complete.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction: its timestamp (an int) followed by its items, all separated by ``sep``. A data frame has a
        column ``TS`` with the timestamps and a column ``Transactions`` with the items of each transaction, as a
        list or as a string joined by ``sep``. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or
        xlsx) is detected from its extension; any other extension is read as text.
    minPS : int, float or str
        Minimum periodic support (minPS): the least number of inter-arrival times of the pattern that are at most
        ``maxPer``. An int is a count; a float, or a str with a decimal point, is multiplied by the number of
        transactions, and a str without a decimal point is read as an int.
    maxPer : int, float or str
        Maximum inter-arrival time (period) of a periodic occurrence, in the unit of the timestamps. An int is used
        as it is; a float, or a str with a decimal point, is multiplied by the largest timestamp.
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file, and of the items of a string in the
        ``Transactions`` column of a data frame. It does not change the output: the keys of :meth:`getPatterns` are
        the items in ascending order, each followed by a tab.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("PPPClose", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         largest timestamp); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``periodicSupport`` (use ``minPS``) and ``period`` (use ``maxPer``). They are
       still accepted, with a DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    Max3PGrowth : Maximal partial periodic patterns.
    PPP_ECLAT : All partial periodic patterns.

    Notes
    -----
    Let :math:`I` be a set of items and let a temporal database :math:`TDB` be a list of transactions
    :math:`(ts, Y)` with a timestamp :math:`ts` and :math:`Y \subseteq I`. Let :math:`TS^X = (ts_1, \ldots, ts_m)` be the
    ordered timestamps of the transactions that contain a pattern :math:`X`. The inter-arrival times of :math:`X` are
    :math:`iat_k = ts_{k+1} - ts_k` for :math:`1 \leq k < m`, and the periodic support of :math:`X` is
    :math:`PS(X) = |\{k : iat_k \leq maxPer\}|`, the number of periodic occurrences. :math:`X` is a partial periodic
    pattern if :math:`PS(X) \geq minPS`. Unlike the periodicity of a periodic-frequent pattern, a long gap only costs one
    periodic occurrence instead of disqualifying the pattern, and the gaps before the first and after the last
    occurrence are not counted. The periodic support is anti-monotone, so that a pattern whose periodic support is below
    minPS is never extended.

    In the running example (timestamps 1, 2, 3, 4 and 6) with period = 2, bread has the inter-arrival times 1, 1, 1 and 2
    (:math:`PS = 4`), milk has 1, 2 and 2 (:math:`PS = 3`), butter has 1 and 3 (:math:`PS = 1`), and {bread, milk} has
    :math:`PS = 3`.

    Here the threshold minPS is the parameter ``minPS``. A partial periodic pattern :math:`X` is closed if
    no :math:`Y \supset X` has :math:`PS(Y) = PS(X)`. The tid-set of a pattern is the set of the row numbers of the
    transactions that contain it, and a candidate is a pattern whose tid-set the algorithm computes and compares
    with minPS.

    The program was written by P.Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    PPPClose first enumerates the complete set of partial periodic patterns by a depth-first search over tid-sets,
    and then removes the patterns that are not closed. The algorithm has the following steps.

    1. *Tid-sets of the items.* One scan of the database stores the tid-set of every item and the timestamp of every
       row, so that two rows with the same timestamp give an inter-arrival time of 0. Every item is a candidate; the
       items whose periodic support reaches minPS are sorted in ascending order of periodic support (ties by name).
    2. *Depth-first search.* Every pattern :math:`P \cup \{x_i\}` of a class is stored, with its periodic support,
       in a table of partial periodic patterns, and is joined with every later item :math:`x_j` of the class by
       intersecting the two tid-sets. An intersection with at most minPS rows is discarded without computing its
       periodic support, since :math:`m` timestamps have at most :math:`m - 1` inter-arrival times; otherwise the
       extension is kept if its periodic support reaches minPS. The kept extensions form the class of
       :math:`P \cup \{x_i\}`, which is searched recursively.
    3. *Closure check.* After the search, a pattern :math:`X` of the table is discarded if a pattern
       :math:`X \cup \{i\}` of the table has the same periodic support. The remaining patterns are output with their
       items in ascending order of name, each followed by a tab.

    *Pruning and correctness.* Since the periodic support is anti-monotone (removing timestamps either drops an end
    gap or merges two gaps, which never increases the number of gaps of at most ``maxPer``), a discarded extension
    has no partial periodic superset, so the table holds the complete set of partial periodic patterns. Checking the
    supersets with one more item suffices: if :math:`Y \supset X` and :math:`PS(Y) = PS(X)`, every
    :math:`Z = X \cup \{i\}` with :math:`i \in Y \setminus X` satisfies :math:`PS(X) \geq PS(Z) \geq PS(Y)`, so that
    :math:`Z` is in the table with the periodic support of :math:`X`. Unlike a closed-pattern miner that checks
    closedness during the search, this implementation keeps every partial periodic pattern in memory until the
    check.

    *Running example* (the database of the Examples, periodicSupport = 2, period = 2). The items milk
    (:math:`PS = 3`) and bread (:math:`PS = 4`) reach minPS, whereas butter (:math:`PS = 1`) and jam
    (:math:`PS = 0`) do not. The join of milk with bread has the tid-set {0, 1, 3, 4}, with four rows, and the
    timestamps 1, 2, 4 and 6 give :math:`PS = 3`. The table holds {milk}: 3, {bread}: 4 and {bread, milk}: 3;
    {milk} is not closed, since {bread, milk} has the same periodic support, so two patterns are output. The
    candidates are the four items and {milk, bread}, so :meth:`getNumberOfCandidates` returns 5.

    References
    ----------
    .. [1] R. U. Kiran, H. Shang, M. Toyoda and M. Kitsuregawa, "Discovering partial periodic itemsets in temporal
       databases," in *Proc. SSDBM*, 2017, article 30, pp. 1-6. https://doi.org/10.1145/3085504.3085535

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.partialPeriodicPattern.closed.PPPClose import PPPClose
    >>> miner = PPPClose(db, minPS=2, maxPer=2)
    >>> miner.mine()
    Closed partial periodic patterns were generated successfully using PPPClose algorithm
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread\t' 4
    'bread\tmilk\t' 3

    Milk is not closed, because {bread, milk} has the same periodic support.

    >>> miner.getPatternsAsDataFrame().shape
    (2, 2)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.partialPeriodicPattern.closed.PPPClose inputFile outputFile periodicSupport period [sep]
    """

    _periodicSupport = float()
    _period = float()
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

    @_renamedParameters('periodicSupport', 'period')
    def __init__(self, iFile, minPS, maxPer, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._transaction = []
        self._hashing = {}
        self._mapSupport = {}
        self._tidList = {}
        super().__init__(iFile, minPS, maxPer, sep)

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

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        self._lno = 0
        if isinstance(self._iFile, (str, _abstract._pd.DataFrame)):
            if isinstance(self._iFile, str) and _validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    self._lno += 1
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
                            self._lno += 1
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                self._Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _getPeriodicSupport(self, rows):
        """
        The periodic support of a pattern: the number of gaps between its consecutive timestamps that are at most
        period. Every line is one transaction, so two rows of the pattern sharing a timestamp give a gap of 0.

        :param rows: row indexes of the transactions containing the pattern
        :return: periodic support
        """
        timeStamps = sorted(self._rowTS[i] for i in rows)
        return sum(1 for a, b in zip(timeStamps, timeStamps[1:]) if b - a <= self._period)

    def _OneLengthPartialItems(self):
        """
        Scans the database, stores the row indexes (tid-sets) of every item and returns the partial periodic items

        :return: the partial periodic items with their tid-sets and periodic supports
        """
        if not hasattr(self, '_periodicSupportInput'):
            self._periodicSupportInput, self._periodInput = self._periodicSupport, self._period
        # a float period is a fraction of the largest timestamp, since periods are measured in its unit
        self._period = self._convert(self._periodInput, max((int(line[0]) for line in self._Database if line), default=0))
        self._periodicSupport = self._convert(self._periodicSupportInput)
        self._tidList = {}
        self._rowTS = []
        for line in self._Database:
            if not line:
                continue
            row = len(self._rowTS)
            self._rowTS.append(int(line[0]))
            for item in dict.fromkeys(line[1:]):
                self._tidList.setdefault(item, set()).add(row)
        self._recordCandidates((item,) for item in self._tidList)
        self._mapSupport = {item: self._getPeriodicSupport(rows) for item, rows in self._tidList.items()}
        items = sorted((item for item, value in self._mapSupport.items() if value >= self._periodicSupport),
                       key=lambda item: (self._mapSupport[item], item))
        return items, [self._tidList[item] for item in items], [self._mapSupport[item] for item in items]

    def _processEquivalenceClass(self, prefix, itemSets, tidSets, values):
        """
        Depth-first search that finds every partial periodic pattern with prefix. The periodic support is
        anti-monotone (removing timestamps merges gaps, which never increases the number of gaps at most period),
        so an extension below periodicSupport is pruned with its subtree.

        :param prefix: the prefix pattern (tuple of items)
        :param itemSets: the items that extend prefix
        :param tidSets: the row indexes of prefix + (item,) for every item in itemSets
        :param values: the periodic support of prefix + (item,) for every item in itemSets
        """
        for i in range(len(itemSets)):
            pattern = prefix + (itemSets[i],)
            self._patterns[frozenset(pattern)] = values[i]
            classItemSets, classTidSets, classValues = [], [], []
            for j in range(i + 1, len(itemSets)):
                self._recordCandidate(pattern + (itemSets[j],))
                y = tidSets[i] & tidSets[j]
                if len(y) <= self._periodicSupport:
                    continue  # a pattern with n transactions has at most n - 1 gaps
                value = self._getPeriodicSupport(y)
                if value >= self._periodicSupport:
                    classItemSets.append(itemSets[j])
                    classTidSets.append(y)
                    classValues.append(value)
            if classItemSets:
                self._processEquivalenceClass(pattern, classItemSets, classTidSets, classValues)

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):
        """Mine the complete set of closed partial periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of closed partial periodic patterns from the input database.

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
        self._startTime = _abstract._time.time()
        self._creatingItemSets()
        self._hashing = {}
        self._finalPatterns = {}
        self._patterns = {}
        items, tidSets, values = self._OneLengthPartialItems()
        self._processEquivalenceClass((), items, tidSets, values)
        notClosed = set()
        for pattern, value in self._patterns.items():
            if len(pattern) > 1:
                for item in pattern:
                    subset = pattern - {item}
                    if self._patterns.get(subset) == value:
                        notClosed.add(subset)
        for pattern, value in self._patterns.items():
            if pattern not in notClosed:
                self._finalPatterns["".join(item + "\t" for item in sorted(pattern))] = value
        self._patterns = {}
        self._endTime = _abstract._time.time()
        process = _abstract._psutil.Process(_abstract._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Closed partial periodic patterns were generated successfully using PPPClose algorithm ")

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
        """Return the closed partial periodic patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the items of the pattern joined by a space) and ``periodicSupport``:

            * ``periodicSupport`` (int) -- periodic support of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' ').rstrip(' '), b])
        dataFrame = _abstract._pd.DataFrame(data, columns=['Patterns', 'periodicSupport'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the closed partial periodic patterns to a file.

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
            s1 = x.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the closed partial periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern in ascending order, each followed by a tab) to the periodic support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of closed partial periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Closed Partial Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_sys.argv) == 5 or len(_sys.argv) == 6:
        if len(_sys.argv) == 6:
            _ap = PPPClose(_sys.argv[1], _sys.argv[3], _sys.argv[4], _sys.argv[5])
        if len(_sys.argv) == 5:
            _ap = PPPClose(_sys.argv[1], _sys.argv[3], _sys.argv[4])
        _ap.mine()
        print("Total number of  Patterns:", len(_ap.getPatterns()))
        _ap.save(_sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.partialPeriodicPattern.closed.PPPClose inputFile outputFile periodicSupport period [sep]")
        _sys.exit(1)
