"""k3PMiner: top-k partial periodic pattern mining in temporal databases.

The algorithm is implemented by the class :class:`k3PMiner`.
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

from PAMI.partialPeriodicPattern.topk import abstract as _abstract
import validators as _validators
from urllib.request import urlopen as _urlopen
import sys as _sys
import heapq as _heapq
import pandas as pd
from deprecated import deprecated

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


class k3PMiner(CandidatePatternsMixin, _abstract.partialPeriodicPatterns):
    r"""Top-k partial periodic pattern mining with the k3PMiner algorithm.

    k3PMiner [1]_ discovers the k partial periodic patterns of a temporal database with the highest periodic
    support, which replaces the minimum periodic support by the number of patterns wanted. The search is a
    depth-first search over transaction sets in which the k-th largest periodic support found so far is the
    pruning bound.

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
        transactions and truncated to an int.
    maxPer : int, float or str
        Maximum inter-arrival time (period) of a periodic occurrence, in the unit of the timestamps. An int is used
        as it is; a float, or a str with a decimal point, is multiplied by the largest timestamp.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("k3PMiner", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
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

       Deprecated parameter names: ``period`` (use ``maxPer``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    PPP_ECLAT : All partial periodic patterns above minPS.
    kPFPMiner : Top-k periodic-frequent patterns.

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

    The top-k partial periodic patterns are k patterns with a positive periodic support such that no other pattern
    has a larger periodic support than the smallest of them; this smallest value plays the role of minPS, which is
    therefore not specified by the user. When several patterns share the k-th periodic support, the first ones found
    are kept. The tid-set of a pattern is the set of the row numbers of the transactions that contain it, and a
    candidate is a pattern whose periodic support the algorithm computes and compares with the current k-th value.

    The program was written by P.Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    k3PMiner is a depth-first search over tid-sets in which the k best patterns found so far raise the pruning
    threshold as the search proceeds. The algorithm has the following steps.

    1. *Tid-sets of the items.* One scan of the database stores the tid-set of every item and the timestamp of every
       row, so that two rows with the same timestamp give an inter-arrival time of 0. Every item is a candidate, and
       the items are sorted in descending order of periodic support (ties by name).
    2. *Initial top-k list.* The top-k list is a min-heap of capacity k on the periodic support. A pattern qualifies
       if its periodic support is positive and, once the heap holds k patterns, larger than the smallest of them,
       the current k-th value. The items are offered first, in their order, so that the k-th value is raised before
       any longer pattern is evaluated.
    3. *Depth-first search.* Every pattern :math:`P \cup \{x_i\}` of a class that still qualifies is joined with
       every later item :math:`x_j` of the class that still qualifies, by intersecting the two tid-sets. An
       extension whose periodic support qualifies is pushed into the heap, which then drops its smallest pattern if
       it holds more than k, and joins the class of :math:`P \cup \{x_i\}`, which is searched recursively.
    4. *Output.* When the search ends, the patterns of the heap are returned in descending order of periodic
       support (ties in the order in which they were found).

    *Pruning.* The k-th value never decreases during the search, and the periodic support is anti-monotone, since
    removing timestamps either drops an end gap or merges two gaps. A pattern whose periodic support does not exceed
    the current k-th value therefore has no superset that can enter the heap, and its subtree is pruned without
    losing a top-k pattern.

    *Invariant.* The heap always holds the k patterns of highest periodic support among those evaluated so far, and
    every pattern of a class is stored with its own tid-set.

    *Running example* (the database of the Examples, k = 3, period = 2). The items have the periodic supports bread 4,
    milk 3, butter 1 and jam 0, so the heap receives bread, milk and butter (jam has periodic support 0 and does not
    qualify), and the k-th value is 1. The join of bread with milk has the timestamps 1, 2, 4 and 6 and
    :math:`PS = 3`, so {bread, milk} replaces butter and the k-th value becomes 3. Butter and jam no longer qualify
    and are not joined, and milk, with :math:`PS = 3`, does not exceed the k-th value, so the search stops. The
    candidates are the four items and {bread, milk}, so :meth:`getNumberOfCandidates` returns 5.

    References
    ----------
    .. [1] P. Likhitha and R. U. Kiran, "Discovering top-k partial periodic patterns in big temporal databases,"
       in *Proc. DEXA*, LNCS, 2023, pp. 352-357. https://doi.org/10.1007/978-3-031-39847-6_28

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.partialPeriodicPattern.topk.k3PMiner import k3PMiner
    >>> miner = k3PMiner(db, k=3, maxPer=2)
    >>> miner.mine()
    TopK partial periodic patterns were generated successfully
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread' 4
    'bread\tmilk' 3
    'milk' 3

    The data frame has the columns ``Patterns`` and ``Support``; the latter holds the periodic support:

    >>> miner.getPatternsAsDataFrame().shape
    (3, 2)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.partialPeriodicPattern.topk.k3PMiner inputFile outputFile k period [sep]
    """

    _startTime = float()
    _endTime = float()
    _k = int()
    _period = " "
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = int()
    _minimum = int()

    @_renamedParameters('period')
    def __init__(self, iFile, k, maxPer, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._tidList = {}
        self._mapSupport = {}
        super().__init__(iFile, k, maxPer, sep)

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

    def _periodicSupport(self, rows):
        """
        The periodic support of a pattern: the number of gaps between its consecutive timestamps that are at most
        period. Every line is one transaction, so two rows of the pattern sharing a timestamp give a gap of 0.

        :param rows: row indexes of the transactions containing the pattern
        :return: periodic support
        """
        timeStamps = sorted(self._rowTS[i] for i in rows)
        return sum(1 for a, b in zip(timeStamps, timeStamps[1:]) if b - a <= self._period)

    def _frequentOneItem(self):
        """
        Scans the database, stores the row indexes (tid-sets) of every item and returns the items ordered by
        decreasing periodic support
        """
        if not hasattr(self, '_kInput'):
            self._kInput, self._periodInput = self._k, self._period
        # a float period is a fraction of the largest timestamp, since periods are measured in its unit
        self._period = self._convert(self._periodInput, max((int(line[0]) for line in self._Database if line), default=0))
        self._k = int(self._convert(self._kInput))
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
        self._mapSupport = {item: self._periodicSupport(rows) for item, rows in self._tidList.items()}
        return sorted(self._mapSupport, key=lambda item: (-self._mapSupport[item], item))

    def _qualifies(self, value):
        """a pattern can enter the top-k list only with a positive periodic support larger than the k-th value"""
        return value > 0 and (len(self._heap) < self._k or value > self._heap[0][0])

    def _save(self, pattern, value):
        """Inserts a pattern into the top-k list (a min-heap on the periodic support)"""
        self._counter += 1
        entry = (value, self._counter, pattern)
        if len(self._heap) < self._k:
            _heapq.heappush(self._heap, entry)
        else:
            _heapq.heappushpop(self._heap, entry)

    def _Generation(self, prefix, itemSets, tidSets, values):
        """
        Depth-first search over the equivalence class of prefix. Every pattern prefix + [itemSets[i]] has already
        been evaluated (its periodic support is values[i]) and offered to the top-k list. The periodic support is
        anti-monotone, so a pattern whose periodic support cannot exceed the current k-th value has no superset
        that can, and its subtree is pruned; the k-th value only increases during the search.

        :param prefix: the prefix pattern (list of items)
        :param itemSets: the items that extend prefix
        :param tidSets: the row indexes of prefix + [item] for every item in itemSets
        :param values: the periodic support of prefix + [item] for every item in itemSets
        """
        for i in range(len(itemSets)):
            if not self._qualifies(values[i]):
                continue
            pattern = prefix + [itemSets[i]]
            classItemSets, classTidSets, classValues = [], [], []
            for j in range(i + 1, len(itemSets)):
                if not self._qualifies(values[j]):
                    continue
                self._recordCandidate(tuple(pattern) + (itemSets[j],))
                y = tidSets[i] & tidSets[j]
                value = self._periodicSupport(y)
                if self._qualifies(value):
                    self._save(pattern + [itemSets[j]], value)
                    classItemSets.append(itemSets[j])
                    classTidSets.append(y)
                    classValues.append(value)
            if classItemSets:
                self._Generation(pattern, classItemSets, classTidSets, classValues)

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):
        """Mine the complete set of top-k partial periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of top-k partial periodic patterns from the input database.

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
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._k is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        plist = self._frequentOneItem()
        self._heap, self._counter = [], 0
        # the items first: their values raise the k-th value before any longer pattern is evaluated
        for item in plist:
            if self._qualifies(self._mapSupport[item]):
                self._save([item], self._mapSupport[item])
        self._Generation([], plist, [self._tidList[item] for item in plist], [self._mapSupport[item] for item in plist])
        self._finalPatterns = {}
        for value, _, pattern in sorted(self._heap, key=lambda x: (-x[0], x[1])):
            self._finalPatterns["\t".join(pattern)] = value
        self._minimum = self._heap[0][0] if self._heap else 0
        print("TopK partial periodic patterns were generated successfully")
        self._endTime = _abstract._time.time()
        process = _abstract._psutil.Process(_abstract._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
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
        """Return the top-k partial periodic patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the key of :meth:`getPatterns` with the tabs replaced by spaces) and
            ``periodicSupport``:

            * ``periodicSupport`` (int) -- periodic support of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b])
        dataFrame = _abstract._pd.DataFrame(data, columns=['Patterns', 'periodicSupport'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the top-k partial periodic patterns to a file.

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
            patternsAndSupport = x.strip() + ":" + str(y)
            writer.write("%s \n" % patternsAndSupport)

    def getPatterns(self):
        """Return the top-k partial periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the periodic support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of top-k partial periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Top K Partial Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_sys.argv) == 5 or len(_sys.argv) == 6:
        if len(_sys.argv) == 6:
            _ap = k3PMiner(_sys.argv[1], _sys.argv[3], _sys.argv[4], _sys.argv[5])
        if len(_sys.argv) == 5:
            _ap = k3PMiner(_sys.argv[1], _sys.argv[3], _sys.argv[4])
        _ap.mine()
        print("Top K Partial Periodic Patterns:", len(_ap.getPatterns()))
        _ap.save(_sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.partialPeriodicPattern.topk.k3PMiner inputFile outputFile k period [sep]")
        _sys.exit(1)
