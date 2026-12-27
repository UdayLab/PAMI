"""FTFPGrowth: fault-tolerant frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`FTFPGrowth`.
"""

__copyright__ = """
Copyright (C)  2026 Rage Uday Kiran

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
     Copyright (C)  2026 Rage Uday Kiran
     
"""


from PAMI.faultTolerantFrequentPattern.basic import abstract as _fp
from typing import List, Dict, Tuple, Union
import pandas as pd
import numpy as _np
from deprecated import deprecated

_fp._sys.setrecursionlimit(20000)


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class FTFPGrowth(CandidatePatternsMixin, _fp._faultTolerantFrequentPatterns):
    r"""Fault-tolerant frequent pattern mining by depth-first pattern growth.

    FTFPGrowth discovers the complete set of fault-tolerant frequent patterns [1]_ in a transactional database, the
    patterns that are supported by enough transactions when each transaction may miss up to faultTolerance items
    of the pattern. It grows the patterns depth-first, one item at a time, over the items in descending order of
    support as FP-growth [2]_ orders them. A frequent-pattern tree is not used, because a conditional pattern base
    keeps only the transactions that contain the prefix, whereas the fault-tolerant support must also count the
    transactions that miss some of its items.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. A text file holds one transaction
        per line, the items separated by ``sep``; a data frame holds one transaction per row, as a list of items or
        as a string of items joined by ``sep``. Duplicate items of a transaction are counted once. The format of a
        file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx) is detected from its extension.
    minSup : int, float or str
        Minimum fault-tolerant support (minSup). An int is a number of transactions, and a float in (0, 1] is a
        proportion of the number of transactions. A str is read as a float if it contains a decimal point and as an
        int otherwise.
    itemSup : int, float or str
        Minimum item support (itemSup): every item of a pattern must occur in at least itemSup of the transactions
        that fault-tolerantly contain the pattern. It is converted like minSup.
    minLength : int
        Minimum number of items of a reported pattern (minLength). Shorter patterns are still used to grow longer
        ones but are not reported.
    faultTolerance : int
        Maximum number of items of a pattern that a transaction may miss and still support the pattern (the fault
        tolerance, :math:`\delta`).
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("FTFPGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``itemSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``minLength``: an int of at least 1 (items).
       - ``faultTolerance``: an int of at least 0 (items that a transaction may miss).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    FTApriori : Level-wise (breadth-first) search.
    FTECLAT : Depth-first search over prefix equivalence classes.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. For a fault tolerance :math:`\delta \geq 0`, a transaction :math:`T` fault-tolerantly contains a
    pattern :math:`X \subseteq I` if :math:`|X \cap T| \geq |X| - \delta`, i.e., if it misses at most :math:`\delta`
    items of :math:`X`. The fault-tolerant support :math:`sup_{\delta}(X)` is the number of transactions that
    fault-tolerantly contain :math:`X`, and the item support of an item :math:`i \in X` is the number of these
    transactions that contain :math:`i`. As in [1]_, :math:`X` is a fault-tolerant frequent pattern if
    :math:`sup_{\delta}(X) \geq minSup`, the item support of every item of :math:`X` is at least itemSup, and
    :math:`|X| \geq minLength`. Removing an item from :math:`X` cannot remove a transaction that fault-tolerantly
    contains it, so both the fault-tolerant support and the item supports are anti-monotone and prune the search. A
    pattern with at most :math:`\delta` items is contained by every transaction, so that the item support of its items
    is their support in the whole database.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example

       The running example of the transactional miners: five transactions over the items bread, butter, jam and milk.

    The complete program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    FTFPGrowth grows every pattern depth-first by one item at a time in the item order of FP-growth, and it
    computes the fault-tolerant support from vectors of present-item counts instead of conditional FP-trees. It
    therefore deviates from FP-growth [2]_, since a conditional pattern base would lose the transactions that miss
    some items of the prefix. The algorithm has the following steps.

    1. *Item supports.* One scan of the database counts the support of every item, and the items whose support is
       below itemSup are removed; since the item support of an item in any pattern cannot exceed its support in the
       database, no fault-tolerant frequent pattern contains a removed item.
    2. *Binary matrix.* The remaining items, in descending order of support (ties by item), become the columns of a
       binary transaction-by-item matrix. A prefix :math:`P` carries the vector whose entry for a transaction
       :math:`T` is :math:`|P \cap T|`; the empty prefix carries the zero vector.
    3. *Pattern growth.* A prefix :math:`P` whose last item has position :math:`p` is extended by every item
       :math:`x` at a later position into the candidate :math:`P \cup \{x\}`, whose vector is the vector of
       :math:`P` plus the column of :math:`x`. Its fault-tolerant support is the number of entries that are at
       least :math:`|P| + 1 - \delta`.
    4. *Pruning.* A candidate whose fault-tolerant support is below minSup, or one of whose items occurs in fewer
       than itemSup of the transactions that fault-tolerantly contain it, is not extended; this is safe because
       adding an item can only remove such transactions, so that :math:`sup_{\delta}` and the item supports are
       anti-monotone. A kept candidate is output if it has at least minLength items and is extended recursively.
    5. *Termination.* A branch ends when no later item yields a kept candidate, and the search ends when every
       extension of the empty prefix has been explored.

    *Invariant.* The items of every prefix are in descending order of support and its vector equals
    :math:`|P \cap T|` for every transaction, so that every pattern is generated at most once and its support is
    exact.

    *Running example* (the database of the Examples, minSup = 5, itemSup = 2, minLength = 2,
    :math:`\delta = 1`). After jam (support 1) is removed, the items are ordered bread (5), milk (4), butter (3).
    Each item has fault-tolerant support 5, since a pattern of one item may miss it. The extensions (bread, milk)
    and (bread, butter), the extension (bread, milk, butter) and the extension (milk, butter) all have
    fault-tolerant support 5, because every transaction contains all but at most one of their items. The four items
    of the database, jam included, are counted once, when their supports are tested in the first scan, and the
    four extensions with two or three items follow, so :meth:`getNumberOfCandidates` returns 8, as
    :meth:`getCandidatePatterns` lists eight candidates; the four patterns with at least two items are output.

    References
    ----------
    .. [1] J. Pei, A. K. H. Tung and J. Han, "Fault-tolerant frequent pattern mining: problems and challenges,"
       in *Proc. ACM SIGMOD Workshop on Research Issues in Data Mining and Knowledge Discovery (DMKD)*,
       2001.
    .. [2] J. Han, J. Pei, Y. Yin and R. Mao, "Mining frequent patterns without candidate generation: a
       frequent-pattern tree approach," *Data Mining and Knowledge Discovery*, vol. 8, no. 1, pp. 53-87,
       2004. https://doi.org/10.1023/B:DAMI.0000005258.31418.83

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.faultTolerantFrequentPattern.basic.FTFPGrowth import FTFPGrowth
    >>> miner = FTFPGrowth(db, minSup=5, itemSup=2, minLength=2, faultTolerance=1)
    >>> miner.mine()
    Fault-Tolerant Frequent patterns were generated successfully using FTFPGrowth algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ('bread', 'butter') 5
    ('bread', 'milk') 5
    ('bread', 'milk', 'butter') 5
    ('milk', 'butter') 5

    Every reported pattern is supported by all five transactions when one missing item is tolerated; jam is not an item
    of a pattern since its support is below itemSup. The patterns can also be written to a file, or returned as a data
    frame with the columns ``Patterns`` and ``Support``:

    >>> miner.save("faultTolerantPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the arguments are read in the following order:

    .. code-block:: console

       $ python -m PAMI.faultTolerantFrequentPattern.basic.FTFPGrowth inputFile outputFile minSup itemSup minLength faultTolerance [sep]
    """

    _minSup = float()
    _itemSup = float()
    _minLength = int()
    _faultTolerance = int()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()

    def __init__(self, iFile: Union[str, pd.DataFrame], minSup: Union[int, float, str], itemSup: Union[int, float],
                 minLength: int, faultTolerance: int, sep: str = '\t') -> None:
        self._finalPatterns = {}
        self._Database = []
        self._mapSupport = {}
        super().__init__(iFile, minSup, itemSup, minLength, faultTolerance, sep)

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, _fp._pd.DataFrame):
            # the shared reader accepts a column of item lists or of strings of items joined by sep
            transactions = _dbIO.readTransactionalDatabase(self._iFile, self._sep, type(self).__name__)
            self._Database = [set(transaction) for transaction in transactions]
        if isinstance(self._iFile, str):
            if _fp._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._Database.append(set(temp))
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            self._Database.append(set(temp))
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _convert(self, value: Union[int, float, str]) -> Union[int, float]:
        """
        To convert the type of user specified minSup value

        :param value: user specified minSup value

        :type value: Union[int, float, str]

        :return: converted type

        :rtype: int, float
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

    def _oneLengthFrequentItems(self) -> None:
        """
        Restricts the candidate items to those whose global support is at least ``itemSup``.
        """
        self._mapSupport = {}
        for transaction in self._Database:
            for item in transaction:
                self._mapSupport[item] = self._mapSupport.get(item, 0) + 1
        # the support of every item of the database is computed and tested in the first scan; the fault-tolerant
        # test of a single item in mine() completes this test of the same candidate and is not counted again
        self._recordCandidates((item,) for item in self._mapSupport)
        self._mapSupport = {k: v for k, v in self._mapSupport.items() if v >= self._itemSup}

    def _buildMatrix(self) -> Tuple[List[str], _np.ndarray]:
        """
        Builds the boolean transaction x candidate-item matrix with items ordered by support descending
        (the FP-Growth item ordering).

        :return: the ordered list of candidate item names and the ``|D| x nItems`` 0/1 matrix.
        :rtype: tuple(list, numpy.ndarray)
        """
        items = [k for k, _ in sorted(self._mapSupport.items(), key=lambda x: (-x[1], x[0]))]
        colOf = {item: j for j, item in enumerate(items)}
        # Column-major order keeps each item's column contiguous, so reading a column per candidate is
        # sequential; a present-item count never exceeds the number of items, so a small type suffices.
        dtype = _np.uint8 if len(items) < 256 else (_np.uint16 if len(items) < 65536 else _np.int32)
        matrix = _np.zeros((len(self._Database), len(items)), dtype=dtype, order='F')
        for row, transaction in enumerate(self._Database):
            for item in transaction:
                j = colOf.get(item)
                if j is not None:
                    matrix[row, j] = 1
        return items, matrix

    def _itemSupported(self, columns, presentCount, length: int, matrix: _np.ndarray) -> bool:
        """
        Checks the item-support constraint: every item of the pattern must occur in at least ``itemSup`` of the
        transactions that fault-tolerantly contain the pattern. Since these transactions can only become fewer when
        items are added, a pattern that fails the check has no fault-tolerant frequent superset.
        """
        mask = presentCount >= length - self._faultTolerance
        return bool((matrix[mask][:, list(columns)].sum(axis=0) >= self._itemSup).all())

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of fault-tolerant frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of fault-tolerant frequent patterns from the input database.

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
        self._startTime = _fp._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minSup is None:
            raise Exception("Please enter the Minimum Support")
        self._Database = []
        self._finalPatterns = {}
        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)
        self._itemSup = self._convert(self._itemSupInput)
        self._minLength = int(self._minLength)
        self._faultTolerance = int(self._faultTolerance)
        self._oneLengthFrequentItems()

        items, matrix = self._buildMatrix()
        if items:
            c = self._faultTolerance
            minSup = self._minSup
            minLength = self._minLength
            nItems = len(items)
            store = self._candidatePatterns
            keep = store.patterns

            def grow(prefix: List[int], presentCount: _np.ndarray, startIdx: int) -> None:
                # Pattern-growth: extend the current prefix with each later item (support-descending order).
                for x in range(startIdx, nItems):
                    if prefix:
                        # a pattern of one item was counted in the first scan
                        store.count += 1
                        if keep is not None:
                            keep.setdefault(tuple(items[col] for col in prefix + [x]), None)
                    newCount = presentCount + matrix[:, x]
                    length = len(prefix) + 1
                    support = int((newCount >= length - c).sum())
                    if support < minSup or not self._itemSupported(prefix + [x], newCount, length, matrix):
                        continue  # downward closure: no superset of this itemset can be frequent
                    prefix.append(x)
                    if length >= minLength:
                        self._finalPatterns[tuple(items[p] for p in prefix)] = support
                    grow(prefix, newCount, x + 1)
                    prefix.pop()

            grow([], _np.zeros(len(self._Database), dtype=matrix.dtype), 0)

        print("Fault-Tolerant Frequent patterns were generated successfully using FTFPGrowth algorithm")
        self._endTime = _fp._time.time()
        process = _fp._psutil.Process(_fp._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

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

    def getPatternsAsDataFrame(self) -> pd.DataFrame:
        """Return the fault-tolerant frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern separated by spaces) and ``Support``:

            * ``Support`` (int) -- fault-tolerant support: number of transactions that contain all but at most faultTolerance items of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            s = ' '.join(a)
            data.append([s, b])
        dataFrame = _fp._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataFrame

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the fault-tolerant frequent patterns to a file.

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
                s1 = '\t'.join(x) + ":" + str(y)
                writer.write("%s \n" % s1)

    def getPatterns(self) -> Dict[Tuple[str, ...], int]:
        """Return the fault-tolerant frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of fault-tolerant frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Fault-Tolerant Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_fp._sys.argv) == 7 or len(_fp._sys.argv) == 8:
        if len(_fp._sys.argv) == 8:
            _ap = FTFPGrowth(_fp._sys.argv[1], _fp._sys.argv[3], _fp._sys.argv[4],
                             _fp._sys.argv[5], _fp._sys.argv[6], _fp._sys.argv[7])
        if len(_fp._sys.argv) == 7:
            _ap = FTFPGrowth(_fp._sys.argv[1], _fp._sys.argv[3], _fp._sys.argv[4], _fp._sys.argv[5], _fp._sys.argv[6])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_fp._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.faultTolerantFrequentPattern.basic.FTFPGrowth inputFile outputFile minSup itemSup minLength faultTolerance [sep]")
        _fp._sys.exit(1)
