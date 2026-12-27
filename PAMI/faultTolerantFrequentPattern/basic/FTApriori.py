"""FTApriori: fault-tolerant frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`FTApriori`.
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

from PAMI.faultTolerantFrequentPattern.basic import abstract as _ab
import pandas as pd
import numpy as _np
from typing import List, Dict, Tuple, Union
from deprecated import deprecated


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class FTApriori(CandidatePatternsMixin, _ab._faultTolerantFrequentPatterns):
    r"""Fault-tolerant frequent pattern mining with the FT-Apriori algorithm.

    FT-Apriori discovers the complete set of fault-tolerant frequent patterns [1]_ in a transactional database:
    the patterns that are supported by enough transactions when each transaction may miss up to faultTolerance
    items of the pattern. Such patterns tolerate noise in the data, which hides patterns whose items rarely occur
    all together. FT-Apriori searches the patterns level-wise: the frequent patterns of length *k* are joined into
    candidates of length *k* + 1, and the anti-monotone fault-tolerant support prunes every candidate with an
    infrequent subset.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("FTApriori", ...)``, which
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
    FTECLAT : Depth-first search over prefix equivalence classes.
    FTFPGrowth : Depth-first pattern growth in descending order of support.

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
    FT-Apriori adapts the level-wise candidate generation of Apriori to the fault-tolerant support, which is
    anti-monotone and therefore permits the same subset-based pruning. The algorithm has the following steps.

    1. *Item supports.* One scan of the database counts the support of every item, and the items whose support is
       below itemSup are removed; since the item support of an item in any pattern cannot exceed its support in the
       database, no fault-tolerant frequent pattern contains a removed item.
    2. *Binary matrix.* The remaining items, in lexicographic order, become the columns of a binary
       transaction-by-item matrix stored column by column, so that the number of items of a pattern present in a
       transaction, :math:`|X \cap T|`, is the sum of the columns of its items.
    3. *Level 1.* Every remaining item is a candidate; its fault-tolerant support is the number of transactions
       :math:`T` with :math:`|\{i\} \cap T| \geq 1 - \delta`, and the items that reach minSup form level 1.
    4. *Candidate generation.* The patterns of level :math:`k` are sorted and grouped into classes that share their
       first :math:`k - 1` items; any two members of a class are joined into a candidate of length :math:`k + 1`,
       and the present-item counts of the common prefix are computed once per class.
    5. *Pruning and test.* A candidate is discarded without counting if one of its subsets of length :math:`k` is
       not in level :math:`k`, which is safe because :math:`sup_{\delta}` and the item supports are anti-monotone.
       Otherwise, its fault-tolerant support is the number of transactions with
       :math:`|X \cap T| \geq |X| - \delta`, and it enters level :math:`k + 1` if this support is at least minSup
       and every item of :math:`X` occurs in at least itemSup of these transactions.
    6. *Termination.* The search stops when a level holds fewer than two patterns. Every pattern found with at least
       minLength items is output, with its items in lexicographic order.

    *Invariant.* Level :math:`k` holds exactly the patterns of length :math:`k` over the remaining items that
    satisfy both minSup and itemSup, which implies that every candidate of level :math:`k + 1` whose subsets
    survive is tested exactly once.

    *Running example* (the database of the Examples, minSup = 5, itemSup = 2, minLength = 2,
    :math:`\delta = 1`). The supports are bread 5, milk 4, butter 3 and jam 1, so jam is removed. Since a pattern of
    one item may miss that item, each of bread, butter and milk has fault-tolerant support 5. Each of the three pairs
    is fault-tolerantly contained by all five transactions, since each transaction contains at least one of its
    items. The single candidate of level 3, (bread, butter, milk), has all its pairs at level 2, and every
    transaction contains at least two of its items, so its fault-tolerant support is 5. The candidates are the three
    items, the three pairs and the triple, so :meth:`getNumberOfCandidates` returns 7, and the four patterns with at
    least two items are output.

    References
    ----------
    .. [1] J. Pei, A. K. H. Tung and J. Han, "Fault-tolerant frequent pattern mining: problems and challenges,"
       in *Proc. ACM SIGMOD Workshop on Research Issues in Data Mining and Knowledge Discovery (DMKD)*,
       2001.

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.faultTolerantFrequentPattern.basic.FTApriori import FTApriori
    >>> miner = FTApriori(db, minSup=5, itemSup=2, minLength=2, faultTolerance=1)
    >>> miner.mine()
    Fault-Tolerant Frequent patterns were generated successfully using FTApriori algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ('bread', 'butter') 5
    ('bread', 'butter', 'milk') 5
    ('bread', 'milk') 5
    ('butter', 'milk') 5

    Every reported pattern is supported by all five transactions when one missing item is tolerated; jam is not an item
    of a pattern since its support is below itemSup. The patterns can also be written to a file, or returned as a data
    frame with the columns ``Patterns`` and ``Support``:

    >>> miner.save("faultTolerantPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the arguments are read in the following order:

    .. code-block:: console

       $ python -m PAMI.faultTolerantFrequentPattern.basic.FTApriori inputFile outputFile minSup itemSup minLength faultTolerance [sep]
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

    def __init__(self, iFile, minSup, itemSup, minLength, faultTolerance, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._mapSupport = {}
        super().__init__(iFile, minSup, itemSup, minLength, faultTolerance, sep)

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            # the shared reader accepts a column of item lists or of strings of items joined by sep
            transactions = _dbIO.readTransactionalDatabase(self._iFile, self._sep, type(self).__name__)
            self._Database = [set(transaction) for transaction in transactions]
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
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

    def _convert(self, value) -> float:
        """
        To convert the user specified minSup value

        :param value: user specified minSup value

        :type value: int or float

        :return: converted type

        :rtype: float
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
        for li in self._Database:
            for i in li:
                if i not in self._mapSupport:
                    self._mapSupport[i] = 1
                else:
                    self._mapSupport[i] += 1
        self._mapSupport = {k: v for k, v in self._mapSupport.items() if v >= self._itemSup}

    def _buildMatrix(self) -> Tuple[List[str], _np.ndarray]:
        """
        Builds the boolean transaction x candidate-item matrix used to count fault-tolerant support.

        :return: the sorted list of candidate item names and the ``|D| x nItems`` 0/1 matrix.
        :rtype: tuple(list, numpy.ndarray)
        """
        items = sorted(self._mapSupport.keys())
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

    def _getFaultPatterns(self) -> None:
        """
        Discovers every fault-tolerant frequent pattern using level-wise apriori generation with
        downward-closure pruning. The fault-tolerant support of an itemset ``P`` is the number of
        transactions holding at least ``|P| - faultTolerance`` of its items; this measure is
        anti-monotone, so a candidate is generated only when all of its (k-1)-subsets are frequent.
        """
        items, matrix = self._buildMatrix()
        self._recordCandidates((item,) for item in items)
        if not items:
            return
        c = self._faultTolerance
        minSup = self._minSup

        allFrequent: Dict[Tuple[int, ...], int] = {}
        # Level 1: every candidate item (already itemSup-filtered).
        level: List[Tuple[int, ...]] = []
        for j in range(len(items)):
            presentCount = matrix[:, j]
            support = int((presentCount >= 1 - c).sum())
            if support >= minSup:
                level.append((j,))
                allFrequent[(j,)] = support

        while len(level) > 1:
            level.sort()
            prevSet = set(level)
            nextLevel: List[Tuple[int, ...]] = []
            m = len(level)
            i = 0
            while i < m:
                j = i + 1
                prefix = level[i][:-1]
                while j < m and level[j][:-1] == prefix:
                    j += 1
                # Present-item counts are rebuilt once per prefix class instead of being stored for every
                # frequent itemset, which would need one |D|-long vector per itemset of the level.
                prefixCount = matrix[:, list(prefix)].sum(axis=1, dtype=matrix.dtype)
                for a in range(i, j):
                    countA = prefixCount + matrix[:, level[a][-1]]
                    for b in range(a + 1, j):
                        candidate = level[a] + (level[b][-1],)
                        self._recordCandidate(tuple(items[col] for col in candidate))
                        # Prune: every (k-1)-subset must be frequent.
                        if any((candidate[:idx] + candidate[idx + 1:]) not in prevSet
                               for idx in range(len(candidate))):
                            continue
                        presentCount = countA + matrix[:, candidate[-1]]
                        support = int((presentCount >= len(candidate) - c).sum())
                        if support >= minSup and self._itemSupported(candidate, presentCount, len(candidate), matrix):
                            nextLevel.append(candidate)
                            allFrequent[candidate] = support
                i = j
            level = nextLevel

        for indexTuple, support in allFrequent.items():
            if len(indexTuple) >= self._minLength:
                self._finalPatterns[tuple(items[col] for col in indexTuple)] = support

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
        self._Database = []
        self._finalPatterns = {}
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)
        self._itemSup = self._convert(self._itemSupInput)
        self._minLength = int(self._minLength)
        self._faultTolerance = int(self._faultTolerance)
        self._oneLengthFrequentItems()

        self._getFaultPatterns()
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Fault-Tolerant Frequent patterns were generated successfully using FTApriori algorithm")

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
            Columns ``Patterns`` (the items of the pattern, separated by a space) and ``Support``:

            * ``Support`` (int) -- fault-tolerant support: number of transactions that contain all but at most faultTolerance items of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            s = str()
            for i in a:
                s = s + i + ' '
            data.append([s.strip(), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataFrame

    def save(self, outFile, fileFormat="csv") -> None:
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
                s = str()
                for i in x:
                    s = s + i + '\t'
                s1 = s.strip() + ":" + str(y)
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
    if len(_ab._sys.argv) == 7 or len(_ab._sys.argv) == 8:
        if len(_ab._sys.argv) == 8:
            _ap = FTApriori(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4],
                            _ab._sys.argv[5], _ab._sys.argv[6], _ab._sys.argv[7])
        if len(_ab._sys.argv) == 7:
            _ap = FTApriori(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5], _ab._sys.argv[6])

        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.faultTolerantFrequentPattern.basic.FTApriori inputFile outputFile minSup itemSup minLength faultTolerance [sep]")
        _ab._sys.exit(1)
