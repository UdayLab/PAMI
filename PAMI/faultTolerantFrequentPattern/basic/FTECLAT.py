"""FTECLAT: fault-tolerant frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`FTECLAT`.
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
from typing import List, Dict, Tuple, Union
import pandas as pd
import numpy as _np
from deprecated import deprecated

_ab._sys.setrecursionlimit(20000)


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class FTECLAT(CandidatePatternsMixin, _ab._faultTolerantFrequentPatterns):
    r"""Fault-tolerant frequent pattern mining with the ECLAT strategy.

    FTECLAT discovers the complete set of fault-tolerant frequent patterns [1]_ in a transactional database, the
    patterns that are supported by enough transactions when each transaction may miss up to faultTolerance items
    of the pattern. As ECLAT does, it searches the prefix equivalence classes depth-first over a vertical layout of
    the database; instead of a tid-set, every pattern carries the number of its items that each transaction
    contains, from which its fault-tolerant support follows directly.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("FTECLAT", ...)``, which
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

    The complete program was written under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    FTECLAT searches the itemset lattice depth-first by prefix equivalence classes, as ECLAT does, but replaces the
    tid-set of a pattern by the vector of its present-item counts. The algorithm has the following steps.

    1. *Item supports.* One scan of the database counts the support of every item, and the items whose support is
       below itemSup are removed; since the item support of an item in any pattern cannot exceed its support in the
       database, no fault-tolerant frequent pattern contains a removed item.
    2. *Vertical layout.* The remaining items, in ascending order of support (ties by item), become the columns of
       a binary transaction-by-item matrix. Every pattern :math:`X` carries the vector whose entry for a
       transaction :math:`T` is :math:`|X \cap T|`, and :math:`sup_{\delta}(X)` is the number of entries that are at
       least :math:`|X| - \delta`.
    3. *Level 1.* Every remaining item is a candidate, and the items whose fault-tolerant support reaches minSup
       form the root equivalence class; an item is output only if minLength is at most 1.
    4. *Depth-first extension.* Within a class whose members share a prefix, every member :math:`X` is joined with
       each later member :math:`Y` into the candidate :math:`X \cup Y`, whose vector is the vector of :math:`X` plus
       the column of the last item of :math:`Y`. The candidate is kept if its fault-tolerant support is at least
       minSup and every item of it occurs in at least itemSup of the transactions that fault-tolerantly contain
       it; a kept candidate is output if it has at least minLength items, and the kept extensions of :math:`X`
       form a new class that is searched recursively when it has at least two members.
    5. *Pruning.* A candidate that fails minSup or itemSup is not extended; this is safe because adding an item to
       a pattern can only remove transactions that fault-tolerantly contain it, so :math:`sup_{\delta}` and the item
       supports are anti-monotone. Unlike FTApriori, the subsets of a candidate other than the two joined members are
       not checked.
    6. *Termination.* A branch ends when a class has fewer than two members, and the search ends when the root
       class is exhausted.

    *Invariant.* Every member of a class satisfies minSup and itemSup, its vector equals :math:`|X \cap T|` for
    every transaction, and its items are in ascending order of support, so that every pattern is generated at most
    once.

    *Running example* (the database of the Examples, minSup = 5, itemSup = 2, minLength = 2,
    :math:`\delta = 1`). After jam (support 1) is removed, the items are ordered butter (3), milk (4), bread (5),
    and each has fault-tolerant support 5. The class of butter yields (butter, milk) and (butter, bread), both with
    support 5, whose join (butter, milk, bread) has support 5, since every transaction contains at least two of
    the three items; the class of milk yields (milk, bread) with support 5. The candidates are the three items and
    four larger patterns, so :meth:`getNumberOfCandidates` returns 7, and the four patterns with at least two items
    are output.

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
    >>> from PAMI.faultTolerantFrequentPattern.basic.FTECLAT import FTECLAT
    >>> miner = FTECLAT(db, minSup=5, itemSup=2, minLength=2, faultTolerance=1)
    >>> miner.mine()
    Fault-Tolerant Frequent patterns were generated successfully using FTECLAT algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ('butter', 'bread') 5
    ('butter', 'milk') 5
    ('butter', 'milk', 'bread') 5
    ('milk', 'bread') 5

    Every reported pattern is supported by all five transactions when one missing item is tolerated; jam is not an item
    of a pattern since its support is below itemSup. The patterns can also be written to a file, or returned as a data
    frame with the columns ``Patterns`` and ``Support``:

    >>> miner.save("faultTolerantPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the arguments are read in the following order:

    .. code-block:: console

       $ python -m PAMI.faultTolerantFrequentPattern.basic.FTECLAT inputFile outputFile minSup itemSup minLength faultTolerance [sep]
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
        for transaction in self._Database:
            for item in transaction:
                self._mapSupport[item] = self._mapSupport.get(item, 0) + 1
        self._mapSupport = {k: v for k, v in self._mapSupport.items() if v >= self._itemSup}

    def _buildMatrix(self) -> Tuple[List[str], _np.ndarray]:
        """
        Builds the boolean transaction x candidate-item matrix with items ordered by support ascending
        (the ECLAT item ordering).

        :return: the ordered list of candidate item names and the ``|D| x nItems`` 0/1 matrix.
        :rtype: tuple(list, numpy.ndarray)
        """
        items = [k for k, _ in sorted(self._mapSupport.items(), key=lambda x: (x[1], x[0]))]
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

    def _recursive(self, members: List[Tuple[Tuple[int, ...], _np.ndarray]], items: List[str], matrix: _np.ndarray) -> None:
        """
        Depth-first ECLAT over a prefix-equivalence class. Every member shares the same prefix; member ``i`` is
        extended with the last item of each later member ``j`` and the fault-tolerant support of the union is the
        number of transactions whose present-item count reaches ``len(newItemset) - faultTolerance``.
        """
        c = self._faultTolerance
        minSup = self._minSup
        for i in range(len(members)):
            children: List[Tuple[Tuple[int, ...], _np.ndarray]] = []
            for j in range(i + 1, len(members)):
                candidate = members[i][0] + (members[j][0][-1],)
                self._recordCandidate(tuple(items[col] for col in candidate))
                presentCount = members[i][1] + matrix[:, candidate[-1]]
                support = int((presentCount >= len(candidate) - c).sum())
                if support >= minSup and self._itemSupported(candidate, presentCount, len(candidate), matrix):
                    if len(candidate) >= self._minLength:
                        self._finalPatterns[tuple(items[col] for col in candidate)] = support
                    children.append((candidate, presentCount))
            if len(children) > 1:
                self._recursive(children, items, matrix)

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

        items, matrix = self._buildMatrix()
        self._recordCandidates((item,) for item in items)
        if items:
            c = self._faultTolerance
            members: List[Tuple[Tuple[int, ...], _np.ndarray]] = []
            for j in range(len(items)):
                presentCount = matrix[:, j]
                support = int((presentCount >= 1 - c).sum())
                if support >= self._minSup:
                    if self._minLength <= 1:
                        self._finalPatterns[(items[j],)] = support
                    members.append(((j,), presentCount))
            if len(members) > 1:
                self._recursive(members, items, matrix)

        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Fault-Tolerant Frequent patterns were generated successfully using FTECLAT algorithm")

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
    if len(_ab._sys.argv) == 7 or len(_ab._sys.argv) == 8:
        if len(_ab._sys.argv) == 8:
            _ap = FTECLAT(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4],
                          _ab._sys.argv[5], _ab._sys.argv[6], _ab._sys.argv[7])
        if len(_ab._sys.argv) == 7:
            _ap = FTECLAT(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5], _ab._sys.argv[6])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.faultTolerantFrequentPattern.basic.FTECLAT inputFile outputFile minSup itemSup minLength faultTolerance [sep]")
        _ab._sys.exit(1)
