"""BinaryApriori: frequent pattern mining in binary (one-hot) transactional databases.

The algorithm is implemented by the class :class:`BinaryApriori`.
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
"""

from PAMI.frequentPattern.basic import abstract as _ab
from typing import Dict, List, Tuple, Union
from itertools import combinations as _combinations
from deprecated import deprecated
import numpy as _np


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI.frequentPattern.binary import _bitsets


class BinaryApriori(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Frequent pattern mining with Apriori on a binary (one-hot) transactional database.

    BinaryApriori discovers the complete set of frequent patterns in a binary transactional database, a 0/1 or
    boolean matrix whose rows are transactions and whose columns are items, such as the one-hot data frames
    produced by ``mlxtend`` or ``pandas.get_dummies``. It follows the level-wise search of Apriori [1]_, but it
    reads the matrix as it is instead of a file of item tokens, and it counts the support of the candidates of a
    level with vectorised bitwise operations.

    Parameters
    ----------
    iFile : numpy.ndarray, pandas.DataFrame, str or os.PathLike
        Input binary transactional database, in which rows are transactions and columns are items. It is one of: a
        two-dimensional NumPy array of 0/1 or bool values, whose items are named ``item1``, ``item2``, ... in column
        order; a data frame of 0/1 or bool values, whose column labels are the item names; a data frame with a
        column ``Transactions`` of lists of items, or of strings holding the items separated by ``sep``, which is
        one-hot encoded; or the name of a text file (txt, csv, tsv or any
        unknown extension) holding a 0/1 matrix with the values of a row separated by ``sep``, or by any whitespace
        when ``sep`` is a tab or a space. The first line of a text file is a header of item names if it contains a
        value other than 0 and 1; otherwise the items are named ``item1``, ``item2``, .... A parquet, feather, json,
        jsonl or xlsx file is read as a data frame with one column per item.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1) is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the values in a line of a matrix file and of the items in a string of the ``Transactions``
        column; it also joins the items of a pattern in :meth:`getPatternsAsDataFrame`.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    BinaryECLAT : Depth-first search over the same bitsets.
    BinaryFPGrowth : FP-growth on a binary database.
    Apriori : Apriori on a database of item tokens.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    The input is never converted into item-token transactions. Each item column is packed into a bitset
    (bit *t* is set if transaction *t* contains the item, stored in 64-bit words), and the support of an itemset is the
    pop-count of the bitwise AND of the bitsets of its items, computed for many candidates at once with NumPy.

    The frequent items form the first level. Two frequent patterns of length *k* are joined into a candidate of length
    *k* + 1 only if they share their first *k* - 1 items (in column order), and from length 3 on a candidate is dropped if
    one of its subsets of length *k* is not frequent. The bitsets of the frequent patterns of a level are kept for the
    next level.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] R. Agrawal, T. Imieliński and A. Swami, "Mining association rules between sets of items in large
       databases," in *Proc. ACM SIGMOD*, 1993, pp. 207-216. https://doi.org/10.1145/170035.170072

    Examples
    --------
    The running example in one-hot form, with one column per item:

    >>> import pandas as pd
    >>> db = pd.DataFrame({"bread": [1, 1, 1, 1, 1], "butter": [0, 1, 1, 0, 1],
    ...                    "jam": [0, 0, 0, 1, 0], "milk": [1, 1, 0, 1, 1]})
    >>> from PAMI.frequentPattern.binary.BinaryApriori import BinaryApriori
    >>> miner = BinaryApriori(db, minSup=3)
    >>> miner.mine()
    Frequent patterns were generated successfully using BinaryApriori algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ('bread',) 5
    ('bread', 'butter') 3
    ('bread', 'milk') 4
    ('butter',) 3
    ('milk',) 4

    A NumPy array gives the same patterns over the items ``item1`` to ``item4``:

    >>> miner = BinaryApriori(db.to_numpy(), minSup=0.6)
    >>> miner.mine()
    Frequent patterns were generated successfully using BinaryApriori algorithm
    >>> len(miner.getPatterns())
    5
    >>> miner.getPatternsAsDataFrame().shape
    (5, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the
    frequent patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.frequentPattern.binary.BinaryApriori inputFile outputFile minSup [sep]

    The input file is a 0/1 matrix, one transaction per line.
    """

    _minSup = float()
    _startTime = float()
    _endTime = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()

    def __init__(self, iFile, minSup, sep="\t") -> None:
        super().__init__(iFile, minSup, sep)
        self._items: List[str] = []
        self._packed = None          # uint64 bitsets, shape (nItems, nWords); row j is item j
        self._nTransactions = 0

    def _peekHeader(self, path: str) -> bool:
        """
        Returns True if the first line of ``path`` contains a token that is not 0 or 1 (a non-numeric item name or
        a numeric one such as 25), in which case it is treated as a header row carrying the item names.
        """
        with _dbIO.openDatabase(path, self._sep) as f:
            first = f.readline().strip()
        if not first:
            return False
        delimiter = None if self._sep in ('\t', ' ', '') else self._sep
        tokens = first.split() if delimiter is None else first.split(delimiter)
        for tok in tokens:
            try:
                value = float(tok)
            except ValueError:
                return True
            if value not in (0.0, 1.0):
                return True
        return False

    def _matrixFromTransactions(self, transactions: List[List[str]]) -> Tuple[_np.ndarray, List[str]]:
        """
        One-hot encode a list of item-token transactions into a boolean matrix and the sorted item vocabulary.
        """
        vocabulary = sorted({item for row in transactions for item in row})
        position = {item: idx for idx, item in enumerate(vocabulary)}
        matrix = _np.zeros((len(transactions), len(vocabulary)), dtype=bool)
        for rowIdx, row in enumerate(transactions):
            for item in row:
                matrix[rowIdx, position[item]] = True
        return matrix, vocabulary

    def _creatingItemSets(self) -> None:
        """
        Loads the binary dataset from the supported input forms, stores the item names in ``self._items`` and the
        bit-packed item columns in ``self._packed``. Each row of ``self._packed`` is the bitset of one item.
        """
        matrix = None
        names = None

        if isinstance(self._iFile, str) and not _dbIO.isTextFile(self._iFile):
            # a parquet, feather, json, jsonl or xlsx file holds the matrix with one column per item
            self._iFile = _dbIO.readDataFrame(self._iFile)

        if isinstance(self._iFile, _np.ndarray):
            matrix = self._iFile
            names = ["item" + str(j + 1) for j in range(matrix.shape[1])] if matrix.ndim == 2 else []

        elif isinstance(self._iFile, _ab._pd.DataFrame):
            if self._iFile.empty:
                self._items, self._nTransactions = [], 0
                self._packed = _np.empty((0, 0), dtype=_np.uint8)
                return
            columns = self._iFile.columns.values.tolist()
            if 'Transactions' in columns:
                rows = [[str(i) for i in x] if isinstance(x, (list, tuple, set, frozenset, _np.ndarray))
                        else str(x).split(self._sep) for x in self._iFile['Transactions'].tolist()]
                rows = [[i for i in row if i] for row in rows]
                matrix, names = self._matrixFromTransactions(rows)
            else:
                matrix = self._iFile.to_numpy()
                names = [str(c) for c in columns]

        elif isinstance(self._iFile, str):
            delimiter = None if self._sep in ('\t', ' ', '') else self._sep
            if self._peekHeader(self._iFile):
                with _dbIO.openDatabase(self._iFile, self._sep) as f:
                    header = f.readline().strip()
                names = header.split() if delimiter is None else header.split(delimiter)
                matrix = _np.loadtxt(self._iFile, delimiter=delimiter, skiprows=1, ndmin=2)
            else:
                matrix = _np.loadtxt(self._iFile, delimiter=delimiter, ndmin=2)
                names = ["item" + str(j + 1) for j in range(matrix.shape[1])]
        else:
            raise TypeError("iFile must be a numpy.ndarray, a pandas.DataFrame or a path to a binary matrix file")

        matrix = _np.asarray(matrix)
        if matrix.ndim != 2 or matrix.size == 0:
            self._items, self._nTransactions = [], 0
            self._packed = _np.empty((0, 0), dtype=_np.uint8)
            return

        boolMatrix = matrix.astype(bool, copy=False)
        self._items = [str(n) for n in names]
        self._nTransactions = boolMatrix.shape[0]
        # Pack each item column along the transaction axis -> bitset per item (row j).
        self._packed = _bitsets.packItems(boolMatrix)

    def _convert(self, value: Union[int, float, str]) -> Union[int, float]:
        """
        To convert the user specified minSup value into an absolute support count.

        :param value: user specified minSup value
        :type value: int or float or str
        :return: converted minSup
        :rtype: int or float
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (self._nTransactions * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (self._nTransactions * value)
            else:
                value = int(value)
        return value

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
    def startMine(self) -> None:
        """Mine the complete set of frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of frequent patterns from the input database.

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
        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)

        if self._nTransactions == 0 or self._packed.shape[0] == 0:
            self._endTime = _ab._time.time()
            process = _ab._psutil.Process(_ab._os.getpid())
            self._memoryUSS = process.memory_full_info().uss
            self._memoryRSS = process.memory_info().rss
            print("Frequent patterns were generated successfully using BinaryApriori algorithm ")
            return

        names = self._items
        record = self._recordCandidate

        # ---- Level 1: frequent single items ----
        itemSupports = _bitsets.supports(self._packed)               # support of every item, vectorised
        self._recordCandidates((item,) for item in names)
        frequentCols = _np.where(itemSupports >= self._minSup)[0]    # ascending column indices

        # Per-itemset state for the current level:
        #   indexTuples : sorted tuples of integer column ids (used for join / prune)
        #   nameTuples  : the same itemsets as tuples of item names
        #   bitsets     : row-major uint64 bitsets, bitsets[i] is the AND of itemset i's rows
        indexTuples: List[Tuple[int, ...]] = [(int(c),) for c in frequentCols]
        nameTuples: List[Tuple[str, ...]] = [(names[c],) for c in frequentCols]
        bitsets = self._packed[frequentCols]
        for c in frequentCols:
            self._finalPatterns[(names[c],)] = int(itemSupports[c])

        # ---- Levels k >= 2: apriori join + prune, batched AND + pop-count ----
        k = 2
        while len(indexTuples) > 1:
            prevFreq = set(indexTuples)
            leftIdx: List[int] = []
            rightIdx: List[int] = []
            candTuples: List[Tuple[int, ...]] = []

            m = len(indexTuples)
            i = 0
            while i < m:
                # Items sharing the same (k-2)-prefix are contiguous because indexTuples is sorted.
                j = i + 1
                prefix = indexTuples[i][:-1]
                while j < m and indexTuples[j][:-1] == prefix:
                    j += 1
                for a in range(i, j):
                    indexA = indexTuples[a]
                    nameA = nameTuples[a]
                    for b in range(a + 1, j):
                        last = indexTuples[b][-1]
                        candidate = indexA + (last,)
                        record(nameA + (names[last],))
                        if k > 2:
                            # Prune: every (k-1)-subset of the candidate must be frequent.
                            if any(sub not in prevFreq for sub in _combinations(candidate, k - 1)):
                                continue
                        leftIdx.append(a)
                        rightIdx.append(b)
                        candTuples.append(candidate)
                i = j

            if not candTuples:
                break

            # Support of every surviving candidate with batched bitwise-AND + pop-count. The candidates are
            # evaluated in chunks, and only the bitsets of the frequent ones are kept for the next level.
            supports, bitsets = _bitsets.intersect(bitsets, leftIdx, rightIdx, self._minSup)

            nextTuples: List[Tuple[int, ...]] = []
            nextNames: List[Tuple[str, ...]] = []
            for pos in _np.where(supports >= self._minSup)[0]:
                candidate = candTuples[pos]
                nextTuples.append(candidate)
                nameTuple = nameTuples[leftIdx[pos]] + (names[candidate[-1]],)
                nextNames.append(nameTuple)
                self._finalPatterns[nameTuple] = int(supports[pos])

            if not nextTuples:
                break
            indexTuples = nextTuples
            nameTuples = nextNames
            k += 1

        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using BinaryApriori algorithm ")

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
        """Return the frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by ``sep``) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """
        dataFrame = _ab._pd.DataFrame(list([[self._sep.join(x), y] for x, y in self._finalPatterns.items()]),
                                      columns=['Patterns', 'Support'])
        return dataFrame

    def save(self, oFile: str, seperator="\t", fileFormat: str = "csv") -> None:
        r"""Write the frequent patterns to a file.

        Parameters
        ----------
        oFile : str or os.PathLike
            Name of the output file.
        seperator : str, default='\t'
            Separator of the items of a pattern in a csv, tsv or txt file.
        fileFormat : str, default='csv'
            Format of the output file: ``'csv'``, ``'tsv'``, ``'txt'``, ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` or ``'xlsx'``.
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), oFile, fileFormat)
            return
        with open(oFile, 'w') as f:
            for x, y in self._finalPatterns.items():
                x = seperator.join(x)
                f.write(f"{x}:{y}\n")

    def getPatterns(self) -> Dict[Tuple[str, ...], int]:
        """Return the frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = BinaryApriori(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = BinaryApriori(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.frequentPattern.binary.BinaryApriori inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
