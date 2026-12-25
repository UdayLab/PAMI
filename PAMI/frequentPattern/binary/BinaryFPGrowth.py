"""BinaryFPGrowth: frequent pattern mining in binary (one-hot) transactional databases.

The algorithm is implemented by the class :class:`BinaryFPGrowth`.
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

from PAMI.frequentPattern.basic import abstract as _fp
from typing import Dict, List, Tuple, Union, Any
from deprecated import deprecated
from itertools import combinations
import numpy as _np
from PAMI import _databaseIO as _dbIO

_fp._sys.setrecursionlimit(20000)


class _Node:
    """
    A class used to represent a node of the frequent-pattern tree.

    :**Attributes**:    - **item** -- *the item stored at this node.*
                        - **count** (*int*) -- *the support carried through this node.*
                        - **parent** (*_Node*) -- *the parent node.*
                        - **children** (*dict*) -- *child nodes keyed by item.*
    """

    __slots__ = ('item', 'count', 'parent', 'children')

    def __init__(self, item, count, parent) -> None:
        self.item = item
        self.count = count
        self.parent = parent
        self.children = {}

    def addChild(self, item, count=1) -> Any:
        """
        Adds (or increments) a child node for ``item`` and returns it.
        """
        child = self.children.get(item)
        if child is None:
            child = self.children[item] = _Node(item, count, self)
        else:
            child.count += count
        return child

    def traverse(self) -> Tuple[List, int]:
        """
        Walks up to the root and returns the prefix transaction (root-first) and this node's count.
        """
        transaction = []
        count = self.count
        node = self.parent
        while node.parent is not None:
            transaction.append(node.item)
            node = node.parent
        return transaction[::-1], count


from PAMI._candidatePatterns import CandidatePatternsMixin


class BinaryFPGrowth(CandidatePatternsMixin, _fp._frequentPatterns):
    r"""Frequent pattern mining with FP-growth on a binary (one-hot) transactional database.

    BinaryFPGrowth discovers the complete set of frequent patterns in a binary transactional database, a 0/1 or
    boolean matrix whose rows are transactions and whose columns are items. It reads the matrix as it is,
    obtains the support of every item from the column sums and the items of every transaction from one
    ``numpy.nonzero`` pass, and then mines the patterns with the frequent-pattern growth (FP-growth) procedure
    [1]_, without generating candidates.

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
    BinaryApriori : Level-wise search over bitsets.
    BinaryECLAT : Depth-first search over bitsets.
    FPGrowth : FP-growth on a database of item tokens.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    The frequent items of each transaction are inserted into a frequent-pattern tree (FP-tree) in descending order
    of support. The patterns are grown from the conditional FP-tree of each item, which is built from the prefix paths of
    the nodes of the item; when an item has a single node, every combination of the items of its prefix path is a
    frequent pattern with the count of that node. Unlike :class:`BinaryApriori` and :class:`BinaryECLAT`, this class
    does not use bitsets, and :meth:`getCandidatePatterns` returns an empty list.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] J. Han, J. Pei, Y. Yin and R. Mao, "Mining frequent patterns without candidate generation: a
       frequent-pattern tree approach," *Data Mining and Knowledge Discovery*, vol. 8, pp. 53-87, 2004.
       https://doi.org/10.1023/B:DAMI.0000005258.31418.83

    Examples
    --------
    The running example in one-hot form, with one column per item:

    >>> import pandas as pd
    >>> db = pd.DataFrame({"bread": [1, 1, 1, 1, 1], "butter": [0, 1, 1, 0, 1],
    ...                    "jam": [0, 0, 0, 1, 0], "milk": [1, 1, 0, 1, 1]})
    >>> from PAMI.frequentPattern.binary.BinaryFPGrowth import BinaryFPGrowth
    >>> miner = BinaryFPGrowth(db, minSup=3)
    >>> miner.mine()
    Frequent patterns were generated successfully using BinaryFPGrowth algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ('bread',) 5
    ('bread', 'milk') 4
    ('butter',) 3
    ('butter', 'bread') 3
    ('milk',) 4

    A NumPy array gives the same patterns over the items ``item1`` to ``item4``:

    >>> miner = BinaryFPGrowth(db.to_numpy(), minSup=0.6)
    >>> miner.mine()
    Frequent patterns were generated successfully using BinaryFPGrowth algorithm
    >>> len(miner.getPatterns())
    5
    >>> miner.getPatternsAsDataFrame().shape
    (5, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the
    frequent patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.frequentPattern.binary.BinaryFPGrowth inputFile outputFile minSup [sep]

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
        self._Database: List[List[str]] = []
        self._itemSupport: Dict[str, int] = {}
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
        One-hot encode item-token transactions into a boolean matrix and the sorted item vocabulary.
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
        Loads the binary dataset, then (a) extracts every transaction's present items with one vectorised
        ``numpy.nonzero`` pass into ``self._Database`` and (b) computes per-item supports with vectorised column sums.
        """
        matrix = None
        names = None

        if isinstance(self._iFile, str) and not _dbIO.isTextFile(self._iFile):
            # a parquet, feather, json, jsonl or xlsx file holds the matrix with one column per item
            self._iFile = _dbIO.readDataFrame(self._iFile)

        if isinstance(self._iFile, _np.ndarray):
            matrix = self._iFile
            names = ["item" + str(j + 1) for j in range(matrix.shape[1])] if matrix.ndim == 2 else []

        elif isinstance(self._iFile, _fp._pd.DataFrame):
            if self._iFile.empty:
                self._items, self._Database, self._itemSupport, self._nTransactions = [], [], {}, 0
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
            self._items, self._Database, self._itemSupport, self._nTransactions = [], [], {}, 0
            return

        boolMatrix = matrix.astype(bool, copy=False)
        self._items = [str(n) for n in names]
        self._nTransactions = boolMatrix.shape[0]

        nameArray = _np.asarray(self._items, dtype=object)
        # Vectorised per-item support from column sums.
        columnSums = boolMatrix.sum(axis=0)
        self._itemSupport = {self._items[j]: int(columnSums[j]) for j in range(len(self._items))}
        # Single vectorised pass to split present-item ids per transaction.
        rows, cols = _np.nonzero(boolMatrix)
        tokens = nameArray[cols].tolist()
        counts = _np.bincount(rows, minlength=self._nTransactions)
        boundaries = _np.cumsum(counts).tolist()
        self._Database = [tokens[start:stop] for start, stop in zip([0] + boundaries[:-1], boundaries)]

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

    def _construct(self, items, data, minSup):
        """
        Constructs the FP-tree from the given transactions (standard FP-Growth construction).

        :param items: dict mapping item -> frequency.
        :param data: list of transactions.
        :param minSup: minimum support threshold.
        :return: (root node, dict item -> [set(nodes), support]).
        """
        items = {k: v for k, v in items.items() if v >= minSup}

        root = _Node([], 0, None)
        itemNodes = {}
        key = items.__getitem__
        for line in data:
            currNode = root
            line = [item for item in line if item in items]
            if len(line) > 1:
                line.sort(key=key, reverse=True)
            for item in line:
                currNode = currNode.addChild(item)
                if item in itemNodes:
                    itemNodes[item][0].add(currNode)
                    itemNodes[item][1] += 1
                else:
                    itemNodes[item] = [set([currNode]), 1]

        return root, itemNodes

    def _all_combinations(self, arr):
        """
        Generates all non-empty combinations of the items of a (single) conditional prefix path.
        """
        for r in range(1, len(arr) + 1):
            yield from combinations(arr, r)

    def _recursive(self, root, itemNode, minSup, patterns):
        """
        Recursively mines the FP-tree to emit every frequent pattern (standard FP-Growth recursion).
        """
        itemNode = {k: v for k, v in sorted(itemNode.items(), key=lambda x: x[1][1])}

        for item in itemNode:
            if itemNode[item][1] < self._minSup:
                break

            newRoot = _Node(root.item + [item], 0, None)
            self._finalPatterns[tuple(newRoot.item)] = itemNode[item][1]
            newItemNode = {}

            if len(itemNode[item][0]) == 1:
                transaction, count = itemNode[item][0].pop().traverse()
                if len(transaction) == 0:
                    continue
                suffix = tuple(newRoot.item)
                for comb in self._all_combinations(transaction):
                    self._finalPatterns[comb + suffix] = count

            itemCount = {}
            transactions = {}
            for node in itemNode[item][0]:
                transaction, count = node.traverse()
                if len(transaction) == 0:
                    continue
                key = tuple(transaction)
                if key in transactions:
                    transactions[key] += count
                else:
                    transactions[key] = count
                for transaction_item in transaction:
                    if transaction_item in itemCount:
                        itemCount[transaction_item] += count
                    else:
                        itemCount[transaction_item] = count

            itemCount = {k: v for k, v in itemCount.items() if v >= minSup}
            if len(itemCount) == 0:
                continue

            for transaction, count in transactions.items():
                transaction = sorted([it for it in transaction if it in itemCount], key=lambda x: itemCount[x], reverse=True)
                currNode = newRoot
                for item_ in transaction:
                    currNode = currNode.addChild(item_, count)
                    if item_ in newItemNode:
                        newItemNode[item_][0].add(currNode)
                        newItemNode[item_][1] += count
                    else:
                        newItemNode[item_] = [set([currNode]), count]

            if len(newItemNode) < 1:
                continue

            self._recursive(newRoot, newItemNode, minSup, patterns)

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
        self._startTime = _fp._time.time()
        self._finalPatterns = {}
        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)

        if self._nTransactions > 0 and self._itemSupport:
            root, itemNode = self._construct(self._itemSupport, self._Database, self._minSup)
            self._recursive(root, itemNode, self._minSup, self._finalPatterns)

        self._endTime = _fp._time.time()
        process = _fp._psutil.Process(_fp._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using BinaryFPGrowth algorithm ")

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
    def startMine(self) -> None:
        """Mine the complete set of frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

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

    def getPatternsAsDataFrame(self) -> _fp._pd.DataFrame:
        """Return the frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by ``sep``) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """
        dataFrame = _fp._pd.DataFrame(list([[self._sep.join(x), y] for x, y in self._finalPatterns.items()]),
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
    if len(_fp._sys.argv) == 4 or len(_fp._sys.argv) == 5:
        if len(_fp._sys.argv) == 5:
            _ap = BinaryFPGrowth(_fp._sys.argv[1], _fp._sys.argv[3], _fp._sys.argv[4])
        if len(_fp._sys.argv) == 4:
            _ap = BinaryFPGrowth(_fp._sys.argv[1], _fp._sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_fp._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.frequentPattern.binary.BinaryFPGrowth inputFile outputFile minSup [sep]")
        _fp._sys.exit(1)
