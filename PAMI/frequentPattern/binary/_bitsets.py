# Input and bitsets of the algorithms that mine a binary (one-hot) matrix: BinaryApriori, BinaryECLAT and
# BinaryFPGrowth.
#
# readTransactions() reads every input form of these algorithms (a NumPy array, a data frame of 0/1 columns, a data
# frame with a column Transactions, or a file) as a list of transactions of item names, which the shared base class
# PAMI.frequentPattern._miner encodes; ColumnDatabase encodes the items in the order of the columns of the matrix, the
# order in which BinaryApriori and BinaryECLAT search them. packTransactions() stores the encoded transactions as
# bitsets.
#
# The transactions of an item are stored as a row of unsigned 64-bit words in which the bit of every transaction
# that contains the item is one. The transactions of a pattern are the bitwise AND of the rows of its items, and
# its support is the number of ones in the result. The ones are counted with numpy.bitwise_count (NumPy 2.0 and
# later), which uses the population count instruction of the processor; older NumPy versions use a table with
# the number of ones of every byte.

__copyright__ = """
Copyright (C)  2026 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU Affero General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU Affero General Public License for more details.

     You should have received a copy of the GNU Affero General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import re as _re
import os as _os
from itertools import chain as _chain

import numpy as _np
import pandas as _pd

from PAMI import _databaseIO as _dbIO
from PAMI.frequentPattern._miner import EncodedDatabase

# The candidates of a level are evaluated in groups of about this many words (2 MB), so that the temporary
# arrays stay in the cache of the processor and the memory does not grow with the number of candidates.
chunkWords = 1 << 18


def _peekHeader(path, sep):
    """
    True if the first line of a matrix file holds a value other than 0 and 1, which makes it a header of item names.
    """
    with _dbIO.openDatabase(path, sep) as f:
        first = f.readline().strip()
    if not first:
        return False
    tokens = first.split() if sep in ('\t', ' ', '') else first.split(sep)
    for token in tokens:
        # 01 and +1 are names of items, whereas numpy.savetxt writes 1 as 1.000000000000000000e+00
        if not _re.fullmatch(r'[01](\.0*)?([eE][+-]?0+)?', token.strip()):
            return True
    return False


def _loadMatrix(path, delimiter, skiprows=0):
    """The numbers of a matrix file; numpy.loadtxt itself accepts only a separator of one character."""
    if delimiter is None or len(delimiter) == 1:
        return _np.loadtxt(path, delimiter=delimiter, skiprows=skiprows, ndmin=2)
    with _dbIO.openDatabase(path, delimiter) as f:
        return _np.loadtxt([line.replace(delimiter, '\t') for line in f], delimiter='\t', skiprows=skiprows, ndmin=2)


def readTransactions(iFile, sep='\t'):
    """
    To read a binary transactional database as a list of transactions of item names.

    A cell of the matrix is read as True if it is not 0 (``numpy.ndarray.astype(bool)``), so that 0/1, bool and other
    numbers are all accepted.

    :param iFile: a two-dimensional NumPy array (items ``item1``, ``item2``, ... in column order), a data frame of 0/1
                  columns (the column labels are the item names), a data frame with a column ``Transactions`` of
                  lists of items or of strings of items separated by ``sep``, or the name of a file. A text file holds
                  a 0/1 matrix, its values separated by ``sep`` (any whitespace when ``sep`` is a tab or a space) and
                  its first line a header of item names if it holds a value other than 0 and 1; a parquet, feather,
                  json, jsonl or xlsx file is read as a data frame.
    :type iFile: numpy.ndarray or pandas.DataFrame or str or os.PathLike
    :param sep: separator of the values of a line of a text file, and of the items in a string of ``Transactions``
    :type sep: str
    :return: the transactions, one per row of the matrix and each a list of distinct item names in column order, and
             the names of all the items (the columns), including those that occur in no transaction. Both are empty
             if the matrix has no cell.
    :rtype: tuple
    """
    if isinstance(iFile, _os.PathLike):
        iFile = _os.fspath(iFile)
    if isinstance(iFile, str) and not _dbIO.isTextFile(iFile):
        iFile = _dbIO.readDataFrame(iFile)
    if isinstance(iFile, _np.ndarray):
        matrix = iFile
        names = ['item' + str(j + 1) for j in range(matrix.shape[1])] if matrix.ndim == 2 else []
    elif isinstance(iFile, _pd.DataFrame):
        if iFile.empty:
            return [], []
        columns = iFile.columns.values.tolist()
        if 'Transactions' in columns:
            rows = [[str(i) for i in x] if isinstance(x, (list, tuple, set, frozenset, _np.ndarray))
                    else str(x).split(sep) for x in iFile['Transactions'].tolist()]
            rows = [list(dict.fromkeys(i for i in row if i)) for row in rows]
            vocabulary = sorted(set(_chain.from_iterable(rows)))
            return (rows, vocabulary) if vocabulary else ([], [])
        matrix = iFile.to_numpy()
        names = [str(c) for c in columns]
    elif isinstance(iFile, str):
        delimiter = None if sep in ('\t', ' ', '') else sep
        if _peekHeader(iFile, sep):
            with _dbIO.openDatabase(iFile, sep) as f:
                header = f.readline().strip()
            matrix = _loadMatrix(iFile, delimiter, 1)
            # the name of an item may hold a space if the names are separated by tabs
            names = header.split('\t' if delimiter is None and '\t' in header else delimiter)
            names = [name.strip() for name in names if name.strip()]
            if delimiter is None and matrix.size and matrix.shape[1] == 1 and len(names) > 1:
                names = [header]                                       # the only name, which holds spaces
            if matrix.size and len(names) != matrix.shape[1]:
                raise ValueError(f"the header names {len(names)} items, but the matrix has {matrix.shape[1]} columns")
        else:
            matrix = _loadMatrix(iFile, delimiter)
            names = ['item' + str(j + 1) for j in range(matrix.shape[1])]
    else:
        raise TypeError("iFile must be a numpy.ndarray, a pandas.DataFrame or a path to a binary matrix file")
    matrix = _np.asarray(matrix)
    if matrix.ndim != 2 or matrix.size == 0:
        return [], []
    names = [str(n) for n in names]
    rows, columns = _np.nonzero(matrix.astype(bool, copy=False))
    tokens = _np.asarray(names, dtype=object)[columns].tolist()
    ends = _np.cumsum(_np.bincount(rows, minlength=matrix.shape[0])).tolist()
    transactions = [tokens[start:end] for start, end in zip([0] + ends[:-1], ends)]
    if len(set(names)) < len(names):        # two columns of the same name are one item
        transactions = [list(dict.fromkeys(t)) for t in transactions]
    return transactions, names


class ColumnDatabase(EncodedDatabase):
    """
    A binary database whose frequent items are encoded in the order of the columns of the matrix.

    It is an :class:`~PAMI.frequentPattern._miner.EncodedDatabase` (infrequent items removed, the items of a
    transaction distinct and in increasing code), except for the order of the codes: item 0 is the first frequent
    column, item 1 the next one, and so on, or, if ``increasingSupport`` is True, the frequent items in increasing
    order of support, those of equal support in column order. ``allItems`` holds every column, in column order,
    including the columns that occur in no transaction.

    :param database: the transactions, each a list of distinct item names
    :type database: list
    :param minSup: the minimum support, as a number of transactions
    :type minSup: int or float
    :param columns: the names of the items, in column order
    :type columns: list
    :param increasingSupport: True to encode the items in increasing order of support
    :type increasingSupport: bool
    """

    __slots__ = ()

    def __init__(self, database, minSup, columns, increasingSupport=False):     # noqa: D107 (no super().__init__)
        counts = {}
        get = counts.get
        for transaction in database:
            for item in transaction:
                counts[item] = get(item, 0) + 1
        frequent = [item for item in dict.fromkeys(columns) if get(item, 0) >= minSup and item in counts]
        if increasingSupport:
            frequent.sort(key=counts.__getitem__)          # a stable sort: equal supports stay in column order
        code = {item: i for i, item in enumerate(frequent)}
        self.names = frequent
        self.supports = [counts[item] for item in frequent]
        self.numberOfTransactions = len(database)
        self.allItems = list(dict.fromkeys(columns))
        get = code.get
        transactions = []
        for transaction in database:
            encoded = sorted(c for c in map(get, transaction) if c is not None)
            if encoded:
                transactions.append(tuple(encoded))
        self.transactions = transactions


def packTransactions(transactions, numberOfItems):
    """
    To store the transactions of every item as a bitset.

    :param transactions: the encoded transactions, each a sequence of distinct item codes in [0, numberOfItems)
    :type transactions: list
    :param numberOfItems: the number of items
    :type numberOfItems: int
    :return: the bitsets, one row of unsigned 64-bit words per item; bit t of row i is one if transaction t contains
             item i
    :rtype: numpy.ndarray
    """
    numberOfWords = max(1, -(-len(transactions) // 64))
    packed = _np.zeros((numberOfItems, numberOfWords), dtype=_np.uint64)
    lengths = _np.fromiter(map(len, transactions), dtype=_np.intp, count=len(transactions))
    total = int(lengths.sum())
    if total:
        codes = _np.fromiter(_chain.from_iterable(transactions), dtype=_np.intp, count=total)
        tids = _np.repeat(_np.arange(len(transactions), dtype=_np.intp), lengths)
        bits = _np.left_shift(_np.uint64(1), (tids & 63).astype(_np.uint64))
        _np.bitwise_or.at(packed, (codes, tids >> 6), bits)
    return packed


def packItems(boolMatrix):
    """
    To store every column of a boolean matrix as a bitset.

    :param boolMatrix: the matrix with one row per transaction and one column per item
    :type boolMatrix: numpy.ndarray
    :return: the bitsets with one row per item, as unsigned 64-bit words
    :rtype: numpy.ndarray
    """
    packed = _np.packbits(boolMatrix, axis=0)  # shape (number of bytes, number of items)
    numberOfBytes, numberOfItems = packed.shape
    numberOfWords = -(-numberOfBytes // 8)
    padded = _np.zeros((numberOfItems, numberOfWords * 8), dtype=_np.uint8)
    padded[:, :numberOfBytes] = packed.T
    return padded.view(_np.uint64)


if hasattr(_np, 'bitwise_count'):
    def supports(bitsets):
        """
        The number of ones in every row of the given bitsets

        :param bitsets: the bitsets with one row per pattern
        :type bitsets: numpy.ndarray
        :return: the support of every pattern
        :rtype: numpy.ndarray
        """
        return _np.bitwise_count(bitsets).sum(axis=1, dtype=_np.int64)
else:  # pragma: no cover
    _onesInByte = _np.unpackbits(_np.arange(256, dtype=_np.uint8)[:, None], axis=1).sum(axis=1).astype(_np.uint8)

    def supports(bitsets):
        """
        The number of ones in every row of the given bitsets

        :param bitsets: the bitsets with one row per pattern
        :type bitsets: numpy.ndarray
        :return: the support of every pattern
        :rtype: numpy.ndarray
        """
        asBytes = _np.ascontiguousarray(bitsets).view(_np.uint8)
        return _onesInByte[asBytes].sum(axis=1, dtype=_np.int64)


def intersect(bitsets, left, right, minSup):
    """
    To get the support of every candidate, and the bitsets of the candidates that are frequent.

    Candidate i is the pattern of row left[i] joined with the pattern of row right[i].

    :param bitsets: the bitsets of the patterns of the previous level, one row per pattern
    :type bitsets: numpy.ndarray
    :param left: the row of the first pattern of every candidate
    :type left: list
    :param right: the row of the second pattern of every candidate
    :type right: list
    :param minSup: the minimum support
    :type minSup: int or float
    :return: the support of every candidate, and the bitsets of the frequent candidates in the order of the candidates
    :rtype: tuple
    """
    left = _np.asarray(left, dtype=_np.intp)
    right = _np.asarray(right, dtype=_np.intp)
    counts = _np.empty(len(left), dtype=_np.int64)
    step = max(1, chunkWords // max(1, bitsets.shape[1]))
    frequent = []
    for start in range(0, len(left), step):
        stop = start + step
        candidates = bitsets[left[start:stop]]
        candidates &= bitsets[right[start:stop]]
        found = supports(candidates)
        counts[start:stop] = found
        keep = found >= minSup
        if keep.any():
            frequent.append(candidates[keep])
    if frequent:
        return counts, _np.concatenate(frequent)
    return counts, _np.empty((0, bitsets.shape[1]), dtype=bitsets.dtype)
