"""BinaryECLAT: frequent pattern mining in binary (one-hot) transactional databases.

The algorithm is implemented by the class :class:`BinaryECLAT`.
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

from typing import List, Tuple

import numpy as _np

from PAMI.frequentPattern._miner import EncodedDatabase, FrequentPatternMiner, Pattern, runFromCommandLine
from PAMI.frequentPattern.binary import _bitsets


class BinaryECLAT(FrequentPatternMiner):
    r"""Frequent pattern mining with ECLAT on a binary (one-hot) transactional database.

    BinaryECLAT discovers the complete set of frequent patterns in a binary transactional database, a 0/1 or
    boolean matrix whose rows are transactions and whose columns are items. Since ECLAT [1]_ works on the
    vertical layout of the database, the item columns of the matrix are already its input: the tid-set of an
    item is the bitset of its column, and the patterns are found by a depth-first search over the equivalence
    classes of patterns that share a prefix.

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
    verbose : bool, default=True
        Print a message when mining ends; False mines silently.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    BinaryApriori : Level-wise search over the same bitsets.
    BinaryFPGrowth : FP-growth on a binary database.
    ECLAT : ECLAT on a database of item tokens.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    Each frequent item is stored as a bitset (bit *t* is set if transaction *t* contains the item, stored in 64-bit
    words), and the support of an itemset is the pop-count of the bitwise AND of the bitsets of its items, computed
    for many candidates at once with NumPy.

    The frequent items are sorted by increasing support. Within an equivalence class, member *i* is extended with the
    last item of each later member *j*, and the bitset of the extension is the AND of the bitsets of *i* and *j*; all the
    extensions of member *i* are computed in one vectorised operation, and those whose support reaches minSup form the
    equivalence class of the next depth. Every item of the matrix and every extension tested is a candidate:
    :meth:`getNumberOfCandidates` counts them and :meth:`getCandidatePatterns` returns them.

    *Implementation.* The matrix is read as a list of transactions of item names, whose frequent items are encoded
    as the integers 0, 1, ... in increasing order of support (equal supports in column order), and the infrequent
    items are removed before any bitset is built. The bitsets of the frequent items are set in one vectorised NumPy
    operation, without a boolean matrix of all the items, and the patterns are handled as tuples of integers. The
    items of a pattern are listed in increasing order of support.

    *Invariant.* The members of an equivalence class share all their items but the last, and row *i* of the bitsets
    of the class is the AND of the bitsets of the items of member *i*; hence the bitset of the extension of member
    *i* with member *j* is the AND of rows *i* and *j*, and its support is the pop-count of that AND.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] M. J. Zaki, "Scalable algorithms for association mining," *IEEE Transactions on Knowledge and Data
       Engineering*, vol. 12, no. 3, pp. 372-390, 2000. https://doi.org/10.1109/69.846291

    Examples
    --------
    The running example in one-hot form, with one column per item:

    >>> import pandas as pd
    >>> db = pd.DataFrame({"bread": [1, 1, 1, 1, 1], "butter": [0, 1, 1, 0, 1],
    ...                    "jam": [0, 0, 0, 1, 0], "milk": [1, 1, 0, 1, 1]})
    >>> from PAMI.frequentPattern.binary.BinaryECLAT import BinaryECLAT
    >>> miner = BinaryECLAT(db, minSup=3)
    >>> miner.mine()
    Frequent patterns were generated successfully using BinaryECLAT algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ('bread',) 5
    ('butter',) 3
    ('butter', 'bread') 3
    ('milk',) 4
    ('milk', 'bread') 4

    A NumPy array gives the same patterns over the items ``item1`` to ``item4``:

    >>> miner = BinaryECLAT(db.to_numpy(), minSup=0.6)
    >>> miner.mine()
    Frequent patterns were generated successfully using BinaryECLAT algorithm
    >>> len(miner.getPatterns())
    5
    >>> miner.getPatternsAsDataFrame().shape
    (5, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the
    frequent patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.frequentPattern.binary.BinaryECLAT inputFile outputFile minSup [sep]

    The input file is a 0/1 matrix, one transaction per line.
    """

    _name = 'BinaryECLAT'
    _message = 'Frequent patterns were generated successfully using {name} algorithm '

    def _readDatabase(self) -> List[List[str]]:
        """Read the matrix as a list of transactions; keep the names of its columns for :meth:`_encode`."""
        transactions, self._columns = _bitsets.readTransactions(self._iFile, self._sep)
        return transactions

    def _encode(self, transactions: List[List[str]], minSup: float) -> EncodedDatabase:
        """Encode the frequent items in increasing order of support, equal supports in column order.

        Every column of the matrix is a candidate of size one.
        """
        columns = self.__dict__.pop('_columns', [])
        return _bitsets.ColumnDatabase(transactions, minSup, columns, increasingSupport=True)

    def _search(self, database: EncodedDatabase, minSup: float) -> List[Tuple[Pattern, int]]:
        supports = database.supports
        found: List[Tuple[Pattern, int]] = [((i,), s) for i, s in enumerate(supports)]
        count = len(supports)
        if count > 1:
            bitsets = _bitsets.packTransactions(database.transactions, count)
            self._extend([(i,) for i in range(count)], bitsets, minSup, found)
        return found

    def _extend(self, members: List[Pattern], bitsets: _np.ndarray, minSup: float, found: list) -> None:
        """Add to ``found`` every frequent pattern that extends a member of an equivalence class.

        Parameters
        ----------
        members : list of tuple of int
            The members of the class, which share all their items but the last; their items are in increasing code.
        bitsets : numpy.ndarray
            Row ``i`` is the bitset of member ``i``.
        """
        candidate = self._candidate
        count = len(members)
        for i in range(count - 1):
            member = members[i]
            extensions = [member + other[-1:] for other in members[i + 1:]]
            for pattern in extensions:
                candidate(pattern)
            joined = bitsets[i + 1:] & bitsets[i]
            supports = _bitsets.supports(joined)
            keep = _np.flatnonzero(supports >= minSup)
            if keep.size == 0:
                continue
            children = []
            for position, support in zip(keep.tolist(), supports[keep].tolist()):
                pattern = extensions[position]
                children.append(pattern)
                found.append((pattern, support))
            if len(children) > 1:
                self._extend(children, joined[keep], minSup, found)


if __name__ == "__main__":
    runFromCommandLine(BinaryECLAT, 'PAMI.frequentPattern.binary.BinaryECLAT')
