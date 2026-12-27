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
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1] is a proportion of the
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
    keepCandidates : bool or None, default=None
        True keeps the candidates tested by :meth:`mine`, so that :meth:`getCandidatePatterns` can return them,
        and False does not keep them; None, the default, takes the class attribute ``keepCandidates``, which is
        False. Their number, :meth:`getNumberOfCandidates`, is counted in either case.

    Attributes
    ----------
    verbose : bool
        Whether :meth:`mine` prints a message when it ends.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("BinaryECLAT", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``verbose``: True or False.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``seperator`` of save() (use ``sep``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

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

    A binary transactional database is a matrix whose rows are transactions and whose columns are items; row
    :math:`t` contains item :math:`x` if its entry in column :math:`x` is 1 (or True). The bitset of a pattern
    :math:`X` has bit *t* set if transaction *t* contains :math:`X`, so that :math:`sup(X)` is its pop-count and the
    bitset of :math:`X \cup Y` is the bitwise AND of those of :math:`X` and :math:`Y`. An equivalence class is a set
    of frequent patterns that share all their items but the last. A candidate is a pattern whose support the
    algorithm computes and compares with minSup; every column of the matrix is a candidate of length one.
    :meth:`getNumberOfCandidates` counts the candidates, and :meth:`getCandidatePatterns` returns them when
    ``keepCandidates`` is set.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    BinaryECLAT performs the depth-first search of ECLAT over equivalence classes, and computes all the extensions
    of one member of a class with a single vectorised AND of packed bitsets. The algorithm has the following steps.

    1. *Reading and encoding.* The matrix is read as a list of transactions of item names. One pass counts the
       support of every column; the infrequent items are removed, and the frequent items are encoded as the
       integers 0, 1, ... in increasing order of support (equal supports in column order).
    2. *Bitsets of the items.* The bitsets of the frequent items are set in one vectorised NumPy operation, in
       64-bit words, without a boolean matrix of all the items; the frequent items form the class of the empty
       prefix.
    3. *Depth-first growth.* Within a class, member *i* is extended with the last item of each later member *j*,
       and the bitset of the extension is the AND of the bitsets of *i* and *j*; all the extensions of member *i*
       are computed in one NumPy operation, and those whose support reaches minSup form the class of the next
       depth, which is mined recursively when it has at least two members. Only frequent patterns are extended,
       which is safe since every superset of an infrequent pattern is infrequent.
    4. *Termination.* A branch ends when a class has fewer than two members. The items of a pattern are listed in
       increasing order of support, and :meth:`getPatterns` returns the complete set of frequent patterns.

    *Invariant.* The members of an equivalence class share all their items but the last, and row *i* of the bitsets
    of the class is the AND of the bitsets of the items of member *i*; hence the bitset of the extension of member
    *i* with member *j* is the AND of rows *i* and *j*, and its support is the pop-count of that AND.

    *Running example* (the one-hot database of the Examples, minSup = 3). The column supports are bread 5,
    butter 3, jam 1 and milk 4, so jam is removed and butter, milk and bread receive the codes 0, 1 and 2. Writing
    bit *t* as the *t*-th digit from the left, the bitsets are butter 01101, milk 11011 and bread 11111. Butter is
    extended first: one AND with the rows of milk and bread gives (butter, milk) with support 2, which is pruned,
    and (butter, bread) with support 3, which forms a class of one member. Milk is extended next and gives
    (milk, bread) with support 4. The candidates are the four columns and the three pairs, so
    :meth:`getNumberOfCandidates` returns 7, and five frequent patterns are found.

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
