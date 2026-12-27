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

from typing import List, Tuple

from PAMI.frequentPattern._miner import EncodedDatabase, FrequentPatternMiner, Pattern, runFromCommandLine
from PAMI.frequentPattern.binary import _bitsets


class BinaryApriori(FrequentPatternMiner):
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("BinaryApriori", ...)``,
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

    A binary transactional database is a matrix whose rows are transactions and whose columns are items; row
    :math:`t` contains item :math:`x` if its entry in column :math:`x` is 1 (or True). The bitset of a pattern
    :math:`X` has bit *t* set if transaction *t* contains :math:`X`, so that :math:`sup(X)` is its pop-count and the
    bitset of :math:`X \cup Y` is the bitwise AND of those of :math:`X` and :math:`Y`. A candidate is a pattern
    generated by the algorithm and tested against minSup, either by computing its support or by the subset test;
    every column of the matrix is a candidate of length one. :meth:`getNumberOfCandidates` counts the candidates,
    and :meth:`getCandidatePatterns` returns them when ``keepCandidates`` is set. The problem of mining frequent
    patterns as the first step of association-rule mining was introduced in [2]_.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    BinaryApriori searches the itemset lattice level by level, as Apriori does, and computes the supports of all
    the candidates of a level with vectorised bitwise operations on packed bitsets. The algorithm has the following
    steps.

    1. *Reading and encoding.* The matrix is read as a list of transactions of item names. One pass counts the
       support of every column; the infrequent items are removed, and the frequent items are encoded as the
       integers 0, 1, ... in column order (not in order of support).
    2. *Bitsets of the items.* The bitsets of the frequent items are set in one vectorised NumPy operation, in
       64-bit words, without a boolean matrix of all the items.
    3. *Candidate generation.* The frequent items form the first level. Two frequent *k*-itemsets that share their
       first :math:`k - 1` items are joined into a candidate of length :math:`k + 1`, and from length 3 on a
       candidate is dropped if one of its *k*-subsets other than the two patterns joined is not frequent. The
       pruning is safe since, by the downward-closure property, a pattern with an infrequent subset cannot be
       frequent.
    4. *Support computation.* The bitset of a candidate is the AND of the bitsets of the two patterns joined, and
       its support is the pop-count. The candidates of a level are intersected in groups of about 2 MB of bitsets,
       so that the memory does not grow with the number of candidates, and the bitsets of the frequent candidates
       are kept for the next level.
    5. *Termination.* The search stops when a level has fewer than two frequent patterns or yields no candidate
       that passes the subset test. The items of a pattern are listed in column order, and :meth:`getPatterns`
       returns the complete set of frequent patterns.

    *Invariant.* At level *k* the patterns are sorted tuples of item codes in lexicographic order, and row *i* of the
    bitsets of the level is the AND of the bitsets of the items of pattern *i*. Hence the patterns that share their
    first *k* - 1 items are contiguous, and the bitset of a candidate is the AND of the rows of the two patterns
    joined.

    *Running example* (the one-hot database of the Examples, minSup = 3). The column supports are bread 5,
    butter 3, jam 1 and milk 4, so jam is removed and bread, butter and milk receive the codes 0, 1 and 2. Writing
    bit *t* as the *t*-th digit from the left, the bitsets are bread 11111, butter 01101 and milk 11011. Level 2
    joins the items into (bread, butter), (bread, milk) and (butter, milk), with the supports 3, 4 and 2, so
    (butter, milk) is infrequent. Level 3 joins (bread, butter) and (bread, milk) into (bread, butter, milk), which
    is a candidate but is dropped by the subset test since (butter, milk) is infrequent. Hence
    :meth:`getNumberOfCandidates` returns 8 (four columns, three pairs and one triple), and five frequent patterns
    are found.

    References
    ----------
    .. [1] R. Agrawal and R. Srikant, "Fast algorithms for mining association rules," in *Proc. 20th Int. Conf. on
       Very Large Data Bases (VLDB)*, 1994, pp. 487-499. https://www.vldb.org/conf/1994/P487.PDF
    .. [2] R. Agrawal, T. Imieliński and A. Swami, "Mining association rules between sets of items in large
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

    _name = 'BinaryApriori'
    _message = 'Frequent patterns were generated successfully using {name} algorithm '

    def _readDatabase(self) -> List[List[str]]:
        """Read the matrix as a list of transactions; keep the names of its columns for :meth:`_encode`."""
        transactions, self._columns = _bitsets.readTransactions(self._iFile, self._sep)
        return transactions

    def _encode(self, transactions: List[List[str]], minSup: float) -> EncodedDatabase:
        """Encode the frequent items in column order; every column of the matrix is a candidate of size one."""
        columns = self.__dict__.pop('_columns', [])
        return _bitsets.ColumnDatabase(transactions, minSup, columns)

    def _search(self, database: EncodedDatabase, minSup: float) -> List[Tuple[Pattern, int]]:
        supports = database.supports
        found: List[Tuple[Pattern, int]] = [((i,), s) for i, s in enumerate(supports)]
        if len(supports) < 2:
            return found
        candidate = self._candidate
        level: List[Pattern] = [(i,) for i in range(len(supports))]
        bitsets = _bitsets.packTransactions(database.transactions, len(supports))
        size = 2                                      # the length of the candidates of this level
        while len(level) > 1:
            previous = set(level) if size > 2 else None
            left: List[int] = []
            right: List[int] = []
            joined: List[Pattern] = []
            count = len(level)
            start = 0
            while start < count:
                # the patterns that share their first size - 2 items are contiguous, since the level is sorted
                prefix = level[start][:-1]
                stop = start + 1
                while stop < count and level[stop][:-1] == prefix:
                    stop += 1
                for a in range(start, stop):
                    first = level[a]
                    for b in range(a + 1, stop):
                        pattern = first + level[b][-1:]
                        candidate(pattern)
                        # the subsets without one of the last two items are the two patterns joined
                        if previous is not None and any(
                                pattern[:r] + pattern[r + 1:] not in previous for r in range(size - 2)):
                            continue
                        left.append(a)
                        right.append(b)
                        joined.append(pattern)
                start = stop
            if not joined:
                break
            counts, bitsets = _bitsets.intersect(bitsets, left, right, minSup)
            level = []
            for pattern, support in zip(joined, counts.tolist()):
                if support >= minSup:
                    level.append(pattern)
                    found.append((pattern, support))
            size += 1
        return found


if __name__ == "__main__":
    runFromCommandLine(BinaryApriori, 'PAMI.frequentPattern.binary.BinaryApriori')
