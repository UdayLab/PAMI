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

from typing import List

from PAMI.frequentPattern._miner import FrequentPatternMiner, runFromCommandLine
from PAMI.frequentPattern.basic.FPGrowth import FPGrowth as _FPGrowth
from PAMI.frequentPattern.binary import _bitsets


class BinaryFPGrowth(FrequentPatternMiner):
    r"""Frequent pattern mining with FP-growth on a binary (one-hot) transactional database.

    BinaryFPGrowth discovers the complete set of frequent patterns in a binary transactional database, a 0/1 or
    boolean matrix whose rows are transactions and whose columns are items. It reads the matrix as it is,
    obtains the items of every transaction from one ``numpy.nonzero`` pass, and then mines the patterns with the
    frequent-pattern growth (FP-growth) procedure [1]_, without generating candidates.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("BinaryFPGrowth", ...)``,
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

    A binary transactional database is a matrix whose rows are transactions and whose columns are items; row
    :math:`t` contains item :math:`x` if its entry in column :math:`x` is 1 (or True). An FP-tree is a prefix tree
    whose root is empty and whose every other node stores an item and a count. The conditional pattern base of an
    item :math:`x` with respect to a suffix :math:`S` is the multiset of prefix paths of the nodes of :math:`x` in
    the FP-tree of :math:`S`, each counted as often as its node; its FP-tree is the conditional FP-tree of
    :math:`\{x\} \cup S`. A candidate is a pattern whose support the algorithm computes and compares with minSup:
    every column of the matrix and every item of every conditional pattern base, with its suffix. Unlike
    :class:`BinaryApriori` and :class:`BinaryECLAT`, this class does not use bitsets.
    :meth:`getNumberOfCandidates` counts the candidates, and :meth:`getCandidatePatterns` returns them when
    ``keepCandidates`` is set.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    BinaryFPGrowth converts the matrix into transactions of item names and then runs the search of
    :class:`~PAMI.frequentPattern.basic.FPGrowth.FPGrowth` unchanged. The algorithm has the following steps.

    1. *Reading.* The matrix is read as a list of transactions, each the list of the names of the columns whose
       entry is nonzero, obtained from one ``numpy.nonzero`` pass.
    2. *Support of the items.* The shared base class counts the support of every item, removes the infrequent
       items, since no superset of an infrequent item is frequent, and encodes the frequent items as integers in
       decreasing order of support (ties in order of name).
    3. *Construction of the FP-tree.* Every transaction, reduced to its frequent items in increasing code, is
       inserted as a path from the root; identical transactions are inserted once with their multiplicity. The tree
       is stored in parallel lists (item, count and parent of every node) instead of one object per node, and a
       header table lists the nodes of every item.
    4. *Pattern growth.* For every item :math:`x` of the tree of a suffix :math:`S`, the support of
       :math:`\{x\} \cup S` is the sum of the counts of the nodes of :math:`x`. The local support of every item of
       the conditional pattern base of :math:`x` is computed, the items below minSup are removed, since no frequent
       pattern contains them together with :math:`\{x\} \cup S`, and the conditional FP-tree is mined recursively.
       When a conditional tree is a single path, every combination of its nodes is a frequent pattern with the count
       of its deepest node, and no further recursion is made.
    5. *Termination.* A branch ends when a conditional pattern base has no locally frequent item. The items of a
       pattern are listed in decreasing order of support, and :meth:`getPatterns` returns the complete set of
       frequent patterns.

    *Invariant.* Every path of a (conditional) FP-tree lists its items in decreasing support, and the count of a node
    is the number of transactions (of the conditional database) whose prefix is the path from the root to the node;
    hence the support of a pattern that extends the suffix of a conditional tree with an item is the sum of the
    counts of the nodes of the item in that tree.

    *Running example* (the one-hot database of the Examples, minSup = 3). The column supports are bread 5,
    butter 3, jam 1 and milk 4, so jam is removed and bread, milk and butter receive the codes 0, 1 and 2. The
    FP-tree has the path bread:5, milk:4, butter:2 and a second branch bread:5, butter:1. The conditional pattern
    base of milk is {bread:4}, which yields (bread, milk) with support 4; that of butter is
    {(bread, milk):2, (bread):1}, in which milk has the local support 2 and is removed, so only (bread, butter),
    with support 3, is found. The candidates are the four columns, (bread, milk), (bread, butter) and
    (milk, butter), so :meth:`getNumberOfCandidates` returns 7, and five frequent patterns are found.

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
    ('bread', 'butter') 3
    ('bread', 'milk') 4
    ('butter',) 3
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

    _name = 'BinaryFPGrowth'
    _message = 'Frequent patterns were generated successfully using {name} algorithm '

    def _readDatabase(self) -> List[List[str]]:
        """Read the matrix as a list of transactions, each a list of the names of its items."""
        return _bitsets.readTransactions(self._iFile, self._sep)[0]

    # the search of FPGrowth, on the encoded database
    _search = _FPGrowth._search
    _grow = _FPGrowth._grow


if __name__ == "__main__":
    runFromCommandLine(BinaryFPGrowth, 'PAMI.frequentPattern.binary.BinaryFPGrowth')
