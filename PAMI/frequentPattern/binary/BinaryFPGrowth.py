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
    the nodes of the item; when a conditional tree is a single path, every combination of the items of the path is a
    frequent pattern with the count of its deepest node. Unlike :class:`BinaryApriori` and :class:`BinaryECLAT`, this
    class does not use bitsets, and no candidates are generated level by level; as in
    :class:`~PAMI.frequentPattern.basic.FPGrowth.FPGrowth`, :meth:`getNumberOfCandidates` counts the patterns whose
    support is tested, namely every item of the matrix and every item of every conditional pattern base.

    *Implementation.* The matrix is read as a list of transactions of item names, which the shared base class encodes as
    integers in decreasing order of support. The search is the one of
    :class:`~PAMI.frequentPattern.basic.FPGrowth.FPGrowth`, whose FP-tree is stored in parallel lists instead of one
    object per node, and identical transactions are inserted into the tree once with their count. The items of a
    pattern are listed in decreasing order of support.

    *Invariant.* Every path of a (conditional) FP-tree lists its items in decreasing support, and the count of a node
    is the number of transactions (of the conditional database) whose prefix is the path from the root to the node;
    hence the support of a pattern that extends the suffix of a conditional tree with an item is the sum of the
    counts of the nodes of the item in that tree.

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
