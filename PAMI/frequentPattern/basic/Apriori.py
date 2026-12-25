"""Apriori: frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`Apriori`.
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

from collections import Counter as _Counter
from itertools import combinations as _combinations
from math import comb as _comb
from typing import Dict, Iterator, List, Sequence, Set, Tuple

from PAMI.frequentPattern._miner import EncodedDatabase, FrequentPatternMiner, Pattern, runFromCommandLine


def _extensions(level: Sequence[Pattern], frequent: Set[Pattern]) -> Iterator[Tuple[Pattern, List[int]]]:
    """Generate the candidates of the next level of a level-wise search, grouped by their first *k* items.

    The candidates of length *k* + 1 are the joins ``P + (a, b)`` of two frequent *k*-itemsets ``P + (a,)`` and
    ``P + (b,)``, ``a < b``, that share their first *k* - 1 items ``P``; a join is pruned when one of its other
    *k*-subsets is not frequent (the downward-closure property).

    Parameters
    ----------
    level : sequence of tuple of int
        The frequent *k*-itemsets, each a tuple of increasing codes, in lexicographic order.
    frequent : set of tuple of int
        The same itemsets, for the subset test.

    Yields
    ------
    head : tuple of int
        A frequent *k*-itemset ``P + (a,)``.
    extensions : list of int
        The items ``b > a`` for which ``head + (b,)`` is a candidate, in increasing order. Since the heads and
        their extensions are produced in lexicographic order, so are the candidates.
    """
    n = len(level)
    start = 0
    while start < n:
        prefix = level[start][:-1]
        end = start + 1
        while end < n and level[end][:-1] == prefix:
            end += 1
        if end - start > 1:
            lasts = [pattern[-1] for pattern in level[start:end]]
            k = len(prefix)
            for i in range(end - start - 1):
                head = level[start + i]
                if k:
                    # the subsets that drop an item of the prefix; the two generators are frequent already
                    extensions = [b for b in lasts[i + 1:]
                                  if all(head[:m] + head[m + 1:] + (b,) in frequent for m in range(k))]
                else:
                    extensions = lasts[i + 1:]
                if extensions:
                    yield head, extensions
        start = end



class Apriori(FrequentPatternMiner):
    r"""Frequent pattern mining with the Apriori algorithm.

    Apriori [1]_ discovers the complete set of frequent patterns in a transactional database by a breadth-first
    (level-wise) search. The frequent patterns of length *k* are joined into candidates of length *k* + 1, and only
    the candidates whose support reaches minSup are kept and extended in the next level, so that the downward-
    closure property bounds the search space.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. The format of a file (csv, tsv,
        txt, parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension is read as
        text.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1) is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of a text file, and of the items of a pattern in the output.
    verbose : bool, default=True
        Print a message when mining ends; False mines silently.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    Aprioribitset : Apriori with bit-vector tid-sets.
    FPGrowth : Pattern growth without candidate generation.
    ECLAT : Depth-first search over tid-sets.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    Level :math:`k + 1` joins two frequent *k*-itemsets that share their first *k* - 1 items into a candidate,
    discards a candidate as soon as one of its *k*-subsets is infrequent, and counts the support of the remaining
    candidates in one scan of the database. Every candidate whose support is counted, including all single items
    and the candidates found infrequent, is returned by :meth:`getCandidatePatterns`.

    *Implementation.* Items are encoded as integers in decreasing order of support, so that a pattern is a tuple of
    increasing codes and the frequent patterns of a level stay in lexicographic order without sorting. Identical
    transactions are stored once, with their multiplicity. Before each scan, every transaction is reduced to the
    items that occur in some candidate, and the transactions shorter than the candidates are dropped, so that the
    database shrinks from level to level. A transaction then adds its multiplicity to each candidate it contains:
    a short transaction enumerates its subsets of the candidate length and looks them up in the set of candidates
    (in C, with :func:`itertools.combinations` and :class:`collections.Counter`), whereas a transaction with more
    such subsets than there are candidates tests the candidates instead, in groups that share their first *k*
    items. The items of a pattern are listed in decreasing order of support.

    *Invariant.* At the start of level :math:`k + 1`, ``level`` holds exactly the frequent *k*-itemsets in
    lexicographic order, and the stored transactions, weighted by their multiplicities, contain every candidate of
    length :math:`k + 1` as often as the original database does; hence the count of a candidate after the scan is
    its support.

    The parameter ``memorySaver`` of :meth:`mine` is kept for compatibility. Since supports are counted on the
    database, no tid-set is stored in either setting, and both settings give the same patterns and candidates.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by P. Likhitha and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

    References
    ----------
    .. [1] R. Agrawal, T. Imieliński and A. Swami, "Mining association rules between sets of items in large databases," in *Proc. ACM SIGMOD*, 1993, pp. 207-216. https://doi.org/10.1145/170035.170072

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.basic.Apriori import Apriori
    >>> miner = Apriori(db, minSup=3)
    >>> miner.mine()  # doctest: +NORMALIZE_WHITESPACE
    Frequent patterns were generated successfully using Apriori algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ('bread',) 5
    ('bread', 'butter') 3
    ('bread', 'milk') 4
    ('butter',) 3
    ('milk',) 4

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("frequentPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (5, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to
    ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.frequentPattern.basic.Apriori inputFile outputFile minSup [sep]
    """

    _name = 'Apriori'
    _message = 'Frequent patterns were generated successfully using {name} algorithm '

    def mine(self, memorySaver: bool = True) -> None:
        """Mine the complete set of frequent patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.

        Parameters
        ----------
        memorySaver : bool, default=True
            Kept for compatibility; it has no effect, since the supports are counted on the database and no
            tid-set is stored.

        Raises
        ------
        ValueError
            If no input database was given.
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        super().mine()

    def save(self, oFile, seperator: str = '\t', fileFormat: str = 'csv') -> None:
        r"""Write the frequent patterns to a file.

        Parameters
        ----------
        oFile : str or os.PathLike
            Name of the output file.
        seperator : str, default='\t'
            Separator of the items of a pattern in a csv, tsv or txt file.
        fileFormat : str, default='csv'
            ``'csv'``, ``'tsv'`` or ``'txt'`` write one line per pattern, the items followed by ``:support``;
            ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` and ``'xlsx'`` write a table of the patterns.
        """
        super().save(oFile, seperator, fileFormat)


    def _search(self, database: EncodedDatabase, minSup: float) -> List[Tuple[Pattern, int]]:
        found: List[Tuple[Pattern, int]] = [((i,), s) for i, s in enumerate(database.supports)]
        level: List[Pattern] = [(i,) for i in range(len(database.supports))]
        transactions: Dict[Pattern, int] = _Counter(database.transactions)   # distinct transaction -> multiplicity
        record = self._candidate
        size = 1
        while len(level) > 1 and transactions:
            size += 1
            groups = list(_extensions(level, set(level)))
            if not groups:
                break
            candidates: List[Pattern] = [head + (b,) for head, extensions in groups for b in extensions]
            for c in candidates:
                record(c)
            items = set()                                # the items of some candidate
            for head, extensions in groups:
                items.update(head)
                items.update(extensions)
            transactions = self._reduce(transactions, items, size)
            # when every combination of these items is a candidate (always so at level 2), no lookup is needed
            complete = _comb(len(items), size) == len(candidates)
            counts = self._count(transactions, candidates, groups, size, complete)
            get = counts.get
            level = []
            for c in candidates:
                s = get(c, 0)
                if s >= minSup:
                    level.append(c)
                    found.append((c, s))
        return found

    @staticmethod
    def _reduce(transactions: Dict[Pattern, int], items: Set[int], size: int) -> Dict[Pattern, int]:
        """Keep, in each transaction, only the given items, and drop the transactions shorter than ``size``;
        transactions that become identical are merged and their multiplicities added."""
        keep = items.__contains__
        reduced: Dict[Pattern, int] = {}
        get = reduced.get
        for t, w in transactions.items():
            t = tuple(filter(keep, t))
            if len(t) >= size:
                reduced[t] = get(t, 0) + w
        return reduced

    @staticmethod
    def _count(transactions: Dict[Pattern, int], candidates: List[Pattern], groups, size: int,
               complete: bool) -> _Counter:
        """Return the number of transactions that contain each candidate; a candidate of support 0 is absent.

        ``complete`` tells that every combination of ``size`` items of the transactions is a candidate.
        """
        counts = _Counter()
        update = counts.update
        limit = len(candidates)
        contains = None if complete else set(candidates).__contains__
        for t, w in transactions.items():
            if _comb(len(t), size) <= limit:
                hits = _combinations(t, size) if complete else filter(contains, _combinations(t, size))
                if w == 1:
                    update(hits)                      # counted in C
                else:
                    for c in hits:
                        counts[c] += w
            else:
                present = set(t)
                issuperset = present.issuperset
                for head, extensions in groups:
                    if issuperset(head):
                        for b in extensions:
                            if b in present:
                                counts[head + (b,)] += w
        return counts


if __name__ == "__main__":
    runFromCommandLine(Apriori, 'PAMI.frequentPattern.basic.Apriori')
