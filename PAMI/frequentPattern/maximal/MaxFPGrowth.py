"""MaxFPGrowth: maximal frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`MaxFPGrowth`.
"""

__copyright__ = """
Copyright (C)  2021 Rage Uday Kiran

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


from typing import Dict, Iterable, List, Tuple

from PAMI.frequentPattern._miner import (EncodedDatabase, FrequentPatternMiner, Pattern, TextSaveMixin,
                                         runFromCommandLine)
from PAMI.frequentPattern.basic.FPGrowth import _Tree


def _subsumed(mask: int, maximal: List[int]) -> bool:
    """True if the pattern of bitmask ``mask`` is a subset of one of the patterns of bitmasks ``maximal``."""
    for other in maximal:
        if other & mask == mask:
            return True
    return False


class MaxFPGrowth(TextSaveMixin, FrequentPatternMiner):
    r"""Maximal frequent pattern mining with the FPMax (MaxFP-growth) algorithm.

    MaxFPGrowth [1]_ discovers the complete set of maximal frequent patterns in a transactional database, the
    frequent patterns that have no frequent proper superset. It grows the patterns from a frequent-pattern tree
    (FP-tree) as FP-growth does, and keeps the maximal patterns found so far, the maximal frequent itemsets (MFI),
    against which every conditional pattern base is tested, so that a branch whose patterns are all subsets of a
    known maximal pattern is not mined.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame with a column ``Transactions``
        whose values are lists of items (or strings of items separated by ``sep``). A text file holds one
        transaction per line, its items separated by ``sep``. The format of a file (csv, tsv, txt, parquet, feather,
        json, jsonl or xlsx) is detected from its extension; any other extension is read as text.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1) is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of a text file. The items of a pattern in :meth:`getPatterns` are always
        separated by a tab, and by a space in :meth:`getPatternsAsDataFrame`.
    verbose : bool, default=True
        Print a message when mining ends; False mines silently.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    GenMax : Maximal patterns by backtracking search over tid-sets.
    MaxMiner : Maximal patterns with look-ahead superset-frequency pruning.
    FPGrowth : All frequent patterns from an FP-tree.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended. A frequent pattern :math:`X` is maximal if no proper superset of :math:`X` is
    frequent. Every frequent pattern is a subset of a maximal frequent pattern, but the supports of the subsets are not
    recoverable from the maximal patterns.

    The frequent items of each transaction are inserted into the FP-tree in descending order of support, and the
    items of a (conditional) tree are processed from the bottom of the tree upwards, that is, in increasing order of
    support. For an item, the pattern :math:`P` (the suffix of the tree plus the item) and the frequent items
    :math:`E` of its conditional pattern base are formed; if :math:`P \cup E` is a subset of a known maximal
    pattern, the item is skipped. Otherwise, if :math:`E` is empty, :math:`P` is maximal; if not, its conditional
    FP-tree is mined recursively. A conditional tree that is a single path yields one candidate, the suffix plus
    all the items of the path, which is maximal unless a known maximal pattern contains it. No candidates are
    generated level by level; :meth:`getNumberOfCandidates` counts the patterns whose support is tested, namely
    every item of the database and every item of every conditional pattern base.

    *Conditional maximal patterns.* As in FPMax, the subset tests of the conditional tree of a suffix :math:`S`
    need only the known maximal patterns that contain :math:`S` (the conditional MFI-tree of :math:`S` in [1]_).
    Each recursive call receives those of its parent that contain its new item and returns the maximal patterns it
    found, which the parent adds to its own list, so that a test scans a short list.

    *Implementation.* Items are encoded as integers in decreasing order of support (see
    :class:`~PAMI.frequentPattern._miner.EncodedDatabase`), and an FP-tree is the parallel-list tree of
    :class:`~PAMI.frequentPattern.basic.FPGrowth.FPGrowth`, built once per distinct transaction. The known maximal
    patterns are integer bitmasks of their items, so that a subset test is one ``&`` and one comparison, and the
    nodes of a processed item need not be removed, since the prefix paths of the items processed later never pass
    through them. The items of a reported pattern are in decreasing order of support, each followed by a tab.

    *Invariant.* Every path of a conditional tree lists its items in increasing code, and its items have smaller
    codes than every item of the suffix. Since the items are processed in decreasing code, when item :math:`x` of
    the tree of suffix :math:`S` is processed, every maximal pattern that contains :math:`S \cup \{x\}` and an item
    of larger code has been found and is in the list of :math:`S`; hence a pattern reported as maximal is maximal,
    and no maximal pattern found later is a superset of one found earlier.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] G. Grahne and J. Zhu, "High Performance Mining of Maximal Frequent itemSets," in *Proc. SIAM Workshop on
       High Performance Data Mining (HPDM)*, 2003.
       http://users.encs.concordia.ca/~grahne/papers/hpdm03.pdf

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.maximal.MaxFPGrowth import MaxFPGrowth
    >>> miner = MaxFPGrowth(db, minSup=3)
    >>> miner.mine()
    Maximal Frequent patterns were generated successfully using MaxFp-Growth algorithm
    >>> sorted(miner.getPatterns().items())
    [('bread\tbutter\t', 3), ('bread\tmilk\t', 4)]

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("patterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (2, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the
    maximal frequent patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.frequentPattern.maximal.MaxFPGrowth inputFile outputFile minSup [sep]
    """

    _name = 'MaxFp-Growth'
    _message = 'Maximal Frequent patterns were generated successfully using MaxFp-Growth algorithm '
    _keyStyle = 'tab+'
    _frameSep = ' '
    _resultsTitle = 'Total number of Maximal Frequent Patterns'

    def _buildTree(self, paths: Iterable[Tuple[Tuple[int, ...], int]]) -> _Tree:
        """Return the FP-tree of ``paths``, pairs (items in increasing code, number of transactions)."""
        return _Tree(paths)

    def _search(self, database: EncodedDatabase, minSup: float) -> List[Tuple[Pattern, int]]:
        counts: Dict[Tuple[int, ...], int] = {}
        for t in database.transactions:                     # identical transactions share one insertion
            counts[t] = counts.get(t, 0) + 1
        found: List[Tuple[Pattern, int]] = []
        tree = self._buildTree(counts.items())
        del counts
        if tree.nodes:
            self._grow(tree, (), 0, [], minSup, found)
        return found

    def _grow(self, tree: _Tree, suffix: Pattern, suffixMask: int, local: List[int], minSup: float,
              found: list) -> List[int]:
        """Find the maximal patterns ``P + suffix`` of the conditional tree of ``suffix``.

        Parameters
        ----------
        tree : _Tree
            The conditional FP-tree of ``suffix``; it is not empty.
        suffix : tuple of int
            The suffix :math:`S`, in increasing code.
        suffixMask : int
            The bitmask of ``suffix``.
        local : list of int
            Bitmasks of the known maximal patterns that contain ``suffix``; the patterns found are appended.
        minSup : int or float
            Minimum support, as a number of transactions.
        found : list
            Receives the maximal patterns, as (encoded items, support).

        Returns
        -------
        list of int
            The bitmasks of the maximal patterns found by this call.
        """
        item, count, parent = tree.item, tree.count, tree.parent
        new: List[int] = []
        if tree.singlePath():
            # the only candidate is the whole path, whose support is the count of its deepest node
            mask = suffixMask
            for x in item[1:]:
                mask |= 1 << x
            if not _subsumed(mask, local):
                found.append((tuple(item[1:]) + suffix, count[-1]))
                local.append(mask)
                new.append(mask)
            return new
        header = tree.nodes
        for x in sorted(header, reverse=True):              # from the bottom of the tree upwards
            bit = 1 << x
            nodes = header[x]
            # the conditional pattern base of x: the prefix path of every node of x, with the count of the node,
            # and the support of every item in it (the items of the prefix paths have smaller codes than x)
            base: List[Tuple[List[int], int]] = []
            counts = [0] * x
            for n in nodes:
                c = count[n]
                path = []
                p = parent[n]
                while p > 0:
                    y = item[p]
                    path.append(y)
                    counts[y] += c
                    p = parent[p]
                if path:
                    base.append((path, c))
            mask = suffixMask | bit
            union = mask
            keep = set()
            tested = 0
            for y in range(x):
                s = counts[y]
                if s:
                    # the support of y + x + suffix is computed and tested: a candidate
                    tested += 1
                    if self._keepEncoded is not None:
                        self._keepEncoded.append((y, x) + suffix)
                    if s >= minSup:
                        keep.add(y)
                        union |= 1 << y
            self._candidatePatterns.count += tested
            if _subsumed(union, local):
                continue
            pattern = (x,) + suffix
            if not keep:
                found.append((pattern, sum(count[n] for n in nodes)))
                local.append(mask)
                new.append(mask)
                continue
            # a prefix path lists its items from the node upwards: reversed, they are in increasing code
            conditional = _Tree(([y for y in reversed(path) if y in keep], c) for path, c in base)
            sub = self._grow(conditional, pattern, mask, [m for m in local if m & bit], minSup, found)
            local.extend(sub)
            new.extend(sub)
        return new

    def printResults(self) -> None:
        """Print the number of maximal frequent patterns, the runtime and the memory (RSS and USS) of the last
        mining run."""
        print('Total number of Maximal Frequent Patterns: ' + str(len(self.getPatterns())))
        print('Runtime: ' + str(self.getRuntime()))
        print('Memory (RSS): ' + str(self.getMemoryRSS()))
        print('Memory (USS): ' + str(self.getMemoryUSS()))


if __name__ == "__main__":
    runFromCommandLine(MaxFPGrowth, 'PAMI.frequentPattern.maximal.MaxFPGrowth')
