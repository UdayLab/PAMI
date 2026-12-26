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
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1] is a proportion of the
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("MaxFPGrowth", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``verbose``: True or False.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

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

    An FP-tree is a prefix tree whose root is empty and whose every other node stores an item and a count. The
    conditional pattern base of an item :math:`x` with respect to a suffix :math:`S` is the multiset of prefix
    paths of the nodes of :math:`x` in the FP-tree of :math:`S`, each counted as often as its node; its FP-tree is
    the conditional FP-tree of :math:`\{x\} \cup S`. The conditional maximal patterns of :math:`S` are the known
    maximal patterns that contain :math:`S` (the conditional MFI-tree of :math:`S` in [1]_). A candidate is a
    pattern whose support the algorithm computes and compares with minSup: every item of the database and every
    item of every conditional pattern base, with its suffix. :meth:`getNumberOfCandidates` counts the candidates,
    and :meth:`getCandidatePatterns` returns them when ``keepCandidates`` is set.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    MaxFPGrowth performs the pattern growth of FP-growth, but tests the largest pattern that a conditional tree can
    yield against the maximal patterns found so far before it mines the tree, and reports only maximal patterns.
    The algorithm has the following steps.

    1. *Support of the items.* One scan of the database counts the support of every item; the infrequent items are
       removed, and the frequent items are encoded as integers in decreasing order of support (see
       :class:`~PAMI.frequentPattern._miner.EncodedDatabase`).
    2. *Construction of the FP-tree.* The FP-tree is the parallel-list tree of
       :class:`~PAMI.frequentPattern.basic.FPGrowth.FPGrowth`, built once per distinct transaction with its
       multiplicity.
    3. *Subset pruning.* The items of a (conditional) tree are processed from the bottom of the tree upwards, that
       is, in increasing order of support. For an item, the pattern :math:`P` (the suffix of the tree plus the
       item) and the locally frequent items :math:`E` of its conditional pattern base are formed. If
       :math:`P \cup E` is a subset of a conditional maximal pattern, the item is skipped, since every pattern of
       its branch is a subset of :math:`P \cup E` and hence not maximal.
    4. *Growth.* Otherwise, if :math:`E` is empty, :math:`P` is maximal; if not, the conditional FP-tree of
       :math:`P`, restricted to :math:`E`, is mined recursively. The items outside :math:`E` are removed safely,
       since no frequent pattern contains them together with :math:`P`. A conditional tree that is a single path
       yields only the suffix plus all the items of the path, which is maximal unless a conditional maximal pattern
       contains it.
    5. *Conditional maximal patterns.* Each recursive call receives the maximal patterns of its parent that contain
       its new item and returns the maximal patterns it found, which the parent adds to its own list, so that a
       test scans a short list. The patterns are integer bitmasks of their items, so that a subset test is one
       ``&`` and one comparison, and the nodes of a processed item need not be removed, since the prefix paths of
       the items processed later never pass through them.
    6. *Termination.* The search ends when every item of the FP-tree has been processed. The items of a reported
       pattern are in decreasing order of support, each followed by a tab, and :meth:`getPatterns` returns the
       complete set of maximal frequent patterns with their supports.

    *Invariant.* Every path of a conditional tree lists its items in increasing code, and its items have smaller
    codes than every item of the suffix. Since the items are processed in decreasing code, when item :math:`x` of
    the tree of suffix :math:`S` is processed, every maximal pattern that contains :math:`S \cup \{x\}` and an item
    of larger code has been found and is in the list of :math:`S`; hence a pattern reported as maximal is maximal,
    and no maximal pattern found later is a superset of one found earlier.

    *Running example* (the database of the Examples, minSup = 3). The first scan gives the supports bread 5,
    milk 4, butter 3 and jam 1, so jam is removed. The FP-tree has the path bread:5, milk:4, butter:2 and a second
    branch bread:5, butter:1. Butter is processed first: its conditional pattern base {(bread, milk):2, (bread):1}
    gives the local supports bread 3 and milk 2, so :math:`E` = {bread}; the conditional tree is the single path
    bread:3, and (bread, butter) is maximal with support 3. Milk is processed next: its base {bread:4} gives the
    single path bread:4, and (bread, milk) is maximal with support 4. Bread alone is contained in a maximal pattern
    and is skipped. The candidates are the four items, (bread, butter), (milk, butter) and (bread, milk), so
    :meth:`getNumberOfCandidates` returns 7, and two maximal frequent patterns are found.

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
