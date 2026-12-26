"""GenMax: maximal frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`GenMax`.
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


from operator import itemgetter as _itemgetter
from typing import Callable, List, Tuple

from PAMI.frequentPattern import _tidsets
from PAMI.frequentPattern._miner import FrequentPatternMiner, Pattern, TextSaveMixin, runFromCommandLine
from PAMI.frequentPattern.closed.CHARM import _VerticalDatabase

_bySupport = _itemgetter(1)


def _subsumed(mask: int, maximal: List[int]) -> bool:
    """True if the pattern of bitmask ``mask`` is a subset of one of the patterns of bitmasks ``maximal``."""
    for other in maximal:
        if other & mask == mask:
            return True
    return False


class GenMax(TextSaveMixin, FrequentPatternMiner):
    r"""Maximal frequent pattern mining with the GenMax algorithm.

    GenMax [1]_ discovers the complete set of maximal frequent patterns in a transactional database, the frequent
    patterns that have no frequent proper superset. It is a backtracking depth-first search over the vertical
    layout of the database that prunes a branch as soon as the union of its head and its possible extensions is
    contained in a maximal pattern found earlier, so that the subsets of known maximal patterns are not explored.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GenMax", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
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
    MaxMiner : Maximal patterns with look-ahead superset-frequency pruning.
    MaxFPGrowth : Maximal patterns from an FP-tree.
    CHARM : Closed frequent patterns.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended. A frequent pattern :math:`X` is maximal if no proper superset of :math:`X` is
    frequent. Every frequent pattern is a subset of a maximal frequent pattern, but the supports of the subsets are not
    recoverable from the maximal patterns.

    The tid-set of a pattern :math:`X`, :math:`t(X)`, is the set of the indices of the transactions that contain
    :math:`X`, so that :math:`sup(X) = |t(X)|`. The diffset of an extension :math:`P \cup \{x\}` of a pattern
    :math:`P` is :math:`d(P \cup \{x\}) = t(P) \setminus t(P \cup \{x\})`, the transactions that contain the prefix
    but not the extension. The local maximal patterns of :math:`P` are the known maximal patterns that contain
    :math:`P`. A candidate is a pattern whose support the algorithm computes and compares with minSup: every single
    item and every pair of a pattern and one of its candidate items. :meth:`getNumberOfCandidates` counts the
    candidates, and :meth:`getCandidatePatterns` returns them when ``keepCandidates`` is set.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    GenMax is a backtracking depth-first search that computes the frequent extensions of a pattern before it
    descends, so that a branch whose largest possible pattern is already covered by a maximal pattern is skipped.
    The algorithm has the following steps.

    1. *Vertical database.* One scan encodes the database straight into the tid-lists of the frequent items (as
       for :class:`~PAMI.frequentPattern.closed.CHARM.CHARM`), without building encoded transactions; the
       infrequent items are removed, and the frequent items are encoded as integers in decreasing order of support
       and visited in increasing order of support.
    2. *Choice of the representation.* On a dense database, where the average support of the frequent items is at
       least half the number of transactions, the search runs over diffsets, with
       :math:`d(PXY) = d(PY) \setminus d(PX)` and :math:`sup(PXY) = sup(PX) - |d(PXY)|`, and over tid-sets
       otherwise. When the sets to be intersected are large, integer bitsets are used, and the tid-set search then
       serves dense data as well.
    3. *Backtracking with pruning.* For a pattern :math:`P` with candidate items :math:`C = \{x_1, \ldots, x_k\}`,
       the search visits :math:`P \cup \{x_i\}` for :math:`i = 1, \ldots, k`, and

       * stops as soon as :math:`P \cup \{x_i, \ldots, x_k\}` is a subset of a local maximal pattern, since every
         pattern of the remaining branches is then a subset of it and cannot be maximal;
       * computes the frequent extensions :math:`E` of :math:`P \cup \{x_i\}` among :math:`x_{i+1}, \ldots, x_k`
         (each pair tested is a candidate), and skips the branch if :math:`P \cup \{x_i\} \cup E` is a subset of a
         local maximal pattern;
       * otherwise adds :math:`P \cup \{x_i\}` to the maximal patterns if :math:`E` is empty, and searches it with
         the candidate items :math:`E`, sorted by increasing support, if not.

       Only frequent extensions are kept, which is safe since every superset of an infrequent pattern is
       infrequent.
    4. *Progressive focusing.* Each recursive call receives the local maximal patterns of its parent that contain
       its new item, and returns the maximal patterns it found, which the parent adds to its own; the subset tests
       therefore scan a small list instead of every maximal pattern found so far. The patterns of these tests are
       integer bitmasks of their items, so that a test is one ``&`` and one comparison.
    5. *Termination.* The search ends when the candidate items of the root are exhausted or subsumed. The items of a
       reported pattern are in decreasing order of support, and :meth:`getPatterns` returns the complete set of
       maximal frequent patterns with their supports.

    *Invariant.* When :math:`P \cup \{x_i\}` is visited, every maximal pattern that contains it together with an
    item visited before it, at this or an earlier level of the search, is in the local maximal patterns of
    :math:`P`. Hence a pattern without frequent extensions that is not a subset of a local maximal pattern is
    maximal, and no maximal pattern found later is a superset of one found earlier.

    *Running example* (the database of the Examples, minSup = 3). The average support of the frequent items bread 5,
    milk 4 and butter 3 is 4, at least half of the five transactions, but the tid-sets are small relative to the
    number of pairs, so the search runs over bitset tid-sets. Butter is visited first: (butter, milk) has support 2
    and is not an extension, whereas (butter, bread) has support 3, so butter is searched with the candidate item
    bread, and (bread, butter) has no further extension and is maximal. Milk is visited next: (milk, bread) has
    support 4 and is not covered by (bread, butter), so (bread, milk) is maximal. Bread alone is a subset of a
    local maximal pattern, so the search stops. The candidates are the four items and the three pairs, so
    :meth:`getNumberOfCandidates` returns 7, and two maximal frequent patterns are found.

    References
    ----------
    .. [1] K. Gouda and M. J. Zaki, "GenMax: An efficient algorithm for mining maximal frequent itemsets,"
       *Data Mining and Knowledge Discovery*, vol. 11, no. 3, pp. 223-242, 2005.
       https://doi.org/10.1007/s10618-005-0002-x

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.maximal.GenMax import GenMax
    >>> miner = GenMax(db, minSup=3)
    >>> miner.mine()
    Maximal Frequent patterns were generated successfully using GenMax algorithm
    >>> sorted(miner.getPatterns().items())
    [('bread\tbutter', 3), ('bread\tmilk', 4)]

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("patterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (2, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the
    maximal frequent patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.frequentPattern.maximal.GenMax inputFile outputFile minSup [sep]
    """

    _name = 'GenMax'
    _message = 'Maximal Frequent patterns were generated successfully using GenMax algorithm'
    _keyStyle = 'tab'
    _frameSep = ' '
    _resultsTitle = 'Total number of Maximal Frequent Patterns'

    def _encode(self, transactions: List[List[str]], threshold) -> _VerticalDatabase:
        database = _VerticalDatabase(transactions, threshold)
        return database

    def _search(self, database: _VerticalDatabase, minSup: float) -> List[Tuple[Pattern, int]]:
        supports, lists = database.supports, database.tidLists
        n = database.numberOfTransactions
        dense = bool(supports) and sum(supports) / len(supports) >= n / 2
        # The sets that the search intersects are the diffsets on dense data and the tid-sets otherwise. When they
        # are large, bitsets are faster; the tid-set search then serves dense data as well, because the cost of a
        # bitset intersection does not depend on the supports.
        bitsets = _tidsets.preferBitsets([n - s for s in supports] if dense else supports, n)
        diffsets = dense and not bitsets
        order = range(len(supports) - 1, -1, -1)             # increasing support is decreasing code
        if diffsets:
            everything = set(range(n))
            nodes = [(x, supports[x], everything.difference(lists[x])) for x in order]
            size = len
        else:
            vertical, size = _tidsets.vertical(dict(enumerate(lists)), n, bitsets)
            nodes = [(x, supports[x], vertical[x]) for x in order]
            del vertical
        database.tidLists = lists = []
        found: List[Tuple[Pattern, int]] = []
        self._backtrack((), 0, nodes, [], minSup, size, diffsets, found)
        return found

    def _backtrack(self, prefix: Pattern, prefixMask: int, nodes: list, local: List[int], minSup: float,
                   size: Callable, diffsets: bool, found: list) -> List[int]:
        """Find the maximal patterns that extend ``prefix`` with the items of ``nodes``.

        Parameters
        ----------
        prefix : tuple of int
            The items of the pattern :math:`P`.
        prefixMask : int
            The bitmask of ``prefix``.
        nodes : list of (int, int, set or int)
            The candidate items :math:`C` as (item, support of ``prefix`` and the item, its tid-set or its
            diffset with respect to ``prefix``), in increasing order of support.
        local : list of int
            Bitmasks of the known maximal patterns that contain ``prefix``; the patterns found are appended.
        minSup : int or float
            Minimum support, as a number of transactions.
        size : callable
            Gives the number of transactions of a tid-set.
        diffsets : bool
            True if ``nodes`` holds diffsets, False if it holds tid-sets.
        found : list
            Receives the maximal patterns, as (encoded items, support).

        Returns
        -------
        list of int
            The bitmasks of the maximal patterns found by this call.
        """
        candidate = self._candidate
        count = len(nodes)
        reach = [0] * (count + 1)                  # reach[i]: the bitmask of the candidate items from i on
        for k in range(count - 1, -1, -1):
            reach[k] = reach[k + 1] | (1 << nodes[k][0])
        new: List[int] = []
        for i in range(count):
            if _subsumed(prefixMask | reach[i], local):
                break
            x, supportX, setX = nodes[i]
            pattern = prefix + (x,)
            mask = prefixMask | (1 << x)
            union = mask
            children = []
            for j in range(i + 1, count):
                y, _, setY = nodes[j]
                candidate(pattern + (y,))
                if diffsets:
                    setXY = setY - setX                 # d(PXY) = d(PY) - d(PX)
                    supportXY = supportX - len(setXY)
                else:
                    setXY = setX & setY
                    supportXY = size(setXY)
                if supportXY >= minSup:
                    children.append((y, supportXY, setXY))
                    union |= 1 << y
            if _subsumed(union, local):
                continue
            if not children:
                found.append((tuple(sorted(pattern)), supportX))
                local.append(mask)
                new.append(mask)
                continue
            children.sort(key=_bySupport)
            bit = 1 << x
            sub = self._backtrack(pattern, mask, children, [m for m in local if m & bit], minSup, size, diffsets,
                                  found)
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
    runFromCommandLine(GenMax, 'PAMI.frequentPattern.maximal.GenMax')
