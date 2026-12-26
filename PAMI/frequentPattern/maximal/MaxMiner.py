"""MaxMiner: maximal frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`MaxMiner`.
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

from PAMI.frequentPattern._miner import FrequentPatternMiner, Pattern, TextSaveMixin, runFromCommandLine
from PAMI.frequentPattern.closed.CHARM import _VerticalDatabase

_bySupport = _itemgetter(1)


def _subsumed(mask: int, maximal: List[int]) -> bool:
    """True if the pattern of bitmask ``mask`` is a subset of one of the patterns of bitmasks ``maximal``."""
    for other in maximal:
        if other & mask == mask:
            return True
    return False


class MaxMiner(TextSaveMixin, FrequentPatternMiner):
    r"""Maximal frequent pattern mining with the Max-Miner algorithm.

    Max-Miner [1]_ discovers the complete set of maximal frequent patterns in a transactional database, the
    frequent patterns that have no frequent proper superset. It searches the set-enumeration tree of candidate
    groups, each made of a head (the items of the pattern) and a tail (the items that may extend it), and tests the
    union of the head and the tail first: if this look-ahead pattern is frequent, it is reported and the whole
    subtree is pruned, which makes the search efficient on databases with long patterns.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("MaxMiner", ...)``, which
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
    GenMax : Maximal patterns by backtracking search with tid-sets or diffsets.
    MaxFPGrowth : Maximal patterns from an FP-tree.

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
    :math:`X`, so that :math:`sup(X) = |t(X)|`. A candidate group :math:`(h, t)` of the set-enumeration tree
    consists of a head :math:`h`, the items of a pattern, and a tail :math:`t`, the items that may extend it; its
    look-ahead pattern is :math:`h \cup t`. A candidate is a pattern whose support the algorithm computes and
    compares with minSup: every single item, every look-ahead pattern and every pair of a head and a tail item
    that is tested. A look-ahead pattern whose support is known already is not tested again: that of a group with
    one tail item is the pattern stored with that item, and that of a group with two tail items is the pair of its
    expansion, whose tid-set is taken from the look-ahead. :meth:`getNumberOfCandidates` counts every test, so that
    a pattern whose support is computed again (the look-ahead pattern of a first child that keeps every tail item
    of its parent equals that of the parent) is counted again, whereas :meth:`getCandidatePatterns`, when
    ``keepCandidates`` is set, returns each distinct candidate once.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    Max-Miner expands the candidate groups of the set-enumeration tree depth first and tests the look-ahead pattern
    of a group before its children, so that a frequent look-ahead pattern prunes its whole subtree. The algorithm
    has the following steps.

    1. *Vertical database.* One scan encodes the database straight into the tid-lists of the frequent items (as
       for :class:`~PAMI.frequentPattern.closed.CHARM.CHARM`), without building encoded transactions; the infrequent
       items are removed, and the frequent items are encoded as integers in decreasing order of support. The
       tid-sets are stored as Python sets or as integer bitsets. The root group has the empty head and all the
       frequent items, in increasing order of support, as its tail.
    2. *Look-ahead (superset-frequency pruning).* For a group :math:`(h, t)`, the tid-set of :math:`h \cup t` is the
       intersection of the tid-sets of the tail items, which already contain the head; it is abandoned as soon as
       its size falls below minSup. If :math:`h \cup t` is frequent, it is maximal unless a known maximal pattern
       contains it, and the subtree is pruned, since every pattern in it is a subset of :math:`h \cup t`.
    3. *Subset pruning.* If :math:`h \cup t` is contained in a known maximal pattern, the subtree is pruned as well,
       since none of its patterns can be maximal.
    4. *Expansion.* Otherwise every tail item :math:`i` forms the head :math:`h \cup \{i\}`, whose tail holds the
       later tail items that remain frequent with it (their tid-sets are :math:`t(h \cup \{i\}) \cap t(j)`), sorted
       by increasing support so that the look-ahead succeeds early. The infrequent tail items are dropped safely,
       since every superset of an infrequent pattern is infrequent. A head with an empty tail is maximal unless a
       known maximal pattern contains it; a head with a non-empty tail is expanded recursively.
    5. *Local maximal patterns.* A group is tested only against the known maximal patterns that contain its head:
       each recursive call receives those of its parent that contain its new head item and returns the maximal
       patterns it found, which the parent adds to its own list. These patterns are integer bitmasks of their items,
       so that a subset test is one ``&`` and one comparison.
    6. *Termination.* The search ends when the root group has been expanded. The items of a reported pattern are in
       decreasing order of support, and :meth:`getPatterns` returns the complete set of maximal frequent patterns
       with their supports.

    *Invariant.* The tid-set stored with a tail item :math:`i` of a group :math:`(h, t)` is :math:`t(h \cup \{i\})`,
    and every tail item is frequent with the head. When a group is expanded, every maximal pattern that contains its
    head and an item that precedes the group in the set-enumeration order has been found already; hence a pattern
    reported by the look-ahead or by an empty tail is maximal unless a known maximal pattern contains it, and no
    maximal pattern found later is a superset of one found earlier.

    *Running example* (the database of the Examples, minSup = 3). The root group has the tail butter, milk, bread
    (supports 3, 4 and 5). Its look-ahead pattern (butter, milk, bread) is abandoned after the first intersection,
    t(butter) and t(milk), which has two transactions. The head butter keeps only bread in its tail, since
    (butter, milk) has support 2, and the look-ahead pattern of the group (butter; bread) is frequent with support
    3, so (bread, butter) is maximal. The head milk keeps bread, with support 4, and the look-ahead of
    (milk; bread) reports (bread, milk). The head bread has an empty tail and is contained in a maximal pattern.
    :meth:`getNumberOfCandidates` returns 8: the four items, the root look-ahead and the three pairs tested in the
    root group; the look-ahead patterns of (butter; bread) and (milk; bread) are these pairs, whose supports are
    known, so they are not tested again. Two maximal frequent patterns are found.

    References
    ----------
    .. [1] R. J. Bayardo Jr., "Efficiently mining long patterns from databases," in *Proc. ACM SIGMOD*, 1998,
       pp. 85-93. https://doi.org/10.1145/276304.276313

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.maximal.MaxMiner import MaxMiner
    >>> miner = MaxMiner(db, minSup=3)
    >>> miner.mine()
    Maximal Frequent patterns were generated successfully using MaxMiner algorithm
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

       $ python -m PAMI.frequentPattern.maximal.MaxMiner inputFile outputFile minSup [sep]
    """

    _name = 'MaxMiner'
    _message = 'Maximal Frequent patterns were generated successfully using MaxMiner algorithm'
    _keyStyle = 'tab'
    _frameSep = ' '
    _resultsTitle = 'Total number of Maximal Frequent Patterns'

    def _encode(self, transactions: List[List[str]], threshold) -> _VerticalDatabase:
        database = _VerticalDatabase(transactions, threshold)
        return database

    def _search(self, database: _VerticalDatabase, minSup: float) -> List[Tuple[Pattern, int]]:
        supports = database.supports
        vertical, size, _ = database.tidsets()
        # increasing support is decreasing code
        tail = [(x, supports[x], vertical[x]) for x in range(len(supports) - 1, -1, -1)]
        del vertical
        found: List[Tuple[Pattern, int]] = []
        if tail:
            self._expand((), 0, tail, [], minSup, size, found)
        return found

    def _expand(self, head: Pattern, headMask: int, tail: list, local: List[int], minSup: float, size: Callable,
                found: list) -> List[int]:
        """Expand the group (``head``, ``tail``) of the set-enumeration tree with look-ahead pruning.

        Parameters
        ----------
        head : tuple of int
            The items of the head :math:`h`.
        headMask : int
            The bitmask of ``head``.
        tail : list of (int, int, set or int)
            The tail :math:`t` as (item, support of the head and the item, tid-set of the head and the item), in
            increasing order of support; it is not empty.
        local : list of int
            Bitmasks of the known maximal patterns that contain ``head``; the patterns found are appended.
        minSup : int or float
            Minimum support, as a number of transactions.
        size : callable
            Gives the number of transactions of a tid-set.
        found : list
            Receives the maximal patterns, as (encoded items, support).

        Returns
        -------
        list of int
            The bitmasks of the maximal patterns found by this call.
        """
        candidate = self._candidate
        new: List[int] = []
        union = headMask
        for item, _, _ in tail:
            union |= 1 << item
        lookAhead = head + tuple(item for item, _, _ in tail)
        count = len(tail)
        # a single tail item: h and t is the pattern whose tid-set is stored with that item, tested already
        if count > 1:
            candidate(lookAhead)
        # look-ahead: the tid-set of h and t, abandoned as soon as it is infrequent
        tids = tail[0][2]
        for _, _, other in tail[1:]:
            tids = tids & other
            if size(tids) < minSup:
                break
        else:
            if not _subsumed(union, local):
                found.append((tuple(sorted(lookAhead)), size(tids)))
                local.append(union)
                new.append(union)
            return new
        if _subsumed(union, local):
            return new
        for k in range(count):
            x, supportX, tidsX = tail[k]
            newHead = head + (x,)
            mask = headMask | (1 << x)
            newTail = []
            for j in range(k + 1, count):
                y, _, tidsY = tail[j]
                if count == 2:
                    # two tail items: h, x and y is the look-ahead pattern, whose tid-set was just computed
                    tidsXY = tids
                else:
                    candidate(newHead + (y,))
                    tidsXY = tidsX & tidsY
                supportXY = size(tidsXY)
                if supportXY >= minSup:
                    newTail.append((y, supportXY, tidsXY))
            if not newTail:
                if not _subsumed(mask, local):
                    found.append((tuple(sorted(newHead)), supportX))
                    local.append(mask)
                    new.append(mask)
                continue
            newTail.sort(key=_bySupport)
            bit = 1 << x
            sub = self._expand(newHead, mask, newTail, [m for m in local if m & bit], minSup, size, found)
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
    runFromCommandLine(MaxMiner, 'PAMI.frequentPattern.maximal.MaxMiner')
