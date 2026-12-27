"""ECLAT: frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`ECLAT`.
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
from itertools import chain as _chain
from typing import List, Set, Tuple

from PAMI.frequentPattern._miner import EncodedDatabase, FrequentPatternMiner, Pattern, runFromCommandLine
from PAMI.frequentPattern._tidsets import tidLists as _tidLists


class ECLAT(FrequentPatternMiner):
    r"""Frequent pattern mining with the ECLAT algorithm.

    ECLAT (Equivalence CLAss Transformation) [1]_ discovers the complete set of frequent patterns in a
    transactional database by a depth-first search over the vertical layout of the database, in which each item
    is stored with its tid-set (the set of identifiers of the transactions that contain it). The patterns that
    share a prefix form an equivalence class, and the tid-set of an extension is the intersection of the tid-sets
    of two members of the class, so that the support is obtained without rescanning the database.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. The format of a file (csv, tsv,
        txt, parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension is read as
        text.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1] is a proportion of the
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("ECLAT", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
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

       .. rubric:: Arguments of mine()

       ``memorySaver`` is an argument of ``mine()``, not of the constructor, which therefore does not examine it;
       ``check`` examines it only when it is passed as ``mine={...}``, as in ``PAMI.constraints.check("ECLAT",
       mine={"memorySaver": ...})``. The bullet states whether the argument is required or gives its default, as
       the signature of ``mine()`` does.

       - ``memorySaver`` (default True): True or False; True keeps fewer intermediate vectors or tid-sets; both
         settings give the same patterns.

    See Also
    --------
    ECLATbitset : ECLAT over bit vectors.
    ECLATDiffset : ECLAT over diffsets.
    Apriori : Breadth-first search.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    The tid-set of a pattern :math:`X`, :math:`t(X)`, is the set of the indices of the transactions that contain
    :math:`X`; hence :math:`sup(X) = |t(X)|` and :math:`t(X \cup Y) = t(X) \cap t(Y)`. The equivalence class of a
    prefix :math:`P` is the set of the frequent patterns :math:`P \cup \{y\}` that extend :math:`P` by one item. A
    candidate is a pattern whose support the algorithm computes and compares with minSup; every item of the
    database is a candidate of length one. The candidates are returned by :meth:`getCandidatePatterns` when
    ``keepCandidates`` is set, and their number by :meth:`getNumberOfCandidates`.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by Kundai and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

    How it works
    ------------
    ECLAT explores the itemset lattice depth first, one equivalence class at a time, and obtains the support of
    every extension from tid-sets, so that the database is scanned only once. The algorithm has the following
    steps.

    1. *Support of the items.* One scan of the database counts the support of every item. The infrequent items are
       removed, and the frequent items are encoded as integers in decreasing order of support.
    2. *Vertical layout.* The tid-set of every frequent item is built as a Python set of transaction indices, so
       that an intersection takes time proportional to the smaller set.
    3. *Pairs.* The items :math:`x` are visited in increasing order of support (decreasing code). The supports of
       the pairs :math:`\{y, x\}`, :math:`y < x`, are not obtained by intersections but counted in one pass over the
       transactions of :math:`t(x)`, which runs in C and builds no tid-set for an infrequent pair. Every such pair
       is a candidate, and the frequent ones form the class of :math:`\{x\}`.
    4. *Depth-first growth.* Within the class of a prefix :math:`P`, every member :math:`P \cup \{x\}` is joined
       with every later member :math:`P \cup \{y\}`; the candidate :math:`P \cup \{x, y\}` has the tid-set
       :math:`t(P \cup \{x\}) \cap t(y)`, and the frequent candidates form the class of :math:`P \cup \{x\}`, which
       is mined recursively when it has at least two members. Only frequent patterns are extended; this pruning is
       safe since every superset of an infrequent pattern is infrequent. With ``memorySaver=True``, the default,
       only the tid-sets of the items and of the prefixes on the current search path are kept, at the cost of one
       more intersection per extended pattern; with ``memorySaver=False`` the tid-set of every member of the
       classes on the current search path is kept and intersected directly.
    5. *Termination.* A branch ends when a class has fewer than two members. Each new item is prepended to the
       pattern, so that the items of a pattern are listed in decreasing order of support, and :meth:`getPatterns`
       returns the complete set of frequent patterns.

    *Invariant.* Let :math:`P` be the prefix of an equivalence class and let :math:`PX` and :math:`PY` be two of its
    members, :math:`X` visited before :math:`Y`. Then :math:`t(PXY) = t(PX) \cap t(PY) = t(PX) \cap t(Y)`, every member
    of a class is frequent, and every item of :math:`PX` has a lower support (a higher code) than :math:`Y`. Since
    each pattern is generated only from the class of its prefix, every frequent pattern is found exactly once.

    *Running example* (the database of the Examples, minSup = 3). The first scan gives the supports bread 5,
    milk 4, butter 3 and jam 1, so jam is removed. With the transactions numbered 0 to 4, the tid-sets are
    t(bread) = {0, 1, 2, 3, 4}, t(milk) = {0, 1, 3, 4} and t(butter) = {1, 2, 4}. Butter, the least frequent item,
    is visited first: its three transactions give the pair supports bread 3 and milk 2, so (bread, butter) is
    frequent and (milk, butter) is pruned, and the class of butter has one member and is not extended. Milk is
    visited next and yields (bread, milk) with support 4. The candidates are the four items and the three pairs, so
    :meth:`getNumberOfCandidates` returns 7, and five frequent patterns are found.

    References
    ----------
    .. [1] M. J. Zaki, "Scalable algorithms for association mining," *IEEE Transactions on Knowledge and Data Engineering*, vol. 12, no. 3, pp. 372-390, 2000. https://doi.org/10.1109/69.846291

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.basic.ECLAT import ECLAT
    >>> miner = ECLAT(db, minSup=3)
    >>> miner.mine()
    Frequent patterns were generated successfully using ECLAT algorithm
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

       $ python -m PAMI.frequentPattern.basic.ECLAT inputFile outputFile minSup [sep]
    """

    _name = 'ECLAT'
    _message = 'Frequent patterns were generated successfully using ECLAT algorithm'

    def mine(self, memorySaver: bool = True) -> None:
        """Mine the complete set of frequent patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.

        Parameters
        ----------
        memorySaver : bool, default=True
            If True, only the tid-sets of the items and of the prefixes on the current search path are kept, which
            reduces memory at the cost of recomputing one intersection per extended pattern. If False, the tid-set
            of every member of the equivalence classes on the current search path is kept.

        Raises
        ------
        ValueError
            If no input database was given.
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        self._memorySaver = memorySaver
        super().mine()

    def _search(self, database: EncodedDatabase, minSup: float) -> List[Tuple[Pattern, int]]:
        found: List[Tuple[Pattern, int]] = [((i,), s) for i, s in enumerate(database.supports)]
        transactions = database.transactions
        count = len(database.supports)
        tids = _tidLists(transactions)
        tidSets = [set(tids[i]) for i in range(count)]
        del tids
        saver = getattr(self, '_memorySaver', True)
        candidate = self._candidate
        append = found.append
        # the items are visited in increasing order of support, that is, in decreasing code: the class of x holds
        # the items y < x
        for x in range(count - 1, 0, -1):
            tx = tidSets[x]
            # the supports of the pairs xy, counted on the transactions of x (the upper-triangular count of L2)
            pairs = _Counter(_chain.from_iterable(map(transactions.__getitem__, tx)))
            members = []
            for y in range(x - 1, -1, -1):
                pattern = (y, x)
                candidate(pattern)
                s = pairs.get(y, 0)
                if s >= minSup:
                    append((pattern, s))
                    members.append(y)
            del pairs
            if len(members) > 1:
                if saver:
                    self._growSaver((x,), tx, members, tidSets, minSup, found)
                else:
                    self._growClasses((x,), [(y, tx & tidSets[y]) for y in members], minSup, found)
        return found

    def _growClasses(self, prefix: Pattern, members: List[Tuple[int, Set[int]]], minSup: float,
                     found: list) -> None:
        """Add to ``found`` every frequent extension of the class of ``prefix``.

        ``members`` holds the pairs (y, t(y + prefix)) of the frequent members of the class.
        """
        candidate = self._candidate
        append = found.append
        for i in range(len(members) - 1):
            x, tx = members[i]
            px = (x,) + prefix
            new = []
            for j in range(i + 1, len(members)):
                y, ty = members[j]
                pattern = (y,) + px
                candidate(pattern)
                t = tx & ty
                s = len(t)
                if s >= minSup:
                    append((pattern, s))
                    new.append((y, t))
            if len(new) > 1:
                self._growClasses(px, new, minSup, found)

    def _growSaver(self, prefix: Pattern, prefixTids: Set[int], members: List[int],
                   tidSets: List[Set[int]], minSup: float, found: list) -> None:
        """Add to ``found`` every frequent extension of the class of ``prefix``, storing no tid-set of a member.

        ``members`` holds the items y such that y + prefix is frequent, ``prefixTids`` is t(prefix) and
        ``tidSets[y]`` is the tid-set of item y.
        """
        candidate = self._candidate
        append = found.append
        for i in range(len(members) - 1):
            x = members[i]
            tx = prefixTids & tidSets[x]
            px = (x,) + prefix
            new = []
            for j in range(i + 1, len(members)):
                y = members[j]
                pattern = (y,) + px
                candidate(pattern)
                s = len(tx & tidSets[y])
                if s >= minSup:
                    append((pattern, s))
                    new.append(y)
            if len(new) > 1:
                self._growSaver(px, tx, new, tidSets, minSup, found)


if __name__ == "__main__":
    runFromCommandLine(ECLAT, 'PAMI.frequentPattern.basic.ECLAT')
