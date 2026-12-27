"""ECLATDiffset: frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`ECLATDiffset`.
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


class ECLATDiffset(FrequentPatternMiner):
    r"""Frequent pattern mining with ECLAT over diffsets (dECLAT).

    ECLATDiffset discovers the complete set of frequent patterns in a transactional database by the depth-first
    search of ECLAT, but stores each pattern with its diffset instead of its tid-set [1]_. The diffset of an
    extension :math:`PX` of a prefix :math:`P` is :math:`d(PX) = t(P) \setminus t(PX)`, the transactions that
    contain the prefix but not the extension, so that :math:`sup(PX) = sup(P) - |d(PX)|`.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("ECLATDiffset", ...)``,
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
    ECLAT : ECLAT over tid-sets.
    ECLATbitset : ECLAT over bit vectors.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    The tid-set of a pattern :math:`X`, :math:`t(X)`, is the set of the indices of the transactions that contain
    :math:`X`, so that :math:`sup(X) = |t(X)|`. The equivalence class of a prefix :math:`P` is the set of the
    frequent patterns :math:`PX = P \cup \{x\}` that extend :math:`P` by one item, and the diffset of a member is
    :math:`d(PX) = t(P) \setminus t(PX)`. On dense databases the diffsets are much smaller than the tid-sets, which
    reduces both the memory and the cost of the set operations. A candidate is a pattern whose support the
    algorithm computes and compares with minSup; every item of the database is a candidate of length one. The
    candidates are returned by :meth:`getCandidatePatterns` when ``keepCandidates`` is set, and their number by
    :meth:`getNumberOfCandidates`.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by Kundai and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

    How it works
    ------------
    ECLATDiffset performs the depth-first search of ECLAT over equivalence classes, but represents the members of
    every class below the first level by their diffsets. The algorithm has the following steps.

    1. *Support of the items.* One scan of the database counts the support of every item. The infrequent items are
       removed, and the frequent items are encoded as integers in decreasing order of support.
    2. *Tid-sets of the items.* The tid-set of every frequent item is built as a Python set of transaction
       indices; tid-sets are needed only for the pairs of items.
    3. *Pairs.* The items :math:`x` are visited in increasing order of support (decreasing code). The supports of
       the pairs :math:`\{y, x\}`, :math:`y < x`, are counted in one pass over the transactions of :math:`t(x)`,
       which runs in C and builds no set for an infrequent pair. A frequent pair receives the diffset
       :math:`d(xy) = t(x) \setminus t(y)` and joins the class of :math:`\{x\}`; the tid-set of :math:`x` is then
       released.
    4. *Depth-first growth.* Within the class of a prefix :math:`P`, every member :math:`PX` is joined with every
       later member :math:`PY`; the candidate :math:`PXY` has the diffset :math:`d(PXY) = d(PY) \setminus d(PX)`
       and the support :math:`sup(PXY) = sup(PX) - |d(PXY)|`. The frequent candidates form the class of
       :math:`PX`, which is mined recursively when it has at least two members, and the diffsets of a class are
       released once the class has been extended. Only frequent patterns are extended, which is safe since every
       superset of an infrequent pattern is infrequent.
    5. *Termination.* A branch ends when a class has fewer than two members. Each new item is prepended to the
       pattern, so that the items of a pattern are listed in decreasing order of support, and :meth:`getPatterns`
       returns the complete set of frequent patterns.

    *Invariant.* Let :math:`P` be the prefix of an equivalence class and let :math:`PX` and :math:`PY` be two of its
    members, :math:`X` visited before :math:`Y`. Then :math:`d(PX) = t(P) \setminus t(PX)`,
    :math:`d(PXY) = d(PY) \setminus d(PX)`, :math:`sup(PXY) = sup(PX) - |d(PXY)|`, every member of a class is frequent,
    and every item of :math:`PX` has a lower support (a higher code) than :math:`Y`.

    *Running example* (the database of the Examples, minSup = 3). The first scan gives the supports bread 5,
    milk 4, butter 3 and jam 1, so jam is removed. With the transactions numbered 0 to 4, t(butter) = {1, 2, 4},
    t(milk) = {0, 1, 3, 4} and t(bread) = {0, 1, 2, 3, 4}. Butter is visited first: its transactions give the pair
    supports bread 3 and milk 2, so (milk, butter) is pruned, and (bread, butter) is frequent with the diffset
    t(butter) \ t(bread) = {}; the class of butter has one member and is not extended. Milk is visited next and
    yields (bread, milk) with support 4 and an empty diffset. The candidates are the four items and the three pairs,
    so :meth:`getNumberOfCandidates` returns 7, and five frequent patterns are found.

    References
    ----------
    .. [1] M. J. Zaki and K. Gouda, "Fast vertical mining using diffsets," in *Proc. ACM SIGKDD*, 2003,
       pp. 326-335. https://doi.org/10.1145/956750.956788

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.basic.ECLATDiffset import ECLATDiffset
    >>> miner = ECLATDiffset(db, minSup=3)
    >>> miner.mine()
    Frequent patterns were generated successfully using ECLAT Diffset algorithm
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

       $ python -m PAMI.frequentPattern.basic.ECLATDiffset inputFile outputFile minSup [sep]
    """


    _name = 'ECLAT Diffset'
    _message = 'Frequent patterns were generated successfully using ECLAT Diffset algorithm'

    def _search(self, database: EncodedDatabase, minSup: float) -> List[Tuple[Pattern, int]]:
        supports = database.supports
        found: List[Tuple[Pattern, int]] = [((i,), s) for i, s in enumerate(supports)]
        transactions = database.transactions
        count = len(supports)
        tids = _tidLists(transactions)
        tidSets = [set(tids[i]) for i in range(count)]
        del tids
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
                    members.append((y, tx - tidSets[y], s))      # d(xy) = t(x) - t(y)
            del pairs
            tidSets[x] = None                                    # the tid-set of x is no longer needed
            if len(members) > 1:
                self._grow((x,), members, minSup, found)
        return found

    def _grow(self, prefix: Pattern, members: List[Tuple[int, Set[int], int]], minSup: float, found: list) -> None:
        """Add to ``found`` every frequent extension of the class of ``prefix``.

        ``members`` holds the triples (y, d(y + prefix), sup(y + prefix)) of the frequent members of the class.
        """
        candidate = self._candidate
        append = found.append
        for i in range(len(members) - 1):
            x, dx, sx = members[i]
            px = (x,) + prefix
            new = []
            for j in range(i + 1, len(members)):
                y = members[j][0]
                pattern = (y,) + px
                candidate(pattern)
                d = members[j][1] - dx                # d(PXY) = d(PY) - d(PX)
                s = sx - len(d)
                if s >= minSup:
                    append((pattern, s))
                    new.append((y, d, s))
            if len(new) > 1:
                self._grow(px, new, minSup, found)


if __name__ == "__main__":
    runFromCommandLine(ECLATDiffset, 'PAMI.frequentPattern.basic.ECLATDiffset')
