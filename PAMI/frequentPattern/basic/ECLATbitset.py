"""ECLATbitset: frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`ECLATbitset`.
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

from typing import List, Optional, Tuple

from PAMI.frequentPattern._miner import EncodedDatabase, FrequentPatternMiner, Pattern, runFromCommandLine
from PAMI.frequentPattern._tidsets import bitCount as _bitCount, tidLists as _tidLists, toBitset as _toBitset


class ECLATbitset(FrequentPatternMiner):
    r"""Frequent pattern mining with ECLAT over bit-vector tid-sets.

    ECLATbitset discovers the complete set of frequent patterns in a transactional database by the depth-first
    search of ECLAT [1]_, with the tid-set of each pattern stored as a bit vector. The tid-set of an extension is
    the bitwise AND of two bit vectors, and its support is the number of set bits.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("ECLATbitset", ...)``,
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

       .. rubric:: Arguments of mine()

       ``memorySaver`` is an argument of ``mine()``, not of the constructor, which therefore does not examine it;
       ``check`` examines it only when it is passed as ``mine={...}``, as in
       ``PAMI.constraints.check("ECLATbitset", mine={"memorySaver": ...})``. The bullet states whether the argument
       is required or gives its default, as the signature of ``mine()`` does.

       - ``memorySaver`` (default True): True or False; True keeps fewer intermediate vectors or tid-sets; both
         settings give the same patterns.

    See Also
    --------
    ECLAT : ECLAT over set-based tid-sets.
    ECLATDiffset : ECLAT over diffsets.
    Aprioribitset : Breadth-first search over bit vectors.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    The tid-set of a pattern :math:`X`, :math:`t(X)`, is the set of the indices of the transactions that contain
    :math:`X`, and the bit vector :math:`b(X)` represents it: bit *t* of :math:`b(X)` is set if transaction *t*
    contains :math:`X`. Hence :math:`sup(X)` is the number of ones of :math:`b(X)`, and
    :math:`b(X \cup Y) = b(X) \,\&\, b(Y)`. Bit vectors use a fixed amount of memory per pattern, which favours
    dense databases. The equivalence class of a prefix :math:`P` is the set of the frequent patterns
    :math:`P \cup \{y\}` that extend :math:`P` by one item. A candidate is a pattern whose support the algorithm
    computes and compares with minSup; every item of the database is a candidate of length one. The candidates are
    returned by :meth:`getCandidatePatterns` when ``keepCandidates`` is set, and their number by
    :meth:`getNumberOfCandidates`.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by Yudai Masu and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

    How it works
    ------------
    ECLATbitset performs the depth-first search of ECLAT over equivalence classes, with every tid-set stored as a
    bit vector, so that an intersection is a bitwise AND and a support is a count of set bits. The algorithm has
    the following steps.

    1. *Support of the items.* One scan of the database counts the support of every item. The infrequent items are
       removed, and the frequent items are encoded as integers in decreasing order of support.
    2. *Bit vectors.* The bit vector of every frequent item is built as a Python integer over the transactions that
       hold a frequent item, so that an intersection is one ``&`` of two integers and a support is one
       ``int.bit_count()``, both executed in C on 64-bit words.
    3. *Depth-first growth.* The items form the class of the empty prefix and are visited in increasing order of
       support. Within the class of a prefix :math:`P`, every member :math:`P \cup \{x\}` is joined with every
       later member :math:`P \cup \{y\}`; the candidate :math:`P \cup \{x, y\}` has the vector
       :math:`b(P \cup \{x\}) \,\&\, b(y)`, and the frequent candidates form the class of :math:`P \cup \{x\}`,
       which is mined recursively when it has at least two members. Only frequent patterns are extended, which is
       safe since every superset of an infrequent pattern is infrequent. With ``memorySaver=True``, the default,
       only the vectors of the items and of the prefixes on the current search path are kept, and the vector of a
       prefix is computed with one ``&`` from that of its parent; with ``memorySaver=False`` the vector of every
       member of the classes on the current search path is kept.
    4. *Termination.* A branch ends when a class has fewer than two members. Each new item is prepended to the
       pattern, so that the items of a pattern are listed in decreasing order of support, and :meth:`getPatterns`
       returns the complete set of frequent patterns.

    *Invariant.* Let :math:`P` be the prefix of an equivalence class and let :math:`PX` and :math:`PY` be two of its
    members, :math:`X` visited before :math:`Y`. Then :math:`b(PXY) = b(PX) \,\&\, b(PY) = b(PX) \,\&\, b(Y)`,
    :math:`sup(PXY)` is the number of ones of :math:`b(PXY)`, every member of a class is frequent, and every item of
    :math:`PX` has a lower support (a higher code) than :math:`Y`.

    *Running example* (the database of the Examples, minSup = 3). The first scan gives the supports bread 5,
    milk 4, butter 3 and jam 1, so jam is removed. Writing bit *t* as the *t*-th digit from the left, the vectors
    are bread 11111, milk 11011 and butter 01101. Butter is visited first: butter & milk = 01001 gives the support 2,
    so (milk, butter) is pruned, and butter & bread = 01101 gives (bread, butter) with support 3; the class of
    butter has one member and is not extended. Milk is visited next, and milk & bread = 11011 gives (bread, milk)
    with support 4. The candidates are the four items and the three pairs, so :meth:`getNumberOfCandidates` returns
    7, and five frequent patterns are found.

    References
    ----------
    .. [1] M. J. Zaki, "Scalable algorithms for association mining," *IEEE Transactions on Knowledge and Data Engineering*, vol. 12, no. 3, pp. 372-390, 2000. https://doi.org/10.1109/69.846291

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.basic.ECLATbitset import ECLATbitset
    >>> miner = ECLATbitset(db, minSup=3)
    >>> miner.mine()  # doctest: +NORMALIZE_WHITESPACE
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

       $ python -m PAMI.frequentPattern.basic.ECLATbitset inputFile outputFile minSup [sep]
    """


    _name = 'ECLAT'
    _message = 'Frequent patterns were generated successfully using ECLAT algorithm '

    def mine(self, memorySaver: bool = True) -> None:
        """Mine the complete set of frequent patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.

        Parameters
        ----------
        memorySaver : bool, default=True
            If True, only the bit vectors of the items and of the prefixes on the current search path are kept,
            at the cost of one more intersection per extended pattern. If False, the bit vector of every member of
            the equivalence classes on the current search path is kept.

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
        count = len(database.supports)
        size = len(database.transactions)
        tids = _tidLists(database.transactions)
        bitsets = [_toBitset(tids[i], size) for i in range(count)]
        del tids
        order = range(count - 1, -1, -1)      # the items in increasing order of support
        if getattr(self, '_memorySaver', True):
            self._growSaver((), None, list(order), bitsets, minSup, found)
        else:
            self._growClasses((), [(i, bitsets[i]) for i in order], minSup, found)
        return found

    def _growClasses(self, prefix: Pattern, members: List[Tuple[int, int]], minSup: float, found: list) -> None:
        """Add to ``found`` every frequent extension of the class of ``prefix``.

        ``members`` holds the pairs (y, b(y + prefix)) of the frequent members of the class.
        """
        candidate = self._candidate
        append = found.append
        bitCount = _bitCount
        for i in range(len(members) - 1):
            x, bx = members[i]
            px = (x,) + prefix
            new = []
            for j in range(i + 1, len(members)):
                y, by = members[j]
                pattern = (y,) + px
                candidate(pattern)
                b = bx & by
                s = bitCount(b)
                if s >= minSup:
                    append((pattern, s))
                    new.append((y, b))
            if len(new) > 1:
                self._growClasses(px, new, minSup, found)

    def _growSaver(self, prefix: Pattern, prefixBits: Optional[int], members: List[int], bitsets: List[int],
                   minSup: float, found: list) -> None:
        """Add to ``found`` every frequent extension of the class of ``prefix``, storing no bit vector of a member.

        ``members`` holds the items y such that y + prefix is frequent, ``prefixBits`` is b(prefix), or None for
        the empty prefix, and ``bitsets[y]`` is the bit vector of item y.
        """
        candidate = self._candidate
        append = found.append
        bitCount = _bitCount
        for i in range(len(members) - 1):
            x = members[i]
            bx = bitsets[x] if prefixBits is None else prefixBits & bitsets[x]
            px = (x,) + prefix
            new = []
            for j in range(i + 1, len(members)):
                y = members[j]
                pattern = (y,) + px
                candidate(pattern)
                s = bitCount(bx & bitsets[y])
                if s >= minSup:
                    append((pattern, s))
                    new.append(y)
            if len(new) > 1:
                self._growSaver(px, bx, new, bitsets, minSup, found)


if __name__ == "__main__":
    runFromCommandLine(ECLATbitset, 'PAMI.frequentPattern.basic.ECLATbitset')
