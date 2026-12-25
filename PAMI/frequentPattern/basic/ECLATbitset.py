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

    Bit *t* of the vector of a pattern is set if transaction *t* contains the pattern. Bit vectors use a fixed
    amount of memory per pattern, which favours dense databases.

    Every item of the database and every extension whose support is computed is a candidate, returned by
    :meth:`getCandidatePatterns`.

    *Implementation.* Items are encoded as integers in decreasing order of support, and the bit vector of a
    pattern is a Python integer over the transactions that hold a frequent item, so that an intersection is one
    ``&`` of two integers and a support is one ``int.bit_count()``, both executed in C on 64-bit words. The search
    visits the items in increasing order of support and prepends each new item to the pattern, so that the items
    of a pattern are listed in decreasing order of support. With ``memorySaver=True`` only the bit vectors of the
    items and of the prefixes on the current search path are kept, and the vector of a prefix is computed with one
    ``&`` from that of its parent; with ``memorySaver=False`` the bit vector of every member of the classes on the
    current search path is kept.

    *Invariant.* Let :math:`P` be the prefix of an equivalence class and let :math:`PX` and :math:`PY` be two of its
    members, :math:`X` visited before :math:`Y`. Then :math:`b(PXY) = b(PX) \,\&\, b(PY) = b(PX) \,\&\, b(Y)`, where
    :math:`b` is the bit vector, :math:`sup(PXY)` is the number of ones of :math:`b(PXY)`, every member of a class is
    frequent, and every item of :math:`PX` has a lower support (a higher code) than :math:`Y`.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by Yudai Masu and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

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
