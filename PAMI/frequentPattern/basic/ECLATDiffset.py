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
    ECLAT : ECLAT over tid-sets.
    ECLATbitset : ECLAT over bit vectors.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    On dense databases the diffsets are much smaller than the tid-sets, which reduces both the memory and the cost
    of the intersections. For two extensions :math:`PX` and :math:`PY` of the same class,
    :math:`d(PXY) = d(PY) \setminus d(PX)`.

    Every item of the database and every extension whose support is computed is a candidate, returned by
    :meth:`getCandidatePatterns`.

    *Implementation.* Items are encoded as integers in decreasing order of support, and tid-sets and diffsets are
    Python sets of transaction indices. The search visits the items in increasing order of support and prepends
    each new item to the pattern, so that the items of a pattern are listed in decreasing order of support. The
    tid-sets are needed only for the pairs of items. The supports of the pairs are counted on the transactions:
    the pairs of an item :math:`X` are counted in one pass over the transactions of :math:`t(X)`, which runs in C
    and builds no set for an infrequent pair. A frequent pair :math:`XY`, :math:`X` visited before :math:`Y`, then
    gets the diffset :math:`d(XY) = t(X) \setminus t(Y)`, the tid-set of :math:`X` is released, and every deeper
    class holds only diffsets, which are released as soon as the class has been extended.

    *Invariant.* Let :math:`P` be the prefix of an equivalence class and let :math:`PX` and :math:`PY` be two of its
    members, :math:`X` visited before :math:`Y`. Then :math:`d(PX) = t(P) \setminus t(PX)`,
    :math:`d(PXY) = d(PY) \setminus d(PX)`, :math:`sup(PXY) = sup(PX) - |d(PXY)|`, every member of a class is frequent,
    and every item of :math:`PX` has a lower support (a higher code) than :math:`Y`.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by Kundai and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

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
