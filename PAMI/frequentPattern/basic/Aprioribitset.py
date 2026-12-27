"""Aprioribitset: frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`Aprioribitset`.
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

from typing import Dict, List, Tuple

import numpy as _np

from PAMI.frequentPattern._miner import EncodedDatabase, FrequentPatternMiner, Pattern, runFromCommandLine
from PAMI.frequentPattern.basic.Apriori import _extensions

if hasattr(_np, 'bitwise_count'):                   # NumPy 2.0 and later

    def _supports(vectors: _np.ndarray) -> List[int]:
        """Return the number of set bits of every row of a matrix of bit vectors."""
        return _np.bitwise_count(vectors).sum(axis=1).tolist()

else:                                               # pragma: no cover
    _BITS = _np.array([bin(i).count('1') for i in range(256)], dtype=_np.uint8)

    def _supports(vectors: _np.ndarray) -> List[int]:
        """Return the number of set bits of every row of a matrix of bit vectors."""
        return _BITS[vectors.view(_np.uint8)].sum(axis=1, dtype=_np.int64).tolist()


#: the largest number of 64-bit words ANDed in one NumPy operation, which bounds the temporary memory (8 MiB)
_CHUNK_WORDS = 1 << 20


def _bitsets(database: EncodedDatabase) -> _np.ndarray:
    """Return the bit vectors of the items, one row per item: bit *t* of row *x* is set if transaction *t* contains
    item *x*. Bit *t* is bit ``t % 64`` of the 64-bit word ``t // 64``."""
    transactions = database.transactions
    n = len(transactions)
    lengths = _np.fromiter(map(len, transactions), dtype=_np.int64, count=n)
    items = _np.fromiter((x for t in transactions for x in t), dtype=_np.int64, count=int(lengths.sum()))
    tids = _np.repeat(_np.arange(n, dtype=_np.int64), lengths)
    vectors = _np.zeros((len(database.names), (n + 63) >> 6), dtype=_np.uint64)
    _np.bitwise_or.at(vectors, (items, tids >> 6), _np.left_shift(_np.uint64(1), (tids & 63).astype(_np.uint64)))
    return vectors


class Aprioribitset(FrequentPatternMiner):
    r"""Frequent pattern mining with Apriori over bit-vector tid-sets.

    Aprioribitset discovers the complete set of frequent patterns in a transactional database by the level-wise
    search of Apriori, but represents the tid-set of each item as a bit vector [1]_. The support of a candidate is
    the number of set bits of the bitwise AND of the bit vectors of its items, which replaces set intersections by
    word-level operations on dense databases.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("Aprioribitset", ...)``,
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
       ``PAMI.constraints.check("Aprioribitset", mine={"memorySaver": ...})``. The bullet states whether the
       argument is required or gives its default, as the signature of ``mine()`` does.

       - ``memorySaver`` (default True): True or False; True keeps fewer intermediate vectors or tid-sets; both
         settings give the same patterns.

    See Also
    --------
    Apriori : Apriori with supports counted on the database.
    ECLATbitset : Depth-first search over bit vectors.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    The tid-set of a pattern :math:`X`, :math:`t(X)`, is the set of the indices of the transactions that contain
    :math:`X`, so that :math:`sup(X) = |t(X)|` and :math:`t(X \cup Y) = t(X) \cap t(Y)`. The bit vector of
    :math:`X` represents :math:`t(X)`: bit *t* is set if transaction *t* contains :math:`X`. A *k*-itemset is a
    pattern of *k* items, and a candidate is a pattern whose support the algorithm computes and compares with
    minSup; every item of the database is a candidate of length one. The candidates are returned by
    :meth:`getCandidatePatterns` when ``keepCandidates`` is set, and their number by
    :meth:`getNumberOfCandidates`.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by Yudai Masu and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

    How it works
    ------------
    Aprioribitset performs the level-wise search of Apriori, but computes the support of a candidate as the number
    of set bits of the bitwise AND of bit vectors instead of scanning the transactions. The algorithm has the
    following steps.

    1. *Support of the items.* One scan of the database counts the support of every item. The infrequent items are
       removed, and the frequent items are encoded as integers in decreasing order of support, so that a pattern is
       a tuple of increasing codes and the frequent patterns of a level stay in lexicographic order without sorting.
    2. *Bit vectors.* The bit vectors of the frequent items are built once, as the rows of one NumPy matrix of
       64-bit words; the database is not read again.
    3. *Candidate generation.* As in Apriori, two frequent *k*-itemsets :math:`P \cup \{a\}` and
       :math:`P \cup \{b\}`, :math:`a < b`, are joined into :math:`P \cup \{a, b\}`, and a join is discarded
       without computing its support when one of its other *k*-subsets is infrequent. The pruning is safe since
       :math:`t(X) \subseteq t(Y)`, and hence :math:`sup(X) \leq sup(Y)`, for every :math:`Y \subseteq X`.
    4. *Support computation.* The candidates are produced in groups :math:`P \cup \{a, b\}` that share the head
       :math:`P \cup \{a\}`: the vector of the head is ANDed with the rows of all the items :math:`b` of the group
       in one NumPy operation, and the set bits of each result are counted by ``numpy.bitwise_count``. The rows of
       consecutive items are a view of the matrix, and a large group is processed in chunks of at most
       :math:`2^{20}` words, which bounds the temporary memory. With ``mine(memorySaver=True)``, the default, only
       the vectors of the items are stored, and the vector of a head is the AND of the vector of its prefix
       :math:`P`, computed once for all the heads that share it, with the vector of its last item; with
       ``memorySaver=False``, the vector of every frequent pattern of the previous level is kept instead, at the
       cost of one vector per frequent pattern.
    5. *Termination.* The search stops when a level has fewer than two frequent patterns. The items of a pattern
       are listed in decreasing order of support, and :meth:`getPatterns` returns the complete set of frequent
       patterns.

    *Invariant.* At the start of level :math:`k + 1`, ``level`` holds exactly the frequent *k*-itemsets in
    lexicographic order, and the vector of a pattern is the AND of the vectors of its items, whose number of set
    bits is the support of the pattern.

    *Running example* (the database of the Examples, minSup = 3). The first scan gives the supports bread 5,
    milk 4, butter 3 and jam 1, so jam is removed. Writing bit *t* of a vector as the *t*-th digit from the left,
    the vectors are bread 11111, milk 11011 and butter 01101. Level 2 ANDs the vector of bread with those of milk
    and butter, which gives 11011 and 01101 and the supports 4 and 3, and the vector of milk with that of butter,
    which gives 01001 and the support 2, so (milk, butter) is infrequent. The only join of level 3,
    (bread, milk, butter), is discarded since its subset (milk, butter) is infrequent, and the search stops after
    7 candidates (:meth:`getNumberOfCandidates`) with five frequent patterns.

    References
    ----------
    .. [1] M. J. Zaki, "Scalable algorithms for association mining," *IEEE Transactions on Knowledge and Data Engineering*, vol. 12, no. 3, pp. 372-390, 2000. https://doi.org/10.1109/69.846291

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.basic.Aprioribitset import Aprioribitset
    >>> miner = Aprioribitset(db, minSup=3)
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

       $ python -m PAMI.frequentPattern.basic.Aprioribitset inputFile outputFile minSup [sep]
    """

    _name = 'Apriori'
    _message = 'Frequent patterns were generated successfully using {name} algorithm '
    _memorySaver = True

    def mine(self, memorySaver: bool = True) -> None:
        """Mine the complete set of frequent patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.

        Parameters
        ----------
        memorySaver : bool, default=True
            If True, only the bit vectors of the items are stored, and the vector of the common part of a group of
            candidates is recomputed from them. If False, the vector of every frequent pattern of the previous
            level is kept, which saves these ANDs at the cost of memory. Both settings give the same results.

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
        level: List[Pattern] = [(i,) for i in range(len(database.supports))]
        if len(level) < 2:
            return found
        items = _bitsets(database)
        chunk = max(1, _CHUNK_WORDS // items.shape[1])          # rows ANDed in one operation
        memorySaver = self._memorySaver
        vectors: Dict[Pattern, _np.ndarray] = {} if memorySaver else {(i,): items[i] for i in range(len(level))}
        record = self._candidate
        while len(level) > 1:
            nextLevel: List[Pattern] = []
            nextVectors: Dict[Pattern, _np.ndarray] = {}
            prefix, prefixVector = None, None
            for head, extensions in _extensions(level, set(level)):
                if memorySaver:
                    if head[:-1] != prefix:             # the heads of a prefix group are consecutive
                        prefix = head[:-1]
                        prefixVector = _np.bitwise_and.reduce(items[list(prefix)], axis=0) if prefix else None
                    headVector = items[head[-1]] if prefixVector is None else prefixVector & items[head[-1]]
                else:
                    headVector = vectors[head]
                for start in range(0, len(extensions), chunk):
                    part = extensions[start:start + chunk]
                    first, last = part[0], part[-1]
                    # consecutive items are a view of the matrix, which avoids copying their rows
                    rows = items[first:last + 1] if last - first + 1 == len(part) else items[part]
                    joined = rows & headVector
                    for j, (b, s) in enumerate(zip(part, _supports(joined))):
                        candidate = head + (b,)
                        record(candidate)
                        if s >= minSup:
                            nextLevel.append(candidate)
                            found.append((candidate, s))
                            if not memorySaver:
                                nextVectors[candidate] = joined[j].copy()
            level, vectors = nextLevel, nextVectors
        return found


if __name__ == "__main__":
    runFromCommandLine(Aprioribitset, 'PAMI.frequentPattern.basic.Aprioribitset')
