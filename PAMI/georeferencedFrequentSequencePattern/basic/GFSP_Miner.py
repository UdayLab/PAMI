"""GFSP_Miner: geo-referenced frequent sequential pattern mining in sequence databases.

The algorithm is implemented by the class :class:`GFSP_Miner`, the former name of :class:`~PAMI.georeferencedFrequentSequencePattern.basic.GFSPminer.GFSPminer`.
"""

__copyright__ = """
Copyright (C)  2021 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU Affero General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU Affero General Public License for more details.

     You should have received a copy of the GNU Affero General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
     Copyright (C)  2021 Rage Uday Kiran

"""

from PAMI.georeferencedFrequentSequencePattern.basic import abstract as _ab
from PAMI.georeferencedFrequentSequencePattern.basic.GFSPminer import GFSPminer


class GFSP_Miner(GFSPminer):
    r"""Geo-referenced frequent sequential pattern mining with an earlier version of the GFSP-Miner algorithm.

    GFSP_Miner is the former name of :class:`GFSPminer`, kept so that programs written for it keep working. It
    discovers geo-referenced frequent sequential patterns, the sequences of itemsets that occur in at least minSup
    sequences and whose distinct items are pairwise neighbours, over the vertical layout of SPADE [1]_; it is a
    subclass of :class:`GFSPminer` that adds nothing, so that both give the same patterns.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input sequence database: the name or URL of a text file in which every line is a sequence, or a data frame.
        In a line every itemset is closed by ``-1`` and the sequence by ``-2``, and the items of an itemset are
        separated by white space, so that an item cannot contain white space or be the token ``-1`` or ``-2``. A data
        frame has a column ``Transactions``: without a column ``tid`` every row is a sequence (a str in the format of
        a line, or a list of itemsets); with a column ``tid`` every row is one itemset (a list of items or a str of
        items separated by white space), and the rows with the same ``tid`` form a sequence in the order of the rows.
    nFile : str, os.PathLike or pandas.DataFrame
        Neighbourhood file: the name or URL of a text file in which every line holds an item followed by its
        neighbours, separated by ``sep``, or a data frame with the columns ``items`` and ``Neighbours`` (a list of the
        neighbours of the item in every row).
    minSup : int, float or str
        Minimum support (minSup). An int is a number of sequences, and a float in (0, 1] is a proportion of the
        number of sequences. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of the neighbourhood file.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.
    keepCandidates : bool or None, default=None
        True keeps the candidates tested by :meth:`mine`, so that :meth:`getCandidatePatterns` can return them,
        and False does not keep them; None, the default, takes the default of the class, which is
        False. Their number, :meth:`getNumberOfCandidates`, is counted in either case.

    Attributes
    ----------
    timeout : float or None
        Time limit of one call of :meth:`mine`, in seconds; None means no limit.
    memoryLimitMB : float or None
        Limit of the resident memory of the process during :meth:`mine`, in mebibytes; None means no limit.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GFSP_Miner", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``item<sep>neighbour<sep>...``.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    GFSPminer : The current version of this algorithm.
    spatialPrefixSpan : Pattern growth over projected databases.

    Notes
    -----
    Let :math:`I` be a set of items (locations), and let a sequence database :math:`SDB` be a list of sequences, each an
    ordered list of itemsets :math:`\langle s_1, s_2, \dots, s_m \rangle` with :math:`s_j \subseteq I`. A sequence
    :math:`\alpha = \langle a_1, \dots, a_k \rangle` is contained in :math:`s` if there are indices
    :math:`j_1 < j_2 < \dots < j_k` with :math:`a_l \subseteq s_{j_l}` for every :math:`l`. The support of
    :math:`\alpha`, :math:`sup(\alpha)`, is the number of sequences of :math:`SDB` that contain :math:`\alpha`. Given the
    neighbours :math:`N(i)` of every item, :math:`\alpha` is a geo-referenced frequent sequential pattern if
    :math:`sup(\alpha) \geq minSup` and its distinct items are pairwise neighbours.

    Two items are neighbours only if each lists the other in the neighbourhood file (mutual rule), as the definition
    requires. A pattern is stored as the string form of a tuple
    in which every itemset (with its items in sorted order) is followed by ``-1``; for example
    ``"('a', -1, 'c', 'd', -1)"`` is the sequence ``(a)(c d)``.

    The complete program was written by Shota Suzuki under the supervision of Professor Rage Uday Kiran.

    *Output.* :meth:`getPatterns` maps each pattern (str, the string form of a tuple of the items, in which ``-1``
    closes each itemset) to the support of the pattern (int). :meth:`getPatternsAsDataFrame` returns the columns
    ``Patterns`` (the key of :meth:`getPatterns`) and ``Support``:

    * ``Support`` (int) -- number of sequences that contain the pattern

    How it works
    ------------
    The miner performs the depth-first search of SPADE over the vertical layout of the database and restricts every
    extension to the items that keep the distinct items of the pattern pairwise neighbours. The algorithm has the
    following steps.

    1. *Id-lists.* One scan of the database builds the id-list of every item, which maps every sequence that contains
       the item to the positions of the itemsets that contain it. Every distinct item is a candidate; the items that
       occur in at least minSup sequences are the frequent items, which are reported and sorted by name.
    2. *Admissible items.* For a pattern :math:`\alpha` with the set of distinct items :math:`D`, an item :math:`i` is
       admissible if :math:`i \in D` or :math:`i \in N(x)` for every :math:`x \in D`. Only admissible frequent items are
       used for the extensions of :math:`\alpha`.
    3. *Sequence extension.* For every admissible item :math:`i`, the pattern :math:`\alpha` followed by the itemset
       :math:`(i)` is a candidate. In every sequence in which :math:`\alpha` occurs, its end positions are the positions
       of :math:`i` after the first end position of :math:`\alpha`; its support is the number of sequences with at least
       one such position.
    4. *Itemset extension.* For every admissible item :math:`i` that follows the items of the last itemset of
       :math:`\alpha` in sorted order, the pattern whose last itemset is extended by :math:`i` is a candidate; its end
       positions are the end positions of :math:`\alpha` at which :math:`i` also occurs.
    5. *Recursion.* Every candidate whose support reaches minSup is reported and extended recursively with the
       positions computed in step 3 or 4.

    *Pruning.* Since the support of a sequence is anti-monotone with respect to containment, an infrequent candidate has
    no frequent extension, so that its branch is not explored. Since every distinct item of an extension is admissible,
    the distinct items of every generated pattern are pairwise neighbours, and a pattern that violates the neighbourhood
    constraint is never generated, which implies that it is never counted.

    *Invariant.* For every pattern of the search and every sequence that contains it, the stored positions are exactly
    the positions at which an occurrence of the pattern can end; the first of them is the earliest end, which is the
    position after which a sequence extension must occur.

    *Termination.* A branch ends when no admissible extension is frequent.

    *Running example* (the database and neighbourhood of the Examples, minSup = 2). The supports of the items are a 4,
    b 3, c 4 and d 3. From (a), the sequence extensions (a)(c) and (a)(d) are frequent with support 3, whereas (a)(b)
    occurs in one sequence and the itemset extensions (a b) and (a c) in one each. From (b), d is not admissible, since
    b and d are not neighbours; hence (b)(d), which occurs in two sequences, is never generated. The search counts the
    four items and 36 extensions, so :meth:`getNumberOfCandidates` returns 40, and nine patterns are reported.

    References
    ----------
    .. [1] M. J. Zaki, "SPADE: an efficient algorithm for mining frequent sequences," *Machine Learning*, vol. 42,
       no. 1-2, pp. 31-60, 2001. https://doi.org/10.1023/A:1007652502315

    Examples
    --------
    The running example has four sequences over four locations ``a``, ``b``, ``c`` and ``d``; since the items of an
    itemset are separated by white space, the location names of a sequence file cannot contain spaces, and letters
    are used instead of ``Point(x y)``. Every itemset is closed by ``-1`` and every sequence by ``-2``. The locations
    ``b`` and ``d`` are the only pair that are not neighbours, so that ``(b)(d)``, which occurs in two sequences, is
    not a pattern at minSup = 2.

    >>> with open("geoSequences.txt", "w") as f:
    ...     _ = f.write("a -1 b c -1 d -1 -2\n"
    ...                 "a b -1 c -1 -2\n"
    ...                 "a -1 c -1 d -1 -2\n"
    ...                 "b -1 a c -1 d -1 -2\n")
    >>> neighbours = {"a": ["b", "c", "d"], "b": ["a", "c"], "c": ["a", "b", "d"], "d": ["a", "c"]}
    >>> with open("geoSequenceNeighbours.txt", "w") as f:
    ...     for item, near in neighbours.items():
    ...         _ = f.write("\t".join([item] + near) + "\n")
    >>> from PAMI.georeferencedFrequentSequencePattern.basic.GFSP_Miner import GFSP_Miner
    >>> miner = GFSP_Miner("geoSequences.txt", "geoSequenceNeighbours.txt", minSup=2)
    >>> miner.mine()
    Frequent patterns were generated successfully using GFSPMiner algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ('a', -1) 4
    ('a', -1, 'c', -1) 3
    ('a', -1, 'c', -1, 'd', -1) 2
    ('a', -1, 'd', -1) 3
    ('b', -1) 3
    ('b', -1, 'c', -1) 2
    ('c', -1) 4
    ('c', -1, 'd', -1) 3
    ('d', -1) 3

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("geoSequentialPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (9, 2)
    """
    pass


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = GFSP_Miner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = GFSP_Miner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        _Patterns = _ap.getPatterns()
        print("Total number of Frequent Patterns:", len(_Patterns))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: GFSP_Miner.py <inputFile> <outputFile> <neighbourFile> <minSup> [<separator>]")
        _ab._sys.exit(1)
