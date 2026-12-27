"""GFPCBitDFS: geo-referenced frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`GFPCBitDFS`.
"""

from PAMI.georeferencedFrequentPattern.basic._gfpVerticalBase import _GFPVerticalMiner, _ab
from PAMI.georeferencedFrequentPattern.basic._gfpVerticalCore import GFPCBitDFS as _Engine


class GFPCBitDFS(_GFPVerticalMiner):
    r"""Geo-referenced frequent pattern mining with the GFP-CBitDFS algorithm of the GeoVert framework.

    GFP complementary-bitset depth-first search (GFP-CBitDFS) discovers the complete set of geo-referenced frequent patterns (GFPs), the sets of pairwise
    neighbouring items whose support reaches minSup, by a depth-first search over the vertical layout of the
    database in the GeoVert framework. Within the framework it stores a pattern :math:`Px` of the class of :math:`P` by the bitset of
    :math:`D(Px) = T(P) \setminus T(Px)`, the transactions of the prefix that lose :math:`x`
    (diffsets stored as bitsets), which are small on dense databases.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. In a file every line is a
        transaction whose items (e.g. locations such as ``Point(0 0)``) are separated by ``sep``; the format (csv,
        tsv, txt, parquet, feather, json, jsonl or xlsx) is detected from the extension. A data frame has a column
        ``Transactions`` (or ``Patterns``) whose rows are lists of items or strings of items joined by ``sep``.
        Duplicate items of a transaction are removed.
    nFile : str, os.PathLike or pandas.DataFrame
        Neighbourhood file: the name or URL of a file in which every line holds an item followed by its neighbours,
        separated by ``sep``, or a data frame with the columns ``items`` and ``Neighbours`` (a list of the
        neighbours of the item in every row). An item without a line has no neighbours.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1] is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of a text file, and of the items of a pattern in the output.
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
    timeout : float or None
        Time limit of one call of :meth:`mine`, in seconds; None means no limit.
    memoryLimitMB : float or None
        Limit of the resident memory of the process during :meth:`mine`, in mebibytes; None means no limit.
    keepCandidates : bool
        Whether :meth:`getCandidatePatterns` keeps the candidates tested by :meth:`mine` (see
        :meth:`getNumberOfCandidates`).
    phases : dict
        Wall-clock times of the phases ``read``, ``prepare``, ``mine`` and ``output`` of the last call of
        :meth:`mine`, in seconds, and the number of threads.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GFPCBitDFS", ...)``, which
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
    GFPBitDFS : Bit vectors.
    GFPTidDFS : Tid-lists.
    GFPCBitDFSPlus : Compiled and multi-threaded GFP-CBitDFS.

    Notes
    -----
    Let :math:`I` be a set of items (spatial objects such as the locations ``Point(x y)``), let a transactional
    database :math:`TDB` be a list of transactions, each a subset of :math:`I`, and let :math:`N(i) \subseteq I` be
    the neighbours of item :math:`i` given by the neighbourhood file. The support of a pattern :math:`X \subseteq I`,
    :math:`sup(X)`, is the number of transactions that contain :math:`X`. :math:`X` is a geo-referenced frequent
    pattern (GFP) if :math:`sup(X) \geq minSup` and its items are pairwise neighbours, that is,
    :math:`j \in N(i)` for every two distinct items :math:`i, j \in X`; a single item is a GFP if it is frequent,
    whether or not it has neighbours. Since both conditions are anti-monotone, no superset of a pattern that
    violates either of them is examined.

    In the GeoVert (geo-referenced vertical mining) framework the frequent items are ranked by increasing support
    (ties broken by name), and :math:`N_>(k)` denotes the neighbours of item :math:`k` whose rank is larger than that
    of :math:`k`. :math:`T(X)` is the set of transactions that contain :math:`X`, so that :math:`sup(X) = |T(X)|`,
    and the class of a prefix :math:`P` is the set of GFPs :math:`Px = P \cup \{x\}` whose item :math:`x` follows
    every item of :math:`P` in rank. A candidate is a pattern whose support the algorithm computes and compares
    with minSup. The patterns and supports are those of FSP-growth [1]_.

    Two items are neighbours only if each lists the other (mutual rule), as the definition requires, and, when an
    item has several lines, the last line is used; the patterns therefore equal those of FSPGrowth, also for an
    asymmetric neighbourhood file.


    A pattern :math:`Px` stores the bitset of :math:`D(Px) = T(P) \setminus T(Px)` (the diffset of
    Zaki and Gouda); :math:`D(Pxy) = D(Py) \wedge \neg D(Px)` and
    :math:`sup(Pxy) = sup(Px) - |D(Pxy)|`. The class of a single item uses
    :math:`D(xy) = T(x) \wedge \neg T(y)`.

    How it works
    ------------
    GFP-CBitDFS enumerates the pairwise neighbouring itemsets as paths of increasing rank in the neighbourhood graph and
    computes their supports from the vertical layout of the database, so that its search space contains no set with
    two items that are not neighbours. The algorithm has the following steps.

    1. *Input.* A local text file is read directly by the engine; any other input (another file format, a URL or a data
       frame) is first read by the reader of :class:`FSPGrowth` and written to temporary tab-separated files.
    2. *Support of the items.* A first scan counts the support of every item and the number of transactions, from which
       the absolute minSup is derived. Since every superset of an infrequent item is infrequent, only the frequent items
       are kept; they are ranked by increasing support, ties broken by name.
    3. *Forward neighbourhoods.* For every frequent item :math:`k`, the last line of the neighbourhood file that starts
       with :math:`k` gives its neighbours, and an item :math:`y` is kept in :math:`N_>(k)` only if its rank is larger
       than that of :math:`k` and :math:`y` also lists :math:`k` (mutual rule).
    4. *Vertical lists.* A second scan builds the bit vector :math:`T(k)` of every frequent item, in which bit :math:`t`
       is set if transaction :math:`t` contains :math:`k`.
    5. *Depth-first search.* For every item :math:`x` and every :math:`y \in N_>(x)` in increasing rank, the diffset
       :math:`D(xy) = T(x) \wedge \neg T(y)` is computed and :math:`sup(xy) = sup(x) - |D(xy)|`; the frequent pairs form
       the class of :math:`x`, each stored as (item, diffset, support). Within the class of a prefix :math:`P`, a member
       :math:`Px` is joined with every later member :math:`Py` such that :math:`y \in N_>(x)`, with :math:`D(Pxy) =
       D(Py) \wedge \neg D(Px)` and :math:`sup(Pxy) = sup(Px) - |D(Pxy)|`; this holds since :math:`T(Pxy) = T(Px) \cap
       T(Py)` implies :math:`D(Pxy) = T(Px) \setminus T(Py) = D(Py) \setminus D(Px)`. The frequent joins form the class
       of :math:`Px`, which is searched recursively before the next member of the class of :math:`P`.
    6. *Termination.* A branch ends when a class has no frequent join. The output consists of the frequent items and of
       every frequent join, with their supports, decoded into item names and returned by :meth:`getPatterns`.

    *Pruning.* A candidate is kept only if :math:`|D(Pxy)| \leq sup(Px) - minSup`, which is equivalent to
    :math:`sup(Pxy) \geq minSup`; a rejected candidate is discarded together with its whole subtree, which is safe since
    :math:`T(Pxyz) \subseteq T(Pxy)` implies :math:`sup(Pxyz) \leq sup(Pxy) < minSup`. A join of :math:`Px` and
    :math:`Py` with :math:`y \notin N_>(x)` is never formed, since a set that contains two items that are not neighbours
    is not a GFP, and neither is any of its supersets.

    *Invariant.* Every member of a class is a GFP whose items, in increasing rank, are pairwise neighbours.
    When :math:`Px` and :math:`Py` are members and :math:`y \in N_>(x)`, every item of :math:`P` is a neighbour of
    both :math:`x` and :math:`y`, which implies that :math:`P \cup \{x, y\}` is pairwise neighbouring. Every such
    set is therefore generated exactly once, from its items in increasing rank, and the number of joins is at most
    :math:`\max_k |N_>(k)|` times the number of GFPs.

    *Running example* (the database of the Examples, minSup = 3, transactions :math:`t_1, \dots, t_7`). The ranks in
    increasing support are Point(5 5):3, Point(2 0):4, Point(0 1):5, Point(1 0):5 and Point(0 0):6. The non-empty
    forward neighbourhoods are {Point(1 0)} for Point(2 0), {Point(1 0), Point(0 0)} for Point(0 1) and {Point(0 0)} for
    Point(1 0), so that {Point(0 0), Point(2 0)}, although it occurs in four transactions, is never formed. The
    candidate {Point(2 0), Point(1 0)} has :math:`D = T(\text{Point(2 0)}) \setminus T(\text{Point(1 0)}) = \{t_3,
    t_6\}`, whose size 2 exceeds :math:`4 - 3 = 1`, so it is pruned. In the class of Point(0 1), :math:`D = \{t_3\}` for
    {Point(0 1), Point(1 0)} and :math:`D = \{t_5\}` for {Point(0 1), Point(0 0)}, so that both have support :math:`5 -
    1 = 4`; their join has :math:`D = \{t_5\} \setminus \{t_3\} = \{t_5\}`, whose size 1 does not exceed :math:`4 - 3`,
    and gives {Point(0 1), Point(1 0), Point(0 0)} with support :math:`4 - 1 = 3`. In the class of Point(1 0), :math:`D
    = \{t_5\}` gives {Point(1 0), Point(0 0)} with support 4. Beyond the five items, five candidates are tested, four of
    which are GFPs; with the five frequent items they are the nine patterns of the Examples, and
    :meth:`getNumberOfCandidates` returns 10.

    References
    ----------
    .. [1] R. U. Kiran, S. Shrivastava, P. Fournier-Viger, K. Zettsu, M. Toyoda and M. Kitsuregawa, "Discovering
       frequent spatial patterns in very large spatiotemporal databases," in *Proc. 28th International
       Conference on Advances in Geographic Information Systems (SIGSPATIAL)*, 2020, pp. 445-448.
       https://doi.org/10.1145/3397536.3422206

    Examples
    --------
    The running example of the geo-referenced frequent-pattern miners has seven transactions over five locations.
    Two locations are neighbours when their Euclidean distance is at most 1.5, so that ``Point(0 0)``,
    ``Point(0 1)`` and ``Point(1 0)`` are pairwise neighbours, ``Point(2 0)`` is a neighbour of ``Point(1 0)`` only, and
    ``Point(5 5)`` has no neighbour. Although ``{Point(0 0), Point(2 0)}`` occurs in four transactions, it is not a
    GFP, since its items are not neighbours.

    >>> import pandas as pd
    >>> A, B, C, F, D = "Point(0 0)", "Point(0 1)", "Point(1 0)", "Point(2 0)", "Point(5 5)"
    >>> db = pd.DataFrame({"Transactions": [
    ...     [A, B, C, F], [A, B, C], [A, B, F], [A, C, F, D], [B, C, D], [A, F, D], [A, B, C]]})
    >>> nb = pd.DataFrame({"items": [A, B, C, F, D],
    ...                    "Neighbours": [[B, C], [A, C], [A, B, F], [C], []]})
    >>> from PAMI.georeferencedFrequentPattern.basic.GFPCBitDFS import GFPCBitDFS
    >>> miner = GFPCBitDFS(db, nb, minSup=3)
    >>> miner.mine()
    Geo-referenced frequent patterns successfully generated using GFPCBitDFS
    >>> patterns = {tuple(sorted(p.split("\t"))): s for p, s in miner.getPatterns().items()}
    >>> for pattern, support in sorted(patterns.items()):
    ...     print(pattern, support)
    ('Point(0 0)',) 6
    ('Point(0 0)', 'Point(0 1)') 4
    ('Point(0 0)', 'Point(0 1)', 'Point(1 0)') 3
    ('Point(0 0)', 'Point(1 0)') 4
    ('Point(0 1)',) 5
    ('Point(0 1)', 'Point(1 0)') 4
    ('Point(1 0)',) 5
    ('Point(2 0)',) 4
    ('Point(5 5)',) 3

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("geoFrequentPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (9, 2)

    From a terminal, the program reads ``inputFile`` and ``neighbourFile``, mines them with ``minSup``
    and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.georeferencedFrequentPattern.basic.GFPCBitDFS inputFile outputFile neighbourFile minSup [sep]
    """
    _engine = _Engine
    _label = "GFPCBitDFS"


if __name__ == "__main__":
    if len(_ab._sys.argv) in (5, 6):
        _ap = GFPCBitDFS(*_ab._sys.argv[1:2], *_ab._sys.argv[3:5], *(_ab._sys.argv[5:6] or ["\t"]))
        _ap.mine()
        print("Total number of GFPs:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: GFPCBitDFS.py <inputFile> <outputFile> <neighbourFile> <minSup> [<separator>]")
        _ab._sys.exit(1)
