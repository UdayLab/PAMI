"""GFPCBitDFSPlus: geo-referenced frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`GFPCBitDFSPlus`.
"""

from PAMI.georeferencedFrequentPattern.basic._gfpVerticalBase import _GFPVerticalMiner, _ab
from PAMI.georeferencedFrequentPattern.basic._gfpVerticalParCore import GFPCBitDFSPlus as _Engine


class GFPCBitDFSPlus(_GFPVerticalMiner):
    r"""Geo-referenced frequent pattern mining with the GFP-CBitDFS+ algorithm of the GeoVert framework.

    GFP-CBitDFS+ is the compiled and multi-threaded version of GFP-CBitDFS in the GeoVert framework. It
    discovers the same geo-referenced frequent patterns (GFPs), the sets of pairwise neighbouring items whose
    support reaches minSup, but mines the class of every frequent item in the transactions of that item only,
    with compiled kernels and independent classes on several threads.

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
    threads : int or None, default=None
        Number of threads that mine independent equivalence classes. None reads the environment variable
        ``GFP_THREADS``, and one thread is used if it is not set.
    timeout : float or None
        Not an argument of this constructor, which accepts neither ``timeout`` nor ``memoryLimitMB``. The limit is
        the attribute ``timeout`` (2700 seconds, or the value of ``PAMI_MINING_TIMEOUT``), which may be assigned after
        construction or passed to :meth:`mine` as ``mine(timeout=...)``.
    memoryLimitMB : float or None
        Not an argument of this constructor. The limit is the attribute ``memoryLimitMB`` (None), which may be
        assigned after construction or passed to :meth:`mine` as ``mine(memoryLimitMB=...)``.
    keepCandidates : bool or None, default=None
        True keeps the candidates tested by :meth:`mine`, so that :meth:`getCandidatePatterns` can return them,
        and False does not keep them; None, the default, takes the default of the class, which is
        False. Their number, :meth:`getNumberOfCandidates`, is counted in either case.

    Attributes
    ----------
    timeout : float or None
        Time limit of one call of :meth:`mine`, in seconds; None means no limit. It is 2700 seconds, or the value
        of ``PAMI_MINING_TIMEOUT``, unless it is assigned after construction.
    memoryLimitMB : float or None
        Limit of the resident memory of the process during :meth:`mine`, in mebibytes; None means no limit.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GFPCBitDFSPlus", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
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
       - ``threads``: None or an int of at least 1 (threads; None reads the environment variable GFP_THREADS).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    GFPCBitDFS : The same representation in Python.
    GFPBitDFSPlus : Compiled GFP-BitDFS.
    GFPTidDFSPlus : Compiled GFP-TidDFS.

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


    As in GFP-CBitDFS, a pattern :math:`Px` stores the bitset of :math:`D(Px) = T(P) \setminus T(Px)` (the diffset of
    Zaki and Gouda); :math:`D(Pxy) = D(Py) \wedge \neg D(Px)` and
    :math:`sup(Pxy) = sup(Px) - |D(Pxy)|`. The class of a single item uses
    :math:`D(xy) = T(x) \wedge \neg T(y)`.

    The improved versions require the package ``numba``, the optional extra ``fast`` of PAMI
    (``pip install pami[fast]``); without it, importing the module raises ImportError.

    Since ``numba`` is an optional dependency, the example is not run by the tests.

    *Output.* :meth:`getPatterns` maps each pattern (str, the items of the pattern joined by a tab) to the support of
    the pattern (int). :meth:`getPatternsAsDataFrame` returns the columns ``Patterns`` (the items of the pattern
    joined by a space) and ``Support``:

    * ``Support`` (int) -- number of transactions that contain the pattern

    How it works
    ------------
    GFP-CBitDFS+ searches the same space as GFP-CBitDFS, but it mines the class of every frequent item as an independent
    task in the transactions of that item only, with compiled kernels on several threads. The algorithm has the
    following steps.

    1. *Input.* A local text file is read directly by the engine; any other input (another file format, a URL or a data
       frame) is first read by the reader of :class:`FSPGrowth` and written to temporary tab-separated files. The files
       are parsed in chunks by a compiled reader that maps the item names to integer identifiers.
    2. *Supports and vertical lists.* The support of every item is counted; since every superset of an infrequent item
       is infrequent, only the frequent items are kept and ranked by increasing support, ties broken by name. The
       tid-lists of the frequent items are stored in two arrays in compressed sparse row form.
    3. *Forward neighbourhoods.* As in GFP-CBitDFS, the last line of an item gives its neighbours, a pair is kept only
       if each item lists the other (mutual rule), and every item :math:`k` keeps :math:`N_>(k)`.
    4. *Tasks.* The class of every item :math:`x` with a non-empty :math:`N_>(x)`, that is, the set of GFPs whose item
       of smallest rank is :math:`x`, is one task. The tasks are sorted by decreasing estimated cost
       :math:`sup(x)(|N_>(x)| + 1)^2`, grouped into chunks of about :math:`1/(32P)` of the total cost, where :math:`P`
       is ``threads``, and executed by a pool of :math:`P` threads, each of which takes the next chunk when it becomes
       idle; the compiled kernels release the global interpreter lock.
    5. *Class-local projection.* In the class of :math:`x`, the transactions of :math:`T(x)` are renumbered :math:`0,
       \dots, sup(x) - 1`. For every :math:`y \in N_>(x)` the positions of :math:`T(x) \cap T(y)` are found by a merge,
       or by galloping (exponential and binary) search when :math:`|T(y)| > 16 |T(x)|`, and a local adjacency matrix
       records which items of :math:`N_>(x)` are forward neighbours of one another. The pairs :math:`\{x, y\}` with at
       least minSup positions are the members of the class.
    6. *Depth-first search.* An iterative depth-first search with an explicit stack of frames joins two members
       :math:`Px` and :math:`Py` of a class only if :math:`y \in N_>(x)`, and every frequent join becomes a node
       (parent, item, support) of an output array and a member of the class of :math:`Px`. A member :math:`Px` stores
       its diffset :math:`D(Px)`, relative to the transactions of its prefix, as a sparse list of its non-zero words; a
       join computes :math:`D(Pxy) = D(Py) \wedge \neg D(Px)` by a merge on the word index and is abandoned as soon as
       :math:`|D(Pxy)| > sup(Px) - minSup`, which is equivalent to :math:`sup(Pxy) < minSup`.
    7. *Termination.* A task ends when its stack is empty. The nodes of all tasks are decoded into patterns of item
       names, which :meth:`getPatterns` returns with the frequent items, and the times of the phases are stored in
       ``_phases``.

    *Pruning and invariant.* They are those of GFP-CBitDFS: a join whose support is below minSup is discarded with its
    subtree, since support is anti-monotone, and a join of two items that are not neighbours is never formed, so
    that every member of a class is a GFP whose items, in increasing rank, are pairwise neighbours. Since the class
    of :math:`x` lives in the transactions of :math:`x` only, a bit vector of the class has
    :math:`\lceil sup(x)/64 \rceil` words instead of :math:`\lceil |TDB|/64 \rceil`.

    *Running example* (the database of the Examples, minSup = 3, transactions :math:`t_1, \dots, t_7`). The ranks and
    forward neighbourhoods are those of GFP-CBitDFS, and the tasks are the classes of Point(0 1), Point(1 0) and Point(2
    0), in this order of decreasing estimated cost 45, 20 and 16. In the class of Point(0 1), the transactions
    :math:`t_1, t_2, t_3, t_5, t_7` receive the local positions 0 to 4; the projection of Point(1 0) is :math:`\{0, 1,
    3, 4\}` and that of Point(0 0) is :math:`\{0, 1, 2, 4\}`, both of size 4, and their diffsets are :math:`\{2\}` and
    :math:`\{3\}`, and the join has :math:`D = \{3\} \setminus \{2\} = \{3\}`, whose size 1 does not exceed :math:`4 -
    3`, which gives {Point(0 1), Point(1 0), Point(0 0)} with support 3. In the class of Point(2 0) (:math:`t_1, t_3,
    t_4, t_6`), the projection of Point(1 0) is :math:`\{0, 2\}`, of size 2, so the class has no member; the class of
    Point(1 0) gives {Point(1 0), Point(0 0)} with support 4.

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
    >>> from PAMI.georeferencedFrequentPattern.basic.GFPCBitDFSPlus import GFPCBitDFSPlus  # doctest: +SKIP
    >>> miner = GFPCBitDFSPlus(db, nb, minSup=3, threads=2)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Geo-referenced frequent patterns successfully generated using GFPCBitDFSPlus
    >>> patterns = {tuple(sorted(p.split("\t"))): s for p, s in miner.getPatterns().items()}  # doctest: +SKIP
    >>> for pattern, support in sorted(patterns.items()):  # doctest: +SKIP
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
    >>> miner.getPatternsAsDataFrame().shape  # doctest: +SKIP
    (9, 2)

    From a terminal, the program reads ``inputFile`` and ``neighbourFile``, mines them with ``minSup``
    and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.georeferencedFrequentPattern.basic.GFPCBitDFSPlus inputFile outputFile neighbourFile minSup [sep]
    """
    _engine = _Engine
    _label = "GFPCBitDFSPlus"

    def __init__(self, iFile, nFile, minSup, sep="\t", threads=None):
        """Store the parameters of the miner; they are described in the class docstring."""
        super().__init__(iFile, nFile, minSup, sep, threads=threads)


if __name__ == "__main__":
    if len(_ab._sys.argv) in (5, 6):
        _ap = GFPCBitDFSPlus(*_ab._sys.argv[1:2], *_ab._sys.argv[3:5], *(_ab._sys.argv[5:6] or ["\t"]))
        _ap.mine()
        print("Total number of GFPs:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: GFPCBitDFSPlus.py <inputFile> <outputFile> <neighbourFile> <minSup> [<separator>]")
        _ab._sys.exit(1)
