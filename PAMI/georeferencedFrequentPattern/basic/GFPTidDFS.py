"""GFPTidDFS: geo-referenced frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`GFPTidDFS`.
"""

from PAMI.georeferencedFrequentPattern.basic._gfpVerticalBase import _GFPVerticalMiner, _ab
from PAMI.georeferencedFrequentPattern.basic._gfpVerticalCore import GFPTidDFS as _Engine


class GFPTidDFS(_GFPVerticalMiner):
    r"""Geo-referenced frequent pattern mining with the GFP-TidDFS algorithm of the GeoVert framework.

    GFP tid-list depth-first search (GFP-TidDFS) discovers the complete set of geo-referenced frequent patterns (GFPs), the sets of pairwise
    neighbouring items whose support reaches minSup, by a depth-first search over the vertical layout of the
    database in the GeoVert framework [1]_. Within the framework it stores the transactions of a pattern as a sorted list of transaction identifiers (tid-list) and
    joins two lists by a sorted merge that is abandoned as soon as the result cannot reach minSup.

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
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1) is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of a text file, and of the items of a pattern in the output.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    Attributes
    ----------
    phases : dict
        Wall-clock times of the phases ``read``, ``prepare``, ``mine`` and ``output`` of the last call of
        :meth:`mine`, in seconds, and the number of threads.

    See Also
    --------
    GFPBitDFS : Bit vectors.
    GFPCBitDFS : Complementary bitsets.
    GFPTidDFSPlus : Compiled and multi-threaded GFP-TidDFS.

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

    The GeoVert (geo-referenced vertical mining) framework [1]_ scans the database twice, for the supports and then
    for the vertical lists of the frequent items. It orders the frequent items by increasing support (ties broken by
    name) and gives every item :math:`k` only its neighbours that follow it, :math:`N_>(k)`, so that every pairwise
    neighbouring set is enumerated exactly once, as an ordered path :math:`k_1 < k_2 < \dots`. The class of a prefix
    :math:`P` is grown by joining two members :math:`Px` and :math:`Py` (:math:`x < y`) only if :math:`y` is a
    neighbour of :math:`x`; since :math:`Px` and :math:`Py` are GFPs, :math:`P \cup \{x, y\}` is pairwise
    neighbouring. The number of joins is therefore at most :math:`\max_k |N_>(k)|` times the number of GFPs. The
    patterns and supports are those of FSP-growth [2]_.

    The neighbourhood is expected to be symmetric. Two items are neighbours only if each lists the other (mutual
    rule) and, when an item has several lines, the last line is used; for an asymmetric file the result therefore
    can differ from that of FSPGrowth, which accepts a pair that is listed in one direction.

    A local text file is read directly by the engine; any other input (another file format, a URL or a data frame)
    is first read by the reader of :class:`FSPGrowth` and written to temporary tab-separated files.

    The transactions of a pattern are a sorted tid-list; :math:`T(Pxy)` is the sorted merge of the
    tid-lists of :math:`Px` and :math:`Py`, which is abandoned as soon as the remaining identifiers
    cannot reach minSup (:math:`\min(|T(Px)|, |T(Py)|) \geq minSup` is checked first).

    References
    ----------
    .. [1] P. Veena and R. Uday Kiran, "GeoVert: Neighborhood-Restricted Vertical Mining of Geo-referenced
       Frequent Patterns in Very Large Spatiotemporal Databases" (manuscript).
    .. [2] R. U. Kiran, S. Shrivastava, P. Fournier-Viger, K. Zettsu, M. Toyoda and M. Kitsuregawa, "Discovering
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
    >>> from PAMI.georeferencedFrequentPattern.basic.GFPTidDFS import GFPTidDFS
    >>> miner = GFPTidDFS(db, nb, minSup=3)
    >>> miner.mine()
    Geo-referenced frequent patterns successfully generated using GFPTidDFS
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

       $ python -m PAMI.georeferencedFrequentPattern.basic.GFPTidDFS inputFile outputFile neighbourFile minSup [sep]
    """
    _engine = _Engine
    _label = "GFPTidDFS"


if __name__ == "__main__":
    if len(_ab._sys.argv) in (5, 6):
        _ap = GFPTidDFS(*_ab._sys.argv[1:2], *_ab._sys.argv[3:5], *(_ab._sys.argv[5:6] or ["\t"]))
        _ap.mine()
        print("Total number of GFPs:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: GFPTidDFS.py <inputFile> <outputFile> <neighbourFile> <minSup> [<separator>]")
