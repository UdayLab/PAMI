"""GeoBitGrowth: geo-referenced frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`GeoBitGrowth`; :class:`GeoBitGrowthNoMerge` is its ablation without merging of identical transactions.
"""
from collections import Counter
from PAMI.georeferencedFrequentPattern.basic.FSPGrowth import FSPGrowth, _ab


class GeoBitGrowth(FSPGrowth):
    r"""Geo-referenced frequent pattern mining with the GeoBit-growth algorithm.

    GeoBit-growth (geo-referenced bitset pattern growth) discovers the complete set of geo-referenced frequent
    patterns (GFPs) of FSP-growth [1]_, the sets of pairwise neighbouring items whose support reaches minSup.
    Instead of an FP-tree over all frequent items, it encodes every transaction, for each of its items, as a
    bitset over the preceding neighbours of that item only, so that a code has at most as many bits as the
    largest neighbourhood. Identical transactions are merged first, which distinguishes it from
    :class:`GFPGrowthLocal`.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GeoBitGrowth", ...)``,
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
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    GeoBitGrowthNoMerge : The same without merging identical transactions.
    GFPGrowthLocal : Neighbourhood-local bitsets without transaction merging.
    PGeoBitGrowth : Compiled and multi-threaded GeoBit-growth.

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

    Let :math:`L` be the list of the frequent items in descending order of support (ties broken by name), and for
    every frequent item :math:`x` let :math:`N_<(x) = \{b_0, \dots, b_{k-1}\}` be its neighbours that precede
    :math:`x` in :math:`L`, numbered in the order of :math:`L`. The code of a transaction :math:`t` that contains
    :math:`x` is the bitset of the indices :math:`j` with :math:`b_j \in t`, and the local base :math:`E_x` of
    :math:`x` is the set of the non-zero codes of these transactions, each with its weight, the number of
    transactions that have it. A code has at most :math:`\Delta = \max_x |N_<(x)|` bits instead of :math:`|L|`
    bits. The local adjacency bitset :math:`A_j` of :math:`b_j` holds the indices :math:`i < j` such that
    :math:`b_i` is a neighbour of :math:`b_j`. A candidate is a pattern whose support the algorithm computes and
    compares with minSup. The patterns and supports are those of FSP-growth.

    Two items are neighbours only if each lists the other (mutual rule), as the definition requires; for an
    asymmetric neighbourhood file a pair that is listed in one direction only is therefore not a pair of neighbours,
    and the patterns equal those of the other miners of the family.

    The constructor, the readers and the output methods are those of :class:`FSPGrowth`.

    *Output.* :meth:`getPatterns` maps each pattern (str, the items of the pattern joined by a tab) to the support of
    the pattern (int). :meth:`getPatternsAsDataFrame` returns the columns ``Patterns`` (the items of the pattern
    joined by a space) and ``Support``:

    * ``Support`` (int) -- number of transactions that contain the pattern

    How it works
    ------------
    GeoBit-growth mines every GFP from the local base of its last item in :math:`L`, in which a transaction is a short
    bitset over the preceding neighbours of that item, so that every extension is pairwise neighbouring by
    construction. The algorithm has the following steps.

    1. *Input.* The reader of :class:`FSPGrowth` reads the transactions and reduces the neighbourhood file to the
       pairs of mutual neighbours.
    2. *Support of the items.* One scan counts the support of every item; the frequent items, ordered by descending
       support (ties broken by name), form :math:`L`, and for every :math:`x` the preceding neighbours
       :math:`N_<(x)` receive the bits :math:`0, \dots, k-1`.
    3. *Merging of transactions.* The transactions, restricted to the frequent items, are counted with a hash map,
       so that identical transactions become one transaction with their number as weight.
    4. *Local bases.* For every transaction and every frequent item :math:`x` of it, the code of the transaction in
       :math:`E_x` is computed, and its weight is added to that code, so that identical codes of a local base are
       merged.
    5. *Recursive mining.* The base of a suffix :math:`S`, initially :math:`E_x` with :math:`S = \{x\}`, is mined
       as follows. The support of every bit :math:`j` is the total weight of the codes that contain it, which equals
       :math:`sup(\{b_j\} \cup S)`; the set :math:`F` of the bits whose support reaches minSup is computed, and
       every :math:`\{b_j\} \cup S` with :math:`j \in F` is output. For every :math:`j \in F` with
       :math:`A_j \wedge F \neq 0`, the projected base of :math:`b_j` holds the codes :math:`p \wedge A_j \wedge F`
       of the codes :math:`p` that contain bit :math:`j`, non-zero codes only and identical codes merged; it is mined
       recursively with the suffix :math:`\{b_j\} \cup S`.
    6. *Termination.* A branch ends when no bit of a base is frequent or no frequent bit has a frequent preceding
       neighbour. The output consists of the frequent items and of every pattern output in step 5, returned by
       :meth:`getPatterns`.

    *Pruning.* A bit whose support is below minSup is dropped from every projected base, since every superset of an
    infrequent pattern is infrequent; a bit outside :math:`A_j` is dropped from the base of :math:`b_j`, since a
    pattern with two items that are not neighbours is not a GFP. Both removals are therefore safe.

    *Invariant.* Every code of the base of a suffix :math:`S` contains only items that precede every item of
    :math:`S` in :math:`L` and are neighbours of every item of :math:`S`, and the total weight of the codes that
    contain bit :math:`j` is :math:`sup(\{b_j\} \cup S)`. Hence every pattern output is a GFP, and every GFP is
    output exactly once, from the base of its last item.

    *Running example* (the database of the Examples, minSup = 3). :math:`L` is Point(0 0):6, Point(0 1):5, Point(1 0):5,
    Point(2 0):4, Point(5 5):3; :math:`N_<` is {Point(0 0)} for Point(0 1), {Point(0 0), Point(0 1)} for Point(1 0) and
    {Point(1 0)} for Point(2 0), and empty otherwise. Merging joins the second and the seventh transaction into one of
    weight 2, so that six weighted transactions remain. With :math:`b_0` = Point(0 0) and :math:`b_1` = Point(0 1), the
    base of Point(1 0) is :math:`\{\{b_0, b_1\}: 3, \{b_0\}: 1, \{b_1\}: 1\}`, so both bits have support 4 and {Point(0
    0), Point(1 0)} and {Point(0 1), Point(1 0)} are output; the projected base of :math:`b_1` (:math:`A_1 = \{0\}`) is
    :math:`\{\{b_0\}: 3\}`, which gives {Point(0 0), Point(0 1), Point(1 0)} with support 3. The base of Point(2 0) is
    :math:`\{\{b_0\}: 2\}` with :math:`b_0` = Point(1 0) (the transactions 1 and 4), whose support 2 is below minSup,
    and the base of Point(0 1) is :math:`\{\{b_0\}: 4\}`, which gives {Point(0 0), Point(0 1)} with support 4.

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
    >>> from PAMI.georeferencedFrequentPattern.basic.GeoBitGrowth import GeoBitGrowth
    >>> miner = GeoBitGrowth(db, nb, minSup=3)
    >>> miner.mine()
    Frequent Spatial Patterns successfully generated using GeoBitGrowth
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
    """
    _merge = True

    def _encode(self, rank, pairs, prec):
        base = [{} for _ in pairs]
        if self._merge:
            whole = Counter(frozenset([rank[i] for i in t if i in rank]) for t in self._Database).items()
        else:
            whole = ((frozenset([rank[i] for i in t if i in rank]), 1) for t in self._Database)
        for s, w in whole:
            n = len(s)
            for x in s:
                d = pairs[x]
                p = 0
                if len(d) <= n:
                    for y, bit in d:
                        if y in s:
                            p |= bit
                else:
                    g = prec[x].get
                    for y in s:
                        p |= g(y, 0)
                if p:
                    b = base[x]
                    b[p] = b.get(p, 0) + w
        return base

    def mine(self):
        """Mine the complete set of geo-referenced frequent patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.


        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        self._finalPatterns = {}
        self._creatingItemSets()
        self._minSup = minSup = self._convert(self._minSupInput)
        self._mapNeighbours()
        counts = Counter(i for t in self._Database for i in t)
        eligible = {i: c for i, c in counts.items() if c >= minSup}
        self._fpList = fp = sorted(eligible, key=lambda i: (-eligible[i], i))
        rank = {item: r for r, item in enumerate(fp)}
        prec = []  # prec[r]: {preceding neighbour: its local bit}
        for r, item in enumerate(fp):
            q = sorted(rank[y] for y in self._NeighboursMap.get(item, ()) if y in rank and rank[y] < r)
            prec.append({y: 1 << j for j, y in enumerate(q)})
        pairs = [tuple(d.items()) for d in prec]
        base = self._encode(rank, pairs, prec)
        out = {(i,): c for i, c in eligible.items()}
        # the support of every item of the database is computed and tested: each is a candidate
        store = self._candidatePatterns
        keep = store.patterns is not None
        if keep:
            self._recordCandidates((i,) for i in counts)
        else:
            store.count += len(counts)

        def rec(db, names, adj, suffix):
            sup = {}
            for p, w in db.items():
                while p:
                    low = p & -p
                    sup[low] = sup.get(low, 0) + w
                    p ^= low
            # every item of the local base is a candidate, its pattern extended by the item
            if keep:
                self._recordCandidates((names[low.bit_length() - 1],) + suffix for low in sup)
            else:
                store.count += len(sup)
            F = 0
            for low, c in sup.items():
                if c >= minSup:
                    F |= low
            if not F:
                return
            proj = {}
            f = F
            while f:
                low = f & -f
                f ^= low
                j = low.bit_length() - 1
                out[(names[j],) + suffix] = sup[low]
                a = adj[j] & F
                if a:
                    proj[low] = (a, {})
            if not proj:
                return
            for p, w in db.items():
                q = p & F
                while q:
                    low = q & -q
                    q ^= low
                    e = proj.get(low)
                    if e:
                        c = p & e[0]
                        if c:
                            e[1][c] = e[1].get(c, 0) + w
            for low, (_, sub) in proj.items():
                if sub:
                    j = low.bit_length() - 1
                    rec(sub, names, adj, (names[j],) + suffix)

        for x in range(len(fp)):
            db = base[x]
            base[x] = None
            if not db:
                continue
            q = list(prec[x])
            adj = []
            for j, y in enumerate(q):  # local neighbours of b_j that precede b_j
                m = 0
                py = prec[y]
                for i in range(j):
                    if q[i] in py:
                        m |= 1 << i
                adj.append(m)
            rec(db, [fp[y] for y in q], adj, (fp[x],))
        self._finalPatterns = {self._pattern_to_key(p): s for p, s in out.items()}
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent Spatial Patterns successfully generated using %s" % type(self).__name__)


class GeoBitGrowthNoMerge(GeoBitGrowth):
    r"""Geo-referenced frequent pattern mining with GeoBit-growth without merging identical transactions.

    GeoBitGrowthNoMerge is the ablation of :class:`GeoBitGrowth` in which identical transactions are not merged
    before they are encoded. It discovers the same geo-referenced frequent patterns (GFPs) as FSP-growth [1]_ and
    is kept to measure the effect of the merging.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GeoBitGrowthNoMerge",
       ...)``, which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a
       parameter named ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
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
    GeoBitGrowth : The same with merging of identical transactions.
    GFPGrowthLocal : Neighbourhood-local bitsets without transaction merging.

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

    Let :math:`L` be the list of the frequent items in descending order of support (ties broken by name), and for
    every frequent item :math:`x` let :math:`N_<(x) = \{b_0, \dots, b_{k-1}\}` be its neighbours that precede
    :math:`x` in :math:`L`, numbered in the order of :math:`L`. The code of a transaction :math:`t` that contains
    :math:`x` is the bitset of the indices :math:`j` with :math:`b_j \in t`, and the local base :math:`E_x` of
    :math:`x` is the set of the non-zero codes of these transactions, each with its weight, the number of
    transactions that have it. A code has at most :math:`\Delta = \max_x |N_<(x)|` bits instead of :math:`|L|`
    bits. The local adjacency bitset :math:`A_j` of :math:`b_j` holds the indices :math:`i < j` such that
    :math:`b_i` is a neighbour of :math:`b_j`. A candidate is a pattern whose support the algorithm computes and
    compares with minSup. The patterns and supports are those of FSP-growth.

    Two items are neighbours only if each lists the other (mutual rule), as the definition requires; for an
    asymmetric neighbourhood file a pair that is listed in one direction only is therefore not a pair of neighbours,
    and the patterns equal those of the other miners of the family.

    The constructor, the readers and the output methods are those of :class:`FSPGrowth`.

    *Output.* :meth:`getPatterns` maps each pattern (str, the items of the pattern joined by a tab) to the support of
    the pattern (int). :meth:`getPatternsAsDataFrame` returns the columns ``Patterns`` (the items of the pattern
    joined by a space) and ``Support``:

    * ``Support`` (int) -- number of transactions that contain the pattern

    How it works
    ------------
    GeoBitGrowthNoMerge mines every GFP from the local base of its last item in :math:`L`, in which a transaction is a
    short bitset over the preceding neighbours of that item, so that every extension is pairwise neighbouring by
    construction. The algorithm has the following steps.

    1. *Input.* The reader of :class:`FSPGrowth` reads the transactions and reduces the neighbourhood file to the
       pairs of mutual neighbours.
    2. *Support of the items.* One scan counts the support of every item; the frequent items, ordered by descending
       support (ties broken by name), form :math:`L`, and for every :math:`x` the preceding neighbours
       :math:`N_<(x)` receive the bits :math:`0, \dots, k-1`.
    3. *Transactions.* The transactions, restricted to the frequent items, are read one by one, each with weight 1;
       identical transactions are not merged before the encoding.
    4. *Local bases.* For every transaction and every frequent item :math:`x` of it, the code of the transaction in
       :math:`E_x` is computed, and its weight is added to that code, so that identical codes of a local base are
       merged.
    5. *Recursive mining.* The base of a suffix :math:`S`, initially :math:`E_x` with :math:`S = \{x\}`, is mined
       as follows. The support of every bit :math:`j` is the total weight of the codes that contain it, which equals
       :math:`sup(\{b_j\} \cup S)`; the set :math:`F` of the bits whose support reaches minSup is computed, and
       every :math:`\{b_j\} \cup S` with :math:`j \in F` is output. For every :math:`j \in F` with
       :math:`A_j \wedge F \neq 0`, the projected base of :math:`b_j` holds the codes :math:`p \wedge A_j \wedge F`
       of the codes :math:`p` that contain bit :math:`j`, non-zero codes only and identical codes merged; it is mined
       recursively with the suffix :math:`\{b_j\} \cup S`.
    6. *Termination.* A branch ends when no bit of a base is frequent or no frequent bit has a frequent preceding
       neighbour. The output consists of the frequent items and of every pattern output in step 5, returned by
       :meth:`getPatterns`.

    *Pruning.* A bit whose support is below minSup is dropped from every projected base, since every superset of an
    infrequent pattern is infrequent; a bit outside :math:`A_j` is dropped from the base of :math:`b_j`, since a
    pattern with two items that are not neighbours is not a GFP. Both removals are therefore safe.

    *Invariant.* Every code of the base of a suffix :math:`S` contains only items that precede every item of
    :math:`S` in :math:`L` and are neighbours of every item of :math:`S`, and the total weight of the codes that
    contain bit :math:`j` is :math:`sup(\{b_j\} \cup S)`. Hence every pattern output is a GFP, and every GFP is
    output exactly once, from the base of its last item.

    *Running example* (the database of the Examples, minSup = 3). :math:`L` is Point(0 0):6, Point(0 1):5, Point(1 0):5,
    Point(2 0):4, Point(5 5):3; :math:`N_<` is {Point(0 0)} for Point(0 1), {Point(0 0), Point(0 1)} for Point(1 0) and
    {Point(1 0)} for Point(2 0), and empty otherwise. The seven transactions are encoded one by one, and the identical
    codes of the second, the seventh and the first transaction are merged in the base of Point(1 0). With :math:`b_0` =
    Point(0 0) and :math:`b_1` = Point(0 1), the base of Point(1 0) is :math:`\{\{b_0, b_1\}: 3, \{b_0\}: 1, \{b_1\}:
    1\}`, so both bits have support 4 and {Point(0 0), Point(1 0)} and {Point(0 1), Point(1 0)} are output; the
    projected base of :math:`b_1` (:math:`A_1 = \{0\}`) is :math:`\{\{b_0\}: 3\}`, which gives {Point(0 0), Point(0 1),
    Point(1 0)} with support 3. The base of Point(2 0) is :math:`\{\{b_0\}: 2\}` with :math:`b_0` = Point(1 0) (the
    transactions 1 and 4), whose support 2 is below minSup, and the base of Point(0 1) is :math:`\{\{b_0\}: 4\}`, which
    gives {Point(0 0), Point(0 1)} with support 4.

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
    >>> from PAMI.georeferencedFrequentPattern.basic.GeoBitGrowth import GeoBitGrowthNoMerge
    >>> miner = GeoBitGrowthNoMerge(db, nb, minSup=3)
    >>> miner.mine()
    Frequent Spatial Patterns successfully generated using GeoBitGrowthNoMerge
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
    """
    _merge = False
