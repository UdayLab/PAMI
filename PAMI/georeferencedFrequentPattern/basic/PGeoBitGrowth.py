"""PGeoBitGrowth: geo-referenced frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`PGeoBitGrowth`; :class:`PGeoBitGrowth1` runs it on one thread.
"""
import math, os, time  # noqa: E401
from concurrent.futures import ThreadPoolExecutor
import numpy as np
try:
    from numba import njit
except ImportError as _error:
    raise ImportError("PGeoBitGrowth needs the package numba, the optional extra 'fast' of PAMI; "
                      "install it with: pip install pami[fast]") from _error
from PAMI import _databaseIO as _dbIO
from PAMI.georeferencedFrequentPattern.basic.FSPGrowth import FSPGrowth, _ab
from PAMI.georeferencedFrequentPattern.basic._gfpFastIO import TokenTable, csr_transpose, remap
from PAMI._parameterNames import renamedParameters as _renamedParameters

_DEB = np.uint64(0x03F79D71B4CA8B09)
_TAB = np.zeros(64, dtype=np.int64)
with np.errstate(over="ignore"):
  for _i in range(64):
      _TAB[((np.uint64(1) << np.uint64(_i)) * _DEB) >> np.uint64(58)] = _i
_ONE = np.uint64(1)
_ZERO = np.uint64(0)


@njit(cache=True, nogil=True)
def _ctz(low, tab):
    return tab[(low * np.uint64(0x03F79D71B4CA8B09)) >> np.uint64(58)]


@njit(cache=True, nogil=True)
def _merge(C, Wt, s, e, lam):
    """Sort the codes C[s:e] lexicographically, add the weights of equal codes, drop the zero code; return new end."""
    n = e - s
    if n <= 1:
        if n == 1:
            nz = False
            for w in range(lam):
                if C[s, w] != 0:
                    nz = True
            if not nz:
                return s
        return e
    idx = np.argsort(C[s:e, lam - 1], kind="mergesort")
    for w in range(lam - 2, -1, -1):
        key = np.empty(n, dtype=np.uint64)
        for i in range(n):
            key[i] = C[s + idx[i], w]
        idx = idx[np.argsort(key, kind="mergesort")]
    tmpC = np.empty((n, lam), dtype=np.uint64)
    tmpW = np.empty(n, dtype=np.int64)
    for i in range(n):
        for w in range(lam):
            tmpC[i, w] = C[s + idx[i], w]
        tmpW[i] = Wt[s + idx[i]]
    out = s
    i = 0
    while i < n:
        j = i + 1
        wt = tmpW[i]
        while j < n:
            same = True
            for w in range(lam):
                if tmpC[j, w] != tmpC[i, w]:
                    same = False
                    break
            if not same:
                break
            wt += tmpW[j]
            j += 1
        nz = False
        for w in range(lam):
            if tmpC[i, w] != 0:
                nz = True
        if nz:
            for w in range(lam):
                C[out, w] = tmpC[i, w]
            Wt[out] = wt
            out += 1
        i = j
    return out


@njit(cache=True, nogil=True)
def _grow2(C, Wt, need):
    cap = C.shape[0]
    if need <= cap:
        return C, Wt
    ncap = max(need, 2 * cap)
    C2 = np.zeros((ncap, C.shape[1]), dtype=np.uint64)
    W2 = np.zeros(ncap, dtype=np.int64)
    C2[:cap] = C
    W2[:cap] = Wt
    return C2, W2


@njit(cache=True, nogil=True)
def _push(cpar, citem, cn, p, it):
    if cn == cpar.shape[0]:
        c1 = np.empty(2 * cn, dtype=np.int64)
        c1[:cn] = cpar
        cpar = c1
        c2 = np.empty(2 * cn, dtype=np.int64)
        c2[:cn] = citem
        citem = c2
    cpar[cn] = p
    citem[cn] = it
    return cpar, citem


@njit(cache=True, nogil=True)
def _mine_items(xs, tptr, titems, xptr, xtids, nptr, nbrs, minsup, tab, keep):
    """Mine the GFPs whose last item is x, for every x in xs. Returns (parent, item, support) arrays: a node with
    parent p >= 0 denotes {item} + pattern(p); a node with parent -(x+1) denotes {item, x}. Also returns the number
    of candidates (the items whose support is computed in a local base) and, if keep, the candidates as
    (parent, item) arrays in the same encoding."""
    nL = xptr.shape[0] - 1
    nc = 0
    cn = 0
    cpar = np.empty(1024 if keep else 1, dtype=np.int64)
    citem = np.empty(1024 if keep else 1, dtype=np.int64)
    loc = np.full(nL, -1, dtype=np.int64)
    ocap = 1024
    opar = np.empty(ocap, dtype=np.int64)
    oitem = np.empty(ocap, dtype=np.int64)
    osup = np.empty(ocap, dtype=np.int64)
    on = 0
    C = np.zeros((1024, 1), dtype=np.uint64)
    Wt = np.zeros(1024, dtype=np.int64)
    for xi in range(xs.shape[0]):
        x = xs[xi]
        # preceding neighbours of x in the L order (ranks < x), ascending: b_0 < b_1 < ...
        k = 0
        for p in range(nptr[x], nptr[x + 1]):
            if nbrs[p] < x:
                k += 1
        if k == 0:
            continue
        b = np.empty(k, dtype=np.int64)
        k = 0
        for p in range(nptr[x], nptr[x + 1]):
            if nbrs[p] < x:
                b[k] = nbrs[p]
                k += 1
        b.sort()
        for j in range(k):
            loc[b[j]] = j
        lam = (k + 63) // 64
        # local adjacency A[j]: bits i < j with b_i a neighbour of b_j
        A = np.zeros((k, lam), dtype=np.uint64)
        for j in range(k):
            y = b[j]
            for p in range(nptr[y], nptr[y + 1]):
                i = loc[nbrs[p]]
                if i >= 0 and i < j:
                    A[j, i >> 6] |= np.uint64(1) << np.uint64(i & 63)
        # local base E_x: codes of the transactions that contain x
        n = xptr[x + 1] - xptr[x]
        if C.shape[1] != lam or C.shape[0] < n:
            C = np.zeros((max(n, 1024, C.shape[0]), lam), dtype=np.uint64)
            Wt = np.zeros(C.shape[0], dtype=np.int64)
        costA = 0
        for q in range(xptr[x], xptr[x + 1]):
            t = xtids[q]
            costA += tptr[t + 1] - tptr[t]
        costB = 0  # c_2(x) of the paper: merge if |T(b_j)| <= 16 |T(x)|, binary search otherwise
        for j in range(k):
            sb = xptr[b[j] + 1] - xptr[b[j]]
            if sb > 16 * n:
                lg = 0
                while (np.int64(1) << lg) < sb + 1:
                    lg += 1
                costB += n * lg
            else:
                costB += n + sb
        if costA <= costB:  # transaction-major: look every item of the transaction up in loc
            for r in range(n):
                t = xtids[xptr[x] + r]
                for w in range(lam):
                    C[r, w] = 0
                for p in range(tptr[t], tptr[t + 1]):
                    i = loc[titems[p]]
                    if i >= 0:
                        C[r, i >> 6] |= np.uint64(1) << np.uint64(i & 63)
                Wt[r] = 1
        else:  # item-major: intersect the tid list of x with that of every b_j
            for r in range(n):
                for w in range(lam):
                    C[r, w] = 0
                Wt[r] = 1
            for j in range(k):
                y = b[j]
                sb = xptr[y + 1] - xptr[y]
                bit = np.uint64(1) << np.uint64(j & 63)
                wj = j >> 6
                if sb > 16 * n:
                    lo = xptr[y]
                    for r in range(n):
                        t = xtids[xptr[x] + r]
                        hi = xptr[y + 1]
                        l2 = lo
                        while l2 < hi:
                            mid = (l2 + hi) >> 1
                            if xtids[mid] < t:
                                l2 = mid + 1
                            else:
                                hi = mid
                        if l2 < xptr[y + 1] and xtids[l2] == t:
                            C[r, wj] |= bit
                        lo = l2
                else:
                    p1 = xptr[x]
                    p2 = xptr[y]
                    e1 = xptr[x + 1]
                    e2 = xptr[y + 1]
                    while p1 < e1 and p2 < e2:
                        if xtids[p1] < xtids[p2]:
                            p1 += 1
                        elif xtids[p1] > xtids[p2]:
                            p2 += 1
                        else:
                            C[p1 - xptr[x], wj] |= bit
                            p1 += 1
                            p2 += 1
        for j in range(k):
            loc[b[j]] = -1
        end = _merge(C, Wt, 0, n, lam)
        if end == 0:
            continue
        # depth-first search with an explicit stack of frames over the buffer C
        fs = [0]
        fe = [end]
        fa = [end]  # end of the region allocated for the frame (including gaps)
        fnode = [-(x + 1)]
        sup = np.zeros(64 * lam, dtype=np.int64)
        F = np.zeros(lam, dtype=np.uint64)
        cnt = np.zeros(64 * lam, dtype=np.int64)
        pos = np.zeros(64 * lam, dtype=np.int64)
        start = np.zeros(64 * lam, dtype=np.int64)
        nodeof = np.zeros(64 * lam, dtype=np.int64)
        while len(fs) > 0:
            s = fs.pop()
            e = fe.pop()
            top = fa.pop()
            nd = fnode.pop()
            for j in range(k):
                sup[j] = 0
            for i in range(s, e):
                wv = Wt[i]
                for w in range(lam):
                    v = C[i, w]
                    while v != 0:
                        low = v & (~v + np.uint64(1))
                        sup[(w << 6) + _ctz(low, tab)] += wv
                        v ^= low
            anyf = False
            for w in range(lam):
                F[w] = 0
            for j in range(k):
                if sup[j] > 0 or sup[j] >= minsup:  # an item of the base: its support is tested
                    nc += 1
                    if keep:
                        cpar, citem = _push(cpar, citem, cn, nd, b[j])
                        cn += 1
                if sup[j] >= minsup:
                    F[j >> 6] |= np.uint64(1) << np.uint64(j & 63)
                    anyf = True
                    if on == ocap:
                        ocap *= 2
                        o1 = np.empty(ocap, dtype=np.int64)
                        o1[:on] = opar[:on]
                        opar = o1
                        o2 = np.empty(ocap, dtype=np.int64)
                        o2[:on] = oitem[:on]
                        oitem = o2
                        o3 = np.empty(ocap, dtype=np.int64)
                        o3[:on] = osup[:on]
                        osup = o3
                    opar[on] = nd
                    oitem[on] = b[j]
                    osup[on] = sup[j]
                    nodeof[j] = on
                    on += 1
            if not anyf:
                continue
            # count pass: size of the base of every extension
            for j in range(k):
                cnt[j] = 0
            for i in range(s, e):
                for w in range(lam):
                    v = C[i, w] & F[w]
                    while v != 0:
                        low = v & (~v + np.uint64(1))
                        j = (w << 6) + _ctz(low, tab)
                        v ^= low
                        nz = False
                        for w2 in range(lam):
                            if C[i, w2] & F[w2] & A[j, w2] != 0:
                                nz = True
                                break
                        if nz:
                            cnt[j] += 1
            total = 0
            for j in range(k):
                start[j] = top + total
                pos[j] = top + total
                total += cnt[j]
            if total == 0:
                continue
            C, Wt = _grow2(C, Wt, top + total)
            for i in range(s, e):
                for w in range(lam):
                    v = C[i, w] & F[w]
                    while v != 0:
                        low = v & (~v + np.uint64(1))
                        j = (w << 6) + _ctz(low, tab)
                        v ^= low
                        nz = False
                        for w2 in range(lam):
                            if C[i, w2] & F[w2] & A[j, w2] != 0:
                                nz = True
                                break
                        if nz:
                            r = pos[j]
                            for w2 in range(lam):
                                C[r, w2] = C[i, w2] & F[w2] & A[j, w2]
                            Wt[r] = Wt[i]
                            pos[j] = r + 1
            for j in range(k):
                if cnt[j] > 0:
                    ne = _merge(C, Wt, start[j], pos[j], lam)
                    if ne > start[j]:
                        fs.append(start[j])
                        fe.append(ne)
                        fa.append(start[j] + cnt[j])
                        fnode.append(nodeof[j])
    return opar[:on], oitem[:on], osup[:on], nc, cpar[:cn], citem[:cn]


class PGeoBitGrowth(FSPGrowth):
    r"""Geo-referenced frequent pattern mining with the parallel GeoBit-growth (PGeoBit-growth) algorithm.

    PGeoBit-growth discovers the geo-referenced frequent patterns (GFPs) of FSP-growth [1]_, the sets of pairwise
    neighbouring items whose support reaches minSup, with the GeoBit-growth algorithm compiled to machine code
    with Numba (LLVM) and parallelised over the neighbourhood-local bases of the items. The output equals that of
    :class:`GFPGrowthLocal` and FSP-growth.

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
        Number of threads that mine the local bases. None reads the environment variable ``GEOBIT_THREADS``, and one
        thread is used if it is not set.
    fastIO : bool, default=True
        If True, local text files (csv, tsv, txt) with a one-byte separator are read by the compiled reader
        ``TokenTable`` of PAMI's module ``_gfpFastIO``; any other input (a data frame, a URL or another file
        format), and every input if False, is read by the reader of :class:`FSPGrowth` and the item names are mapped
        to integers. Both readers give the same patterns.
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
    threads : int
        Number of threads that mine the local bases.
    fastIO : bool
        Whether local text files are read by the compiled reader.
    phases : dict
        Wall-clock times of the phases ``read``, ``prepare``, ``mine`` and ``output`` of the last call of
        :meth:`mine`, in seconds, with the numbers of chunks, tasks and threads.
    chunkTimes : list of float
        Time spent on every chunk of items in the last call of :meth:`mine`, in seconds.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("PGeoBitGrowth", ...)``,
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
       - ``fastIO``: True or False.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``fastio`` (use ``fastIO``) and ``oFile`` of save() (use ``outFile``). They are
       still accepted, with a DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    GeoBitGrowth : The same algorithm in Python.
    PGeoBitGrowth1 : The same with one thread.
    GFPBitDFSPlus : Compiled vertical mining over bit vectors.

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
    :math:`x` in :math:`L`. The code of a transaction that contains :math:`x` is the bitset of the indices
    :math:`j` with :math:`b_j` in the transaction, stored in :math:`\lceil k / 64 \rceil` machine words, and the
    local base :math:`E_x` is the set of the non-zero codes of these transactions with their weights, as in
    GeoBit-growth. The local adjacency bitset :math:`A_j` holds the indices :math:`i < j` such that :math:`b_i` is
    a neighbour of :math:`b_j`. A candidate is a pattern whose support the algorithm computes and compares with
    minSup.

    The class requires the package ``numba``, the optional extra ``fast`` of PAMI (``pip install pami[fast]``);
    without it, importing the module raises ImportError. Since ``numba`` is an optional dependency, the example is
    not run by the tests.

    Two items are neighbours only if each lists the other (mutual rule), as the definition requires; for an
    asymmetric neighbourhood file a pair that is listed in one direction only is therefore not a pair of neighbours,
    and the patterns equal those of the other miners of the family.

    How it works
    ------------
    PGeoBit-growth performs the search of GeoBit-growth, but the local base of every item is an independent task,
    built and mined by compiled kernels on several threads. The algorithm has the following steps.

    1. *Input.* If ``fastIO`` is True and both inputs are local text files with a one-byte separator, the compiled
       reader ``TokenTable`` maps the item names to integers; otherwise the reader of :class:`FSPGrowth` reads the
       inputs and the names are mapped to integers.
    2. *Supports and lists.* The supports are counted, the frequent items are ranked in the order of :math:`L`, and
       the transactions, restricted to the frequent items, are stored in compressed sparse row form together with
       their transpose, the tid-list of every frequent item.
    3. *Neighbourhoods.* The last line of an item gives its neighbours, only the pairs of mutual neighbours are kept,
       and :math:`N_<(x)` is derived for every frequent item.
    4. *Tasks.* Every item with a non-empty :math:`N_<(x)` is a task. The tasks are sorted by decreasing estimated
       cost :math:`sup(x)(|N_<(x)| + 1)`, grouped into chunks of about :math:`1/(32P)` of the total cost, where
       :math:`P` is ``threads``, and executed by a pool of :math:`P` threads, each of which takes the next chunk when
       it becomes idle; the compiled kernels release the global interpreter lock.
    5. *Local base.* :math:`E_x` is built either transaction-major, by looking up every item of every transaction
       that contains :math:`x`, or item-major, by intersecting the tid-list of :math:`x` with that of every
       :math:`b_j` (a merge, or a binary search when :math:`|T(b_j)| > 16 |T(x)|`), whichever has the smaller
       estimated cost. The codes are then sorted, identical codes merged with the sum of their weights, and the zero
       code dropped.
    6. *Depth-first search.* An explicit stack of frames over one contiguous buffer replaces the recursion of
       GeoBit-growth. For the base of a suffix :math:`S`, the support of every bit is the total weight of the codes
       that contain it, the frequent bits :math:`F` become nodes (parent, item, support) of an output array, and for
       every :math:`j \in F` the projected base holds the non-zero codes :math:`p \wedge F \wedge A_j` of the codes
       :math:`p` that contain bit :math:`j`; a counting pass sizes the projected bases and a second pass fills them,
       after which they are merged and pushed on the stack.
    7. *Termination.* A task ends when its stack is empty. The nodes are decoded into patterns of item names, which
       :meth:`getPatterns` returns with the frequent items; the times of the phases are stored in ``phases`` and the
       time of every chunk in ``chunkTimes``.

    *Pruning and invariant.* They are those of GeoBit-growth: an infrequent bit is dropped, since every superset of
    an infrequent pattern is infrequent, and a bit outside :math:`A_j` is dropped from the base of :math:`b_j`,
    since a pattern with two items that are not neighbours is not a GFP. Every code of the base of a suffix
    :math:`S` contains only neighbours of every item of :math:`S` that precede them in :math:`L`, so that every GFP
    is output exactly once, from the base of its last item.

    *Running example* (the database of the Examples, minSup = 3). :math:`L` is Point(0 0):6, Point(0 1):5,
    Point(1 0):5, Point(2 0):4, Point(5 5):3, and the tasks are Point(1 0), Point(0 1) and Point(2 0), in this order
    of decreasing estimated cost 15, 10 and 8. With :math:`b_0` = Point(0 0) and :math:`b_1` = Point(0 1), the five
    codes of the transactions of Point(1 0) are merged into :math:`\{\{b_0, b_1\}: 3, \{b_0\}: 1, \{b_1\}: 1\}`, so
    both bits have support 4, and the projected base of :math:`b_1` is :math:`\{\{b_0\}: 3\}`, which gives
    {Point(0 0), Point(0 1), Point(1 0)} with support 3. The base of Point(2 0), :math:`\{\{b_0\}: 2\}` with
    :math:`b_0` = Point(1 0), gives no pattern, and that of Point(0 1), :math:`\{\{b_0\}: 4\}`, gives
    {Point(0 0), Point(0 1)} with support 4.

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
    >>> from PAMI.georeferencedFrequentPattern.basic.PGeoBitGrowth import PGeoBitGrowth  # doctest: +SKIP
    >>> miner = PGeoBitGrowth(db, nb, minSup=3, threads=2)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Frequent Spatial Patterns successfully generated using PGeoBitGrowth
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
    """

    @_renamedParameters('fastio')
    def __init__(self, iFile, nFile, minSup, sep="\t", threads=None, fastIO=True):
        super().__init__(iFile, nFile, minSup, sep)
        self.threads = int(threads or os.environ.get("GEOBIT_THREADS", 1))
        self.fastio = fastIO
        self.phases = {}

    def _canReadFast(self):
        """True if both inputs are local text files with a one-byte separator, which the compiled reader parses."""
        for source in (self._iFile, self._nFile):
            if not isinstance(source, (str, os.PathLike)):
                return False
            source = os.fspath(source)
            if _ab._validators.url(source) or not os.path.isfile(source):
                return False
            if _dbIO.getFileFormat(source) not in _dbIO.textFormats:
                return False
        return len(self._sep.encode("utf-8")) == 1

    def _read_fast(self):
        """Compiled reader (_gfpFastIO.py): integer item ids per transaction and per neighbour line."""
        tt = TokenTable()
        ids, ptr = tt.parse(os.fspath(self._iFile), self._sep)
        nids, nptr_ = tt.parse(os.fspath(self._nFile), self._sep)
        return tt, ids, ptr, nids, nptr_

    def _read_pami(self):
        """PAMI's reader followed by a mapping of the item names to integer ids (for the breakdown experiment)."""
        self._creatingItemSets()
        self._mapNeighbours()
        db = self._Database
        flat = [i for t in db for i in t]
        codes, uniq = _ab._pd.factorize(np.array(flat, dtype=object), sort=False)
        del flat
        ptr = np.zeros(len(db) + 1, dtype=np.int64)
        np.cumsum(np.fromiter((len(t) for t in db), dtype=np.int64, count=len(db)), out=ptr[1:])
        idx = {it: i for i, it in enumerate(uniq)}
        names = list(uniq)
        nl, nptr_ = [], [0]
        for it, ns in self._NeighboursMap.items():
            for y in [it] + [y for y in ns if y != it]:
                if y not in idx:
                    idx[y] = len(names); names.append(y)
                nl.append(idx[y])
            nptr_.append(len(nl))

        class _T:
            n_ids = len(names)
            def name(self, i): return names[i]
        return _T(), codes.astype(np.int64), ptr, np.array(nl, dtype=np.int64), np.array(nptr_, dtype=np.int64)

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
        T = time.time
        t0 = T()
        tt, ids, ptr, nids, nptr_ = self._read_fast() if self.fastio and self._canReadFast() else self._read_pami()
        t1 = T()
        m = len(ptr) - 1
        self._lno = m
        self._minSup = minSup = self._convert(self._minSupInput)
        thr = int(math.ceil(minSup))  # sup >= minSup  <=>  sup >= ceil(minSup) for integer supports
        nid = tt.n_ids
        counts = np.bincount(ids, minlength=nid)
        freq = np.nonzero(counts >= thr)[0]
        names = [tt.name(i) for i in freq]
        order = sorted(range(len(freq)), key=lambda r: (-counts[freq[r]], names[r]))
        fp = [names[r] for r in order]  # L order
        rank_of = np.full(nid, -1, dtype=np.int64)
        rank_of[freq[order]] = np.arange(len(fp))
        tptr, titems = remap(ptr, ids, rank_of)
        xptr, xtids = csr_transpose(tptr, titems, len(fp))
        # neighbour lists in rank space; the last line of an item wins, as in PAMI's dictionary
        nlines = len(nptr_) - 1
        head = nids[nptr_[:-1]]
        lastline = np.full(nid, -1, dtype=np.int64)
        lastline[head] = np.arange(nlines)
        lineof = np.repeat(np.arange(nlines), np.diff(nptr_))
        hr = rank_of[head][lineof]
        nr = rank_of[nids]
        sel = (lastline[head][lineof] == lineof) & (hr >= 0) & (nr >= 0) & (nr != hr)
        sel[nptr_[:-1]] = False  # the item itself
        hr, nr = hr[sel], nr[sel]
        # keep the pairs of mutual neighbours only, as the model requires (and as FSPGrowth's reader does)
        L = np.int64(max(len(fp), 1))
        mutual = np.isin(hr * L + nr, nr * L + hr)
        hr, nr = hr[mutual], nr[mutual]
        o = np.lexsort((nr, hr))
        hr, nbrs = hr[o], nr[o]
        nptr = np.zeros(len(fp) + 1, dtype=np.int64)
        np.cumsum(np.bincount(hr, minlength=len(fp)), out=nptr[1:])
        kprec = np.bincount(hr[nbrs < hr], minlength=len(fp)).astype(np.int64)
        sup1 = np.diff(xptr)
        # tasks: items with a preceding neighbour, chunked in decreasing order of estimated cost sup(x) * (|N<(x)|+1)
        cost = sup1 * (kprec + 1)
        items = np.nonzero(kprec > 0)[0]
        items = items[np.argsort(-cost[items], kind="stable")]
        P = self.threads
        target = max(1, cost[items].sum() // (P * 32))
        chunks, cur, acc = [], [], 0
        for x in items:
            cur.append(x)
            acc += cost[x]
            if acc >= target:
                chunks.append(np.array(cur, dtype=np.int64)); cur, acc = [], 0
        if cur:
            chunks.append(np.array(cur, dtype=np.int64))
        keep = self._candidatePatterns.patterns is not None
        args = (tptr, titems, xptr, xtids, nptr, nbrs, thr, _TAB, keep)
        _mine_items(np.empty(0, dtype=np.int64), *args)  # load the compiled kernel before the timed mining phase
        t2 = T()
        pc = time.perf_counter

        def run(c):  # one chunk; the kernel releases the GIL
            a = pc(); r = _mine_items(c, *args); return r, pc() - a, a
        if P == 1:
            res = [run(c) for c in chunks]
        else:
            with ThreadPoolExecutor(P) as ex:
                res = list(ex.map(run, chunks))
        self.chunkTimes = [r[1] for r in res]
        res = [r[0] for r in res]
        t3 = T()
        out = {(fp[r],): int(sup1[r]) for r in range(len(fp))}
        # candidates: every item of the database (first scan), then every item of a local base (kernel)
        if keep:
            self._recordCandidates((tt.name(i),) for i in np.nonzero(counts)[0].tolist())
        else:
            self._countCandidates(int(np.count_nonzero(counts)))
        for par, it, sp, nc, cpar, citem in res:
            pats = []
            for p, i, s in zip(par.tolist(), it.tolist(), sp.tolist()):
                pat = (fp[i],) + (pats[p] if p >= 0 else (fp[-p - 1],))
                pats.append(pat)
                out[pat] = s
            if keep:
                self._recordCandidates((fp[i],) + (pats[p] if p >= 0 else (fp[-p - 1],))
                                       for p, i in zip(cpar.tolist(), citem.tolist()))
            else:
                self._countCandidates(int(nc))
        self._finalPatterns = {"\t".join(p): s for p, s in out.items()}
        t4 = T()
        self.phases = {"read": t1 - t0, "prepare": t2 - t1, "mine": t3 - t2, "output": t4 - t3,
                       "chunks": len(chunks), "tasks": int(len(items)), "work": float(sum(self.chunkTimes)),
                       "maxChunk": float(max(self.chunkTimes, default=0.0)), "threads": P}
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent Spatial Patterns successfully generated using %s" % type(self).__name__)


class PGeoBitGrowth1(PGeoBitGrowth):
    r"""Geo-referenced frequent pattern mining with PGeoBit-growth on a single thread.

    PGeoBitGrowth1 is :class:`PGeoBitGrowth` with ``threads=1`` and the default reader. It discovers the
    geo-referenced frequent patterns (GFPs) of FSP-growth [1]_ and serves as the sequential baseline of the
    parallel version.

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
    timeout : float or None
        Not an argument of this constructor, which accepts only the arguments above. The limit is the attribute
        ``timeout`` (2700 seconds, or the value of ``PAMI_MINING_TIMEOUT``), which may be assigned after
        construction or passed to :meth:`mine` as ``mine(timeout=...)``.
    memoryLimitMB : float or None
        Not an argument of this constructor. The limit is the attribute ``memoryLimitMB`` (None), which may be
        assigned after construction or passed to :meth:`mine` as ``mine(memoryLimitMB=...)``.
    keepCandidates : bool
        Not an argument of this constructor; the attribute ``keepCandidates`` (False) may be assigned after
        construction.

    Attributes
    ----------
    timeout : float or None
        Time limit of one call of :meth:`mine`, in seconds; None means no limit. It is 2700 seconds, or the value
        of ``PAMI_MINING_TIMEOUT``, unless it is assigned after construction.
    memoryLimitMB : float or None
        Limit of the resident memory of the process during :meth:`mine`, in mebibytes; None means no limit.
    keepCandidates : bool
        Whether :meth:`getCandidatePatterns` keeps the candidates tested by :meth:`mine` (see
        :meth:`getNumberOfCandidates`); False unless it is assigned after construction.
    threads : int
        Number of threads, always 1.
    fastIO : bool
        Whether local text files are read by the compiled reader; always True.
    phases : dict
        Wall-clock times of the phases ``read``, ``prepare``, ``mine`` and ``output`` of the last call of
        :meth:`mine`, in seconds, with the numbers of chunks, tasks and threads.
    chunkTimes : list of float
        Time spent on every chunk of items in the last call of :meth:`mine`, in seconds.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("PGeoBitGrowth1", ...)``,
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
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    PGeoBitGrowth : The same with several threads.
    GeoBitGrowth : The same algorithm in Python.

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
    :math:`x` in :math:`L`. The code of a transaction that contains :math:`x` is the bitset of the indices
    :math:`j` with :math:`b_j` in the transaction, stored in :math:`\lceil k / 64 \rceil` machine words, and the
    local base :math:`E_x` is the set of the non-zero codes of these transactions with their weights, as in
    GeoBit-growth. The local adjacency bitset :math:`A_j` holds the indices :math:`i < j` such that :math:`b_i` is
    a neighbour of :math:`b_j`. A candidate is a pattern whose support the algorithm computes and compares with
    minSup.

    The class requires the package ``numba``, the optional extra ``fast`` of PAMI (``pip install pami[fast]``);
    without it, importing the module raises ImportError. Since ``numba`` is an optional dependency, the example is
    not run by the tests.

    Two items are neighbours only if each lists the other (mutual rule), as the definition requires; for an
    asymmetric neighbourhood file a pair that is listed in one direction only is therefore not a pair of neighbours,
    and the patterns equal those of the other miners of the family.

    How it works
    ------------
    PGeoBitGrowth1 runs :meth:`PGeoBitGrowth.mine` with one thread, so that the chunks of step 4 are mined one
    after the other. The search is that of GeoBit-growth, and the local base of every item is built and mined
    by compiled kernels. The algorithm has the following steps.

    1. *Input.* If ``fastIO`` is True and both inputs are local text files with a one-byte separator, the compiled
       reader ``TokenTable`` maps the item names to integers; otherwise the reader of :class:`FSPGrowth` reads the
       inputs and the names are mapped to integers.
    2. *Supports and lists.* The supports are counted, the frequent items are ranked in the order of :math:`L`, and
       the transactions, restricted to the frequent items, are stored in compressed sparse row form together with
       their transpose, the tid-list of every frequent item.
    3. *Neighbourhoods.* The last line of an item gives its neighbours, only the pairs of mutual neighbours are kept,
       and :math:`N_<(x)` is derived for every frequent item.
    4. *Tasks.* Every item with a non-empty :math:`N_<(x)` is a task. The tasks are sorted by decreasing estimated
       cost :math:`sup(x)(|N_<(x)| + 1)`, grouped into chunks of about :math:`1/(32P)` of the total cost, where
       :math:`P` is ``threads``, and executed by a pool of :math:`P` threads, each of which takes the next chunk when
       it becomes idle; the compiled kernels release the global interpreter lock.
    5. *Local base.* :math:`E_x` is built either transaction-major, by looking up every item of every transaction
       that contains :math:`x`, or item-major, by intersecting the tid-list of :math:`x` with that of every
       :math:`b_j` (a merge, or a binary search when :math:`|T(b_j)| > 16 |T(x)|`), whichever has the smaller
       estimated cost. The codes are then sorted, identical codes merged with the sum of their weights, and the zero
       code dropped.
    6. *Depth-first search.* An explicit stack of frames over one contiguous buffer replaces the recursion of
       GeoBit-growth. For the base of a suffix :math:`S`, the support of every bit is the total weight of the codes
       that contain it, the frequent bits :math:`F` become nodes (parent, item, support) of an output array, and for
       every :math:`j \in F` the projected base holds the non-zero codes :math:`p \wedge F \wedge A_j` of the codes
       :math:`p` that contain bit :math:`j`; a counting pass sizes the projected bases and a second pass fills them,
       after which they are merged and pushed on the stack.
    7. *Termination.* A task ends when its stack is empty. The nodes are decoded into patterns of item names, which
       :meth:`getPatterns` returns with the frequent items; the times of the phases are stored in ``phases`` and the
       time of every chunk in ``chunkTimes``.

    *Pruning and invariant.* They are those of GeoBit-growth: an infrequent bit is dropped, since every superset of
    an infrequent pattern is infrequent, and a bit outside :math:`A_j` is dropped from the base of :math:`b_j`,
    since a pattern with two items that are not neighbours is not a GFP. Every code of the base of a suffix
    :math:`S` contains only neighbours of every item of :math:`S` that precede them in :math:`L`, so that every GFP
    is output exactly once, from the base of its last item.

    *Running example* (the database of the Examples, minSup = 3). :math:`L` is Point(0 0):6, Point(0 1):5,
    Point(1 0):5, Point(2 0):4, Point(5 5):3, and the tasks are Point(1 0), Point(0 1) and Point(2 0), in this order
    of decreasing estimated cost 15, 10 and 8. With :math:`b_0` = Point(0 0) and :math:`b_1` = Point(0 1), the five
    codes of the transactions of Point(1 0) are merged into :math:`\{\{b_0, b_1\}: 3, \{b_0\}: 1, \{b_1\}: 1\}`, so
    both bits have support 4, and the projected base of :math:`b_1` is :math:`\{\{b_0\}: 3\}`, which gives
    {Point(0 0), Point(0 1), Point(1 0)} with support 3. The base of Point(2 0), :math:`\{\{b_0\}: 2\}` with
    :math:`b_0` = Point(1 0), gives no pattern, and that of Point(0 1), :math:`\{\{b_0\}: 4\}`, gives
    {Point(0 0), Point(0 1)} with support 4.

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
    >>> from PAMI.georeferencedFrequentPattern.basic.PGeoBitGrowth import PGeoBitGrowth1  # doctest: +SKIP
    >>> miner = PGeoBitGrowth1(db, nb, minSup=3)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Frequent Spatial Patterns successfully generated using PGeoBitGrowth1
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
    """
    def __init__(self, iFile, nFile, minSup, sep="\t"):
        super().__init__(iFile, nFile, minSup, sep, threads=1)
