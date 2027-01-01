"""ADFPGrowth: frequent pattern mining in transactional databases on Apache Spark.

The algorithm is implemented by the class :class:`ADFPGrowth`.
"""

__copyright__ = """
Copyright (C)  2026 Rage Uday Kiran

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
"""

from abc import ABC as _ABC, abstractmethod as _abstractmethod
import time as _time
import math as _math
import heapq as _heapq
import pandas as _pd
from collections import defaultdict as _defaultdict
from operator import add as _add
from array import array as _array
from itertools import combinations as _combinations, chain as _chain, groupby as _groupby
from operator import itemgetter as _itemgetter
import numpy as _np
import os as _os
import psutil as _psutil
import sys as _sys
import validators as _validators
from urllib.request import urlopen as _urlopen
import pickle as _pickle
import socket as _socket
import socketserver as _socketserver
import threading as _threading
from bisect import bisect_left as _bisect_left
from pyspark import SparkContext, SparkConf, StorageLevel as _StorageLevel
from pyspark.accumulators import AccumulatorParam as _AccumulatorParam
from PAMI._parameterNames import deprecatedAttributes as _deprecatedAttributes, renamedParameters as _renamedParameters
from PAMI._thresholds import exactProportion as _exactProportion


_DEFAULT_TIMEOUT = 45 * 60.0                             # seconds


class _Unset:
    """Default of the timeout and memoryLimitMB arguments: use the setting of the instance (or of the environment)."""

    def __repr__(self):
        return 'instance_setting'


_UNSET = _Unset()


def _configuredTimeout():
    """The default time limit: the environment variable PAMI_MINING_TIMEOUT (seconds, or 'none'), else 45 minutes."""
    setting = _os.environ.get('PAMI_MINING_TIMEOUT')
    if setting is None:
        return _DEFAULT_TIMEOUT
    return None if setting.strip().lower() == 'none' else _timeoutSeconds(float(setting))


def _memoryLimit(memoryLimitMB):
    """memoryLimitMB parameter -> mebibytes, or None for no limit"""
    if memoryLimitMB is None:
        return None
    if isinstance(memoryLimitMB, bool) or float(memoryLimitMB) <= 0:
        raise ValueError("memoryLimitMB must be a positive number of mebibytes, or None for no limit")
    return float(memoryLimitMB)


def _timeoutSeconds(timeout):
    """timeout parameter -> seconds, or None for no limit (False, None or 0); True means the default of 45 minutes"""
    if timeout is _UNSET:
        return _configuredTimeout()
    if timeout is None or timeout is False or timeout == 0:
        return None
    if timeout is True:
        return _DEFAULT_TIMEOUT
    seconds = float(timeout)
    if seconds < 0:
        raise ValueError("timeout must be a positive number of seconds, or False for no limit")
    return seconds


def _runWithTimeout(sc, group, seconds, name, body, memoryMB=None):
    """
    Runs body() and raises TimeoutError when it has not finished after the given number of seconds, or MemoryError
    when the resident memory of the driver process exceeds memoryMB mebibytes. A watcher thread cancels the Spark
    jobs of the job group (and keeps cancelling the jobs that the run starts afterwards), which stops the tasks on
    the executors; the error that the cancelled job raises in the driver is replaced by the TimeoutError or the
    MemoryError. Driver-side work between two jobs is not interrupted, so the run ends at its next Spark job.
    """
    if not seconds and not memoryMB:
        return body()
    import threading as _threading
    expired, overMemory, done = _threading.Event(), _threading.Event(), _threading.Event()
    start = _time.monotonic()
    process = _psutil.Process(_os.getpid()) if memoryMB else None
    interval = 0.05 if memoryMB else seconds

    def watch():
        while not done.is_set():
            if seconds and _time.monotonic() - start >= seconds:
                expired.set()
                break
            if process is not None and process.memory_info().rss > memoryMB * 1024 ** 2:
                overMemory.set()
                break
            wait = interval if not seconds else min(interval, max(0.0, seconds - (_time.monotonic() - start)))
            if done.wait(wait):
                return
        while not done.is_set():
            try:
                sc.cancelJobGroup(group)
            except Exception:
                pass
            done.wait(1.0)

    watcher = _threading.Thread(target=watch, name='%s-limits' % name, daemon=True)
    watcher.start()

    def limitError():
        if overMemory.is_set():
            return MemoryError("%s exceeded its %g MiB RSS limit (memoryLimitMB=%g)" % (name, memoryMB, memoryMB))
        return TimeoutError("%s has not finished within the time limit of %g s (timeout=%g; pass timeout=False for "
                            "no limit)" % (name, seconds, seconds))
    try:
        result = body()
    except BaseException as exc:
        if (expired.is_set() or overMemory.is_set()) and not isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise limitError() from exc
        raise
    finally:
        done.set()
    if expired.is_set() or overMemory.is_set():
        raise limitError()
    return result


class _frequentPatterns(_ABC):
    """
    :Description:   This abstract base class defines the variables and methods that every frequent pattern mining
                    algorithm on Spark must employ in PAMI (same interface as PAMI.frequentPattern.pyspark.abstract)
    """

    def __init__(self, iFile, minSup, numWorkers=1, sep='\t'):
        self._iFile = iFile
        self._minSup = minSup
        self._numWorkers = numWorkers
        self._numPartitions = numWorkers
        self._sep = sep
        self._finalPatterns = {}
        self._oFile = str()
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._startTime = float()
        self._endTime = float()

    @_abstractmethod
    def startMine(self):
        """Code for the mining process will start from this function"""
        pass

    @_abstractmethod
    def getPatterns(self):
        """Complete set of frequent patterns generated will be retrieved from this function"""
        pass

    @_abstractmethod
    def save(self, oFile, fileFormat='csv'):
        """Complete set of frequent patterns will be saved in to an output file from this function"""
        pass

    @_abstractmethod
    def getPatternsAsDataFrame(self):
        """Complete set of frequent patterns will be loaded in to data frame from this function"""
        pass

    @_abstractmethod
    def getMemoryUSS(self):
        """Total amount of USS memory consumed by the program will be retrieved from this function"""
        pass

    @_abstractmethod
    def getMemoryRSS(self):
        """Total amount of RSS memory consumed by the program will be retrieved from this function"""
        pass

    @_abstractmethod
    def getRuntime(self):
        """Total amount of runtime taken by the program will be retrieved from this function"""
        pass

    @_abstractmethod
    def printResults(self):
        """To print all the results of execution"""
        pass


# ======================================================================================================================
# Executor-side helpers. They are module-level functions (not methods) so that Spark does not try to serialise the
# algorithm object (which holds the non-picklable SparkContext).
# A transaction is a list of distinct items. A work-unit record is (path, count): a prefix of a transaction in rank
# order and the number of transactions with that prefix (1 without map-side aggregation).
# ======================================================================================================================

def _parseLine(line, sep):
    """Converts one line "item1<sep>item2..." into a list of distinct items, which is empty for an empty line."""
    items = [t.strip() for t in line.strip().split(sep)]
    items = list(dict.fromkeys(t for t in items if t))
    return items


# ---------------------------------------------------------------------------------------------------------------------
# Stage 1: item scan. Support is additive, so every partition counts its items and only (item, count) pairs are
# shuffled (one per item and partition); no transaction is shuffled.
# ---------------------------------------------------------------------------------------------------------------------

def _localItemCounts(iterator):
    count = _defaultdict(int)
    for items in iterator:
        for i in items:
            count[i] += 1
    return iter(count.items())


# ---------------------------------------------------------------------------------------------------------------------
# Stage 2: cost model
# ---------------------------------------------------------------------------------------------------------------------

def _rankTransaction(items, rank):
    return sorted(rank[i] for i in items if i in rank)


def _ranked(items, rankB):
    """Ranked transaction; with rankB None the input already is a ranked transaction (columnar path)."""
    return items if rankB is None else _rankTransaction(items, rankB.value)


def _partitionItemCosts(iterator, rankB, nbrB=None):
    """
    Per-item structural workload features, both additive across input partitions.
    With the neighbour masks of the pair scan (nbrB), four features are returned per item: the two above on the
    pair-pruned prefix of the item (the earlier items of the transaction that may be frequent together with it; an
    item without such an item contributes nothing), followed by the two above on the full prefix. Their totals tell
    the driver how much of the conditional pattern bases the pruning removes.

    cpb: size of the conditional pattern base of the item, i.e. the sum over the transactions containing the item of
         the length of the prefix that ends at the item.
    pairPotential: sum of choose(prefix_length, 2), a proxy of the branching (output) opportunity in the conditional
                   search space of the item. It is not an output count.
    """
    stats = {}
    if nbrB is None:
        for items in iterator:
            for j, r in enumerate(_ranked(items, rankB)):
                s = stats.get(r)
                if s is None:
                    stats[r] = [j + 1, (j * (j + 1)) // 2]
                else:
                    s[0] += j + 1
                    s[1] += (j * (j + 1)) // 2
        return iter((r, tuple(v)) for r, v in stats.items())
    nbr = nbrB.value
    for items in iterator:
        ranked = _ranked(items, rankB)
        tmask = 0
        for r in ranked:
            tmask |= 1 << r
        for k, r in enumerate(ranked):
            j = (nbr[r] & tmask).bit_count()
            s = stats.get(r)
            if s is None:
                s = stats[r] = [0, 0, 0, 0]
            if j:
                s[0] += j + 1
                s[1] += (j * (j + 1)) // 2
            s[2] += k + 1
            s[3] += (k * (k + 1)) // 2
    return iter((r, tuple(v)) for r, v in stats.items())


def _sumCostStats(a, b):
    """Element-wise sum of (conditional-pattern-base volume, pair potential[, the same on the full prefixes])."""
    return tuple(x + y for x, y in zip(a, b))


def _outputAwareCosts(costStats, numItems, weight=0.5):
    """
    Output-aware cost of every item rank: the conditional-pattern-base volume, inflated by the pair potential per
    unit of volume, normalised by its median over the items so that the weight has the same meaning on every
    database. The estimate changes the plan only; it never prunes a pattern.
    """
    cpb = [float(costStats.get(r, (0, 0))[0]) + 1.0 for r in range(numItems)]
    ratios = sorted(float(costStats[r][1]) / max(1.0, cpb[r] - 1.0)
                    for r in range(numItems) if r in costStats and costStats[r][0] > 0)
    median = max(ratios[len(ratios) // 2] if ratios else 1.0, 1e-12)
    w = max(0.0, float(weight))
    out = []
    for r in range(numItems):
        pair = float(costStats.get(r, (0, 0))[1])
        out.append(cpb[r] * (1.0 + w * (pair / max(1.0, cpb[r] - 1.0)) / median))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Stage 3: generation of work-unit records
#   key (0, g)    -> ordinary group g: mines the patterns whose least frequent item is assigned to g
#   key (1, x, s) -> sub-unit s of a heavy item x: mines the patterns {x} U Y whose least frequent item other than x
#                    belongs to sub-group s of x's conditional database (recursive group-dependent partitioning)
# ---------------------------------------------------------------------------------------------------------------------

def _genPrunedRecords(ranked, plan, nbr):
    """
    Pair-pruned records of one transaction (ranked: its frequent items in rank order). Bit y of nbr[x] (y < x) is set
    iff the pair {y, x} may be frequent.

    Group g: an item x of g is live in the transaction if some earlier item of the transaction is a neighbour of x.
    The record of g holds the live items of g and, for every live item x of g, the earlier neighbours of x; there is
    no record without a live item. Every frequent pattern Z with at least two items whose last item x belongs to g is
    contained in the record of every transaction that contains Z, because all other items of Z are neighbours of x.
    Sub-unit s of a heavy item x: the same within the conditional database of x, which keeps only the neighbours of x;
    a kept item y with y mod S_x = s is always live there, since it is a neighbour of x.
    Supports of 1-patterns are not preserved by the pruning (they are reported from the item scan).
    """
    m = len(ranked)
    if m < 2:
        return []
    groupOf, heavy, active = plan['groupOf'], plan['heavy'], plan.get('active', {})
    tmask = 0
    for r in ranked:
        tmask |= 1 << r
    out = []
    keepG = {}
    for j in range(1, m):
        r = ranked[j]
        nb = nbr[r] & tmask
        if not nb:
            continue
        S = heavy.get(r)
        if S is None:
            g = groupOf[r]
            if g is not None:
                keepG[g] = keepG.get(g, 0) | nb | (1 << r)
        else:
            act = active.get(r)
            keep = {}
            head = ranked[:j]
            for y in head:
                if (nb >> y) & 1:
                    s = y % S
                    if act is None or s in act:
                        keep[s] = keep.get(s, 0) | (nbr[y] & nb) | (1 << y)
            for s, mask in keep.items():
                out.append(((1, r, s), ([y for y in head if (mask >> y) & 1], 1)))
    for g, mask in keepG.items():
        out.append(((0, g), ([y for y in ranked if (mask >> y) & 1], 1)))
    return out


def _genWorkUnitRecords(items, rankB, planB, nbrB=None):
    """
    Records of one transaction. plan['groupOf'][r] is the group of a non-heavy item (None: the item has no unit in
    this round), plan['heavy'][x] the modulus S_x of a split item and plan['active'][x] (optional) the residues of x
    that have a unit in this round. With the neighbour masks of the pair scan (nbrB) the records are pair-pruned.
    """
    ranked = _ranked(items, rankB)
    if nbrB is not None:
        return _genPrunedRecords(ranked, planB.value, nbrB.value)
    plan = planB.value
    groupOf, heavy, active = plan['groupOf'], plan['heavy'], plan.get('active', {})
    out = []
    seenGroups = set()
    for j in range(len(ranked) - 1, -1, -1):
        r = ranked[j]
        S = heavy.get(r)
        if S is None:
            g = groupOf[r]
            if g is not None and g not in seenGroups:
                seenGroups.add(g)
                out.append(((0, g), (ranked[:j + 1], 1)))
        else:
            act = active.get(r)
            seenSub = set()
            for k in range(j - 1, -1, -1):
                s = ranked[k] % S
                if s not in seenSub and (act is None or s in act):
                    seenSub.add(s)
                    out.append(((1, r, s), (ranked[:k + 1], 1)))
    return out


def _unitVolumes(iterator, rankB, planB, nbrB=None):
    """Memory-aware planning: input volume (prefix items + one count) of every work unit in one partition."""
    vol = _defaultdict(int)
    for items in iterator:
        for key, (path, _) in _genWorkUnitRecords(items, rankB, planB, nbrB):
            vol[key] += len(path) + 1
    return iter(vol.items())


def _aggregatedWorkUnitRecords(iterator, rankB, planB, maxEntries=200000, nbrB=None):
    """
    Map-side prefix aggregation: the records of one partition that go to the same work unit with the same prefix are
    merged into one record (prefix, count) before the shuffle. Inserting a path with count c builds the same FP-tree
    as inserting it c times. The buffer is flushed when it holds maxEntries distinct (unit, prefix) pairs, which
    bounds the memory of a map task.
    """
    buf = {}
    for items in iterator:
        for key, (path, c) in _genWorkUnitRecords(items, rankB, planB, nbrB):
            k = (key, tuple(path))
            buf[k] = buf.get(k, 0) + c
        if len(buf) >= maxEntries:
            for (key, path), c in buf.items():
                yield key, (list(path), c)
            buf = {}
    for (key, path), c in buf.items():
        yield key, (list(path), c)


# ---------------------------------------------------------------------------------------------------------------------
# Pair counting (shared by the distributed pair scan and by the FP-arrays of the mining kernel)
# ---------------------------------------------------------------------------------------------------------------------

_TRIU = {}


def _frequentItemsAndCount(iterator, minSup):
    """
    The frequent (item, support) pairs of one partition of the reduced item counts, followed by the record
    (None, number of items of the partition): every item of the database is a candidate of length one.
    """
    n = 0
    for kv in iterator:
        n += 1
        if kv[1] >= minSup:
            yield kv
    yield None, n


def _triu(L):
    """Positions (a, b), a < b, of the pairs of a path of length L (cached for short paths)."""
    t = _TRIU.get(L)
    if t is None:
        t = _np.triu_indices(L, 1)
        if L <= 64:
            _TRIU[L] = t
    return t


def _pairCounts(paths, weights, n, size, modulus=None, remap=None, chunk=1 << 21):
    """
    Counts, for a list of paths (lists of integers in increasing order), the weighted number of paths that contain
    every pair of integers: the pair (a, b), a < b, is counted in cell a * n + b (modulo `modulus` when given, which
    makes the cells hash buckets). The paths are grouped by length, so that all pairs of all paths of one length are
    formed by two array gathers; no Python-level loop runs over the pairs.
    :param weights: list of counts of the paths, or None (every path counts once)
    :param remap: sorted array of the integers that occur; when given, an integer is replaced by its position in it
    :return: int64 array of `size` cells
    """
    m = len(paths)
    if not m:
        return _np.zeros(size, dtype=_np.int64)
    lens = _np.fromiter(map(len, paths), dtype=_np.int64, count=m)
    flat = _np.fromiter(_chain.from_iterable(paths), dtype=_np.int64, count=int(lens.sum()))
    return _pairCountsFlat(flat, lens, weights, n, size, modulus, remap, chunk)


def _pairCountsFlat(flat, lens, weights, n, size, modulus=None, remap=None, chunk=1 << 21):
    """
    _pairCounts on paths given as one flat integer array and the array of their lengths, which is the layout of an
    Arrow list column (values and offsets): the columnar pair scan passes the buffers of an Arrow batch without
    building a Python list per transaction.
    """
    total = _np.zeros(size, dtype=_np.int64)
    m = len(lens)
    if not m:
        return total
    flat = _np.asarray(flat, dtype=_np.int64)
    lens = _np.asarray(lens, dtype=_np.int64)
    if remap is not None:
        flat = _np.searchsorted(remap, flat)
    starts = _np.cumsum(lens) - lens
    w = None
    if weights is not None:
        w = _np.asarray(weights, dtype=_np.int64)
        if (w == 1).all():
            w = None
    order = _np.argsort(lens, kind='stable')
    uniq, first = _np.unique(lens[order], return_index=True)
    bounds = first.tolist() + [m]
    pend, pendW, held = [], [], 0
    for u, L in enumerate(uniq.tolist()):
        if L < 2:
            continue
        rows = order[bounds[u]:bounds[u + 1]]
        ia, ib = _triu(L)
        step = max(1, chunk // len(ia))
        offs = _np.arange(L)
        for a in range(0, len(rows), step):
            rr = rows[a:a + step]
            M = flat[starts[rr][:, None] + offs]
            codes = (M[:, ia] * n + M[:, ib]).ravel()
            if modulus:
                codes %= modulus
            pend.append(codes)
            if w is not None:
                pendW.append(_np.repeat(w[rr], len(ia)))
            held += len(codes)
            if held >= chunk:
                codes = _np.concatenate(pend) if len(pend) > 1 else pend[0]
                if w is None:
                    total += _np.bincount(codes, minlength=size)
                else:
                    total += _np.bincount(codes, weights=_np.concatenate(pendW), minlength=size).astype(_np.int64)
                pend, pendW, held = [], [], 0
    if held:
        codes = _np.concatenate(pend) if len(pend) > 1 else pend[0]
        if w is None:
            total += _np.bincount(codes, minlength=size)
        else:
            total += _np.bincount(codes, weights=_np.concatenate(pendW), minlength=size).astype(_np.int64)
    return total


def _partitionPairCounts(iterator, rankB, size, modulus, batch=20000):
    """
    Pair scan of one partition: the number of transactions that contain every pair of frequent items (exact cells
    a * n + b when modulus is None, hash buckets otherwise). The counts are additive across partitions. They are
    returned as int32, saturated at 2^31 - 1, which is at least any minimum support count.
    """
    n = len(rankB.value)
    total = _np.zeros(size, dtype=_np.int64)
    buf = []
    for items in iterator:
        r = _rankTransaction(items, rankB.value)
        if len(r) >= 2:
            buf.append(r)
            if len(buf) >= batch:
                total += _pairCounts(buf, None, n, size, modulus)
                buf = []
    if buf:
        total += _pairCounts(buf, None, n, size, modulus)
    yield _np.minimum(total, 2 ** 31 - 1).astype(_np.int32)


def _sumPairCounts(a, b):
    return a.astype(_np.int64) + b


def _neighbourMasks(frequent, n, modulus):
    """
    :param frequent: boolean array over the cells (or buckets) of the pair scan: True where the count reaches minSup
    :return: list nbr, where bit y of nbr[x] (y < x) is set iff the pair {y, x} may be frequent. With exact cells the
             bit is set iff the pair is frequent; with hash buckets it is set for every frequent pair and for the
             infrequent pairs that share a bucket with enough other pairs.
    """
    masks = [0] * n
    for x in range(1, n):
        codes = _np.arange(x, dtype=_np.int64) * n + x
        if modulus:
            codes %= modulus
        row = frequent[codes]
        if row.any():
            masks[x] = int.from_bytes(_np.packbits(row, bitorder='little').tobytes(), 'little')
    return masks


# ---------------------------------------------------------------------------------------------------------------------
# FP-tree and pattern growth
# ---------------------------------------------------------------------------------------------------------------------

class _FPTree:
    """
    FP-tree stored in three parallel arrays (item, parent, count); node 0 is the root. The tree is built from the
    records of a work unit (or of a conditional pattern base) sorted lexicographically: consecutive sorted paths share
    their longest common prefix, so every new path only appends the nodes after that prefix and no child table is
    needed. A node costs 16 bytes plus 4 bytes in the header table (item -> array of its nodes), instead of one Python
    object with a dictionary per node. Counts are kept only at the last node of a path and pushed up while mining.
    An optional guard [aliveNodes, limit], shared by the tree of a work unit and the conditional trees built from it,
    raises MemoryError when the unit holds more than `limit` nodes, so that a unit that does not fit is stopped before
    the Python worker runs out of memory.
    order / pairs hold the FP-array of a conditional tree when one was computed (see _conditionalArray).
    """
    __slots__ = ('item', 'parent', 'count', 'header', 'size', 'order', 'pairs')

    def __init__(self, records, guard=None):
        """:param records: list of (path, count), path a list of item ranks in increasing order; sorted in place"""
        records.sort()
        item = _array('i', (-1,))
        parent = _array('i', (0,))
        count = _array('q', (0,))
        header = {}
        stack = [0]                               # stack[d]: node of the previous path at depth d
        prev = ()
        self.item, self.parent, self.count, self.header, self.size = item, parent, count, header, 0
        self.order = self.pairs = None
        for path, c in records:
            n = len(path)
            m = min(n, len(prev))
            d = 0
            while d < m and path[d] == prev[d]:
                d += 1
            del stack[d + 1:]
            cur = stack[d]
            for k in range(d, n):
                it = path[k]
                node = len(item)
                item.append(it)
                parent.append(cur)
                count.append(0)
                h = header.get(it)
                if h is None:
                    header[it] = _array('i', (node,))
                else:
                    h.append(node)
                stack.append(node)
                cur = node
            count[cur] += c
            prev = path
            if guard is not None and n > d:
                guard[0] += n - d
                self.size += n - d
                if guard[0] > guard[1]:
                    raise MemoryError("work unit exceeds its node budget")
        self.size = len(item) - 1


def _conditionalArray(recs, sups, arr, minSup, pattern, out, tally=None):
    """
    FP-array of a conditional pattern base, computed before its FP-tree is built. recs are the records (path, count)
    of the base of `pattern`, restricted to the frequent extensions of `pattern`, whose supports are sups. The array
    holds, for every pair of these items (z, y), z before y, the support of pattern + {z, y}. It is used in two ways:

    1. An item none of whose pairs is frequent extends `pattern` to a frequent pattern that has no frequent superset
       in this base. It is reported at once and removed from the records, so the tree is built only from the items
       that occur in a frequent pattern with two more items than `pattern`; if there is none, no tree is built.
    2. While the tree is mined, the frequent extensions of pattern + {y} and their supports are read from the column
       of y: the tree is not walked for an item with fewer than two frequent extensions, and it is walked without
       counting and without the infrequent items otherwise.

    arr = [factor, minWork, maxItems, probe, keepLimit, itemsIn, itemsKept] is the state of the arrays of one work
    unit. An array is computed iff the base has at most maxItems items and minWork <= W <= factor * V, where W is the
    number of item pairs of the records (the increments of the array) and V their number of items (the insertions
    that build the tree); the pairs are counted by array operations, so one increment is far cheaper than one
    insertion or one parent step. Whether an array pays off depends on how many items it removes, which is not known
    in advance. The unit therefore records the items that enter its arrays (itemsIn) and those that remain
    (itemsKept), and stops computing arrays (factor is set to 0) once at least `probe` items have entered and more
    than keepLimit * itemsIn remain: on such a unit (e.g. dense data, where every pair is part of a longer pattern)
    the arrays remove too little to repay their cost.

    The supports of all pairs of the k items are computed and compared with minSup, so that an array counts
    k * (k - 1) / 2 candidates in `tally` (see _tested).

    :return: None (no array), or (records, order, pairs): the pruned records, the sorted remaining items and their
        array (pairs[a, b] for positions a < b in order); records is empty when no tree is needed.
    """
    factor, minWork, maxItems = arr[0], arr[1], arr[2]
    k = len(sups)
    if k > maxItems or not factor:
        return None
    work = volume = 0
    for p, _ in recs:
        L = len(p)
        work += L * (L - 1)
        volume += L
    work //= 2
    if work < minWork or work > factor * volume:
        return None
    order = sorted(sups)
    pairs = _pairCounts([r[0] for r in recs], [r[1] for r in recs], k, k * k,
                        remap=_np.array(order, dtype=_np.int64)).reshape(k, k)
    frequent = pairs >= minSup
    if tally is not None:
        tally[0] += k * (k - 1) // 2
        if tally[1] is not None:                      # pattern + {z, y}, z before y: y is the less frequent item
            tally[1].extend([pattern + (order[b], order[a]) for a in range(k) for b in range(a + 1, k)])
    has = frequent.any(axis=0) | frequent.any(axis=1)
    arr[5] += k
    arr[6] += int(has.sum())
    if arr[5] >= arr[3] and arr[6] > arr[4] * arr[5]:
        arr[0] = 0                                    # the arrays of this unit remove too little: no further array
    if has.all():
        return recs, order, pairs
    for g in _np.flatnonzero(~has).tolist():
        i = order[g]
        out.append((pattern + (i,), sups[i]))
    keepIdx = _np.flatnonzero(has)
    if not len(keepIdx):
        return [], [], None
    keep = {order[g] for g in keepIdx.tolist()}
    pruned = []
    for p, c in recs:
        f = [i for i in p if i in keep]
        if f:
            pruned.append((f, c))
    return pruned, [order[g] for g in keepIdx.tolist()], pairs[_np.ix_(keepIdx, keepIdx)]


def _tested(tally, pattern, items):
    """
    Counts the candidates pattern + (y,), y in items, whose supports were computed and compared with minSup.
    tally = [count, list of the candidates or None (not kept), pairsTested]; pairsTested is True when the pair scan
    computed the support of every pair of frequent items exactly, so that a pair is not counted again.
    """
    tally[0] += len(items)
    if tally[1] is not None:
        tally[1].extend([pattern + (y,) for y in items])


class _BudgetExceeded(Exception):
    """Raised inside pilot mining when a work unit exceeds its time budget."""
    pass


def _mineItem(tree, nodes, item, prefix, minSup, out, deadline=None, guard=None, arr=None, cand=None, known=None,
              report=True, split=None, tally=None):
    """
    Reports pattern prefix + (item,) if it is frequent and mines its conditional tree. report = False: the pattern
    itself is not reported (1-patterns of a pair-pruned unit, whose support in the pruned tree is a lower bound).
    cand: optional set of the items that may extend the pattern (a superset of its frequent extensions).
    known: optional dict of the frequent extensions of the pattern with their supports.
    tally: optional candidate counter (see _tested). The support of the pattern itself is not counted here: it was
    counted where it was first computed (item scan, pair scan, conditional pattern base or FP-array).
    """
    count = tree.count
    sup = 0
    for n in nodes:
        sup += count[n]
    if sup >= minSup:
        pattern = prefix + (item,)
        if report:
            out.append((pattern, sup))
        _mineConditional(tree, nodes, pattern, minSup, out, deadline, guard, arr, cand, known, split, tally)


def _removeItem(tree, item, nodes):
    """Pushes the counts of an item's nodes to their parents and drops the item (bottom-up mining)."""
    count, parent = tree.count, tree.parent
    for n in nodes:
        c = count[n]
        if c:
            count[parent[n]] += c                 # the root (node 0) only collects counts that are never read
    del tree.header[item]


def _mineTree(tree, prefix, minSup, out, deadline=None, guard=None, arr=None, split=None, tally=None):
    """
    Pattern-growth mining of a conditional FP-tree, all of whose items are frequent with `prefix`. Items are processed
    bottom-up (least frequent first). After an item is processed, the counts of its nodes are pushed to their parents
    and the item is dropped from the header table. With an FP-array, the frequent extensions of prefix + (item,) and
    their supports are read from the array.
    """
    header = tree.header
    pairs = tree.pairs
    if pairs is None:
        for item in sorted(header, reverse=True):
            nodes = header[item]
            if deadline is not None and _time.time() > deadline:
                raise _BudgetExceeded()
            _mineItem(tree, nodes, item, prefix, minSup, out, deadline, guard, arr, split=split, tally=tally)
            _removeItem(tree, item, nodes)
        return
    order, count = tree.order, tree.count
    for j in range(len(order) - 1, -1, -1):
        item = order[j]
        nodes = header[item]
        if deadline is not None and _time.time() > deadline:
            raise _BudgetExceeded()
        sup = 0
        for n in nodes:
            sup += count[n]
        pattern = prefix + (item,)
        out.append((pattern, sup))
        if j:
            col = pairs[:j, j]
            good = _np.flatnonzero(col >= minSup)
            if len(good):                          # fewer than two extensions: the tree is not walked
                known = {order[g]: int(col[g]) for g in good.tolist()}
                _mineConditional(tree, nodes, pattern, minSup, out, deadline, guard, arr, None, known, split, tally)
        _removeItem(tree, item, nodes)


def _mineConditional(tree, nodes, pattern, minSup, out, deadline=None, guard=None, arr=None, cand=None, known=None,
                     split=None, tally=None):
    """
    Builds the conditional FP-tree of `pattern` from the prefix paths of its nodes and mines it recursively. A
    conditional tree that is a single path is not mined recursively: every subset of the path, joined with `pattern`,
    is frequent, and its support is that of its deepest item.

    known
        The frequent extensions of `pattern` with their supports (from an FP-array); the prefix paths are then
        collected without counting and without the infrequent items.
    cand
        A superset of the frequent extensions (from the pair scan); only these items are counted and collected.
    split
        Work splitting at run time (_SplitSignal) or None. Once the driver has asked for a split, a base with more
        than four extensions is handed over instead of being mined here (at most 2^4 patterns are mined at once).
    tally
        Candidate counter (see _tested) or None. Without known, the local support of every counted item y is
        computed and compared with minSup, and pattern + (y,) is a candidate, unless it is a pair whose support the
        exact pair scan has computed already.
    """
    item, parent, count = tree.item, tree.parent, tree.count
    recs = []
    if known is not None:
        if len(known) < 2:                            # no tree needed
            for i, c in known.items():
                out.append((pattern + (i,), c))
            return
        sups = known
        for n in nodes:
            c = count[n]
            if not c:
                continue
            p = parent[n]
            path = []
            while p:
                i = item[p]
                if i in known:
                    path.append(i)
                p = parent[p]
            if path:
                path.reverse()
                recs.append((path, c))
    else:
        base = []
        itemCount = {}
        if cand is None:
            for n in nodes:
                c = count[n]
                if not c:
                    continue
                p = parent[n]
                if not p:
                    continue
                path = []
                while p:
                    i = item[p]
                    path.append(i)
                    itemCount[i] = itemCount.get(i, 0) + c
                    p = parent[p]
                base.append((path, c))
        elif cand:
            for n in nodes:
                c = count[n]
                if not c:
                    continue
                p = parent[n]
                path = []
                while p:
                    i = item[p]
                    if i in cand:
                        path.append(i)
                        itemCount[i] = itemCount.get(i, 0) + c
                    p = parent[p]
                if path:
                    base.append((path, c))
        if tally is not None and not (tally[2] and len(pattern) == 1):
            _tested(tally, pattern, itemCount)
        good = {i for i, c in itemCount.items() if c >= minSup}
        if not good:
            return
        if len(good) == 1:                            # one extension: no tree needed
            for i in good:
                out.append((pattern + (i,), itemCount[i]))
            return
        if len(good) == len(itemCount):
            sups = itemCount
            for path, c in base:
                path.reverse()
                recs.append((path, c))
        else:
            sups = {i: itemCount[i] for i in good}
            for path, c in base:
                fpath = [i for i in path if i in good]
                if fpath:
                    fpath.reverse()
                    recs.append((fpath, c))
        base = None
    if split is not None and len(sups) > 4 and split.poll():
        split.hand(pattern, recs, sups)
        return
    _mineBase(recs, sups, pattern, minSup, out, deadline, guard, arr, split, tally)


def _mineBase(recs, sups, pattern, minSup, out, deadline=None, guard=None, arr=None, split=None, tally=None):
    """
    Mines the conditional pattern base of `pattern`, i.e. reports every proper superset of `pattern` that is frequent in
    it. recs are its records (path in rank order, count), restricted to the frequent extensions of `pattern`, whose
    supports are sups. A base is self-contained, so that it can be mined by any worker (work splitting).
    """
    order = pairs = None
    if arr is not None:
        res = _conditionalArray(recs, sups, arr, minSup, pattern, out, tally)
        if res is not None:
            recs, order, pairs = res
            if not recs:                              # no frequent pattern with two more items: no tree
                return
    cond = _FPTree(recs, guard)
    cond.order, cond.pairs = order, pairs
    try:
        size = cond.size
        cparent = cond.parent
        single = size == len(cond.header)
        if single:                                # every item once; a path if every node hangs under its predecessor
            for k in range(2, size + 1):
                if cparent[k] != k - 1:
                    single = False
                    break
        if single:                                # single path: nodes 1..size by depth
            recs = None
            citem, ccount = cond.item, cond.count
            sup = 0
            sups = [0] * (size + 1)
            for k in range(size, 0, -1):
                sup += ccount[k]
                sups[k] = sup
            path = tuple(citem[1:])
            for k in range(1, size + 1):
                last, s, head = (path[k - 1],), sups[k], path[:k - 1]
                for r in range(k):
                    for comb in _combinations(head, r):
                        out.append((pattern + comb + last, s))
            if deadline is not None and _time.time() > deadline:
                raise _BudgetExceeded()
        else:
            recs = None
            _mineTree(cond, pattern, minSup, out, deadline, guard, arr, split, tally)
    finally:
        if guard is not None:
            guard[0] -= cond.size


def _packBase(pattern, recs, sups):
    """Record ('T', estimated work, serialized base) of a conditional pattern base that is handed over."""
    volume = sum(len(p) + 1 for p, _ in recs)
    return 'T', float(volume) * len(sups), _pickle.dumps((pattern, recs, sups), 4)


class _SplitSignal:
    """
    Executor side of work splitting at run time, one object per mining partition. poll() asks the driver at most every
    `interval` seconds whether the running units are to hand over their remaining work; once it has answered yes, `on`
    stays True and the unmined conditional pattern bases are collected in `tasks`. Without an answer nothing is split.
    """
    def __init__(self, address, part, interval=0.2):
        self.address, self.part, self.interval = address, part, interval
        self.on, self.tasks, self.next = False, [], _time.time() + interval
        self._ask(b'S')

    def _ask(self, kind):
        try:
            with _socket.create_connection(self.address, timeout=2) as c:
                c.sendall(kind + b'%d\n' % self.part)
                return c.recv(1) == b'1'
        except OSError:
            return False

    def poll(self):
        if not self.on:
            t = _time.time()
            if t >= self.next:
                self.on = self._ask(b'Q')
                self.next = _time.time() + self.interval
        return self.on

    def finish(self):
        self._ask(b'E')

    def hand(self, pattern, recs, sups):
        self.tasks.append(_packBase(pattern, recs, sups))

    def take(self):
        t, self.tasks = self.tasks, []
        return t


class _SplitServer:
    """
    Driver side of work splitting: a small TCP service of one mining round. Spark tasks cannot receive messages from
    the driver, so the running partitions ask it. It counts the finished partitions and answers 'split' once a share
    `idle` of them has finished after s seconds and the round has run for max(minSeconds, (1 + patience) * s) seconds.
    """
    def __init__(self, host, parts, idle, patience, minSeconds):
        self.need = max(1, int(_math.ceil(idle * parts)))
        self.parts, self.patience, self.minSeconds = parts, patience, minSeconds
        self.first = self.reached = self.fired = None
        self.done = set()
        self.lock = _threading.Lock()
        server = self

        class Handler(_socketserver.StreamRequestHandler):
            timeout = 5

            def handle(self):
                line = self.rfile.readline(32).strip()
                if line[:1] in (b'S', b'Q', b'E') and line[1:].isdigit():
                    self.wfile.write(b'1' if server.answer(line[:1], int(line[1:])) else b'0')

        class Server(_socketserver.ThreadingTCPServer):
            daemon_threads, allow_reuse_address, request_queue_size = True, True, 256

        self.tcp = Server((host, 0), Handler)
        self.address = self.tcp.server_address[:2]
        self.thread = _threading.Thread(target=self.tcp.serve_forever, kwargs={'poll_interval': 0.1}, daemon=True)
        self.thread.start()

    def answer(self, kind, part):
        now = _time.time()
        with self.lock:
            if self.first is None:
                self.first = now
            if kind == b'E':
                self.done.add(part)
                if self.reached is None and len(self.done) >= self.need:
                    self.reached = now
            if self.fired is None and self.reached is not None and len(self.done) < self.parts:
                wait = max(self.minSeconds, (1.0 + self.patience) * (self.reached - self.first))
                if now - self.first >= wait:
                    self.fired = now
            return self.fired is not None

    def stop(self):
        self.tcp.shutdown()
        self.tcp.server_close()


def _mineSplitTask(blob, minSup, arr, split, nodeLimit=None, tally=None):
    """
    Mines one handed-over conditional pattern base: every proper superset of its pattern, exactly once (the supersets in
    the bases that are handed over again are left to these). Returns None when the base does not fit into the memory or
    exceeds nodeLimit; nothing is then reported or handed over, so that the base can be decomposed with _expandBase.
    The candidates of a base that is mined completely are added to tally (see _tested).
    """
    out = []
    local = None if tally is None else [0, None if tally[1] is None else [], tally[2]]
    try:
        pattern, recs, sups = _pickle.loads(blob)
        _mineBase(recs, sups, pattern, minSup, out, None, [0, nodeLimit] if nodeLimit else None,
                  None if arr is None else list(arr) + [0, 0], split, local)
        if local is not None:
            tally[0] += local[0]
            if tally[1] is not None:
                tally[1].extend(local[1])
        return out
    except MemoryError:
        pass
    if split is not None:
        split.take()
    return None


def _expandBase(blob, minSup, tally=None):
    """
    Decomposes a conditional pattern base into those of its one-item extensions, as a generator and without a tree. The
    proper supersets of the pattern are divided by their last item i: pattern + {i} is reported as a pattern record, and
    the longer ones are exactly the proper supersets of pattern + {i} in the base of pattern + {i}, which consists of the
    items before i in the records that contain i. Every new base has fewer items than the given one, so that repeating
    the decomposition ends. Only one new base is held at a time. The items of the new bases are candidates (see
    _tested).
    """
    pattern, recs, sups = _pickle.loads(blob)
    for i in sorted(sups):
        longer = pattern + (i,)
        yield 'P', longer, sups[i]
        base, itemCount = [], {}
        for path, c in recs:
            k = _bisect_left(path, i)
            if 0 < k < len(path) and path[k] == i:
                head = path[:k]
                base.append((head, c))
                for y in head:
                    itemCount[y] = itemCount.get(y, 0) + c
        if tally is not None:
            _tested(tally, longer, itemCount)
        sub = {y: c for y, c in itemCount.items() if c >= minSup}
        itemCount = None
        if len(sub) == 1:
            for y, c in sub.items():
                yield 'P', longer + (y,), c
        elif sub:
            base = [(q, c) for q, c in (([y for y in p if y in sub], c) for p, c in base) if q]
            yield _packBase(longer, base, sub)


def _mineWorkUnit(unitRecord, planB, minSup, budget=None, nodeLimit=None, nbrB=None, arr=None, pairsB=None,
                  split=None, keep=False, pairsTested=False):
    """
    Builds the local FP-tree of one work unit and mines it, as a generator. Pattern records ('P', pattern, support)
    are produced after every top-level item, so a unit never holds more output than that of one item; the last record
    is the statistics record ('S', key, seconds, numTransactionRecords, numPatterns, numShuffledRecords,
    itemSeconds, failure, numShuffledItems, numNodes, numCandidates, candidates).
    numCandidates counts the candidates of the completed top-level items (see _tested), and candidates lists them
    when keep is True (None otherwise); in a sub-unit of a split item x, the pairs {x, y} of its items y are
    candidates unless the exact pair scan has tested them (pairsTested). Pilot mining (budget) counts nothing.
    itemSeconds maps the rank of every item whose patterns the unit reports to the time spent on them (for a sub-unit
    of a heavy item x, everything is attributed to x).
    With a time budget (pilot mining) no patterns are produced, and mining stops when the budget is used up; the item
    in progress is then reported with the time it used so far (a censored measurement).
    With a node limit, a unit that needs more nodes stops with failure = (phase, item, doneItems): phase is 'build' or
    'mine', item the top-level item in progress, and doneItems the top-level items whose patterns are complete and
    have been produced. A real MemoryError (e.g. under spark.executor.pyspark.memory) is handled the same way.

    nbrB
        Neighbour masks of the pair scan. The records of the unit may then be pruned prefixes, a group unit does
        not report 1-patterns, and the extensions of a top-level item are restricted to its neighbours.
    arr
        FP-array parameters (factor, minWork, maxItems, probe, keepLimit) or None (no FP-arrays).
    pairsB
        Exact pair supports of the pair scan (n x n array, cell [y, x] for y < x), which are the FP-array of the
        top level of a group unit: the frequent extensions of a top-level item are read from them.
    split
        Work splitting at run time (_SplitSignal) or None. The conditional pattern bases that are handed over while
        a top-level item is mined are produced as records ('T', estimated work, base) after the patterns of the item.
    """
    start = _time.time()
    key, records = unitRecord
    plan = planB.value
    nbr = nbrB.value if nbrB is not None else None
    if arr is not None:
        arr = list(arr) + [0, 0]                      # array state of this unit
    top = pairsB.value if pairsB is not None and key[0] == 0 else None
    guard = [0, nodeLimit] if nodeLimit else None
    numRecords = numShuffled = numPatterns = numItems = numNodes = numCandidates = 0
    kept = [] if keep and budget is None else None
    itemTimes = {}
    done = []
    phase, current, failure, emitting = 'build', None, None, False
    tree = None
    try:
        records = list(records)
        numShuffled = len(records)
        for p, c in records:
            numRecords += c
            numItems += len(p)
        tree = _FPTree(records, guard)
        numNodes = tree.size
        records = unitRecord = None
        base = None
        if key[0] == 0:
            groupOf = plan['groupOf']
            allowed = {i for i in tree.header if groupOf[i] == key[1]}
            prefix = tuple()
        else:
            x, s = key[1], key[2]
            S = plan['heavy'][x]
            allowed = {i for i in tree.header if i % S == s}
            prefix = (x,)
            if nbr is not None:
                base = nbr[x]
        report = not (nbr is not None and key[0] == 0)
        skip = plan.get('skip', {}).get(key)
        if skip:
            allowed -= set(skip)
        phase = 'mine'
        deadline = None if budget is None else _time.time() + budget
        for item in sorted(tree.header, reverse=True):
            nodes = tree.header[item]
            if item in allowed:
                if deadline is not None and _time.time() > deadline:
                    break
                current = item
                found = []
                t0 = _time.time()
                cand = known = None
                tally = None if budget is not None else [0, [] if kept is not None else None, pairsTested]
                if tally is not None and key[0] == 1 and not pairsTested:
                    _tested(tally, prefix, (item,))
                if top is not None:
                    col = top[:item, item]
                    known = {g: int(col[g]) for g in _np.flatnonzero(col >= minSup).tolist()}
                elif nbr is not None:
                    mask = nbr[item] if base is None else nbr[item] & base
                    cand = {i for i in tree.header if (mask >> i) & 1} if mask else set()
                try:
                    _mineItem(tree, nodes, item, prefix, minSup, found, deadline, guard, arr, cand, known, report,
                              split, tally)
                except _BudgetExceeded:
                    itemTimes[item] = itemTimes.get(item, 0.0) + _time.time() - t0
                    break
                itemTimes[item] = itemTimes.get(item, 0.0) + _time.time() - t0
                numPatterns += len(found)
                done.append(item)
                current = None
                if tally is not None:
                    numCandidates += tally[0]
                    if kept is not None:
                        kept += tally[1]
                    tally = None
                if budget is None:
                    emitting = True
                    for p, sup in found:
                        yield ('P', p, sup)
                    if split is not None and split.tasks:      # bases handed over while the item was mined
                        yield from split.take()
                    emitting = False
                found = None
            _removeItem(tree, item, nodes)
    except MemoryError:
        if emitting:                                  # output partly produced: the whole task is repeated
            raise
        tree = None
        if split is not None:
            split.take()                              # the item in progress is mined again as a whole
        failure = (phase, current, tuple(done))
    if key[0] == 1:
        itemTimes = {key[1]: sum(itemTimes.values())}
    yield ('S', key, _time.time() - start, numRecords, numPatterns, numShuffled, itemTimes, failure, numItems, numNodes,
           numCandidates, None if kept is None else tuple(kept))


# ======================================================================================================================
# Driver-side planning: item distribution, heavy-item splitting and work-unit scheduling (shared with PFPGrowthSpark)
# ======================================================================================================================

def _lptAssign(weights, numBins):
    """
    Longest-Processing-Time-first greedy assignment (Graham 1969; 4/3-approximation of the optimal makespan).
    :param weights: dict key -> weight
    :return: dict key -> bin, list of bin loads
    """
    heap = [(0.0, b) for b in range(numBins)]
    assign = {}
    loads = [0.0] * numBins
    for key in sorted(weights, key=lambda k: (-weights[k], str(k))):
        load, b = _heapq.heappop(heap)
        assign[key] = b
        loads[b] = load + weights[key]
        _heapq.heappush(heap, (loads[b], b))
    return assign, loads


def _contiguousAssign(costs, items, numGroups):
    """
    Splits the rank-ordered item list into contiguous ranges of (approximately) equal total cost. Contiguous ranges
    reduce record replication: a transaction is sent to fewer distinct groups than with modulo/LPT distribution.
    """
    total = float(sum(costs[r] for r in items)) or 1.0
    assign = {}
    g, acc = 0, 0.0
    for r in items:
        assign[r] = g
        acc += costs[r]
        if acc >= total * (g + 1) / numGroups and g < numGroups - 1:
            g += 1
    return assign


def _feedbackCosts(costs, rankToItem, feedback):
    """
    Feedback-driven re-planning. The input-based estimate C(i) misses units whose output is large compared with their
    conditional pattern base. Measured times t(i) of an earlier run are rescaled to cost units by
    s = sum C(i) / sum t(i) over the items measured in that run, and the cost becomes max(C(i), s * t(i)), so that
    measured hot spots are planned for (and split if heavy) while unmeasured items keep their estimate.
    """
    common = [r for r, item in enumerate(rankToItem) if item in feedback]
    tSum = sum(feedback[rankToItem[r]] for r in common)
    if not common or tSum <= 0:
        return costs
    s = sum(costs[r] for r in common) / tSum
    out = list(costs)
    for r in common:
        out[r] = max(costs[r], s * feedback[rankToItem[r]])
    return out


def _graphAssign(costs, items, numGroups, sampleTx, balance=0.05, passes=4):
    """
    Co-occurrence-aware item distribution (hypergraph partitioning). Every transaction sends one record to every
    distinct group among its items, so the number of records is the connectivity of the hypergraph whose vertices are
    the items and whose hyperedges are the transactions. Starting from the LPT assignment, items are moved, one at a
    time and in Fiduccia-Mattheyses fashion, to the group that reduces the number of records of the sampled
    transactions most, as long as that group's estimated load stays within (1 + balance) * C / G.
    The gain of moving item i from g to h is exact on the sample: every transaction of i in which i is the only item of
    g saves a record, and every transaction of i without an item of h needs a new one.
    :return: dict item -> group, number of sampled records before and after the refinement
    """
    assign, loads = _lptAssign({r: costs[r] for r in items}, numGroups)
    itemSet = set(items)
    txs = []
    for t in sampleTx:
        t = [r for r in t if r in itemSet]
        if len(t) >= 2:
            txs.append(t)
    occ = _defaultdict(list)
    cnt = []
    for k, t in enumerate(txs):
        c = _defaultdict(int)
        for r in t:
            occ[r].append(k)
            c[assign[r]] += 1
        cnt.append(c)
    before = sum(len(c) for c in cnt)
    cap = (1.0 + balance) * sum(costs[r] for r in items) / numGroups
    for _ in range(passes):
        moved = 0
        for i in sorted(occ, key=lambda r: (-len(occ[r]), r)):
            g, T = assign[i], occ[i]
            alone = sum(1 for k in T if cnt[k][g] == 1)
            present = _defaultdict(int)
            for k in T:
                for h in cnt[k]:
                    present[h] += 1
            best, bestGain = None, 0
            for h, b in present.items():
                if h != g:
                    gain = alone - (len(T) - b)
                    if gain > bestGain and loads[h] + costs[i] <= cap:
                        best, bestGain = h, gain
            if best is not None:
                for k in T:
                    c = cnt[k]
                    c[g] -= 1
                    if c[g] == 0:
                        del c[g]
                    c[best] += 1
                loads[g] -= costs[i]
                loads[best] += costs[i]
                assign[i] = best
                moved += 1
        if moved == 0:
            break
    return assign, before, sum(len(c) for c in cnt)


def _finalizePlan(groupOf, heavy, active, skip, singles, costs, numPartitions, scheduling):
    """Work units of a plan, their estimated cost and their placement on the Spark partitions."""
    unitCost = _defaultdict(float)
    for r, g in enumerate(groupOf):
        if g is not None and r not in heavy:
            unitCost[(0, g)] += costs[r]
    for x, S in heavy.items():
        for s in (sorted(active[x]) if x in active else range(S)):
            unitCost[(1, x, s)] += costs[x] / S
    unitCost = dict(unitCost)
    if scheduling == 'lpt':
        unitPartition, _ = _lptAssign(unitCost, numPartitions)
    elif scheduling == 'hash':
        unitPartition = {k: hash(k) % numPartitions for k in unitCost}
    else:
        raise ValueError("scheduling must be 'lpt' or 'hash'")
    return {'groupOf': groupOf, 'heavy': heavy, 'active': active, 'skip': skip, 'singles': set(singles),
            'unitCost': unitCost, 'unitPartition': unitPartition}


def _buildPlan(costs, numItems, numGroups, distribution, heavyFactor, maxSubSplits, numPartitions, scheduling,
               sampleTx=None, graphBalance=0.05):
    """
    :param costs: list, estimated cost of every item rank
    :return: plan dict with 'groupOf' (rank -> group, None for split heavy items), 'heavy' (rank -> number of
             sub-units), 'active' (rank -> residues with a unit; absent: all), 'skip' (unit -> top-level items not to
             extend), 'singles' (items whose 1-pattern is reported from stage 1), 'unitCost' (work-unit key ->
             estimated cost) and 'unitPartition' (key -> Spark partition)
    """
    total = float(sum(costs)) or 1.0
    target = total / numGroups

    # ---- heavy items: an item whose conditional base alone exceeds heavyFactor * (average group load) is split
    heavy = {}
    if heavyFactor is not None and heavyFactor > 0:
        for r in range(1, numItems):           # rank 0 has an empty prefix: nothing to split
            if costs[r] > heavyFactor * target:
                S = min(int(maxSubSplits), int(_math.ceil(costs[r] / target)), r)
                if S >= 2:
                    heavy[r] = S

    # ---- distribution of the remaining items to groups
    normal = [r for r in range(numItems) if r not in heavy]
    recBefore = recAfter = None
    if distribution == 'modulo':                       # rank modulo G (parallel FP-growth, PFP)
        assign = {r: r % numGroups for r in normal}
    elif distribution == 'lpt':                        # cost-based greedy balancing
        assign, _ = _lptAssign({r: costs[r] for r in normal}, numGroups)
    elif distribution == 'contiguous':                 # cost-balanced contiguous ranges (low replication)
        assign = _contiguousAssign(costs, normal, numGroups)
    elif distribution == 'graph':                      # co-occurrence-aware (hypergraph) partitioning
        assign, recBefore, recAfter = _graphAssign(costs, normal, numGroups, sampleTx or [], graphBalance)
    else:
        raise ValueError("distribution must be 'modulo', 'lpt', 'contiguous' or 'graph'")
    groupOf = [assign.get(r) for r in range(numItems)]
    plan = _finalizePlan(groupOf, heavy, {}, {}, set(heavy), costs, numPartitions, scheduling)
    if distribution == 'graph':
        plan['graphSampledRecords'] = (recBefore, recAfter)
    return plan


def _refinePlan(plan, failures, costs, numPartitions, scheduling, onlyFailed):
    """
    Finer plan for the given work units (memory-aware planning and re-planning after a failure).

    Rules: the remaining items of a group are split into two groups; a failing item, or a group's only item, becomes
    heavy with two sub-units; a sub-unit (x, s) of modulus S is replaced by (x, s) and (x, s + S) of modulus 2S. A
    pattern's responsible unit therefore only moves to a unit that covers a subset of the old unit's patterns.

    :param failures: list of (unitKey, failedItem or None, doneItems). doneItems are top-level items of the unit whose
        patterns are complete; failedItem is the item whose mining ran out of memory (None: the unit failed while
        building its tree, or exceeds the volume budget).
    :param onlyFailed: True: the new plan contains only the remaining work of the failed units (a retry round);
        False: all other units are kept unchanged (refinement of a whole plan).
    :return: new plan, list of units that cannot be refined further
    """
    n = len(plan['groupOf'])
    if onlyFailed:
        groupOf, heavy, active, skip = [None] * n, {}, {}, {}
    else:
        groupOf = list(plan['groupOf'])
        heavy = dict(plan['heavy'])
        active = {x: set(v) for x, v in plan.get('active', {}).items()}
        skip = {k: set(v) for k, v in plan.get('skip', {}).items()}
    singles = set(plan.get('singles', ()))
    oldGroupOf, oldHeavy = plan['groupOf'], plan['heavy']
    oldActive, oldSkip = plan.get('active', {}), plan.get('skip', {})
    nextG = max([g for g in oldGroupOf if g is not None] + [-1]) + 1
    stuck = []

    def makeHeavy(r):
        if r < 2:                                      # rank 0 or 1: at most one residue, cannot be split
            return False
        heavy[r] = 2
        active.pop(r, None)
        groupOf[r] = None
        singles.add(r)
        return True

    for key, failedItem, doneItems in failures:
        # completed items of all attempts of the unit: those of this attempt and those that an escalated round
        # already skipped (a killed worker reports none), so that no completed item is mined again
        done = set(doneItems or ()) | set(oldSkip.get(key, ()))
        if key[0] == 0:
            items = [r for r, g in enumerate(oldGroupOf) if g == key[1] and r not in oldHeavy and r not in done]
            for r in items:
                groupOf[r] = None
            rest = [r for r in items if r != failedItem]
            if failedItem is not None:
                if not makeHeavy(failedItem):
                    stuck.append(key)
                for r in rest:
                    groupOf[r] = nextG
                nextG += 1 if rest else 0
            elif len(items) >= 2:
                halves, _ = _lptAssign({r: costs[r] for r in items}, 2)
                for r, h in halves.items():
                    groupOf[r] = nextG + h
                nextG += 2
            elif len(items) == 1:
                if not makeHeavy(items[0]):
                    groupOf[items[0]] = key[1] if not onlyFailed else nextG
                    nextG += 1 if onlyFailed else 0
                    stuck.append(key)
        else:
            x, s = key[1], key[2]
            S = oldHeavy[x]
            if S >= x:                                 # every residue class holds at most one item
                stuck.append(key)
                if onlyFailed:
                    heavy[x] = S
                    active.setdefault(x, set()).add(s)
                    if done:
                        skip[key] = set(done) | set(oldSkip.get(key, ()))
                continue
            if onlyFailed:
                heavy[x] = 2 * S
                acts = {s, s + S}
                active.setdefault(x, set()).update(acts)
                prev = set(done) | set(oldSkip.get(key, ()))
                for a in acts:
                    sk = {r for r in prev if r % (2 * S) == a}
                    if sk:
                        skip[(1, x, a)] = sk
            else:
                if heavy.get(x) == 2 * S:              # already doubled for another sub-unit of x
                    continue
                old = set(oldActive[x]) if x in oldActive else set(range(S))
                heavy[x] = 2 * S
                active[x] = {a + m * S for a in old for m in (0, 1)}
                for a in old:
                    prev = oldSkip.get((1, x, a))
                    if prev:
                        skip.pop((1, x, a), None)
                        for m in (0, 1):
                            sk = {r for r in prev if r % (2 * S) == a + m * S}
                            if sk:
                                skip[(1, x, a + m * S)] = sk
    for x in list(active):                             # all residues active: no restriction needed
        if x in heavy and len(active[x]) >= heavy[x]:
            del active[x]
    newPlan = _finalizePlan(groupOf, heavy, active, skip, singles, costs, numPartitions, scheduling)
    return newPlan, stuck


# ======================================================================================================================
# Features of current Spark (switched by constructor parameters; off by default except the volume-based choice of the
# record path, recordPath='auto'):
#   columnar stages 0-2  the database is read, deduplicated and counted in the JVM (Spark SQL), the transactions are
#                        ranked by a vectorised Arrow function and cached as a columnar DataFrame, and the pair scan and
#                        the cost pass run with numpy directly on the buffers of Arrow record batches;
#   Arrow record path    stage 4 as a DataFrame: records as Arrow batches, exact LPT placement through hash tokens, a
#                        JVM sort by (unit, prefix) that spills to disk and delivers every unit sorted, mining by
#                        mapInArrow;
#   stage-level scheduling of the retry rounds (resource profiles, with dynamic allocation).
# ======================================================================================================================

def sparkFeatureConf(dynamicAllocation=False, executorIdleTimeout='30s', minExecutors=0, maxExecutors=None,
                     adaptiveExecution=None, arrowBatchSize=None):
    """
    Spark configuration (dict) of the optional features, for a caller that creates the SparkContext itself (e.g. the
    cluster scripts); ADFPGrowth sets the same values when it creates the SparkContext. Dynamic allocation
    uses shuffle tracking, so that no external shuffle service is needed (Spark >= 3.0). It is required by
    stage-level scheduling with executor resources (retryResources with 'memory', 'pysparkMemory' or 'cores').
    """
    conf = {}
    if dynamicAllocation:
        conf.update({'spark.dynamicAllocation.enabled': 'true',
                     'spark.dynamicAllocation.shuffleTracking.enabled': 'true',
                     'spark.dynamicAllocation.executorIdleTimeout': str(executorIdleTimeout),
                     'spark.dynamicAllocation.minExecutors': str(int(minExecutors))})
        if maxExecutors:
            conf['spark.dynamicAllocation.maxExecutors'] = str(int(maxExecutors))
    if adaptiveExecution is not None:
        conf['spark.sql.adaptive.enabled'] = 'true' if adaptiveExecution else 'false'
    if arrowBatchSize:
        conf['spark.sql.execution.arrow.maxRecordsPerBatch'] = str(int(arrowBatchSize))
    # pyarrow's default pool (jemalloc or mimalloc) reserves large regions of address space, which count against the
    # RLIMIT_AS limit of spark.executor.pyspark.memory, so that an Arrow worker would fail with MemoryError far below
    # the limit. The pool is chosen when the worker starts, so only the environment can select malloc.
    conf['spark.executorEnv.ARROW_DEFAULT_MEMORY_POOL'] = 'system'
    return conf


def _hashTokens(spark, numPartitions):
    """
    token[p] is a long value whose Spark hash partition (pmod(murmur3(value, 42), P), the partitioning of
    repartition(P, column)) is p. A record of a unit placed on partition p carries token[p], so that the DataFrame
    shuffle puts every unit exactly where the LPT placement put it.
    """
    from pyspark.sql import functions as F
    P = int(numPartitions)
    n = 64 * P + 1024
    while True:
        rows = (spark.range(n).select('id', F.expr('pmod(hash(id), %d)' % P).alias('p'))
                .groupBy('p').agg(F.min('id').alias('id')).collect())
        token = {r['p']: r['id'] for r in rows}
        if len(token) == P:
            return [token[p] for p in range(P)]
        n *= 4


def _escalationPlan(plan, failures, costs, numPartitions, scheduling):
    """
    Plan of a retry round that repeats the failed units unchanged (escalation to larger executors instead of
    refinement). The completed top-level items of a unit are skipped, exactly as in a refined retry round.
    :param failures: list of (unitKey, failedItem or None, doneItems)
    """
    n = len(plan['groupOf'])
    groupOf, heavy, active, skip = [None] * n, {}, {}, {}
    oldSkip = plan.get('skip', {})
    for key, _, doneItems in failures:
        prev = set(doneItems or ()) | set(oldSkip.get(key, ()))
        if key[0] == 0:
            for r, g in enumerate(plan['groupOf']):
                if g == key[1] and r not in plan['heavy']:
                    groupOf[r] = g
        else:
            heavy[key[1]] = plan['heavy'][key[1]]
            active.setdefault(key[1], set()).add(key[2])
        if prev:
            skip[key] = prev
    for x in list(active):
        if len(active[x]) >= heavy[x]:
            del active[x]
    return _finalizePlan(groupOf, heavy, active, skip, set(plan.get('singles', ())), costs, numPartitions, scheduling)


_PROFILES = {}           # (application id, resources, dynamic allocation) -> ResourceProfile of the retry rounds
_RECORD_SCHEMA = 'pk long, u0 int, u1 int, u2 int, path array<int>, c long'
_TX_COUNT_KEY = '\x00#transactions'      # sentinel of the SQL item scan: its count is the number of transactions


def _javaQuote(sep):
    """Java regular expression that matches the separator literally (F.split takes a regular expression)."""
    return '\\Q' + sep + '\\E' if sep not in ('\t', ',', ' ', ';', '|') else {'|': '\\|'}.get(sep, sep)


def _sqlItemsFrame(spark, path, sep):
    """
    Text database as a DataFrame with one column items (array<string>): every line is split at sep in the JVM, the
    items are trimmed, and empty items and duplicates are dropped, as _parseLine does in Python.
    """
    from pyspark.sql import functions as F
    line = F.regexp_replace('value', '^\\s+|\\s+$', '')
    items = F.array_distinct(F.filter(F.transform(F.split(line, _javaQuote(sep)), lambda x: F.trim(x)),
                                      lambda x: x != F.lit('')))
    return spark.read.text(path).select(items.alias('items'))


def _sqlItemScan(txFrame, minSup, allItems=None):
    """
    Stage 1 in Spark SQL. One aggregation job counts every item and, through a sentinel item appended to every
    transaction, the number of transactions m. The hash aggregate is compiled by whole-stage code generation and is
    combined on the map side, so that one (item, count) row per item and input partition is shuffled, as in the
    item scan of the RDD path. minSup may be a function of m (a relative minimum support).
    :param allItems: optional list to which every item of the database (a candidate) is appended
    :return: m, list of (item, support) of the frequent items
    """
    from pyspark.sql import functions as F
    rows = (txFrame.select(F.explode(F.concat('items', F.array(F.lit(_TX_COUNT_KEY)))).alias('item'))
            .groupBy('item').count().collect())
    m = 0
    counts = []
    for r in rows:
        if r['item'] == _TX_COUNT_KEY:
            m = int(r['count'])
        else:
            counts.append((r['item'], int(r['count'])))
    ms = minSup(m) if callable(minSup) else minSup
    if allItems is not None:
        allItems.extend(i for i, _ in counts)
    return m, [(i, c) for i, c in counts if c >= ms]


def _arrowListBuffers(col):
    """(flat values, lengths) of an Arrow list column as numpy int64 arrays (null lists count as empty)."""
    import pyarrow.compute as pc
    lens = pc.fill_null(pc.list_value_length(col), 0).to_numpy(zero_copy_only=False).astype(_np.int64)
    flat = pc.list_flatten(col).to_numpy(zero_copy_only=False)
    return flat, lens


def _arrowRankBatches(batches, namesB):
    """
    mapInArrow function: ranked transactions (items as array<int> of ranks in increasing order) from transactions of
    item names, without a Python loop over the transactions. Every item is looked up among the frequent items in
    rank order with one vectorised hash lookup (pyarrow index_in); the ranks of a transaction are then sorted by one
    numpy sort of the keys row * n + rank. Transactions without a frequent item are dropped.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    names = None
    n = len(namesB.value)
    schema = pa.schema([('items', pa.list_(pa.int32()))])
    for b in batches:
        col = b.column(0)
        flatNames = pc.list_flatten(col)
        if names is None or names.type != flatNames.type:
            names = pa.array(namesB.value, type=flatNames.type)
        lens = pc.fill_null(pc.list_value_length(col), 0).to_numpy(zero_copy_only=False).astype(_np.int64)
        idx = pc.fill_null(pc.index_in(flatNames, value_set=names), -1).to_numpy(zero_copy_only=False).astype(_np.int64)
        rows = _np.repeat(_np.arange(len(lens), dtype=_np.int64), lens)
        keep = idx >= 0
        key = _np.sort(rows[keep] * n + idx[keep])
        ranks = (key % n).astype(_np.int32)
        newLens = _np.bincount(key // n, minlength=len(lens)) if len(key) else _np.zeros(len(lens), _np.int64)
        newLens = newLens[newLens > 0]
        offsets = _np.zeros(len(newLens) + 1, dtype=_np.int32)
        _np.cumsum(newLens, out=offsets[1:])
        arr = pa.ListArray.from_arrays(pa.array(offsets, pa.int32()), pa.array(ranks, pa.int32()))
        yield pa.RecordBatch.from_arrays([arr], schema=schema)


def _arrowPairTable(batches, n, size, modulus):
    """
    mapInArrow function of the columnar pair scan: the pair table of one partition, computed by _pairCountsFlat on
    the value and length buffers of the Arrow batches (no Python object per transaction). The table is returned as
    one row: sparse (cells and counts) when at most a third of the cells are non-zero, dense otherwise.
    """
    import pyarrow as pa
    total = _np.zeros(size, dtype=_np.int64)
    for b in batches:
        flat, lens = _arrowListBuffers(b.column(0))
        if len(lens):
            total += _pairCountsFlat(flat, lens, None, n, size, modulus)
    nz = _np.flatnonzero(total)
    counts = _np.minimum(total, 2 ** 31 - 1).astype(_np.int32)
    if 3 * len(nz) <= size:
        row = (False, nz.astype(_np.int64).tobytes(), counts[nz].tobytes())
    else:
        row = (True, b'', counts.tobytes())
    yield pa.RecordBatch.from_arrays([pa.array([row[0]]), pa.array([row[1]], pa.binary()),
                                      pa.array([row[2]], pa.binary())], names=['dense', 'cells', 'counts'])


def _sumPairTables(rows, size):
    """Driver: sum of the partition tables returned by _arrowPairTable (rows of an Arrow table)."""
    total = _np.zeros(size, dtype=_np.int64)
    for dense, cells, counts in zip(rows.column('dense').to_pylist(), rows.column('cells').to_pylist(),
                                    rows.column('counts').to_pylist()):
        c = _np.frombuffer(counts, dtype=_np.int32)
        if dense:
            total += c
        elif len(c):
            total[_np.frombuffer(cells, dtype=_np.int64)] += c
    return total


def _neighbourCounts(flat, lens, freq, n, modulus, chunk=1 << 21):
    """
    For every item occurrence of the transactions (flat, lens; ranks in increasing order within a transaction), the
    number of earlier items of its transaction that form a pair with it whose cell is marked in freq, i.e. the bit
    count of nbr[x] & (transaction mask) of the row-wise cost pass. Computed per transaction length with array
    gathers, as _pairCountsFlat does.
    """
    out = _np.zeros(len(flat), dtype=_np.int64)
    m = len(lens)
    if not m:
        return out
    starts = _np.cumsum(lens) - lens
    order = _np.argsort(lens, kind='stable')
    uniq, first = _np.unique(lens[order], return_index=True)
    bounds = first.tolist() + [m]
    for u, L in enumerate(uniq.tolist()):
        if L < 2:
            continue
        rows = order[bounds[u]:bounds[u + 1]]
        ia, ib = _triu(L)
        step = max(1, chunk // len(ia))
        offs = _np.arange(L)
        for a in range(0, len(rows), step):
            rr = rows[a:a + step]
            pos = starts[rr][:, None] + offs
            M = flat[pos]
            codes = M[:, ia] * n + M[:, ib]
            if modulus:
                codes %= modulus
            K = freq[codes]
            cell = (_np.arange(len(rr))[:, None] * L + ib[None, :])[K]
            out[pos.ravel()] = _np.bincount(cell, minlength=len(rr) * L)
    return out


def _arrowCostStats(batches, n, freqB, modulus):
    """
    mapInArrow function of the columnar cost pass: the statistics of _partitionItemCosts of one partition (volume and
    pair potential of the pruned and of the full prefix of every item), computed with numpy from the Arrow buffers.
    An occurrence at position k (0-based) of its ranked transaction has the full prefix length k + 1; with j earlier
    neighbours its pruned prefix has length j + 1, and it contributes nothing to the pruned statistics if j = 0.
    One row with an n x 4 array (n x 2 without neighbour sets) is returned.
    """
    import pyarrow as pa
    freq = freqB.value if freqB is not None else None
    k = 4 if freq is not None else 2
    stats = _np.zeros((k, n), dtype=_np.float64)            # exact below 2^53
    for b in batches:
        flat, lens = _arrowListBuffers(b.column(0))
        if not len(flat):
            continue
        flat = flat.astype(_np.int64)
        starts = _np.cumsum(lens) - lens
        pos = _np.arange(len(flat), dtype=_np.int64) - _np.repeat(starts, lens)
        full = (pos + 1).astype(_np.float64), (pos * (pos + 1) // 2).astype(_np.float64)
        stats[k - 2] += _np.bincount(flat, weights=full[0], minlength=n)
        stats[k - 1] += _np.bincount(flat, weights=full[1], minlength=n)
        if freq is not None:
            j = _neighbourCounts(flat, lens, freq, n, modulus)
            live = j > 0
            jl = j[live]
            stats[0] += _np.bincount(flat[live], weights=(jl + 1).astype(_np.float64), minlength=n)
            stats[1] += _np.bincount(flat[live], weights=(jl * (jl + 1) // 2).astype(_np.float64), minlength=n)
    yield pa.RecordBatch.from_arrays([pa.array([stats.astype(_np.int64).tobytes()], pa.binary())], names=['stats'])


def _sumCostTables(rows, n):
    """Driver: costStats dict rank -> tuple of the columnar cost pass (only the items that occur)."""
    total = None
    for blob in rows.column('stats').to_pylist():
        a = _np.frombuffer(blob, dtype=_np.int64)
        total = a.copy() if total is None else total + a
    if total is None or not n:
        return {}
    total = total.reshape(-1, n)
    k = total.shape[0]
    occurs = total[k - 2] > 0
    return {r: tuple(int(v) for v in total[:, r]) for r in _np.flatnonzero(occurs).tolist()}


def _arrowRecords(batches, planB, nbrB, tokens, aggregate, maxEntries=200000, maxCells=1 << 20):
    """
    mapInArrow function of the Arrow record path: the work-unit records of the ranked transactions as Arrow batches.
    The unit key (0, g) or (1, x, s) is stored in u0, u1, u2 (u2 = -1 for a group), pk is the hash token of the
    unit's partition and c the count of the record. With map-side prefix aggregation (aggregate) equal (unit, prefix)
    records are merged and c is their number. An output batch holds at most maxCells prefix items, since the JVM
    materialises every batch that it receives from Python on its heap.
    """
    import pyarrow as pa
    plan = planB.value
    unitPartition = plan['unitPartition']
    P = len(tokens)
    schema = pa.schema([('pk', pa.int64()), ('u0', pa.int32()), ('u1', pa.int32()), ('u2', pa.int32()),
                        ('path', pa.list_(pa.int32())), ('c', pa.int64())])

    def token(key):
        p = unitPartition.get(key)
        return tokens[(hash(key) % P) if p is None else p]

    def batch(rows):
        cols = list(zip(*rows)) if rows else [[]] * 6
        return pa.RecordBatch.from_arrays([pa.array(c, type=f.type) for c, f in zip(cols, schema)], schema=schema)

    def flushBuffer(buf):
        rows, cells = [], 0
        for (key, path), c in buf.items():
            rows.append((token(key), key[0], key[1], key[2] if key[0] else -1, list(path), c))
            cells += len(path) + 1
            if cells >= maxCells:
                yield batch(rows)
                rows, cells = [], 0
        if rows:
            yield batch(rows)

    buf, rows, cells = {}, [], 0
    for b in batches:
        for ranked in b.column(0).to_pylist():
            for key, (path, c) in _genWorkUnitRecords(ranked, None, planB, nbrB):
                if aggregate:
                    k = (key, tuple(path))
                    buf[k] = buf.get(k, 0) + c
                else:
                    rows.append((token(key), key[0], key[1], key[2] if key[0] else -1, path, c))
                    cells += len(path) + 1
                    if cells >= maxCells:
                        yield batch(rows)
                        rows, cells = [], 0
            if aggregate and len(buf) >= maxEntries:
                yield from flushBuffer(buf)
                buf = {}
        if rows:
            yield batch(rows)
            rows, cells = [], 0
    if buf:
        yield from flushBuffer(buf)


def _unitsFromArrow(batches):
    """
    Groups the rows of a partition sorted by (u0, u1, u2, path) into work units (key, [(path, count), ...]). Since
    the JVM has sorted the records of a unit by their prefixes, the list is already in the order in which
    Algorithm 3 inserts the records, and equal prefixes, which are adjacent, are merged here.
    """
    key, recs = None, []
    for b in batches:
        u0 = b.column('u0').to_pylist()
        u1 = b.column('u1').to_pylist()
        u2 = b.column('u2').to_pylist()
        paths = b.column('path').to_pylist()
        cs = b.column('c').to_pylist()
        for i in range(len(u0)):
            k = (0, u1[i]) if u0[i] == 0 else (1, u1[i], u2[i])
            if k != key:
                if key is not None:
                    yield key, recs
                key, recs = k, []
            p = paths[i]
            if recs and recs[-1][0] == p:
                recs[-1] = (p, recs[-1][1] + cs[i])
            else:
                recs.append((p, cs[i]))
    if key is not None:
        yield key, recs


def _resultBatches(records, chunk=2000, maxBytes=8 << 20):
    """Packs output records (patterns, statistics) into Arrow batches of pickled chunks of at most chunk records."""
    import pyarrow as pa
    import pickle as _pickle
    schema = pa.schema([('n', pa.int32()), ('blob', pa.binary())])
    buf = []
    for rec in records:
        buf.append(rec)
        if len(buf) >= chunk:
            yield pa.RecordBatch.from_arrays([pa.array([len(buf)], pa.int32()),
                                              pa.array([_pickle.dumps(buf, protocol=4)], pa.binary())], schema=schema)
            buf = []
    if buf:
        yield pa.RecordBatch.from_arrays([pa.array([len(buf)], pa.int32()),
                                          pa.array([_pickle.dumps(buf, protocol=4)], pa.binary())], schema=schema)


def _resultLines(records, namesB):
    """outputDir mode of the Arrow path: one text line per record, with the kind ('P' or 'S') as partition column."""
    import pyarrow as pa
    import pickle as _pickle
    import base64 as _b64
    schema = pa.schema([('kind', pa.string()), ('line', pa.string())])
    kinds, lines = [], []
    for rec in records:
        if rec[0] == 'P':
            kinds.append('P')
            lines.append(_formatPattern(rec, namesB))
        else:
            kinds.append(rec[0])
            lines.append(_b64.b64encode(_pickle.dumps(rec, protocol=4)).decode('ascii'))
        if len(lines) >= 5000:
            yield pa.RecordBatch.from_arrays([pa.array(kinds, pa.string()), pa.array(lines, pa.string())],
                                             schema=schema)
            kinds, lines = [], []
    if lines:
        yield pa.RecordBatch.from_arrays([pa.array(kinds, pa.string()), pa.array(lines, pa.string())], schema=schema)



class _ListAccumulator(_AccumulatorParam):
    """Collects the statistics records of the work units when the patterns are written by the executors."""

    def zero(self, value):
        return []

    def addInPlace(self, a, b):
        a.extend(b)
        return a


def _failedPartition(exc):
    """Index of the partition whose task failed, from the message of a failed Spark job (None if unknown)."""
    import re as _re
    m = _re.search(r'Task (\d+) in stage', str(exc))
    return int(m.group(1)) if m else None


def _deletePath(sc, path):
    """Deletes a directory through Hadoop's FileSystem (works for local, HDFS and object-store paths)."""
    jvm = sc._jvm
    p = jvm.org.apache.hadoop.fs.Path(path)
    fs = p.getFileSystem(sc._jsc.hadoopConfiguration())
    if fs.exists(p):
        fs.delete(p, True)


def _clearOutputDir(sc, path):
    """Deletes the output of an earlier run in outputDir; refuses a directory that holds anything else."""
    hadoopPath = sc._jvm.org.apache.hadoop.fs.Path(path)
    fs = hadoopPath.getFileSystem(sc._jsc.hadoopConfiguration())
    if fs.exists(hadoopPath):
        names = [status.getPath().getName() for status in fs.listStatus(hadoopPath)]
        other = [name for name in names if not name.startswith(('round-', 'split-', '_arrow-round-', 'singles', '.'))]
        if other:
            raise ValueError("outputDir %r holds files of another origin (%s), which would be deleted; give a new or "
                             "empty directory" % (path, ', '.join(sorted(other)[:3])))
    _deletePath(sc, path)


def _number(text):
    try:
        return int(text)
    except ValueError:
        return float(text)


def _formatPattern(rec, namesB):
    names = namesB.value
    return '\t'.join(names[i] for i in rec[1]) + ':%s' % rec[2]


# ======================================================================================================================
# Input and output formats (as in PFPGrowthSpark, for transactional databases).
#
# Input: the format is detected from the extension of the file (or directory) name; the user never names it.
#   text      .csv .txt .tsv .dat .tab (also compressed: .gz .bz2 ...)   one transaction per line, item<sep>item<sep>...
#   parquet   .parquet .parq          orc  .orc          json  .json .jsonl .ndjson          (Spark readers)
#   avro      .avro                   read on the executors with fastavro
#   arrow     .arrow .feather .ipc    Arrow IPC / Feather, read on the executors with pyarrow, one task per record batch
#   rdd       .rdd .pkl .pickle       a directory written by RDD.saveAsPickleFile, or a single Python pickle file
#                                     (driver); only load pickle files you trust
#   excel     .xlsx .xls              pandas on the driver
# Objects are also accepted: a pandas DataFrame, a Spark DataFrame, or a PySpark RDD.
#
# Tabular inputs may have one of three layouts:
#   list layout   an items column holding a list (array) of items, or a string of items separated by `sep`
#                 (named items, Items, transactions, Transactions, transaction or Transaction; or the only column)
#   long layout   a transaction-id column and a column named item: one (id, item) pair per row; rows with the same id
#                 form one transaction (the id column is named tid, TID, id, ID, ts, TS or timestamp, else it is the
#                 first other column)
#   wide layout   several item columns; empty (null) cells are skipped; a column named tid, TID, id or ID is ignored
# Elements of an RDD (or of a pickle file) may be lines of text, lists of items, or CSR blocks
# {'offsets': [...], 'items': [...]} (transaction j = items[offsets[j]:offsets[j+1]]).
#
# Output: save(oFile, fileFormat='csv'); the format is given by the user, default csv. See _OUTPUT_FORMATS.
# ======================================================================================================================

_ID_NAMES = ('tid', 'TID', 'id', 'ID', 'ts', 'TS', 'timestamp', 'Timestamp')

_COMPRESSION_SUFFIXES = ('.gz', '.bz2', '.xz', '.zst', '.lz4', '.snappy', '.deflate', '.zip')
_INPUT_EXTENSIONS = {
    '.csv': 'text', '.txt': 'text', '.tsv': 'text', '.dat': 'text', '.tab': 'text',
    '.parquet': 'parquet', '.parq': 'parquet',
    '.orc': 'orc',
    '.json': 'json', '.jsonl': 'json', '.ndjson': 'json',
    '.avro': 'avro',
    '.arrow': 'arrow', '.feather': 'arrow', '.ipc': 'arrow',
    '.rdd': 'rdd', '.pkl': 'rdd', '.pickle': 'rdd',
    '.xlsx': 'excel', '.xls': 'excel',
}
_OUTPUT_FORMATS = ('csv', 'tsv', 'txt', 'json', 'parquet', 'orc', 'avro', 'arrow', 'feather', 'rdd', 'pickle', 'xlsx')
_ITEMS_NAMES = ('items', 'Items', 'transactions', 'Transactions', 'transaction', 'Transaction')
_ITEM_NAMES = ('item', 'Item')


def _isRemote(path):
    return '://' in path and not path.startswith('file://')


def _localPath(path):
    return path[len('file://'):] if path.startswith('file://') else path


def _extensionFormat(name):
    """Format implied by the extension of a file or directory name (compression suffixes ignored), or None."""
    base = _os.path.basename(name.rstrip('/')).lower()
    for c in _COMPRESSION_SUFFIXES:
        if base.endswith(c):
            base = base[:-len(c)]
            break
    return _INPUT_EXTENSIONS.get(_os.path.splitext(base)[1])


def _detectInputFormat(path):
    """
    Detects the input format from the extension of the path. For a local directory without a known extension, the
    names of its part files decide, and part files without an extension are a saveAsPickleFile output when they start
    with the SequenceFile magic number, else text. Raises ValueError for an unknown extension.
    """
    fmt = _extensionFormat(path)
    if fmt is not None:
        return fmt
    local = _localPath(path)
    if not _isRemote(path) and _os.path.isdir(local):
        parts = sorted(f for f in _os.listdir(local) if not f.startswith(('.', '_')))
        for f in parts:
            fmt = _extensionFormat(f)
            if fmt is not None:
                return fmt
        for f in parts:
            full = _os.path.join(local, f)
            if _os.path.isfile(full) and _os.path.getsize(full) > 0:
                with open(full, 'rb') as fh:
                    return 'rdd' if fh.read(3) == b'SEQ' else 'text'
        return 'text'
    raise ValueError("Cannot detect the format of '%s' from its extension. Supported extensions: %s"
                     % (path, ', '.join(sorted(_INPUT_EXTENSIONS))))


def _listFiles(path, suffixes=None):
    """Data files of a local path (a file, a directory of part files or a glob pattern)."""
    import glob as _glob
    local = _localPath(path)
    if _os.path.isdir(local):
        files = [_os.path.join(local, f) for f in sorted(_os.listdir(local)) if not f.startswith(('.', '_'))]
    else:
        files = sorted(_glob.glob(local)) or [local]
    if suffixes:
        files = [f for f in files if f.lower().endswith(suffixes)] or files
    return [f for f in files if _os.path.isfile(f)]


def _cleanItems(items):
    """Strips the items, drops empty ones and duplicates (first occurrence kept)."""
    out = []
    for i in items:
        if i is None:
            continue
        s = str(i).strip()
        if s:
            out.append(s)
    return list(dict.fromkeys(out))


def _layout(columns, listColumns):
    """
    Chooses the layout of a table from its column names. listColumns: names of columns that hold lists.
    Returns (mode, itemColumns, idColumn) with mode 'list', 'string', 'long' or 'wide'.
    """
    columns = list(columns)
    if not columns:
        raise ValueError("A transactional database needs at least one item column")
    named = next((c for c in _ITEMS_NAMES if c in columns), None)
    if named is not None:
        return ('list' if named in listColumns else 'string'), [named], None
    single = next((c for c in _ITEM_NAMES if c in columns), None)
    if single is not None:
        rest = [c for c in columns if c != single]
        if not rest:
            raise ValueError("The long layout needs a transaction-id column besides the item column")
        tid = next((c for c in _ID_NAMES if c in rest), rest[0])
        return 'long', [single], tid
    if len(columns) == 1:
        return ('list' if columns[0] in listColumns else 'string'), columns, None
    if len(listColumns) == 1:                       # e.g. (ts, [items]) of a temporal database: the list is used
        return 'list', list(listColumns), None
    return 'wide', [c for c in columns if c not in ('tid', 'TID', 'id', 'ID')], None


def _rowToItems(values, mode, sep):
    """Distinct items of one row of a table in list, string or wide layout; None for a row without items."""
    if mode == 'list':
        items = values[0] if values[0] is not None else []
        if isinstance(items, str):
            items = items.split(sep)
    elif mode == 'string':
        items = str(values[0]).split(sep) if values[0] is not None else []
    else:                                                        # wide
        items = values
    items = _cleanItems(items)
    return items


def _rowsToTransactions(rdd, mode):
    """Turns an RDD of rows into transactions; in the long layout the rows are (id, item) pairs grouped by id."""
    if mode == 'long':
        return (rdd.filter(lambda r: r[0] is not None and r[1] is not None and str(r[1]).strip())
                .map(lambda r: (r[0], str(r[1]).strip()))
                .groupByKey().map(lambda kv: list(dict.fromkeys(kv[1]))))
    return rdd.filter(lambda r: r is not None)


def _sparkDataFrameToTransactions(df, sep):
    from pyspark.sql.types import ArrayType
    listCols = {f.name for f in df.schema.fields if isinstance(f.dataType, ArrayType)}
    mode, cols, tid = _layout(df.columns, listCols)
    if mode == 'long':
        return _rowsToTransactions(df.select(tid, cols[0]).rdd.map(lambda r: (r[0], r[1])), mode)
    return _rowsToTransactions(df.select(*cols).rdd.map(lambda r: _rowToItems(list(r), mode, sep)), mode)


def _pandasRows(df, sep):
    """Rows of a pandas DataFrame ((id, item) pairs in the long layout, else transactions), and the layout."""
    df = df.rename(columns={c: str(c) for c in df.columns})
    listCols = {c for c in df.columns if df[c].map(lambda v: isinstance(v, (list, tuple)) or
                                                   (hasattr(v, 'tolist') and not _pd.api.types.is_scalar(v))).any()}
    mode, cols, tid = _layout(list(df.columns), listCols)
    if mode == 'long':
        return [(t, v) for t, v in zip(df[tid].tolist(), df[cols[0]].tolist())
                if t is not None and not _pd.isna(t) and v is not None and not _pd.isna(v)], mode
    vals = [df[c].tolist() for c in cols]
    rows = []
    for k in range(len(df)):
        row = []
        for v in vals:
            x = v[k]
            if hasattr(x, 'tolist') and not isinstance(x, str):
                x = x.tolist()
            if not isinstance(x, (list, tuple)) and x is not None and _pd.isna(x):
                x = None
            row.append(x)
        r = _rowToItems(row, mode, sep)
        if r is not None:
            rows.append(r)
    return rows, mode


def _isListType(t):
    import pyarrow as _pa
    return _pa.types.is_list(t) or _pa.types.is_large_list(t)


def _arrowTableRows(table, sep):
    """Rows of a pyarrow Table: (id, item) pairs for the long layout, else transactions."""
    mode, cols, tid = _layout(table.column_names, {f.name for f in table.schema if _isListType(f.type)})
    if mode == 'long':
        return list(zip(table.column(tid).to_pylist(), table.column(cols[0]).to_pylist()))
    vals = [table.column(c).to_pylist() for c in cols]
    return [_rowToItems([v[k] for v in vals], mode, sep) for k in range(table.num_rows)]


def _arrowLayoutIsLong(schema):
    return _layout(schema.names, {f.name for f in schema if _isListType(f.type)})[0] == 'long'


def _readArrowTask(task, sep):
    """Executor side: rows of one record batch (or of a whole stream / Feather v1 file) of an Arrow file."""
    import pyarrow as _pa
    import pyarrow.ipc as _ipc
    path, index = task
    if index is None:
        try:
            with _pa.memory_map(path) as src:
                table = _ipc.open_stream(src).read_all()
        except Exception:
            import pyarrow.feather as _feather
            table = _feather.read_table(path)
    else:
        with _pa.memory_map(path) as src:
            table = _pa.Table.from_batches([_ipc.open_file(src).get_batch(index)])
    return _arrowTableRows(table, sep)


def _avroSchemaLayout(schema):
    names = [f['name'] for f in schema['fields']]
    lists = {f['name'] for f in schema['fields']
             if any(isinstance(t, dict) and t.get('type') == 'array'
                    for t in (f['type'] if isinstance(f['type'], list) else [f['type']]))}
    return _layout(names, lists)


def _readAvroFile(path, sep):
    """Executor side: rows of one Avro file (fastavro)."""
    import fastavro as _fastavro
    with open(path, 'rb') as fh:
        reader = _fastavro.reader(fh)
        mode, cols, tid = _avroSchemaLayout(reader.writer_schema)
        rows = []
        for rec in reader:
            if mode == 'long':
                rows.append((rec.get(tid), rec.get(cols[0])))
            else:
                rows.append(_rowToItems([rec.get(c) for c in cols], mode, sep))
    return rows


def _avroLayoutIsLong(path):
    import fastavro as _fastavro
    with open(path, 'rb') as fh:
        return _avroSchemaLayout(_fastavro.reader(fh).writer_schema)[0] == 'long'


def _pythonObjectToTransactions(obj, sep):
    """Elements of an RDD or of a pickle file: text lines, lists of items or CSR blocks."""
    if obj is None:
        return []
    if isinstance(obj, str):
        r = _parseLine(obj, sep)
        return [r] if r is not None else []
    if isinstance(obj, dict) and {'offsets', 'items'} <= set(obj):
        off, items = list(obj['offsets']), list(obj['items'])
        out = []
        for j in range(len(off) - 1):
            r = _rowToItems([items[off[j]:off[j + 1]]], 'list', sep)
            if r is not None:
                out.append(r)
        return out
    if isinstance(obj, (list, tuple)):
        r = _rowToItems([list(obj)], 'list', sep)
        return [r] if r is not None else []
    raise ValueError("Unsupported RDD element %r: expected a text line, a list of items or a CSR block" % (obj,))


def _patternRows(patterns):
    """[(items list, support)] of a {pattern string: support} dict."""
    return [(p.split('\t'), s) for p, s in patterns.items()]


def _parsePatternLine(line):
    pattern, sup = line.rsplit(':', 1)
    return pattern.split('\t'), _number(sup)



# ======================================================================================================================
# Memory statistics of the whole algorithm: the driver's Python process, the JVMs and the Python workers.
#
# getMemoryUSS/getMemoryRSS measure only the driver's Python process. The mining runs in the executors (JVM) and in
# their Python worker processes, so getMemoryStatistics() also reports:
#   - per executor, the peak RSS of its JVM, of its Python workers and of other child processes, and the peak JVM heap
#     and off-heap memory, taken from Spark's stage-level executor metrics of the jobs of this run only (every run
#     sets its own job group), through Spark's REST API. The RSS values need
#     spark.executor.processTreeMetrics.enabled=true (Linux), which _getSparkContext sets unless the SparkContext
#     already exists; spark.executor.metrics.pollingInterval (default here 100ms) sets how often they are sampled;
#   - the peak of the summed RSS of the driver's process tree (driver Python process, its JVM and, in local and
#     local-cluster mode, every executor and Python worker), sampled every 100 ms during mine(). In local mode this is
#     the simultaneous peak of the whole algorithm.
# ======================================================================================================================

class _ProcessTreeSampler:
    """Samples, in a background thread, the RSS of this process and of the sum over its process tree."""

    def __init__(self, interval=0.1):
        import threading as _threading
        self._interval = interval
        self._stop = _threading.Event()
        self._thread = _threading.Thread(target=self._run, daemon=True)
        self.peakSelf = 0
        self.peakTree = 0
        self.peakTreeProcesses = 0
        self.peakChildren = 0                     # direct children only: the driver JVM (py4j gateway)
        self.samples = 0

    def _sample(self):
        me = _psutil.Process(_os.getpid())
        own = me.memory_info().rss
        tree, n, direct = own, 1, 0
        children = {c.pid for c in me.children(recursive=False)}
        for c in me.children(recursive=True):
            try:
                r = c.memory_info().rss
                tree += r
                n += 1
                if c.pid in children:
                    direct += r
            except (_psutil.NoSuchProcess, _psutil.AccessDenied):
                pass
        self.peakSelf = max(self.peakSelf, own)
        self.peakChildren = max(self.peakChildren, direct)
        if tree > self.peakTree:
            self.peakTree, self.peakTreeProcesses = tree, n
        self.samples += 1

    def _run(self):
        while not self._stop.is_set():
            try:
                self._sample()
            except Exception:
                pass
            self._stop.wait(self._interval)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join()
        try:
            self._sample()
        except Exception:
            pass


def _sparkRestGet(sc, path):
    """GET <Spark UI>/api/v1/applications/<appId>/<path>, bypassing any HTTP proxy of the environment."""
    import json as _json
    import urllib.request as _ur
    url = sc.uiWebUrl.rstrip('/') + '/api/v1/applications/%s/%s' % (sc.applicationId, path)
    with _ur.build_opener(_ur.ProxyHandler({})).open(url, timeout=10) as fh:
        return _json.load(fh)


_MEM_FIELDS = (('jvmRSS', 'ProcessTreeJVMRSSMemory'), ('pythonRSS', 'ProcessTreePythonRSSMemory'),
               ('otherRSS', 'ProcessTreeOtherRSSMemory'), ('jvmHeap', 'JVMHeapMemory'),
               ('jvmOffHeap', 'JVMOffHeapMemory'))


def _collectMemoryStatistics(sc, group, sampler, waitSeconds=10.0):
    """
    Memory statistics of one run (see the comment above). Values are bytes.
    :param group: job group of the run
    :param sampler: the stopped _ProcessTreeSampler of the run
    """
    stats = {
        'driverPythonPeakRSS': sampler.peakSelf if sampler else None,
        'driverProcessTreePeakRSS': sampler.peakTree if sampler else None,
        'driverProcessTreeProcesses': sampler.peakTreeProcesses if sampler else None,
        'executors': {},
        'executorsPeakRSS': None,
        'driverJVMPeakRSS': None,
        'totalPeakRSS': None,
        'stages': 0,
        'notes': [],
    }
    conf = sc.getConf()
    if conf.get('spark.executor.processTreeMetrics.enabled', 'false').lower() != 'true':
        stats['notes'].append('spark.executor.processTreeMetrics.enabled was not set when the SparkContext was '
                              'created: the RSS of the JVMs and Python workers is not measured (only JVM heap)')
    if not sc.uiWebUrl:
        stats['notes'].append('the Spark UI is disabled (spark.ui.enabled=false): executor metrics are unavailable')
        return stats
    try:
        deadline = _time.time() + waitSeconds
        while True:
            jobs = [j for j in _sparkRestGet(sc, 'jobs') if j.get('jobGroup') == group]
            stageIds = sorted({s for j in jobs for s in j.get('stageIds', [])})
            attempts = []
            for sid in stageIds:
                try:
                    attempts += _sparkRestGet(sc, 'stages/%d' % sid)
                except Exception:                         # a skipped stage has no data
                    pass
            pending = [a for a in attempts if a.get('status') in ('ACTIVE', 'PENDING')]
            if not pending or _time.time() > deadline:
                break
            _time.sleep(0.2)
        per = {}
        for a in attempts:
            for ex, summ in (a.get('executorSummary') or {}).items():
                pm = summ.get('peakMemoryMetrics') or {}
                cur = per.setdefault(ex, {k: 0 for k, _ in _MEM_FIELDS})
                for k, m in _MEM_FIELDS:
                    cur[k] = max(cur[k], int(pm.get(m, 0) or 0))
        stats['stages'] = len(attempts)
        for ex, v in per.items():
            v['totalRSS'] = v['jvmRSS'] + v['pythonRSS'] + v['otherRSS']
        stats['executors'] = per
        stats['executorsPeakRSS'] = sum(v['totalRSS'] for v in per.values())
        if 'driver' not in per and sampler is not None:   # cluster modes: the driver JVM runs no tasks
            stats['driverJVMPeakRSS'] = sampler.peakChildren
        local = (conf.get('spark.master', '') or '').startswith('local')
        if stats['executorsPeakRSS'] > 0:
            stats['totalPeakRSS'] = ((stats['driverPythonPeakRSS'] or 0) + stats['executorsPeakRSS'] +
                                     (stats['driverJVMPeakRSS'] or 0))
            if len(per) > 1:
                stats['notes'].append('totalPeakRSS adds the peaks of the executors, which need not occur at the '
                                      'same time: it is an upper bound of the simultaneous peak')
        elif local and sampler is not None:
            stats['totalPeakRSS'] = sampler.peakTree
            stats['notes'].append('no executor RSS from Spark: totalPeakRSS is the sampled peak of the driver\'s '
                                  'process tree, which holds every process of the algorithm in local mode')
        else:
            stats['notes'].append('no executor RSS from Spark: totalPeakRSS is unknown on this cluster')
    except Exception as e:                                # the statistics must never break a finished run
        stats['notes'].append('executor metrics could not be read: %s' % e)
    return stats


# ======================================================================================================================

class _NetworkRecorder:
    """Driver-side record of one run: sizes of the broadcast variables and counters of the network interfaces."""

    def __init__(self, sc):
        self.sc = sc
        self.appId = sc.applicationId
        self.broadcastSizes = []
        self._original = sc.broadcast
        self._before = self._counters()
        self.hostSent = self.hostReceived = None
        sc.broadcast = self._broadcast            # shadows the method of this SparkContext until stop()

    @staticmethod
    def _counters():
        try:
            c = [v for k, v in _psutil.net_io_counters(pernic=True).items() if k != 'lo']
            return sum(v.bytes_sent for v in c), sum(v.bytes_recv for v in c)
        except Exception:
            return None

    def _broadcast(self, value):
        b = self._original(value)
        try:
            self.broadcastSizes.append(_os.path.getsize(b._path))
        except Exception:
            self.broadcastSizes.append(None)
        return b

    def stop(self):
        self.sc.__dict__.pop('broadcast', None)
        after = self._counters()
        if self._before and after:
            self.hostSent, self.hostReceived = after[0] - self._before[0], after[1] - self._before[1]


def _collectNetworkStatistics(group, recorder, startTime, runtime, stageTimes, waitSeconds=10.0):
    """
    Network statistics of one run (see the comment above and getNetworkStatistics).
    :param group: job group of the run
    :param recorder: the stopped _NetworkRecorder of the run
    :param startTime, runtime: start (epoch seconds) and duration (seconds) of the run
    :param stageTimes: {phase: seconds} of the consecutive phases, in their order of execution
    """
    import calendar as _calendar
    stats = {'networkBytes': None, 'averageBandwidth': None, 'shuffleRemoteBytes': None, 'shuffleLocalBytes': None,
             'shuffleWriteBytes': None, 'resultBytes': None, 'broadcastBytes': None, 'shuffleFetchWaitSeconds': None,
             'executors': None, 'hosts': None, 'phases': {}, 'driverHostSentBytes': recorder.hostSent,
             'driverHostReceivedBytes': recorder.hostReceived, 'runtime': runtime, 'notes': []}
    sc = recorder.sc
    if sc._jsc is None or sc.applicationId != recorder.appId:
        stats['notes'].append('the SparkContext of the run was stopped: call getNetworkStatistics() before sc.stop()')
        return stats
    if not sc.uiWebUrl:
        stats['notes'].append('the Spark UI is disabled (spark.ui.enabled=false): network metrics are unavailable')
        return stats
    try:
        deadline = _time.time() + waitSeconds
        while True:                                       # the metrics of the last stage arrive asynchronously
            jobs = sorted((j for j in _sparkRestGet(sc, 'jobs') if j.get('jobGroup') == group),
                          key=lambda j: j['jobId'])
            if (jobs and all(j.get('status') != 'RUNNING' for j in jobs)) or _time.time() > deadline:
                break
            _time.sleep(0.2)
        if not jobs:
            stats['notes'].append('Spark no longer holds the jobs of this run (spark.ui.retainedJobs): call '
                                  'getNetworkStatistics() directly after mine()')
            return stats
        ends, t = [], startTime                           # phase -> time at which it ended
        for phase, seconds in stageTimes.items():
            if phase != 'pilot':                          # the pilot is a part of the planning phase
                t += seconds
                ends.append((phase, seconds, t))

        def phaseOf(job):
            text = (job.get('submissionTime') or '').replace('GMT', '')
            if not text:
                return 'other'
            day, _, ms = text.partition('.')
            at = _calendar.timegm(_time.strptime(day, '%Y-%m-%dT%H:%M:%S')) + float('0.' + (ms or '0')) + 0.001
            return next((p for p, _, end in ends if at <= end), 'other')

        fields = (('shuffleRemoteBytes', 'shuffleRemoteBytesRead'), ('shuffleLocalBytes', 'shuffleLocalBytesRead'),
                  ('shuffleWriteBytes', 'shuffleWriteBytes'), ('resultBytes', 'resultSize'))
        total, wait, seen, executorIds, missing = {k: 0 for k, _ in fields}, 0, set(), set(), 0
        for j in jobs:
            o = stats['phases'].setdefault(phaseOf(j), {k: 0 for k, _ in fields})
            found = 0
            for sid in j.get('stageIds', []):
                try:
                    attempts = _sparkRestGet(sc, 'stages/%d' % sid)
                except Exception:                         # a skipped stage has no data
                    continue
                found += sum(1 for a in attempts if a.get('status') in ('COMPLETE', 'FAILED'))
                if sid in seen:
                    continue
                seen.add(sid)
                for a in attempts:                        # repeated attempts load the network again
                    executorIds |= set(a.get('executorSummary') or {})
                    wait += int(a.get('shuffleFetchWaitTime', 0) or 0)
                    for k, m in fields:
                        v = int(a.get(m, 0) or 0)
                        o[k] += v
                        total[k] += v
            missing += max(0, int(j.get('numCompletedStages', 0) or 0) - found)
        if missing:
            stats['notes'].append('%d completed stages are no longer held by Spark (spark.ui.retainedStages): the '
                                  'values are too small' % missing)
        stats.update(total)
        stats['shuffleFetchWaitSeconds'] = wait / 1000.0
        hostOf = {e['id']: e['hostPort'].rsplit(':', 1)[0] for e in _sparkRestGet(sc, 'allexecutors')}
        driverHost = hostOf.get('driver')
        hosts = {hostOf.get(e) for e in executorIds}
        stats['executors'], stats['hosts'] = len(executorIds), len(hosts)
        remote = [e for e in executorIds if e != 'driver' and hostOf.get(e) != driverHost]
        if None in recorder.broadcastSizes:
            stats['notes'].append('the size of some broadcast variables is unknown: they are not counted')
        stats['broadcastBytes'] = sum(b for b in recorder.broadcastSizes if b) * len(remote)
        toDriver = total['resultBytes'] if remote else 0
        if not remote:
            stats['notes'].append('all executors run on the machine of the driver: results and broadcasts do not '
                                  'use the network')
        elif len(remote) < len(executorIds):
            stats['notes'].append('some executors run on the machine of the driver: resultBytes is an upper estimate '
                                  'of the bytes sent over the network')
        stats['networkBytes'] = total['shuffleRemoteBytes'] + toDriver + stats['broadcastBytes']
        stats['averageBandwidth'] = stats['networkBytes'] / runtime if runtime > 0 else None
        for phase, seconds, _ in ends:
            if phase in stats['phases']:
                o = stats['phases'][phase]
                o['seconds'] = seconds
                o['averageShuffleBandwidth'] = o['shuffleRemoteBytes'] / seconds if seconds > 0 else None
    except Exception as e:                                # the statistics must never break a finished run
        stats['networkBytes'] = stats['averageBandwidth'] = None
        stats['notes'].append('network metrics could not be read: %r' % e)
    return stats


def _networkReport(s):
    """One line for printResults."""
    if s.get('networkBytes') is None:
        return "Network load: not available (%s)" % '; '.join(s.get('notes') or ['no data'])
    if not s['networkBytes'] and s['notes']:
        return "Network load: 0 MB (%s)" % '; '.join(s['notes'])
    return ("Network load: %.3f MB (shuffle between machines %.3f, results to the driver %.3f, broadcasts at most "
            "%.3f), average bandwidth: %.3f MB/s = %.2f Mbit/s"
            % (s['networkBytes'] / 1e6, s['shuffleRemoteBytes'] / 1e6, s['resultBytes'] / 1e6,
               s['broadcastBytes'] / 1e6, s['averageBandwidth'] / 1e6, s['averageBandwidth'] * 8 / 1e6))



def _workersCanImport(sc, moduleName):
    """
    Asks the workers whether they can import the module. The probe is a nested function, which is sent to the workers
    by value, so it runs on a worker that has no PAMI at all.
    """
    def probe(_):
        import importlib
        try:
            importlib.import_module(moduleName)
            return True
        except Exception:
            return False
    try:
        slices = max(2, int(getattr(sc, 'defaultParallelism', 2) or 2))
        return all(sc.parallelize(range(slices), slices).map(probe).collect())
    except Exception:
        return False


def _shipPackageModule(sc, moduleName, path):
    """
    Ships this module to the workers when it is imported from a package, e.g. as PAMI.frequentPattern.pyspark.ADFPGrowth:
    the functions that Spark pickles refer to the module by its package path, so a worker must import it under that
    path. The module and the __init__.py of its parent packages are shipped in a small archive. Each shipped __init__.py
    extends its __path__, so that a worker with another copy of the package on its path still finds the other modules.
    """
    import tempfile as _tempfile
    import zipfile as _zipfile
    parts = moduleName.split('.')
    root = path
    for _ in parts:
        root = _os.path.dirname(root)                    # the directory that holds the top-level package
    archive = _os.path.join(_tempfile.mkdtemp(prefix='adfp-spark-'), 'adfpGrowthModule.zip')
    with _zipfile.ZipFile(archive, 'w') as z:
        for k in range(1, len(parts)):
            name = '/'.join(parts[:k]) + '/__init__.py'
            source = ''
            if _os.path.isfile(_os.path.join(root, name)):
                with open(_os.path.join(root, name), encoding='utf-8-sig') as fh:
                    source = fh.read()
            z.writestr(name, source + "\n__path__ = __import__('pkgutil').extend_path(__path__, __name__)\n")
        z.write(path, '/'.join(parts) + '.py')
        held = {'/'.join(parts[:k]) + '/__init__.py' for k in range(1, len(parts))} | {'/'.join(parts) + '.py'}
        for source in sorted({m.__file__ for k, m in list(_sys.modules.items()) if k.split('.')[0] == 'PAMI' and
                      (getattr(m, '__file__', None) or '').endswith('.py')}):
            name = _os.path.relpath(source, root).replace(_os.sep, '/')
            if name not in held:
                z.write(source, name)
    sc.addPyFile(archive)

@_deprecatedAttributes(keepCandidates='_keepCandidates')
class ADFPGrowth(_frequentPatterns):
    r"""Frequent pattern mining with adaptive distributed FP-growth on Apache Spark (ADFPGrowth).

    ADFPGrowth (Adaptive Distributed Frequent Pattern-growth) discovers the complete set of frequent patterns in
    a transactional database on an Apache Spark cluster with FP-growth [1]_. Like parallel FP-growth (PFP) [2]_
    it divides the items into independent work units, each mined with a local FP-tree; unlike PFP, it plans the
    units before any tree is built from an output-aware cost model and from memory estimates, prunes the records
    sent to a unit with a scan of item pairs, and re-plans the units that run out of memory. It is a superset of
    :class:`parallelFPGrowth`, with the optional features of current Spark (SQL item scan, Arrow batches,
    adaptive execution, stage-level scheduling and work splitting at run time).

    Parameters
    ----------
    iFile : str, os.PathLike, pandas.DataFrame, pyspark.sql.DataFrame or pyspark.RDD
        Input transactional database. The format of a file is detected from its extension: text (.csv, .tsv, .txt,
        .dat, also compressed, or a directory; one transaction per line, items separated by ``sep``), .parquet,
        .orc, .json, .jsonl, .avro, .arrow / .feather, .xlsx and .rdd / .pickle. Local files, URLs and files of HDFS
        and object stores (s3a://, abfss://, gs://, ...) are read. A pandas data frame (in the layouts of the other
        PAMI miners, e.g. a column ``Transactions`` of lists), a Spark data frame or an RDD of transactions is
        accepted as it is.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float is a proportion of the number of
        transactions (multiplied by the number of transactions and not rounded). A str is read as a float if it
        contains a decimal point and as an int otherwise.
    numWorkers : int, default=1
        Number of workers (cores): the default of ``numGroups`` and ``numPartitions``, and the number of local cores
        when no Spark master is configured.
    sep : str, default='\t'
        Separator of the items in a line of a text file.
    distribution : {'lpt', 'contiguous', 'graph', 'modulo'}, default='lpt'
        Rule that assigns the items to groups: longest-processing-time-first (LPT) packing into groups of equal
        estimated cost, cost-balanced rank ranges (fewer replicated records), co-occurrence-aware partitioning, or
        rank modulo the number of groups.
    numGroups : int or None, default=None
        Number of item groups; None means ``numWorkers``. A larger value gives smaller work units.
    heavyFactor : float or None, default=1.0
        An item is split into sub-units when its estimated cost exceeds ``heavyFactor`` times the average cost of a
        group; None or 0 turns splitting off.
    maxSubSplits : int or None, default=None
        Largest number of sub-units of a split item; None means 4 * ``numWorkers``.
    costSampleFraction : float, default=1.0
        Share of the transactions from which the costs of the items are estimated.
    scheduling : {'lpt', 'hash'}, default='lpt'
        Placement of the work units on the Spark partitions: LPT by a custom partitioner, or Spark's hash placement.
    numPartitions : int or None, default=None
        Number of Spark partitions of the mining stage; None means ``numWorkers``.
    seed : int, default=42
        Seed of the samples (cost model, pilot mining, graph distribution).
    aggregatePrefixes : bool, default=False
        If True, equal prefixes of a partition are merged into one weighted record before the shuffle.
    costFeedback : dict, str or None, default=None
        Measured seconds of the items of an earlier run: the dict returned by ``getItemTimes()``, or the name of the
        JSON file written by ``saveItemTimes()``; they correct the cost model.
    pilotFraction : float, default=0.0
        Share of the transactions that is mined first to measure the items; 0 means no pilot run.
    pilotBudget : float, default=1.0
        Seconds that a work unit of the pilot run may use.
    graphSample : int, default=20000
        Number of transactions sampled for ``distribution='graph'``.
    graphBalance : float, default=0.05
        Share by which a group of ``distribution='graph'`` may exceed the average cost.
    outputDir : str or None, default=None
        Directory in which the executors write the patterns (one sub-directory per mining round, lines
        ``item1<tab>item2:support``) instead of collecting them on the driver; :meth:`getPatterns` then reads them
        back on request. The output of an earlier run in this
        directory is deleted; a directory that holds other files is refused with a ``ValueError``.
    unitVolumeBudget : int, 'auto' or None, default='auto'
        Largest input (prefix items plus counts) of a work unit; larger units are refined before mining. 'auto'
        derives it from the memory limit of a Python worker (``spark.executor.pyspark.memory`` divided by the cores
        of an executor) divided by ``bytesPerItem``, and means no limit when that setting is absent.
    maxUnitNodes : int or None, default=None
        Node budget of one work unit (tree and conditional trees). A unit that exceeds it, or that raises
        MemoryError, stops; its completed items are kept and the remaining work is re-planned with finer units (at
        most ``maxRetries`` rounds).
    maxRetries : int, default=3
        Largest number of re-planning rounds.
    maxRefinements : int, default=8
        Largest number of passes of memory-aware planning.
    costModel : {'output_aware', 'cpb'}, default='output_aware'
        Cost of an item: the volume of its conditional pattern base weighted by its pair potential, or the volume
        only.
    outputWeight : float, default=0.5
        Weight of the normalised pair potential in the output-aware cost.
    pairPruning : bool, default=True
        Pair scan and pair-pruned work-unit records. One pass counts the supports of the pairs of frequent items
        (exactly when the number of items squared is at most ``pairBuckets``, in hash buckets otherwise); a
        transaction then sends to a work unit only the items that may be frequent together with an item of the unit.
    fpArray : bool, default=True
        Use FP-arrays in the mining kernel: the supports of the item pairs of a conditional pattern base are counted
        before its tree is built, so that the tree holds only items with a frequent pair.
    pairBuckets : int, default=4194304
        Number of cells (2**22) of the pair scan.
    maxPairItems : int, default=20000
        Pair pruning is switched off when there are more frequent items (the neighbour masks need numItems**2 / 16
        bytes on every executor).
    arrayFactor : float, default=64.0
        An FP-array is computed for a conditional pattern base only if its item pairs are at most ``arrayFactor``
        times its items.
    arrayMinWork : int, default=2000
        An FP-array is computed only if the conditional pattern base has at least this many item pairs.
    arrayMaxItems : int, default=2048
        An FP-array is computed only if the conditional pattern base has at most this many items.
    arrayProbe : int, default=256
        A work unit stops computing FP-arrays once at least ``arrayProbe`` items have entered its arrays and more
        than ``arrayKeepLimit`` of them remained.
    arrayKeepLimit : float, default=0.75
        See ``arrayProbe``.
    pairPruneGain : float, default=0.2
        The records are pruned only if pruning removes at least this share of the volume of the conditional pattern
        bases; otherwise plain prefixes are sent.
    timeout : float, bool or None, default=2700.0
        Time limit of :meth:`mine` in seconds. When the run has not finished, its Spark jobs are cancelled and
        TimeoutError is raised. False, None or 0 disables the limit, and True means 2700 seconds. When the argument
        is not given and the environment variable ``PAMI_MINING_TIMEOUT`` is set, its value (seconds, or ``none``)
        is the default.
    sqlItemScan : bool, default=False
        Run the item scan in Spark SQL (whole-stage code generation, map-side combine).
    arrowScans : bool, default=False
        Columnar pair scan and cost pass on Arrow batches (``mapInArrow``); requires ``pyarrow``.
    arrowShuffle : bool, default=False
        Force the Arrow record path: the records are shuffled and sorted by the JVM and mined as Arrow batches; same
        as ``recordPath='arrow'``.
    adaptiveExecution : bool or None, default=None
        Value of ``spark.sql.adaptive.enabled`` for the SQL parts; None keeps Spark's setting.
    arrowBatchSize : int or None, default=None
        Rows per Arrow batch (``spark.sql.execution.arrow.maxRecordsPerBatch``); None keeps Spark's.
    arrowBatchCells : int, default=1048576
        Largest number of prefix items per record batch sent to the JVM.
    dynamicAllocation : bool, default=False
        Dynamic allocation with shuffle tracking (only for a SparkContext that :meth:`mine` starts).
    retryResources : dict or None, default=None
        Resource profile of the retry rounds (stage-level scheduling), with the keys ``taskCpus`` and, with dynamic
        allocation, ``cores``, ``memory``, ``memoryOverhead`` and ``pysparkMemory``; ignored in local mode.
    escalation : {'stuck', 'first'}, default='stuck'
        With a retry profile: 'stuck' refines the failed units and repeats them unchanged on larger executors only
        when one cannot be refined; 'first' repeats them on larger executors first.
    recordPath : {'auto', 'rdd', 'arrow'}, default='auto'
        Record path of the mining stage. 'auto' chooses the Arrow path when the record volume per partition exceeds
        ``arrowVolumeFactor`` times the unit budget, and the RDD path otherwise.
    bytesPerItem : float, default=190.0
        Bytes of Python memory per prefix item, used to derive the 'auto' ``unitVolumeBudget``.
    arrowVolumeFactor : float, default=2.0
        Threshold of the 'auto' record path, in units of the budget.
    splitIdle : float or None, default=None
        Work splitting at run time (None: off). Once this share of the partitions of a round has finished after *s*
        seconds and others still run after max(``splitMinSeconds``, (1 + ``splitPatience``) * *s*) seconds, the
        running units hand over their unmined conditional pattern bases, which are balanced with LPT and mined in a
        further round.
    splitPatience : float, default=0.25
        See ``splitIdle``.
    splitMinSeconds : float, default=1.5
        See ``splitIdle``.
    splitInterval : float, default=0.2
        Seconds between two questions of a running partition to the driver.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the driver process during :meth:`mine`, in mebibytes; None disables the limit.
        When it is exceeded, the Spark jobs of the run are cancelled and MemoryError is raised. The memory of the
        workers is bounded with ``maxUnitNodes`` or ``unitVolumeBudget``.
    keepCandidates : bool, default=False
        Keep the candidates tested by :meth:`mine`, so that :meth:`getCandidatePatterns` can return them; their
        number, :meth:`getNumberOfCandidates`, is counted in either case. The candidates travel from the executors
        to the driver, so keeping them costs memory and network traffic in large runs.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("ADFPGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``numWorkers``: an int of at least 1 (workers).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``numGroups``: None or an int of at least 1 (item groups; None means numWorkers).
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).
       - ``distribution``, ``heavyFactor``, ``maxSubSplits``, ``costSampleFraction``, ``scheduling``,
         ``numPartitions``, ``seed``, ``aggregatePrefixes``, ``costFeedback``, ``pilotFraction``, ``pilotBudget``,
         ``graphSample``, ``graphBalance``, ``outputDir``, ``unitVolumeBudget``, ``maxUnitNodes``, ``maxRetries``,
         ``maxRefinements``, ``costModel``, ``outputWeight``, ``pairPruning``, ``fpArray``, ``pairBuckets``,
         ``maxPairItems``, ``arrayFactor``, ``arrayMinWork``, ``arrayMaxItems``, ``arrayProbe``, ``arrayKeepLimit``,
         ``pairPruneGain``, ``sqlItemScan``, ``arrowScans``, ``arrowShuffle``, ``adaptiveExecution``,
         ``arrowBatchSize``, ``arrowBatchCells``, ``dynamicAllocation``, ``retryResources``, ``escalation``,
         ``recordPath``, ``bytesPerItem``, ``arrowVolumeFactor``, ``splitIdle``, ``splitPatience``,
         ``splitMinSeconds``, ``splitInterval``: see Parameters; these values are not checked.

       Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    parallelFPGrowth : Distributed FP-growth with the DPF-growth planning.
    parallelECLAT : Distributed ECLAT.
    PAMI.frequentPattern.basic.FPGrowth.FPGrowth : FP-growth on the CPU.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    The rank of a frequent item is its position in the list of the frequent items sorted by decreasing support
    (ties in order of name), so that rank 0 is the most frequent item; a ranked transaction lists its frequent items
    in increasing rank, and the prefix of an item :math:`x` in it is the part that ends at :math:`x`. A work unit
    is an independent task of the mining stage that owns a set of items and finds every frequent pattern whose
    least frequent item it owns. An FP-tree is a prefix tree whose root is empty and whose every other node stores
    an item and a count, and the conditional pattern base of a pattern is the multiset of the prefix paths of its
    nodes. Two frequent items :math:`x` and :math:`y` are neighbours if :math:`sup(\{x, y\}) \geq minSup`. The
    conditional-pattern-base volume of an item is the sum of the lengths of its prefixes, and its pair potential
    is :math:`\sum_T \binom{pos_T(x) + 1}{2}`, where :math:`pos_T(x)` is the position of :math:`x` in the ranked
    transaction :math:`T`. An FP-array of a conditional pattern base is the matrix of the supports of the pairs of
    its items.

    The behaviour of PFP is obtained with ``distribution='modulo'``, ``heavyFactor=None`` and
    ``scheduling='hash'``.

    A float minSup is converted to the smallest integer count that reaches the proportion, computed exactly
    from its decimal value (0.07 of 100000 transactions gives 7000).

    The keys of :meth:`getPatterns` are strings of the items joined by a tab, ordered from the least to the most
    frequent item, and the values are int supports. The names ``DFPgrowthSparkFeatures`` and
    ``FPGrowthSpark`` of the module are aliases of the class.

    The class requires ``pyspark`` (and Java). When no SparkContext is running, :meth:`mine` starts one
    in local mode, unless a master is configured (for example by ``spark-submit``). The Python of the Spark
    workers (``PYSPARK_PYTHON``) must have the same version of PAMI installed as the driver; otherwise the
    workers fail to unpickle the tasks. The SparkContext is not
    stopped at the end of :meth:`mine`, and the class needs ``pyarrow`` for the Arrow path and the columnar
    scans.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    How it works
    ------------
    ADFPGrowth partitions the search space by the least frequent item of every pattern, as PFP does, but plans the
    work units before any FP-tree is built and reduces the records that a unit receives with the supports of the
    item pairs. The algorithm has the following steps.

    1. *Support of the items.* Every Spark partition counts its items, and only (item, count) pairs are shuffled
       (in Spark SQL with ``sqlItemScan``). Since every superset of an infrequent item is infrequent, the infrequent
       items are removed, and the frequent items are ranked.
    2. *Pair scan.* With ``pairPruning`` and at most ``maxPairItems`` frequent items, one pass counts the support of
       every pair of frequent items, exactly when the square of the number of items is at most ``pairBuckets`` and
       in hash buckets otherwise, and the driver reduces the counts to one neighbour mask per item. An exact count
       matrix is also the FP-array of the top level.
    3. *Cost model and plan.* The cost of an item is one plus its conditional-pattern-base volume and, with
       ``costModel='output_aware'``, is raised by its pair potential per unit of volume, normalised by the median
       over the items and weighted by ``outputWeight``. Heavy items are split into sub-units, the other items are
       assigned to groups by ``distribution``, the units are placed on the partitions by LPT, and units whose input
       exceeds the volume budget are refined, as in :class:`parallelFPGrowth`. The pair pruning of the records is
       kept only if it removes at least ``pairPruneGain`` of the total volume.
    4. *Work-unit records.* Every ranked transaction sends to each group one record; with pair pruning, the record
       holds only the items of the group that have an earlier neighbour in the transaction, together with these
       neighbours. The records are shuffled on the RDD path or, for large volumes, as Arrow batches
       (``recordPath``).
    5. *Local FP-growth.* A unit builds its FP-tree in three parallel arrays (item, parent, count) from its sorted
       records, adds the count of a record to its last node only, and processes its items in increasing order of
       support. The support of an item is the sum of the counts of its nodes; its frequent extensions are read from
       the FP-array when one exists (``fpArray``) and are otherwise counted in the prefix paths, and the remaining
       paths form the conditional FP-tree, which is mined recursively; a conditional tree that is a single path is
       expanded without recursion. After an item is processed, its counts are pushed to the parents of its nodes.
    6. *Re-planning and work splitting.* A unit that exceeds ``maxUnitNodes`` or raises MemoryError keeps the
       patterns of its completed items, and its remaining work is planned again, possibly on larger executors
       (``retryResources``, ``escalation``); with ``splitIdle``, running units hand over their unmined conditional
       pattern bases, which are balanced by LPT and mined in a further round.
    7. *Termination.* A branch ends when a conditional pattern base has no frequent extension. The patterns are
       collected on the driver (or written to ``outputDir``), the 1-patterns are taken from the first step, and
       :meth:`getPatterns` returns them.

    *Pruning and correctness.* A pattern :math:`Z` with at least two items and the least frequent item :math:`x`
    is frequent only if every other item of :math:`Z` is a neighbour of :math:`x`, since :math:`sup(Z) \leq
    sup(\{y, x\})` for every :math:`y \in Z`. The pruned record of every transaction that contains :math:`Z`
    therefore still contains :math:`Z`, so that the local support of :math:`Z` in the unit of :math:`x` equals its
    support in the database; the supports of single items are not preserved by the pruning, which is why the
    1-patterns are reported from the first step. Since every pattern is mined only in the unit of its least
    frequent item, no pattern is produced twice and no merge step is needed. The cost model changes the plan only
    and never removes a pattern.

    *Candidates.* A candidate is a pattern whose support is computed and compared with minSup: every item of the
    item scan; every pair of frequent items of an exact pair scan; every item :math:`y` whose local support is
    counted in the conditional pattern base of a pattern :math:`P`, giving :math:`P \cup \{y\}`, except the pairs
    already tested by an exact pair scan; every pair of items of an FP-array, giving :math:`P \cup \{z, y\}`; and,
    in a sub-unit of a split item :math:`x` without an exact pair scan, the pair :math:`\{x, y\}` of every item
    :math:`y` that it owns. A conditional tree that is a single path, and a base with one frequent extension, are
    expanded without computing supports, as in :class:`PAMI.frequentPattern.basic.FPGrowth.FPGrowth`, so that the
    patterns of three or more items found in this way are not candidates. Every unit (and every handed-over base)
    returns the number of candidates of its completed work with its statistics, so that
    :meth:`getNumberOfCandidates` does not depend on ``keepCandidates``; it does depend on the plan (split items),
    on the FP-array decisions and, with ``splitIdle``, on the timing of work splitting, since a handed-over base
    is mined with fresh FP-array statistics.

    *Running example* (the database of the Examples, minSup = 3, ``numWorkers=1``). The item scan gives bread 5,
    milk 4, butter 3 and jam 1, so jam is removed and bread, milk and butter receive the ranks 0, 1 and 2. The pair
    scan gives (bread, milk) 4, (bread, butter) 3 and (milk, butter) 2, so milk and butter each have bread as their
    only neighbour. The pruned volume, 14, is two thirds of the full volume, 21, so the records are pruned; the
    output-aware costs are 1, 13.5 and 10.5, and no item is split. In the single unit, the FP-array gives butter the
    only frequent extension bread with support 3, and milk the extension bread with support 4, so (butter, bread)
    and (milk, bread) are output without building a conditional tree; together with the three frequent items of the
    first step, five frequent patterns are found. :meth:`getNumberOfCandidates` returns 7: the four items of the item
    scan and the three pairs of the pair scan. These numbers were obtained by running the scans, the plan and
    the work unit of this module on the database without Spark.

    References
    ----------
    .. [1] J. Han, J. Pei and Y. Yin, "Mining frequent patterns without candidate generation," in *Proc. ACM
       SIGMOD*, 2000, pp. 1-12. https://doi.org/10.1145/342009.335372
    .. [2] H. Li, Y. Wang, D. Zhang, M. Zhang and E. Y. Chang, "PFP: parallel FP-growth for query
       recommendation," in *Proc. ACM Conference on Recommender Systems (RecSys)*, 2008, pp. 107-114.
       https://doi.org/10.1145/1454008.1454027

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> import os, sys
    >>> os.environ["PYSPARK_PYTHON"] = sys.executable  # doctest: +SKIP
    >>> from PAMI.frequentPattern.pyspark.ADFPGrowth import ADFPGrowth  # doctest: +SKIP
    >>> miner = ADFPGrowth(db, minSup=3, numWorkers=1)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Frequent patterns were generated successfully using ADFPGrowth algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):  # doctest: +SKIP
    ...     print(tuple(pattern.split("\t")), support)
    ('bread',) 5
    ('butter',) 3
    ('butter', 'bread') 3
    ('milk',) 4
    ('milk', 'bread') 4
    >>> miner.getPatternsAsDataFrame().shape  # doctest: +SKIP
    (5, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` on ``numWorkers`` workers and writes the
    patterns to ``outputFile``; the optional ``sep`` is the separator of the items and ``outputFormat`` one
    of csv (default), tsv, txt, json, jsonl, parquet, orc, avro, arrow, feather, rdd, pickle or xlsx. The
    program can also be started with ``spark-submit``.

    .. code-block:: console

       $ python -m PAMI.frequentPattern.pyspark.ADFPGrowth inputFile outputFile minSup numWorkers [sep] [outputFormat]
    """

    def __init__(self, iFile, minSup, numWorkers=1, sep='\t', distribution='lpt', numGroups=None,
                 heavyFactor=1.0, maxSubSplits=None, costSampleFraction=1.0, scheduling='lpt', numPartitions=None,
                 seed=42, aggregatePrefixes=False, costFeedback=None, pilotFraction=0.0, pilotBudget=1.0,
                 graphSample=20000, graphBalance=0.05, outputDir=None, unitVolumeBudget='auto', maxUnitNodes=None,
                 maxRetries=3, maxRefinements=8, costModel='output_aware', outputWeight=0.5, pairPruning=True,
                 fpArray=True, pairBuckets=1 << 22, maxPairItems=20000, arrayFactor=64.0, arrayMinWork=2000,
                 arrayMaxItems=2048, arrayProbe=256, arrayKeepLimit=0.75, pairPruneGain=0.2, timeout=_UNSET,
                 sqlItemScan=False, arrowScans=False, arrowShuffle=False, adaptiveExecution=None,
                 arrowBatchSize=None, arrowBatchCells=1 << 20, dynamicAllocation=False, retryResources=None,
                 escalation='stuck', recordPath='auto', bytesPerItem=190.0, arrowVolumeFactor=2.0, splitIdle=None,
                 splitPatience=0.25, splitMinSeconds=1.5, splitInterval=0.2, memoryLimitMB=None, keepCandidates=False):
        # the arguments as the user gave them, before they are converted (see getParameters)
        self._parameters = {name: value for name, value in locals().items() if name not in ('self', '__class__')}
        super().__init__(iFile, minSup, numWorkers, sep)
        self._keepCandidates = bool(keepCandidates)
        self._numCandidates = 0
        self._candidates = None
        self._splitIdle = None if splitIdle is None else float(splitIdle)   # share of finished partitions; None: off
        self._splitPatience = float(splitPatience)
        self._splitMinSeconds = float(splitMinSeconds)
        self._splitInterval = float(splitInterval)          # seconds between two questions of one partition
        self._splitInfo = []
        self._roundTasks = []
        self._sqlItemScan = bool(sqlItemScan)
        self._arrowScans = bool(arrowScans)
        if recordPath not in ('auto', 'rdd', 'arrow'):
            raise ValueError("recordPath must be 'auto', 'rdd' or 'arrow'")
        self._recordPath = 'arrow' if arrowShuffle else recordPath
        self._arrowShuffle = self._recordPath == 'arrow'      # the record path of the current run
        self._bytesPerItem = float(bytesPerItem)
        self._arrowVolumeFactor = float(arrowVolumeFactor)
        self._pathDecision = {}
        self._adaptiveExecution = adaptiveExecution
        self._arrowBatchSize = int(arrowBatchSize) if arrowBatchSize else None
        self._arrowBatchCells = int(arrowBatchCells)
        self._dynamicAllocation = bool(dynamicAllocation)
        self._retryResources = dict(retryResources) if retryResources else None
        if escalation not in ('stuck', 'first'):
            raise ValueError("escalation must be 'stuck' or 'first'")
        self._escalation = escalation
        self._profile = None
        self._featureInfo = {}
        self._rankedFrame = self._tokens = None
        self._timeout = _timeoutSeconds(timeout)
        self._memoryLimitMB = _memoryLimit(memoryLimitMB)
        self._pairPruning = bool(pairPruning)
        self._pairBuckets = max(1, int(pairBuckets))
        self._pairPruneGain = float(pairPruneGain)
        self._maxPairItems = int(maxPairItems)
        self._arr = ((float(arrayFactor), int(arrayMinWork), int(arrayMaxItems), int(arrayProbe),
                      float(arrayKeepLimit)) if fpArray else None)
        self._pairStats = {}
        if costModel not in ('cpb', 'output_aware'):
            raise ValueError("costModel must be 'cpb' or 'output_aware'")
        self._costModel = costModel
        self._outputWeight = max(0.0, float(outputWeight))
        w = max(1, int(numWorkers))
        self._distribution = distribution
        self._numGroups = int(numGroups) if numGroups else w
        self._heavyFactor = heavyFactor
        self._maxSubSplits = int(maxSubSplits) if maxSubSplits else 4 * w
        self._costSampleFraction = float(costSampleFraction)
        self._scheduling = scheduling
        self._numPartitions = int(numPartitions) if numPartitions else w
        self._seed = seed
        self._aggregatePrefixes = bool(aggregatePrefixes)
        if isinstance(costFeedback, str):
            import json as _json
            with open(costFeedback, encoding='utf-8-sig') as fh:
                costFeedback = _json.load(fh)
        self._costFeedback = dict(costFeedback) if costFeedback else None
        self._itemTimes = {}
        self._pilotFraction = float(pilotFraction)
        self._pilotBudget = float(pilotBudget)
        self._pilotStats = {}
        self._graphSample = int(graphSample)
        self._graphBalance = float(graphBalance)
        self._outputDir = outputDir
        self._patternsLoaded = True
        if unitVolumeBudget == 'auto':
            self._budgetSetting = 'auto'
        else:
            self._budgetSetting = int(unitVolumeBudget) if unitVolumeBudget else None
        self._unitVolumeBudget = self._budgetSetting if self._budgetSetting != 'auto' else None
        self._maxUnitNodes = int(maxUnitNodes) if maxUnitNodes else None
        self._maxRetries = int(maxRetries)
        self._maxRefinements = int(maxRefinements)
        self._roundInfo = []
        self._memoryPlan = {}
        self._dbSize = 0
        self._unitStats = None
        self._stageTimes = {}
        self._summary = {}
        self._inputFormat = None

    # ---------------------------------------------------------------- helpers
    def _convert(self, value):
        """
        Converts minSup to an absolute support count. A fraction (float, or str with a decimal point) of the database
        size is rounded up to the smallest integer count that reaches it, computed exactly from the decimal value, so
        that a pattern whose support equals the fraction of the transactions is kept and the supports, which are
        counts, are compared with an integer (e.g. 0.07 of 100000 gives 7000, not 7000.000000000001).
        """
        if type(value) is int:
            return value
        if type(value) is float:
            return _math.ceil(_exactProportion(value, self._dbSize))
        if type(value) is str:
            return _math.ceil(_exactProportion(value, self._dbSize)) if '.' in value else int(value)
        raise TypeError("minSup must be int, float or str")

    def _readTransactions(self, sc):
        """
        Returns an RDD of transactions (lists of distinct items). The format of a file is detected from its extension;
        pandas and Spark DataFrames and PySpark RDDs are accepted as they are.
        """
        sep = self._sep
        n = max(1, int(self._numWorkers))
        src = self._iFile
        if isinstance(src, _pd.DataFrame):
            self._inputFormat = 'pandas'
            return self._fromPandas(sc, src, n)
        try:
            from pyspark.sql import DataFrame as _SparkDataFrame
        except ImportError:                                          # pragma: no cover
            _SparkDataFrame = ()
        if isinstance(src, _SparkDataFrame):
            self._inputFormat = 'spark-dataframe'
            return _sparkDataFrameToTransactions(src, sep)
        if hasattr(src, 'mapPartitions') and hasattr(src, 'collect'):     # a PySpark RDD
            self._inputFormat = 'rdd-object'
            return src.flatMap(lambda o: _pythonObjectToTransactions(o, sep))
        if not isinstance(src, str):
            raise TypeError("iFile must be a file path, URL, pandas or Spark DataFrame, or a PySpark RDD")

        if _validators.url(src) and src.lower().startswith(('http://', 'https://')):
            fmt = _extensionFormat(src.split('?')[0]) or 'text'
            self._inputFormat = fmt
            if fmt == 'text':
                lines = _urlopen(src).read().decode('utf-8').splitlines()
                return sc.parallelize(lines, n).map(lambda line: _parseLine(line, sep)).filter(lambda r: r is not None)
            import tempfile as _tempfile
            suffix = _os.path.splitext(src.split('?')[0])[1]
            tmp = _tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(_urlopen(src).read())
            tmp.close()
            src = tmp.name

        fmt = _detectInputFormat(src)
        self._inputFormat = fmt
        if fmt == 'text':
            rdd = sc.textFile(src, minPartitions=n)
            return rdd.map(lambda line: _parseLine(line, sep)).filter(lambda r: r is not None)
        if fmt in ('parquet', 'orc', 'json'):
            from pyspark.sql import SparkSession
            spark = SparkSession.builder.getOrCreate()
            if fmt == 'json':
                df = spark.read.json(src)
                if df.columns == ['_corrupt_record']:                  # one JSON array instead of JSON lines
                    df = spark.read.option('multiLine', True).json(src)
            else:
                df = getattr(spark.read, fmt)(src)
            return _sparkDataFrameToTransactions(df, sep)
        if fmt == 'arrow':
            import pyarrow as _pa
            import pyarrow.ipc as _ipc
            tasks, long = [], None
            for f in _listFiles(src, ('.arrow', '.feather', '.ipc')):
                try:
                    with _pa.memory_map(f) as fh:
                        reader = _ipc.open_file(fh)
                        tasks += [(f, k) for k in range(reader.num_record_batches)]
                        schema = reader.schema
                except Exception:                                    # IPC stream or Feather v1: one task per file
                    tasks.append((f, None))
                    import pyarrow.feather as _feather
                    try:
                        schema = _feather.read_table(f).schema
                    except Exception:
                        with _pa.memory_map(f) as fh:
                            schema = _ipc.open_stream(fh).schema
                long = _arrowLayoutIsLong(schema) if long is None else long
            rows = sc.parallelize(tasks, max(1, min(len(tasks), 4 * n))).flatMap(lambda t: _readArrowTask(t, sep))
            return _rowsToTransactions(rows, 'long' if long else 'list')
        if fmt == 'avro':
            files = _listFiles(src, ('.avro',))
            long = _avroLayoutIsLong(files[0]) if files else False
            rows = sc.parallelize(files, max(1, len(files))).flatMap(lambda f: _readAvroFile(f, sep))
            return _rowsToTransactions(rows, 'long' if long else 'list')
        if fmt == 'excel':
            return self._fromPandas(sc, _pd.read_excel(_localPath(src)), n)
        if fmt == 'rdd':
            local = _localPath(src)
            if not _isRemote(src) and _os.path.isfile(local):
                with open(local, 'rb') as fh:
                    magic = fh.read(3)
                if magic != b'SEQ':                                  # a plain Python pickle file (trusted input)
                    import pickle as _pickle
                    with open(local, 'rb') as fh:
                        obj = _pickle.load(fh)
                    if isinstance(obj, _pd.DataFrame):
                        return self._fromPandas(sc, obj, n)
                    if isinstance(obj, dict):
                        rows = _pythonObjectToTransactions(obj, sep)
                    else:
                        rows = [r for o in obj for r in _pythonObjectToTransactions(o, sep)]
                    return sc.parallelize(rows, n)
            return sc.pickleFile(src, minPartitions=n).flatMap(lambda o: _pythonObjectToTransactions(o, sep))
        raise ValueError("Unsupported input format: %s" % fmt)

    def _fromPandas(self, sc, df, n):
        rows, mode = _pandasRows(df, self._sep)
        return _rowsToTransactions(sc.parallelize(rows, n), mode)

    def _getSparkContext(self):
        conf = SparkConf().setAppName("ADFPGrowth")
        conf.setIfMissing("spark.master", "local[%d]" % max(1, int(self._numWorkers)))
        # executor and Python-worker memory for getMemoryStatistics (effective only for a new SparkContext)
        conf.setIfMissing("spark.executor.processTreeMetrics.enabled", "true")
        conf.setIfMissing("spark.executor.metrics.pollingInterval", "100ms")
        for k, v in sparkFeatureConf(self._dynamicAllocation, adaptiveExecution=self._adaptiveExecution,
                                     arrowBatchSize=self._arrowBatchSize).items():
            conf.setIfMissing(k, v)
        sc = SparkContext.getOrCreate(conf=conf)
        # The executor-side helpers live in this module; ship it so workers can import it even when it is not
        # installed on the worker nodes (not needed when run as a script, where Spark pickles __main__ by value).
        # Once per SparkContext: Spark refuses a second file of the same name with other contents. Workers that can
        # import the module already (local mode, or PAMI installed on the cluster) are left alone, since the shipped
        # package would hide the other modules of an installed PAMI (e.g. those of parallelFPGrowth).
        if __name__ != "__main__" and _os.path.isfile(__file__) and not getattr(sc, '_pamiADFPGrowthShipped', False):
            if not _workersCanImport(sc, __name__):
                if '.' in __name__:
                    _shipPackageModule(sc, __name__, _os.path.abspath(__file__))
                else:
                    sc.addPyFile(_os.path.abspath(__file__))
            sc._pamiADFPGrowthShipped = True
        return sc

    def _spark(self, sc):
        """SparkSession of the SQL and Arrow parts, with the session settings of the optional features."""
        from pyspark.sql import SparkSession
        spark = SparkSession.builder.getOrCreate()
        if self._adaptiveExecution is not None:
            spark.conf.set('spark.sql.adaptive.enabled', 'true' if self._adaptiveExecution else 'false')
        if self._arrowBatchSize:
            spark.conf.set('spark.sql.execution.arrow.maxRecordsPerBatch', str(self._arrowBatchSize))
        return spark

    def _featureState(self, sc):
        """Which optional features are effective in this SparkContext (they depend on its configuration)."""
        conf = sc.getConf()
        master = conf.get('spark.master', '') or ''
        dyn = conf.get('spark.dynamicAllocation.enabled', 'false').lower() == 'true'
        notes = []
        if self._dynamicAllocation and not dyn:
            notes.append('dynamicAllocation requested, but the existing SparkContext was created without it '
                         '(set sparkFeatureConf(dynamicAllocation=True) when creating it)')
        info = {'sqlItemScan': self._sqlItemScan, 'arrowScans': self._arrowScans, 'arrowShuffle': self._arrowShuffle,
                'adaptiveExecution': self._adaptiveExecution, 'dynamicAllocation': dyn,
                'retryResources': self._retryResources, 'escalation': self._escalation, 'master': master,
                'notes': notes}
        if self._sqlItemScan or self._arrowScans or self._arrowShuffle:
            info['sqlAdaptiveEnabled'] = self._spark(sc).conf.get('spark.sql.adaptive.enabled')
            if conf.get('spark.executor.pyspark.memory') and \
                    conf.get('spark.executorEnv.ARROW_DEFAULT_MEMORY_POOL', '') != 'system':
                notes.append('Arrow with spark.executor.pyspark.memory: set '
                             'spark.executorEnv.ARROW_DEFAULT_MEMORY_POOL=system (see sparkFeatureConf)')
        return info

    def _retryProfile(self, sc):
        """
        ResourceProfile of the retry rounds (stage-level scheduling), built once per application; None when
        retryResources is not set or the master does not support stage-level scheduling (local mode). Executor
        resources need dynamic allocation; without it only the task cpus are requested.
        """
        r = self._retryResources
        if not r:
            return None
        if self._profile is not None:
            return self._profile
        info = self._featureInfo
        cacheKey = (sc.applicationId, tuple(sorted((k, str(v)) for k, v in r.items())),
                    bool(info.get('dynamicAllocation')))
        if cacheKey in _PROFILES:
            self._profile = _PROFILES[cacheKey]
            info['retryProfileId'] = self._profile.id
            return self._profile
        master = sc.getConf().get('spark.master', '') or ''
        if master.startswith('local[') or master == 'local':
            info['notes'].append('retryResources ignored: stage-level scheduling is not supported in local mode')
            self._retryResources = None
            return None
        from pyspark.resource import ResourceProfileBuilder, ExecutorResourceRequests, TaskResourceRequests
        builder = ResourceProfileBuilder()
        builder.require(TaskResourceRequests().cpus(int(r.get('taskCpus', 1))))
        execKeys = [k for k in ('cores', 'memory', 'memoryOverhead', 'pysparkMemory') if k in r]
        if execKeys:
            if info.get('dynamicAllocation'):
                ereq = ExecutorResourceRequests()
                if 'cores' in r:
                    ereq.cores(int(r['cores']))
                if 'memory' in r:
                    ereq.memory(str(r['memory']))
                if 'memoryOverhead' in r:
                    ereq.memoryOverhead(str(r['memoryOverhead']))
                if 'pysparkMemory' in r:
                    ereq.pysparkMemory(str(r['pysparkMemory']))
                builder.require(ereq)
            else:
                info['notes'].append('retryResources: executor resources %s need dynamic allocation; only the task '
                                     'cpus are requested' % execKeys)
        cores = int(sc.getConf().get('spark.executor.cores', '1'))
        if not (execKeys and info.get('dynamicAllocation')) and int(r.get('taskCpus', 1)) > cores:
            raise ValueError("retryResources: taskCpus=%s exceeds spark.executor.cores=%d, and no larger executors can "
                             "be requested without dynamic allocation" % (r.get('taskCpus'), cores))
        self._profile = _PROFILES[cacheKey] = builder.build
        info['retryProfileId'] = self._profile.id
        return self._profile

    def _itemsFrame(self, sc, spark):
        """The database as a DataFrame (items array<string>): read in the JVM for text, converted otherwise."""
        src = self._iFile
        if isinstance(src, str) and not (_validators.url(src) and src.lower().startswith(('http://', 'https://'))) \
                and _detectInputFormat(src) == 'text':
            self._inputFormat = 'text'
            # the reader splits a file by bytes (128 MB by default): a database of a few MB would be read, ranked and
            # turned into records by a single task. At least P splits keep all executors busy from the first stage.
            spark.conf.set('spark.sql.files.minPartitionNum', str(self._numPartitions))
            return _sqlItemsFrame(spark, src, self._sep)
        rdd = self._readTransactions(sc)
        from pyspark.sql.types import StructType, StructField, ArrayType, StringType
        schema = StructType([StructField('items', ArrayType(StringType()))])
        return spark.createDataFrame(rdd.map(lambda t: ([str(i) for i in t],)), schema)

    def _autoBudget(self, sc):
        """
        Volume budget of one unit (prefix items + counts): the given unitVolumeBudget, or, with 'auto', the memory
        limit of a Python worker (spark.executor.pyspark.memory divided by the cores of an executor) divided by
        bytesPerItem; None without a limit.
        """
        if self._budgetSetting != 'auto':
            return self._budgetSetting
        text = (sc.getConf().get('spark.executor.pyspark.memory') or '').strip().lower()
        if not text:
            return None
        units = {'k': 1 << 10, 'm': 1 << 20, 'g': 1 << 30, 't': 1 << 40}
        try:
            if text[-1] == 'b':
                text = text[:-1]
            num = float(text[:-1]) * units[text[-1]] if text[-1] in units else float(text) * (1 << 20)
        except (ValueError, IndexError):
            return None
        # Spark's Python runner divides spark.executor.pyspark.memory by the cores of an executor (Spark 4.2.1)
        try:
            cores = max(1, int(sc.getConf().get('spark.executor.cores') or 1))
        except ValueError:
            cores = 1
        return int(num / cores / self._bytesPerItem)

    def _buildRankedFrame(self, sc, spark, transactions, txFrame, rankToItem):
        """Rank arrays of the transactions as a cached DataFrame (columnar ranking on Arrow batches)."""
        if self._rankedFrame is not None:
            return
        if txFrame is None:
            from pyspark.sql.types import StructType, StructField, ArrayType, StringType
            txFrame = spark.createDataFrame(transactions.map(lambda tr: ([str(i) for i in tr],)),
                                            StructType([StructField('items', ArrayType(StringType()))]))
        itemNamesB = sc.broadcast([str(i) for i in rankToItem])
        self._rankedFrame = (txFrame.mapInArrow(lambda it: _arrowRankBatches(it, itemNamesB), 'items array<int>')
                             .persist(_StorageLevel.MEMORY_AND_DISK))

    def _minSupFor(self, m):
        self._dbSize = m
        return self._convert(self._minSup)

    # ---------------------------------------------------------------- mining
    def startMine(self):
        """Mine the complete set of frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self.mine()

    def mine(self, timeout=_UNSET, memoryLimitMB=_UNSET):
        """Mine the complete set of frequent patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`. When no SparkContext is running, one is started (in local mode
        with ``numWorkers`` cores unless a master is configured) and is not stopped afterwards.

        Parameters
        ----------
        timeout : float, bool or None, optional
            Time limit of this run in seconds, with the meaning of the constructor argument; by default the limit of
            the instance.
        memoryLimitMB : float or None, optional
            Limit of the resident memory of the driver process during this run, in mebibytes; by default the limit
            of the instance.

        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds; the Spark jobs of the run are then cancelled.
        MemoryError
            If the resident memory of the driver process exceeds ``memoryLimitMB`` mebibytes; the Spark jobs of the
            run are then cancelled.
        """
        import uuid as _uuid
        seconds = self._timeout if timeout is _UNSET else _timeoutSeconds(timeout)
        memory = self._memoryLimitMB if memoryLimitMB is _UNSET else _memoryLimit(memoryLimitMB)
        try:                                    # imported here: the module itself is shipped without PAMI
            from PAMI._transactionRules import checkOnly
        except ImportError:
            pass
        else:
            checkOnly(self._iFile, self._sep, 'items', False, 'ADFPGrowth')
        sc = self._getSparkContext()
        group = 'ADFPGrowth-%s' % _uuid.uuid4().hex
        prevGroup = sc.getLocalProperty('spark.jobGroup.id')
        prevDesc = sc.getLocalProperty('spark.job.description')
        sc.setJobGroup(group, 'ADFPGrowth mining', interruptOnCancel=True)
        sampler = _ProcessTreeSampler().start()
        recorder = _NetworkRecorder(sc)
        self._memoryStatistics = self._networkStatistics = None
        try:                                    # imported here: the module itself is shipped without PAMI
            from PAMI._energy import EnergyMeter
            meter = EnergyMeter().start()
        except ImportError:
            meter = None
        try:
            _runWithTimeout(sc, group, seconds, 'ADFPGrowth', self._mine, memory)
        finally:
            if meter is not None:
                self._energy, self._energyMethod = meter.stop()
            sampler.stop()
            recorder.stop()
            sc.setLocalProperty('spark.jobGroup.id', prevGroup)
            sc.setLocalProperty('spark.job.description', prevDesc)
        self._memoryRun = (group, sampler)
        self._networkRun = (group, recorder)

    def _mine(self):
        self._startTime = _time.time()
        self._finalPatterns = {}
        self._numCandidates = 0
        self._candidates = {} if self._keepCandidates else None
        self._stageTimes = {}
        sc = self._getSparkContext()
        self._featureInfo = self._featureState(sc)
        self._profile = None
        self._rankedFrame = self._tokens = None
        self._arrowShuffle = self._recordPath == 'arrow'
        self._unitVolumeBudget = self._budgetSetting if self._budgetSetting != 'auto' else None
        budget = self._autoBudget(sc)
        self._pathDecision = {'recordPath': self._recordPath, 'budget': budget}
        txFrame = None
        spark = self._spark(sc) if (self._sqlItemScan or self._arrowScans or self._arrowShuffle) else None

        if self._sqlItemScan:
            # ---- stages 0 and 1 in Spark SQL: read, split and deduplicate in the JVM; one aggregation job counts
            # the items and the transactions (Python does not touch the data)
            t = _time.time()
            txFrame = self._itemsFrame(sc, spark).where('size(items) > 0')   # an empty transaction is none
            if not (self._arrowScans or self._arrowShuffle):
                # read again only by the conversion to an RDD; with the columnar stages the frame is read twice
                # (item scan and ranking), which is cheaper in the JVM than building a cache of string arrays
                txFrame = txFrame.persist(_StorageLevel.MEMORY_AND_DISK)
            allItems = []
            self._dbSize, oneItems = _sqlItemScan(txFrame, self._minSupFor, allItems)
            self._numCandidates += len(allItems)
            if self._candidates is not None:
                self._candidates.update(dict.fromkeys((i,) for i in allItems))
            allItems = None
            if self._dbSize == 0:
                raise ValueError("The input database is empty")
            minSup = self._convert(self._minSup)
            self._stageTimes['read'] = 0.0
            self._stageTimes['itemScan'] = _time.time() - t
            transactions = None
        else:
            # ---- stage 0: read
            t = _time.time()
            transactions = self._readTransactions(sc).filter(len).persist(_StorageLevel.MEMORY_AND_DISK)
            self._dbSize = transactions.count()
            if self._dbSize == 0:
                raise ValueError("The input database is empty")
            minSup = self._convert(self._minSup)
            self._stageTimes['read'] = _time.time() - t

            # ---- stage 1: support of single items (per-partition counts, one record per item and partition)
            t = _time.time()
            # every item of the database is a candidate: its support is computed and compared with minSup
            counts = transactions.mapPartitions(_localItemCounts).reduceByKey(_add)
            if self._candidates is not None:
                allItems = counts.collect()
                self._numCandidates += len(allItems)
                self._candidates.update(dict.fromkeys((i,) for i, _ in allItems))
                oneItems = [kv for kv in allItems if kv[1] >= minSup]
                allItems = None
            else:
                oneItems = []
                for item, value in counts.mapPartitions(lambda it: _frequentItemsAndCount(it, minSup)).collect():
                    if item is None:
                        self._numCandidates += value
                    else:
                        oneItems.append((item, value))
            counts = None
            self._stageTimes['itemScan'] = _time.time() - t
        t = _time.time()
        oneItems.sort(key=lambda kv: (-kv[1], kv[0]))
        rank = {item: r for r, (item, _) in enumerate(oneItems)}
        rankToItem = [item for item, _ in oneItems]
        rankB = sc.broadcast(rank)
        # Ranked transactions for the columnar scans and the Arrow record path: a vectorised Arrow function ranks
        # every batch, and the rank arrays are cached in the JVM's columnar cache.
        preRanked = False
        if self._arrowScans or self._arrowShuffle:
            self._buildRankedFrame(sc, spark, transactions, txFrame, rankToItem)
        if self._arrowScans:
            if transactions is not None:
                transactions.unpersist()
            transactions = self._rankedFrame.rdd.map(lambda row: row[0])     # used by the RDD record path only
            preRanked = True
        elif transactions is None:
            transactions = txFrame.rdd.map(lambda row: row[0]).persist(_StorageLevel.MEMORY_AND_DISK)
        recRankB = None if preRanked else rankB
        self._stageTimes['rank'] = _time.time() - t

        # ---- stage 1b: pair scan. Supports of the pairs of frequent items (additive, one array per partition), reduced
        # on the driver to one neighbour mask per item: bit y of nbr[x] is set iff {y, x} may be frequent.
        t = _time.time()
        n = len(rankToItem)
        nbrB = self._pairsB = None
        freqCellsB, modulus = None, None
        self._pairStats = {}
        if self._pairPruning and 2 <= n <= self._maxPairItems:
            exact = n * n <= self._pairBuckets
            size = n * n if exact else self._pairBuckets
            modulus = None if exact else size
            if self._arrowScans:                       # numpy on the Arrow buffers; one table per partition
                tables = (self._rankedFrame
                          .mapInArrow(lambda it: _arrowPairTable(it, n, size, modulus),
                                      'dense boolean, cells binary, counts binary').toArrow())
                counts = _sumPairTables(tables, size)
                tables = None
            else:
                counts = (transactions.mapPartitions(lambda it: _partitionPairCounts(it, rankB, size, modulus))
                          .treeReduce(_sumPairCounts, 2))
            if self._arrowScans:
                freqCellsB = sc.broadcast(counts >= minSup)
            nbr = _neighbourMasks(counts >= minSup, n, modulus)
            if exact:
                # the support of every pair of frequent items is computed and compared with minSup: each pair is a
                # candidate (a pattern lists its less frequent item first)
                self._numCandidates += n * (n - 1) // 2
                if self._candidates is not None:
                    self._candidates.update(dict.fromkeys((rankToItem[x], rankToItem[y])
                                                          for x in range(n) for y in range(x)))
            if exact and self._arr is not None:        # the pair supports are the FP-array of the top level
                self._pairsB = sc.broadcast(_np.minimum(counts, 2 ** 31 - 1).astype(_np.int32).reshape(n, n))
            counts = None
            self._pairStats = {'exact': exact, 'cells': size,
                               'neighbourPairs': sum(m.bit_count() for m in nbr),
                               'itemsWithNeighbour': sum(1 for m in nbr if m)}
            nbrB = sc.broadcast(nbr)
        self._nbrB = nbrB
        self._stageTimes['pairScan'] = _time.time() - t

        # ---- stage 2: cost model (possibly sampled, corrected by feedback or a pilot) and plan
        t = _time.time()
        noMining = nbrB is not None and self._pairStats['neighbourPairs'] == 0     # no frequent pair: 1-patterns only
        if noMining:
            costStats = {}                             # nothing to plan
        elif self._arrowScans:                         # columnar cost pass: numpy on the Arrow buffers
            frame = self._rankedFrame
            if self._costSampleFraction < 1.0:
                frame = frame.sample(False, self._costSampleFraction, self._seed)
            fB, mod = freqCellsB, modulus
            costStats = _sumCostTables(frame.mapInArrow(lambda it: _arrowCostStats(it, n, fB, mod), 'stats binary')
                                       .toArrow(), n)
        else:
            source = transactions
            if self._costSampleFraction < 1.0:
                source = transactions.sample(False, self._costSampleFraction, self._seed)
            costStats = (source.mapPartitions(lambda it: _partitionItemCosts(it, recRankB, nbrB))
                         .reduceByKey(_sumCostStats).collectAsMap())
        if freqCellsB is not None:
            freqCellsB.unpersist()
        if txFrame is not None:
            txFrame.unpersist()
        # Cost-based switch of the pruning: the records are pruned only if this removes at least pairPruneGain of the
        # volume of the conditional pattern bases; otherwise (e.g. dense data, where almost every pair is frequent)
        # plain prefixes are sent, and the costs are those of the full prefixes. The pair supports are used by the
        # mining kernel in both cases.
        genNbrB = nbrB
        if nbrB is not None:
            prunedVolume = sum(v[0] for v in costStats.values())
            fullVolume = sum(v[2] for v in costStats.values())
            prune = noMining or prunedVolume <= (1.0 - self._pairPruneGain) * fullVolume
            self._pairStats.update(prunedVolume=int(prunedVolume), fullVolume=int(fullVolume), pruneRecords=prune)
            if not prune:
                genNbrB = None
            costStats = {r: (v[0:2] if prune else v[2:4]) for r, v in costStats.items()}
        self._genNbrB = genNbrB
        if self._costModel == 'output_aware':
            costs = _outputAwareCosts(costStats, len(rankToItem), self._outputWeight)
        else:
            costs = [float(costStats.get(r, (0, 0))[0]) + 1.0 for r in range(len(rankToItem))]
        self._costFeatureStats = {'costModel': self._costModel, 'outputWeight': self._outputWeight,
                                  'itemsWithCost': len(costStats),
                                  'cpbVolume': int(sum(v[0] for v in costStats.values())),
                                  'pairPotential': int(sum(v[1] for v in costStats.values()))}
        self._feedbackItems = 0
        if self._costFeedback:
            costs = _feedbackCosts(costs, rankToItem, self._costFeedback)
            self._feedbackItems = sum(1 for i in rankToItem if i in self._costFeedback)
        if self._pilotFraction > 0 and len(rankToItem) > 1:
            pilotTimes = self._pilot(sc, transactions, recRankB, costs, rankToItem, minSup)
            if pilotTimes:
                costs = _feedbackCosts(costs, rankToItem, pilotTimes)
        sampleTx = None
        if self._distribution == 'graph':
            frac = min(1.0, self._graphSample / float(max(1, self._dbSize)))
            src = transactions if frac >= 1.0 else transactions.sample(False, frac, self._seed)
            sampleTx = src.map(lambda r: _ranked(r, recRankB)).filter(lambda t: len(t) >= 2).collect()
        plan = _buildPlan(costs, len(rankToItem), self._numGroups, self._distribution, self._heavyFactor,
                          self._maxSubSplits, self._numPartitions, self._scheduling, sampleTx, self._graphBalance)
        self._memoryPlan = {}
        if self._recordPath == 'auto' and budget and not noMining and not self._arrowShuffle:
            # Volume-based choice of the record path: the RDD path groups the records of a whole partition in
            # Python and has no start-up cost; the Arrow path hands one unit at a time to Python. When the record
            # volume per partition exceeds arrowVolumeFactor units of the budget, the records are produced, shuffled
            # and mined on the Arrow path, and the units are bounded by memory-aware planning.
            V = self._pairStats.get('prunedVolume' if self._pairStats.get('pruneRecords') else 'fullVolume')
            if V is None:
                V = sum(v[0] for v in costStats.values()) if costStats else 0
            V = V / max(self._costSampleFraction, 1e-9)
            perPartition = V / float(self._numPartitions)
            self._pathDecision.update(volumePerPartition=int(perPartition))
            if perPartition > self._arrowVolumeFactor * budget:
                self._arrowShuffle = True
                self._buildRankedFrame(sc, self._spark(sc), transactions, None, rankToItem)
                if self._unitVolumeBudget is None:
                    self._unitVolumeBudget = budget
        self._pathDecision['chosen'] = 'arrow' if self._arrowShuffle else 'rdd'
        self._featureInfo['recordPath'] = dict(self._pathDecision)
        if self._unitVolumeBudget and self._arrowShuffle or self._budgetSetting not in (None, 'auto'):
            plan = self._memoryAwarePlan(sc, transactions, recRankB, plan, costs)
        self._stageTimes['planning'] = _time.time() - t

        # ---- stage 3 + 4: work-unit records, shuffle and local FP-growth, in rounds. A round after the first mines
        # only the remaining work of units that ran out of memory, with a finer plan (re-planning after failure).
        t = _time.time()
        P = self._numPartitions
        namesB = sc.broadcast(rankToItem) if self._outputDir else None
        if self._outputDir:
            _clearOutputDir(sc, self._outputDir)       # no stale output of an earlier run
        if self._arrowShuffle and not noMining:
            self._tokens = _hashTokens(self._spark(sc), P)
        stats, singles, roundPlan, attempt = [], set(plan['singles']), plan, 0
        atomicKilled = set()                     # atomic units on a partition that was killed in an earlier round
        escalated = set()                        # units already repeated unchanged with the retry profile
        profile = None                           # resource profile of the current round (None: the default)
        self._roundInfo = []
        self._itemTimes = {}
        self._splitInfo = []
        handed = []                              # conditional pattern bases handed over by work splitting
        while not noMining:
            planB = sc.broadcast(roundPlan)
            try:
                roundStats, patterns = self._mineRound(sc, transactions, recRankB, planB, roundPlan, minSup, namesB,
                                                       attempt, profile)
            except Exception as e:
                # a task failed repeatedly, typically because a Python worker was killed for lack of memory: the
                # round is repeated with the units of the failed partition refined (or, with escalation='first' and a
                # retry profile, unchanged on larger executors)
                planB.unpersist()
                if 'add_shuffle_key' in str(e) and 'MemoryError' in str(e):
                    # the map-side grouping of the RDD path ran out of memory: neither re-planning nor larger
                    # mining executors change it (the failed task is a map task, not a mining partition)
                    raise MemoryError("the map-side grouping of the work-unit records exceeds the memory of a Python "
                                      "worker: use recordPath='arrow' or a unitVolumeBudget") from e
                part = _failedPartition(e)
                if part is None or attempt >= self._maxRetries or isinstance(e, TimeoutError):
                    raise
                failed = [k for k, q in roundPlan['unitPartition'].items() if q == part]
                retry = self._retryProfile(sc)
                if retry is not None and profile is None and self._escalation == 'first':
                    profile = retry
                    escalated |= set(failed)
                    self._roundInfo.append({'round': attempt, 'killedPartition': part, 'escalatedUnits': len(failed),
                                            'profile': retry.id})
                    attempt += 1
                    continue
                roundPlan, stuck = _refinePlan(roundPlan, [(k, None, ()) for k in failed], costs, P,
                                               self._scheduling, onlyFailed=False)
                self._roundInfo.append({'round': attempt, 'killedPartition': part, 'refinedUnits': len(failed),
                                        'unrefinable': len(stuck)})
                if failed and len(stuck) == len(failed) and set(stuck) <= atomicKilled:
                    raise RuntimeError("work units %s exceed the memory limit and cannot be split further (a single "
                                       "item or a single pair of items needs more memory than one unit may use)"
                                       % stuck)
                if stuck and retry is not None and profile is None:
                    profile = retry                      # the atomic units get one attempt on larger executors
                    self._roundInfo[-1]['profile'] = retry.id
                atomicKilled |= set(stuck)
                singles |= roundPlan['singles']
                attempt += 1
                continue
            planB.unpersist()
            for rec in roundStats:
                stats.append((attempt, rec, roundPlan['unitPartition'].get(rec[1], -1),
                              roundPlan['unitCost'].get(rec[1], 0.0)))
                self._addCandidates(rec[10], rec[11], rankToItem)
                for r, sec in rec[6].items():
                    name = rankToItem[r]
                    self._itemTimes[name] = self._itemTimes.get(name, 0.0) + sec
            for rec in patterns:
                self._finalPatterns['\t'.join(rankToItem[i] for i in rec[1])] = rec[2]
            handed += self._roundTasks
            self._roundTasks = []
            failures = [(rec[1], rec[7][1], rec[7][2]) for rec in roundStats if rec[7] is not None]
            self._roundInfo.append({'round': attempt, 'units': len(roundStats), 'failedUnits': len(failures),
                                    'profile': profile.id if profile is not None else None})
            if not failures:
                break
            if attempt >= self._maxRetries:
                raise RuntimeError("%d work units still exceed the memory limit after %d re-planning rounds"
                                   % (len(failures), attempt))
            retry = self._retryProfile(sc)
            fresh = not any(f[0] in escalated for f in failures)
            if retry is not None and fresh and self._escalation == 'first':
                roundPlan = _escalationPlan(roundPlan, failures, costs, P, self._scheduling)
                escalated |= {f[0] for f in failures}
                profile = retry
                self._roundInfo[-1]['escalatedUnits'] = len(failures)
                attempt += 1
                continue
            refined, stuck = _refinePlan(roundPlan, failures, costs, P, self._scheduling, onlyFailed=True)
            if stuck:
                if retry is None or not fresh:
                    raise RuntimeError("work units %s exceed the memory limit and cannot be split further (a single "
                                       "item or a single pair of items needs more memory than one unit may use)"
                                       % stuck)
                # escalation='stuck': all failed units of the round are repeated unchanged on larger executors
                roundPlan = _escalationPlan(roundPlan, failures, costs, P, self._scheduling)
                escalated |= {f[0] for f in failures}
                self._roundInfo[-1]['escalatedUnits'] = len(failures)
                profile = retry
            else:
                roundPlan = refined
            singles |= roundPlan['singles']
            attempt += 1
        if handed:
            self._mineSplitTasks(sc, handed, minSup, rankToItem, namesB)
        self._stageTimes['mining'] = _time.time() - t

        # ---- 1-patterns of split items are reported from stage 1; with pair pruning, those of all items
        if nbrB is not None:
            singles = set(range(len(rankToItem)))
            nbrB.unpersist()
            if self._pairsB is not None:
                self._pairsB.unpersist()
        singleLines = []
        for x in sorted(singles):
            sup = oneItems[x][1]
            if self._outputDir:
                singleLines.append('%s:%s' % (rankToItem[x], sup))
            else:
                self._finalPatterns[rankToItem[x]] = sup
        if self._outputDir:
            path = self._outputDir.rstrip('/') + '/singles'
            _deletePath(sc, path)
            sc.parallelize(singleLines, 1).saveAsTextFile(path)
            self._patternsLoaded = False
        self._buildLoadStatistics(stats, plan, rankToItem)

        rankB.unpersist()
        if namesB is not None:
            namesB.unpersist()
        transactions.unpersist()
        if self._rankedFrame is not None:
            self._rankedFrame.unpersist()
            self._rankedFrame = None

        self._endTime = _time.time()
        process = _psutil.Process(_os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using ADFPGrowth algorithm")

    def _addCandidates(self, number, candidates, rankToItem):
        """Adds the candidates that an executor reported (rank tuples) to the count and, if kept, to the candidates."""
        self._numCandidates += number
        if self._candidates is not None and candidates:
            self._candidates.update(dict.fromkeys(tuple([rankToItem[i] for i in c]) for c in candidates))

    def _mineRound(self, sc, transactions, rankB, planB, plan, minSup, namesB, attempt, profile=None):
        """
        profile: ResourceProfile of the mining stage (stage-level scheduling of the retry rounds), or None.
        One mining round. Without outputDir the patterns are collected; with outputDir every executor writes its
        patterns with saveAsTextFile (driver memory does not grow with the output) and the statistics records are
        returned through an accumulator. :return: statistics records, pattern records (empty with outputDir)
        """
        if self._arrowShuffle:
            return self._mineRoundArrow(sc, planB, minSup, namesB, attempt, profile)
        unitPartition = plan['unitPartition']
        nodeLimit = self._maxUnitNodes
        nbrB, arr, pairsB, genNbrB = self._nbrB, self._arr, self._pairsB, self._genNbrB
        keep, pairsTested = self._keepCandidates, bool(self._pairStats.get('exact'))
        if self._aggregatePrefixes:
            records = transactions.mapPartitions(lambda it: _aggregatedWorkUnitRecords(it, rankB, planB, nbrB=genNbrB))
        else:
            records = transactions.flatMap(lambda r: _genWorkUnitRecords(r, rankB, planB, genNbrB))
        server = self._splitServer(sc)
        address, interval = (server.address if server else None), self._splitInterval
        if self._unitVolumeBudget is None:
            grouped = records.groupByKey(numPartitions=self._numPartitions,
                                         partitionFunc=lambda k: unitPartition.get(k, hash(k)))
            units = lambda it: it
        else:
            # Memory-aware planning: the volume budget bounds one unit, so that a worker must hold one unit at a time.
            # groupByKey collects the records of every unit of a map task (map-side combine) and of a whole partition;
            # here the records are only partitioned, sorted by unit with the external sorter of the platform, which
            # spills to disk, and handed to the miner unit by unit.
            grouped = records.repartitionAndSortWithinPartitions(numPartitions=self._numPartitions,
                                                                 partitionFunc=lambda k: unitPartition.get(k, hash(k)))
            units = lambda it: ((key, [v for _, v in group]) for key, group in _groupby(it, key=_itemgetter(0)))

        def minePartition(index, iterator):
            split = _SplitSignal(address, index, interval) if address else None
            for u in units(iterator):
                yield from _mineWorkUnit(u, planB, minSup, None, nodeLimit, nbrB, arr, pairsB, split, keep, pairsTested)
            if split is not None:
                split.finish()
        mined = grouped.mapPartitionsWithIndex(minePartition)
        try:
            if not self._outputDir:
                if profile is not None:
                    mined = mined.withResources(profile)
                res = mined.collect()
                self._roundTasks = [r for r in res if r[0] == 'T']
                return [r for r in res if r[0] == 'S'], [r for r in res if r[0] == 'P']
            acc = sc.accumulator([], _ListAccumulator())

            def emit(iterator):
                for rec in iterator:
                    if rec[0] == 'P':
                        yield _formatPattern(rec, namesB)
                    else:
                        acc.add([rec])
            path = self._outputDir.rstrip('/') + '/round-%d' % attempt
            _deletePath(sc, path)
            out = mined.mapPartitions(emit)
            if profile is not None:
                out = out.withResources(profile)
            try:
                out.saveAsTextFile(path)
            except Exception:
                _deletePath(sc, path)
                raise
        finally:
            if server:
                server.stop()
        return self._accumulated(acc.value)

    def _accumulated(self, recs):
        """Statistics and handed-over bases returned by the executors (outputDir mode), without duplicates."""
        last, tasks = {}, {}
        for rec in recs:                   # a re-executed task may report a unit twice: keep one record per unit
            if rec[0] == 'T':
                tasks[rec[2]] = rec
            else:
                last[rec[1]] = rec
        self._roundTasks = list(tasks.values())
        return list(last.values()), []

    def _splitServer(self, sc):
        """Server of work splitting for one mining round, or None when the splitting is switched off."""
        if self._splitIdle is None or self._numPartitions < 2:
            return None
        return _SplitServer(sc.getConf().get('spark.driver.host', '127.0.0.1'), self._numPartitions, self._splitIdle,
                            self._splitPatience, self._splitMinSeconds)

    def _mineSplitTasks(self, sc, tasks, minSup, rankToItem, namesB):
        """
        Mines the handed-over conditional pattern bases in rounds until none is left. The bases pass through the driver
        together with the patterns of their round, so that a repeated Spark task can neither lose nor duplicate a
        pattern. A round whose job fails (a killed Python worker) is repeated with the bases of the failed partition
        decomposed into those of their one-item extensions before they are mined.
        """
        P, arr, nodeLimit, kills, rnd = self._numPartitions, self._arr, self._maxUnitNodes, 0, 0
        keep, pairsTested = self._keepCandidates, bool(self._pairStats.get('exact'))
        tasks = [(w, blob, False) for _, w, blob in tasks]         # True: decompose the base before it is mined
        while tasks:
            t = _time.time()
            place, _ = _lptAssign({i: x[0] + 1.0 for i, x in enumerate(tasks)}, P)
            parts = [[] for _ in range(P)]
            for i in sorted(place, key=lambda i: -tasks[i][0]):
                parts[place[i]].append(tasks[i])
            info = {'tasks': len(tasks), 'megabytes': round(sum(len(x[1]) for x in tasks) / 1e6, 2)}
            server = self._splitServer(sc)
            address, interval = server.address, self._splitInterval

            def mine(index, lists):
                start, expanded, begun = _time.time(), 0, False
                tally = [0, [] if keep else None, pairsTested]
                split = _SplitSignal(address, index, interval)
                for bases in lists:
                    for weight, blob, expand in bases:
                        if begun and not expand and split.poll():  # not started: handed over unchanged. The first base of
                            yield 'T', weight, blob                # a partition is always mined, so the rounds end.
                            continue
                        begun = True
                        found = None if expand else _mineSplitTask(blob, minSup, arr, split, nodeLimit, tally)
                        if found is not None:
                            for p, sup in found:
                                yield 'P', p, sup
                            if split.tasks:
                                yield from split.take()
                            continue
                        expanded += 1
                        yield from _expandBase(blob, minSup, tally)
                split.finish()
                yield ('S', index, _time.time() - start, expanded, tally[0],
                       None if tally[1] is None else tuple(tally[1]))
            job = sc.parallelize(parts, P).mapPartitionsWithIndex(mine)
            profile = self._retryProfile(sc) if kills else None     # after a kill: larger executors, if configured
            if profile is not None:
                job = job.withResources(profile)
                info['profile'] = profile.id
            try:
                if self._outputDir:
                    acc = sc.accumulator([], _ListAccumulator())

                    def emit(iterator):
                        for rec in iterator:
                            if rec[0] == 'P':
                                yield _formatPattern(rec, namesB)
                            else:
                                acc.add([rec])
                    path = self._outputDir.rstrip('/') + '/split-%d' % rnd
                    _deletePath(sc, path)
                    try:
                        job.mapPartitions(emit).saveAsTextFile(path)
                    except Exception:
                        _deletePath(sc, path)
                        raise
                    res = acc.value
                else:
                    res = job.collect()
            except Exception as e:
                part = _failedPartition(e)
                if part is None or kills >= self._maxRetries or isinstance(e, TimeoutError):
                    raise
                lost = {i for i, p in place.items() if p == part and not tasks[i][2]}
                if not lost:
                    raise RuntimeError("a conditional pattern base handed over by work splitting exceeds the memory "
                                       "limit and cannot be decomposed") from e
                tasks = [(w, blob, expand or i in lost) for i, (w, blob, expand) in enumerate(tasks)]
                kills += 1
                info.update(seconds=round(_time.time() - t, 2), killedPartition=part, decomposed=len(lost))
                self._splitInfo.append(info)
                continue
            finally:
                server.stop()
            rnd += 1
            uniq = {}
            for r in res:
                if r[0] == 'T':
                    uniq[r[2]] = r
            tasks = [(r[1], r[2], False) for r in uniq.values()]
            for r in res:
                if r[0] == 'P':
                    self._finalPatterns['\t'.join(rankToItem[i] for i in r[1])] = r[2]
            busy = {r[1]: r for r in res if r[0] == 'S'}.values()
            for r in busy:
                self._addCandidates(r[4], r[5], rankToItem)
            info.update(seconds=round(_time.time() - t, 2), busySum=round(sum(r[2] for r in busy), 2),
                        busyMax=round(max([r[2] for r in busy] or [0]), 2), split=bool(tasks),
                        decomposed=sum(r[3] for r in busy))
            if not self._outputDir:
                info['patterns'] = sum(1 for r in res if r[0] == 'P')
            self._splitInfo.append(info)

    def _mineRoundArrow(self, sc, planB, minSup, namesB, attempt, profile):
        """
        Mining round of the Arrow record path. mapInArrow produces the records of every unit as Arrow batches with
        the hash token of the unit's partition in pk; repartition(P, pk) puts every unit on the partition of the LPT
        placement (a fixed partition number, which AQE does not coalesce); sortWithinPartitions orders the records by
        unit and prefix in the JVM, spilling to disk instead of holding a partition in Python; mapInArrow mines one
        unit at a time. The patterns are collected with toArrow, or written by the executors with outputDir.
        """
        import pickle as _pickle
        P, tokens, aggregate = self._numPartitions, self._tokens, self._aggregatePrefixes
        nodeLimit, nbrB, arr, pairsB, genNbrB = self._maxUnitNodes, self._nbrB, self._arr, self._pairsB, self._genNbrB
        keep, pairsTested = self._keepCandidates, bool(self._pairStats.get('exact'))
        cellsCap = self._arrowBatchCells
        records = self._rankedFrame.mapInArrow(lambda it: _arrowRecords(it, planB, genNbrB, tokens, aggregate,
                                                                        maxCells=cellsCap), _RECORD_SCHEMA)
        shuffled = records.repartition(P, 'pk').sortWithinPartitions('u0', 'u1', 'u2', 'path')
        kw = {'profile': profile} if profile is not None else {}
        server = self._splitServer(sc)
        address, interval = (server.address if server else None), self._splitInterval

        def results(batches):
            from pyspark import TaskContext
            split = _SplitSignal(address, TaskContext.get().partitionId(), interval) if address else None
            for u in _unitsFromArrow(batches):
                yield from _mineWorkUnit(u, planB, minSup, None, nodeLimit, nbrB, arr, pairsB, split, keep,
                                         pairsTested)
            if split is not None:
                split.finish()
        if not self._outputDir:
            try:
                table = shuffled.mapInArrow(lambda b: _resultBatches(results(b)), 'n int, blob binary', **kw).toArrow()
            finally:
                if server:
                    server.stop()
            res = [rec for blob in table.column('blob').to_pylist() for rec in _pickle.loads(blob)]
            table = None
            self._roundTasks = [r for r in res if r[0] == 'T']
            return [r for r in res if r[0] == 'S'], [r for r in res if r[0] == 'P']

        def emit(batches):
            return _resultLines(results(batches), namesB)
        root = self._outputDir.rstrip('/')
        path, tmp = root + '/round-%d' % attempt, root + '/_arrow-round-%d' % attempt
        _deletePath(sc, path)
        _deletePath(sc, tmp)
        try:
            shuffled.mapInArrow(emit, 'kind string, line string', **kw).write.partitionBy('kind').text(tmp)
            jvm = sc._jvm
            fs = jvm.org.apache.hadoop.fs.Path(tmp).getFileSystem(sc._jsc.hadoopConfiguration())
            lines = []
            for kind in ('S', 'T'):
                if fs.exists(jvm.org.apache.hadoop.fs.Path(tmp + '/kind=' + kind)):
                    lines += sc.textFile(tmp + '/kind=' + kind).collect()
            patternsPath = jvm.org.apache.hadoop.fs.Path(tmp + '/kind=P')
            if fs.exists(patternsPath):
                fs.rename(patternsPath, jvm.org.apache.hadoop.fs.Path(path))
        finally:
            _deletePath(sc, tmp)
            if server:
                server.stop()
        import base64 as _b64
        return self._accumulated([_pickle.loads(_b64.b64decode(line)) for line in lines])

    def _memoryAwarePlan(self, sc, transactions, rankB, plan, costs):
        """
        Memory-aware planning: computes the input volume (prefix items + counts) of every work unit in one pass
        without a shuffle, and refines the units whose volume exceeds unitVolumeBudget, until every unit fits or
        cannot be split further. A unit's FP-tree has at most as many nodes as its input volume.
        """
        B = self._unitVolumeBudget
        info = {'budget': B}
        for it in range(self._maxRefinements):
            planB = sc.broadcast(plan)
            nbrB = self._genNbrB
            vols = (transactions.mapPartitions(lambda part: _unitVolumes(part, rankB, planB, nbrB))
                    .reduceByKey(_add).collectAsMap())
            planB.unpersist()
            over = [k for k, v in vols.items() if v > B]
            info.update(passes=it + 1, maxVolume=max(vols.values()) if vols else 0, unitsOverBudget=len(over),
                        units=len(vols))
            if not over:
                break
            newPlan, stuck = _refinePlan(plan, [(k, None, ()) for k in over], costs, self._numPartitions,
                                         self._scheduling, onlyFailed=False)
            if len(stuck) == len(over):
                break
            plan = newPlan
        self._memoryPlan = info
        return plan

    def _pilot(self, sc, transactions, rankB, costs, rankToItem, minSup):
        """
        Pilot mining of a random sample (adaptive planning). minSup is scaled by the sample's share of the
        transactions. The sample is mined with the plan that the current costs give (without splitting), every unit
        stopping after pilotBudget seconds. Returns item -> measured seconds (censored for the items in progress when
        a budget ran out).
        """
        t = _time.time()
        sample = transactions.sample(False, self._pilotFraction, self._seed).cache()
        nS = sample.count()
        times = {}
        if nS > 0:
            minSupS = max(1.0, minSup * nS / float(self._dbSize))
            plan = _buildPlan(costs, len(rankToItem), self._numGroups, self._distribution, None, self._maxSubSplits,
                              self._numPartitions, 'lpt')
            planB = sc.broadcast(plan)
            unitPartition = plan['unitPartition']
            budget = self._pilotBudget
            nbrB, arr, genNbrB = self._nbrB, self._arr, self._genNbrB
            stats = (sample
                     .flatMap(lambda r: _genWorkUnitRecords(r, rankB, planB, genNbrB))
                     .groupByKey(numPartitions=self._numPartitions,
                                 partitionFunc=lambda k: unitPartition.get(k, hash(k)))
                     .flatMap(lambda u: _mineWorkUnit(u, planB, minSupS, budget, None, nbrB, arr))
                     .collect())
            censored = 0
            for rec in stats:
                for r, sec in rec[6].items():
                    times[rankToItem[r]] = times.get(rankToItem[r], 0.0) + sec
                censored += rec[2] >= budget
            planB.unpersist()
            self._pilotStats = {'sampleTransactions': nS, 'measuredItems': len(times), 'censoredUnits': censored}
        sample.unpersist()
        self._stageTimes['pilot'] = _time.time() - t
        return times

    def _buildLoadStatistics(self, stats, plan, rankToItem):
        rows = []
        for rnd, (_, key, sec, nRec, nPat, nShuf, _, failure, nItems, nNodes, _, _), part, cost in stats:
            if key[0] == 0:
                desc = 'group %d' % key[1]
            else:
                desc = 'heavy %s / sub %d' % (rankToItem[key[1]], key[2])
            rows.append({'Round': rnd, 'Unit': desc, 'Partition': part, 'EstimatedCost': cost, 'Records': nRec,
                         'Patterns': nPat, 'Seconds': sec, 'ShuffledRecords': nShuf, 'ShuffledItems': nItems,
                         'TreeNodes': nNodes, 'Failed': failure is not None})
        df = _pd.DataFrame(rows, columns=['Round', 'Unit', 'Partition', 'EstimatedCost', 'Records', 'Patterns',
                                          'Seconds', 'ShuffledRecords', 'ShuffledItems', 'TreeNodes', 'Failed'])
        self._unitStats = df.sort_values('Seconds', ascending=False).reset_index(drop=True)
        first = df[df['Round'] == df['Round'].min()] if len(df) else df
        perPart = first.groupby('Partition')['Seconds'].sum() if len(first) else _pd.Series(dtype=float)
        records = int(df['Records'].sum()) if len(df) else 0
        self._summary = {
            'numItems': len(rankToItem),
            'numUnits': len(df),
            'heavyItems': {rankToItem[x]: S for x, S in plan['heavy'].items()},
            'shuffledRecords': records,
            'replicationFactor': records / float(self._dbSize) if self._dbSize else 0.0,
            'shuffledRecordsAfterAggregation': int(df['ShuffledRecords'].sum()) if len(df) else 0,
            'shuffledItems': int(df['ShuffledItems'].sum()) if len(df) else 0,
            'treeNodes': int(df['TreeNodes'].sum()) if len(df) else 0,
            'maxUnitNodes': int(df['TreeNodes'].max()) if len(df) else 0,
            'pairScan': dict(self._pairStats),
            'feedbackItems': getattr(self, '_feedbackItems', 0),
            'costFeatures': dict(getattr(self, '_costFeatureStats', {})),
            'pilot': dict(self._pilotStats),
            'graphSampledRecords': plan.get('graphSampledRecords'),
            'memoryPlan': dict(getattr(self, '_memoryPlan', {})),
            'rounds': list(getattr(self, '_roundInfo', [])),
            'failedUnits': int(df['Failed'].sum()) if len(df) else 0,
            'maxUnitSeconds': float(df['Seconds'].max()) if len(df) else 0.0,
            'partitionImbalance': float(perPart.max() / perPart.mean()) if len(perPart) and perPart.mean() > 0
            else 1.0,
            'stageSeconds': dict(self._stageTimes),
            'sparkFeatures': dict(getattr(self, '_featureInfo', {})),
            'workSplitting': list(getattr(self, '_splitInfo', [])),
        }

    # ---------------------------------------------------------------- results
    def getItemTimes(self):
        """Measured mining time (seconds) of every frequent item of the last run: input for costFeedback."""
        return dict(self._itemTimes)

    def saveItemTimes(self, path):
        """Write the measured mining time of every frequent item of the last run to a JSON file.

        The file can be passed as ``costFeedback`` to a later run.

        Parameters
        ----------
        path : str or os.PathLike
            Name of the JSON file.
        """
        import json as _json
        with open(path, 'w', encoding='utf-8') as fh:
            _json.dump(self._itemTimes, fh)

    def getLoadStatistics(self):
        """Return the load statistics of the last mining run.

        Returns
        -------
        tuple of (dict, pandas.DataFrame)
            A summary with the replication factor (shuffled records divided by transactions), the partition imbalance
            (maximum divided by mean busy time of the Spark partitions of the mining stage), the split heavy items and
            the time of every stage, and a data frame with one row per work unit.
        """
        return self._summary, self._unitStats

    def getNetworkStatistics(self):
        """Return the network load of the last mining run.

        Sizes are bytes (1 MB = 1e6 bytes) and bandwidths bytes per second. Reading the input file from a shared file
        system is not counted. The method needs the Spark UI (on by default) and must be called after :meth:`mine` and
        before the SparkContext is stopped. The keys of the result are::

            networkBytes               shuffleRemoteBytes + resultBytes + broadcastBytes; results and broadcasts count
                                       only when executors run on other machines than the driver
            averageBandwidth           networkBytes / runtime: a mean over the whole run, not the peak
            shuffleRemoteBytes         shuffle data fetched from another machine
            shuffleLocalBytes          shuffle data read on the same machine (no network traffic)
            shuffleWriteBytes          shuffle data written by the map tasks
            resultBytes                task results sent to the driver
            broadcastBytes             broadcast variables x executors on other machines (upper estimate)
            shuffleFetchWaitSeconds    time that the tasks waited for remote shuffle blocks, summed over all tasks
            phases                     the shuffle and result values per phase, with its seconds and
                                       averageShuffleBandwidth = shuffleRemoteBytes / seconds
            driverHostSentBytes,       traffic of the network interfaces of the driver's machine during the run,
            driverHostReceivedBytes    including that of all other processes; not part of networkBytes
            executors, hosts, notes    executors and machines that ran tasks, and what could not be measured

        Returns
        -------
        dict
            The statistics described above.

        Raises
        ------
        RuntimeError
            If :meth:`mine` has not been called.
        """
        if getattr(self, '_networkStatistics', None) is None:
            run = getattr(self, '_networkRun', None)
            if run is None:
                raise RuntimeError("call mine() first")
            self._networkStatistics = _collectNetworkStatistics(run[0], run[1], self._startTime, self.getRuntime(),
                                                                self._stageTimes)
        return self._networkStatistics

    def getMemoryStatistics(self):
        """Return the memory of the whole algorithm in the last mining run, in bytes.

        Unlike :meth:`getMemoryRSS`, the result covers the driver JVM, the executors and their Python workers. The
        executor values come from Spark's REST API and need the Spark UI and, for the RSS values,
        ``spark.executor.processTreeMetrics.enabled=true`` (set by default when this class creates the SparkContext).
        The keys of the result are::

            driverPythonPeakRSS        peak RSS of the driver's Python process
            driverProcessTreePeakRSS   peak of the summed RSS of the driver's process tree (its JVM and, in local and
                                       local-cluster mode, every executor and Python worker), sampled every 100 ms: in
                                       local mode the simultaneous peak of the whole algorithm
            executors                  per executor id: peak jvmRSS, pythonRSS (all its Python workers), otherRSS,
                                       totalRSS, jvmHeap and jvmOffHeap over the stages of this run
            executorsPeakRSS           sum of the executors' totalRSS
            driverJVMPeakRSS           peak RSS of the driver JVM when it runs no tasks (cluster modes)
            totalPeakRSS               driverPythonPeakRSS + executorsPeakRSS (+ driverJVMPeakRSS): the memory of the
                                       whole algorithm; with several executors an upper bound, since their peaks need
                                       not coincide
            stages, notes              number of stage attempts read, and remarks on what could not be measured

        Returns
        -------
        dict
            The statistics described above.

        Raises
        ------
        RuntimeError
            If :meth:`mine` has not been called.
        """
        if getattr(self, '_memoryStatistics', None) is None:
            run = getattr(self, '_memoryRun', None)
            if run is None:
                raise RuntimeError("call mine() first")
            self._memoryStatistics = _collectMemoryStatistics(self._getSparkContext(), run[0], run[1])
        return self._memoryStatistics

    def getMemoryUSS(self):
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """
        return self._memoryUSS

    def getMemoryRSS(self):
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """
        return self._memoryRSS

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """
        return self._endTime - self._startTime

    _energy = None
    _energyMethod = None

    def getEnergyConsumed(self):
        """Return the energy consumed by the latest mining run, in joules (None before mining).

        It is measured with the RAPL counters of the processor where they can be read and otherwise estimated from
        the processor time of the driver and of its descendants, which include the executors in local mode but
        not executors on other machines; :meth:`getEnergyMethod` says which. See :mod:`PAMI._energy`.

        Returns
        -------
        float or None
            Energy in joules.
        """
        return self._energy

    def getEnergyMethod(self):
        """Return how :meth:`getEnergyConsumed` was obtained: 'measured', 'estimated', or None before mining.

        Returns
        -------
        str or None
        """
        return self._energyMethod

    def getParameters(self):
        """Return the parameters of the constructor and their values.

        The values are those given by the user, before the algorithm converts them, and the default value for a
        parameter that was not given; the default of ``timeout`` is the time limit in effect, which the environment
        variable ``PAMI_MINING_TIMEOUT`` can set. The dict is new in every call, whereas the values are not copied.

        Returns
        -------
        dict
            {canonical parameter name: value}, in the order of the signature.
        """
        parameters = dict(self._parameters)
        if parameters['timeout'] is _UNSET:
            parameters['timeout'] = self._timeout
        return parameters

    def getNumberOfCandidates(self):
        """Return the number of candidates tested in the latest run.

        A candidate is counted each time the support of a pattern is computed and compared with minSup: every item
        in the item scan, every pair of frequent items in an exact pair scan, every item of a conditional pattern
        base whose local support is counted, every pair of the items of an FP-array, and, in a sub-unit of a split
        item x without an exact pair scan, every pair {x, y} of its items y. The executors report the counts of
        their completed work with their statistics. The count is 0 before mining.

        Returns
        -------
        int
            Number of candidates tested.
        """
        return self._numCandidates

    def getCandidatePatterns(self):
        """Return the distinct candidates tested in the latest run, including rejected candidates.

        The candidates are kept only when the class was constructed with ``keepCandidates=True``; otherwise a warning
        is issued and the list is empty (use :meth:`getNumberOfCandidates` for their number). A candidate is a tuple
        of item names, from the least to the most frequent item. The method is defined here, rather than inherited
        from PAMI's candidate mixin, because this module is self-contained so that it can be shipped to executors
        without PAMI.

        Returns
        -------
        list
            The candidates of the latest run, in the order in which they reached the driver.
        """
        if self._candidates is None:
            if self._numCandidates:
                import warnings as _warnings
                _warnings.warn('ADFPGrowth counted %d candidates but did not keep them; construct it with '
                               'keepCandidates=True to keep them.' % self._numCandidates, stacklevel=2)
            return []
        return list(self._candidates)

    def getPatterns(self):
        """Return the frequent patterns found by the last call of :meth:`mine`.

        With ``outputDir``, the patterns are read back from the files written by the executors on the first call, which
        brings the whole output to the driver.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the support of the pattern (int).
        """
        if self._outputDir and not self._patternsLoaded:
            sc = self._getSparkContext()
            self._finalPatterns = {}
            for line in sc.textFile(self._outputDir.rstrip('/') + '/*').collect():
                pattern, sup = line.rsplit(':', 1)
                self._finalPatterns[pattern] = _number(sup)
            self._patternsLoaded = True
        return self._finalPatterns

    def getPatternsAsDataFrame(self):
        """Return the frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by ``sep``) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """
        data = [[k.replace('\t', ' '), v] for k, v in self.getPatterns().items()]
        return _pd.DataFrame(data, columns=['Patterns', 'Support'])

    @_renamedParameters('oFile')
    def save(self, outFile, fileFormat='csv'):
        """Write the frequent patterns to a file.

        Every format holds the columns ``Patterns`` and ``Support``: ``'csv'`` (comma-separated with a header, the items
        of a pattern separated by a space), ``'tsv'``, ``'txt'`` (one pattern per line, ``item1<tab>item2:support``),
        ``'json'`` (JSON lines), the columnar formats ``'parquet'``, ``'orc'``, ``'arrow'``, ``'feather'`` and ``'avro'``,
        ``'xlsx'``, ``'pickle'`` (a pickle of the dict) and ``'rdd'`` (a directory written by ``RDD.saveAsPickleFile``).
        When the patterns were written to ``outputDir`` and not read back, csv, tsv, txt, json, parquet, orc and rdd are
        written by the executors as a directory of part files.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file (or directory).
        fileFormat : str, default='csv'
            One of the formats above; the aliases jsonl, ndjson, text, ipc, pkl, xls, excel and parq are accepted.

        Raises
        ------
        ValueError
            If the format is not supported.
        """
        fmt = str(fileFormat).lower().lstrip('.')
        fmt = {'jsonl': 'json', 'ndjson': 'json', 'text': 'txt', 'ipc': 'arrow', 'pkl': 'pickle',
               'xls': 'xlsx', 'excel': 'xlsx', 'parq': 'parquet'}.get(fmt, fmt)
        if fmt not in _OUTPUT_FORMATS:
            raise ValueError("Unsupported output format '%s'. Supported: %s" % (fileFormat, ', '.join(_OUTPUT_FORMATS)))
        self._oFile = outFile
        if self._outputDir and not self._patternsLoaded and fmt in ('csv', 'tsv', 'txt', 'json', 'parquet', 'orc',
                                                                     'rdd'):
            self._saveDistributed(outFile, fmt)
            return
        patterns = self.getPatterns()
        if fmt == 'txt':
            with open(outFile, 'w', encoding='utf-8') as writer:
                for pattern, sup in patterns.items():
                    writer.write("%s:%s\n" % (pattern, sup))
            return
        if fmt in ('csv', 'tsv'):
            import csv as _csvmod
            with open(outFile, 'w', newline='', encoding='utf-8') as fh:
                w = _csvmod.writer(fh, delimiter=',' if fmt == 'csv' else '\t')
                w.writerow(['Patterns', 'Support'])
                for pattern, sup in patterns.items():
                    w.writerow([pattern.replace('\t', ' '), sup])
            return
        if fmt == 'json':
            import json as _json
            with open(outFile, 'w', encoding='utf-8') as fh:
                for items, sup in _patternRows(patterns):
                    fh.write(_json.dumps({'Patterns': items, 'Support': sup}) + '\n')
            return
        if fmt == 'pickle':
            import pickle as _pickle
            with open(outFile, 'wb') as fh:
                _pickle.dump(dict(patterns), fh)
            return
        if fmt == 'xlsx':
            if len(patterns) > 1048575:
                raise ValueError("%d patterns exceed the row limit of an Excel worksheet; use another format"
                                 % len(patterns))
            from PAMI._databaseIO import saveTable as _saveTable
            _saveTable(self.getPatternsAsDataFrame(), outFile, "xlsx")
            return
        if fmt == 'rdd':
            sc = self._getSparkContext()
            _deletePath(sc, outFile)
            sc.parallelize(_patternRows(patterns), max(1, int(self._numWorkers))).saveAsPickleFile(outFile)
            return
        rows = _patternRows(patterns)
        if fmt == 'avro':
            import fastavro as _fastavro
            schema = {'type': 'record', 'name': 'FrequentPattern',
                      'fields': [{'name': 'Patterns', 'type': {'type': 'array', 'items': 'string'}},
                                 {'name': 'Support', 'type': 'long'}]}
            with open(outFile, 'wb') as fh:
                _fastavro.writer(fh, _fastavro.parse_schema(schema),
                                 ({'Patterns': i, 'Support': int(s)} for i, s in rows))
            return
        import pyarrow as _pa
        table = _pa.table({'Patterns': _pa.array([r[0] for r in rows], _pa.list_(_pa.string())),
                           'Support': _pa.array([int(r[1]) for r in rows], _pa.int64())})
        if fmt == 'parquet':
            import pyarrow.parquet as _pq
            _pq.write_table(table, outFile)
        elif fmt == 'orc':
            import pyarrow.orc as _orc
            _orc.write_table(table, outFile)
        elif fmt == 'feather':
            import pyarrow.feather as _feather
            _feather.write_feather(table, outFile)
        else:                                                         # arrow: IPC file format
            import pyarrow.ipc as _ipc
            with _pa.OSFile(outFile, 'wb') as sink:
                with _ipc.new_file(sink, table.schema) as writer:
                    writer.write_table(table)

    def _saveDistributed(self, oFile, fmt):
        """Executors convert the pattern files of outputDir into oFile (a directory of part files)."""
        sc = self._getSparkContext()
        _deletePath(sc, oFile)
        lines = sc.textFile(self._outputDir.rstrip('/') + '/*')
        if fmt == 'txt':
            lines.saveAsTextFile(oFile)
            return
        rows = lines.map(_parsePatternLine)
        if fmt == 'rdd':
            rows.saveAsPickleFile(oFile)
            return
        from pyspark.sql import SparkSession
        from pyspark.sql.types import StructType, StructField, ArrayType, StringType, LongType
        spark = SparkSession.builder.getOrCreate()
        schema = StructType([StructField('Patterns', ArrayType(StringType())), StructField('Support', LongType())])
        df = spark.createDataFrame(rows.map(lambda r: (r[0], int(r[1]))), schema)
        if fmt in ('csv', 'tsv'):
            from pyspark.sql.functions import concat_ws
            df = df.withColumn('Patterns', concat_ws(' ', 'Patterns'))
            df.write.option('header', True).option('sep', ',' if fmt == 'csv' else '\t').csv(oFile)
        else:
            getattr(df.write, fmt)(oFile)

    def printResults(self):
        """Print the number of frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())
        try:
            print(_networkReport(self.getNetworkStatistics()))
        except Exception:
            pass
        if self._summary:
            s = self._summary
            print("Work units: %d, split heavy items: %d, replication factor: %.2f, partition imbalance: %.2f"
                  % (s['numUnits'], len(s['heavyItems']), s['replicationFactor'], s['partitionImbalance']))


# minSup must be greater than 0 (PAMI._thresholds); the other min.../max... parameters are settings of the
# distributed engine, such as maxRetries, for which 0 can be meaningful, so they are not checked
from PAMI._thresholds import checkingThresholds as _checkingThresholds  # noqa: E402
ADFPGrowth.__init__ = _checkingThresholds(ADFPGrowth.__init__, names=('minSup',))

DFPgrowthSparkFeatures = ADFPGrowth              # name used in the experiments of the paper
FPGrowthSpark = ADFPGrowth                       # name of the earlier version


if __name__ == "__main__":
    _args = _sys.argv[1:]
    _fmt = 'csv'
    if len(_args) >= 5 and _args[-1].lower().lstrip('.') in _OUTPUT_FORMATS + ('jsonl', 'pkl', 'ipc', 'text'):
        _fmt = _args.pop()
    if len(_args) in (4, 5):
        _sep = _args[4] if len(_args) == 5 else '\t'
        _ap = ADFPGrowth(_args[0], _args[2], int(_args[3]), _sep)
        _ap.mine()
        _ap.save(_args[1], _fmt)
        _ap.printResults()
    else:
        print("Usage: python3 ADFPGrowth.py <inputFile> <outputFile> <minSup> <numWorkers> [sep] [outputFormat]")
        print("Input formats (from the extension): " + ', '.join(sorted(_INPUT_EXTENSIONS)))
        print("Output formats: " + ', '.join(_OUTPUT_FORMATS) + " (default csv)")
        _sys.exit(1)
