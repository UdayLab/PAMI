# The engine shared by the Apache Spark algorithms of this folder (parallelFPGrowth and parallelECLAT).
#
# It applies the load-balanced, memory-aware planning of the distributed periodic-frequent miner DPF-growth to
# frequent pattern mining. A frequent pattern has a support
# and no periodicity, so the timestamps of DPF-growth become counts:
#
#   Stage 1  item scan        every partition counts its items; one number per item and partition is shuffled.
#                             (Support is additive, so the order-aware periodicity summaries of DPF-growth are not
#                             needed: the counts may be combined in any order.)
#   Stage 2  cost model       the work of an item is estimated by the size of its conditional pattern base, optionally
#                             from a sample, and corrected by measured times (an earlier run, or a pilot run).
#   Stage 3  plan (driver)    items are packed into groups (lpt, contiguous, graph or modulo), the search space of a
#                             heavy item is split into sub-units, the work units are placed on the Spark partitions
#                             by LPT, and the units that exceed a memory budget are refined before mining.
#   Stage 4  mining           every transaction sends one prefix to every work unit that needs it; a unit mines its
#                             patterns locally, with an FP-tree (parallelFPGrowth) or with the tidsets of its
#                             conditional databases (parallelECLAT). A unit that runs out of memory keeps the patterns
#                             it has completed, and only its remaining work is planned again with finer units.
#
# Every pattern has exactly one responsible work unit, so every frequent pattern is reported exactly once and no
# merge step is needed.
#
# The functions that run on the executors are module-level functions that need only the Python standard library and
# PySpark, so that the module can be shipped to workers on which PAMI is not installed (see _shipSources).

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
"""

import time as _time
import math as _math
import heapq as _heapq
import json as _json
import os as _os
import sys as _sys
from bisect import bisect_left as _bisect_left
from collections import defaultdict as _defaultdict
from operator import add as _add

from PAMI.frequentPattern import _tidsets
from PAMI._minerBase import TabularPatternMiner as _TabularPatternMiner
from PAMI import _sparkStorage as _storage
from PAMI._thresholds import proportion as _proportion

try:
    from pyspark.accumulators import AccumulatorParam as _AccumulatorParam
except ImportError:  # pragma: no cover
    _AccumulatorParam = object


# ======================================================================================================================
# Executor-side helpers. They are module-level functions (not methods) so that Spark does not try to serialise the
# algorithm object (which holds the non-picklable SparkContext).
# ======================================================================================================================

def _cleanItems(items):
    """Strips the items, drops the empty ones and the duplicates (the first occurrence is kept)."""
    out = {}
    for item in items:
        if item is None:
            continue
        text = item.strip() if type(item) is str else str(item).strip()
        if text:
            out[text] = None
    return list(out)


def _parseLine(line, sep):
    """Converts one line "item1<sep>item2..." into [items]. An item occurs at most once in a transaction."""
    return list(dict.fromkeys(filter(None, map(str.strip, line.split(sep)))))


# ---------------------------------------------------------------------------------------------------------------------
# Stage 1: item scan
# ---------------------------------------------------------------------------------------------------------------------

def _localItemCounts(iterator):
    """
    Support of every item inside one partition. Only these counts (at most one per item and partition) are shuffled.
    Support is a sum, so the counts of an item can be combined in any order (reduceByKey).
    """
    counts = {}
    for items in iterator:
        for item in items:
            counts[item] = counts.get(item, 0) + 1
    return iter(counts.items())


# ---------------------------------------------------------------------------------------------------------------------
# Stage 2: cost model
# ---------------------------------------------------------------------------------------------------------------------

def _frequentItemsAndCount(iterator, minSup):
    """
    The frequent (item, support) pairs of one partition of the reduced item counts, followed by the record
    (None, number of items of the partition): every item of the database is a candidate of length one, and its
    number is obtained in the same job as the frequent items, without collecting the infrequent ones.
    """
    n = 0
    for kv in iterator:
        n += 1
        if kv[1] >= minSup:
            yield kv
    yield None, n


def _rankTransaction(items, rank):
    return sorted([rank[i] for i in items if i in rank])


def _partitionItemCosts(iterator, rankB):
    """
    Estimated mining cost of every item = size of its conditional pattern base, i.e. the sum over the
    transactions containing the item of the length of the prefix that ends at the item.
    """
    rank = rankB.value
    cost = _defaultdict(int)
    for items in iterator:
        for j, r in enumerate(_rankTransaction(items, rank)):
            cost[r] += j + 1
    return iter(cost.items())


# ---------------------------------------------------------------------------------------------------------------------
# Stage 3: generation of work-unit records
#   key (0, g)    -> ordinary group g: mines the patterns whose least frequent item is assigned to g
#   key (1, x, s) -> sub-unit s of a heavy item x: mines the patterns {x} U Y whose least frequent item other than x
#                    belongs to sub-group s of x's conditional database (recursive group-dependent partitioning)
# ---------------------------------------------------------------------------------------------------------------------

def _genWorkUnitRecords(items, rankB, planB):
    """
    Records of one transaction: at most one prefix for every work unit. plan['groupOf'][r] is the group of a non-heavy
    item (None: the item has no unit in this round), plan['heavy'][x] the modulus S_x of a split item and
    plan['active'][x] (optional) the residues of x that have a unit in this round.
    """
    ranked = _rankTransaction(items, rankB.value)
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
                out.append(((0, g), ranked[:j + 1]))
        else:
            act = active.get(r)
            seenSub = set()
            for k in range(j - 1, -1, -1):
                s = ranked[k] % S
                if s not in seenSub and (act is None or s in act):
                    seenSub.add(s)
                    out.append(((1, r, s), ranked[:k + 1]))
    return out


def _unitVolumes(iterator, rankB, planB):
    """Memory-aware planning: input volume (prefix items + one count) of every work unit in one partition."""
    vol = _defaultdict(int)
    for items in iterator:
        for key, path in _genWorkUnitRecords(items, rankB, planB):
            vol[key] += len(path) + 1
    return iter(vol.items())


def _aggregatedWorkUnitRecords(iterator, rankB, planB, maxEntries=200000):
    """
    Map-side prefix aggregation: the records of one partition that go to the same work unit with the same prefix are
    merged into one record (prefix, count) before the shuffle. An FP-tree stores a path once together with the number
    of transactions that end at it, so the merged record builds exactly the same tree, but it is shuffled and
    inserted once. The buffer is flushed when it holds maxEntries distinct (unit, prefix) pairs, which bounds the
    memory of a map task.
    """
    buf = {}
    for items in iterator:
        for key, path in _genWorkUnitRecords(items, rankB, planB):
            k = (key, tuple(path))
            buf[k] = buf.get(k, 0) + 1
        if len(buf) >= maxEntries:
            for (key, path), count in buf.items():
                yield key, (path, count)
            buf = {}
    for (key, path), count in buf.items():
        yield key, (path, count)


class _BudgetExceeded(Exception):
    """Raised inside pilot mining when a work unit exceeds its time budget."""
    pass


def _charge(guard, amount):
    """Adds `amount` to the memory held by a work unit and stops the unit when it exceeds its budget."""
    guard[0] += amount
    if guard[0] > guard[1]:
        raise MemoryError("work unit exceeds its node budget")


# ---------------------------------------------------------------------------------------------------------------------
# Local mining with an FP-tree (parallelFPGrowth)
# ---------------------------------------------------------------------------------------------------------------------

class _Node:
    """An FP-tree node. Counts are kept only at the tail node of a record (and pushed up while mining)."""
    __slots__ = ('item', 'parent', 'children', 'count')

    def __init__(self, item, parent):
        self.item = item
        self.parent = parent
        self.children = {}
        self.count = 0


class _FPTree:
    """
    Frequent-pattern tree with a header table (item -> list of nodes). An optional guard [aliveNodes, limit],
    shared by the tree of a work unit and the conditional trees built from it, raises MemoryError when the unit holds
    more than `limit` nodes, so that a unit that does not fit is stopped before the Python worker runs out of memory.
    """

    def __init__(self, guard=None):
        self.root = _Node(None, None)
        self.header = _defaultdict(list)
        self.size = 0
        self.guard = guard

    def addTransaction(self, path, count):
        cur = self.root
        header = self.header
        created = 0
        for item in path:
            children = cur.children
            child = children.get(item)
            if child is None:
                child = children[item] = _Node(item, cur)
                header[item].append(child)
                created += 1
            cur = child
        cur.count += count
        if created:
            self.size += created
            if self.guard is not None:
                _charge(self.guard, created)


def _tested(tally, pattern, items):
    """
    Counts the candidates pattern + (y,), y in items, whose supports were computed and compared with minSup. tally is
    [count, list of the candidates or None (not kept)].
    """
    tally[0] += len(items)
    if tally[1] is not None:
        tally[1].extend([pattern + (y,) for y in items])


def _mineItem(nodes, item, prefix, minSup, out, deadline=None, guard=None, tally=None):
    """
    Reports pattern prefix + (item,) if it is frequent and mines its conditional tree. The support of the pattern
    was counted as a candidate where it was first computed (the item scan, the conditional pattern base of prefix,
    or the work unit of a split item), so it is not counted again here.
    """
    sup = 0
    for n in nodes:
        sup += n.count
    if sup >= minSup:
        pattern = prefix + (item,)
        out.append((pattern, sup))
        _mineConditional(nodes, pattern, minSup, out, deadline, guard, tally)


def _removeItem(tree, item, nodes):
    """Pushes the counts of an item's nodes to their parents and removes the nodes (bottom-up mining)."""
    for n in nodes:
        parent = n.parent
        if parent.item is not None:
            parent.count += n.count
        del parent.children[item]
    del tree.header[item]


def _mineTree(tree, prefix, minSup, out, deadline=None, guard=None, tally=None):
    """
    Pattern-growth mining of an FP-tree. Items are processed bottom-up (least frequent first). After an item is
    processed, the counts of its nodes are pushed to their parents and the nodes are removed from the tree.

    :param deadline: when given (pilot mining), _BudgetExceeded is raised once time.time() passes it
    :param guard: node guard of the work unit (see _FPTree)
    :param tally: [count, kept candidates or None] of the candidates, or None (not counted, pilot mining)
    """
    for item in sorted(tree.header.keys(), reverse=True):
        nodes = tree.header[item]
        if deadline is not None and _time.time() > deadline:
            raise _BudgetExceeded()
        _mineItem(nodes, item, prefix, minSup, out, deadline, guard, tally)
        _removeItem(tree, item, nodes)


def _mineConditional(nodes, pattern, minSup, out, deadline=None, guard=None, tally=None):
    """
    Builds the conditional FP-tree of `pattern` from the prefix paths of its nodes and mines it recursively. The
    local support of every item of the conditional pattern base is computed and compared with minSup: each such item
    y is the candidate pattern + (y,).
    """
    base = []
    itemCount = {}
    for n in nodes:
        path = []
        p = n.parent
        while p.item is not None:
            path.append(p.item)
            p = p.parent
        if not path:
            continue
        path.reverse()
        count = n.count
        base.append((path, count))
        for i in path:
            itemCount[i] = itemCount.get(i, 0) + count

    if tally is not None:
        _tested(tally, pattern, itemCount)
    good = {i for i, c in itemCount.items() if c >= minSup}
    if not good:
        return

    condTree = _FPTree(guard)
    try:
        if len(good) == len(itemCount):
            for path, count in base:
                condTree.addTransaction(path, count)
        else:
            for path, count in base:
                fpath = [i for i in path if i in good]
                if fpath:
                    condTree.addTransaction(fpath, count)
        _mineTree(condTree, pattern, minSup, out, deadline, guard, tally)
    finally:
        if guard is not None:
            guard[0] -= condTree.size


class _TreeUnit:
    """The local database of a work unit of parallelFPGrowth: one FP-tree."""

    def __init__(self, isOwn, guard):
        self.tree = _FPTree(guard)
        self.guard = guard

    def add(self, path, count):
        self.tree.addTransaction(path, count)

    def items(self):
        # every item has to be processed, also the ones the unit does not report, to push their counts up
        return list(self.tree.header)

    def mineItem(self, item, prefix, minSup, out, deadline, tally):
        _mineItem(self.tree.header[item], item, prefix, minSup, out, deadline, self.guard, tally)

    def removeItem(self, item):
        _removeItem(self.tree, item, self.tree.header[item])


# ---------------------------------------------------------------------------------------------------------------------
# Local mining with tidsets (parallelECLAT)
# ---------------------------------------------------------------------------------------------------------------------

def _eclat(members, prefix, minSup, size, out, deadline, guard, tally):
    """
    ECLAT on one equivalence class. Every member (item, tidset, support) is frequent together with `prefix`; the
    members are in decreasing order of rank, and a member is extended with the members after it, so the items of a
    pattern are produced from the least frequent to the most frequent, as in pattern growth.

    :param size: gives the support of a tidset (number of ones of a bitset, length of a set, or the total count of
                 the records of a set when the records were aggregated)
    :param tally: [count, kept candidates or None] of the candidates, or None (not counted, pilot mining); every
                  join pattern + (other,) is a candidate
    """
    count = len(members)
    for i in range(count):
        if deadline is not None and _time.time() > deadline:
            raise _BudgetExceeded()
        item, tids, support = members[i]
        pattern = prefix + (item,)
        out.append((pattern, support))
        if tally is not None:
            tally[0] += count - i - 1
            if tally[1] is not None:
                tally[1].extend([pattern + (members[j][0],) for j in range(i + 1, count)])
        children = []
        held = 0
        for j in range(i + 1, count):
            other, otherTids, _ = members[j]
            common = tids & otherTids
            commonSupport = size(common)
            if commonSupport >= minSup:
                children.append((other, common, commonSupport))
                held += commonSupport
        if children:
            if guard is not None:
                _charge(guard, held)
            try:
                _eclat(children, pattern, minSup, size, out, deadline, guard, tally)
            finally:
                if guard is not None:
                    guard[0] -= held


class _VerticalUnit:
    """
    The local database of a work unit of parallelECLAT. Every distinct prefix that the unit receives is stored once,
    with the number of transactions that sent it (as an FP-tree stores a path once), together with the list of the
    prefixes of every item that the unit reports. An item is mined from its conditional database, the parts of its
    prefixes that end before the item: the conditional database is turned into tidsets over the local numbers 0..n-1
    of these prefixes, so a tidset is never longer than the support of the item, and the tidsets are mined by ECLAT.
    The tidsets are bitsets or sets, whichever is expected to be faster (see PAMI/frequentPattern/_tidsets.py); when
    a prefix of the item stands for several transactions a tidset is a set, and its support is the total count of
    its prefixes.

    The guard counts the items of the stored prefixes and the transaction identifiers of the tidsets that are alive.
    """

    def __init__(self, isOwn, guard):
        self.index = {}                           # distinct prefix -> its number
        self.paths = []
        self.counts = []
        self.weighted = False
        self.occurrences = _defaultdict(list)     # item reported by the unit -> numbers of its prefixes
        self.isOwn = isOwn
        self.guard = guard

    def add(self, path, count):
        if type(path) is not tuple:
            path = tuple(path)
        number = self.index.get(path)
        if number is not None:
            self.counts[number] += count
            return
        number = self.index[path] = len(self.paths)
        self.paths.append(path)
        self.counts.append(count)
        own = 0
        isOwn = self.isOwn
        occurrences = self.occurrences
        for item in path:
            if isOwn(item):
                occurrences[item].append(number)
                own += 1
        if self.guard is not None:
            _charge(self.guard, len(path) + own)

    def items(self):
        # called once, when all records have arrived
        self.index = None
        self.weighted = len(self.counts) != sum(self.counts)
        return list(self.occurrences)

    def mineItem(self, item, prefix, minSup, out, deadline, tally):
        records = self.occurrences[item]
        paths = self.paths
        weights = None
        support = len(records)
        if self.weighted:
            counts = self.counts
            weights = [counts[r] for r in records]
            if sum(weights) == support:              # every prefix of this item stands for one transaction
                weights = None
            else:
                support = sum(weights)
        if support < minSup:
            return
        pattern = prefix + (item,)
        out.append((pattern, support))

        # the conditional database of the pattern, stored vertically: item -> local numbers of its records
        tidLists = _defaultdict(list)
        entries = 0
        for local, r in enumerate(records):
            path = paths[r]
            end = _bisect_left(path, item)
            entries += end
            for k in range(end):
                tidLists[path[k]].append(local)
        if not tidLists:
            return
        guard = self.guard
        if guard is not None:
            _charge(guard, entries)
        try:
            if tally is not None:
                _tested(tally, pattern, tidLists)
            if weights is None:
                frequent = [(other, tids, len(tids)) for other, tids in tidLists.items() if len(tids) >= minSup]
                del tidLists
                if not frequent:
                    return
                n = len(records)
                if _tidsets.preferBitsets([m[2] for m in frequent], n):
                    members = [(other, _tidsets.toBitset(tids, n), sup) for other, tids, sup in frequent]
                    size = _tidsets.bitCount
                else:
                    members = [(other, set(tids), sup) for other, tids, sup in frequent]
                    size = len
            else:
                getWeight = weights.__getitem__

                def size(tids):
                    return sum(map(getWeight, tids))
                members = []
                for other, tids in tidLists.items():
                    sup = size(tids)
                    if sup >= minSup:
                        members.append((other, set(tids), sup))
                del tidLists
                if not members:
                    return
            members.sort(key=lambda m: m[0], reverse=True)
            _eclat(members, pattern, minSup, size, out, deadline, guard, tally)
        finally:
            if guard is not None:
                guard[0] -= entries

    def removeItem(self, item):
        del self.occurrences[item]


_UNITS = {'fpgrowth': _TreeUnit, 'eclat': _VerticalUnit}


def _mineWorkUnit(unitRecord, planB, minSup, miner='fpgrowth', budget=None, nodeLimit=None, keepCandidates=False):
    """
    Builds the local database of one work unit and mines it, as a generator. Pattern records ('P', pattern, support)
    are produced after every top-level item, so a unit never holds more output than that of one item; the last
    record is the statistics record
    ('S', key, seconds, numTransactionRecords, numPatterns, numShuffledRecords, itemSeconds, failure).
    itemSeconds maps the rank of every item whose patterns the unit reports to the time spent on them (for a sub-unit
    of a heavy item x, everything is attributed to x). Records are prefixes or, with map-side prefix aggregation,
    (prefix, count) pairs. Before the statistics record, the unit produces the record ('N', key, numCandidates), the
    number of candidates of its completed top-level items (every pattern whose support it computed and compared with
    minSup, except the 1-patterns, which are counted in the item scan; in a sub-unit of a split item x, the patterns
    {x, y} of its items y are counted); with keepCandidates, a record ('C', itemset) follows the patterns of a
    top-level item for every candidate of the item.
    With a time budget (pilot mining) no patterns are produced, and mining stops when the budget is used up; the item
    in progress is then reported with the time it used so far (a censored measurement).
    With a node limit, a unit that needs more memory stops with failure = (phase, item, doneItems): phase is 'build'
    or 'mine', item the top-level item in progress, and doneItems the top-level items whose patterns are complete and
    have been produced. A real MemoryError (e.g. under spark.executor.pyspark.memory) is handled the same way.
    """
    start = _time.time()
    key, records = unitRecord
    plan = planB.value
    guard = [0, nodeLimit] if nodeLimit else None
    numRecords = numShuffled = numPatterns = numCandidates = 0
    itemTimes = {}
    done = []
    phase, current, failure = 'build', None, None
    unit = None
    try:
        if key[0] == 0:
            groupOf, group = plan['groupOf'], key[1]

            def isOwn(i):
                return groupOf[i] == group
            prefix = tuple()
        else:
            S, residue = plan['heavy'][key[1]], key[2]

            def isOwn(i):
                return i % S == residue
            prefix = (key[1],)
        unit = _UNITS[miner](isOwn, guard)
        for record in records:
            numShuffled += 1
            if type(record) is tuple:                    # (prefix, count) of map-side prefix aggregation
                unit.add(record[0], record[1])
                numRecords += record[1]
            else:
                unit.add(record, 1)
                numRecords += 1
        items = unit.items()
        allowed = {i for i in items if isOwn(i)}
        skip = plan.get('skip', {}).get(key)
        if skip:
            allowed -= set(skip)
        phase = 'mine'
        deadline = None if budget is None else _time.time() + budget
        for item in sorted(items, reverse=True):
            if item in allowed:
                if deadline is not None and _time.time() > deadline:
                    break
                current = item
                found = []
                tally = None if budget is not None else [0, [] if keepCandidates else None]
                if tally is not None and key[0] == 1:
                    _tested(tally, prefix, (item,))          # the pair {x, item} is tested by this sub-unit
                t0 = _time.time()
                try:
                    unit.mineItem(item, prefix, minSup, found, deadline, tally)
                except _BudgetExceeded:
                    itemTimes[item] = itemTimes.get(item, 0.0) + _time.time() - t0
                    break
                itemTimes[item] = itemTimes.get(item, 0.0) + _time.time() - t0
                numPatterns += len(found)
                done.append(item)
                current = None
                if budget is None:
                    numCandidates += tally[0]
                    for p, sup in found:
                        yield ('P', p, sup)
                    if tally[1]:
                        for c in tally[1]:
                            yield ('C', c)
                found = tally = None
            unit.removeItem(item)
    except MemoryError:
        unit = None
        failure = (phase, current, tuple(done))
    if key[0] == 1:
        itemTimes = {key[1]: sum(itemTimes.values())}
    if budget is None:
        yield ('N', key, numCandidates)
    yield ('S', key, _time.time() - start, numRecords, numPatterns, numShuffled, itemTimes, failure)


# ======================================================================================================================
# Driver-side planning: item distribution, heavy-item splitting and work-unit scheduling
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
    if distribution == 'modulo':                       # rank modulo G (parallel FP-growth)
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
    :param failures: list of (unitKey, failedItem or None, doneItems). doneItems are top-level items of the unit whose
                     patterns are complete; failedItem is the item whose mining ran out of memory (None: the unit
                     failed while building its local database, or exceeds the volume budget).
    :param onlyFailed: True: the new plan contains only the remaining work of the failed units (a retry round);
                       False: all other units are kept unchanged (refinement of a whole plan).
    Rules: the remaining items of a group are split into two groups; a failing item, or a group's only item, becomes
    heavy with two sub-units; a sub-unit (x, s) of modulus S is replaced by (x, s) and (x, s + S) of modulus 2S. A
    pattern's responsible unit therefore only moves to a unit that covers a subset of the old unit's patterns.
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
        done = set(doneItems or ())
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


# Files are reached through Hadoop's FileSystem, so a path may name a file of the local disk, of HDFS or of an object
# store (Amazon S3, Azure, Google Cloud Storage, ...): see PAMI/_sparkStorage.py.
_hadoopPath = _storage.fileSystem
_deletePath = _storage.deletePath
_temporaryFile = _storage.temporaryFile
_uploadFile = _storage.uploadFile
_downloadFile = _storage.downloadFile


def _remoteMagic(fs, hadoopPath, size=3):
    """The first bytes of a file of a Hadoop file system."""
    stream = fs.open(hadoopPath)
    try:
        return bytes([stream.read() & 0xFF for _ in range(size)])
    finally:
        stream.close()


def _remoteDirectoryFormat(sc, path):
    """
    Format of a directory of a Hadoop file system whose name has no known extension (e.g. the output of a Spark job),
    from the names of its part files; part files without an extension are a saveAsPickleFile output when they start
    with the SequenceFile magic number, else text. None when the path is not a directory.
    """
    try:
        fs, p = _hadoopPath(sc, path)
        if not fs.isDirectory(p):
            return None
        parts = sorted([(status.getPath().getName(), status) for status in fs.listStatus(p)], key=lambda e: e[0])
        parts = [(name, status) for name, status in parts if not name.startswith(('.', '_'))]
        for name, _ in parts:
            fmt = _extensionFormat(name)
            if fmt is not None:
                return fmt
        for _, status in parts:
            if status.isFile() and status.getLen() > 0:
                return 'rdd' if _remoteMagic(fs, status.getPath()) == b'SEQ' else 'text'
        return 'text'
    except Exception:
        return None


def _formatPattern(rec, namesB):
    names = namesB.value
    return '\t'.join([names[i] for i in rec[1]]) + ':%s' % (rec[2],)


def _parsePatternLine(line):
    """(items list, support) of a line item1<tab>item2:support"""
    pattern, sup = line.rsplit(':', 1)
    return pattern.split('\t'), _number(sup)


def _patternToJson(row):
    return _json.dumps({'Patterns': row[0], 'Support': row[1]}, ensure_ascii=False, separators=(',', ':'))


def _number(text):
    try:
        return int(text)
    except ValueError:
        return float(text)


# ======================================================================================================================
# Input and output formats.
#
# Input: the format is detected from the extension of the file (or directory) name; the user never names it.
#   text      .csv .txt .tsv .dat .tab (also compressed: .gz .bz2 ...)   one transaction per line, item<sep>item...
#   parquet   .parquet .parq                    Spark reader (a file or a directory of part files)
#   orc       .orc                              Spark reader
#   jsonl     .jsonl .ndjson                    one JSON value per line, parsed on the executors
#   json      .json                             one JSON document per file (or JSON lines), parsed on the executors
#   avro      .avro                             read on the executors with fastavro (no Spark package needed)
#   arrow     .arrow .feather .ipc              Arrow IPC / Feather, read on the executors with pyarrow, one task per
#                                               record batch
#   rdd       .rdd .pkl .pickle                 a directory written by RDD.saveAsPickleFile, or a single Python
#                                               pickle file (driver); only load pickle files you trust
#   excel     .xlsx                             read on the driver
# A file with any other extension is read as text. Objects are also accepted: a pandas DataFrame, a Spark DataFrame,
# or a PySpark RDD. A directory without an extension (e.g. the output of a Spark job) is detected from the names of
# its part files, and from the magic number of a SequenceFile for saveAsPickleFile output.
#
# Every format is also read from HDFS or an object store (hdfs://, s3a://, abfss://, gs://, oss://, ...; see
# PAMI/_sparkStorage.py for the storage systems and their connectors): text, JSON, Parquet, ORC and
# saveAsPickleFile directories by Spark's own readers; Avro and Arrow files by the executors, which receive the
# content of one file per task; an Excel file or a single pickle file is first copied to the driver.
#
# These are the layouts that the other algorithms of PAMI read and write (see PAMI/_databaseIO.py). A table
# (parquet, orc, avro, arrow, DataFrames) may have one of three layouts:
#   list layout   a column named Transactions (or items) holding a list (array) of items, or a string of items
#                 separated by `sep`; a table with a single column is read in the same way
#   long layout   a column named item and a column with the identifier of the transaction: one (transaction, item)
#                 pair per row; rows with the same identifier form one transaction
#   wide layout   several item columns; empty (null) cells are skipped
# A JSON value, an element of an RDD or of a pickle file may be a list of items, a string of items separated by
# `sep`, or an object that stores the items under the name Transactions (or items).
#
# Output: save(outFile, fileFormat='csv'); the format is given by the user, default csv. See _OUTPUT_FORMATS.
# ======================================================================================================================

_COMPRESSION_SUFFIXES = ('.gz', '.bz2', '.xz', '.zst', '.lz4', '.snappy', '.deflate', '.zip')
_INPUT_EXTENSIONS = {
    '.csv': 'text', '.txt': 'text', '.tsv': 'text', '.dat': 'text', '.tab': 'text',
    '.parquet': 'parquet', '.parq': 'parquet',
    '.orc': 'orc',
    '.jsonl': 'jsonl', '.ndjson': 'jsonl',
    '.json': 'json',
    '.avro': 'avro',
    '.arrow': 'arrow', '.feather': 'arrow', '.ipc': 'arrow',
    '.rdd': 'rdd', '.pkl': 'rdd', '.pickle': 'rdd',
    '.xlsx': 'excel',
}
_OUTPUT_FORMATS = ('csv', 'tsv', 'txt', 'json', 'jsonl', 'parquet', 'orc', 'avro', 'arrow', 'feather', 'rdd', 'pickle',
                   'xlsx')
_OUTPUT_ALIASES = {'ndjson': 'jsonl', 'text': 'txt', 'ipc': 'arrow', 'pkl': 'pickle', 'excel': 'xlsx',
                   'parq': 'parquet'}
_DISTRIBUTED_OUTPUT_FORMATS = ('csv', 'tsv', 'txt', 'json', 'jsonl', 'parquet', 'orc', 'rdd')
_ITEMS_NAMES = ('transactions', 'transaction', 'items')
_ITEM_NAMES = ('item',)
_ID_NAMES = ('tid', 'id', 'transactionid', 'transaction_id', 'ts', 'timestamp')


def _isRemote(path):
    """True for a path of HDFS or of an object store (hdfs://, s3a://, abfss://, gs://, ...)."""
    return _storage.isRemote(path)


def _localPath(path):
    return _storage.localPath(path)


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
    with the SequenceFile magic number, else text. A file with an unknown extension is a text file.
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


def _layout(columns, listColumns):
    """
    Chooses the layout of a table from its column names. listColumns: names of the columns that hold lists.
    Returns (mode, columns) with mode 'list', 'string', 'long' (columns = [identifier, item]) or 'wide'.
    """
    columns = list(columns)
    if not columns:
        raise ValueError("A transactional database needs at least one column")
    lower = {str(c).lower(): c for c in reversed(columns)}
    named = next((lower[n] for n in _ITEMS_NAMES if n in lower), None)
    if named is not None:
        return ('list' if named in listColumns else 'string'), [named]
    if len(columns) == 1:
        return ('list' if columns[0] in listColumns else 'string'), columns
    single = next((lower[n] for n in _ITEM_NAMES if n in lower), None)
    if single is not None:
        rest = [c for c in columns if c != single]
        identifier = next((lower[n] for n in _ID_NAMES if n in lower and lower[n] != single), rest[0])
        return 'long', [identifier, single]
    return 'wide', columns


def _rowToTransaction(values, mode, sep):
    """[items] of one row of a table in list, string or wide layout."""
    if mode == 'list':
        items = values[0] if values[0] is not None else []
        if isinstance(items, str):
            items = items.split(sep)
    elif mode == 'string':
        items = str(values[0]).split(sep) if values[0] is not None else []
    else:                                                        # wide
        items = values
    return _cleanItems(items)


def _rowsToTransactions(rdd, mode):
    """Turns an RDD of rows into transactions; the rows of the long layout, (identifier, item), are grouped."""
    if mode == 'long':
        return (rdd.filter(lambda r: r[0] is not None and r[1] is not None and str(r[1]).strip())
                .map(lambda r: (r[0], str(r[1]).strip()))
                .groupByKey().map(lambda kv: list(dict.fromkeys(kv[1]))))
    return rdd


def _sparkDataFrameToTransactions(df, sep):
    from pyspark.sql.types import ArrayType
    listCols = {f.name for f in df.schema.fields if isinstance(f.dataType, ArrayType)}
    mode, cols = _layout(df.columns, listCols)
    sel = df.select(*cols).rdd
    if mode == 'long':
        return _rowsToTransactions(sel.map(lambda r: (r[0], r[1])), mode)
    return sel.map(lambda r: _rowToTransaction(list(r), mode, sep))


def _arrowTableRows(table, sep):
    """Rows of a pyarrow Table: (identifier, item) pairs for the long layout, else transactions."""
    import pyarrow as _pa
    listCols = {f.name for f in table.schema if _pa.types.is_list(f.type) or _pa.types.is_large_list(f.type)}
    mode, cols = _layout(table.column_names, listCols)
    vals = [table.column(c).to_pylist() for c in cols]
    if mode == 'long':
        return list(zip(vals[0], vals[1]))
    return [_rowToTransaction([v[k] for v in vals], mode, sep) for k in range(table.num_rows)]


def _arrowLayoutIsLong(schema):
    import pyarrow as _pa
    listCols = {f.name for f in schema if _pa.types.is_list(f.type) or _pa.types.is_large_list(f.type)}
    return _layout(schema.names, listCols)[0] == 'long'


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


def _avroListColumns(schema):
    lists = set()
    for f in schema['fields']:
        types = f['type'] if isinstance(f['type'], list) else [f['type']]
        if any(isinstance(t, dict) and t.get('type') == 'array' for t in types):
            lists.add(f['name'])
    return lists


def _readAvro(fh, sep):
    """Rows of an open Avro file (fastavro) and whether they are (identifier, item) pairs of the long layout."""
    import fastavro as _fastavro
    reader = _fastavro.reader(fh)
    fields = [f['name'] for f in reader.writer_schema['fields']]
    mode, cols = _layout(fields, _avroListColumns(reader.writer_schema))
    rows = []
    for rec in reader:
        if mode == 'long':
            rows.append((rec.get(cols[0]), rec.get(cols[1])))
        else:
            rows.append(_rowToTransaction([rec.get(c) for c in cols], mode, sep))
    return rows, mode == 'long'


def _readAvroFile(path, sep):
    """Executor side: rows of one Avro file of the local file system."""
    with open(path, 'rb') as fh:
        return _readAvro(fh, sep)[0]


def _readAvroContent(content, sep):
    """Executor side: rows of one Avro file given as bytes (a file of HDFS), each with the layout flag."""
    import io as _io
    rows, isLong = _readAvro(_io.BytesIO(content), sep)
    return [(isLong, row) for row in rows]


def _readArrowContent(content, sep):
    """Executor side: rows of one Arrow IPC or Feather file given as bytes (a file of HDFS), with the layout flag."""
    import pyarrow as _pa
    import pyarrow.ipc as _ipc
    try:
        table = _ipc.open_file(_pa.py_buffer(content)).read_all()
    except Exception:
        try:
            table = _ipc.open_stream(_pa.py_buffer(content)).read_all()
        except Exception:
            import pyarrow.feather as _feather
            table = _feather.read_table(_pa.BufferReader(content))
    isLong = _arrowLayoutIsLong(table.schema)
    return [(isLong, row) for row in _arrowTableRows(table, sep)]


def _taggedRowsToTransactions(tagged):
    """Transactions of rows that carry their layout flag (see _readArrowContent)."""
    first = tagged.map(lambda r: r[0]).take(1)
    return _rowsToTransactions(tagged.map(lambda r: r[1]), 'long' if first and first[0] else 'list')


def _avroLayoutIsLong(path):
    import fastavro as _fastavro
    with open(path, 'rb') as fh:
        schema = _fastavro.reader(fh).writer_schema
    return _layout([f['name'] for f in schema['fields']], _avroListColumns(schema))[0] == 'long'


def _objectToTransaction(obj, sep):
    """[items] of a JSON value, of an element of an RDD or of a pickle file."""
    if obj is None:
        return []
    if isinstance(obj, str):
        return _parseLine(obj, sep)
    if isinstance(obj, dict):
        for name, value in obj.items():
            if str(name).lower() in _ITEMS_NAMES:
                return _objectToTransaction(value, sep)
        raise ValueError("An object must store the items of a transaction under the name 'Transactions'; got %r"
                         % sorted(map(str, obj)))
    if hasattr(obj, 'tolist') and not isinstance(obj, (list, tuple)):
        obj = obj.tolist()
    if isinstance(obj, (list, tuple, set, frozenset)):
        return _cleanItems(obj)
    return _cleanItems([obj])


def _jsonLineToTransactions(line, sep):
    line = line.strip()
    return [_objectToTransaction(_json.loads(line), sep)] if line else []


def _jsonDocumentToTransactions(text, sep):
    """Transactions of one JSON file: an array of transactions, an object holding it, or JSON lines."""
    try:
        data = _json.loads(text)
    except ValueError:
        return [t for line in text.splitlines() for t in _jsonLineToTransactions(line, sep)]
    if isinstance(data, dict):
        for name, value in data.items():
            if str(name).lower() in _ITEMS_NAMES and isinstance(value, list) and \
                    all(isinstance(v, (list, dict)) for v in value):
                data = value
                break
        else:
            return [_objectToTransaction(data, sep)]
    return [_objectToTransaction(record, sep) for record in data]


# ======================================================================================================================
# The driver
# ======================================================================================================================

class _DistributedFrequentPatternMiner(_TabularPatternMiner):
    """
    The driver of parallelFPGrowth and parallelECLAT. A subclass names the algorithm (_algorithm) and chooses how a
    work unit mines its local database (_miner: 'fpgrowth' or 'eclat').
    """

    _algorithm = "parallelFPGrowth"
    _miner = 'fpgrowth'

    def __init__(self, iFile, minSup, numWorkers=1, sep='\t', distribution='lpt', numGroups=None, heavyFactor=1.0,
                 maxSubSplits=None, costSampleFraction=1.0, scheduling='lpt', numPartitions=None, seed=42,
                 aggregatePrefixes=False, costFeedback=None, pilotFraction=0.0, pilotBudget=1.0, graphSample=20000,
                 graphBalance=0.05, outputDir=None, unitVolumeBudget=None, maxUnitNodes=None, maxRetries=3,
                 maxRefinements=8, keepCandidates=False, stopContext=None, sparkConf=None):
        w = max(1, int(numWorkers))
        self._iFile = _storage.normalize(iFile)
        self._sparkConf = dict(sparkConf) if sparkConf else None
        self._minSup = minSup
        self._minSupInput = minSup
        self._numWorkers = w
        self._sep = sep
        self._finalPatterns = {}
        self._oFile = str()
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._startTime = float()
        self._endTime = float()
        self._distribution = distribution
        self._numGroups = int(numGroups) if numGroups else w
        self._heavyFactor = heavyFactor
        self._maxSubSplits = int(maxSubSplits) if maxSubSplits else 4 * w
        self._costSampleFraction = float(costSampleFraction)
        self._scheduling = scheduling
        self._numPartitions = int(numPartitions) if numPartitions else w
        self._seed = seed
        self._aggregatePrefixes = bool(aggregatePrefixes)
        self._costFeedbackFile = None
        if isinstance(costFeedback, str):
            costFeedback = _storage.normalize(costFeedback)
            if _isRemote(costFeedback):                  # read in mine(), through the Hadoop file system
                self._costFeedbackFile, costFeedback = costFeedback, None
            else:
                with open(_localPath(costFeedback), encoding='utf-8-sig') as fh:
                    costFeedback = _json.load(fh)
        self._costFeedback = dict(costFeedback) if costFeedback else None
        self._itemTimes = {}
        self._pilotFraction = float(pilotFraction)
        self._pilotBudget = float(pilotBudget)
        self._pilotStats = {}
        self._graphSample = int(graphSample)
        self._graphBalance = float(graphBalance)
        self._outputDir = _storage.normalize(outputDir)
        self._patternsLoaded = True
        self._unitVolumeBudget = int(unitVolumeBudget) if unitVolumeBudget else None
        self._maxUnitNodes = int(maxUnitNodes) if maxUnitNodes else None
        self._maxRetries = int(maxRetries)
        self._maxRefinements = int(maxRefinements)
        self._keepCandidates = bool(keepCandidates)
        self._stopContext = stopContext
        self._createdContext = False
        self._roundInfo = []
        self._memoryPlan = {}
        self._feedbackItems = 0
        self._dbSize = 0
        self._lno = 0
        self._unitStats = None
        self._stageTimes = {}
        self._summary = {}
        self._inputFormat = None
        if distribution not in ('lpt', 'contiguous', 'graph', 'modulo'):
            raise ValueError("distribution must be 'modulo', 'lpt', 'contiguous' or 'graph'")
        if scheduling not in ('lpt', 'hash'):
            raise ValueError("scheduling must be 'lpt' or 'hash'")

    # ---------------------------------------------------------------- helpers
    def _convert(self, value):
        """Converts minSup to an absolute value based on the database size."""
        if type(value) is int:
            return value
        if type(value) is float:
            return _proportion(value, self._dbSize)
        if type(value) is str:
            return _proportion(float(value), self._dbSize) if '.' in value else int(value)
        raise TypeError("minSup must be int, float or str")

    def _readTransactions(self, sc):
        """
        Returns an RDD of transactions ([items]). The format of a file is detected from its extension (see the table
        above _COMPRESSION_SUFFIXES); pandas and Spark DataFrames and PySpark RDDs are accepted as they are.
        """
        import pandas as _pd
        sep = self._sep
        n = self._numWorkers
        src = self._iFile
        if isinstance(src, _pd.DataFrame):
            self._inputFormat = 'pandas'
            return self._fromDriver(sc, src, n)
        try:
            from pyspark.sql import DataFrame as _SparkDataFrame
        except ImportError:                                          # pragma: no cover
            _SparkDataFrame = ()
        if _SparkDataFrame and isinstance(src, _SparkDataFrame):
            self._inputFormat = 'spark-dataframe'
            return _sparkDataFrameToTransactions(src, sep)
        if hasattr(src, 'mapPartitions') and hasattr(src, 'collect'):     # a PySpark RDD
            self._inputFormat = 'rdd-object'
            return src.map(lambda o: _objectToTransaction(o, sep))
        if isinstance(src, _os.PathLike):
            src = _os.fspath(src)
        if not isinstance(src, str):
            raise TypeError("iFile must be a file path, URL, pandas or Spark DataFrame, or a PySpark RDD")

        if src.lower().startswith(('http://', 'https://')):
            from urllib.request import urlopen as _urlopen
            fmt = _extensionFormat(src.split('?')[0]) or 'text'
            if fmt == 'text':
                self._inputFormat = fmt
                lines = _urlopen(src).read().decode('utf-8').splitlines()
                return sc.parallelize(lines, n).map(lambda line: _parseLine(line, sep))
            # other formats over HTTP: download once to a temporary file on the driver
            import tempfile as _tempfile
            suffix = _os.path.splitext(src.split('?')[0])[1]
            tmp = _tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(_urlopen(src).read())
            tmp.close()
            src = tmp.name

        fmt = _detectInputFormat(src)
        remote = _isRemote(src)
        if remote and _extensionFormat(src) is None:
            fmt = _remoteDirectoryFormat(sc, src) or fmt
        self._inputFormat = fmt
        if fmt == 'text':
            return sc.textFile(src, minPartitions=n).map(lambda line: _parseLine(line, sep))
        if fmt == 'jsonl':
            return sc.textFile(src, minPartitions=n).flatMap(lambda line: _jsonLineToTransactions(line, sep))
        if fmt == 'json':
            return sc.wholeTextFiles(src, minPartitions=n).flatMap(lambda kv: _jsonDocumentToTransactions(kv[1], sep))
        if fmt in ('parquet', 'orc'):
            from pyspark.sql import SparkSession
            spark = SparkSession.builder.getOrCreate()
            return _sparkDataFrameToTransactions(getattr(spark.read, fmt)(src), sep)
        if fmt in ('arrow', 'avro') and remote:
            # the executors receive the content of the files of HDFS (or of an object store), one task per file
            read = _readArrowContent if fmt == 'arrow' else _readAvroContent
            return _taggedRowsToTransactions(sc.binaryFiles(src, minPartitions=n).flatMap(lambda kv: read(kv[1], sep)))
        if fmt == 'arrow':
            import pyarrow as _pa
            import pyarrow.ipc as _ipc
            tasks, isLong = [], None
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
                isLong = _arrowLayoutIsLong(schema) if isLong is None else isLong
            rows = sc.parallelize(tasks, max(1, min(len(tasks), 4 * n))).flatMap(lambda t: _readArrowTask(t, sep))
            return _rowsToTransactions(rows, 'long' if isLong else 'list')
        if fmt == 'avro':
            files = _listFiles(src, ('.avro',))
            isLong = _avroLayoutIsLong(files[0]) if files else False
            rows = sc.parallelize(files, max(1, len(files))).flatMap(lambda f: _readAvroFile(f, sep))
            return _rowsToTransactions(rows, 'long' if isLong else 'list')
        if fmt == 'excel':
            return self._fromDriver(sc, _downloadFile(sc, src) if remote else _localPath(src), n)
        if fmt == 'rdd':
            local = _localPath(src)
            if remote:
                fs, hadoopPath = _hadoopPath(sc, src)
                if fs.isFile(hadoopPath) and _remoteMagic(fs, hadoopPath) != b'SEQ':
                    local, remote = _downloadFile(sc, src), False        # a plain Python pickle file
            if not remote and _os.path.isfile(local):
                with open(local, 'rb') as fh:
                    magic = fh.read(3)
                if magic != b'SEQ':                                  # a plain Python pickle file (trusted input)
                    import pickle as _pickle
                    with open(local, 'rb') as fh:
                        obj = _pickle.load(fh)
                    if isinstance(obj, _pd.DataFrame):
                        return self._fromDriver(sc, obj, n)
                    objs = obj if isinstance(obj, list) else [obj]
                    return sc.parallelize([_objectToTransaction(o, sep) for o in objs], n)
            return sc.pickleFile(src, minPartitions=n).map(lambda o: _objectToTransaction(o, sep))
        raise ValueError("Unsupported input format: %s" % fmt)

    def _fromDriver(self, sc, source, n):
        """A pandas DataFrame or an Excel file is read on the driver, in the layouts of PAMI/_databaseIO.py."""
        from PAMI import _databaseIO as _dbIO
        return sc.parallelize(_dbIO.readTransactionalDatabase(source, self._sep), n)

    def _getSparkContext(self, *paths):
        """
        The active SparkContext, or a new one. spark.master is set only when the user has not set it (spark-submit,
        sparkConf or an existing context), so the same program runs on a laptop and on a cluster. A new context is
        started with the connectors of the storage systems that the input, the output directory and `paths` name.
        """
        from pyspark import SparkContext
        active = getattr(SparkContext, '_active_spark_context', None)
        names = [self._iFile, self._outputDir, self._costFeedbackFile] + list(paths)
        sc, _ = _storage.sparkContext(self._algorithm, self._numWorkers, [n for n in names if isinstance(n, str)],
                                      self._sparkConf)
        if active is None:
            self._createdContext = True
        _shipSources(sc)
        return sc

    def _describe(self, sc, text):
        """Names the following Spark jobs, so that the stages of the algorithm can be told apart in the Spark UI."""
        try:
            sc.setJobGroup(self._algorithm, "%s: %s" % (self._algorithm, text))
        except Exception:                                            # pragma: no cover
            pass

    # ---------------------------------------------------------------- mining
    def mine(self):
        """Frequent pattern mining process will start from here"""
        try:
            self._mineInContext()
        except BaseException:
            # a context that this object started must not live on with its settings after an error
            if self._createdContext and self._stopContext is not False:
                from pyspark import SparkContext as _SparkContext
                if _SparkContext._active_spark_context is not None:
                    _SparkContext._active_spark_context.stop()
                self._createdContext = False
            raise

    def _mineInContext(self):
        from pyspark import StorageLevel as _StorageLevel
        import psutil as _psutil
        self._resetCandidatePatterns()
        self._startTime = _time.time()
        self._finalPatterns = {}
        self._patternsLoaded = True
        self._stageTimes = {}
        self._pilotStats = {}
        self._roundInfo = []
        self._itemTimes = {}
        self._memoryPlan = {}
        self._feedbackItems = 0
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minSupInput is None:
            raise Exception("Please enter the Minimum Support")
        sc = self._getSparkContext()
        if self._costFeedbackFile:
            with open(_downloadFile(sc, self._costFeedbackFile), encoding='utf-8-sig') as fh:
                self._costFeedback = dict(_json.load(fh))

        # ---- stage 0: read
        t = _time.time()
        self._describe(sc, "read the database")
        transactions = self._readTransactions(sc).filter(len).persist(_StorageLevel.MEMORY_AND_DISK)
        self._dbSize = self._lno = transactions.count()
        minSup = self._convert(self._minSupInput)
        self._minSup = minSup
        self._stageTimes['read'] = _time.time() - t

        # ---- stage 1: support of single items; one count per item and partition is shuffled
        t = _time.time()
        self._describe(sc, "stage 1, item scan")
        counts = transactions.mapPartitions(_localItemCounts).reduceByKey(_add)
        if self._keepCandidates:
            # every item of the database is a candidate: its support is computed and compared with minSup
            allItems = counts.collect()
            for item, _ in allItems:
                self._recordCandidate((item,))
            oneItems = [kv for kv in allItems if kv[1] >= minSup]
        else:
            oneItems = []
            for item, value in counts.mapPartitions(lambda it: _frequentItemsAndCount(it, minSup)).collect():
                if item is None:
                    self._countCandidates(value)
                else:
                    oneItems.append((item, value))
        oneItems.sort(key=lambda kv: (-kv[1], kv[0]))
        rank = {item: r for r, (item, _) in enumerate(oneItems)}
        rankToItem = [item for item, _ in oneItems]
        rankB = sc.broadcast(rank)
        self._stageTimes['itemScan'] = _time.time() - t

        stats, plan = [], {'heavy': {}, 'singles': set()}
        if rankToItem:
            # ---- stage 2: cost model (possibly sampled)
            t = _time.time()
            self._describe(sc, "stage 2, cost model")
            source = transactions
            if self._costSampleFraction < 1.0:
                source = transactions.sample(False, self._costSampleFraction, self._seed)
            costMap = source.mapPartitions(lambda it: _partitionItemCosts(it, rankB)).reduceByKey(_add).collectAsMap()
            costs = [float(costMap.get(r, 0)) + 1.0 for r in range(len(rankToItem))]
            if self._costFeedback:
                costs = _feedbackCosts(costs, rankToItem, self._costFeedback)
                self._feedbackItems = sum(1 for i in rankToItem if i in self._costFeedback)
            if self._pilotFraction > 0 and len(rankToItem) > 1:
                self._describe(sc, "stage 2, pilot mining")
                pilotTimes = self._pilot(sc, transactions, rankB, costs, rankToItem, minSup)
                if pilotTimes:
                    costs = _feedbackCosts(costs, rankToItem, pilotTimes)

            # ---- stage 3: the plan
            self._describe(sc, "stage 3, plan")
            sampleTx = None
            if self._distribution == 'graph':
                frac = min(1.0, self._graphSample / float(max(1, self._dbSize)))
                src = transactions if frac >= 1.0 else transactions.sample(False, frac, self._seed)
                sampleTx = src.map(lambda items: _rankTransaction(items, rankB.value)) \
                    .filter(lambda tx: len(tx) >= 2).collect()
            plan = _buildPlan(costs, len(rankToItem), self._numGroups, self._distribution, self._heavyFactor,
                              self._maxSubSplits, self._numPartitions, self._scheduling, sampleTx, self._graphBalance)
            if self._unitVolumeBudget:
                plan = self._memoryAwarePlan(sc, transactions, rankB, plan, costs)
            self._stageTimes['planning'] = _time.time() - t

            # ---- stage 4: work-unit records, shuffle and local mining, in rounds. A round after the first mines
            # only the remaining work of units that ran out of memory, with a finer plan (re-planning after failure).
            t = _time.time()
            P = self._numPartitions
            namesB = sc.broadcast(rankToItem) if self._outputDir else None
            if self._outputDir:
                _clearOutputDir(sc, self._outputDir)       # no stale output of an earlier run
            singles, roundPlan, attempt = set(plan['singles']), plan, 0
            atomicKilled = set()                 # atomic units on a partition that was killed in an earlier round
            while True:
                self._describe(sc, "stage 4, mining (round %d)" % attempt)
                planB = sc.broadcast(roundPlan)
                try:
                    roundStats, patterns, candidates, numbers = self._mineRound(sc, transactions, rankB, planB,
                                                                                roundPlan, minSup, namesB, attempt)
                except Exception as e:
                    # a task failed repeatedly, typically because a Python worker was killed for lack of memory: the
                    # round is repeated with the units of the failed partition refined
                    planB.unpersist()
                    part = _failedPartition(e)
                    if part is None or attempt >= self._maxRetries:
                        raise
                    failed = [k for k, q in roundPlan['unitPartition'].items() if q == part]
                    roundPlan, stuck = _refinePlan(roundPlan, [(k, None, ()) for k in failed], costs, P,
                                                   self._scheduling, onlyFailed=False)
                    self._roundInfo.append({'round': attempt, 'killedPartition': part, 'refinedUnits': len(failed),
                                            'unrefinable': len(stuck)})
                    if failed and len(stuck) == len(failed) and set(stuck) <= atomicKilled:
                        # the same atomic units were lost a second time: repeating the round again cannot succeed
                        raise RuntimeError("work units %s exceed the memory limit and cannot be split further (a "
                                           "single item or a single pair of items needs more memory than one unit "
                                           "may use)" % stuck)
                    atomicKilled |= set(stuck)
                    singles |= roundPlan['singles']
                    attempt += 1
                    continue
                planB.unpersist()
                for rec in roundStats:
                    stats.append((attempt, rec, roundPlan['unitPartition'].get(rec[1], -1),
                                  roundPlan['unitCost'].get(rec[1], 0.0)))
                    for r, sec in rec[6].items():
                        name = rankToItem[r]
                        self._itemTimes[name] = self._itemTimes.get(name, 0.0) + sec
                for rec in patterns:
                    self._finalPatterns[tuple([rankToItem[i] for i in rec[1]])] = rec[2]
                # the candidates of the completed top-level items of every unit of this round (the remaining work of
                # a failed unit is counted in the round that completes it)
                for rec in numbers:
                    self._countCandidates(rec[2])
                store = self._candidatePatterns
                if store.patterns is not None:
                    for rec in candidates:
                        store.patterns.setdefault(tuple([rankToItem[i] for i in rec[1]]), None)
                failures = [(rec[1], rec[7][1], rec[7][2]) for rec in roundStats if rec[7] is not None]
                self._roundInfo.append({'round': attempt, 'units': len(roundStats), 'failedUnits': len(failures)})
                if not failures:
                    break
                if attempt >= self._maxRetries:
                    raise RuntimeError("%d work units still exceed the memory limit after %d re-planning rounds"
                                       % (len(failures), attempt))
                roundPlan, stuck = _refinePlan(roundPlan, failures, costs, P, self._scheduling, onlyFailed=True)
                if stuck:
                    raise RuntimeError("work units %s exceed the memory limit and cannot be split further (a single "
                                       "item or a single pair of items needs more memory than one unit may use)"
                                       % stuck)
                singles |= roundPlan['singles']
                attempt += 1
            self._stageTimes['mining'] = _time.time() - t

            # ---- 1-patterns of split items are reported from stage 1
            singleLines = []
            for x in sorted(singles):
                if self._outputDir:
                    singleLines.append('%s:%s' % (rankToItem[x], oneItems[x][1]))
                else:
                    self._finalPatterns[(rankToItem[x],)] = oneItems[x][1]
            if self._outputDir:
                path = self._outputDir.rstrip('/') + '/singles'
                _deletePath(sc, path)
                sc.parallelize(singleLines, 1).saveAsTextFile(path)
                self._patternsLoaded = False
            if namesB is not None:
                namesB.unpersist()
        self._buildLoadStatistics(stats, plan, rankToItem)

        rankB.unpersist()
        transactions.unpersist()
        try:
            sc.setJobGroup(self._algorithm, self._algorithm)
        except Exception:                                            # pragma: no cover
            pass
        if self._stopContext or (self._stopContext is None and self._createdContext and not self._outputDir):
            # a context that this object started is stopped, so that the next algorithm can start its own; a
            # context of the user, and one that is still needed to read the patterns of outputDir, is kept
            sc.stop()
            self._createdContext = False

        self._endTime = _time.time()
        process = _psutil.Process(_os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using %s algorithm" % self._algorithm)

    def _mineRound(self, sc, transactions, rankB, planB, plan, minSup, namesB, attempt):
        """
        One mining round. Without outputDir the patterns are collected; with outputDir every executor writes its
        patterns with saveAsTextFile (driver memory does not grow with the output) and the statistics records are
        returned through an accumulator.
        :return: statistics records, pattern records (empty with outputDir), candidate records, and the records
            ('N', key, numCandidates) of the units
        """
        unitPartition = plan['unitPartition']
        nodeLimit = self._maxUnitNodes
        miner = self._miner
        keep = self._keepCandidates
        if self._aggregatePrefixes:
            records = transactions.mapPartitions(lambda it: _aggregatedWorkUnitRecords(it, rankB, planB))
        else:
            records = transactions.flatMap(lambda items: _genWorkUnitRecords(items, rankB, planB))
        mined = (records
                 .groupByKey(numPartitions=self._numPartitions, partitionFunc=lambda k: unitPartition.get(k, hash(k)))
                 .flatMap(lambda u: _mineWorkUnit(u, planB, minSup, miner, None, nodeLimit, keep)))
        if not self._outputDir:
            res = mined.collect()
            return ([r for r in res if r[0] == 'S'], [r for r in res if r[0] == 'P'],
                    [r for r in res if r[0] == 'C'], [r for r in res if r[0] == 'N'])
        acc = sc.accumulator([], _ListAccumulator())
        keepC = self._keepCandidates

        def emit(iterator):
            for rec in iterator:
                if rec[0] == 'P':
                    yield _formatPattern(rec, namesB)
                elif rec[0] == 'S' or rec[0] == 'N' or (keepC and rec[0] == 'C'):
                    acc.add([rec])
        path = self._outputDir.rstrip('/') + '/round-%d' % attempt
        _deletePath(sc, path)
        try:
            mined.mapPartitions(emit).saveAsTextFile(path)
        except Exception:
            _deletePath(sc, path)
            raise
        last, numbers, candidates = {}, {}, {}
        for rec in acc.value:              # a re-executed task may report a unit twice: keep one record per unit
            if rec[0] == 'S':
                last[rec[1]] = rec
            elif rec[0] == 'N':
                numbers[rec[1]] = rec
            else:
                candidates[rec[1]] = rec
        return list(last.values()), [], list(candidates.values()), list(numbers.values())

    def _memoryAwarePlan(self, sc, transactions, rankB, plan, costs):
        """
        Memory-aware planning: computes the input volume (prefix items + counts) of every work unit in one pass
        without a shuffle, and refines the units whose volume exceeds unitVolumeBudget, until every unit fits or
        cannot be split further. The local database of a unit is never larger than its input volume.
        """
        B = self._unitVolumeBudget
        info = {'budget': B}
        for it in range(self._maxRefinements):
            planB = sc.broadcast(plan)
            vols = (transactions.mapPartitions(lambda part: _unitVolumes(part, rankB, planB))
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
        Pilot mining of a random sample of the transactions (adaptive planning); minSup is scaled by the sample's
        share of the transactions. The sample is mined with the plan that the current costs give (without splitting),
        every unit stopping after pilotBudget seconds, and its patterns are discarded.
        Returns item -> measured seconds (censored for the items in progress when a budget ran out).
        """
        t = _time.time()
        sample = transactions.sample(False, min(1.0, self._pilotFraction), self._seed).cache()
        nS = sample.count()
        times = {}
        if nS > 0:
            minSupS = max(1.0, minSup * nS / float(self._dbSize))
            plan = _buildPlan(costs, len(rankToItem), self._numGroups, self._distribution, None, self._maxSubSplits,
                              self._numPartitions, 'lpt')
            planB = sc.broadcast(plan)
            unitPartition = plan['unitPartition']
            budget = self._pilotBudget
            miner = self._miner
            stats = (sample
                     .flatMap(lambda items: _genWorkUnitRecords(items, rankB, planB))
                     .groupByKey(numPartitions=self._numPartitions,
                                 partitionFunc=lambda k: unitPartition.get(k, hash(k)))
                     .flatMap(lambda u: _mineWorkUnit(u, planB, minSupS, miner, budget))
                     .collect())
            censored = 0
            for rec in stats:
                for r, sec in rec[6].items():
                    times[rankToItem[r]] = times.get(rankToItem[r], 0.0) + sec
                censored += rec[2] >= budget
            planB.unpersist()
            self._pilotStats = {'sampledTransactions': nS, 'measuredItems': len(times), 'censoredUnits': censored}
        sample.unpersist()
        self._stageTimes['pilot'] = _time.time() - t
        return times

    def _buildLoadStatistics(self, stats, plan, rankToItem):
        import pandas as _pd
        rows = []
        for rnd, (_, key, sec, nRec, nPat, nShuf, _, failure), part, cost in stats:
            if key[0] == 0:
                desc = 'group %d' % key[1]
            else:
                desc = 'heavy %s / sub %d' % (rankToItem[key[1]], key[2])
            rows.append({'Round': rnd, 'Unit': desc, 'Partition': part, 'EstimatedCost': cost, 'Records': nRec,
                         'Patterns': nPat, 'Seconds': sec, 'ShuffledRecords': nShuf,
                         'Failed': failure is not None})
        df = _pd.DataFrame(rows, columns=['Round', 'Unit', 'Partition', 'EstimatedCost', 'Records', 'Patterns',
                                          'Seconds', 'ShuffledRecords', 'Failed'])
        self._unitStats = df.sort_values('Seconds', ascending=False).reset_index(drop=True)
        first = df[df['Round'] == df['Round'].min()] if len(df) else df
        perPart = first.groupby('Partition')['Seconds'].sum() if len(first) else _pd.Series(dtype=float)
        records = int(df['Records'].sum()) if len(df) else 0
        self._summary = {
            'algorithm': self._algorithm,
            'inputFormat': self._inputFormat,
            'numTransactions': self._dbSize,
            'numItems': len(rankToItem),
            'numUnits': len(df),
            'heavyItems': {rankToItem[x]: S for x, S in plan['heavy'].items()},
            'shuffledRecords': records,
            'replicationFactor': records / float(self._dbSize) if self._dbSize else 0.0,
            'shuffledRecordsAfterAggregation': int(df['ShuffledRecords'].sum()) if len(df) else 0,
            'feedbackItems': self._feedbackItems,
            'pilot': dict(self._pilotStats),
            'graphSampledRecords': plan.get('graphSampledRecords'),
            'memoryPlan': dict(self._memoryPlan),
            'rounds': list(self._roundInfo),
            'failedUnits': int(df['Failed'].sum()) if len(df) else 0,
            'maxUnitSeconds': float(df['Seconds'].max()) if len(df) else 0.0,
            'partitionImbalance': float(perPart.max() / perPart.mean()) if len(perPart) and perPart.mean() > 0
            else 1.0,
            'stageSeconds': dict(self._stageTimes),
        }

    # ---------------------------------------------------------------- results
    def getItemTimes(self):
        """Measured mining time (seconds) of every frequent item of the last run: input for costFeedback."""
        return dict(self._itemTimes)

    def saveItemTimes(self, path):
        """
        Stores the measured mining time of every frequent item in a JSON file: input for costFeedback. The file may
        be on HDFS (hdfs://...) or in an object store.
        """
        path = _storage.normalize(path)
        local = _temporaryFile(path) if _isRemote(path) else _localPath(path)
        with open(local, 'w', encoding='utf-8') as fh:
            _json.dump(self._itemTimes, fh)
        if local != _localPath(path):
            _uploadFile(self._getSparkContext(path), local, path)

    def getLoadStatistics(self):
        """
        :return: (summary dict, DataFrame with one row per work unit). The summary contains the replication factor
                 (shuffled records / transactions), the partition imbalance (max / mean busy time of the Spark
                 partitions of the mining stage), the split heavy items and the time of every stage.
        """
        return self._summary, self._unitStats

    def getPatterns(self):
        """
        :return: dict {pattern: support}; a pattern is a tuple of items, from its least frequent item to its most
                 frequent item. With outputDir, the patterns are read back from the files written by the executors
                 (only on request: this brings the whole output to the driver).
        """
        if self._outputDir and not self._patternsLoaded:
            sc = self._getSparkContext()
            self._finalPatterns = {}
            for line in sc.textFile(self._outputDir.rstrip('/') + '/*').collect():
                items, sup = _parsePatternLine(line)
                self._finalPatterns[tuple(items)] = sup
            self._patternsLoaded = True
        return self._finalPatterns

    def getPatternsAsDataFrame(self):
        """:return: pandas DataFrame with the columns 'Patterns' and 'Support'"""
        import pandas as _pd
        data = [[' '.join(k), v] for k, v in self.getPatterns().items()]
        return _pd.DataFrame(data, columns=['Patterns', 'Support'])

    def getPatternsAsSparkDataFrame(self):
        """
        :return: Spark DataFrame with the columns 'Patterns' (array of strings) and 'Support'. With outputDir the
                 patterns stay on the executors: they are not collected on the driver.
        """
        from pyspark.sql import SparkSession
        from pyspark.sql.types import StructType, StructField, ArrayType, StringType, DoubleType, LongType
        sc = self._getSparkContext()
        spark = SparkSession.builder.getOrCreate()
        if self._outputDir and not self._patternsLoaded:
            rows = sc.textFile(self._outputDir.rstrip('/') + '/*').map(_parsePatternLine)
        else:
            rows = sc.parallelize([(list(k), v) for k, v in self._finalPatterns.items()], self._numWorkers)
        isFloat = not rows.filter(lambda r: isinstance(r[1], float)).isEmpty()
        conv = float if isFloat else int
        schema = StructType([StructField('Patterns', ArrayType(StringType())),
                             StructField('Support', DoubleType() if isFloat else LongType())])
        return spark.createDataFrame(rows.map(lambda r: (r[0], conv(r[1]))), schema)

    def save(self, outFile, fileFormat='csv'):
        """Write the frequent patterns to a file or a directory.

        When the patterns are held by the driver, a single file is written. When the executors wrote them to ``outputDir``
        and they were not read back, the formats that Spark writes natively (csv, tsv, txt, json, jsonl, parquet, orc and
        rdd) are written by the executors as a directory of part files, without collecting the patterns on the driver; the
        other formats collect them first. ``outFile`` may also be a path on HDFS or an object store (``hdfs://``,
        ``s3a://``, ``abfss://``, ``gs://``); a single file is then written on the driver and moved there through Hadoop's
        FileSystem.

        Parameters
        ----------
        outFile : str
            Name of the output file or directory.
        fileFormat : str, default='csv'
            Format of the output:

            * ``'csv'``, ``'tsv'``, ``'txt'`` -- PAMI's text format, one pattern per line (``item1<tab>item2:support``);
            * ``'json'`` -- an array of objects ``{"Patterns": [items], "Support": s}``; ``'jsonl'`` -- one such object per
              line;
            * ``'parquet'``, ``'feather'``, ``'orc'``, ``'arrow'`` (Arrow IPC), ``'avro'`` -- columns ``Patterns`` (list of
              str) and ``Support``;
            * ``'xlsx'`` -- an Excel worksheet (at most 1,048,575 patterns);
            * ``'pickle'`` -- a pickle of the dict ``{pattern: support}``;
            * ``'rdd'`` -- a directory written by ``RDD.saveAsPickleFile`` with elements ``([items], support)``.
        """
        fmt = str(fileFormat).lower().lstrip('.')
        fmt = _OUTPUT_ALIASES.get(fmt, fmt)
        if fmt not in _OUTPUT_FORMATS:
            raise ValueError("Unsupported output format '%s'. Supported: %s" % (fileFormat, ', '.join(_OUTPUT_FORMATS)))
        if isinstance(outFile, _os.PathLike):
            outFile = _os.fspath(outFile)
        outFile = _storage.normalize(outFile)
        self._oFile = outFile
        if self._outputDir and not self._patternsLoaded and fmt in _DISTRIBUTED_OUTPUT_FORMATS:
            self._saveDistributed(outFile, fmt)
            return
        patterns = self.getPatterns()
        if fmt == 'rdd':
            sc = self._getSparkContext(outFile)
            _deletePath(sc, outFile)
            sc.parallelize([(list(p), s) for p, s in patterns.items()], self._numWorkers).saveAsPickleFile(outFile)
        elif _isRemote(outFile):
            # the file is written on the driver and moved to HDFS (or the object store) through Hadoop's FileSystem
            local = _temporaryFile(outFile)
            self._saveLocal(patterns, local, fmt)
            _uploadFile(self._getSparkContext(outFile), local, outFile)
        else:
            self._saveLocal(patterns, _localPath(outFile), fmt)

    @staticmethod
    def _saveLocal(patterns, outFile, fmt):
        """Writes the patterns in one file of the local file system of the driver."""
        if fmt in ('csv', 'tsv', 'txt', 'json', 'jsonl', 'parquet', 'feather', 'xlsx'):
            from PAMI import _databaseIO as _dbIO
            _dbIO.savePatterns(patterns, outFile, fmt)
            return
        if fmt == 'pickle':
            import pickle as _pickle
            with open(outFile, 'wb') as fh:
                _pickle.dump(dict(patterns), fh)
            return
        rows = [(list(p), s) for p, s in patterns.items()]
        numType = float if any(isinstance(s, float) for _, s in rows) else int
        if fmt == 'avro':
            import fastavro as _fastavro
            schema = {'type': 'record', 'name': 'FrequentPattern',
                      'fields': [{'name': 'Patterns', 'type': {'type': 'array', 'items': 'string'}},
                                 {'name': 'Support', 'type': 'double' if numType is float else 'long'}]}
            with open(outFile, 'wb') as fh:
                _fastavro.writer(fh, _fastavro.parse_schema(schema),
                                 ({'Patterns': i, 'Support': numType(s)} for i, s in rows))
            return
        import pyarrow as _pa
        table = _pa.table({'Patterns': _pa.array([r[0] for r in rows], _pa.list_(_pa.string())),
                           'Support': _pa.array([numType(r[1]) for r in rows],
                                                _pa.float64() if numType is float else _pa.int64())})
        if fmt == 'orc':
            import pyarrow.orc as _orc
            _orc.write_table(table, outFile)
        else:                                                         # arrow: IPC file format
            import pyarrow.ipc as _ipc
            with _pa.OSFile(outFile, 'wb') as sink:
                with _ipc.new_file(sink, table.schema) as writer:
                    writer.write_table(table)

    def _saveDistributed(self, outFile, fmt):
        """Executors convert the pattern files of outputDir into outFile (a directory of part files)."""
        sc = self._getSparkContext(outFile)
        _deletePath(sc, outFile)
        lines = sc.textFile(self._outputDir.rstrip('/') + '/*')
        if fmt in ('csv', 'tsv', 'txt'):
            lines.saveAsTextFile(outFile)
        elif fmt in ('json', 'jsonl'):
            lines.map(_parsePatternLine).map(_patternToJson).saveAsTextFile(outFile)
        elif fmt == 'rdd':
            lines.map(_parsePatternLine).saveAsPickleFile(outFile)
        else:
            getattr(self.getPatternsAsSparkDataFrame().write, fmt)(outFile)

    def printResults(self):
        """Prints the results of the execution"""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())
        if self._summary:
            s = self._summary
            print("Work units: %d, split heavy items: %d, replication factor: %.2f, partition imbalance: %.2f"
                  % (s['numUnits'], len(s['heavyItems']), s['replicationFactor'], s['partitionImbalance']))


def _workersHaveEngine(sc):
    """
    Asks the workers whether they can import this module. The probe is a nested function, which is sent to the workers
    by value, so it runs on a worker that has no PAMI at all.
    """
    name = __name__

    def probe(_):
        import importlib
        try:
            importlib.import_module(name)
            return True
        except Exception:
            return False
    slices = max(2, int(getattr(sc, 'defaultParallelism', 2) or 2))
    return all(sc.parallelize(range(slices), slices).map(probe).collect())


def _shipSources(sc):
    """
    Makes the executor-side code importable on the workers, once per SparkContext. The functions that the executors run
    live in this module and need the modules of PAMI that it imports, the standard library, pandas and PySpark.
    Workers that can import them (local mode, or a cluster with PAMI installed) are left alone. Otherwise the modules
    of PAMI that the driver has loaded are shipped as a small copy of the package, so the workers do not need an
    installation of PAMI.
    """
    if getattr(sc, '_pamiFrequentPatternSources', False):
        return
    try:
        if _workersHaveEngine(sc):
            sc._pamiFrequentPatternSources = True
            return
        import tempfile as _tempfile
        import zipfile as _zipfile
        here = _os.path.dirname(_os.path.abspath(__file__))                 # .../PAMI/frequentPattern/pyspark
        root = _os.path.dirname(_os.path.dirname(_os.path.dirname(here)))   # the directory that holds PAMI
        names = [_os.path.relpath(path, root).replace(_os.sep, '/') for path in
                 sorted({m.__file__ for k, m in list(_sys.modules.items()) if k.split('.')[0] == 'PAMI' and
                         (getattr(m, '__file__', None) or '').endswith('.py')})]
        if not all(_os.path.isfile(_os.path.join(root, name)) for name in names):
            return
        archive = _os.path.join(_tempfile.mkdtemp(prefix='pami-spark-'), 'pamiFrequentPatternSpark.zip')
        with _zipfile.ZipFile(archive, 'w') as z:
            for name in names:
                if name.endswith('__init__.py'):
                    # the packages of the archive hold only a part of PAMI. extend_path lets a worker that has
                    # another copy of PAMI on its path find the other modules of PAMI there.
                    with open(_os.path.join(root, name), encoding='utf-8-sig') as fh:
                        z.writestr(name, fh.read() + "\n__path__ = __import__('pkgutil').extend_path(__path__, "
                                                     "__name__)\n")
                else:
                    z.write(_os.path.join(root, name), name)
        sc.addPyFile(archive)
        sc._pamiFrequentPatternSources = True
    except Exception:                                                       # pragma: no cover
        # the workers then need PAMI on their own Python path, as in local mode
        pass


def _main(algorithm, argv):
    """The command line of parallelFPGrowth.py and parallelECLAT.py."""
    args = list(argv[1:])
    fmt = 'csv'
    if len(args) >= 5 and args[-1].lower().lstrip('.') in _OUTPUT_FORMATS + tuple(_OUTPUT_ALIASES):
        fmt = args.pop()
    if len(args) in (4, 5):
        sep = args[4] if len(args) == 5 else '\t'
        obj = algorithm(args[0], args[2], int(args[3]), sep)
        obj.mine()
        obj.save(args[1], fmt)
        obj.printResults()
    else:
        print("Usage: python3 %s.py <inputFile> <outputFile> <minSup> <numWorkers> [sep] [outputFormat]"
              % algorithm.__name__)
        print("Input formats (from the extension): " + ', '.join(sorted(_INPUT_EXTENSIONS)))
        print("Output formats: " + ', '.join(_OUTPUT_FORMATS) + " (default csv)")
        _sys.exit(1)
