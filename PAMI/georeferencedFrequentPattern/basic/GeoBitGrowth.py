"""GeoBit-growth: Geo-referenced Bitset pattern-growth with neighbourhood-local bitsets.

1. Identical transactions (restricted to the frequent items) are merged.
2. For every frequent item x, let b_0 < ... < b_k be its frequent neighbours that precede x in the L order (support
   descending). A transaction containing x is encoded by the bits j with b_j in the transaction: at most Delta bits.
3. The codes of x are mined recursively; the extension by b_j is one AND with the local adjacency bitset of b_j.
The output (patterns and supports) equals that of FSP-growth. Constructor and API are those of PAMI's FSPGrowth."""
from collections import Counter
from PAMI.georeferencedFrequentPattern.basic.FSPGrowth import FSPGrowth, _ab


class GeoBitGrowth(FSPGrowth):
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
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        self._minSup = minSup = self._convert(self._minSup)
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

        def rec(db, names, adj, suffix):
            sup = {}
            for p, w in db.items():
                while p:
                    low = p & -p
                    sup[low] = sup.get(low, 0) + w
                    p ^= low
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


class GeoBitGrowthNoMerge(GeoBitGrowth):
    """Ablation: without merging identical transactions."""
    _merge = False
