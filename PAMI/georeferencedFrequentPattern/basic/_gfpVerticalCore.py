"""Three vertical (Eclat-style) miners of geo-referenced frequent patterns (GFPs) that share one framework.

A GFP is a set of pairwise-neighbouring items X with sup(X) = |T(X)| >= minSup, where T(X) is the set of transactions
that contain every item of X. All three miners
  * scan the database twice (supports, then the vertical lists of the items with sup >= minSup),
  * order the frequent items by increasing support (ties by name) and give item k only the neighbours that follow it,
    N>(k), so that every pairwise-neighbouring set is enumerated exactly once (as an ordered path k1 < k2 < ... ), and
  * grow the class of prefix P by joining two members Px, Py (x < y) only if y is a neighbour of x; since Px and Py are
    GFPs, every item of P is already a neighbour of x and of y, so P + {x, y} is pairwise neighbouring.
They differ only in how T(X) is represented and joined:

  GFP-BitDFS   (bit vector)            T(Pxy) = T(Px) AND T(Py)               sup = popcount
  GFP-CBitDFS  (complementary bitset)  D(Pxy) = D(Py) AND NOT D(Px)            sup(Pxy) = sup(Px) - popcount(D(Pxy))
               where D(Px) = T(P) \\ T(Px) is the bitset of the transactions of the prefix that LOSE x (diffset, Zaki
               and Gouda, KDD 2003); the class of a single item uses D(xy) = T(x) AND NOT T(y).
  GFP-TidDFS   (tid-list)              T(Pxy) = sorted merge of the tid-lists of Px and Py, abandoned as soon as the
               remaining tids cannot reach minSup (min(|T(Px)|, |T(Py)|) >= minSup is checked first).

Constructor: Miner(transactions file, neighbour file, minSup as count (int) or fraction (float)). Input format as PAMI
(tab-separated items per line; neighbour file: item followed by its neighbours; two items are neighbours if each
lists the other). getPatterns() -> {"a\\tb": support}.

Candidates: itemCandidates is the number of distinct items of the database (the supports of the first scan) and
candidates the number of joins whose support is computed and tested. If the attribute keep is set to True before
mine(), candidatePatterns lists the candidates (tuples of item names): the items, then the joins.
"""
import math, time
from array import array


def _lines(path, sep):
    """The transactions (or neighbour lines) of a file under the parsing rules of PAMI's FSPGrowth: a line is stripped,
    split at sep, every token is right-stripped, empty tokens and duplicate items are dropped, empty lines are skipped."""
    with open(path, encoding="utf-8") as f:
        for l in f:
            t = list(dict.fromkeys(x.rstrip() for x in l.strip().split(sep) if x.rstrip()))
            if t:
                yield t


class _Vertical:
    name = "vertical"
    keep = False

    def __init__(self, tdb, nb, minSup, sep="\t"):
        self.tdb, self.nb, self.ms, self.sep = tdb, nb, minSup, sep
        self.patterns, self.index, self.candidates = {}, {}, 0
        self.itemCandidates, self.candidatePatterns = 0, None

    # ---- shared loading: supports, vertical lists, order, forward neighbour sets ----
    def _scan(self):
        cnt = {}; n = 0; sep = self.sep
        for l in _lines(self.tdb, sep):
            n += 1
            for i in l:
                cnt[i] = cnt.get(i, 0) + 1
        self.n = n
        self.itemCandidates = len(cnt)
        if self.keep:
            self.candidatePatterns = [(i,) for i in cnt]
        self.minSup = self.ms if isinstance(self.ms, int) else math.ceil(self.ms * n - 1e-9)
        freq = sorted((c, i) for i, c in cnt.items() if c >= self.minSup)
        self.L = [i for _, i in freq]; self.C = [c for c, _ in freq]
        R = {i: k for k, i in enumerate(self.L)}; self.R = R
        # neighbours: the last line of an item wins, and x, y are neighbours only if each lists the other (mutual rule)
        nL = len(self.L); F = [()] * nL; B = [frozenset()] * nL
        for p in _lines(self.nb, sep):
            k = R.get(p[0])
            if k is not None:
                rs = [R.get(q, -1) for q in p[1:]]
                F[k] = [r for r in rs if r > k]; B[k] = frozenset(r for r in rs if 0 <= r < k)
        self.N = [frozenset(r for r in F[k] if k in B[r]) for k in range(nL)]

    def _tidlists(self):
        R, sep = self.R, self.sep; T = [array("i") for _ in self.L]
        for t, l in enumerate(_lines(self.tdb, sep)):
            for i in l:
                k = R.get(i)
                if k is not None: T[k].append(t)
        return T

    def _bitvectors(self):
        R, sep, size = self.R, self.sep, (self.n >> 3) + 1
        B = [bytearray(size) for _ in self.L]
        for t, l in enumerate(_lines(self.tdb, sep)):
            b, v = t >> 3, 1 << (t & 7)
            for i in l:
                k = R.get(i)
                if k is not None: B[k][b] |= v
        return [int.from_bytes(x, "little") for x in B]

    def mine(self):
        t0 = time.time(); self._scan(); self._load(); self.tload = time.time() - t0
        self.index = {(x,): c for x, c in enumerate(self.C)}
        self._joins = [] if self.keep else None
        self._mine(); self.runtime = time.time() - t0
        if self.keep:
            L = self.L
            self.candidatePatterns.extend(tuple(L[i] for i in k) for k in self._joins)
        self._joins = None

    def startMine(self): self.mine()

    def getPatterns(self):
        if not self.patterns:
            self.patterns = {"\t".join(self.L[i] for i in k): v for k, v in self.index.items()}
        return self.patterns

    def getRuntime(self): return self.runtime

    def save(self, oFile):
        with open(oFile, "w", encoding="utf-8") as f:
            for k, v in self.getPatterns().items(): f.write(f"{k}:{v}\n")


class GFPBitDFS(_Vertical):
    """GFP-BitDFS: bit-vector join (one AND and one popcount per candidate)."""
    name = "GFP-BitDFS"

    def _load(self): self.T = self._bitvectors()

    def _mine(self):
        T, N, ms, out = self.T, self.N, self.minSup, self.index; nc = 0; kp = self._joins

        def grow(pre, ext):
            nonlocal nc
            for j, (x, tx) in enumerate(ext):
                q = pre + (x,); nx = N[x]; e = []
                for y, ty in ext[j + 1:]:
                    if y in nx:
                        nc += 1
                        if kp is not None: kp.append(q + (y,))
                        t = tx & ty; c = t.bit_count()
                        if c >= ms: e.append((y, t)); out[q + (y,)] = c
                if e: grow(q, e)
        for x, tx in enumerate(T):
            e = []
            for y in sorted(N[x]):
                nc += 1
                if kp is not None: kp.append((x, y))
                t = tx & T[y]; c = t.bit_count()
                if c >= ms: e.append((y, t)); out[(x, y)] = c
            if e: grow((x,), e)
        self.candidates = nc


class GFPCBitDFS(_Vertical):
    """GFP-CBitDFS: complementary-bitset (diffset) join; members of a class carry (item, D, sup)."""
    name = "GFP-CBitDFS"

    def _load(self): self.T = self._bitvectors()

    def _mine(self):
        T, N, ms, out, C = self.T, self.N, self.minSup, self.index, self.C; nc = 0; kp = self._joins

        def grow(pre, ext):                 # ext: (y, D(pre+y), sup(pre+y)), D relative to T(pre)
            nonlocal nc
            for j, (x, dx, sx) in enumerate(ext):
                q = pre + (x,); nx = N[x]; e = []; lim = sx - ms   # popcount(D) must not exceed lim
                for y, dy, sy in ext[j + 1:]:
                    if y in nx:
                        nc += 1
                        if kp is not None: kp.append(q + (y,))
                        d = dy & ~dx; c = d.bit_count()
                        if c <= lim: e.append((y, d, sx - c)); out[q + (y,)] = sx - c
                if e: grow(q, e)
        for x, tx in enumerate(T):
            e = []; lim = C[x] - ms
            for y in sorted(N[x]):
                nc += 1
                if kp is not None: kp.append((x, y))
                d = tx & ~T[y]; c = d.bit_count()
                if c <= lim: e.append((y, d, C[x] - c)); out[(x, y)] = C[x] - c
            if e: grow((x,), e)
        self.candidates = nc


def _intersect(a, b, ms):
    """Sorted merge of the tid-lists a and b; returns None as soon as the result cannot reach ms tids."""
    na, nb = len(a), len(b)
    if na > nb: a, b, na, nb = b, a, nb, na
    i = j = 0; out = array("i"); app = out.append; slack = na - ms   # misses allowed in the shorter list
    if slack < 0: return None
    while i < na and j < nb:
        u, v = a[i], b[j]
        if u == v: app(u); i += 1; j += 1
        elif u < v:
            i += 1; slack -= 1
            if slack < 0: return None
        else: j += 1
    return out if len(out) >= ms else None


class GFPTidDFS(_Vertical):
    """GFP-TidDFS: tid-list join by a bounded sorted merge (early abandonment once minSup is unreachable)."""
    name = "GFP-TidDFS"

    def _load(self): self.T = self._tidlists()

    def _mine(self):
        T, N, ms, out = self.T, self.N, self.minSup, self.index; nc = 0; kp = self._joins

        def grow(pre, ext):
            nonlocal nc
            for j, (x, tx) in enumerate(ext):
                q = pre + (x,); nx = N[x]; e = []
                for y, ty in ext[j + 1:]:
                    if y in nx:
                        nc += 1
                        if kp is not None: kp.append(q + (y,))
                        t = _intersect(tx, ty, ms)
                        if t is not None: e.append((y, t)); out[q + (y,)] = len(t)
                if e: grow(q, e)
        for x, tx in enumerate(T):
            e = []
            for y in sorted(N[x]):
                nc += 1
                if kp is not None: kp.append((x, y))
                t = _intersect(tx, T[y], ms)
                if t is not None: e.append((y, t)); out[(x, y)] = len(t)
            if e: grow((x,), e)
        self.candidates = nc
