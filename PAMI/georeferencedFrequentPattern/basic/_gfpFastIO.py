"""Compiled reader for transactional and neighbour files with the parsing rules of PAMI's FSPGrowth:
a line is stripped, split at the separator, every token is right-stripped, empty tokens are dropped, duplicate items
of a line are removed (first occurrence kept), and lines without tokens are skipped. Tokens are mapped to integer ids
by an open-addressing hash table over their bytes, so that no Python string is created per occurrence."""
import numpy as np
try:
    from numba import njit
except ImportError as _error:
    raise ImportError("The compiled reader of the geo-referenced frequent-pattern miners needs the package numba, "
                      "the optional extra 'fast' of PAMI; install it with: pip install pami[fast]") from _error


@njit(cache=True, nogil=True)
def _isspace(c):
    return c == 32 or (9 <= c <= 13)


@njit(cache=True, nogil=True)
def _rehash(hs, n_ids, size):
    t2 = np.full(size, -1, dtype=np.int64)
    m2 = size - 1
    for j in range(n_ids):
        q = np.int64(hs[j] & np.uint64(m2))
        while t2[q] >= 0:
            q = (q + 1) & m2
        t2[q] = j
    return t2


@njit(cache=True, nogil=True)
def _parse(buf, sep, tab, hs, arena, aoff, n_arena, n_ids, ids, ptr):
    """Parse all lines into the preallocated arrays. Returns (status, m, nl, n_arena, n_ids); status 0 = done,
    1 = ids full, 2 = ptr full, 3 = arena full, 4 = token table full (the caller enlarges the array and restarts)."""
    n = buf.shape[0]
    U = hs.shape[0]
    mask = tab.shape[0] - 1
    ptr[0] = 0
    nl = 1
    m = 0
    last = np.full(U, -1, dtype=np.int64)  # last line in which an id occurred (dedupe)
    line = 0
    i = 0
    while i < n:
        j = i
        while j < n and buf[j] != 10:
            j += 1
        s, e = i, j
        while s < e and _isspace(buf[s]):
            s += 1
        while e > s and _isspace(buf[e - 1]):
            e -= 1
        start_m = m
        t = s
        while s < e and t <= e:
            u = t
            while u < e and buf[u] != sep:
                u += 1
            te = u
            while te > t and _isspace(buf[te - 1]):
                te -= 1
            if te > t:
                ln = te - t
                h = np.uint64(14695981039346656037)
                for q in range(t, te):
                    h = (h ^ np.uint64(buf[q])) * np.uint64(1099511628211)
                h ^= h >> np.uint64(33)
                h *= np.uint64(0xff51afd7ed558ccd)
                h ^= h >> np.uint64(33)
                p = np.int64(h & np.uint64(mask))
                k = -1
                while True:
                    c = tab[p]
                    if c < 0:
                        break
                    if hs[c] == h and aoff[c + 1] - aoff[c] == ln:
                        same = True
                        a0 = aoff[c]
                        for q in range(ln):
                            if arena[a0 + q] != buf[t + q]:
                                same = False
                                break
                        if same:
                            k = c
                            break
                    p = (p + 1) & mask
                if k < 0:  # new token
                    if n_arena + ln > arena.shape[0]:
                        return 3, m, nl, n_arena, n_ids
                    if n_ids + 1 >= U or 2 * (n_ids + 1) > tab.shape[0]:
                        return 4, m, nl, n_arena, n_ids
                    k = n_ids
                    for q in range(ln):
                        arena[n_arena + q] = buf[t + q]
                    n_arena += ln
                    aoff[k + 1] = n_arena
                    hs[k] = h
                    tab[p] = k
                    n_ids += 1
                if last[k] != line:
                    last[k] = line
                    if m == ids.shape[0]:
                        return 1, m, nl, n_arena, n_ids
                    ids[m] = k
                    m += 1
            t = u + 1
        if m > start_m:
            if nl == ptr.shape[0]:
                return 2, m, nl, n_arena, n_ids
            ptr[nl] = m
            nl += 1
            line += 1
        i = j + 1
    return 0, m, nl, n_arena, n_ids


@njit(cache=True, nogil=True)
def csr_transpose(ptr, col, ncol):
    """Rows -> columns: returns (cptr, rows) with the rows of every column in ascending order (counting sort)."""
    cptr = np.zeros(ncol + 1, dtype=np.int64)
    for q in range(col.shape[0]):
        cptr[col[q] + 1] += 1
    for c in range(ncol):
        cptr[c + 1] += cptr[c]
    pos = cptr[:-1].copy()
    rows = np.empty(col.shape[0], dtype=np.int64)
    for r in range(ptr.shape[0] - 1):
        for q in range(ptr[r], ptr[r + 1]):
            c = col[q]
            rows[pos[c]] = r
            pos[c] += 1
    return cptr, rows


@njit(cache=True, nogil=True)
def remap(ptr, ids, rank_of):
    """Keep the tokens with rank >= 0 and replace them by their ranks; returns (ptr, ranks)."""
    m = ptr.shape[0] - 1
    out = np.empty(ids.shape[0], dtype=np.int64)
    p2 = np.zeros(m + 1, dtype=np.int64)
    k = 0
    for r in range(m):
        for q in range(ptr[r], ptr[r + 1]):
            v = rank_of[ids[q]]
            if v >= 0:
                out[k] = v
                k += 1
        p2[r + 1] = k
    return p2, out[:k].copy()


class TokenTable:
    """Token -> id table shared by the files parsed with it (ids are assigned in order of first occurrence)."""

    def __init__(self, U=1 << 18, arena=1 << 24):
        self.U = U
        self.tab = np.full(2 * U, -1, dtype=np.int64)
        self.hs = np.empty(U, dtype=np.uint64)
        self.arena = np.empty(arena, dtype=np.uint8)
        self.aoff = np.zeros(U + 1, dtype=np.int64)
        self.n_arena = 0
        self.n_ids = 0

    def _grow_table(self):
        self.U *= 2
        hs = np.empty(self.U, dtype=np.uint64); hs[:self.n_ids] = self.hs[:self.n_ids]; self.hs = hs
        ao = np.zeros(self.U + 1, dtype=np.int64); ao[:self.n_ids + 1] = self.aoff[:self.n_ids + 1]; self.aoff = ao
        self.tab = _rehash(self.hs, self.n_ids, 2 * self.U)

    def parse(self, path, sep="\t"):
        buf = np.fromfile(path, dtype=np.uint8)
        ids = np.empty(max(1024, buf.shape[0] // 8), dtype=np.int32)
        ptr = np.empty(max(1024, buf.shape[0] // 256), dtype=np.int64)
        state = (self.tab.copy(), self.hs.copy(), self.aoff.copy(), self.n_arena, self.n_ids)
        while True:
            st, m, nl, na, ni = _parse(buf, ord(sep), self.tab, self.hs, self.arena, self.aoff, self.n_arena,
                                       self.n_ids, ids, ptr)
            if st == 0:
                self.n_arena, self.n_ids = na, ni
                return ids[:m].copy(), ptr[:nl].copy()
            # enlarge the full array and parse the file again from the state before this file
            self.tab, self.hs, self.aoff, self.n_arena, self.n_ids = (state[0].copy(), state[1].copy(),
                                                                      state[2].copy(), state[3], state[4])
            if st == 1:
                ids = np.empty(2 * ids.shape[0], dtype=np.int32)
            elif st == 2:
                ptr = np.empty(2 * ptr.shape[0], dtype=np.int64)
            elif st == 3:
                a = np.empty(2 * self.arena.shape[0], dtype=np.uint8); a[:self.n_arena] = self.arena[:self.n_arena]
                self.arena = a
            else:
                self._grow_table()
            state = (self.tab.copy(), self.hs.copy(), self.aoff.copy(), self.n_arena, self.n_ids)

    def name(self, i):
        return bytes(self.arena[self.aoff[i]:self.aoff[i + 1]]).decode("utf-8")
