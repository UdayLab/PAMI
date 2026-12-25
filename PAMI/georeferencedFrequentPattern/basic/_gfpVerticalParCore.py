"""Improved vertical miners of geo-referenced frequent patterns: GFP-BitDFS+, GFP-CBitDFS+ and GFP-TidDFS+.

They find the same patterns and supports as GFPVertical.py (and FSP-growth). Common to all three:
  T1 class-local tid re-indexing: the class of a frequent item x (all GFPs whose smallest item is x) lives in the tid
     space of T(x) only, re-numbered 0..sup(x)-1, so vectors have ceil(sup(x)/64) words instead of ceil(|TDB|/64);
  T2 galloping (exponential + binary) search to project the long tid-list of a neighbour onto the short T(x);
  T3 neighbourhood-restricted equivalence classes with a local adjacency matrix of N>(x);
  T4 compiled kernels (Numba/LLVM) on machine words with hardware POPCNT (llvm.ctpop);
  T5 iterative depth-first search with an explicit stack of frames and stack-allocated arenas (no allocation per node);
  T6 independent class tasks, executed by P threads that release the GIL, with largest-estimated-cost-first dynamic
     scheduling;
  T7 a compiled reader of the input files (_gfpFastIO.py).
Representation-specific:
  GFP-BitDFS+   dense local bit vectors, AND over the overlapping non-zero word range only (zero-word trimming), with
                early abandonment when the remaining words cannot reach minSup;
  GFP-CBitDFS+  complementary bitsets D(Px) = T(P) \\ T(Px) stored sparsely (only non-zero words), joined by a merge on
                the word index, D(Pxy) = D(Py) AND NOT D(Px), abandoned as soon as popcount(D) > sup(Px) - minSup;
  GFP-TidDFS+   local int32 tid-lists, intersected by a merge with early abandonment, or by galloping when one list is
                more than 16 times longer than the other.
"""
import math, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
try:
    from numba import njit, types
    from numba.extending import intrinsic
except ImportError as _error:
    raise ImportError("GFPBitDFSPlus, GFPCBitDFSPlus and GFPTidDFSPlus need the package numba, "
                      "the optional extra 'fast' of PAMI; install it with: pip install pami[fast]") from _error


@intrinsic
def _popc(typingctx, x):
    sig = types.uint64(types.uint64)

    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])
    return sig, codegen


# ---------------------------------------------------------------- shared helpers
@njit(cache=True, nogil=True)
def _grow1(a, need):
    if need <= a.shape[0]:
        return a
    b = np.empty(max(need, 2 * a.shape[0]), dtype=a.dtype)
    b[:a.shape[0]] = a
    return b


@njit(cache=True, nogil=True)
def _grow2(a, need):
    if need <= a.shape[0]:
        return a
    b = np.empty((max(need, 2 * a.shape[0]), a.shape[1]), dtype=a.dtype)
    b[:a.shape[0]] = a
    return b


@njit(cache=True, nogil=True)
def _project(xtids, s1, e1, s2, e2, out, gal, glob):
    """Positions p (0-based in T(x) = xtids[s1:e1]) of the tids that also occur in xtids[s2:e2]; galloping if long."""
    n1 = e1 - s1
    c = 0
    if e2 - s2 > gal * n1:
        lo = s2
        for p in range(n1):
            t = xtids[s1 + p]
            if lo >= e2:
                break
            if xtids[lo] < t:
                b = 1
                while lo + b < e2 and xtids[lo + b] < t:
                    b <<= 1
                l = lo + (b >> 1) + 1
                h = min(lo + b, e2)
                while l < h:
                    mid = (l + h) >> 1
                    if xtids[mid] < t:
                        l = mid + 1
                    else:
                        h = mid
                lo = l
            if lo < e2 and xtids[lo] == t:
                out[c] = t if glob else p
                c += 1
                lo += 1
    else:
        i = s1
        j = s2
        while i < e1 and j < e2:
            u = xtids[i]
            v = xtids[j]
            if u == v:
                out[c] = u if glob else i - s1
                c += 1
                i += 1
                j += 1
            elif u < v:
                i += 1
            else:
                j += 1
    return c


@njit(cache=True, nogil=True)
def _local(x, xptr, xtids, fptr, fnb, loc, buf, gal, glob):
    """Local items b (= N>(x)), adjacency A[j, i] (b_i in N>(b_j)), and the projected tid-lists (lptr, lpos)."""
    k = fptr[x + 1] - fptr[x]
    b = fnb[fptr[x]:fptr[x + 1]]
    for j in range(k):
        loc[b[j]] = j
    A = np.zeros((k, k), dtype=np.uint8)
    for j in range(k):
        y = b[j]
        for p in range(fptr[y], fptr[y + 1]):
            i = loc[fnb[p]]
            if i >= 0:
                A[j, i] = 1
    for j in range(k):
        loc[b[j]] = -1
    s1 = xptr[x]
    e1 = xptr[x + 1]
    lptr = np.zeros(k + 1, dtype=np.int64)
    tot = 0
    lpos = np.empty(k * (e1 - s1) if k * (e1 - s1) < 1 << 22 else 1 << 22, dtype=np.int32)
    for j in range(k):
        y = b[j]
        c = _project(xtids, s1, e1, xptr[y], xptr[y + 1], buf, gal, glob)
        lpos = _grow1(lpos, tot + c)
        lpos[tot:tot + c] = buf[:c]
        tot += c
        lptr[j + 1] = tot
    return b, A, lptr, lpos


@njit(cache=True, nogil=True)
def _out(opar, oitem, osup, on, p, it, s):
    if on == opar.shape[0]:
        opar = _grow1(opar, on + 1)
        oitem = _grow1(oitem, on + 1)
        osup = _grow1(osup, on + 1)
    opar[on] = p
    oitem[on] = it
    osup[on] = s
    return opar, oitem, osup


@njit(cache=True, nogil=True)
def _cand(cpar, citem, cn, p, it):
    """Append the candidate {it} + pattern(p) (encoded as in _out) to the candidate arrays."""
    if cn == cpar.shape[0]:
        cpar = _grow1(cpar, cn + 1)
        citem = _grow1(citem, cn + 1)
    cpar[cn] = p
    citem[cn] = it
    return cpar, citem


# ---------------------------------------------------------------- GFP-BitDFS+
@njit(cache=True, nogil=True)
def _mine_bit(xs, xptr, xtids, fptr, fnb, ms, nL, n, fl, keep):
    glob = (fl & 1) != 0; gal = np.int64(1) << 40 if (fl & 2) != 0 else 16
    trim = (fl & 4) == 0; abandon = (fl & 8) == 0
    loc = np.full(nL, -1, dtype=np.int64)
    opar = np.empty(1024, dtype=np.int64); oitem = np.empty(1024, dtype=np.int64); osup = np.empty(1024, dtype=np.int64)
    on = 0
    nc = 0; cn = 0   # candidates: pairs {x, b_j} whose support is computed, and joins of neighbouring members
    cpar = np.empty(1024 if keep else 1, dtype=np.int64); citem = np.empty(1024 if keep else 1, dtype=np.int64)
    buf = np.empty(max(1, int(np.max(np.diff(xptr))) if xptr.shape[0] > 1 else 1), dtype=np.int32)
    for xi in range(xs.shape[0]):
        x = xs[xi]
        m = xptr[x + 1] - xptr[x]
        if fptr[x + 1] == fptr[x]:
            continue
        b, A, lptr, lpos = _local(x, xptr, xtids, fptr, fnb, loc, buf, gal, glob)
        k = b.shape[0]
        W = ((n if glob else m) + 63) >> 6
        cap = 4 * k + 16
        D = np.zeros((cap, W), dtype=np.uint64)
        Mi = np.empty(cap, dtype=np.int64); Ms = np.empty(cap, dtype=np.int64); Mn = np.empty(cap, dtype=np.int64)
        Ml = np.empty(cap, dtype=np.int64); Mh = np.empty(cap, dtype=np.int64)
        top = 0
        for j in range(k):
            c = lptr[j + 1] - lptr[j]
            nc += 1
            if keep:
                cpar, citem = _cand(cpar, citem, cn, -(x + 1), b[j]); cn += 1
            if c >= ms:
                for w in range(W):
                    D[top, w] = 0
                for q in range(lptr[j], lptr[j + 1]):
                    p = lpos[q]
                    D[top, p >> 6] |= np.uint64(1) << np.uint64(p & 63)
                Mi[top] = j; Ms[top] = c
                Ml[top] = lpos[lptr[j]] >> 6 if trim else 0
                Mh[top] = (lpos[lptr[j + 1] - 1] >> 6) + 1 if trim else W
                opar, oitem, osup = _out(opar, oitem, osup, on, -(x + 1), b[j], c)
                Mn[top] = on; on += 1; top += 1
        if top == 0:
            continue
        fs = [0]; fe = [top]; fc = [0]
        while len(fs) > 0:
            f = len(fs) - 1
            i = fc[f]; e = fe[f]
            if i >= e:
                top = fs[f]; fs.pop(); fe.pop(); fc.pop()
                continue
            fc[f] = i + 1
            ci = Mi[i]
            start = top
            for j in range(i + 1, e):
                cj = Mi[j]
                if A[ci, cj] == 0:
                    continue
                nc += 1
                if keep:
                    cpar, citem = _cand(cpar, citem, cn, Mn[i], b[cj]); cn += 1
                lo = max(Ml[i], Ml[j]); hi = min(Mh[i], Mh[j])
                if trim and (lo >= hi or 64 * (hi - lo) < ms):
                    continue
                if top >= D.shape[0]:
                    D = _grow2(D, top + 1); Mi = _grow1(Mi, top + 1); Ms = _grow1(Ms, top + 1)
                    Mn = _grow1(Mn, top + 1); Ml = _grow1(Ml, top + 1); Mh = _grow1(Mh, top + 1)
                c = 0; first = -1; last = -1; ok = True
                for w in range(lo, hi):
                    v = D[i, w] & D[j, w]
                    D[top, w] = v
                    if v != 0:
                        c += _popc(v)
                        if first < 0:
                            first = w
                        last = w
                    if abandon and (w & 7) == 7 and c + 64 * (hi - 1 - w) < ms:
                        ok = False
                        break
                if ok and c >= ms:
                    Mi[top] = cj; Ms[top] = c
                    Ml[top] = first if trim else 0
                    Mh[top] = last + 1 if trim else W
                    opar, oitem, osup = _out(opar, oitem, osup, on, Mn[i], b[cj], c)
                    Mn[top] = on; on += 1; top += 1
            if top > start:
                fs.append(start); fe.append(top); fc.append(start)
    return opar[:on], oitem[:on], osup[:on], nc, cpar[:cn], citem[:cn]


# ---------------------------------------------------------------- GFP-CBitDFS+
@njit(cache=True, nogil=True)
def _mine_cbit(xs, xptr, xtids, fptr, fnb, ms, nL, n, fl, keep):
    glob = (fl & 1) != 0; gal = np.int64(1) << 40 if (fl & 2) != 0 else 16
    trim = (fl & 4) == 0; abandon = (fl & 8) == 0
    loc = np.full(nL, -1, dtype=np.int64)
    opar = np.empty(1024, dtype=np.int64); oitem = np.empty(1024, dtype=np.int64); osup = np.empty(1024, dtype=np.int64)
    on = 0
    nc = 0; cn = 0   # candidates: pairs {x, b_j} whose support is computed, and joins of neighbouring members
    cpar = np.empty(1024 if keep else 1, dtype=np.int64); citem = np.empty(1024 if keep else 1, dtype=np.int64)
    buf = np.empty(max(1, int(np.max(np.diff(xptr))) if xptr.shape[0] > 1 else 1), dtype=np.int32)
    for xi in range(xs.shape[0]):
        x = xs[xi]
        m = xptr[x + 1] - xptr[x]
        if fptr[x + 1] == fptr[x]:
            continue
        b, A, lptr, lpos = _local(x, xptr, xtids, fptr, fnb, loc, buf, gal, glob)
        k = b.shape[0]
        W = ((n if glob else m) + 63) >> 6
        cap = 4 * k + 16
        Mi = np.empty(cap, dtype=np.int64); Ms = np.empty(cap, dtype=np.int64); Mn = np.empty(cap, dtype=np.int64)
        Mb = np.empty(cap, dtype=np.int64); Me = np.empty(cap, dtype=np.int64)
        Wi = np.empty(max(1024, k * W), dtype=np.int32)   # arena: word index
        Wv = np.empty(max(1024, k * W), dtype=np.uint64)  # arena: word value
        dense = np.zeros(W, dtype=np.uint64)
        txb = np.zeros(W, dtype=np.uint64)
        if glob:
            for q in range(xptr[x], xptr[x + 1]):
                t = xtids[q]
                txb[t >> 6] |= np.uint64(1) << np.uint64(t & 63)
        top = 0; dt = 0
        for j in range(k):
            c = lptr[j + 1] - lptr[j]
            nc += 1
            if keep:
                cpar, citem = _cand(cpar, citem, cn, -(x + 1), b[j]); cn += 1
            if c >= ms:                           # D(x b_j) = T(x) \ T(b_j) in local tid space
                for w in range(W):
                    dense[w] = 0
                for q in range(lptr[j], lptr[j + 1]):
                    p = lpos[q]
                    dense[p >> 6] |= np.uint64(1) << np.uint64(p & 63)
                Wi = _grow1(Wi, dt + W); Wv = _grow1(Wv, dt + W)
                Mb[top] = dt
                for w in range(W):
                    full = ~np.uint64(0)
                    if w == W - 1 and (m & 63) != 0:
                        full = (np.uint64(1) << np.uint64(m & 63)) - np.uint64(1)
                    v = (txb[w] if glob else full) & ~dense[w]
                    if v != 0:
                        Wi[dt] = w; Wv[dt] = v; dt += 1
                Me[top] = dt; Mi[top] = j; Ms[top] = c
                opar, oitem, osup = _out(opar, oitem, osup, on, -(x + 1), b[j], c)
                Mn[top] = on; on += 1; top += 1
        if top == 0:
            continue
        fs = [0]; fe = [top]; fc = [0]; fd = [0]
        while len(fs) > 0:
            f = len(fs) - 1
            i = fc[f]; e = fe[f]
            if i >= e:
                top = fs[f]; dt = fd[f]; fs.pop(); fe.pop(); fc.pop(); fd.pop()
                continue
            fc[f] = i + 1
            ci = Mi[i]
            start = top; dstart = dt
            lim = Ms[i] - ms                      # popcount(D(Pxy)) may not exceed sup(Px) - minSup
            for j in range(i + 1, e):
                cj = Mi[j]
                if A[ci, cj] == 0:
                    continue
                nc += 1
                if keep:
                    cpar, citem = _cand(cpar, citem, cn, Mn[i], b[cj]); cn += 1
                if top >= Mi.shape[0]:
                    Mi = _grow1(Mi, top + 1); Ms = _grow1(Ms, top + 1); Mn = _grow1(Mn, top + 1)
                    Mb = _grow1(Mb, top + 1); Me = _grow1(Me, top + 1)
                nj = Me[j] - Mb[j]
                Wi = _grow1(Wi, dt + nj); Wv = _grow1(Wv, dt + nj)
                c = 0; ok = True; d0 = dt
                p = Mb[i]; pe = Me[i]
                for q in range(Mb[j], Me[j]):     # D(Py) AND NOT D(Px), merged on the word index
                    w = Wi[q]
                    while p < pe and Wi[p] < w:
                        p += 1
                    v = Wv[q]
                    if p < pe and Wi[p] == w:
                        v &= ~Wv[p]
                    if v != 0:
                        c += _popc(v)
                        if abandon and c > lim:
                            ok = False
                            break
                        Wi[dt] = w; Wv[dt] = v; dt += 1
                if ok and c <= lim:
                    Mb[top] = d0; Me[top] = dt; Mi[top] = cj; Ms[top] = Ms[i] - c
                    opar, oitem, osup = _out(opar, oitem, osup, on, Mn[i], b[cj], Ms[i] - c)
                    Mn[top] = on; on += 1; top += 1
                else:
                    dt = d0
            if top > start:
                fs.append(start); fe.append(top); fc.append(start); fd.append(dstart)
            else:
                dt = dstart
    return opar[:on], oitem[:on], osup[:on], nc, cpar[:cn], citem[:cn]


# ---------------------------------------------------------------- GFP-TidDFS+
@njit(cache=True, nogil=True)
def _isect(L, a0, a1, b0, b1, out0, ms, gal, abandon):
    """Intersect the sorted lists L[a0:a1], L[b0:b1] into L[out0:]; -1 if fewer than ms tids remain possible."""
    na = a1 - a0; nb = b1 - b0
    if na > nb:
        a0, a1, b0, b1, na, nb = b0, b1, a0, a1, nb, na
    if abandon and na < ms:
        return -1
    o = out0
    slack = na - ms
    if nb > gal * na:                              # galloping from the short list into the long one
        lo = b0
        for p in range(a0, a1):
            t = L[p]
            if lo < b1 and L[lo] < t:
                bb = 1
                while lo + bb < b1 and L[lo + bb] < t:
                    bb <<= 1
                l = lo + (bb >> 1) + 1
                h = min(lo + bb, b1)
                while l < h:
                    mid = (l + h) >> 1
                    if L[mid] < t:
                        l = mid + 1
                    else:
                        h = mid
                lo = l
            if lo < b1 and L[lo] == t:
                L[o] = t; o += 1; lo += 1
            else:
                slack -= 1
                if abandon and slack < 0:
                    return -1
    else:
        i = a0; j = b0
        while i < a1 and j < b1:
            u = L[i]; v = L[j]
            if u == v:
                L[o] = u; o += 1; i += 1; j += 1
            elif u < v:
                i += 1; slack -= 1
                if abandon and slack < 0:
                    return -1
            else:
                j += 1
    return o - out0 if o - out0 >= ms else -1


@njit(cache=True, nogil=True)
def _mine_tid(xs, xptr, xtids, fptr, fnb, ms, nL, n, fl, keep):
    glob = (fl & 1) != 0; gal = np.int64(1) << 40 if (fl & 2) != 0 else 16
    trim = (fl & 4) == 0; abandon = (fl & 8) == 0
    loc = np.full(nL, -1, dtype=np.int64)
    opar = np.empty(1024, dtype=np.int64); oitem = np.empty(1024, dtype=np.int64); osup = np.empty(1024, dtype=np.int64)
    on = 0
    nc = 0; cn = 0   # candidates: pairs {x, b_j} whose support is computed, and joins of neighbouring members
    cpar = np.empty(1024 if keep else 1, dtype=np.int64); citem = np.empty(1024 if keep else 1, dtype=np.int64)
    buf = np.empty(max(1, int(np.max(np.diff(xptr))) if xptr.shape[0] > 1 else 1), dtype=np.int32)
    for xi in range(xs.shape[0]):
        x = xs[xi]
        m = xptr[x + 1] - xptr[x]
        if fptr[x + 1] == fptr[x]:
            continue
        b, A, lptr, lpos = _local(x, xptr, xtids, fptr, fnb, loc, buf, gal, glob)
        k = b.shape[0]
        cap = 4 * k + 16
        Mi = np.empty(cap, dtype=np.int64); Ms = np.empty(cap, dtype=np.int64); Mn = np.empty(cap, dtype=np.int64)
        Mb = np.empty(cap, dtype=np.int64)
        L = np.empty(max(1024, 2 * lptr[k] + m), dtype=np.int32)   # arena of local tid-lists
        top = 0; dt = 0
        for j in range(k):
            c = lptr[j + 1] - lptr[j]
            nc += 1
            if keep:
                cpar, citem = _cand(cpar, citem, cn, -(x + 1), b[j]); cn += 1
            if c >= ms:
                L = _grow1(L, dt + c)
                L[dt:dt + c] = lpos[lptr[j]:lptr[j + 1]]
                Mb[top] = dt; dt += c; Mi[top] = j; Ms[top] = c
                opar, oitem, osup = _out(opar, oitem, osup, on, -(x + 1), b[j], c)
                Mn[top] = on; on += 1; top += 1
        if top == 0:
            continue
        fs = [0]; fe = [top]; fc = [0]; fd = [0]
        while len(fs) > 0:
            f = len(fs) - 1
            i = fc[f]; e = fe[f]
            if i >= e:
                top = fs[f]; dt = fd[f]; fs.pop(); fe.pop(); fc.pop(); fd.pop()
                continue
            fc[f] = i + 1
            ci = Mi[i]
            start = top; dstart = dt
            for j in range(i + 1, e):
                cj = Mi[j]
                if A[ci, cj] == 0:
                    continue
                nc += 1
                if keep:
                    cpar, citem = _cand(cpar, citem, cn, Mn[i], b[cj]); cn += 1
                if top >= Mi.shape[0]:
                    Mi = _grow1(Mi, top + 1); Ms = _grow1(Ms, top + 1); Mn = _grow1(Mn, top + 1); Mb = _grow1(Mb, top + 1)
                L = _grow1(L, dt + min(Ms[i], Ms[j]))
                c = _isect(L, Mb[i], Mb[i] + Ms[i], Mb[j], Mb[j] + Ms[j], dt, ms, gal, abandon)
                if c >= 0:
                    Mb[top] = dt; dt += c; Mi[top] = cj; Ms[top] = c
                    opar, oitem, osup = _out(opar, oitem, osup, on, Mn[i], b[cj], c)
                    Mn[top] = on; on += 1; top += 1
            if top > start:
                fs.append(start); fe.append(top); fc.append(start); fd.append(dstart)
            else:
                dt = dstart
    return opar[:on], oitem[:on], osup[:on], nc, cpar[:cn], citem[:cn]


# ---------------------------------------------------------------- loading and driver
@njit(cache=True, nogil=True)
def _count_ranked(ids, rank, xptr):
    for q in range(ids.shape[0]):
        r = rank[ids[q]]
        if r >= 0:
            xptr[r + 1] += 1


@njit(cache=True, nogil=True)
def _fill_ranked(ptr, ids, rank, pos, xtids, t0):
    """Append the tids t0 + t of the lines of one block to the tid-lists of the frequent items (rank space)."""
    for t in range(ptr.shape[0] - 1):
        for q in range(ptr[t], ptr[t + 1]):
            r = rank[ids[q]]
            if r >= 0:
                xtids[pos[r]] = t0 + t
                pos[r] += 1


def read_chunked(tt, path, sep="\t", chunk=1 << 24):
    """fastio's compiled parser applied to blocks of about 16 MB that end at a line break, so that the file is never
    held in memory as a whole; returns the blocks as a list of (ids int32, ptr int64) in the format of TokenTable.parse."""
    from PAMI.georeferencedFrequentPattern.basic._gfpFastIO import _parse
    parts = []
    with open(path, "rb") as f:
        rest = b""
        while True:
            blk = f.read(chunk)
            data = rest + blk
            if not blk:
                cut = len(data)
            else:
                cut = data.rfind(b"\n") + 1
                if cut == 0:
                    rest = data; continue
            rest = data[cut:]
            if cut:
                buf = np.frombuffer(data[:cut], dtype=np.uint8)
                ids = np.empty(cut // 2 + 16, dtype=np.int32); ptr = np.empty(cut // 64 + 16, dtype=np.int64)
                while True:
                    state = (tt.tab.copy(), tt.hs.copy(), tt.aoff.copy(), tt.n_arena, tt.n_ids)
                    st, m, nl, na, ni = _parse(buf, ord(sep), tt.tab, tt.hs, tt.arena, tt.aoff, tt.n_arena, tt.n_ids, ids, ptr)
                    if st == 0:
                        tt.n_arena, tt.n_ids = na, ni; break
                    tt.tab, tt.hs, tt.aoff, tt.n_arena, tt.n_ids = state
                    if st == 3:
                        a2 = np.empty(2 * tt.arena.shape[0], dtype=np.uint8); a2[:tt.n_arena] = tt.arena[:tt.n_arena]; tt.arena = a2
                    elif st == 4:
                        tt._grow_table()
                    elif st == 2:
                        ptr = np.empty(2 * ptr.shape[0], dtype=np.int64)
                    else:
                        raise RuntimeError("parser arrays too small")
                parts.append((ids[:m].copy(), ptr[:nl].copy()))
            if not blk:
                break
    return parts


def _concat(parts):
    ids = np.concatenate([p[0] for p in parts]) if parts else np.empty(0, dtype=np.int32)
    ptr, base = [np.zeros(1, dtype=np.int64)], 0
    for i, p in parts:
        ptr.append(p[1:] + base); base += len(i)
    return ids, np.concatenate(ptr)


_KERNELS = {"bit": _mine_bit, "cbit": _mine_cbit, "tid": _mine_tid}


class _VerticalPar:
    """Candidates: itemCandidates is the number of distinct items of the database and candidates the number of pairs
    {x, b_j} and of joins of two neighbouring members of a class whose support is computed (a join that is skipped by
    zero-word trimming or abandoned early is counted, as in the miners of _gfpVerticalCore). If keep is set to True
    before mine(), candidatePatterns lists the candidates (tuples of item names): the items, then the joins."""
    kind = "bit"
    name = ""
    keep = False

    def __init__(self, tdb, nb, minSup, sep="\t", threads=None, flags=0):
        """flags (ablation): 1 = no class-local re-indexing (T1), 2 = no galloping (T2), 4 = no zero-word trimming (T8),
        8 = no early abandonment (T9)."""
        self.flags = int(flags)
        self.tdb, self.nb, self.ms, self.sep = tdb, nb, minSup, sep
        self.threads = int(threads or os.environ.get("GFP_THREADS", 1))
        self.patterns, self.phases = {}, {}
        self.candidates, self.itemCandidates, self.candidatePatterns = 0, 0, None

    def mine(self):
        from PAMI.georeferencedFrequentPattern.basic._gfpFastIO import TokenTable
        T = time.time; t0 = T()
        tt = TokenTable()
        blocks = read_chunked(tt, self.tdb, self.sep)
        nids, nptr_ = _concat(read_chunked(tt, self.nb, self.sep))
        t1 = T()
        n = sum(len(p) - 1 for _, p in blocks); self.n = n
        ms = self.minSup = self.ms if isinstance(self.ms, int) else math.ceil(self.ms * n - 1e-9)
        nid = tt.n_ids
        sup = np.zeros(nid, dtype=np.int64)
        for i, _ in blocks:
            sup += np.bincount(i, minlength=nid)
        freq = np.nonzero((sup >= ms) & (sup > 0))[0]   # items of the neighbour file only are never frequent
        present = np.nonzero(sup)[0]   # the items of the database: their supports are the first candidates
        self.itemCandidates = len(present)
        self.candidatePatterns = [(tt.name(i),) for i in present.tolist()] if self.keep else None
        names = [tt.name(i) for i in freq]
        order = sorted(range(len(freq)), key=lambda r: (sup[freq[r]], names[r]))   # increasing support
        L = [names[r] for r in order]; nL = len(L)
        items = freq[order].astype(np.int64)
        rank = np.full(nid, -1, dtype=np.int64); rank[items] = np.arange(nL)
        xptr = np.zeros(nL + 1, dtype=np.int64)
        for i, _ in blocks:
            _count_ranked(i, rank, xptr)
        np.cumsum(xptr, out=xptr)
        pos = xptr[:-1].copy(); xtids = np.empty(xptr[nL], dtype=np.int32); t = 0
        for i, p in blocks:
            _fill_ranked(p, i, rank, pos, xtids, t); t += len(p) - 1
        del blocks
        # forward neighbours N>(x) in rank space; the last line of an item wins, as in PAMI's dictionary
        nlines = len(nptr_) - 1
        head = nids[nptr_[:-1]]
        lastline = np.full(nid, -1, dtype=np.int64); lastline[head] = np.arange(nlines)
        lineof = np.repeat(np.arange(nlines), np.diff(nptr_))
        hr = rank[head][lineof]; nr = rank[nids]
        sel = (lastline[head][lineof] == lineof) & (hr >= 0) & (nr >= 0) & (nr != hr)
        sel[nptr_[:-1]] = False
        hr, nr = hr[sel], nr[sel]
        # x, y are neighbours only if each lists the other (mutual rule); keys of the pairs (smaller, larger) rank
        fw = np.unique(hr[nr > hr] * nL + nr[nr > hr]); bw = np.unique(nr[nr < hr] * nL + hr[nr < hr])
        both = np.intersect1d(fw, bw, assume_unique=True)
        hr, fnb = both // nL, (both % nL).astype(np.int64)
        fptr = np.zeros(nL + 1, dtype=np.int64); np.cumsum(np.bincount(hr, minlength=nL), out=fptr[1:])
        s1 = np.diff(xptr); kf = np.diff(fptr)
        cost = s1 * (kf + 1) * (kf + 1)
        roots = np.nonzero(kf > 0)[0]; roots = roots[np.argsort(-cost[roots], kind="stable")]
        P = self.threads
        target = max(1, int(cost[roots].sum()) // (P * 32))
        chunks, cur, acc = [], [], 0
        for x in roots:
            cur.append(x); acc += cost[x]
            if acc >= target:
                chunks.append(np.array(cur, dtype=np.int64)); cur, acc = [], 0
        if cur:
            chunks.append(np.array(cur, dtype=np.int64))
        kern = _KERNELS[self.kind]
        args = (xptr, xtids, fptr, fnb, ms, nL, n, self.flags, self.keep)
        kern(np.empty(0, dtype=np.int64), *args)   # load the compiled kernel before the timed mining phase
        t2 = T()
        if P == 1:
            res = [kern(c, *args) for c in chunks]
        else:
            with ThreadPoolExecutor(P) as ex:
                res = list(ex.map(lambda c: kern(c, *args), chunks))
        t3 = T()
        out = {(L[r],): int(s1[r]) for r in range(nL)}
        self.candidates = 0
        for par, it, sp, nc, cpar, citem in res:
            pats = []
            for p, i, s in zip(par.tolist(), it.tolist(), sp.tolist()):
                pat = (pats[p] if p >= 0 else (L[-p - 1],)) + (L[i],)
                pats.append(pat); out[pat] = s
            self.candidates += int(nc)
            if self.keep:
                self.candidatePatterns.extend((pats[p] if p >= 0 else (L[-p - 1],)) + (L[i],)
                                              for p, i in zip(cpar.tolist(), citem.tolist()))
        self.index = out
        t4 = T()
        self.runtime = t4 - t0
        self.phases = {"read": t1 - t0, "prepare": t2 - t1, "mine": t3 - t2, "output": t4 - t3, "threads": P}

    startMine = mine

    def getPatterns(self):
        if not self.patterns:
            self.patterns = {"\t".join(k): v for k, v in self.index.items()}
        return self.patterns

    def getRuntime(self): return self.runtime


class GFPBitDFSPlus(_VerticalPar):
    kind, name = "bit", "GFP-BitDFS+"


class GFPCBitDFSPlus(_VerticalPar):
    kind, name = "cbit", "GFP-CBitDFS+"


class GFPTidDFSPlus(_VerticalPar):
    kind, name = "tid", "GFP-TidDFS+"
