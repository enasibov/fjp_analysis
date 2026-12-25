"""
Implementations of Fuzzy Joint Points (FJP) based clustering algorithms
and helpers, written for a controlled time/space-complexity comparison.

All FJP-family routines are compiled with numba (single thread) so that the
constant factors are comparable across algorithms.

Algorithms
----------
fjp_original   : FJP (Nasibov & Ulutagay, 2007)             time O(n^4),          space O(n^2)
mfjp           : Modified FJP (Ulutagay & Nasibov, 2013)    time O(n^3 log n),    space O(n^2)
ofjp           : Optimal-time FJP (Nasibov et al., 2015)    time O(n^2)*,         space O(n^2)
alpha_scan     : alpha-Scan heuristic (Nasibov et al., 2015) time O(r n^2),        space O(n^2)
rsfjp          : Reduced-space FJP, Prim + indexed binary heap
                 (Atilgan & Nasibov, 2019)                  time O(n^2 log n),    space O(n)
dpfjp          : dense (array) Prim FJP                     time O(n^2),          space O(n)
dtfjp          : Delaunay-EMST FJP (d <= 3)                 time O(n log n) exp., space O(n)

(*) see the discussion of the TC-heap pop count in the paper.
"""
import math
import numpy as np
from numba import njit

# ---------------------------------------------------------------------------
# basic helpers
# ---------------------------------------------------------------------------


@njit(cache=True)
def _dist(X, i, j):
    s = 0.0
    for k in range(X.shape[1]):
        t = X[i, k] - X[j, k]
        s += t * t
    return math.sqrt(s)


@njit(cache=True)
def distance_matrix(X):
    n = X.shape[0]
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = _dist(X, i, j)
            D[i, j] = d
            D[j, i] = d
    return D


@njit(cache=True)
def neighborhood_relation(D):
    n = D.shape[0]
    dmax = 0.0
    for i in range(n):
        for j in range(n):
            if D[i, j] > dmax:
                dmax = D[i, j]
    T = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            T[i, j] = 1.0 - D[i, j] / dmax
    return T, dmax


@njit(cache=True)
def relation_direct(X):
    """Fuzzy neighborhood relation T computed in place (one n x n matrix)."""
    n = X.shape[0]
    T = np.empty((n, n))
    dmax = 0.0
    for i in range(n):
        T[i, i] = 0.0
        for j in range(i + 1, n):
            d = _dist(X, i, j)
            T[i, j] = d
            T[j, i] = d
            if d > dmax:
                dmax = d
    for i in range(n):
        for j in range(n):
            T[i, j] = 1.0 - T[i, j] / dmax
    return T, dmax


@njit(cache=True)
def maxmin_compose(A, B):
    n = A.shape[0]
    C = np.zeros((n, n))
    for i in range(n):
        for k in range(n):
            a = A[i, k]
            if a == 0.0:
                continue
            for j in range(n):
                b = B[k, j]
                m = a if a < b else b
                if m > C[i, j]:
                    C[i, j] = m
    return C


@njit(cache=True)
def clusters_from_relation(R, alpha):
    """Procedure Clusters: connected classes of the alpha-cut of a
    (transitive) relation matrix R. O(n^2)."""
    n = R.shape[0]
    lab = -np.ones(n, dtype=np.int64)
    k = 0
    stack = np.empty(n, dtype=np.int64)
    for s in range(n):
        if lab[s] >= 0:
            continue
        lab[s] = k
        top = 0
        stack[top] = s
        top += 1
        while top > 0:
            top -= 1
            a = stack[top]
            for b in range(n):
                if lab[b] < 0 and R[a, b] >= alpha:
                    lab[b] = k
                    stack[top] = b
                    top += 1
        k += 1
    return lab, k


@njit(cache=True)
def max_gap_bucket(V):
    """Procedure MaxGap (linear-time bucketing, Nasibov et al. 2015).
    Returns (lower, upper) end points of the maximum gap of the unsorted
    array V."""
    h = V.shape[0]
    vmin = V[0]
    vmax = V[0]
    for i in range(h):
        if V[i] < vmin:
            vmin = V[i]
        if V[i] > vmax:
            vmax = V[i]
    if h < 2 or vmax == vmin:
        return vmin, vmax
    nb = h - 1
    gamma = (vmax - vmin) / nb
    bmin = np.full(nb, np.inf)
    bmax = np.full(nb, -np.inf)
    for i in range(h):
        k = int((V[i] - vmin) / gamma)
        if k >= nb:
            k = nb - 1
        if V[i] < bmin[k]:
            bmin[k] = V[i]
        if V[i] > bmax[k]:
            bmax[k] = V[i]
    best = -1.0
    lo = vmin
    hi = vmax
    prev = -np.inf
    for k in range(nb):
        if bmin[k] == np.inf:
            continue
        if prev != -np.inf:
            g = bmin[k] - prev
            if g > best:
                best = g
                lo = prev
                hi = bmin[k]
        prev = bmax[k]
    return lo, hi


@njit(cache=True)
def _uf_find(p, x):
    r = x
    while p[r] != r:
        r = p[r]
    while p[x] != r:
        nx = p[x]
        p[x] = r
        x = nx
    return r


@njit(cache=True)
def cut_tree(n, eu, ev, ew, thr):
    """Remove tree edges with weight > thr; label components with
    union-find + path compression (procedure Compress)."""
    p = np.arange(n)
    for e in range(eu.shape[0]):
        if ew[e] <= thr:
            a = _uf_find(p, eu[e])
            b = _uf_find(p, ev[e])
            if a != b:
                p[a] = b
    lab = -np.ones(n, dtype=np.int64)
    k = 0
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        r = _uf_find(p, i)
        if lab[r] < 0:
            lab[r] = k
            k += 1
        out[i] = lab[r]
    return out, k


# ---------------------------------------------------------------------------
# 1. FJP (original)  O(n^4)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _fjp_original(X):
    n = X.shape[0]
    D = distance_matrix(X)
    T, dmax = neighborhood_relation(D)
    # Step 3: transitive closure by the definition: T^n-1 via n-2 compositions
    Th = T.copy()
    for _ in range(n - 2):
        Th = maxmin_compose(Th, T)
    # Steps 4-7: iterate over merge levels
    alphas = np.empty(n + 1)
    alphas[0] = 1.0
    h = 0
    lab = np.arange(n)
    k = n
    while k > 1:
        # Step 5: minimum distance between current clusters
        dh = np.inf
        for i in range(n):
            for j in range(i + 1, n):
                if lab[i] != lab[j] and D[i, j] < dh:
                    dh = D[i, j]
        h += 1
        alphas[h] = 1.0 - dh / dmax
        # Step 6: clusters at alpha_h
        lab, k = clusters_from_relation(Th, alphas[h])
    # Step 8
    best = -1.0
    z = 0
    for i in range(h):
        g = alphas[i] - alphas[i + 1]
        if g > best:
            best = g
            z = i
    lab, k = clusters_from_relation(Th, alphas[z])
    return lab, alphas[z]


def fjp_original(X):
    return _fjp_original(np.ascontiguousarray(X, dtype=np.float64))


# ---------------------------------------------------------------------------
# 2. MFJP  O(n^3 log n)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _mfjp(X):
    n = X.shape[0]
    T, dmax = relation_direct(X)
    # Lemma 1: repeated squaring
    Th = T
    m = 1
    while m < n - 1:
        Th = maxmin_compose(Th, Th)
        m *= 2
    # Step 4: unique values sorted (O(n^2 log n))
    V = np.unique(Th.ravel())[::-1]
    best = -1.0
    z = 0
    for i in range(V.shape[0] - 1):
        g = V[i] - V[i + 1]
        if g > best:
            best = g
            z = i
    lab, k = clusters_from_relation(Th, V[z])
    return lab, V[z]


def mfjp(X):
    return _mfjp(np.ascontiguousarray(X, dtype=np.float64))


# ---------------------------------------------------------------------------
# 3. OFJP  (TC-heap of Lee 2001 + MaxGap)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _sift_down(hv, hi, hj, start, size):
    i = start
    while True:
        l = 2 * i + 1
        if l >= size:
            break
        c = l
        r = l + 1
        if r < size and hv[r] > hv[l]:
            c = r
        if hv[c] > hv[i]:
            hv[i], hv[c] = hv[c], hv[i]
            hi[i], hi[c] = hi[c], hi[i]
            hj[i], hj[c] = hj[c], hj[i]
            i = c
        else:
            break


@njit(cache=True)
def _ofjp(X):
    n = X.shape[0]
    T, dmax = relation_direct(X)
    # TC-heap
    m = n * (n - 1) // 2
    hv = np.empty(m)
    hi = np.empty(m, dtype=np.int32)
    hj = np.empty(m, dtype=np.int32)
    p = 0
    for i in range(n):
        for j in range(i + 1, n):
            hv[p] = T[i, j]
            hi[p] = i
            hj[p] = j
            p += 1
    for s in range(m // 2 - 1, -1, -1):  # O(n^2) build
        _sift_down(hv, hi, hj, s, m)
    Th = np.full((n, n), -1.0)  # -1 = blank
    for i in range(n):
        Th[i, i] = 1.0
    # component membership lists (I = blank-free cells of a column)
    comp = np.arange(n)
    members = np.empty(n, dtype=np.int64)  # linked list
    nxt = -np.ones(n, dtype=np.int64)
    head = np.arange(n)
    tail = np.arange(n)
    size = np.ones(n, dtype=np.int64)
    filled = n
    total = n * n
    V = np.empty(n)  # distinct closure values (merge levels)
    V[0] = 1.0
    nv = 1
    pops = 0
    while filled < total:
        t = hv[0]
        i0 = hi[0]
        j0 = hj[0]
        # delete root
        m -= 1
        hv[0] = hv[m]
        hi[0] = hi[m]
        hj[0] = hj[m]
        _sift_down(hv, hi, hj, 0, m)
        pops += 1
        if Th[i0, j0] < 0.0:
            ci = comp[i0]
            cj = comp[j0]
            a = head[ci]
            while a >= 0:
                b = head[cj]
                while b >= 0:
                    Th[a, b] = t
                    Th[b, a] = t
                    b = nxt[b]
                a = nxt[a]
            filled += 2 * size[ci] * size[cj]
            # merge lists (smaller into larger)
            if size[ci] < size[cj]:
                ci, cj = cj, ci
            b = head[cj]
            while b >= 0:
                comp[b] = ci
                b = nxt[b]
            nxt[tail[ci]] = head[cj]
            tail[ci] = tail[cj]
            size[ci] += size[cj]
            V[nv] = t
            nv += 1
    lo, hi_ = max_gap_bucket(V[:nv])
    lab, k = clusters_from_relation(Th, hi_)
    return lab, hi_, pops


def ofjp(X, return_pops=False):
    lab, a, pops = _ofjp(np.ascontiguousarray(X, dtype=np.float64))
    if return_pops:
        return lab, a, pops
    return lab, a


# ---------------------------------------------------------------------------
# 4. alpha-Scan  O(r n^2)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _components_T(T, alpha, lab, stack):
    n = T.shape[0]
    for i in range(n):
        lab[i] = -1
    k = 0
    for s in range(n):
        if lab[s] >= 0:
            continue
        lab[s] = k
        top = 0
        stack[top] = s
        top += 1
        while top > 0:
            top -= 1
            a = stack[top]
            for b in range(n):
                if lab[b] < 0 and T[a, b] >= alpha:
                    lab[b] = k
                    stack[top] = b
                    top += 1
        k += 1
    return k


@njit(cache=True)
def _alpha_scan(X, dalpha):
    n = X.shape[0]
    T, dmax = relation_direct(X)
    lab = np.empty(n, dtype=np.int64)
    best = np.zeros(n, dtype=np.int64)
    stack = np.empty(n, dtype=np.int64)
    kl = 0
    rc = 0
    rmax = 0
    az = 1.0
    ac = 1.0 - dalpha  # the trivial level alpha = 1 (all singletons) is skipped
    k = n
    it = 0
    while True:
        k = _components_T(T, ac, lab, stack)
        it += 1
        if k == kl:
            rc += 1
        else:
            rc = 1
            kl = k
        if rc > rmax and k > 1:
            rmax = rc
            az = ac
            best[:] = lab
        ac = ac - dalpha
        if not (ac > 0 and k > 1):
            break
    return best, az, it


def alpha_scan(X, dalpha=0.05, return_iters=False):
    lab, az, it = _alpha_scan(np.ascontiguousarray(X, dtype=np.float64), dalpha)
    if return_iters:
        return lab, az, it
    return lab, az


# ---------------------------------------------------------------------------
# 5. RSFJP: Prim with an indexed binary min-heap (decrease-key), O(n) space
# ---------------------------------------------------------------------------


@njit(cache=True)
def _heap_up(key, heap, pos, i):
    while i > 0:
        p = (i - 1) // 2
        if key[heap[i]] < key[heap[p]]:
            a = heap[i]
            b = heap[p]
            heap[i] = b
            heap[p] = a
            pos[b] = i
            pos[a] = p
            i = p
        else:
            break


@njit(cache=True)
def _heap_down(key, heap, pos, i, size):
    while True:
        l = 2 * i + 1
        if l >= size:
            break
        c = l
        r = l + 1
        if r < size and key[heap[r]] < key[heap[l]]:
            c = r
        if key[heap[c]] < key[heap[i]]:
            a = heap[i]
            b = heap[c]
            heap[i] = b
            heap[c] = a
            pos[b] = i
            pos[a] = c
            i = c
        else:
            break


@njit(cache=True)
def _prim_heap(X):
    n = X.shape[0]
    key = np.full(n, np.inf)
    parent = -np.ones(n, dtype=np.int64)
    heap = np.arange(n)
    pos = np.arange(n)
    inh = np.ones(n, dtype=np.bool_)
    key[0] = 0.0
    size = n
    eu = np.empty(n - 1, dtype=np.int64)
    ev = np.empty(n - 1, dtype=np.int64)
    ew = np.empty(n - 1)
    ne = 0
    while size > 0:
        u = heap[0]
        size -= 1
        last = heap[size]
        heap[0] = last
        pos[last] = 0
        inh[u] = False
        _heap_down(key, heap, pos, 0, size)
        if parent[u] >= 0:
            eu[ne] = parent[u]
            ev[ne] = u
            ew[ne] = key[u]
            ne += 1
        for v in range(n):
            if inh[v]:
                d = _dist(X, u, v)
                if d < key[v]:
                    key[v] = d
                    parent[v] = u
                    _heap_up(key, heap, pos, pos[v])
    return eu, ev, ew


@njit(cache=True)
def _prim_dense(X):
    n = X.shape[0]
    key = np.full(n, np.inf)
    parent = -np.ones(n, dtype=np.int64)
    intree = np.zeros(n, dtype=np.bool_)
    eu = np.empty(n - 1, dtype=np.int64)
    ev = np.empty(n - 1, dtype=np.int64)
    ew = np.empty(n - 1)
    u = 0
    intree[0] = True
    for e in range(n - 1):
        best = np.inf
        bv = -1
        for v in range(n):
            if not intree[v]:
                d = _dist(X, u, v)
                if d < key[v]:
                    key[v] = d
                    parent[v] = u
                if key[v] < best:
                    best = key[v]
                    bv = v
        intree[bv] = True
        eu[e] = parent[bv]
        ev[e] = bv
        ew[e] = best
        u = bv
    return eu, ev, ew


@njit(cache=True)
def _fjp_from_mst(n, eu, ev, ew, trivial=True):
    # distinct closure values in distance space: {0} U MST edge lengths
    # (trivial=False drops the level 0, i.e. alpha = 1, as in RSFJP [2019])
    if trivial:
        V = np.empty(n)
        V[0] = 0.0
        V[1:] = ew
    else:
        V = ew.copy()
    lo, hi = max_gap_bucket(V)
    lab, k = cut_tree(n, eu, ev, ew, lo)
    return lab, lo


def _dmax_linear(X):
    return _dmax_numba(np.ascontiguousarray(X, dtype=np.float64))


@njit(cache=True)
def _dmax_numba(X):
    n = X.shape[0]
    m = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d = _dist(X, i, j)
            if d > m:
                m = d
    return m


def rsfjp(X):
    X = np.ascontiguousarray(X, dtype=np.float64)
    eu, ev, ew = _prim_heap(X)
    lab, lo = _fjp_from_mst(X.shape[0], eu, ev, ew)
    return lab, lo


def dpfjp(X, trivial=True):
    X = np.ascontiguousarray(X, dtype=np.float64)
    eu, ev, ew = _prim_dense(X)
    lab, lo = _fjp_from_mst(X.shape[0], eu, ev, ew, trivial)
    return lab, lo


def dtfjp(X):
    """Exact Euclidean MST from the Delaunay triangulation (d<=3)."""
    from scipy.spatial import Delaunay
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree
    X = np.ascontiguousarray(X, dtype=np.float64)
    n = X.shape[0]
    tri = Delaunay(X)
    s = tri.simplices
    k = s.shape[1]
    a = []
    b = []
    for i in range(k):
        for j in range(i + 1, k):
            a.append(s[:, i])
            b.append(s[:, j])
    a = np.concatenate(a)
    b = np.concatenate(b)
    lo_ = np.minimum(a, b)
    hi_ = np.maximum(a, b)
    key = np.unique(lo_.astype(np.int64) * n + hi_)
    a = key // n
    b = key % n
    w = np.sqrt(((X[a] - X[b]) ** 2).sum(1))
    w = np.maximum(w, 1e-300)  # keep zero-length edges in the sparse graph
    G = coo_matrix((w, (a, b)), shape=(n, n)).tocsr()
    M = minimum_spanning_tree(G).tocoo()
    eu = M.row.astype(np.int64)
    ev = M.col.astype(np.int64)
    ew = np.where(M.data <= 1e-300, 0.0, M.data)
    if eu.shape[0] != n - 1:  # duplicated points -> fall back
        return dpfjp(X)
    return _fjp_from_mst(n, eu, ev, ew)


# ---------------------------------------------------------------------------
# FN-DBSCAN (Nasibov & Ulutagay 2009), linear membership, KD-tree queries
# ---------------------------------------------------------------------------


def fn_dbscan(X, eps, eps1, eps2):
    """eps : neighborhood radius (on min-max normalised data, dmax<=1)
    eps1: minimum membership degree (level of the fuzzy neighborhood set)
    eps2: fuzzy core threshold relative to max fuzzy cardinality."""
    from sklearn.neighbors import KDTree
    X = np.ascontiguousarray(X, dtype=np.float64)
    n = X.shape[0]
    tree = KDTree(X)
    r = eps * (1.0 - eps1)  # membership >= eps1  <=>  d <= eps(1-eps1)
    ind, dist = tree.query_radius(X, r, return_distance=True)
    card = np.array([np.sum(1.0 - d / eps) for d in dist])
    core = card >= eps2 * card.max()
    lab = -np.ones(n, dtype=np.int64)
    k = 0
    for s in range(n):
        if lab[s] >= 0 or not core[s]:
            continue
        lab[s] = k
        stack = [s]
        while stack:
            a = stack.pop()
            if not core[a]:
                continue
            for b in ind[a]:
                if lab[b] < 0:
                    lab[b] = k
                    stack.append(b)
        k += 1
    return lab, k


def noise_filter(X, eps1, eps2):
    """Procedure NoiseFilter (Nasibov & Ulutagay 2007; Nasibov et al. 2015).
    Returns a boolean mask of the points kept."""
    from sklearn.neighbors import KDTree
    X = np.ascontiguousarray(X, dtype=np.float64)
    dmax = _dmax_linear(X) if X.shape[0] <= 30000 else _dmax_approx(X)
    tree = KDTree(X)
    ind, dist = tree.query_radius(X, (1.0 - eps1) * dmax, return_distance=True)
    card = np.array([np.sum(1.0 - d / dmax) for d in dist])
    return card >= eps2 * card.max()


def _dmax_approx(X):
    # diameter estimate from the bounding box corners' farthest points (2-approx.)
    c = X.mean(0)
    i = np.argmax(((X - c) ** 2).sum(1))
    j = np.argmax(((X - X[i]) ** 2).sum(1))
    return float(np.sqrt(((X[i] - X[j]) ** 2).sum()))


def fjp_nf(X, eps1, eps2):
    """NoiseFilter followed by (MST-based) FJP; filtered points get label -1."""
    keep = noise_filter(X, eps1, eps2)
    lab = -np.ones(X.shape[0], dtype=np.int64)
    lab[keep] = dpfjp(X[keep])[0]
    return lab, keep


def warmup():
    rng = np.random.default_rng(0)
    X = rng.random((12, 2))
    fjp_original(X)
    mfjp(X)
    ofjp(X)
    alpha_scan(X, 0.05)
    rsfjp(X)
    dpfjp(X)
    _dmax_linear(X)
