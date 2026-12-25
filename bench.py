"""Benchmark harness: each (algorithm, dataset) run happens in a fresh
subprocess so that peak memory can be measured in isolation.

usage (internal): python bench.py run '<json spec>'
"""
import os
for v in ["NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import sys, json, time, threading, resource, gc
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load_arff(path):
    attrs = []
    rows = []
    started = False
    for line in open(path, errors="ignore"):
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if not started:
            if s.lower().startswith("@attribute"):
                import re
                m = re.match(r"@attribute\s+('[^']*'|\"[^\"]*\"|\S+)\s+(.*)", s, re.I)
                attrs.append((m.group(1).strip("'\""), m.group(2).strip()))
            if s.lower().startswith("@data"):
                started = True
            continue
        parts = [p.strip() for p in (s.split(",") if "," in s else s.split())]
        if len(parts) == len(attrs):
            rows.append(parts)
    names = [a[0].lower() for a in attrs]
    ci = names.index("class") if "class" in names else len(attrs) - 1
    num = []
    for j, (nm, tp) in enumerate(attrs):
        if j == ci or "id" == nm.lower()[:2] and "number" in nm.lower():
            continue
        if tp.lower().split()[0] in ("real", "numeric", "integer"):
            num.append(j)
    X = np.array([[float(r[j]) for j in num] for r in rows], dtype=np.float64)
    _, y = np.unique(np.array([r[ci] for r in rows]), return_inverse=True)
    return X, y


def minmax(X):
    lo = X.min(0)
    rng = X.max(0) - lo
    rng[rng == 0] = 1.0
    return (X - lo) / rng / np.sqrt(X.shape[1])  # dmax <= 1 (Nasibov & Ulutagay 2009)


def synthetic(n, d, seed=0):
    """Mixture of 6 Gaussian clusters with different spreads and 2 % uniform
    background points, in d dimensions."""
    rng = np.random.default_rng(seed)
    k = 6
    centers = rng.uniform(0, 10, (k, d))
    sizes = np.full(k, n // k)
    sizes[: n - sizes.sum()] += 1
    sd = rng.uniform(0.2, 0.6, k)
    X = np.vstack([rng.normal(centers[i], sd[i], (sizes[i], d)) for i in range(k)])
    y = np.repeat(np.arange(k), sizes)
    p = rng.permutation(n)
    return X[p], y[p]


def get_data(spec):
    if spec["kind"] == "file":
        X, y = load_arff(os.path.join(DATA, spec["file"]))
        # drop exact duplicates? keep: algorithms must handle them
    else:
        X, y = synthetic(spec["n"], spec["d"], spec.get("seed", 0))
    return minmax(X), y


def run_algo(name, X, p):
    import fjp_algos as F
    if name == "FJP":
        return F.fjp_original(X)[0]
    if name == "MFJP":
        return F.mfjp(X)[0]
    if name == "OFJP":
        return F.ofjp(X)[0]
    if name == "aScan":
        return F.alpha_scan(X, p.get("dalpha", 0.05))[0]
    if name == "RSFJP":
        return F.rsfjp(X)[0]
    if name == "DP-FJP":
        return F.dpfjp(X)[0]
    if name == "DT-FJP":
        return F.dtfjp(X)[0]
    if name == "FN-DBSCAN":
        return F.fn_dbscan(X, p["eps"], p["eps1"], p["eps2"])[0]
    if name == "DBSCAN":
        from sklearn.cluster import DBSCAN
        return DBSCAN(eps=p["eps"], min_samples=p["minpts"], algorithm="kd_tree").fit_predict(X)
    if name == "HDBSCAN":
        from sklearn.cluster import HDBSCAN
        return HDBSCAN(min_cluster_size=p.get("mcs", 5), algorithm="kd_tree").fit_predict(X)
    if name == "SingleLink":
        from sklearn.cluster import AgglomerativeClustering
        return AgglomerativeClustering(n_clusters=p["k"], linkage="single").fit_predict(X)
    raise ValueError(name)


def child(spec):
    import psutil
    proc = psutil.Process()
    X, y = get_data(spec["data"])
    name = spec["algo"]
    p = spec.get("params", {})
    # warm-up (JIT compilation / imports) on a tiny sample
    import fjp_algos as F
    F.warmup()
    Xs = X[: min(len(X), 50)]
    try:
        run_algo(name, Xs, {**p, "k": min(p.get("k", 2), len(Xs) - 1)} if name == "SingleLink" else p)
    except Exception:
        pass
    gc.collect()
    hwm_ok = True
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")  # reset the peak-RSS counter (VmHWM) to the current RSS
    except OSError:
        hwm_ok = False
    rss0 = proc.memory_info().rss
    maxrss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    peak = [rss0]
    stop = [False]

    def sampler():
        while not stop[0]:
            r = proc.memory_info().rss
            if r > peak[0]:
                peak[0] = r
            time.sleep(0.002)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t0 = time.perf_counter()
    lab = run_algo(name, X, p)
    t = time.perf_counter() - t0
    stop[0] = True
    th.join()
    maxrss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    pk = peak[0]
    if maxrss1 > maxrss0:
        pk = max(pk, maxrss1)
    if hwm_ok:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                pk = max(pk, int(line.split()[1]) * 1024)
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    lab = np.asarray(lab)
    out = dict(spec)
    out.update(n=int(X.shape[0]), d=int(X.shape[1]), time=t, mem_mb=max(0.0, (pk - rss0) / 2**20),
               ari=float(adjusted_rand_score(y, lab)), nmi=float(normalized_mutual_info_score(y, lab)),
               k_found=int(len(set(lab.tolist()) - {-1})), noise=int((lab == -1).sum()))
    print("RESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        child(json.loads(sys.argv[2]))
