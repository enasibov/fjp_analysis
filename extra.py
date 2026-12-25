"""Auxiliary experiments: (i) number of heap deletions in TC-heap (OFJP);
(ii) sensitivity of alpha-Scan to its scanning unit."""
import os
for v in ["NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import json, time
import numpy as np
from sklearn.metrics import adjusted_rand_score as ARI
import fjp_algos as F
from bench import load_arff, minmax, synthetic, DATA

F.warmup()
res = {"pops": [], "dalpha": []}
for n in [500, 1000, 2000, 4000, 8000]:
    for kind in ["synthetic-6", "two-blobs"]:
        if kind == "synthetic-6":
            X, _ = synthetic(n, 2, 0)
        else:
            rng = np.random.default_rng(0)
            X = np.vstack([rng.normal(0, 1, (n // 2, 2)), rng.normal(20, 1, (n - n // 2, 2))])
        X = minmax(X)
        lab, a, pops = F.ofjp(X, return_pops=True)
        m = n * (n - 1) // 2
        res["pops"].append(dict(n=n, kind=kind, pops=int(pops), m=m, frac=pops / m))
        print(res["pops"][-1], flush=True)

sets = [("aggregation", "aggregation.arff"), ("R15", "R15.arff"), ("D31", "D31.arff"),
        ("2d-10c", "2d-10c.arff"), ("spiral", "spiral.arff"), ("smile1", "smile1.arff"),
        ("synthetic-5000", None)]
for name, f in sets:
    if f:
        X, y = load_arff(os.path.join(DATA, f))
    else:
        X, y = synthetic(5000, 2, 0)
    X = minmax(X)
    ref = F.dpfjp(X)[0]
    t0 = time.perf_counter(); F.ofjp(X); t_ofjp = time.perf_counter() - t0
    for da in [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]:
        t0 = time.perf_counter()
        lab, az, it = F.alpha_scan(X, da, return_iters=True)
        t = time.perf_counter() - t0
        r = dict(dataset=name, n=len(X), dalpha=da, iters=int(it), time=t, t_ofjp=t_ofjp,
                 ari_vs_fjp=ARI(ref, lab), ari_truth=ARI(y, lab), k=len(set(lab.tolist())))
        res["dalpha"].append(r)
        print(r, flush=True)
json.dump(res, open("results/extra.json", "w"), indent=1)
