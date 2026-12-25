"""Clustering-quality experiment on the benchmark datasets (in-process)."""
import os
for v in ["NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import json, time, itertools, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors
import fjp_algos as F
from bench import load_arff, minmax, DATA

ART = ["aggregation", "compound", "jain", "flame", "spiral", "R15", "D31", "pathbased",
       "2d-4c-no9", "2d-10c", "smile1", "3-spiral", "cluto-t4-8k", "cluto-t5-8k", "cluto-t7-10k", "cluto-t8-8k"]
UCI = ["iris", "wine", "glass", "ecoli", "zoo", "wdbc", "yeast", "vowel", "segment", "letter"]


def datasets():
    for a in ART:
        yield a, "artificial", a + ".arff"
    for u in UCI:
        yield u, "UCI", "uci_" + u + ".arff"


def score(y, lab):
    return ARI(y, lab), NMI(y, lab), len(set(np.asarray(lab).tolist()) - {-1})


def main():
    import sys
    F.warmup()
    out = []
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    for name, src, f in datasets():
        if only and name not in only:
            continue
        X, y = load_arff(os.path.join(DATA, f))
        X = minmax(X)
        n, d = X.shape
        k = len(np.unique(y))
        row = dict(dataset=name, source=src, n=n, d=d, k=k)
        # FJP family (parameter free) -- identical partitions
        lab = F.dpfjp(X)[0]
        row["FJP"] = score(y, lab)
        if n <= 6000:
            lab_o = F.ofjp(X)[0]
            row["eq_OFJP"] = ARI(lab, lab_o)
        if n <= 1000:
            row["eq_MFJP"] = ARI(lab, F.mfjp(X)[0])
        row["eq_RSFJP"] = ARI(lab, F.rsfjp(X)[0]) if n <= 25000 else None
        if d <= 3:
            row["eq_DTFJP"] = ARI(lab, F.dtfjp(X)[0])
        if n <= 12000:
            la, _, it = F.alpha_scan(X, 0.05, return_iters=True)
            row["aScan005_iters"] = it
            row["aScan005_vs_FJP"] = ARI(lab, la)
            row["aScan005"] = score(y, la)
        # FJP + NoiseFilter (tuned)
        bestn = (-2, None)
        for e1 in [0.9, 0.95, 0.97, 0.98]:
            for e2 in [0.05, 0.1, 0.2, 0.3]:
                lab = F.fjp_nf(X, e1, e2)[0]
                s = ARI(y, lab)
                if s > bestn[0]:
                    bestn = (s, (e1, e2), lab)
        row["FJP_NF_tuned"] = score(y, bestn[2])
        row["FJP_NF_params"] = bestn[1]
        row["FJP_NF_noise"] = int((bestn[2] == -1).sum())
        # DBSCAN: oracle-tuned grid + a default setting
        nn = NearestNeighbors(n_neighbors=11).fit(X)
        dist, _ = nn.kneighbors(X)
        best = (-2, None)
        for mp in [3, 5, 10]:
            kd = np.sort(dist[:, min(mp, 10) - 1])
            for q in np.linspace(0.5, 0.99, 25):
                eps = float(kd[int(q * (n - 1))])
                if eps <= 0:
                    continue
                lab = DBSCAN(eps=eps, min_samples=mp).fit_predict(X)
                s = ARI(y, lab)
                if s > best[0]:
                    best = (s, (eps, mp), lab)
        row["DBSCAN_tuned"] = score(y, best[2])
        row["DBSCAN_params"] = best[1]
        # FN-DBSCAN oracle-tuned
        bestf = (-2, None)
        for mp in [5, 10]:
            kd = np.sort(dist[:, mp])
            for q in np.linspace(0.5, 0.99, 15):
                eps = float(kd[int(q * (n - 1))]) * 1.5
                if eps <= 0:
                    continue
                for e1 in [0.0, 0.3]:
                    for e2 in [0.02, 0.05, 0.1, 0.2, 0.3]:
                        lab = F.fn_dbscan(X, eps, e1, e2)[0]
                        s = ARI(y, lab)
                        if s > bestf[0]:
                            bestf = (s, (eps, e1, e2), lab)
        row["FNDBSCAN_tuned"] = score(y, bestf[2])
        row["FNDBSCAN_params"] = bestf[1]
        # HDBSCAN
        besth = (-2, None)
        for m in [5, 10, 20, 40]:
            lab = HDBSCAN(min_cluster_size=m).fit_predict(X)
            s = ARI(y, lab)
            if s > besth[0]:
                besth = (s, m, lab)
        row["HDBSCAN_tuned"] = score(y, besth[2])
        row["HDBSCAN_params"] = besth[1]
        row["HDBSCAN_default"] = score(y, HDBSCAN(min_cluster_size=5).fit_predict(X))
        # single linkage with the true k
        if n <= 25000:
            lab = AgglomerativeClustering(n_clusters=k, linkage="single").fit_predict(X)
            row["SingleLink_k"] = score(y, lab)
        print(json.dumps(row), flush=True)
        out.append(row)
    pass


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    main()
