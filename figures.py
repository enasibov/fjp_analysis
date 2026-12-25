"""Builds the figures and summary tables of the paper from results/."""
import json, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results"
FIG = "figs"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 200, "savefig.bbox": "tight"})

ORDER = ["FJP", "MFJP", "OFJP", "aScan", "RSFJP", "DP-FJP", "DT-FJP",
         "SingleLink", "DBSCAN", "FN-DBSCAN", "HDBSCAN"]
LABEL = {"aScan": "αScan (Δα=0.05)", "SingleLink": "Single linkage"}
STY = {"FJP": ("#1b4f72", "o", "-"), "MFJP": ("#2874a6", "s", "-"), "OFJP": ("#5dade2", "^", "-"),
       "aScan": ("#48c9b0", "v", "-"), "RSFJP": ("#b03a2e", "D", "-"), "DP-FJP": ("#e74c3c", "P", "-"),
       "DT-FJP": ("#f39c12", "X", "-"), "SingleLink": ("#7f8c8d", "h", "--"),
       "DBSCAN": ("#34495e", "<", "--"), "FN-DBSCAN": ("#8e44ad", ">", "--"), "HDBSCAN": ("#27ae60", "*", "--")}


def load(path):
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    agg = collections.defaultdict(list)
    for r in rows:
        if r.get("status") != "ok":
            continue
        agg[(r["algo"], r["data"]["n"], r["data"]["d"])].append(r)
    fix = {}
    if os.path.exists(f"{R}/memfix.jsonl"):
        for line in open(f"{R}/memfix.jsonl"):
            d = json.loads(line)
            if d.get("status") == "ok" and d["file"] == os.path.basename(path):
                fix[(d["algo"], d["data"]["n"], d["data"]["d"])] = d["mem_mb"]
    out = {}
    for k, v in agg.items():
        out[k] = dict(time=float(np.median([x["time"] for x in v])),
                      mem=float(fix.get(k, np.median([x["mem_mb"] for x in v]))), reps=len(v))
    return out


def slope(ns, ys, tail=4):
    ns = np.array(ns[-tail:], float)
    ys = np.array(ys[-tail:], float)
    m = (ys > 0) & (ns > 0)
    if m.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(ns[m]), np.log(ys[m]), 1)[0])


def scaling_n():
    S = load(f"{R}/scaling_n.jsonl")
    table = []
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for a in ORDER:
        pts = sorted((k[1], v) for k, v in S.items() if k[0] == a and k[2] == 2)
        if not pts:
            continue
        ns = [p[0] for p in pts]
        ts = [p[1]["time"] for p in pts]
        ms = [max(p[1]["mem"], 0.05) for p in pts]
        c, mk, ls = STY[a]
        ax[0].loglog(ns, ts, ls, color=c, marker=mk, ms=3.5, lw=1.1, label=LABEL.get(a, a))
        ax[1].loglog(ns, ms, ls, color=c, marker=mk, ms=3.5, lw=1.1, label=LABEL.get(a, a))
        big = [i for i, n in enumerate(ns) if ts[i] > 0.05]
        nt = [ns[i] for i in big]
        tt = [ts[i] for i in big]
        bm = [i for i, n in enumerate(ns) if ms[i] > 1]
        table.append(dict(algo=a, n_max=max(ns), t_at_max=ts[-1], mem_at_max=ms[-1],
                          time_exp=slope(nt, tt), mem_exp=slope([ns[i] for i in bm], [ms[i] for i in bm]),
                          pts=[(n, round(t, 4), round(m, 2)) for n, t, m in zip(ns, ts, ms)]))
    ax[0].set_xlabel("number of points n")
    ax[0].set_ylabel("CPU time (s)")
    ax[0].set_title("(a) running time")
    ax[1].set_xlabel("number of points n")
    ax[1].set_ylabel("peak additional memory (MB)")
    ax[1].set_title("(b) peak memory")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=7, bbox_to_anchor=(0.5, -0.13), frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_scaling_n.png")
    plt.close(fig)
    json.dump(table, open(f"{R}/summary_scaling_n.json", "w"), indent=1)
    return table


def scaling_d():
    S = load(f"{R}/scaling_d.jsonl")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    tab = []
    for a in ORDER:
        pts = sorted((k[2], k[1], v) for k, v in S.items() if k[0] == a)
        if not pts:
            continue
        ds = [p[0] for p in pts]
        n = pts[0][1]
        ts = [p[2]["time"] for p in pts]
        ms = [max(p[2]["mem"], 0.05) for p in pts]
        c, mk, ls = STY[a]
        lab = f"{LABEL.get(a, a)} (n={n:,})"
        ax[0].loglog(ds, ts, ls, color=c, marker=mk, ms=3.5, lw=1.1, label=lab, base=2)
        ax[1].loglog(ds, ms, ls, color=c, marker=mk, ms=3.5, lw=1.1, label=lab, base=2)
        tab.append(dict(algo=a, n=n, pts=[(d, round(t, 4), round(m, 2)) for d, t, m in zip(ds, ts, ms)]))
    ax[0].set_xlabel("dimension d")
    ax[0].set_ylabel("CPU time (s)")
    ax[0].set_title("(a) running time")
    ax[1].set_xlabel("dimension d")
    ax[1].set_ylabel("peak additional memory (MB)")
    ax[1].set_title("(b) peak memory")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.16), frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_scaling_d.png")
    plt.close(fig)
    json.dump(tab, open(f"{R}/summary_scaling_d.json", "w"), indent=1)
    return tab


def extra():
    E = json.load(open(f"{R}/extra.json"))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for kind, c in [("synthetic-6", "#2874a6"), ("two-blobs", "#b03a2e")]:
        p = [r for r in E["pops"] if r["kind"] == kind]
        ax[0].plot([r["n"] for r in p], [r["frac"] for r in p], "-o", color=c, ms=3.5,
                   label=kind.replace("-6", " (6 clusters)").replace("two-blobs", "two separated blobs"))
    ax[0].set_ylim(0, 0.6)
    ax[0].set_xscale("log")
    ax[0].set_xticks([500, 1000, 2000, 4000, 8000])
    ax[0].set_xticklabels(["500", "1000", "2000", "4000", "8000"])
    ax[0].minorticks_off()
    ax[0].set_xlabel("n")
    ax[0].set_ylabel("heap deletions / (n(n−1)/2)")
    ax[0].set_title("(a) TC-heap: fraction of pairs popped")
    ax[0].legend(fontsize=7)
    names = []
    for r in E["dalpha"]:
        if r["dataset"] not in names:
            names.append(r["dataset"])
    cols = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, nm in enumerate(names):
        p = [r for r in E["dalpha"] if r["dataset"] == nm]
        ax[1].semilogx([r["dalpha"] for r in p], [r["ari_vs_fjp"] for r in p], "-o", ms=3, color=cols[i], label=nm)
    ax[1].set_xlabel("scanning unit Δα")
    ax[1].set_ylabel("ARI(αScan, FJP)")
    ax[1].set_title("(b) αScan agreement with FJP")
    ax[1].invert_xaxis()
    ax[1].legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_extra.png")
    plt.close(fig)


def quality_examples():
    """FJP partitions on four 2-D benchmark sets."""
    import fjp_algos as F
    from bench import load_arff, minmax, DATA
    sets = ["spiral", "smile1", "aggregation", "cluto-t7-10k"]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 1.9))
    for ax, s in zip(axs, sets):
        X, y = load_arff(os.path.join(DATA, s + ".arff"))
        Xn = minmax(X)
        lab = F.dpfjp(Xn)[0]
        ax.scatter(X[:, 0], X[:, 1], c=lab % 10, cmap="tab10", s=1.2, linewidths=0)
        ax.set_title(f"{s} (k̂={len(set(lab.tolist()))})", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_examples.png")
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(scaling_n(), indent=0)[:3000])
    if os.path.exists(f"{R}/scaling_d.jsonl"):
        scaling_d()
    if os.path.exists(f"{R}/extra.json"):
        extra()
    quality_examples()
