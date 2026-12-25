"""Time and peak memory of every algorithm on the benchmark datasets,
using the tuned parameters found in the quality experiment."""
import os, json, sys
from run_scaling import run, OUT
from quality import datasets

Q = {}
for f in ["quality_part1.jsonl", "quality_part2.log"]:
    for line in open(os.path.join(OUT, f)):
        if line.startswith("{"):
            d = json.loads(line)
            Q[d["dataset"]] = d

path = os.path.join(OUT, "sets.jsonl")
done = set()
if os.path.exists(path):
    for line in open(path):
        d = json.loads(line)
        done.add((d["algo"], d["dataset"]))

for name, src, f in datasets():
    if name not in Q:
        continue
    q = Q[name]
    n, d = q["n"], q["d"]
    algos = []
    if n <= 600:
        algos.append(("FJP", {}))
    if n <= 3000:
        algos.append(("MFJP", {}))
    if n <= 15000:
        algos += [("OFJP", {}), ("aScan", {"dalpha": 0.05})]
    algos += [("RSFJP", {}), ("DP-FJP", {})]
    if d <= 3:
        algos.append(("DT-FJP", {}))
    e, mp = q["DBSCAN_params"]
    algos.append(("DBSCAN", {"eps": e, "minpts": mp}))
    e, e1, e2 = q["FNDBSCAN_params"]
    algos.append(("FN-DBSCAN", {"eps": e, "eps1": e1, "eps2": e2}))
    algos.append(("HDBSCAN", {"mcs": q["HDBSCAN_params"]}))
    algos.append(("SingleLink", {"k": q["k"]}))
    for a, p in algos:
        if (a, name) in done:
            continue
        res = []
        for rep in range(3):
            spec = {"algo": a, "data": {"kind": "file", "file": f}, "params": p, "rep": rep}
            r = run(spec, 900)
            r.update({"algo": a, "dataset": name, "rep": rep})
            res.append(r)
            if r.get("status") != "ok" or r.get("time", 0) > 30:
                break
        with open(path, "a") as fh:
            for r in res:
                fh.write(json.dumps(r) + "\n")
        print(name, a, [round(r.get("time", -1), 3) for r in res], flush=True)
