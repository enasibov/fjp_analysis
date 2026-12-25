"""Scalability (time and peak memory vs n, and vs d) experiments."""
import os, sys, json, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "venv/bin/python")
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

GRID_N = {
    "FJP": [50, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000],
    "MFJP": [100, 200, 400, 600, 800, 1000, 1500, 2000, 3000, 4000],
    "OFJP": [500, 1000, 2000, 4000, 6000, 8000, 10000, 12000, 15000],
    "aScan": [500, 1000, 2000, 4000, 6000, 8000, 10000, 12000, 15000],
    "RSFJP": [1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000],
    "DP-FJP": [1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000],
    "DT-FJP": [1000, 10000, 100000, 200000, 500000, 1000000, 2000000],
    "SingleLink": [1000, 2000, 5000, 10000, 20000, 50000],
    "DBSCAN": [1000, 10000, 100000, 200000, 500000, 1000000],
    "FN-DBSCAN": [1000, 10000, 50000, 100000, 200000],
    "HDBSCAN": [1000, 10000, 100000, 200000, 500000],
}
PARAMS = {
    "aScan": {"dalpha": 0.05},
    "DBSCAN": {"eps": 0.01, "minpts": 10},
    "FN-DBSCAN": {"eps": 0.015, "eps1": 0.0, "eps2": 0.05},
    "HDBSCAN": {"mcs": 10},
    "SingleLink": {"k": 6},
}
GRID_D = [2, 4, 8, 16, 32, 64, 128]
D_ALGOS = {"OFJP": 5000, "aScan": 5000, "RSFJP": 20000, "DP-FJP": 20000, "DBSCAN": 20000, "HDBSCAN": 20000}
LIMIT = 900  # seconds per single run


def run(spec, timeout):
    t0 = time.time()
    try:
        r = subprocess.run([PY, os.path.join(HERE, "bench.py"), "run", json.dumps(spec)], cwd=HERE,
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "wall": time.time() - t0}
    for line in r.stdout.splitlines():
        if line.startswith("RESULT "):
            d = json.loads(line[7:])
            d["status"] = "ok"
            return d
    return {"status": "fail", "rc": r.returncode, "err": r.stderr[-800:]}


def done_keys(path):
    s = set()
    if os.path.exists(path):
        for line in open(path):
            d = json.loads(line)
            s.add((d["algo"], d["data"]["n"], d["data"]["d"], d.get("rep", 0)))
    return s


def main(which):
    path = os.path.join(OUT, f"scaling_{which}.jsonl")
    done = done_keys(path)
    jobs = []
    if which == "n":
        for a, ns in GRID_N.items():
            jobs.append((a, [(n, 2) for n in ns]))
    else:
        for a, n in D_ALGOS.items():
            jobs.append((a, [(n, d) for d in GRID_D]))
    only = os.environ.get("ONLY")
    for a, pts in jobs:
        if only and a not in only.split(","):
            continue
        for (n, d) in pts:
            reps = 1
            stop = False
            rep = 0
            while rep < reps:
                key = (a, n, d, rep)
                if key in done:
                    rep += 1
                    continue
                spec = {"algo": a, "data": {"kind": "synthetic", "n": n, "d": d, "seed": 0},
                        "params": PARAMS.get(a, {}), "rep": rep}
                res = run(spec, LIMIT)
                res.update({"algo": a, "data": spec["data"], "rep": rep, "params": spec["params"]})
                with open(path, "a") as f:
                    f.write(json.dumps(res) + "\n")
                print(a, n, d, rep, res.get("status"), round(res.get("time", -1), 3),
                      round(res.get("mem_mb", -1), 1), flush=True)
                if res["status"] != "ok":
                    stop = True
                    break
                if rep == 0 and res["time"] < 20:
                    reps = 3
                if res["time"] > LIMIT / 2:
                    stop = True
                rep += 1
            if stop:
                break


if __name__ == "__main__":
    main(sys.argv[1])
