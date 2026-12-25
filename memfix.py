"""Re-measures peak memory (VmHWM-based) for every configuration whose run
took <= 120 s. Times are kept from the original runs."""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
from run_scaling import run

jobs = {}
for fn in ["scaling_n.jsonl", "scaling_d.jsonl", "sets.jsonl"]:
    for line in open(f"results/{fn}"):
        d = json.loads(line)
        if d.get("status") != "ok" or d["time"] > 120:
            continue
        key = (fn, d["algo"], json.dumps(d["data"], sort_keys=True))
        if key in jobs:
            continue
        jobs[key] = {"algo": d["algo"], "data": d["data"], "params": d.get("params", {}), "rep": 0}

out = "results/memfix.jsonl"
done = set()
if os.path.exists(out):
    for line in open(out):
        d = json.loads(line)
        done.add((d["file"], d["algo"], json.dumps(d["data"], sort_keys=True)))
todo = [(k, v) for k, v in jobs.items() if k not in done]
print(len(jobs), "configs,", len(todo), "to do", flush=True)


def work(item):
    k, spec = item
    r = run(spec, 600)
    rec = {"file": k[0], "algo": spec["algo"], "data": spec["data"], "status": r.get("status"),
           "mem_mb": r.get("mem_mb"), "time": r.get("time")}
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


with ThreadPoolExecutor(3) as ex:
    for i, rec in enumerate(ex.map(work, todo)):
        if i % 20 == 0:
            print(i, rec["algo"], rec["mem_mb"], flush=True)
print("done")
