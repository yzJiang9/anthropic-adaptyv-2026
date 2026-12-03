"""Run the organiser-style novelty screen (round2/novelty/run.sh) on audit PASS designs that are not yet in round2/audit/novelty_table.csv and append the result.
usage: python r3_novelty_append.py <tag>"""
import csv, fcntl, os, subprocess, sys
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; tag = sys.argv[1]
lock = open(f"{E}/round2/novelty/.append.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)   # one screen at a time (overnight driver + manual runs)
tab = f"{E}/round2/audit/novelty_table.csv"
have = {(r["backbone"], r["variant"]) for r in csv.DictReader(open(tab))} if os.path.exists(tab) else set()
new = [r for r in csv.DictReader(open(f"{E}/round2/audit/audit_table.csv")) if r["status"] == "PASS" and (r["backbone"], r["variant"]) not in have]
print(len(new), "designs need the novelty screen")
if not new: sys.exit(0)
inp, out = f"{E}/round2/novelty/in_{tag}.csv", f"{E}/round2/novelty/out_{tag}.csv"
with open(inp, "w", newline="") as fh:   # closed (flushed) before the screen reads it
    w = csv.DictWriter(fh, fieldnames=["backbone", "variant", "seq"]); w.writeheader(); [w.writerow({k: r[k] for k in ("backbone", "variant", "seq")}) for r in new]
subprocess.run([f"{E}/round2/novelty/run.sh", inp, out, "--no-esm"], check=False)
if os.path.exists(out):
    old = list(csv.DictReader(open(tab))) if os.path.exists(tab) else []; add = list(csv.DictReader(open(out)))
    cols = list(old[0].keys()) if old else list(add[0].keys())
    for c in add[0].keys():
        if c not in cols: cols.append(c)
    with open(tab, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, restval=""); wr.writeheader(); wr.writerows(old + add)
    print("appended", len(add), "rows")
