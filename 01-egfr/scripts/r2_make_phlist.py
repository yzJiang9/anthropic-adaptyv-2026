"""List stage-1 variants (human AF2 passed, mouse AF2 i_pTM >= 0.55) that still need relaxed pH scoring."""
import csv, glob, os, re
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
mouse = {}
for f in glob.glob(f"{E}/round2/designs/stage1_[FB]*_mouse.csv"):
    for p in csv.reader(open(f)):
        if len(p) >= 6: mouse[(p[0], p[1])] = float(p[3])
done = set()
for f in glob.glob(f"{E}/round2/designs/phG_*.csv") + glob.glob(f"{E}/round2/designs/phO_*.csv"):
    for r in csv.DictReader(open(f)): done.add(r["pdb"])
todo = []
for f in sorted(glob.glob(f"{E}/round2/designs/stage1_[FB]*.csv")):
    if f.endswith("_mouse.csv"): continue
    for r in csv.DictReader(open(f)):
        if r["passed"] != "1": continue
        if mouse.get((r["backbone"], r["variant"]), 0) < 0.55: continue
        rel = f"{E}/round2/relaxed_v2/{r['backbone']}__{r['variant']}_m1_relaxed.pdb"
        if rel in done: continue
        todo.append(r["pdb"])
open(f"{E}/round2/sel/ph_list_full.txt", "w").write("\n".join(todo) + "\n"); print(len(todo), "variants to score")
