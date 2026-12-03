"""FASTA of all variants that go to scoring (names 'backbone|variant') for the novelty search."""
import csv, glob
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
mouse = {}
for f in glob.glob(f"{E}/round2/designs/stage1_[FB]*_mouse.csv"):
    for q in csv.reader(open(f)):
        if len(q) >= 6: mouse[(q[0], q[1])] = float(q[3])
n = 0
with open(f"{E}/round2/sel/final_seqs.fasta", "w") as fh:
    for f in glob.glob(f"{E}/round2/designs/stage1_[FB]*.csv"):
        if f.endswith("_mouse.csv"): continue
        for r in csv.DictReader(open(f)):
            if r["passed"] == "1" and mouse.get((r["backbone"], r["variant"]), 0) >= 0.55: fh.write(f">{r['backbone']}|{r['variant']}\n{r['seq']}\n"); n += 1
print(n, "sequences for novelty search")
