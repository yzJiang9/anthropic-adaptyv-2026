"""Aggregate pH-proxy ddG over independent relaxations: phG (pipeline relaxation) + phS_<seed>_* (extra Rosetta seeds, round2/relaxed_seed/s<seed>).
Writes round2/audit/ph_robust.csv: backbone, variant, n_relax, ddG_median, ddG_mean, ddG_sd, ddG_min, ddG_max, frac_le_m2 (fraction of relaxations with ddG min-of-packs <= -2), values"""
import csv, glob, re, statistics as st, collections
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; vals = collections.defaultdict(list)
for f in glob.glob(f"{E}/round2/designs/phG_*.csv") + glob.glob(f"{E}/round2/designs/phS_*.csv"):
    for r in csv.DictReader(open(f)):
        m = re.search(r"/([^/]+?)__(v\d+)_m1_relaxed\.pdb", r["pdb"])
        if m and r["ddG_pH"] != "": vals[(m.group(1), m.group(2))].append(float(r["ddG_pH"]))
rows = []
for (b, v), x in sorted(vals.items()):
    if len(x) < 2: continue
    rows.append(dict(backbone=b, variant=v, n_relax=len(x), ddG_median=round(st.median(x), 2), ddG_mean=round(st.mean(x), 2), ddG_sd=round(st.pstdev(x), 2), ddG_min=round(min(x), 2),
                     ddG_max=round(max(x), 2), frac_le_m2=round(sum(y <= -2 for y in x) / len(x), 2), values=";".join(f"{y:.1f}" for y in x)))
with open(f"{E}/round2/audit/ph_robust.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "designs with >= 2 independent relaxations")
