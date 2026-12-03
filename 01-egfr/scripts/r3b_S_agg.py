"""Aggregate the predicted pH selectivity S (scripts/r3b_metric.py) over each design's independent relaxations -> round2/audit/selectivity.csv
usage: python r3b_S_agg.py [glob of metric csvs, default round2/tierB/S5_*.csv]"""
import csv, glob, re, sys, statistics as st, collections
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; pat = sys.argv[1] if len(sys.argv) > 1 else f"{E}/round2/tierB/S5_*.csv"
vals = collections.defaultdict(list)
for f in glob.glob(pat):
    for r in csv.DictReader(open(f)):
        m = re.search(r"/([^/]+?)__(v\d+)_m1_relaxed\.pdb", r["pdb"])
        if m: vals[(m.group(1), m.group(2))].append(r)
rows = []
for (b, v), rs in sorted(vals.items()):
    s05 = [float(r["S_k05"]) for r in rs]; s1 = [float(r["S_k1"]) for r in rs]
    rows.append(dict(backbone=b, variant=v, n_poses=len(rs), n_gate_his=st.median(int(r["n_gate_his"]) for r in rs), S_k05_median=round(st.median(s05), 2), S_k1_median=round(st.median(s1), 2),
                     frac_S_k05_ge5=round(sum(x >= 5 for x in s05) / len(s05), 2), E0_median=round(st.median(float(r["E0"]) for r in rs), 2),
                     Eapp65_k1_median=round(st.median(float(r["Eapp65_k1"]) for r in rs), 2), Eapp74_k1_median=round(st.median(float(r["Eapp74_k1"]) for r in rs), 2)))
with open(f"{E}/round2/audit/selectivity.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "designs; median S_k05 over designs %.1f; S_k05>=5: %d, >=10: %d" % (st.median(r["S_k05_median"] for r in rows), sum(r["S_k05_median"] >= 5 for r in rows), sum(r["S_k05_median"] >= 10 for r in rows)))
