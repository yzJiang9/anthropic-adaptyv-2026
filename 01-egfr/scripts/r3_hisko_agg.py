"""Aggregate His knock-out results (round2/designs/hisko_*.csv) per design over its independent relaxations -> round2/audit/hisko.csv.
pattern 'gated'   : median prot_contrib <= -2  and median neutral_contrib >= -2   (protonated His helps, neutral His does not)
pattern 'always'  : median neutral_contrib < -2                                    (His helps binding even when neutral -> binding at pH 7.4 expected, not a switch)
pattern 'none'    : median prot_contrib > -2                                       (no protonation benefit over Ala)
usage: python r3_hisko_agg.py"""
import csv, glob, re, statistics as st, collections
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; vals = collections.defaultdict(list)
for f in glob.glob(f"{E}/round2/designs/hisko_all_*.csv") + glob.glob(f"{E}/round2/designs/hisko_new_*.csv"):
    for r in csv.DictReader(open(f)):
        m = re.search(r"/([^/]+?)__(v\d+)_m1_relaxed\.pdb", r["pdb"])
        if m: vals[(m.group(1), m.group(2))].append(r)
rows = []
for (b, v), rs in sorted(vals.items()):
    nc = [float(r["neutral_contrib"]) for r in rs]; pc = [float(r["prot_contrib"]) for r in rs]; dd = [float(r["ddG_pH"]) for r in rs]
    mnc, mpc = st.median(nc), st.median(pc)
    pat = "always" if mnc < -2 else "gated" if mpc <= -2 else "none"
    per = collections.defaultdict(list)
    for r in rs:
        for t in r["per_his_ko_minus_neutral"].split(";"):
            h, x = t.split(":"); per[h].append(float(x))
    rows.append(dict(backbone=b, variant=v, n_poses=len(rs), n_gate_his=rs[0]["n_gate_his"], neutral_contrib_median=round(mnc, 2), prot_contrib_median=round(mpc, 2), ddG_pH_median=round(st.median(dd), 2),
                     frac_gated_poses=round(sum(1 for a, c in zip(nc, pc) if c <= -2 and a >= -2) / len(rs), 2), pattern=pat,
                     per_his_ko=";".join(f"{h}:{st.median(x):+.1f}" for h, x in per.items())))
with open(f"{E}/round2/audit/hisko.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "designs;", dict(collections.Counter(r["pattern"] for r in rows)))
