"""Matched parent / variant comparison with the SAME relaxation + scoring protocol (constrained FastRelax of each sequence's own AF2 complex, independent seeds, r3b_metric, PROPKA on every pose).
For every candidate that is a variant of another registry member: median and spread of the predicted apparent interface energy at pH 7.4 and 6.5 (REU), the predicted selectivity S and the PROPKA ratio over ALL poses of both,
the median difference and a bootstrap 95 % interval (resampling poses within each group).  A difference whose interval contains 0 is not an effect.
Eapp values are model proxies in REU, not free energies, and the comparison is NOT an affinity prediction.
usage: python r6_pairs.py   (reads round2/v3/registry.csv and the per-pose tables)  -> round2/v3/pair_comparison.csv"""
import sys, csv, random, statistics as st, collections
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r6_lib as L
random.seed(7)
reg = {r["key"]: r for r in L.rcsv(f"{L.V3}/registry.csv")}
poses, geom, prop = L.load_pose_tables()
FRESH = False
def vals(key, col):
    out = []
    for p in poses[key]:
        if FRESH and not p["tag"].startswith("s3"): continue
        if col == "pk":
            pr = prop.get(key, {}).get(p["tag"]); v = L.fl(pr["pH65_over_pH74_affinity_ratio"]) if pr else None
        else: v = L.fl(p.get(col))
        if v is not None: out.append(v)
    return out
def boot(a, b, f=st.median, n=5000):
    if len(a) < 3 or len(b) < 3: return None, None, None
    d = [f(random.choices(b, k=len(b))) - f(random.choices(a, k=len(a))) for _ in range(n)]; d.sort()
    return f(b) - f(a), d[int(0.025 * n)], d[int(0.975 * n)]
import math
import math
def compare(fresh):
    global FRESH; FRESH = fresh; rows = []
    for k, r in reg.items():
        pk = r["parent_key"]
        if not pk or pk not in reg: continue
        row = dict(variant=k, parent=pk, src=r["src"], poses="fresh (seeds 31-38)" if fresh else "all", n_var=len(vals(k, "S_k05")), n_par=len(vals(pk, "S_k05")))
        for col, lab, tf in (("Eapp74_k1", "Eapp74", None), ("Eapp65_k1", "Eapp65", None), ("S_k05", "log2S", math.log2), ("pk", "log2PK", math.log2)):
            a, b = vals(pk, col), vals(k, col)
            if tf: a, b = [tf(max(x, 0.05)) for x in a], [tf(max(x, 0.05)) for x in b]
            d, lo, hi = boot(a, b)
            row.update({f"{lab}_par_med": L.rnd(st.median(a) if a else None, 2), f"{lab}_var_med": L.rnd(st.median(b) if b else None, 2), f"{lab}_diff": L.rnd(d, 2), f"{lab}_ci_lo": L.rnd(lo, 2), f"{lab}_ci_hi": L.rnd(hi, 2), f"{lab}_n": f"{len(a)}/{len(b)}"})
        rows.append(row)
    return rows
rows = compare(False); rowsF = compare(True)
cols = list(dict.fromkeys(c for r in rows for c in r))
with open(f"{L.V3}/pair_comparison.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=cols, restval=""); w.writeheader(); w.writerows(rows)
with open(f"{L.V3}/pair_comparison_fresh.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=cols, restval=""); w.writeheader(); w.writerows(rowsF)
print(len(rows), "variant/parent pairs ->", f"{L.V3}/pair_comparison.csv")
for r in rows + rowsF:
    if r["n_var"] >= 8 and r["n_par"] >= 8:
        print(f"[{r['poses'][:5]}] {r['variant'][-40:]:40s} vs parent {r['parent'][-28:]:28s} | Eapp74 par {r['Eapp74_par_med']} -> var {r['Eapp74_var_med']} (diff {r['Eapp74_diff']} [{r['Eapp74_ci_lo']}, {r['Eapp74_ci_hi']}]) | "
              f"log2S par {r['log2S_par_med']} -> {r['log2S_var_med']} (diff {r['log2S_diff']} [{r['log2S_ci_lo']}, {r['log2S_ci_hi']}]) | log2PROPKA diff {r['log2PK_diff']} [{r['log2PK_ci_lo']}, {r['log2PK_ci_hi']}] n={r['Eapp74_n']}")
