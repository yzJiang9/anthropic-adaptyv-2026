"""Combine default-relax replicates (3 pack repeats of one relaxed model) with 3 extra independent relaxations (seeds 11-13).
Prints per-complex relax-to-relax statistics and separation metrics. Needs module env (numpy)."""
import csv, glob, json, os, re, numpy as np
D = "/gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/calib"
S = json.load(open(f"{D}/summary.json"))
byid = {s["id"]: s for s in S}
seed = {}
for f in sorted(glob.glob(f"{D}/csv/seed*_*.csv")):
    sd = int(re.search(r"seed(\d+)_", f).group(1))
    for r in csv.DictReader(open(f)):
        i = re.sub(r"^calib__|_AB_relaxed\.pdb$", "", os.path.basename(r["pdb"]))
        seed.setdefault(i, {})[sd] = r
num = lambda x: float(x) if x not in ("", None) else None
out = []
for i, s in byid.items():
    if s["status"] != "ok" or s["n_his"] == 0: continue
    r0 = s["ddg_mean"]                      # default relax: mean of 3 pack repeats of min-of-5
    extra = [num(r["ddG_pH"]) for k, r in sorted(seed.get(i, {}).items()) if num(r["ddG_pH"]) is not None]
    extra_mean = [num(r["ddG_mean"]) for k, r in sorted(seed.get(i, {}).items()) if num(r["ddG_mean"]) is not None]
    allr = [r0] + extra
    out.append(dict(id=i, cls=s["cls"], n_his=s["n_his"], acid=s["acid"], relax0=r0, extra=extra, extra_mean=extra_mean,
                    mean=float(np.mean(allr)), sd=float(np.std(allr, ddof=1)) if len(allr) > 1 else None, mn=min(allr), mx=max(allr),
                    pack_sd_within=s["ddg_sd"]))
json.dump(out, open(f"{D}/analysis.json", "w"), indent=1)
f = lambda x, d=1: "" if x is None else f"{x:.{d}f}"
print("| id | class | n_his | relax0 (mean of 3 pack reps) | seed11 / seed12 / seed13 | mean of 4 relaxes | SD between relaxes | range | mean-of-packs ddG_mean (seeds) |")
print("|---|---|---|---|---|---|---|---|---|")
for o in out:
    print(f"| {o['id']} | {o['cls']} | {o['n_his']} | {f(o['relax0'])} | {' / '.join(f(x) for x in o['extra'])} | {f(o['mean'])} | {f(o['sd'])} | {f(o['mn'])} to {f(o['mx'])} | {' / '.join(f(x) for x in o['extra_mean'])} |")

def grp(c): return [o for o in out if o["cls"] == c]
print()
for c in ("POS_acid", "POS_base", "NEUT_His"):
    v = [o["mean"] for o in grp(c)]
    print(c, "n=", len(v), "ddG_pH mean-of-relaxes: median %.1f  min %.1f  max %.1f" % (np.median(v), min(v), max(v)))
sds = [o["sd"] for o in out if o["sd"] is not None]
print("relax-to-relax SD across all His-containing complexes: median %.2f  mean %.2f  max %.2f (n=%d)" % (np.median(sds), np.mean(sds), max(sds), len(sds)))
pk = [o["pack_sd_within"] for o in out if o["pack_sd_within"] is not None]
print("pack-repeat SD on a fixed relaxed model: median %.2f  max %.2f" % (np.median(pk), max(pk)))
# separation: single-relax values (the number the pipeline would see) of acid-direction positives vs neutral His controls
from itertools import product
def single(o): return [o["relax0"]] + o["extra"]
pos = [(o["id"], x) for o in grp("POS_acid") for x in single(o)]
neg = [(o["id"], x) for o in grp("NEUT_His") if o["id"] != "7Q15_Fc_MSTHN" for x in single(o)]
auc = np.mean([1.0 if p < n else 0.5 if p == n else 0.0 for (_, p), (_, n) in product(pos, neg)])
print("AUC (positive more negative than His-containing neutral control, all relaxes pooled, 7Q15 excluded): %.2f  (npos=%d nneg=%d)" % (auc, len(pos), len(neg)))
fc = [(o["id"], x) for o in out if o["id"].endswith("_Fc") and o["id"][:4] in ("4N0U", "1I1A", "1FRT") for x in single(o)]
auc2 = np.mean([1.0 if p < n else 0.5 if p == n else 0.0 for (_, p), (_, n) in product(fc, neg)])
print("AUC Fc-FcRn only vs neutral His controls: %.2f (n=%d)" % (auc2, len(fc)))
for thr in (-2, -3, -4, -5, -6, -8):
    tp_all = sum(1 for _, x in pos if x <= thr) / len(pos)
    tp_fc = sum(1 for _, x in fc if x <= thr) / len(fc)
    fp = sum(1 for _, x in neg if x <= thr) / len(neg)
    print(f"threshold ddG_pH <= {thr}: sensitivity all POS_acid relaxes {tp_all:.2f}; Fc-FcRn {tp_fc:.2f}; false-positive rate His-containing neutrals {fp:.2f}")
