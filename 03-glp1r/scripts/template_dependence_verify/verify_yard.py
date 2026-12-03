#!/usr/bin/env python
"""Independent re-derivation of the receptor-arrangement yardstick (reference structures only), the registered 'receptor-active-like' limits and the active-like shares."""
import importlib.util, json, sys
import numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location("vr", "/gpfs/gibbs/pi/gerstein/yj329/GLP1R/scripts/template_dependence_verify/verify_raw.py")
vr = importlib.util.module_from_spec(spec); spec.loader.exec_module(vr)
ROOT = vr.ROOT
checks = []
def chk(name, ok, detail=""):
    checks.append({"check": name, "ok": bool(ok), "detail": detail}); print(("PASS " if ok else "FAIL ") + name + (" :: " + detail if detail else ""))

models = ["6X18_active", "7KI0_active", "7S1M_active", "7RGP_active", "6LN2_inactive", "5NX2_unknown"]
refs = {m: vr.Ref(m) for m in models}
res = {}
for strat in ["6X18_active", "7KI0_active"]:
    res[strat] = {}
    for o in models:
        if o == strat: continue
        a = vr.arrangement(refs[o].ca, refs[strat])
        res[strat][o] = dict(tm=a["rec_tm_rmsd_A"], ecd_int=a["rec_ecd_internal_rmsd_A"], shift=a["rec_ecd_shift_A"], rot=a["rec_ecd_rot_deg"])
        print(strat, "<-", o, {k: round(v, 2) for k, v in res[strat][o].items()})
claim = {("6X18_active", "7KI0_active"): (0.47, 1.10, 1.03, 2.2), ("6X18_active", "7S1M_active"): (0.47, 1.78, 0.34, 3.4), ("6X18_active", "7RGP_active"): (0.89, 2.02, 1.62, 8.7),
         ("6X18_active", "6LN2_inactive"): (4.29, 2.32, 15.94, 92.3), ("6X18_active", "5NX2_unknown"): (2.70, 2.31, 7.98, 74.9)}
bad = []
for (s, o), (tm, ei, sh, ro) in claim.items():
    r = res[s][o]
    if not (abs(r["tm"] - tm) < 0.006 and abs(r["ecd_int"] - ei) < 0.006 and abs(r["shift"] - sh) < 0.006 and abs(r["rot"] - ro) < 0.06):
        bad.append((s, o, {k: round(v, 3) for k, v in r.items()}, (tm, ei, sh, ro)))
chk("Y1.A1iii_yardstick_vs_6X18_reproduced", not bad, f"mismatches={bad}")
act7 = [res["7KI0_active"][o] for o in ["6X18_active", "7S1M_active", "7RGP_active"]]
print("7KI0 active spread max (tm, shift, rot):", max(a["tm"] for a in act7), max(a["shift"] for a in act7), max(a["rot"] for a in act7))
chk("Y2.7KI0_active_spread_0.90_2.40_8.4", abs(max(a["tm"] for a in act7) - 0.90) < 0.006 and abs(max(a["shift"] for a in act7) - 2.40) < 0.006 and abs(max(a["rot"] for a in act7) - 8.4) < 0.06)

pub = pd.read_csv(ROOT / "reports/template_dependence_per_structure.tsv", sep="\t", low_memory=False)
d = pub.copy()
cls_full = d.binder_id.isin(["CTRL-GLP1-7-36NH2", "CTRL-GLP1-7-37", "CTRL-EXENDIN4"])
lim = {}
for m in ["6X18_active", "7KI0_active"]:
    F = d[(d.receptor_model_id == m) & (d.arm == "forced") & cls_full]
    assert len(F) == 75
    act = [res[m][o] for o in ["6X18_active", "7KI0_active", "7S1M_active", "7RGP_active"] if o != m]
    lim[m] = {}
    for key, col, ak in (("tm", "rec_tm_rmsd_A", "tm"), ("shift", "rec_ecd_shift_A", "shift"), ("rot", "rec_ecd_rot_deg", "rot")):
        lim[m][col] = max(max(a[ak] for a in act), float(np.percentile(pd.to_numeric(F[col], errors="coerce"), 95)))
    print(m, {k: round(v, 3) for k, v in lim[m].items()})
chk("Y3.registered_limits_6X18_0.89_2.97_8.7", all(abs(a - b) < 0.03 for a, b in zip((lim["6X18_active"]["rec_tm_rmsd_A"], lim["6X18_active"]["rec_ecd_shift_A"], lim["6X18_active"]["rec_ecd_rot_deg"]), (0.89, 2.97, 8.7))) , str(lim["6X18_active"]))
chk("Y3.registered_limits_7KI0_0.90_3.32_8.4", all(abs(a - b) < 0.03 for a, b in zip((lim["7KI0_active"]["rec_tm_rmsd_A"], lim["7KI0_active"]["rec_ecd_shift_A"], lim["7KI0_active"]["rec_ecd_rot_deg"]), (0.90, 3.32, 8.4))), str(lim["7KI0_active"]))
fv = pub.frame_valid.astype(bool)
al = fv.copy()
for col in ("rec_tm_rmsd_A", "rec_ecd_shift_A", "rec_ecd_rot_deg"):
    L = pub.receptor_model_id.map(lambda m: lim[m][col])
    al &= (pd.to_numeric(pub[col], errors="coerce") <= L)
chk("Y4.active_like_equals_published", bool((al == pub.active_like.astype(bool)).all()), f"mismatches={(al != pub.active_like.astype(bool)).sum()}")
pub["al_mine"] = al
nn = pub[pub.arm == "none"]
chk("Y5.none_active_like_0_of_1250", len(nn) == 1250 and int(nn.al_mine.sum()) == 0)
# table 14.4 active-like shares
import re
md = (ROOT / "reports/template_dependence.md").read_text().splitlines()
i = next(k for k, l in enumerate(md) if l.startswith("### 14.4")); j = i + 1
while not md[j].startswith("|"): j += 1
rows = []
while md[j].startswith("|"):
    rows.append([c.strip() for c in md[j].strip().strip("|").split("|")]); j += 1
rows = rows[2:]
CL = {"full agonists (3 seq)": "full_agonist", "weak/partial agonist (1)": "partial_agonist", "antagonist (1)": "antagonist", "shuffle decoys (4)": "decoy", "draft designs (15)": "design"}
MOD = {"6X18": "6X18_active", "7KI0": "7KI0_active"}
bad = []
for r in rows:
    g = pub[(pub.receptor_model_id == MOD[r[0]]) & (pub.arm == r[1]) & (pub.cls == CL[r[2]])]
    if abs(g.al_mine.mean() - float(r[8])) > 0.0051: bad.append((r[0], r[1], r[2], g.al_mine.mean(), r[8]))
chk("Y6.table_14_4_active_like_shares", not bad, f"{len(rows)} rows; mismatches={bad[:4]}")
# soft-arm statements: TMD core 0.33-0.53, TM1-7 0.8-1.1 (except antagonist 6X18 3.3), ECD rot ~11 for full agonists/designs; decoys shift 13/12, rot 62/57
g = pub[(pub.arm == "soft")].groupby(["receptor_model_id", "cls"])[["rec_core_rmsd_A", "rec_tm_rmsd_A", "rec_ecd_shift_A", "rec_ecd_rot_deg"]].median().round(2)
print(g.to_string())
# none arm: TM1-7 3.06-4.49 in all 1250; per-design 03def04efd64 soft ECD shift/rot
q = pub[(pub.binder_id == "G1R-PEP2-03def04efd64") & (pub.arm == "soft")].groupby("receptor_model_id")[["rec_ecd_shift_A", "rec_ecd_rot_deg"]].median().round(1)
print(q.to_string())
q = pub[(pub.binder_id == "G1R-PEP2-dc927d610710") & (pub.arm == "soft")].groupby("receptor_model_id")[["rec_ecd_shift_A", "rec_ecd_rot_deg"]].median().round(1)
print(q.to_string())
chk("Y7.03def_soft_ecd_decoy_like", abs(pub[(pub.binder_id=="G1R-PEP2-03def04efd64")&(pub.arm=="soft")&(pub.receptor_model_id=="6X18_active")].rec_ecd_shift_A.median()-10.7)<0.06 and abs(pub[(pub.binder_id=="G1R-PEP2-03def04efd64")&(pub.arm=="soft")&(pub.receptor_model_id=="7KI0_active")].rec_ecd_shift_A.median()-11.0)<0.06)
# raw-structure arrangement vs yardstick consistency for the sampled cells already done in verify_raw
open("/gpfs/gibbs/pi/gerstein/yj329/GLP1R/tmp/tdep_verify/yard_check.json", "w").write(json.dumps(checks, indent=1))
print(f"\n{sum(c['ok'] for c in checks)}/{len(checks)} checks passed")
