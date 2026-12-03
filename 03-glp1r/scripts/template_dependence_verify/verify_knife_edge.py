#!/usr/bin/env python
"""Knife-edge check: structures whose containment is within the 4-decimal rounding band of the 0.94 threshold are re-measured from the raw CIFs (exact k/N); then the effect of a strict '> 0.94' test
on the retained flags and on the 60 candidate labels is computed (descriptive robustness only; the registered test is '>= 0.94')."""
import importlib.util
import numpy as np, pandas as pd, gemmi
src = open("/gpfs/gibbs/pi/gerstein/yj329/GLP1R/scripts/template_dependence_verify/verify_raw2.py").read().replace("\nmain()\n", "\n")
ns = {}
exec(compile(src, "verify_raw2", "exec"), ns)
vr, Ref2 = ns["vr"], ns["Ref2"]
ROOT = vr.ROOT
pub = pd.read_csv(ROOT / "reports/template_dependence_per_structure.tsv", sep="\t", low_memory=False)
cont = pd.to_numeric(pub.geom_tip_containment, errors="coerce")
near = pub[(cont - 0.94).abs() < 6e-5]
print("structures within the 4-decimal band of 0.94:", len(near), "stored values", sorted(set(near.geom_tip_containment)))
refs, exact = {}, []
for _, r in near.iterrows():
    R2 = refs.setdefault(r.receptor_model_id, Ref2(r.receptor_model_id))
    st = gemmi.read_structure(r.structure_path); A, B = st[0]["A"], st[0]["B"]
    L = int(r.binder_length)
    qca = {23 + i: np.array([a.pos.x, a.pos.y, a.pos.z]) for i, res in enumerate(A, start=1) for a in res if a.name == "CA"}
    arr = vr.arrangement(qca, R2.ref)
    tip = np.array([[a.pos.x, a.pos.y, a.pos.z] for res in list(B)[:L][:8] for a in res if a.element.name != "H" and a.occ > 0]) @ arr["_Rc"].T + arr["_tc"]
    fl = R2.contained(tip)
    exact.append((int(fl.sum()), len(fl)))
print("exact fractions k/N of these structures:", sorted(set(exact)), "| all equal 0.94 exactly:", all(k / n == 0.94 for k, n in exact))
d = pub.copy()
for c in ["t_dual", "t_forward", "t_no_exterior", "t_tip_contact", "t_tip_contain", "frame_valid", "retained"]:
    d[c] = d[c].astype(bool)
POS = ["CTRL-GLP1-7-36NH2", "CTRL-GLP1-7-37", "CTRL-EXENDIN4"]
def label(rf, ra, st):
    if rf < 0.5: return "NO_REFERENCE_POSE"
    if st == "UNINFORMATIVE": return "RETAINED_WHERE_CONTROLS_LOSE" if ra >= 0.5 else "UNINFORMATIVE"
    if st == "NON_DISCRIMINATING": return "NON_DISCRIMINATING_ARM"
    if ra >= 0.5: return "TEMPLATE_INDEPENDENT_POSE" if ra >= rf - 0.2 - 1e-12 else "TEMPLATE_REDUCED"
    return "TEMPLATE_DEPENDENT"
def run(dx):
    st = {}
    for (m, a), g in dx.groupby(["receptor_model_id", "arm"]):
        P = g[g.binder_id.isin(POS)]; D = g[g.cls == "decoy"]
        k = int(P.retained.sum()); inf = (k / len(P) >= 0.5) and k >= 10 and P[P.retained].binder_id.nunique() >= 3
        st[(m, a)] = ("INFORMATIVE" if D.retained.mean() < 0.25 else "NON_DISCRIMINATING") if inf else "UNINFORMATIVE"
    rows = []
    for (m, b), g in dx[dx.cls == "design"].groupby(["receptor_model_id", "binder_id"]):
        sh = {a: g[g.arm == a].retained.mean() for a in ("forced", "soft", "none")}
        for a in ("soft", "none"): rows.append((m, b, a, label(sh["forced"], sh[a], st[(m, a)])))
    return pd.DataFrame(rows, columns=["m", "b", "a", "label"])
base = run(d)
dx = d.copy()
dx["t_tip_contain"] = pd.to_numeric(dx.geom_tip_containment, errors="coerce") > 0.9401
dx["retained"] = dx[["t_dual", "t_forward", "t_no_exterior", "t_tip_contact", "t_tip_contain"]].all(axis=1) & dx.frame_valid
print("retained flags that flip under a strict '> 0.94' test:", int((dx.retained != d.retained).sum()))
mm = base.merge(run(dx), on=["m", "b", "a"], suffixes=("", "_alt"))
print("candidate labels changed under a strict '> 0.94' test:", int((mm.label != mm.label_alt).sum()), "of", len(mm))
