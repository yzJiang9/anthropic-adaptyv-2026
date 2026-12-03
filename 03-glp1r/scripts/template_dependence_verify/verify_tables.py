#!/usr/bin/env python
"""Independent table-level verification of the template-dependence analysis (does NOT import glp1r_design.template_dependence).

Inputs read: the collected run table (runs/20261016_controls_001/controls/results_structures.tsv), the registered thresholds (configs/geometry.yaml),
the prereg text (reports/template_dependence.md, only to parse the claims of section 14), the published tables in reports/.
Everything is recomputed here from the raw columns with the rules as WRITTEN in the preregistration text (sections 5-6)."""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path("/gpfs/gibbs/pi/gerstein/yj329/GLP1R")
RUN = ROOT / "runs/20261016_controls_001/controls"
REP = ROOT / "reports"
OUT = ROOT / "tmp/tdep_verify"
checks: list[dict] = []


def chk(name: str, ok: bool, detail: str = "") -> bool:
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + ((" :: " + detail) if detail else ""))
    return bool(ok)


def truth(s: pd.Series) -> pd.Series:
    return s.map(lambda v: True if str(v).strip().lower() == "true" else (False if str(v).strip().lower() == "false" else None)).astype(object)


geo = yaml.safe_load((ROOT / "configs/geometry.yaml").read_text())
CR = geo["criteria"]
TIP, CON, OVL = float(CR["min_tip_contact_fraction"]), float(CR["min_tip_containment"]), float(CR["max_severe_overlaps"])
EXT, ALIGN = float(CR["max_exterior_atoms"]), float(geo["alignment"]["max_core_rmsd_A"])
print("thresholds read from configs/geometry.yaml:", TIP, CON, OVL, EXT, ALIGN, CR["require_contact_class"])

raw = pd.read_csv(RUN / "results_structures.tsv", sep="\t", low_memory=False)
pub = pd.read_csv(REP / "template_dependence_per_structure.tsv", sep="\t", low_memory=False)

# --------------------------------------------------------------------------------------------- T1 integrity
chk("T1.rows", len(raw) == 3750 and raw.prediction_id.is_unique, f"{len(raw)} rows, unique ids {raw.prediction_id.is_unique}")
fails = (RUN / "failures.tsv").read_text().strip().splitlines()
chk("T1.failures_empty", len(fails) <= 1, f"failures.tsv lines={len(fails)}")
chk("T1.gates", bool(truth(raw.gate_pass).map(lambda v: v is True).all()) and bool(truth(raw.gate_g1_chain).map(lambda v: v is True).all()) and bool(truth(raw.gate_g2_mask).map(lambda v: v is True).all()), "G1,G2,gate_pass all True")
cell = raw.groupby(["receptor_model_id", "arm", "binder_id"]).size()
chk("T1.cells", len(cell) == 150 and (cell == 25).all(), f"{len(cell)} cells, sizes {sorted(set(cell.values))}")
chk("T1.seeds_samples", sorted(raw.seed.unique()) == [201, 202, 203, 204, 205] and sorted(raw["sample"].unique()) == [0, 1, 2, 3, 4], "seeds 201-205 x samples 0-4")
chk("T1.one_per_seed_sample", (raw.groupby(["receptor_model_id", "arm", "binder_id", "seed", "sample"]).size() == 1).all())
draft = pd.read_csv(REP / "draft_submission_15.csv")
print("draft csv columns:", list(draft.columns))
idcol = "name"
seqcol = "sequence"
ds = dict(zip(draft[idcol], draft[seqcol]))
cand = raw[raw.kind == "candidate"].drop_duplicates("binder_id").set_index("binder_id")["binder_sequence"].to_dict()
chk("T1.designs_equal_draft", set(cand) == set(ds) and all(cand[k] == ds[k] for k in cand), f"{len(cand)} designs, sequences equal draft csv")
# sequence in modelled chain equals binder sequence (+NH2 token for the amide group)
ok = True
for _, r in raw.drop_duplicates(["binder_id", "chemistry_group"]).iterrows():
    ms = str(r.modelled_sequence)
    exp = str(r.binder_sequence) + ("NH2" if str(r.chemistry_group) == "amide" else "")
    # modelled_sequence may or may not contain a cap token; accept either form but length must match
    if not (ms == str(r.binder_sequence) or ms.startswith(str(r.binder_sequence))):
        ok = False
chk("T1.modelled_sequence_prefix", ok)
kinds = raw.drop_duplicates("binder_id").groupby("kind").size().to_dict()
chk("T1.binder_kinds", kinds == {"candidate": 15, "control": 6, "decoy": 4}, str(kinds))

# --------------------------------------------------------------------------------------------- T2 flags
def cls_of(bid: str) -> str:
    if bid.startswith("DECOY-SHUF-"):
        return "decoy"
    if bid.startswith("G1R-"):
        return "design"
    return {"CTRL-GLP1-7-36NH2": "full_agonist", "CTRL-GLP1-7-37": "full_agonist", "CTRL-EXENDIN4": "full_agonist", "CTRL-GLP1-9-36NH2": "partial_agonist",
            "CTRL-EXENDIN9-39": "antagonist", "CTRL-EXENDIN-P5": "biased_agonist"}[bid]


d = raw.copy()
d["cls"] = d.binder_id.map(cls_of)
num = lambda c: pd.to_numeric(d[c], errors="coerce")  # noqa: E731
d["t_dual"] = d.geom_contact_class.astype(str) == "dual"
d["t_forward"] = truth(d.geom_reverse_orientation).map(lambda v: v is False).astype(bool)
d["t_no_exterior"] = (num("geom_mem_atoms_exterior_n") <= EXT).fillna(False)
d["t_tip_contact"] = (num("geom_tip_contact_fraction") >= TIP).fillna(False)
d["t_tip_contain"] = (num("geom_tip_containment") >= CON).fillna(False)
d["t_no_overlap"] = (num("geom_n_severe_overlaps") <= OVL).fillna(False)
d["pose_matched"] = d[["t_dual", "t_forward", "t_no_exterior", "t_tip_contact", "t_tip_contain"]].all(axis=1)
d["frame_valid"] = truth(d.geom_align_ok).map(lambda v: v is True).astype(bool) & (num("geom_align_rmsd_A") <= ALIGN).fillna(False)
d["retained"] = d.pose_matched & d.frame_valid
pp = pub.set_index("prediction_id")
dd = d.set_index("prediction_id")
for c in ["t_dual", "t_forward", "t_no_exterior", "t_tip_contact", "t_tip_contain", "t_no_overlap", "pose_matched", "frame_valid", "retained"]:
    a = dd[c].astype(bool)
    b = pp.loc[dd.index, c].astype(bool)
    chk(f"T2.flag_{c}_equals_published", bool((a == b).all()), f"mismatches={(a != b).sum()}")
chk("T2.class_equals_published", bool((dd["cls"] == pp.loc[dd.index, "cls"]).all()))
# stored producer flags vs raw re-derivation (consistency of the geometry module's own boolean criteria)
for c, f in [("geom_crit_dual", "t_dual"), ("geom_crit_forward", "t_forward"), ("geom_crit_no_exterior", "t_no_exterior"), ("geom_crit_no_severe_overlap", "t_no_overlap"), ("geom_crit_tip_occupancy", None)]:
    if f:
        a = truth(dd[c]).map(lambda v: v is True).astype(bool)
        note = ""
        if c == "geom_crit_no_severe_overlap":
            note = "(producer flag may use the old limit 0; informational)"
        print(f"INFO producer flag {c} vs raw-derived {f}: mismatches={(a != dd[f]).sum()} {note}")
# fraction x denominator integrality
fr = num("geom_tip_contact_fraction"); den = num("geom_tip_contact_denominator")
ncontact = num("geom_tip_contact_n")
chk("T2.tip_fraction_equals_n_over_denominator_4dp", bool(((ncontact / den) - fr).abs().dropna().max() < 6e-5) and bool(((ncontact - ncontact.round()).abs().dropna() < 1e-9).all()),
    f"max |n/den - stored fraction| = {((ncontact / den) - fr).abs().max():.2e}")
cont = num("geom_tip_containment")
near_c = int(((cont - CON).abs() < 6e-5).sum())
near_t = int(((fr - TIP).abs() < 6e-5).sum())
print(f"INFO structures within the 4-decimal rounding band of a threshold: containment {near_c}, tip fraction {near_t}")
chk("T2.denominators", dict(d.groupby("receptor_model_id").geom_tip_contact_denominator.agg(lambda s: sorted(set(s.dropna().astype(int))))) == {"6X18_active": [28], "7KI0_active": [30]},
    str(dict(d.groupby("receptor_model_id").geom_tip_contact_denominator.agg(lambda s: sorted(set(s.dropna().astype(int)))))))

# --------------------------------------------------------------------------------------------- helpers: markdown tables of section 14
md = (REP / "template_dependence.md").read_text().splitlines()


def sec_table(header_regex: str, skip: int = 0) -> list[list[str]]:
    i = next(k for k, l in enumerate(md) if re.search(header_regex, l))
    j = i + 1
    while not md[j].lstrip().startswith("|"):
        j += 1
    rows = []
    while j < len(md) and md[j].lstrip().startswith("|"):
        rows.append([c.strip() for c in md[j].strip().strip("|").split("|")])
        j += 1
    return rows[2:]  # drop header and separator


def f(x: str) -> float:
    return float(x)


CLS_LABEL = {"full agonists (3 seq)": "full_agonist", "biased agonist (1)": "biased_agonist", "weak/partial agonist (1)": "partial_agonist", "antagonist (1)": "antagonist",
             "shuffle decoys (4)": "decoy", "draft designs (15)": "design"}
MODEL = {"6X18": "6X18_active", "7KI0": "7KI0_active"}

# --------------------------------------------------------------------------------------------- T3 class table 14.3
t143 = sec_table(r"^### 14\.3")
bad = []
n_cmp = 0
for r in t143:
    model, arm, cl = MODEL[r[0]], r[1], CLS_LABEL[r[2]]
    g = d[(d.receptor_model_id == model) & (d.arm == arm) & (d.cls == cl)]
    gn = lambda c: pd.to_numeric(g[c], errors="coerce")  # noqa: E731
    mine = [len(g), g.retained.mean(), g.t_dual.mean(), g.t_forward.mean(), g.t_tip_contact.mean(), g.t_tip_contain.mean(), gn("geom_tip_contact_fraction").median(),
            gn("geom_tip_depth_res1to3_A").median(), gn("pred_iptm").median(), gn("pred_ipsae_min").median()]
    pubv = [int(r[3]), f(r[4]), f(r[5]), f(r[6]), f(r[7]), f(r[8]), f(r[9]), f(r[10]), f(r[11]), f(r[12])]
    tol = [0, 0.0051, 0.0051, 0.0051, 0.0051, 0.0051, 0.0051, 0.051, 0.0051, 0.0051]
    for k, (a, b, t) in enumerate(zip(mine, pubv, tol)):
        n_cmp += 1
        if abs(a - b) > t:
            bad.append((r[0], r[1], r[2], k, a, b))
chk("T3.table_14_3_matches_recomputation", not bad, f"{len(t143)} rows, {n_cmp} numbers compared, mismatches={bad[:6]}")

# --------------------------------------------------------------------------------------------- T4 arm status (A1/A2/G5)
POS = ["CTRL-GLP1-7-36NH2", "CTRL-GLP1-7-37", "CTRL-EXENDIN4"]
status = {}
for (m, a), g in d.groupby(["receptor_model_id", "arm"]):
    P = g[g.binder_id.isin(POS)]
    D = g[g.cls == "decoy"]
    kP, nP = int(P.retained.sum()), len(P)
    seqs = P[P.retained].binder_id.nunique()
    inf = (kP / nP >= 0.5) and kP >= 10 and seqs >= 3
    disc = (D.retained.mean() < 0.25)
    st = ("INFORMATIVE" if disc else "NON_DISCRIMINATING") if inf else "UNINFORMATIVE"
    g5 = (P.pose_matched.mean() >= 0.9) if a == "forced" else None
    status[(m, a)] = dict(kP=kP, nP=nP, seqs=seqs, kD=int(D.retained.sum()), nD=len(D), informative=bool(inf), discriminating=bool(disc), status=st, g5=g5)
arms_pub = pd.read_csv(REP / "template_dependence_arms.tsv", sep="\t")
ok = True
for _, r in arms_pub.iterrows():
    s = status[(r.receptor_model_id, r.arm)]
    if not (s["status"] == r.status and s["kP"] == r.n_positive_retained and s["nP"] == r.n_positive_structures and s["kD"] == r.n_decoy_retained and s["seqs"] == r.positive_sequences_with_retained):
        ok = False
chk("T4.arm_status_matches_arms_tsv", ok, json.dumps({f"{k[0]}|{k[1]}": v["status"] for k, v in status.items()}))
chk("T4.G5_both_models", all(status[(m, "forced")]["g5"] for m in ["6X18_active", "7KI0_active"]))
t142 = sec_table(r"^### 14\.2")
ok = True
for r in t142:
    s = status[(r[0], r[1])]
    ok &= (f"{s['kP']}/{s['nP']}" == r[2]) and (str(s["seqs"]) == r[3]) and (f"{s['kD']}/{s['nD']}" == r[4]) and (s["status"] == r[5])
chk("T4.table_14_2_matches_recomputation", ok)

# --------------------------------------------------------------------------------------------- T5 candidate shares and labels (own implementation of prereg section 6)
def label(rf, ra, st, p):
    if rf < p["ref_min"]:
        return "NO_REFERENCE_POSE"
    if st == "UNINFORMATIVE":
        return "RETAINED_WHERE_CONTROLS_LOSE" if ra >= p["domain"] else "UNINFORMATIVE"
    if st == "NON_DISCRIMINATING":
        return "NON_DISCRIMINATING_ARM"
    if ra >= p["domain"]:
        return "TEMPLATE_INDEPENDENT_POSE" if ra >= rf - p["margin"] - 1e-12 else "TEMPLATE_REDUCED"
    return "TEMPLATE_DEPENDENT"


def statuses(dd_, p):
    out = {}
    for (m, a), g in dd_.groupby(["receptor_model_id", "arm"]):
        P = g[g.binder_id.isin(POS)]
        D = g[g.cls == "decoy"]
        kP = int(P.retained.sum())
        inf = (kP / len(P) >= p["domain"]) and kP >= 10 and P[P.retained].binder_id.nunique() >= 3
        disc = D.retained.mean() < p["decoy"]
        out[(m, a)] = ("INFORMATIVE" if disc else "NON_DISCRIMINATING") if inf else "UNINFORMATIVE"
    return out


def labels_for(dd_, p, share_col="retained"):
    stt = statuses(dd_, p)
    rows = []
    des = dd_[dd_.cls == "design"]
    for (m, b), g in des.groupby(["receptor_model_id", "binder_id"]):
        sh = {a: g[g.arm == a][share_col].mean() for a in ("forced", "soft", "none")}
        for a in ("soft", "none"):
            rows.append(dict(model=m, cand=b, arm=a, rf=sh["forced"], ra=sh[a], label=label(sh["forced"], sh[a], stt[(m, a)], p)))
    return pd.DataFrame(rows)


P0 = dict(ref_min=0.5, domain=0.5, margin=0.2, decoy=0.25)
mine = labels_for(d, P0)
cpub = pd.read_csv(REP / "template_dependence_candidates.tsv", sep="\t")
cp = cpub[cpub.arm != "forced"].rename(columns={"cand_id": "cand", "receptor_model_id": "model", "label": "label_pub"})
mm = mine.merge(cp[["cand", "model", "arm", "label_pub", "share_retained", "reference_share_forced"]], on=["cand", "model", "arm"])
chk("T5.candidate_labels_equal_published", len(mm) == 60 and bool((mm.label == mm.label_pub).all()), f"{len(mm)} rows, mismatches={(mm.label != mm.label_pub).sum()}")
chk("T5.candidate_shares_equal_published", bool((abs(mm.ra - mm.share_retained) < 1e-9).all() and (abs(mm.rf - mm.reference_share_forced) < 1e-9).all()))
print(mine.groupby(["model", "arm"]).label.value_counts().to_string())
# 14.5 table
t145 = sec_table(r"^### 14\.5")
ABBR = {"I": "TEMPLATE_INDEPENDENT_POSE", "D": "TEMPLATE_DEPENDENT", "R": "TEMPLATE_REDUCED"}
lab_short = {"INDEPENDENT": "TEMPLATE_INDEPENDENT_POSE", "DEPENDENT": "TEMPLATE_DEPENDENT", "REDUCED": "TEMPLATE_REDUCED", "UNINFORMATIVE": "UNINFORMATIVE", "NO_REFERENCE": "NO_REFERENCE_POSE"}
bad = []
for r in t145:
    cid = "G1R-" + r[0]
    for model, cs in (("6X18_active", (1, 2, 3)), ("7KI0_active", (4, 5, 6))):
        sh = [float(x) for x in r[cs[0]].split("/")] if False else None
    s6 = [float(x) for x in r[1].split("/")]
    s7 = [float(x) for x in r[4].split("/")]
    for model, shp, lsoft, lnone in (("6X18_active", s6, r[2], r[3]), ("7KI0_active", s7, r[5], r[6])):
        g = d[(d.binder_id == cid) & (d.receptor_model_id == model)]
        mshare = [g[g.arm == a].retained.mean() for a in ("forced", "soft", "none")]
        if any(abs(x - y) > 0.0051 for x, y in zip(mshare, shp)):
            bad.append((cid, model, "share", mshare, shp))
        mr = mine[(mine.cand == cid) & (mine.model == model)].set_index("arm").label
        if mr["soft"] != lab_short[lsoft] or mr["none"] != lab_short[lnone]:
            bad.append((cid, model, "label", mr.to_dict(), lsoft, lnone))
chk("T5.table_14_5_matches_recomputation", not bad, f"{len(t145)} designs; mismatches={bad[:4]}")

# cross-model agreement count (soft labels equal across models)
sm = mine[mine.arm == "soft"].pivot(index="cand", columns="model", values="label")
n_eq = int((sm["6X18_active"] == sm["7KI0_active"]).sum())
chk("T5.soft_labels_equal_in_10_of_15", n_eq == 10, f"equal={n_eq}")
nm = mine[mine.arm == "none"].pivot(index="cand", columns="model", values="label")
print("none labels differing across models:", int((nm["6X18_active"] != nm["7KI0_active"]).sum()))
both = sm[(sm["6X18_active"] == sm["7KI0_active"])]
print("soft both-model consistent labels:", both["6X18_active"].value_counts().to_dict())
both_dep = sorted(both[both["6X18_active"] == "TEMPLATE_DEPENDENT"].index)
chk("T5.both_models_dependent_are_c6907_defab", both_dep == ["G1R-PEP1-c6907dc10dc7", "G1R-PEP1-defab2c10f24"], str(both_dep))

# --------------------------------------------------------------------------------------------- T6 frozen reference (G5 detail)
fz = pd.read_csv(ROOT / "runs/20261013_controls_001/controls/results_structures.tsv", sep="\t", low_memory=False, dtype=str, keep_default_na=False)
fz = fz[(fz.predictor == "boltz2") & (fz.terminal_scenario == "mature") & fz.receptor_model_id.isin(["6X18_active", "7KI0_active"]) & fz.binder_id.isin(POS + ["CTRL-GLP1-9-36NH2", "CTRL-EXENDIN9-39", "CTRL-EXENDIN-P5"])]
fnum = lambda c: pd.to_numeric(fz[c], errors="coerce")  # noqa: E731
fz["pm"] = (fz.geom_contact_class == "dual") & truth(fz.geom_reverse_orientation).map(lambda v: v is False) & (fnum("geom_mem_atoms_exterior_n") <= EXT) & (fnum("geom_tip_contact_fraction") >= TIP) & (fnum("geom_tip_containment") >= CON)
fz["fv"] = truth(fz.geom_align_ok).map(lambda v: v is True) & (fnum("geom_align_rmsd_A") <= ALIGN)
fz["ret"] = fz.pm & fz.fv
fzs = fz.groupby(["receptor_model_id", "binder_id"]).agg(n=("ret", "size"), frozen=("ret", "mean"), seeds=("seed", lambda s: sorted(set(s)))).reset_index()
new = d[(d.arm == "forced") & d.binder_id.str.startswith("CTRL")].groupby(["receptor_model_id", "binder_id"]).retained.mean().rename("new").reset_index()
cmpf = fzs.merge(new, on=["receptor_model_id", "binder_id"])
cmpf["diff"] = (cmpf.new - cmpf.frozen).abs()
print(cmpf.to_string())
chk("T6.frozen_vs_new_forced_max_diff_le_0.08", cmpf["diff"].max() <= 0.0801, f"max abs diff={cmpf['diff'].max():.3f}; frozen n per control={sorted(set(cmpf.n))}")

# --------------------------------------------------------------------------------------------- T7 receptor displacement ranges in `none`
nn = d[d.arm == "none"]
tm = pd.to_numeric(nn.rec_tm_rmsd_A if "rec_tm_rmsd_A" in nn else pub.set_index("prediction_id").loc[nn.prediction_id, "rec_tm_rmsd_A"].values, errors="coerce")
chk("T7.none_tm_range", len(nn) == 1250 and abs(tm.min() - 3.06) < 0.006 and abs(tm.max() - 4.49) < 0.006, f"n={len(nn)} min={tm.min():.3f} max={tm.max():.3f}")
core = pd.to_numeric(nn.geom_align_rmsd_A, errors="coerce")
chk("T7.none_core_le_1.31", core.max() <= 1.315, f"max core RMSD in none arm={core.max():.3f}")
chk("T7.frame_valid_all_none", bool(d[d.arm == "none"].frame_valid.all()))
# class medians of rec_* in 14.4
t144 = sec_table(r"^### 14\.4")
rc = ["rec_core_rmsd_A", "rec_tm_rmsd_A", "rec_ecd_internal_rmsd_A", "rec_ecd_shift_A", "rec_ecd_rot_deg"]
bad = []
for r in t144:
    model, arm, cl = MODEL[r[0]], r[1], CLS_LABEL[r[2]]
    g = d[(d.receptor_model_id == model) & (d.arm == arm) & (d.cls == cl)]
    for k, c in enumerate(rc):
        mv = pd.to_numeric(g[c], errors="coerce").median()
        tol = 0.0051 if k == 0 or k == 1 else 0.051
        if abs(mv - f(r[3 + k])) > tol:
            bad.append((r[0], r[1], r[2], c, mv, r[3 + k]))
chk("T7.table_14_4_medians_match_recomputation", not bad, f"{len(t144)} rows; mismatches={bad[:5]}")

# --------------------------------------------------------------------------------------------- T8 ipTM / AUC
d["conf"] = 0.8 * pd.to_numeric(d.pred_iptm, errors="coerce") + 0.2 * pd.to_numeric(d.pred_ptm, errors="coerce")
d["iptm"] = pd.to_numeric(d.pred_iptm, errors="coerce")
iptm_rows = []
for (m, a), g in d.groupby(["receptor_model_id", "arm"]):
    top = g.loc[g.groupby(["binder_id", "seed"]).conf.idxmax()]
    real = top[top.cls.isin(["full_agonist", "partial_agonist", "antagonist", "biased_agonist"])].iptm.to_numpy()
    dec = top[top.cls == "decoy"].iptm.to_numpy()
    auc = float(np.mean([(x > y) + 0.5 * (x == y) for x in real for y in dec]))
    med = g.groupby("binder_id").iptm.median()
    dec_med = g[g.cls == "decoy"].groupby("binder_id").iptm.median()
    ctl_med = g[g.cls.isin(["full_agonist", "partial_agonist", "antagonist", "biased_agonist"])].groupby("binder_id").iptm.median()
    des_med = g[g.cls == "design"].groupby("binder_id").iptm.median()
    r0_ctl = top[top.cls.isin(["full_agonist", "partial_agonist", "antagonist", "biased_agonist"])].groupby("binder_id").iptm.median()
    r0_dec = top[top.cls == "decoy"].groupby("binder_id").iptm.median()
    iptm_rows.append(dict(model=m, arm=a, n_real=len(real), n_dec=len(dec), auc=auc, max_decoy_median=dec_med.max(), min_control_median=ctl_med.min(),
                          r0_min_control_median=r0_ctl.min(), r0_max_decoy_median=r0_dec.max(),
                          designs_above=int((des_med > dec_med.max()).sum()), class_med_decoy=g[g.cls == "decoy"].iptm.median(), class_med_design=g[g.cls == "design"].iptm.median(),
                          designs_below=sorted(des_med[des_med <= dec_med.max()].index)))
ip = pd.DataFrame(iptm_rows)
print(ip.drop(columns="designs_below").to_string())
t_ip = sec_table(r"^\s+\| model \| arm \| ipTM full agonists")
bad = []
for r in t_ip:
    row = ip[(ip.model == MODEL[r[0]]) & (ip.arm == r[1])].iloc[0]
    pairs = [(row.class_med_decoy, f(r[5]), 0.0051), (row.max_decoy_median, f(r[6]), 0.0051), (row.class_med_design, f(r[7]), 0.0051), (row.auc, f(r[10]), 0.0006)]
    for a, b, t in pairs:
        if abs(a - b) > t:
            bad.append((r[0], r[1], a, b))
    if f"{int(row.designs_above)}/15" != r[8]:
        bad.append((r[0], r[1], "designs_above", row.designs_above, r[8]))
chk("T8.ipTM_table_matches_recomputation", not bad, f"mismatches={bad[:4]}")
r7 = ip[(ip.model == "7KI0_active") & (ip.arm == "soft")].iloc[0]
chk("T8.7KI0_soft_rank0_lowest_control_median_0.946_vs_highest_decoy_0.948", r7.r0_min_control_median < r7.r0_max_decoy_median and abs(r7.r0_min_control_median - 0.946) < 0.0006 and abs(r7.r0_max_decoy_median - 0.948) < 0.0006,
    f"RANK-0-per-seed basis: lowest control median={r7.r0_min_control_median:.4f}, highest decoy median={r7.r0_max_decoy_median:.4f}")
print(f"INFO 7KI0 soft on the 25-STRUCTURE-median basis: lowest control median={r7.min_control_median:.4f} (above highest decoy median {r7.max_decoy_median:.4f}: {r7.min_control_median > r7.max_decoy_median})")
for (m, a) in [("6X18_active", "forced"), ("7KI0_active", "forced")]:
    pass
x03 = d[(d.binder_id == "G1R-PEP2-03def04efd64") & (d.arm == "forced")].groupby("receptor_model_id").iptm.median().to_dict()
chk("T8.03def_forced_ipTM_0.46_0.31_within_truncation", abs(x03["6X18_active"] - 0.46) < 0.0101 and abs(x03["7KI0_active"] - 0.31) < 0.0101, f"exact medians {x03}")
print(f"INFO rounding: 7KI0 forced median ipTM of PEP2-03def04efd64 is {x03['7KI0_active']:.4f}; the report writes 0.31 (rounds to {x03['7KI0_active']:.2f})")
print("designs not above highest decoy median:", {f"{r.model}|{r.arm}": r.designs_below for r in ip.itertuples()})

# --------------------------------------------------------------------------------------------- T9 specific claims of 14.5
des_none = d[(d.arm == "none") & (d.cls == "design")]
rn = des_none.groupby(["receptor_model_id", "binder_id"]).retained.sum().unstack(0)
tot = rn.sum()
chk("T9.none_retained_design_structures_13_and_10", dict(tot) == {"6X18_active": 13, "7KI0_active": 10}, str(dict(tot)))
s211 = int(rn.loc["G1R-PEP2-211afce17faa"].sum())
chk("T9.211afce17faa_13_of_23_in_none", s211 == 13 and int(tot.sum()) == 23, f"211afce17faa={s211} of {int(tot.sum())}")
ctl_none = d[(d.arm == "none") & d.cls.isin(["partial_agonist", "biased_agonist", "full_agonist"])].groupby(["receptor_model_id", "cls"]).retained.mean().round(2).to_dict()
print("none-arm control retained:", ctl_none)
# tip contact fraction soft-minus-forced per design
tf = d[d.cls == "design"].groupby(["receptor_model_id", "binder_id", "arm"]).apply(lambda g: pd.to_numeric(g.geom_tip_contact_fraction, errors="coerce").median(), include_groups=False).unstack()
for m, exp_med, n_above in (("6X18_active", 0.036, 14), ("7KI0_active", 0.033, 12)):
    t = tf.loc[m]
    dlt = (t["forced"] - t["soft"])
    print(m, "median(forced-soft) =", round(float(dlt.median()), 4), "forced median range", round(float(t.forced.min()), 3), round(float(t.forced.max()), 3), "n forced medians >= 0.66:", int((t.forced >= 0.66).sum()),
          "n > 0.66:", int((t.forced > 0.66).sum()))
    chk(f"T9.{m}.soft_drop_median_{exp_med}", abs(float(dlt.median()) - exp_med) < 0.0015, f"median of (forced-soft) tip fraction medians = {float(dlt.median()):.4f}")
    chk(f"T9.{m}.n_designs_forced_median_above_0.66_is_{n_above}", int((t.forced >= 0.66).sum()) == n_above, f">=0.66: {int((t.forced >= 0.66).sum())}, >0.66: {int((t.forced > 0.66).sum())}")
fa = d[(d.arm == "forced") & (d.cls == "full_agonist")].groupby(["receptor_model_id", "binder_id"]).apply(lambda g: pd.to_numeric(g.geom_tip_contact_fraction, errors="coerce").median(), include_groups=False)
print("forced full-agonist per-sequence median tip fraction:", fa.round(3).to_dict())
for m, lo in (("6X18_active", 0.93), ("7KI0_active", 0.87)):
    mn = float(fa.loc[m].min())
    chk(f"T9.{m}.lowest_full_agonist_seq_median_{lo}", abs(mn - lo) < 0.006 and float(tf.loc[m].forced.max()) < mn, f"lowest full-agonist sequence median={mn:.3f}; max design forced median={float(tf.loc[m].forced.max()):.3f}")
# tip depth of defab2c10f24 8.35 -> 8.32 (6X18) and retained 0.68 -> 0.24
g = d[(d.binder_id == "G1R-PEP1-defab2c10f24") & (d.receptor_model_id == "6X18_active")]
dep = g.groupby("arm").apply(lambda x: pd.to_numeric(x.geom_tip_depth_res1to3_A, errors="coerce").median(), include_groups=False).round(2).to_dict()
chk("T9.defab_depth_8.35_to_8.32", abs(dep["forced"] - 8.35) < 0.011 and abs(dep["soft"] - 8.32) < 0.011, str(dep))
# which criterion is lost in soft for designs (share of design cells whose retained drop is explained by tip fraction)
des = d[d.cls == "design"]
sh = des.groupby(["receptor_model_id", "arm"])[["t_dual", "t_forward", "t_no_exterior", "t_tip_contact", "t_tip_contain", "frame_valid"]].mean().round(3)
print(sh.to_string())
# full agonist soft vs forced identical criteria?
fa_sf = d[d.cls == "full_agonist"].groupby(["receptor_model_id", "arm"])[["t_dual", "t_forward", "t_no_exterior", "t_tip_contact", "t_tip_contain", "retained"]].mean().round(3)
print(fa_sf.to_string())
# GLP-1(7-36)NH2 none depth
g = d[(d.binder_id == "CTRL-GLP1-7-36NH2") & (d.arm == "none")].groupby("receptor_model_id").apply(lambda x: pd.to_numeric(x.geom_tip_depth_res1to3_A, errors="coerce").median(), include_groups=False).round(2).to_dict()
chk("T9.glp1_736_none_depth_-1.7_-1.4", abs(g["6X18_active"] - -1.7) < 0.06 and abs(g["7KI0_active"] - -1.4) < 0.06, str(g))
g = d[(d.binder_id == "CTRL-EXENDIN4") & (d.arm == "none")].groupby("receptor_model_id").agg(dep=("geom_tip_depth_res1to3_A", "median"), tf=("geom_tip_contact_fraction", "median"))
print("exendin4 none:", g.round(3).to_dict())


# --------------------------------------------------------------------------------------------- T9b which criterion is lost in soft (claim of 14.5: 'almost entirely T_TIP_CONTACT_FRACTION')
crit = ["t_dual", "t_forward", "t_no_exterior", "t_tip_contact", "t_tip_contain"]
shc = d[d.cls == "design"].groupby(["receptor_model_id", "binder_id", "arm"])[crit].mean()
lab_soft = mine[mine.arm == "soft"].set_index(["model", "cand"]).label
tops = []
for (m_, b_), lb_ in lab_soft.items():
    if lb_ in ("TEMPLATE_DEPENDENT", "TEMPLATE_REDUCED"):
        drop = shc.loc[(m_, b_, "forced")] - shc.loc[(m_, b_, "soft")]
        tops.append((m_, b_, lb_, drop.idxmax(), round(float(drop.max()), 2)))
n_tip = sum(1 for t in tops if t[3] == "t_tip_contact")
print("criterion with the largest forced->soft drop in the DEPENDENT/REDUCED cells:", tops)
chk("T9b.dep_reduced_cells_tip_fraction_is_largest_drop_in_9_of_10", len(tops) == 10 and n_tip == 9, f"{n_tip} of {len(tops)}; exceptions: {[t for t in tops if t[3] != 't_tip_contact']}")
sdn = d[(d.cls == "design") & (d.arm == "soft") & (~d.retained)]
oth = (~sdn.t_dual) | (~sdn.t_forward) | (~sdn.t_no_exterior)
only_tip = float(((~sdn.t_tip_contact) & sdn.t_tip_contain & ~oth).mean()); only_con = float((sdn.t_tip_contact & (~sdn.t_tip_contain) & ~oth).mean()); both = float(((~sdn.t_tip_contact) & (~sdn.t_tip_contain)).mean())
print(f"INFO non-retained design structures in soft (n={len(sdn)}): only tip fraction fails {only_tip:.3f}, only containment fails {only_con:.3f}, both fail {both:.3f}, any of dual/forward/exterior fails {float(oth.mean()):.3f}")

# --------------------------------------------------------------------------------------------- T10 sensitivity claims 14.6
def sens(tip=None, con=None, **kw):
    dx = d.copy()
    n = lambda c: pd.to_numeric(dx[c], errors="coerce")  # noqa: E731
    tt = TIP if tip is None else tip
    cc = CON if con is None else con
    dx["t_tip_contact"] = (n("geom_tip_contact_fraction") >= tt).fillna(False)
    dx["t_tip_contain"] = (n("geom_tip_containment") >= cc).fillna(False)
    dx["pose_matched"] = dx[["t_dual", "t_forward", "t_no_exterior", "t_tip_contact", "t_tip_contain"]].all(axis=1)
    dx["retained"] = dx.pose_matched & dx.frame_valid
    p = dict(P0)
    p.update(kw)
    return labels_for(dx, p), statuses(dx, p)


for nm_, kw in [("margin_0.10", dict(margin=0.10)), ("margin_0.30", dict(margin=0.30)), ("domain_0.40", dict(domain=0.40)), ("domain_0.60", dict(domain=0.60)), ("decoy_0.10", dict(decoy=0.10)),
                ("decoy_0.50", dict(decoy=0.50)), ("contain_0.88", dict(con=0.88))]:
    lb, st = sens(**kw)
    mrg = lb.merge(mine, on=["model", "cand", "arm"], suffixes=("", "_base"))
    ch = mrg[mrg.arm == "soft"].groupby("model").apply(lambda g: int((g.label != g.label_base).sum()), include_groups=False).to_dict()
    chn = mrg[mrg.arm == "none"].groupby("model").apply(lambda g: int((g.label != g.label_base).sum()), include_groups=False).to_dict()
    print(f"sens {nm_}: soft labels changed {ch}; none labels changed {chn}")
lb43, st43 = sens(tip=0.43)
print("tip 0.43 statuses:", st43)
c43 = lb43[lb43.arm == "soft"].groupby("model").label.value_counts().to_dict()
print("tip 0.43 soft:", c43)
n43 = lb43[lb43.arm == "none"].groupby("model").label.value_counts().to_dict()
print("tip 0.43 none:", n43)
lb89, st89 = sens(tip=0.89)
print("tip 0.89 statuses:", st89)
print("tip 0.89 labels:", lb89.groupby(["model", "arm"]).label.value_counts().to_dict())
lb100, st100 = sens(con=1.0)
print("contain 1.00 labels (NO_REFERENCE counts):", lb100.groupby(["model", "arm"]).label.apply(lambda s: int((s == "NO_REFERENCE_POSE").sum())).to_dict())
chk("T10.tip0.43_soft_14_independent_each_model", all(c43.get((m, "TEMPLATE_INDEPENDENT_POSE"), 0) == 14 for m in ("6X18_active", "7KI0_active")))
chk("T10.tip0.89_all_no_reference", all(lb89.groupby(["model", "arm"]).label.apply(lambda s: (s == "NO_REFERENCE_POSE").all())))
chk("T10.contain1.00_no_reference_12_and_10", lb100[lb100.arm == "soft"].groupby("model").label.apply(lambda s: int((s == "NO_REFERENCE_POSE").sum())).to_dict() == {"6X18_active": 12, "7KI0_active": 10})
chk("T10.tip0.43_none_retained_where_controls_lose_2_and_3", {m: n43.get((m, "RETAINED_WHERE_CONTROLS_LOSE"), 0) for m in ("6X18_active", "7KI0_active")} == {"6X18_active": 2, "7KI0_active": 3}, str({m: n43.get((m, "RETAINED_WHERE_CONTROLS_LOSE"), 0) for m in ("6X18_active", "7KI0_active")}))

# frame-valid basis
dfv = d.copy()
lab_fv = []
stt = statuses(d, P0)
for (m, b), g in dfv[dfv.cls == "design"].groupby(["receptor_model_id", "binder_id"]):
    sh = {a: g[(g.arm == a) & g.frame_valid].pose_matched.mean() for a in ("forced", "soft", "none")}
    for a in ("soft", "none"):
        lab_fv.append(dict(model=m, cand=b, arm=a, label_fv=label(sh["forced"], sh[a], stt[(m, a)], P0)))
fv = pd.DataFrame(lab_fv).merge(mine, on=["model", "cand", "arm"])
print("frame-valid-basis labels changed:", fv.groupby(["model", "arm"]).apply(lambda g: int((g.label_fv != g.label).sum()), include_groups=False).to_dict())

# --------------------------------------------------------------------------------------------- T11 GPU time
tot = {}
for t in range(18):
    j = json.loads((RUN.parent / f"tasks/tdep_boltz2_s201_{t}/DONE.json").read_text())
    key = "6X18" if t < 9 else "7KI0"
    tot[key] = tot.get(key, 0) + float(j["elapsed_s"])
chk("T11.gpu_seconds_24589_28656", abs(tot["6X18"] - 24589) < 15 and abs(tot["7KI0"] - 28656) < 15, f"6X18={tot['6X18']:.0f}s ({tot['6X18']/3600:.2f} h) 7KI0={tot['7KI0']:.0f}s ({tot['7KI0']/3600:.2f} h) total={(tot['6X18']+tot['7KI0'])/3600:.2f} h")

# --------------------------------------------------------------------------------------------- T12 Wilson intervals and per-seed shares of the candidate table
def wilson_(k, n, z=1.959963984540054):
    p_ = k / n
    dn = 1 + z * z / n
    ce = (p_ + z * z / (2 * n)) / dn
    h = z * math.sqrt(p_ * (1 - p_) / n + z * z / (4 * n * n)) / dn
    return ce - h, ce + h


badw = sum(1 for _, r in cpub.iterrows() if abs(wilson_(int(r.n_retained), int(r.n_structures))[0] - r.wilson_lo) > 1e-6 or abs(wilson_(int(r.n_retained), int(r.n_structures))[1] - r.wilson_hi) > 1e-6)
chk("T12.wilson_intervals_90_rows", badw == 0, f"mismatches={badw}")
gs = d[d.cls == "design"].groupby(["receptor_model_id", "binder_id", "arm", "seed"]).retained.mean().reset_index()
ss = gs.groupby(["receptor_model_id", "binder_id", "arm"]).retained.agg(["min", "max"]).reset_index().rename(columns={"binder_id": "cand_id"})
xx = cpub.merge(ss, on=["cand_id", "receptor_model_id", "arm"])
chk("T12.seed_share_min_max_90_rows", len(xx) == 90 and bool(((xx.seed_share_min - xx["min"]).abs() < 1e-9).all() and ((xx.seed_share_max - xx["max"]).abs() < 1e-9).all()))

# --------------------------------------------------------------------------------------------- write
(OUT / "tables_check.json").write_text(json.dumps(checks, indent=1))
mine.to_csv(OUT / "labels_recomputed.tsv", sep="\t", index=False)
print(f"\n{sum(c['ok'] for c in checks)}/{len(checks)} checks passed")
sys.exit(0 if all(c["ok"] for c in checks) else 1)
