#!/usr/bin/env python
"""Sign / separation check of the three pH-linkage scores on the literature control set (references/ph_controls/controls_manifest.tsv).
Reads work/ph/controls/out_pdie{2,4,8}/<control_id>/summary.json (apbs_linkage.py), writes
  tables/ph_controls_scores.tsv   (one row per control: expected sign + scores P / A / B at three solute dielectrics)
  tables/ph_controls_stats.json   (sign agreement, AUCs, Spearman; with explicit sample sizes)
Sign convention: score = DG(pH 6.0) - DG(pH 7.4); positive = weaker at pH 6.0.  expected_sign: +1 acid_release, -1 acid_gain, 0 insensitive.
Nothing here is tuned: labels come from the manifest (checked against the literature; see references/ph_controls/literature_evidence.md)."""
import csv
import json
import os
import itertools
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
ROOT = f"{PROJ}/work/ph/controls"
PDIES = [4, 2, 8]
man = list(csv.DictReader(open(f"{PROJ}/references/ph_controls/controls_manifest.tsv"), delimiter="\t"))
rows = []
for m in man:
    r = dict(control_id=m["control_id"], pdb_id=m["pdb_id"], cls=m["class"], expected_sign=m["expected_sign"], confidence=m["confidence"])
    for p in PDIES:
        f = f"{ROOT}/out_pdie{p}/{m['control_id']}/summary.json"
        if not os.path.exists(f):
            r[f"A_pdie{p}"] = r[f"B_pdie{p}"] = None
            continue
        js = json.load(open(f))
        r[f"A_pdie{p}"] = js["methods"]["A"]["ddg_low_vs_ref_kcal"]
        r[f"B_pdie{p}"] = js["methods"]["B"]["ddg_low_vs_ref_kcal"]
        r["P_propka"] = js["method_P_propka_linkage"]["ddg_low_vs_ref_kcal"]
        r["n_residues"] = sum(js["n_residues"].values())
        r["n_interface_his_5A_binder_side"] = len(js["interface_his_5A"])
        r["grid_spacing_A"] = round(js["grid"]["spacing_A"], 3)
        r["seconds_4cpu"] = js["timings_s"]["total_s"]
    rows.append(r)
cols = ["control_id", "pdb_id", "cls", "expected_sign", "confidence", "n_residues", "n_interface_his_5A_binder_side", "P_propka"] + \
       [f"{m}_pdie{p}" for p in PDIES for m in ("A", "B")] + ["grid_spacing_A", "seconds_4cpu"]
with open(f"{PROJ}/tables/ph_controls_scores.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(cols)
    for r in rows:
        w.writerow(["" if r.get(c) is None else (f"{r[c]:.3f}" if isinstance(r.get(c), float) else r.get(c)) for c in cols])


def auc(pos, neg):
    pos, neg = [x for x in pos if x is not None], [x for x in neg if x is not None]
    if not pos or not neg:
        return None
    u = mannwhitneyu(pos, neg, alternative="two-sided")
    return dict(auc=round(float(u.statistic / (len(pos) * len(neg))), 3), p_two_sided=round(float(u.pvalue), 3), n_pos=len(pos), n_neg=len(neg))


stats = {}
score_cols = ["P_propka"] + [f"{m}_pdie{p}" for p in PDIES for m in ("A", "B")]
for sc in score_cols:
    def get(cls_set, conf=None):
        return [r.get(sc) for r in rows if r["cls"] in cls_set and r.get(sc) is not None and (conf is None or r["confidence"] in conf)]
    lab = [r for r in rows if r["cls"] in ("acid_release", "acid_gain") and r.get(sc) is not None]
    s = {}
    s["n_labelled_signed"] = len(lab)
    s["sign_agreement_signed_controls"] = f"{sum(1 for r in lab if np.sign(r[sc]) == int(r['expected_sign']))}/{len(lab)}"
    hi = [r for r in lab if r["confidence"] == "high"]
    s["sign_agreement_high_confidence_signed"] = f"{sum(1 for r in hi if np.sign(r[sc]) == int(r['expected_sign']))}/{len(hi)}"
    s["auc_release_vs_gain"] = auc(get({"acid_release"}), get({"acid_gain"}))
    s["auc_release_vs_insensitive"] = auc(get({"acid_release"}), get({"pH_insensitive"}))
    s["auc_release_vs_gain_plus_insensitive"] = auc(get({"acid_release"}), get({"acid_gain", "pH_insensitive"}))
    s["auc_release_high_conf_vs_gain_plus_insensitive"] = auc(get({"acid_release"}, {"high"}), get({"acid_gain", "pH_insensitive"}))
    allab = [r for r in rows if r["cls"] in ("acid_release", "acid_gain", "pH_insensitive") and r.get(sc) is not None]
    if len(allab) > 3:
        rho = spearmanr([int(r["expected_sign"]) for r in allab], [r[sc] for r in allab])
        s["spearman_expected_sign_vs_score"] = dict(rho=round(float(rho.statistic), 3), p=round(float(rho.pvalue), 3), n=len(allab))
    ins = [abs(r[sc]) for r in rows if r["cls"] == "pH_insensitive" and r.get(sc) is not None]
    s["abs_score_insensitive_median_max"] = [round(float(np.median(ins)), 2), round(float(max(ins)), 2)] if ins else None
    s["median_score_by_class"] = {c: round(float(np.median([r[sc] for r in rows if r["cls"] == c and r.get(sc) is not None])), 2)
                                  for c in ("acid_release", "acid_gain", "pH_insensitive", "unlabelled_no_pH_data")
                                  if any(r["cls"] == c and r.get(sc) is not None for r in rows)}
    stats[sc] = s
json.dump(stats, open(f"{PROJ}/tables/ph_controls_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1)[:6000])
