#!/usr/bin/env python
"""Track 'mouse': define the diagnostic set (public calibration sequences ONLY; never design starting points, never candidates).

Reads  tables/cal2_designs.tsv (28 public sequences; mouse_call / final_kd_nM / mouse_kd_nM) and tables/calibration_candidates.tsv (Twist human KD per binder).
Writes tables/mouse_diag_set.tsv (14 sequences) and work/mouse_diag/set.tsv (design_id, sequence only, for the input generators).

Roles (fixed BEFORE any factor was run; see configs/mouse_diag/plan.yaml):
  POS    3  mouse_call == binder
  NEG9   9  label == binder (binds human) and mouse_call == non_binder
  DECOY  2  label == non_binder and mouse_call == non_binder with the HIGHEST baseline Boltz-2 *human* ipSAE in tables/cal2_predictions.tsv
            (hard decoys of the human gate: they test whether a factor merely raises every score). Criterion uses the human score only, so
            the mouse baseline errors do not decide which decoys are kept.
Label informativeness of a mouse non-binder (descriptive, rule fixed here): the mouse assay (Twist SPR, design-Fc captured, TNF titration
4.1-1000 nM) can only report KD <= ~1000 nM. For the 3 positives the Twist mouse KD is 2.2-6.1 x the Twist human KD. A negative is
  informative   if 6.1 x (Twist human KD) <= 1000 nM  (a positive-like mouse penalty would still be measurable)
  borderline    if 2.2 x (Twist human KD) <= 1000 nM < 6.1 x (Twist human KD)
  uninformative otherwise, or if the design is not a Twist human hit at all (mouse non-binding says nothing about species specificity)
"""
import hashlib
import os
import sys

import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
TOP_CONC_NM = 1000.0


def main():
    d = pd.read_csv(f"{PROJ}/tables/cal2_designs.tsv", sep="\t")
    c = pd.read_csv(f"{PROJ}/tables/calibration_candidates.tsv", sep="\t")
    c["design_id"] = ["cal_" + hashlib.sha256(s.encode()).hexdigest()[:12] for s in c.sequence]
    assert set(d.design_id) <= set(c.design_id), "cal2 design ids not found in calibration_candidates"
    d = d.merge(c[["design_id", "twist_call", "twist_best_human_kd_nM", "adaptyv_kd_nM", "label_confidence", "root_backbone_id"]], on="design_id", how="left")
    # sanity: design_id == cal_ + sha256(sequence)[:12]
    for r in d.itertuples():
        assert r.design_id == "cal_" + hashlib.sha256(r.sequence.encode()).hexdigest()[:12], r.design_id
    pos = d[d.mouse_call == "binder"].copy()
    neg9 = d[(d.label == "binder") & (d.mouse_call == "non_binder")].copy()
    assert len(pos) == 3 and len(neg9) == 9, (len(pos), len(neg9))
    # ratio of Twist mouse KD to Twist human KD for the positives
    ratios = (pos.mouse_kd_nM / pos.twist_best_human_kd_nM).values
    r_lo, r_hi = float(ratios.min()), float(ratios.max())
    base = pd.read_csv(f"{PROJ}/tables/cal2_predictions.tsv", sep="\t")
    hum = base[base.species == "human"].set_index("design_id")["ipsae_binder_to_target"]
    cand = d[(d.label == "non_binder") & (d.mouse_call == "non_binder") & d.design_id.isin(hum.index)].copy()
    cand["baseline_boltz_human_ipsae"] = cand.design_id.map(hum)
    dec = cand.sort_values("baseline_boltz_human_ipsae", ascending=False).head(2).copy()
    pos["role"], neg9["role"], dec["role"] = "POS", "NEG9", "DECOY"
    s = pd.concat([pos, neg9, dec], ignore_index=True)

    def informativeness(r):
        if r.role != "NEG9":
            return ""
        kd = r.twist_best_human_kd_nM
        if pd.isna(kd):
            return "uninformative"
        if r_hi * kd <= TOP_CONC_NM:
            return "informative"
        if r_lo * kd <= TOP_CONC_NM:
            return "borderline"
        return "uninformative"
    s["mouse_label_informativeness"] = s.apply(informativeness, axis=1)
    s["twist_mouse_over_human_ratio_range"] = f"{r_lo:.2f}-{r_hi:.2f}"
    s["family_of_positives"] = (s.cluster_id == "c30_2ac2cad99ba4")
    cols = ["design_id", "role", "label", "mouse_call", "final_kd_nM", "mouse_kd_nM", "twist_call", "twist_best_human_kd_nM", "adaptyv_kd_nM", "mouse_label_informativeness",
            "family_of_positives", "cluster_id", "root_backbone_id", "label_confidence", "length", "sequence", "twist_mouse_over_human_ratio_range"]
    s = s[cols]
    os.makedirs(f"{PROJ}/work/mouse_diag", exist_ok=True)
    tmp = f"{PROJ}/tables/mouse_diag_set.tsv.tmp{os.getpid()}"
    s.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, f"{PROJ}/tables/mouse_diag_set.tsv")
    s[["design_id", "sequence"]].to_csv(f"{PROJ}/work/mouse_diag/set.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(s.drop(columns=["sequence", "root_backbone_id", "twist_mouse_over_human_ratio_range"]).to_string())
    print(f"\nTwist mouse/human KD ratio of the positives: {r_lo:.2f}-{r_hi:.2f}; decoys chosen by baseline Boltz human ipSAE:")
    print(cand.sort_values("baseline_boltz_human_ipsae", ascending=False)[["design_id", "baseline_boltz_human_ipsae"]].to_string(index=False))


if __name__ == "__main__":
    main()
