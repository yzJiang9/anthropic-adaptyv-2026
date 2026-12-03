#!/usr/bin/env python
"""Coordinator: one tidy per-variant paired-comparison table from D1 (tables/paired_comparisons_d36.tsv, VERDICT rows) and D2 (tables/paired_comparisons_indep.tsv).
Adds the variant's own v3 pH class / P_off median and the parent's, so a reader sees the paired result next to the absolute one.
Writes tables/paired_comparisons_v1.tsv atomically. Descriptive only: 'gain_exploratory' is never an 'improvement'."""
import os
import numpy as np
import pandas as pd

P = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
a = pd.read_csv(f"{P}/tables/paired_comparisons_d36.tsv", sep="\t", low_memory=False)
a = a[a.comparison == "VERDICT"]
b = pd.read_csv(f"{P}/tables/paired_comparisons_indep.tsv", sep="\t", low_memory=False)
m = pd.read_csv(f"{P}/tables/ph_mechanism_v3.tsv", sep="\t").set_index("design_id")
c = pd.read_csv(f"{P}/tables/redesign_candidates_v1.tsv", sep="\t").set_index("design_id")
rows = []
for r in a.itertuples():
    rows.append(dict(family="d36", panel=r.panel, variant_id=r.variant_id, parent_id=r.parent_id, role=r.role, mutations=r.mutations, n_pairs=r.n_pairs_matched, n_families=r.n_families_matched,
                     d_off_median=r.dP_off, d_median_af2=r.d_median_af2, d_median_boltz2=r.d_median_boltz2, ci95_lo=r.d_median_ci_lo, ci95_hi=r.d_median_ci_hi, frac_pairs_positive=r.frac_pairs_positive,
                     parent_noise_floor=r.noise_floor, prereg_threshold=r.improve_threshold_prereg, single_site_ceiling=0.60, verdict_prereg=r.verdict_prereg, verdict_paired_exploratory=r.verdict_paired_exploratory,
                     af2_h_worst_variant=r.af2_worst_ipsae_variant, af2_h_worst_parent=r.af2_worst_ipsae_parent, boltz_h_median_delta=r.boltz_median_d_ipsae, boltz_m_median_delta_warning=r.boltz_median_d_ipsae_mouse,
                     neutral_support_ok_human=r.binding_support_ok, fold_rmsd_A=r.fold_rmsd_A, fold_ok=r.fold_ok, prep_sign_flip_rate=r.frac_sign_changed))
for r in b.itertuples():
    rows.append(dict(family=r.family, panel=r.panel, variant_id=r.variant_id, parent_id=r.parent_id, role=r.role, mutations=r.mutations, n_pairs=r.n_matched_pairs, n_families=r.n_matched_families,
                     d_off_median=r.d_off_median, d_median_af2=r.d_off_median_af2, d_median_boltz2=r.d_off_median_boltz2, ci95_lo=r.d_off_median_ci95_lo, ci95_hi=getattr(r, "d_off_median_ci95_hi", np.nan), frac_pairs_positive=r.d_off_frac_positive,
                     parent_noise_floor=getattr(r, "parent_noise_floor", np.nan), prereg_threshold=getattr(r, "prereg_threshold", np.nan), single_site_ceiling=0.60, verdict_prereg=r.verdict_prereg, verdict_paired_exploratory=r.verdict_paired_exploratory,
                     af2_h_worst_variant=r.af2_h_worst_variant, af2_h_worst_parent=r.af2_h_worst_parent, boltz_h_median_delta=r.boltz_h_median_delta, boltz_m_median_delta_warning=r.boltz_m_median_delta,
                     neutral_support_ok_human=r.neutral_support_not_decreased, fold_rmsd_A=r.fold_free_vs_complex_ca_rmsd_max_A, fold_ok=r.fold_check_pass, prep_sign_flip_rate=np.nan))
t = pd.DataFrame(rows)
for k, col in (("variant", "variant_id"), ("parent", "parent_id")):
    t[f"{k}_class_v3"] = t[col].map(m.state)
    t[f"{k}_P_off_median_main"] = t[col].map(m.P_off_median_main)
    t[f"{k}_n_main"] = t[col].map(m.n_main)
t["novelty_level_variant"] = t.variant_id.map(c.novelty_level_local)
t["flags"] = t.variant_id.map(c["flags"])
tmp = f"{P}/tables/paired_comparisons_v1.tsv.tmp"; t.to_csv(tmp, sep="\t", index=False); os.replace(tmp, f"{P}/tables/paired_comparisons_v1.tsv")
print(len(t), t.family.value_counts().to_dict())
print(pd.crosstab(t.family, [t.verdict_prereg]).to_string()); print(pd.crosstab(t.family, t.verdict_paired_exploratory).to_string())
