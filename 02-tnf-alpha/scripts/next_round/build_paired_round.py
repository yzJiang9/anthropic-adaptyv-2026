#!/usr/bin/env python
"""Round next_round_20261010: one traceable paired-comparison table (long format) from the frozen D1/D2 paired tables.

level = pair    : one row per matched (variant cluster, parent cluster) pair = same predictor family, same model/seed source, same structure prep, both quality-qualified main clusters
level = summary : one row per variant with the pre-registered (formal) verdict and the exploratory A6 verdict, kept in separate columns
Nothing is re-scored here and no threshold is touched; the rows are copied from tables/paired_comparisons_d36.tsv (D1: per-pair 'pH' rows + 'VERDICT' rows) and
tables/paired_comparisons_indep.tsv (D2: per-pair strings + verdict), plus the round's A9 reading: neutral_binding_kept_human (human only) and the mouse change in separate columns.
The 8 pairs of one variant are NOT 8 independent samples (technical/predictor replicates of one design); the bootstrap only reflects the spread of these predictions.
usage: build_paired_round.py [--out reports/next_round_20261010/paired_comparisons.tsv]
"""
import argparse
import hashlib
import os
import re

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def parse_pairs(s):
    out = {}
    for tok in str(s).split(";"):
        m = re.match(r"^\s*([^:]+):([+-]?[0-9.]+|nan)\s*$", tok)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{PROJ}/reports/next_round_20261010/paired_comparisons.tsv"); a = ap.parse_args()
    d = pd.read_csv(f"{PROJ}/tables/paired_comparisons_d36.tsv", sep="\t", low_memory=False)
    b = pd.read_csv(f"{PROJ}/tables/paired_comparisons_indep.tsv", sep="\t", low_memory=False)
    v1 = pd.read_csv(f"{PROJ}/tables/paired_comparisons_v1.tsv", sep="\t", low_memory=False).set_index("variant_id")
    rows = []
    # ---- pair rows, D1
    for r in d[d.comparison == "pH"].itertuples():
        rows.append(dict(level="pair", variant_id=r.variant_id, parent_id=r.parent_id, mutations=r.mutations, role=r.role, family="d36", predictor_family=r.family, source_key=r.source_key, prep=r.prep,
                         species=r.species, cluster_variant=r.cluster_variant, cluster_parent=r.cluster_parent, both_main_eligible=r.both_main_eligible, P_off_variant=r.P_off_variant,
                         P_off_parent=r.P_off_parent, dP_off=r.dP_off, P_on_variant=r.P_on_variant, P_on_parent=r.P_on_parent, dP_on=r.dP_on, top_site_off_variant=r.top_site_off_variant,
                         top_site_off_parent=r.top_site_off_parent, d_site_H11=r.d_site_H11, d_site_E146=r.d_site_E146, source_table="tables/paired_comparisons_d36.tsv"))
    # ---- pair rows, D2 (per-pair strings)
    for r in b.itertuples():
        off, on = parse_pairs(r.d_off_per_pair), parse_pairs(r.d_on_per_pair)
        pv, pp = parse_pairs(r.P_off_variant_per_pair), parse_pairs(r.P_off_parent_per_pair)
        for k in off:
            fam = "af2" if k.startswith("af2") else ("boltz2" if k.startswith("boltz") else "unknown")
            rows.append(dict(level="pair", variant_id=r.variant_id, parent_id=r.parent_id, mutations=r.mutations, role=r.role, family=r.family, predictor_family=fam, source_key=k,
                             prep="relaxed (af2) / boltz_target_rebuilt_relaxed (boltz2)", species="human", cluster_variant="", cluster_parent="", both_main_eligible=True,
                             P_off_variant=pv.get(k, np.nan), P_off_parent=pp.get(k, np.nan), dP_off=off[k], dP_on=on.get(k, np.nan), source_table="tables/paired_comparisons_indep.tsv (parsed d_off_per_pair)"))
    # ---- summary rows
    for vid, r in v1.iterrows():
        rows.append(dict(level="summary", variant_id=vid, parent_id=r.parent_id, mutations=r.mutations, role=r.role, family=r.family, n_pairs=r.n_pairs, n_families=r.n_families,
                         d_off_median=r.d_off_median, d_median_af2=r.d_median_af2, d_median_boltz2=r.d_median_boltz2, ci95_lo=r.ci95_lo, ci95_hi=r.ci95_hi, frac_pairs_positive=r.frac_pairs_positive,
                         parent_noise_floor=r.parent_noise_floor, prereg_threshold=r.prereg_threshold, single_site_ceiling=r.single_site_ceiling,
                         reached_formal_improvement=bool(str(r.verdict_prereg).startswith("improve")) if isinstance(r.verdict_prereg, str) else False,
                         verdict_prereg=r.verdict_prereg, verdict_paired_exploratory_A6=r.verdict_paired_exploratory,
                         neutral_binding_kept_human_A9=r.neutral_support_ok_human, af2_h_worst_variant=r.af2_h_worst_variant, af2_h_worst_parent=r.af2_h_worst_parent,
                         boltz_h_median_delta=r.boltz_h_median_delta, boltz_m_median_delta_SEPARATE_not_in_A9=r.boltz_m_median_delta_warning, fold_rmsd_A=r.fold_rmsd_A, fold_ok=r.fold_ok,
                         prep_sign_flip_rate=r.prep_sign_flip_rate, variant_class_v3=r.variant_class_v3, variant_P_off_median_main=r.variant_P_off_median_main, parent_class_v3=r.parent_class_v3,
                         parent_P_off_median_main=r.parent_P_off_median_main, novelty_level_variant=r.novelty_level_variant,
                         source_table="tables/paired_comparisons_v1.tsv (merge of d36 VERDICT rows + indep rows)"))
    out = pd.DataFrame(rows)
    out["variant_sort"] = out.variant_id; out["lv"] = out.level.map({"summary": 0, "pair": 1})
    out = out.sort_values(["variant_sort", "lv"]).drop(columns=["variant_sort", "lv"])
    out["input_sha256_d36"] = sha(f"{PROJ}/tables/paired_comparisons_d36.tsv"); out["input_sha256_indep"] = sha(f"{PROJ}/tables/paired_comparisons_indep.tsv"); out["input_sha256_v1"] = sha(f"{PROJ}/tables/paired_comparisons_v1.tsv")
    tmp = a.out + ".tmp"; out.to_csv(tmp, sep="\t", index=False); os.replace(tmp, a.out)
    s = out[out.level == "summary"]
    print(len(out), "rows;", len(s), "variants;", int((out.level == "pair").sum()), "pair rows; formal improvements:", int(s.reached_formal_improvement.sum()))


if __name__ == "__main__":
    main()
