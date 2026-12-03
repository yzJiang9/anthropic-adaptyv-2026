#!/usr/bin/env python
"""Round next_round_20261010: the FULL, uncapped candidate pool table (all 142 pool designs of the published build) with within-family ranks, the displayed flags of the published
capped lists (<= 3 rows per family) and an explicit reason for every eligible design that the cap hides.  Read-only on the published build; nothing is re-scored or re-ranked here
(P_rank_uncapped / X_rank_uncapped come from scripts/campaign/final_select_v4.py via tables/final_selection_v4_sidebyside.tsv, the single published source).
usage: build_pool_uncapped.py [--out reports/next_round_20261010/candidate_pool_uncapped.tsv]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
KEEP = ["design_id", "family_root_id", "family_n_eligible_candidates", "v4_status", "v4_role", "ph_class", "ph_class_cut_free_target", "ph_class_apo_free_target", "ph_protocol_sensitive",
        "ph_label_requires_rebuilt_prep", "ph_n_main", "ph_P_off_q25_main", "ph_order_quantity", "gates_complete_tier", "G1_sequence", "G2_af2_human", "G3_boltz_human_seeds", "G4_pose_human",
        "G5_af2_seed_replicate", "G6_structure_quality_Qmain", "G7_developability", "G8_novelty", "gates_failed", "gates_pending", "human_support_min_af2worst_boltzmedian",
        "score_mouse_structure_compat_UNVALIDATED", "novelty_level_blog", "novelty_struct_level", "P_rank_uncapped", "P_displayed", "X_rank_uncapped", "X_displayed"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{PROJ}/reports/next_round_20261010/candidate_pool_uncapped.tsv"); a = ap.parse_args()
    s = pd.read_csv(f"{PROJ}/tables/final_selection_v4_sidebyside.tsv", sep="\t", low_memory=False)
    pj = json.load(open(f"{PROJ}/tables/PUBLISHED.json"))
    t = s[[c for c in KEEP if c in s.columns]].copy()
    for lst, col in (("P", "P_rank_uncapped"), ("X", "X_rank_uncapped")):
        el = t[t[col].notna()].copy()
        el[f"{lst}_within_family_rank"] = el.groupby("family_root_id")[col].rank(method="first").astype(int)
        t = t.merge(el[["design_id", f"{lst}_within_family_rank"]], on="design_id", how="left")
        disp = t[t[f"{lst}_displayed"] == True].sort_values(col)                        # noqa: E712
        why = []
        for r in t.itertuples():
            rk = getattr(r, col)
            if pd.isna(rk):
                why.append("not eligible for this list (" + str(r.v4_status) + (": " + str(r.v4_role) if isinstance(r.v4_role, str) else "") + ")")
            elif getattr(r, f"{lst}_displayed") is True or str(getattr(r, f"{lst}_displayed")) == "True":
                why.append("displayed")
            else:
                same = disp[(disp.family_root_id == r.family_root_id) & (disp[col] < rk)].design_id.tolist()
                k = int(getattr(r, f"{lst}_within_family_rank"))
                why.append(f"hidden by the per-family display cap: within-family rank {k}; the {len(same)} displayed slot(s) of family {r.family_root_id} are held by higher-ranked "
                           f"{', '.join(same)}; the cap is a display rule, not evidence of inferiority (ordering quantity differences are compared against the paired noise floor in paired_comparisons.tsv)")
        t[f"{lst}_display_reason"] = why
    t["published_build_id"] = pj["build_id"]
    t = t.sort_values(["P_rank_uncapped", "X_rank_uncapped"], na_position="last")
    tmp = a.out + ".tmp"; t.to_csv(tmp, sep="\t", index=False); os.replace(tmp, a.out)
    e = t[t.P_rank_uncapped.notna()]
    print(len(t), "pool designs;", len(e), "eligible;", int((e.P_displayed.astype(str) == "True").sum()), "displayed in P;", int((e.P_displayed.astype(str) != "True").sum()), "hidden by cap; build", pj["build_id"])


if __name__ == "__main__":
    main()
