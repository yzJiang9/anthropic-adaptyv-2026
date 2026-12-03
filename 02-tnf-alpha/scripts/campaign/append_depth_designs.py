#!/usr/bin/env python
"""Append 'depth' designs to research set v2: extra members of ONE well-supported lineage, so that the final pick (at most 3 per root) can choose among several sequences of the lineage
that is both the strongest in AF2 and the only one with a structurally moderate (novelty level 3) fold.  Rule (declared before any evidence for the new designs existed): the
--n highest worst-model AF2 human ipSAE among G2-passing members of --root that are not yet in the set (ties: lower mean iPAE).
usage: append_depth_designs.py --root tnf_d36de8bb58d8 --n 6 --label X_depth_d36
Updates tables/research_set_v2.tsv, work/research_set_v2.txt and writes work/rs2_depth_designs.tsv (design_id, sequence, epitope_id) for the NEW designs only.
"""
import argparse
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--n", type=int, default=6); ap.add_argument("--label", required=True); ap.add_argument("--out", default=f"{PROJ}/work/rs2_depth_designs.tsv")
    a = ap.parse_args()
    u = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0)
    rs2 = pd.read_csv(f"{PROJ}/tables/research_set_v2.tsv", sep="\t", index_col=0)
    c = u[(u.root_id == a.root) & (u.af2_h_n_models == 2) & (u.af2_h_ipsae_min >= 0.65) & (u.af2_h_ipae_mean <= 7) & ~u.index.isin(rs2.index)]
    c = c.sort_values(["af2_h_ipsae_min", "af2_h_ipae_mean"], ascending=[False, True]).head(a.n)
    new = c.assign(group=a.label)
    pd.concat([rs2, new]).to_csv(f"{PROJ}/tables/research_set_v2.tsv", sep="\t")
    with open(f"{PROJ}/work/research_set_v2.txt", "a") as fh: fh.write("\n".join(new.index) + "\n")
    new[["sequence", "epitope_id"]].reset_index().to_csv(a.out, sep="\t", index=False)
    print(f"appended {len(new)} designs of {a.root}: {list(new.index)}; research set v2 now {len(rs2) + len(new)} designs")


if __name__ == "__main__":
    main()
