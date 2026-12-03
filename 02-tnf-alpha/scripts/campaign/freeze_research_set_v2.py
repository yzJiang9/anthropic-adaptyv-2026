#!/usr/bin/env python
"""Freeze research set v2 = research set v1 (22 designs, unchanged) + every other design that passes the AF2 human gate G2 of selection_rules_v1
(both AF2 human models ipSAE >= 0.65, mean interface PAE <= 7), so that the final selection draws from ALL gate-eligible designs and not only from the
set frozen before the external review.
Inclusion rule (declared before any of the new evidence existed): rank the extra G2-passing designs by worst-model AF2 human ipSAE (ties: lower mean iPAE),
take at most --cap-per-root (default 8) per root lineage and only designs whose global identity to every design already in the set is < 0.90, at most --max-new in total.
(8 per root leaves room for later-gate failures; the selection rules themselves still allow at most 3 per root in the final list.)
Writes tables/research_set_v2.tsv, work/research_set_v2.txt, work/rs2_extra_designs.tsv (design_id, sequence, epitope_id; the NEW designs only).
usage: freeze_research_set_v2.py [--cap-per-root 8] [--max-new 40]
"""
import argparse
import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"


def ident(al, a, b):
    aln = al.align(a, b)[0]
    n = sum(1 for (s1, e1), (s2, e2) in zip(*aln.aligned) for k in range(e1 - s1) if a[s1 + k] == b[s2 + k])
    return n / max(len(a), len(b))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cap-per-root", type=int, default=8); ap.add_argument("--max-new", type=int, default=40); a = ap.parse_args()
    t = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0)
    rs1 = pd.read_csv(f"{PROJ}/tables/research_set_v1.tsv", sep="\t", index_col=0)
    al = Align.PairwiseAligner(); al.substitution_matrix = substitution_matrices.load("BLOSUM62"); al.open_gap_score, al.extend_gap_score, al.mode = -10, -0.5, "global"
    g2 = t[(t.af2_h_n_models == 2) & (t.af2_h_ipsae_min >= 0.65) & (t.af2_h_ipae_mean <= 7) & ~t.index.isin(rs1.index)].copy()
    g2 = g2.sort_values(["af2_h_ipsae_min", "af2_h_ipae_mean"], ascending=[False, True])
    picked = list(rs1.index); seqs = {d: t.at[d, "sequence"] for d in picked}
    per = {}
    for d in picked: per[t.at[d, "root_id"]] = per.get(t.at[d, "root_id"], 0) + 1
    new, skipped = [], {"root_cap": 0, "identity>=0.90": 0}
    for d, r in g2.iterrows():
        if len(new) >= a.max_new: break
        if per.get(r.root_id, 0) >= a.cap_per_root: skipped["root_cap"] += 1; continue
        if any(ident(al, r.sequence, seqs[p]) >= 0.90 for p in picked): skipped["identity>=0.90"] += 1; continue
        picked.append(d); seqs[d] = r.sequence; per[r.root_id] = per.get(r.root_id, 0) + 1; new.append(d)
    out = pd.concat([rs1.assign(group=rs1.group), t.loc[new].assign(group="X_extra_g2_pass")])
    out.to_csv(f"{PROJ}/tables/research_set_v2.tsv", sep="\t")
    open(f"{PROJ}/work/research_set_v2.txt", "w").write("\n".join(out.index) + "\n")
    x = t.loc[new][["sequence", "epitope_id"]].reset_index()
    x.to_csv(f"{PROJ}/work/rs2_extra_designs.tsv", sep="\t", index=False)
    print(f"research set v2: {len(out)} designs = {len(rs1)} (v1) + {len(new)} new; G2-passing candidates considered {len(g2)}; skipped {skipped}")
    print("new designs per root:", pd.Series([t.at[d, 'root_id'] for d in new]).value_counts().to_dict())
    print("new designs by generator:", t.loc[new].generator.value_counts().to_dict())


if __name__ == "__main__":
    main()
