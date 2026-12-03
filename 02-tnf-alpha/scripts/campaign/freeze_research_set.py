#!/usr/bin/env python
"""Freeze the research candidate set (review item 9.2): 12-20+ designs covering several independent backbones, direct-generation parents first.
R1 = every directly generated BoltzGen design whose two AF2 human models are both >= 0.60 with mean interface PAE <= 8;
R2 = representatives of redesign lineages: AF2 human joint strong (both models >= 0.65, mean iPAE <= 7) and Boltz-2 mouse median >= 0.40, at most 3 per root lineage,
     pairwise global identity < 0.85 to anything already picked. Ranking inside R2 uses the WORST AF2 human model plus half the Boltz mouse median (never a single best run).
Writes tables/research_set_v1.tsv and work/research_set_v1.txt. The set is a work list for deeper checks, NOT a submission ranking.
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
    ap = argparse.ArgumentParser(); ap.add_argument("--n-r2", type=int, default=9); ap.add_argument("--cap-per-root", type=int, default=3); a = ap.parse_args()
    t = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0)
    al = Align.PairwiseAligner(); al.substitution_matrix = substitution_matrices.load("BLOSUM62"); al.open_gap_score, al.extend_gap_score, al.mode = -10, -0.5, "global"
    r1 = t[(t.generator == "boltzgen") & (t.af2_h_ipsae_min >= 0.60) & (t.af2_h_ipae_mean <= 8)].copy(); r1["group"] = "R1_direct"
    picked = list(r1.index); seqs = {d: t.at[d, "sequence"] for d in picked}
    c = t[(t.generator != "boltzgen") & t.af2_h_joint_strong & (t.boltz_m_ipsae_median >= 0.40)].copy()
    c["score"] = c.af2_h_ipsae_min + 0.5 * c.boltz_m_ipsae_median
    c = c.sort_values("score", ascending=False); per = {}; r2 = []
    for d, r in c.iterrows():
        if per.get(r.root_id, 0) >= a.cap_per_root: continue
        if any(ident(al, r.sequence, seqs[p]) >= 0.85 for p in picked): continue
        picked.append(d); seqs[d] = r.sequence; per[r.root_id] = per.get(r.root_id, 0) + 1; r2.append(d)
        if len(r2) >= a.n_r2: break
    r2 = t.loc[r2].copy(); r2["group"] = "R2_lineage_rep"
    out = pd.concat([r1, r2]); out.to_csv(f"{PROJ}/tables/research_set_v1.tsv", sep="\t")
    open(f"{PROJ}/work/research_set_v1.txt", "w").write("\n".join(out.index) + "\n")
    print(len(out), "designs:", out.group.value_counts().to_dict(), "| roots:", out.root_id.nunique())
    print(out[["group", "spec_name", "root_id", "af2_h_ipsae_min", "af2_m_ipsae_min", "boltz_h_ipsae_median", "boltz_m_ipsae_median"]].round(2).to_string())

if __name__ == "__main__":
    main()
