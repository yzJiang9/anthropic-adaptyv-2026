#!/usr/bin/env python
"""Sequence and fold clustering of a design list (default: research set) to enforce lineage/structure diversity in the final selection (review item 6 / 9.2).
Sequence: global BLOSUM62 identity (over the longer sequence), clusters = connected components at >=70% identity. Fold: US-align TM-score of the binder chains extracted from the best
AF2 human complex (TM normalised by the shorter chain), clusters = average-linkage at TM >= 0.75 (two helical bundles of similar size routinely reach TM 0.4-0.6, so a cut-off of 0.55 puts every design in one cluster; 0.75 is a project choice, not a significance level). Column 'cluster' = fold cluster (used by final_select.py for the per-cluster cap); 'site_cluster_jaccard05' is reported only (it is one cluster for the whole research set). Writes tables/shortlist_structure_clusters.tsv and tables/shortlist_cluster_matrices.npz.
usage: cluster_shortlist.py [--ids work/research_set_v1.txt]
"""
import argparse, glob, os, subprocess, sys, tempfile
import numpy as np, pandas as pd, gemmi
from Bio import Align
from Bio.Align import substitution_matrices
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
USALIGN = "/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/USalign"

def ident(al, a, b):
    aln = al.align(a, b)[0]
    return sum(1 for (s1, e1), (s2, e2) in zip(*aln.aligned) for k in range(e1 - s1) if a[s1 + k] == b[s2 + k]) / max(len(a), len(b))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ids", default=f"{PROJ}/work/research_set_v1.txt"); a = ap.parse_args()
    ids = open(a.ids).read().split(); n = len(ids)
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).fillna("").set_index("design_id")
    al = Align.PairwiseAligner(); al.substitution_matrix = substitution_matrices.load("BLOSUM62"); al.open_gap_score, al.extend_gap_score, al.mode = -10, -0.5, "global"
    S = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n): S[i, j] = S[j, i] = ident(al, reg.at[ids[i], "sequence"], reg.at[ids[j], "sequence"])
    per = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(f"{PROJ}/tables/af2mm_af2_*.tsv")) if "agg" not in f and "cal" not in f and "neg1" not in f], ignore_index=True)
    per = per[(per.species == "human") & (per["mode"] == "fused_template") & (per.seed == 0)].sort_values("ipsae_binder_to_target", ascending=False).drop_duplicates("design_id").set_index("design_id")
    tmp = tempfile.mkdtemp(dir=f"{PROJ}/work"); pdbs = []
    for d in ids:
        c = per.cif[d]; c = c if str(c).startswith("/") else f"{PROJ}/{c}"
        st = gemmi.read_structure(c); st.setup_entities(); m = st[0]
        for ch in [x.name for x in m]:
            if ch != "Z": m.remove_chain(ch)
        p = f"{tmp}/{d}.pdb"; st.write_pdb(p); pdbs.append(p)
    TM = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            out = subprocess.run([USALIGN, pdbs[i], pdbs[j], "-outfmt", "2"], capture_output=True, text=True).stdout.strip().splitlines()
            f = [l for l in out if not l.startswith("#")][0].split("\t")
            TM[i, j] = TM[j, i] = max(float(f[2]), float(f[3]))               # TM1/TM2 normalised by chain 1 / chain 2; the larger = normalised by the SHORTER chain
    # sequence clusters (>=70%): connected components
    comp = list(range(n))
    def find(x):
        while comp[x] != x: comp[x] = comp[comp[x]]; x = comp[x]
        return x
    for i in range(n):
        for j in range(i + 1, n):
            if S[i, j] >= 0.70: comp[find(i)] = find(j)
    seqc = [find(i) for i in range(n)]
    fold = fcluster(linkage(squareform(1 - TM, checks=False), method="average"), t=1 - 0.75, criterion="distance")
    # binding-site clusters: contact fingerprint = set of TNF residue numbers (mature numbering, any protomer) within 4.5 A of the binder in the best AF2 human complex; Jaccard, average linkage, cut at 0.5.
    # (The three grooves are symmetry-equivalent, so residue numbers identify the site; all designs are helical bundles by construction, so fold similarity alone cannot separate them.)
    fps = []
    for d in ids:
        c = per.cif[d]; c = c if str(c).startswith("/") else f"{PROJ}/{c}"
        st = gemmi.read_structure(c); st.setup_entities(); m = st[0]; ns = gemmi.NeighborSearch(m, st.cell, 6).populate(); fp = set()
        for r in m["Z"]:
            for at in r:
                for mk in ns.find_atoms(at.pos, "\0", radius=4.5):
                    cra = mk.to_cra(m)
                    if cra.chain.name != "Z": fp.add(int(cra.residue.seqid.num))
        fps.append(fp)
    J = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n): J[i, j] = J[j, i] = len(fps[i] & fps[j]) / max(1, len(fps[i] | fps[j]))
    site = fcluster(linkage(squareform(1 - J, checks=False), method="average"), t=1 - 0.5, criterion="distance")
    df = pd.DataFrame(dict(design_id=ids, seq_cluster70=[f"S{x}" for x in pd.factorize(pd.Series(seqc))[0] + 1], cluster=[f"F{x}" for x in fold], site_cluster_jaccard05=[f"B{x}" for x in site], n_contact_res=[len(f) for f in fps]))
    df.to_csv(f"{PROJ}/tables/shortlist_structure_clusters.tsv", sep="\t", index=False)
    np.savez(f"{PROJ}/tables/shortlist_cluster_matrices.npz", ids=np.array(ids), seq_identity=S, tm_score=TM, site_jaccard=J)
    print(f"{n} designs: sequence clusters (>=70% id) {df.seq_cluster70.nunique()}, fold clusters (TM>=0.75) {df.cluster.nunique()}, binding-site clusters (Jaccard>=0.5) {df.site_cluster_jaccard05.nunique()}; median off-diagonal TM {np.median(TM[np.triu_indices(n,1)]):.2f}, median site Jaccard {np.median(J[np.triu_indices(n,1)]):.2f}")
    print(df.groupby("cluster").design_id.apply(lambda x: ",".join(i[4:10] for i in x)).to_string())

if __name__ == "__main__":
    main()
