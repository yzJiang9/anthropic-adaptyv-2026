#!/usr/bin/env python
"""Sequence and binder-pose diversity of the research set (item 4 of the track definition) so that the final selection can enforce lineage / structure diversity.

Sequence : pairwise GLOBAL identity of all designs (BLOSUM62, gap open -10 / extend -0.5, identity = identical aligned positions / length of the LONGER sequence;
           the same measure as scripts/campaign/final_select.py and cluster_shortlist.py) plus identity over aligned columns.  Clusters at >= 90 / 70 / 50 % identity,
           single linkage (connected components, as cluster_shortlist.py) and complete linkage (every pair of a cluster passes).
Pose     : binder CA coordinates of the best AF2 human complex (higher ipSAE of model 1/2, fused_template, seed 0; binder chain Z).  For every pair of designs the TARGETS
           (TNF chains A, B, C, residues 9-157; the flexible N-terminus 1-8 is excluded) are superposed on each other under the three cyclic chain relabellings of the homotrimer
           (A->B->C->A etc.; only proper rotations are symmetry operations) exactly as in scripts/pilot/trimer_metrics.c3_aligned_binder_rmsd / c3_pose_rmsd, and the binders are then compared
           in the common frame WITHOUT further fitting.  Because the designs differ in length and sequence, CA atoms are paired by the optimal one-to-one assignment
           (Hungarian algorithm on squared CA-CA distances; min(n1, n2) pairs), 'pose RMSD' = RMS distance of the assigned pairs, minimised over the three relabellings.
           This measures whether two binders occupy the same volume with a similar orientation; it is NOT a fold comparison.  For equal-length pairs of the same lineage
           (same root_id) the order-matched C3 RMSD of trimer_metrics.c3_aligned_binder_rmsd (all target CAs, identical residue order) is reported as well.
           Clusters: average linkage on the pose RMSD matrix, cut at 3 / 4 / 5 / 6 A (descriptive cut-offs, not significance levels).
usage: diversity.py [--ids work/research_set_v1.txt] [--outdir tables]
"""
import argparse
import itertools
import os
import sys

import gemmi
import numpy as np
import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/scripts/pilot")
from common import PROJ, SHORT, best_af2_human, registry, research_ids
import trimer_metrics as tm

CYCLE = ("A", "B", "C")
TARGET_RES = range(9, 158)


def aligner():
    al = Align.PairwiseAligner()
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score, al.extend_gap_score, al.mode = -10, -0.5, "global"
    return al


def identities(al, a, b):
    aln = al.align(a, b)[0]
    n_id = n_col = 0
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        for k in range(e1 - s1):
            n_col += 1
            n_id += a[s1 + k] == b[s2 + k]
    return n_id / max(len(a), len(b)), n_id / max(1, n_col)


def components(S, thr):
    n = len(S)
    comp = list(range(n))

    def find(x):
        while comp[x] != x:
            comp[x] = comp[comp[x]]
            x = comp[x]
        return x
    for i in range(n):
        for j in range(i + 1, n):
            if S[i, j] >= thr:
                comp[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    order = {r: k + 1 for k, r in enumerate(dict.fromkeys(roots))}
    return [order[r] for r in roots]


def load_pose(cif):
    st = gemmi.read_structure(cif)
    m = st[0]
    tgt = {c: tm._ca_by_index(m[c]) for c in CYCLE}
    bind = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in (r.find_atom("CA", "*") for r in m["Z"]) if a is not None])
    return m, tgt, bind


def pair_pose(ti, bi, tj, bj):
    """best (over the 3 cyclic relabellings) assignment RMSD of binder j (in the frame of design i) to binder i"""
    best = None
    for k in range(3):
        P, Q = [], []
        for c in CYCLE:
            mc = CYCLE[(CYCLE.index(c) + k) % 3]
            common = [r for r in TARGET_RES if r in ti[c] and r in tj[mc]]
            P += [tj[mc][r] for r in common]
            Q += [ti[c][r] for r in common]
        R, t = tm.kabsch(np.array(P), np.array(Q))
        bj2 = bj @ R + t
        cost = ((bi[:, None, :] - bj2[None, :, :]) ** 2).sum(-1)
        ri, ci = linear_sum_assignment(cost)
        rmsd = float(np.sqrt(cost[ri, ci].mean()))
        if best is None or rmsd < best["rmsd"]:
            # centroid distance and angle between the first principal axes (helical bundles are elongated)
            def axis(x):
                u, s, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
                return vt[0]
            a1, a2 = axis(bi), axis(bj2)
            ang = float(np.degrees(np.arccos(min(1.0, abs(float(a1 @ a2))))))
            best = dict(rmsd=rmsd, shift=k, centroid=float(np.linalg.norm(bi.mean(0) - bj2.mean(0))), axis_angle=ang, n_pairs=int(len(ri)),
                        frac_within_4A=float((np.sqrt(cost[ri, ci]) <= 4.0).mean()))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=f"{PROJ}/work/research_set_v1.txt")
    ap.add_argument("--outdir", default=f"{PROJ}/tables")
    ap.add_argument("--prefix", default="shortlist_diversity", help="output file prefix: <prefix>_identity.tsv, _pose_rmsd.tsv, _pairs.tsv, _clusters.tsv")
    a = ap.parse_args()
    ids = research_ids(a.ids)
    n = len(ids)
    reg = registry()
    seqs = [reg.at[d, "sequence"] for d in ids]
    uni = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0)
    rs = pd.read_csv(f"{PROJ}/tables/research_set_v1.tsv", sep="\t").set_index("design_id")
    # ---------------- sequence identity
    al = aligner()
    S = np.eye(n)
    S2 = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            s_long, s_alig = identities(al, seqs[i], seqs[j])
            S[i, j] = S[j, i] = s_long
            S2[i, j] = S2[j, i] = s_alig
    # ---------------- pose
    best = best_af2_human(ids)
    poses = [load_pose(best.at[d, "cif_abs"]) for d in ids]
    for d, (m, t, b) in zip(ids, poses):
        assert len(b) == len(reg.at[d, "sequence"]), f"binder CA count mismatch for {d}"
    P = np.zeros((n, n))
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            r = pair_pose(poses[i][1], poses[i][2], poses[j][1], poses[j][2])
            P[i, j] = P[j, i] = r["rmsd"]
            same_root = uni.at[ids[i], "root_id"] == uni.at[ids[j], "root_id"]
            om = np.nan
            if len(seqs[i]) == len(seqs[j]) and (same_root or S[i, j] >= 0.5):
                om = tm.c3_aligned_binder_rmsd(poses[i][0], poses[j][0])["best_rmsd"]
            rows.append(dict(design_a=ids[i], design_b=ids[j], identity_longer=round(S[i, j], 4), identity_aligned_cols=round(S2[i, j], 4), pose_rmsd_assignment_A=round(r["rmsd"], 3),
                             best_c3_shift=r["shift"], centroid_dist_A=round(r["centroid"], 2), axis_angle_deg=round(r["axis_angle"], 1), n_assigned_pairs=r["n_pairs"],
                             frac_pairs_within_4A=round(r["frac_within_4A"], 3), order_matched_c3_rmsd_A=(round(om, 3) if om == om else ""),
                             same_root=("yes" if same_root else "no"), len_a=len(seqs[i]), len_b=len(seqs[j])))
    pairs = pd.DataFrame(rows)
    # ---------------- clustering
    out = pd.DataFrame(dict(design_id=ids))
    out["group"] = [rs.at[d, "group"] for d in ids]
    out["root_id"] = [uni.at[d, "root_id"] for d in ids]
    out["parent_id"] = [uni.at[d, "parent_id"] if isinstance(uni.at[d, "parent_id"], str) else "" for d in ids]
    out["length"] = [len(s) for s in seqs]
    D_seq = 1 - S
    np.fill_diagonal(D_seq, 0)
    Z_seq = linkage(squareform(D_seq, checks=False), method="complete")
    for thr in (90, 70, 50):
        out[f"seq_cl{thr}_single"] = [f"S{thr}.{k}" for k in components(S, thr / 100)]
        out[f"seq_cl{thr}_complete"] = [f"C{thr}.{k}" for k in fcluster(Z_seq, t=1 - thr / 100, criterion="distance")]
    Z_pose = linkage(squareform(P, checks=False), method="average")
    for cut in (3, 4, 5, 6):
        out[f"pose_cl{cut}A"] = [f"P{cut}.{k}" for k in fcluster(Z_pose, t=cut, criterion="distance")]
    off = ~np.eye(n, dtype=bool)
    nn_s = [ids[int(np.argmax(np.where(off[i], S[i], -1)))] for i in range(n)]
    nn_p = [ids[int(np.argmin(np.where(off[i], P[i], 1e9)))] for i in range(n)]
    out["nearest_by_identity"] = nn_s
    out["max_identity_to_other"] = [round(float(np.max(np.where(off[i], S[i], -1))), 3) for i in range(n)]
    out["nearest_by_pose"] = nn_p
    out["min_pose_rmsd_to_other_A"] = [round(float(np.min(np.where(off[i], P[i], 1e9))), 2) for i in range(n)]
    out["n_others_pose_le4A"] = [int(((P[i] <= 4.0) & off[i]).sum()) for i in range(n)]
    out["groove_pair_best_af2"] = [best.at[d, "groove_pair"] for d in ids]
    out["best_af2_model"] = [int(best.at[d, "model_k"]) for d in ids]
    os.makedirs(a.outdir, exist_ok=True)

    def write(df, name, index=False):
        p = os.path.join(a.outdir, name)
        tmp = p + f".tmp{os.getpid()}"
        df.to_csv(tmp, sep="\t", index=index)
        os.replace(tmp, p)
        return p
    write(pd.DataFrame(np.round(S, 4), index=ids, columns=ids).rename_axis("design_id").reset_index(), f"{a.prefix}_identity.tsv")
    write(pd.DataFrame(np.round(P, 3), index=ids, columns=ids).rename_axis("design_id").reset_index(), f"{a.prefix}_pose_rmsd.tsv")
    write(pairs, f"{a.prefix}_pairs.tsv")
    write(out, f"{a.prefix}_clusters.tsv")
    iu = np.triu_indices(n, 1)
    print(f"{n} designs; identity (longer seq): median {np.median(S[iu]):.2f}, max {S[iu].max():.2f}; pairs >= 0.9: {(S[iu] >= .9).sum()}, >= 0.7: {(S[iu] >= .7).sum()}, >= 0.5: {(S[iu] >= .5).sum()}")
    print("sequence clusters (single linkage / complete linkage): " + "; ".join(
        f"{t}%: {out[f'seq_cl{t}_single'].nunique()} / {out[f'seq_cl{t}_complete'].nunique()}" for t in (90, 70, 50)))
    print(f"pose RMSD (assignment, C3-aware): median {np.median(P[iu]):.2f} A, min {P[iu].min():.2f}, max {P[iu].max():.2f}; pose clusters: " + "; ".join(f"{c} A: {out[f'pose_cl{c}A'].nunique()}" for c in (3, 4, 5, 6)))
    print(out[["design_id", "group", "root_id", "seq_cl70_single", "seq_cl50_single", "pose_cl4A", "pose_cl6A", "nearest_by_identity", "max_identity_to_other", "min_pose_rmsd_to_other_A"]].to_string(index=False))


if __name__ == "__main__":
    main()
