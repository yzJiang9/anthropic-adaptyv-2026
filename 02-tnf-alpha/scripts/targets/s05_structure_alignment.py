#!/usr/bin/env python
"""Step 5: structure-based alignment of the human (1TNF-derived) and mouse (2TNF-derived) trimers.

Inputs : targets/prepared/human_trimer.cif, targets/prepared/mouse_trimer.cif (mature numbering), targets/human_mouse_alignment_table.tsv
Outputs: targets/structure_alignment/
  protomer_superposition.tsv   3x3 human chain x mouse chain superpositions on the SEQUENCE-aligned CA pairs (biotite.structure.superimpose)
  trimer_superposition.tsv     all 6 chain permutations; RMSD/n atoms for the whole trimer; selected permutation
  structure_based_alignment.tsv  one row per human residue: sequence partner, structure-based partner, CA-CA distances, agreement
  gap_placement_comparison.tsv  structural score of each alternative placement of the single mouse gap (human 69-75 unpaired)
  structure_alignment_summary.json  headline numbers (n atoms, RMSD per protomer / trimer for both correspondences), disagreement ranges
  mouse_trimer_on_human.pdb    mouse design-target coordinates rigidly superposed on the human trimer (frame of human_trimer.cif)

Two correspondences are compared:
  (1) sequence-based : pairs of the BLOSUM62 global alignment (s02), restricted to residues modelled in BOTH structures;
  (2) structure-based: an OWN implementation (NOT the TM-align program; TM-align is not installed here) of a TM-align-like iterative dynamic-
      programming alignment: score(i,j) = 1/(1+(d_ij/d0)^2) on the superposed CA atoms, d0 = 1.24 (L-15)^(1/3) - 1.8, gap-open penalty -0.6,
      no extension penalty, free end gaps, re-superposition on pairs closer than 4 A, iterated to convergence, started from (1).
The 'TM-score-like' value reported is the sum of 1/(1+(d/d0)^2) over the structure-based pairs divided by the length of the shorter
chain; it is NOT validated against TM-align and is only a rough similarity indicator.
"""
import itertools
import json
import sys
from pathlib import Path

import biotite.structure as struc
import gemmi
import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).parent))
from common import OFFICIAL, PREP, SA, T, THREE2ONE, kabsch, polymer_entity, ranges, read_tsv, utc_now, write_tsv  # noqa: E402

CHAINS = ("A", "B", "C")
GAP_OPEN = -0.6
DCUT = 4.0


def load_ca(path):
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    out = {}
    names = {}
    for ch in st[0]:
        out[ch.name] = {}
        for r in ch.get_polymer():
            out[ch.name][int(r.label_seq)] = np.array([r["CA"][0].pos.x, r["CA"][0].pos.y, r["CA"][0].pos.z])
            names[int(r.label_seq)] = r.name
    return st, out, names


def biotite_ca(coords):
    arr = struc.AtomArray(len(coords))
    arr.coord = np.array(coords, dtype=np.float32)
    arr.atom_name = np.array(["CA"] * len(coords))
    arr.element = np.array(["C"] * len(coords))
    return arr


def sup(P, Q):
    """superimpose P (mobile) onto Q (fixed) with biotite; returns (rmsd, rotation R, translation t) with Q ~ P @ R.T + t"""
    fixed, mobile = biotite_ca(Q), biotite_ca(P)
    fitted, tf = struc.superimpose(fixed, mobile)
    rm = float(struc.rmsd(fixed, fitted))
    R, t, rm2 = kabsch(P, Q)           # independent check of biotite's result
    assert abs(rm - rm2) < 5e-3, (rm, rm2)
    return rm, R, t


def nw_free_end(S, gap_open):
    """Gotoh DP maximising sum of S over aligned pairs; gap opening penalty only (extension free); free end gaps. returns list of (i,j)."""
    n, m = S.shape
    NEG = -1e18
    M = np.full((n + 1, m + 1), NEG)
    X = np.full((n + 1, m + 1), NEG)   # i aligned to gap (consumes a residue of a)
    Y = np.full((n + 1, m + 1), NEG)   # j aligned to gap
    M[0, 0] = 0.0
    for i in range(1, n + 1):
        X[i, 0] = 0.0                  # free leading gap in b
    for j in range(1, m + 1):
        Y[0, j] = 0.0
    tb = {}
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cand = [(M[i - 1, j - 1], "M"), (X[i - 1, j - 1], "X"), (Y[i - 1, j - 1], "Y")]
            best, arg = max(cand)
            M[i, j] = best + S[i - 1, j - 1]
            tb[("M", i, j)] = arg
            c = [(M[i - 1, j] + gap_open, "M"), (X[i - 1, j], "X"), (Y[i - 1, j] + gap_open, "Y")]
            best, arg = max(c)
            X[i, j] = best
            tb[("X", i, j)] = arg
            c = [(M[i, j - 1] + gap_open, "M"), (Y[i, j - 1], "Y"), (X[i, j - 1] + gap_open, "X")]
            best, arg = max(c)
            Y[i, j] = best
            tb[("Y", i, j)] = arg
    # free trailing gaps: best over last row / column of any state
    ends = [(M[n, m], "M", n, m), (X[n, m], "X", n, m), (Y[n, m], "Y", n, m)]
    for j in range(m + 1):
        ends.append((M[n, j], "M", n, j)); ends.append((X[n, j], "X", n, j)); ends.append((Y[n, j], "Y", n, j))
    for i in range(n + 1):
        ends.append((M[i, m], "M", i, m)); ends.append((X[i, m], "X", i, m)); ends.append((Y[i, m], "Y", i, m))
    score, state, i, j = max(ends, key=lambda e: e[0])
    pairs = []
    while i > 0 and j > 0:
        if state == "M":
            pairs.append((i - 1, j - 1))
            prev = tb[("M", i, j)]
            i, j, state = i - 1, j - 1, prev
        elif state == "X":
            prev = tb[("X", i, j)]
            i, state = i - 1, prev
        else:
            prev = tb[("Y", i, j)]
            j, state = j - 1, prev
    return pairs[::-1], float(score)


def struct_alignment(Pa, Pb, R0, t0, d0, iters=40):
    """TM-align-like DP; Pa mobile (n,3), Pb fixed (m,3); (R0,t0) initial superposition Pa->Pb. returns pairs, R, t, n_iter"""
    R, t = R0, t0
    prev = None
    for it in range(iters):
        A = Pa @ R.T + t
        D = cdist(A, Pb)
        S = 1.0 / (1.0 + (D / d0) ** 2)
        pairs, _ = nw_free_end(S, GAP_OPEN)
        if pairs == prev:
            break
        prev = pairs
        close = [(i, j) for i, j in pairs if D[i, j] < DCUT]
        use = close if len(close) >= 6 else pairs
        R, t, _ = kabsch(Pa[[i for i, _ in use]], Pb[[j for _, j in use]])
    return pairs, R, t, it + 1


def main():
    SA.mkdir(parents=True, exist_ok=True)
    sth, ca_h, names_h = load_ca(PREP / "human_trimer.cif")
    stm, ca_m, names_m = load_ca(PREP / "mouse_trimer.cif")
    assert list(ca_h) == list(CHAINS) and list(ca_m) == list(CHAINS)
    aln = read_tsv(T / "human_mouse_alignment_table.tsv")
    seq_pairs = [(int(r["human_mature"]), int(r["mouse_mature"])) for r in aln if r["human_mature"] and r["mouse_mature"]]
    seq_h2m = dict(seq_pairs)
    seq_m2h = {m: h for h, m in seq_pairs}
    # pairs usable for superposition: modelled in both (chain A decides; all chains have identical residue sets here)
    for c in CHAINS:
        assert set(ca_h[c]) == set(ca_h["A"]) and set(ca_m[c]) == set(ca_m["A"])
    usable = [(h, m) for h, m in seq_pairs if h in ca_h["A"] and m in ca_m["A"]]

    # ---------------- (1) sequence-based: protomer 3x3 and trimer permutations
    prot_rows = []
    for hc, mc in itertools.product(CHAINS, CHAINS):
        P = np.array([ca_h[hc][h] for h, m in usable])
        Q = np.array([ca_m[mc][m] for h, m in usable])
        rm, R, t = sup(P, Q)
        prot_rows.append(dict(human_chain=hc, mouse_chain=mc, n_CA=len(usable), rmsd_CA=rm, correspondence="sequence-based (BLOSUM62 global alignment)"))
    write_tsv(SA / "protomer_superposition.tsv", prot_rows, ["human_chain", "mouse_chain", "n_CA", "rmsd_CA", "correspondence"])

    perm_rows = []
    best = None
    for perm in itertools.permutations(CHAINS):
        P = np.vstack([[ca_h[hc][h] for h, m in usable] for hc in CHAINS])
        Q = np.vstack([[ca_m[mc][m] for h, m in usable] for mc in perm])
        rm, R, t = sup(P, Q)
        per_chain = []
        for hc, mc in zip(CHAINS, perm):
            Pc = np.array([ca_h[hc][h] for h, m in usable]) @ R.T + t
            Qc = np.array([ca_m[mc][m] for h, m in usable])
            per_chain.append(float(np.sqrt(((Pc - Qc) ** 2).sum(1).mean())))
        cyc = perm in (("A", "B", "C"), ("B", "C", "A"), ("C", "A", "B"))
        perm_rows.append(dict(mapping="human->mouse " + ",".join(f"{h}->{m}" for h, m in zip(CHAINS, perm)), cyclic_permutation=cyc,
                              n_CA=len(P), rmsd_CA_trimer=rm, rmsd_chain1=per_chain[0], rmsd_chain2=per_chain[1], rmsd_chain3=per_chain[2], selected=False))
        if best is None or rm < best[0]:
            best = (rm, perm, R, t)
    sel_perm = best[1]
    for r in perm_rows:
        r["selected"] = (r["mapping"] == "human->mouse " + ",".join(f"{h}->{m}" for h, m in zip(CHAINS, sel_perm)))
    write_tsv(SA / "trimer_superposition.tsv", perm_rows, ["mapping", "cyclic_permutation", "n_CA", "rmsd_CA_trimer", "rmsd_chain1", "rmsd_chain2", "rmsd_chain3", "selected"])
    chain_map = dict(zip(CHAINS, sel_perm))      # human chain -> mouse chain
    # superposition on protomer A (its mapped mouse chain) for the DP starting point
    hA, mA = "A", chain_map["A"]
    resid_h = sorted(ca_h[hA])
    resid_m = sorted(ca_m[mA])
    Pa = np.array([ca_h[hA][r] for r in resid_h])
    Pb = np.array([ca_m[mA][r] for r in resid_m])
    P0 = np.array([ca_h[hA][h] for h, m in usable])
    Q0 = np.array([ca_m[mA][m] for h, m in usable])
    rm0, R0, t0 = sup(P0, Q0)

    # ---------------- (2) structure-based DP
    L = min(len(resid_h), len(resid_m))
    d0 = 1.24 * (L - 15) ** (1.0 / 3.0) - 1.8
    pairs_idx, Rs, ts, n_it = struct_alignment(Pa, Pb, R0, t0, d0)
    A = Pa @ Rs.T + ts
    D = cdist(A, Pb)
    struct_pairs = [(resid_h[i], resid_m[j], float(D[i, j])) for i, j in pairs_idx]
    struct_h2m = {h: m for h, m, d in struct_pairs}
    struct_dist = {h: d for h, m, d in struct_pairs}
    used = [(h, m) for h, m, d in struct_pairs if d < DCUT]
    # final trimer fit on structure-based pairs (all three protomers, selected chain mapping)
    def trimer_fit(pairs):
        P = np.vstack([[ca_h[hc][h] for h, m in pairs] for hc in CHAINS])
        Q = np.vstack([[ca_m[chain_map[hc]][m] for h, m in pairs] for hc in CHAINS])
        rm, R, t = sup(P, Q)
        return rm, R, t, len(P)

    rm_seq_trimer, R_seq, t_seq, n_seq_trimer = trimer_fit(usable)
    rm_str_trimer_all, R_str_all, t_str_all, n_str_all = trimer_fit([(h, m) for h, m, d in struct_pairs])
    rm_str_trimer, R_str, t_str, n_str_trimer = trimer_fit(used)
    tm_like = sum(1.0 / (1.0 + (d / d0) ** 2) for h, m, d in struct_pairs) / L

    def protomer_stats(pairs):
        out = {}
        for hc in CHAINS:
            mc = chain_map[hc]
            P = np.array([ca_h[hc][h] for h, m in pairs])
            Q = np.array([ca_m[mc][m] for h, m in pairs])
            rm, _, _ = sup(P, Q)
            out[f"{hc}->{mc}"] = dict(n_CA=len(pairs), rmsd_CA=rm)
        return out

    # per-pair distances after the trimer fit (mean over the three protomers)
    def pair_dist(h, m, R, t):
        ds = []
        for hc in CHAINS:
            ds.append(float(np.linalg.norm(ca_h[hc][h] @ R.T + t - ca_m[chain_map[hc]][m])))
        return float(np.mean(ds))

    rows = []
    h_all = list(range(1, len(OFFICIAL["human"]) + 1))
    n_agree = n_dis = 0
    dis_res = []
    for h in h_all:
        sp = seq_h2m.get(h)
        stp = struct_h2m.get(h)
        modelled_h = h in ca_h["A"]
        d_seq = pair_dist(h, sp, R_seq, t_seq) if (sp and modelled_h and sp in ca_m["A"]) else None
        d_str = pair_dist(h, stp, R_str, t_str) if (stp and modelled_h) else None
        stp_ok = (stp is not None and d_str is not None and d_str < DCUT)
        if not modelled_h:
            cat = "human residue not modelled"
        elif sp is None:
            cat = "sequence gap (no mouse partner)" if not stp_ok else "sequence gap but structural partner exists"
        elif sp not in ca_m["A"]:
            cat = "mouse partner not modelled"
        else:
            cat = "agree" if (stp_ok and stp == sp) else ("sequence partner only" if not stp_ok else "partners differ")
        if cat == "agree":
            n_agree += 1
        elif cat in ("partners differ", "sequence partner only", "sequence gap but structural partner exists"):
            n_dis += 1
            dis_res.append(h)
        rows.append(dict(human_mature=h, human_aa=OFFICIAL["human"][h - 1], human_modelled=modelled_h, seq_partner_mouse_mature=sp,
                         seq_partner_aa=(OFFICIAL["mouse"][sp - 1] if sp else None), d_CA_seq_pair_A=d_seq,
                         struct_partner_mouse_mature=(stp if stp_ok else None), struct_partner_aa=(OFFICIAL["mouse"][stp - 1] if stp_ok else None),
                         d_CA_struct_pair_A=(d_str if stp_ok else None), category=cat,
                         seq_pair_further_than_3A=(d_seq is not None and d_seq > 3.0)))
    write_tsv(SA / "structure_based_alignment.tsv", rows,
              ["human_mature", "human_aa", "human_modelled", "seq_partner_mouse_mature", "seq_partner_aa", "d_CA_seq_pair_A", "struct_partner_mouse_mature",
               "struct_partner_aa", "d_CA_struct_pair_A", "category", "seq_pair_further_than_3A"])

    # ---------------- alternative placements of the single gap (which human residue has no mouse partner?)
    sumj = json.load(open(T / "human_mouse_alignment_summary.json"))
    b62 = {a["unpaired_human_mature"]: a["score"] for a in sumj["alternative_single_gap_placements_scores"]}
    gap_rows = []
    n_h = len(OFFICIAL["human"])
    for g in range(69, 76):
        pairs_g = [(h, (h if h < g else h - 1)) for h in range(1, n_h + 1) if h != g]
        pairs_g = [(h, m) for h, m in pairs_g if h in ca_h["A"] and m in ca_m["A"]]
        rm_g, R_g, t_g, n_g = trimer_fit(pairs_g)
        win = [(h, m) for h, m in pairs_g if 66 <= h <= 78]
        dwin = [pair_dist(h, m, R_g, t_g) for h, m in win]
        kern = sum(1.0 / (1.0 + (d / d0) ** 2) for d in dwin)
        gap_rows.append(dict(unpaired_human_residue=g, aa=OFFICIAL["human"][g - 1], blosum62_global_alignment_score=b62.get(g), trimer_rmsd_CA_all_pairs=rm_g, n_CA=n_g,
                             window_66_78_mean_dCA=float(np.mean(dwin)), window_66_78_kernel_sum=kern,
                             window_66_78_max_dCA=float(np.max(dwin)), implied_by_2TNF_author_numbering=(g == 73),
                             optimal_sequence=(b62.get(g) == max(b62.values())), selected_by_structure_DP=(g == 72)))
    best_struct = max(gap_rows, key=lambda r: r["window_66_78_kernel_sum"])
    for r in gap_rows:
        r["best_by_window_kernel"] = (r is best_struct)
    write_tsv(SA / "gap_placement_comparison.tsv", gap_rows,
              ["unpaired_human_residue", "aa", "blosum62_global_alignment_score", "trimer_rmsd_CA_all_pairs", "n_CA", "window_66_78_mean_dCA", "window_66_78_max_dCA",
               "window_66_78_kernel_sum", "implied_by_2TNF_author_numbering", "optimal_sequence", "selected_by_structure_DP", "best_by_window_kernel"])

    far = [r["human_mature"] for r in rows if r["seq_pair_further_than_3A"]]
    # explicit comparison of the gap region
    gap_region = {r["human_mature"]: dict(seq=r["seq_partner_mouse_mature"], struct=r["struct_partner_mouse_mature"], d_seq=r["d_CA_seq_pair_A"], d_struct=r["d_CA_struct_pair_A"],
                                          category=r["category"]) for r in rows if 68 <= r["human_mature"] <= 76}
    # author numbering of 2TNF implies the skipped number 73 (human numbering) = human H73 unpaired
    summary = dict(
        generated_utc=utc_now(),
        inputs=dict(human="targets/prepared/human_trimer.cif (1TNF-derived, Asp143 grafted; CA atoms only are used)", mouse="targets/prepared/mouse_trimer.cif (2TNF-derived)"),
        n_modelled_CA_per_protomer=dict(human=len(ca_h["A"]), mouse=len(ca_m["A"])),
        n_sequence_aligned_pairs_both_modelled_per_protomer=len(usable),
        selected_chain_mapping_human_to_mouse=chain_map,
        sequence_based=dict(
            protomer_rmsd_CA={f"{r['human_chain']}-{r['mouse_chain']}": r["rmsd_CA"] for r in prot_rows},
            protomer_rmsd_selected_mapping=protomer_stats(usable), trimer_rmsd_CA=rm_seq_trimer, trimer_n_CA=n_seq_trimer,
            trimer_all_permutations={r["mapping"]: r["rmsd_CA_trimer"] for r in perm_rows}),
        structure_based_own_DP=dict(
            implementation="own TM-align-like DP (not the TM-align program); d0=%.3f A for L=%d; gap open %.1f, no extension; free end gaps; re-fit on pairs < %.1f A; %d iterations" % (d0, L, GAP_OPEN, DCUT, n_it),
            n_pairs_DP=len(struct_pairs), n_pairs_within_cutoff=len(used),
            protomer_rmsd_over_pairs_within_cutoff=protomer_stats(used), trimer_rmsd_CA_pairs_within_cutoff=rm_str_trimer, trimer_n_CA_within_cutoff=n_str_trimer,
            trimer_rmsd_CA_all_DP_pairs=rm_str_trimer_all, trimer_n_CA_all_DP_pairs=n_str_all, tm_score_like=tm_like),
        gap_placement_alternatives={str(r['unpaired_human_residue']): dict(aa=r['aa'], blosum62=r['blosum62_global_alignment_score'], trimer_rmsd=r['trimer_rmsd_CA_all_pairs'], window_mean_dCA=r['window_66_78_mean_dCA'], window_kernel_sum=r['window_66_78_kernel_sum']) for r in gap_rows},
        gap_placement_best_by_window_kernel=best_struct['unpaired_human_residue'],
        comparison=dict(n_pairs_agree=n_agree, n_disagree=len(dis_res), disagreeing_human_residues=ranges(dis_res),
                        sequence_pairs_further_than_3A_after_trimer_fit=ranges(far), n_sequence_pairs_further_than_3A=len(far),
                        gap_region_68_76=gap_region),
    )
    json.dump(summary, open(SA / "structure_alignment_summary.json", "w"), indent=2, default=str)

    # mouse design target superposed on the human frame (inverse of the structure-based trimer transform)
    Rinv = R_str.T
    tinv = -R_str.T @ t_str
    m_st = gemmi.read_structure(str(PREP / "mouse_trimer.cif"))
    tr = gemmi.Transform()
    tr.mat.fromlist(Rinv.tolist())
    tr.vec.fromlist(tinv.tolist())
    m_st[0].transform_pos_and_adp(tr)
    m_st.raw_remarks = ["REMARK 999 MOUSE DESIGN TARGET (mouse_trimer.cif) SUPERPOSED ON THE HUMAN TRIMER FRAME",
                        "REMARK 999 STRUCTURE-BASED CA FIT, MAPPING HUMAN->MOUSE CHAINS: " + ",".join(f"{h}->{m}" for h, m in chain_map.items()),
                        "REMARK 999 CHAIN IDS AND MATURE NUMBERING OF THE MOUSE MODEL ARE UNCHANGED"]
    opt = gemmi.PdbWriteOptions()
    opt.cryst1_record = False
    (SA / "mouse_trimer_on_human.pdb").write_text("".join(l for l in m_st.make_pdb_string(opt).splitlines(keepends=True) if not l.startswith("EXPDTA")))

    print(json.dumps(dict(chain_map=chain_map, n_pairs_per_protomer=len(usable), seq_trimer_rmsd=round(rm_seq_trimer, 3), seq_trimer_n=n_seq_trimer,
                          seq_protomer_selected={k: round(v["rmsd_CA"], 3) for k, v in summary["sequence_based"]["protomer_rmsd_selected_mapping"].items()},
                          struct_trimer_rmsd_within_cutoff=round(rm_str_trimer, 3), struct_n=n_str_trimer, struct_trimer_rmsd_all=round(rm_str_trimer_all, 3),
                          struct_n_all=n_str_all, tm_like=round(tm_like, 3), n_agree=n_agree, n_disagree=len(dis_res), disagreeing=ranges(dis_res),
                          far_seq_pairs=ranges(far), iterations=n_it), indent=1))
    print("gap region (human 68-76):")
    for h, g in gap_region.items():
        print(f"  human {h} {OFFICIAL['human'][h-1]}: seq->{g['seq']} (d={g['d_seq'] if g['d_seq'] is None else round(g['d_seq'], 2)}), "
              f"struct->{g['struct']} (d={g['d_struct'] if g['d_struct'] is None else round(g['d_struct'], 2)}) [{g['category']}]")
    print("gap placement alternatives (unpaired human residue: BLOSUM62 score | trimer RMSD all pairs | window 66-78 mean dCA | kernel sum):")
    for r in gap_rows:
        print(f"  {r['unpaired_human_residue']} {r['aa']}: {r['blosum62_global_alignment_score']} | {r['trimer_rmsd_CA_all_pairs']:.3f} | {r['window_66_78_mean_dCA']:.2f} | {r['window_66_78_kernel_sum']:.3f}" + ("  <- 2TNF author numbering" if r["implied_by_2TNF_author_numbering"] else "") + ("  <- best by kernel" if r["best_by_window_kernel"] else ""))
    print("all permutations (sequence-based pairs):", {k: round(v, 2) for k, v in summary["sequence_based"]["trimer_all_permutations"].items()})


if __name__ == "__main__":
    main()
