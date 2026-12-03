#!/usr/bin/env python
"""v03_alignment.py - (d) human-mouse alignment re-derived independently, and the page claim '79 % identical (124 of 156 aligned residues)'.

  1. own Gotoh DP (affine gaps, BLOSUM62, open -10 / extend -0.5 = EMBOSS Needle defaults) with full traceback -> ALL optimal alignments;
  2. cross-check with Biopython PairwiseAligner (a different implementation) -> number of optimal alignments, same score;
  3. identity / similarity / difference counts, position of the single gap, identity under every optimal alignment;
  4. sensitivity: 6 x 3 gap-penalty grid x BLOSUM45/62/80, PAM250;
  5. comparison with the stored project alignment (targets/human_mouse_alignment.fasta, human_mouse_alignment_table.tsv) - treated as untrusted data;
  6. structural support for the gap position: superposition of the 1TNF and 2TNF trimers on the aligned CA atoms (own Kabsch) for the three
     near-degenerate gap placements (human S71 / T72 / H73), plus a nearest-CA assignment of the 68-76 window after a core-only superposition.
Writes results/alignment_*.
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlib import *

CHECKS = []


def chk(name, ok, detail=""):
    CHECKS.append(dict(check=name, result="PASS" if ok else "FAIL", detail=str(detail)))
    print(("PASS " if ok else "FAIL ") + name + ((" -> " + str(detail)) if detail and not ok else ""))
    return ok


def counts(ha, ma, B62):
    pairs = aln_pairs(ha, ma)
    ident = sum(HUMAN[i - 1] == MOUSE[j - 1] for i, j in pairs)
    sim = sum(1 for i, j in pairs if HUMAN[i - 1] != MOUSE[j - 1] and B62[HUMAN[i - 1]][MOUSE[j - 1]] > 0)
    diff = len(pairs) - ident - sim
    gaps = [(k, ha[k], ma[k]) for k in range(len(ha)) if ha[k] == "-" or ma[k] == "-"]
    gap_h = [sum(c != "-" for c in ha[:k + 1]) for k, x, y in gaps if y == "-"]   # human residue number opposite a mouse gap
    gap_m = [sum(c != "-" for c in ma[:k + 1]) for k, x, y in gaps if x == "-"]
    return dict(n_aligned=len(pairs), identical=ident, similar=sim, different=diff, gap_columns=len(gaps), human_residue_opposite_mouse_gap=gap_h, mouse_residue_opposite_human_gap=gap_m)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    B62 = blosum62()
    res = {}
    # ---- 0. UniProt cross-check of official sequences (my own fetch into scratch, plus the project's copies as untrusted data)
    def read_fa(p):
        return "".join(l.strip() for l in open(p) if not l.startswith(">"))
    uni = {}
    for sp in OFF:
        p_mine = SCRATCH / "redl" / f"{ACC[sp]}.fasta"
        uni[sp] = read_fa(p_mine)
        s = uni[sp]
        n = s.count(OFF[sp])
        start = s.find(OFF[sp]) + 1
        res[f"{sp}_uniprot_start"] = start
        res[f"{sp}_uniprot_end"] = start + len(OFF[sp]) - 1
        res[f"{sp}_uniprot_len"] = len(s)
        chk(f"{sp}: official sequence ({len(OFF[sp])} aa) occurs exactly once in my own UniProt {ACC[sp]} download, at {start}-{start + len(OFF[sp]) - 1}", n == 1)
        cp = T / "meta" / f"uniprot_{ACC[sp]}.fasta"
        chk(f"{sp}: the project's targets/meta/uniprot_{ACC[sp]}.fasta has the same sequence as my fresh download", read_fa(cp) == s)
    chk("human UniProt slice 77-233 / mouse 80-235 (page: 'Target residues 77-233 / 157 aa'; mouse 80-235)", (res["human_uniprot_start"], res["human_uniprot_end"], res["mouse_uniprot_start"], res["mouse_uniprot_end"]) == (77, 233, 80, 235))
    # ---- 1. own Gotoh: all optimal alignments
    best, alns = gotoh_align_all(HUMAN, MOUSE, B62)
    res["own_gotoh_best_score"] = best
    res["own_gotoh_n_optimal_alignments"] = len(alns)
    print(f"own Gotoh DP: optimal score {best}, {len(alns)} optimal alignment(s)")
    all_stats = []
    for k, (ha, ma) in enumerate(alns):
        st = counts(ha, ma, B62)
        assert abs(score_aln(ha, ma, B62) - best) < 1e-9
        all_stats.append(st)
        print(f"   alignment {k}: {st}")
        print("      human:", ha[60:85])
        print("      mouse:", ma[60:85])
    res["optimal_alignments_stats"] = all_stats
    ha, ma = alns[0]
    res["own_alignment"] = dict(human=ha, mouse=ma)
    st0 = all_stats[0]
    chk("own optimal alignment is unique", len(alns) == 1, len(alns))
    chk(f"identical aligned residues == 124 of 156 aligned (page claim), own result {st0['identical']}/{st0['n_aligned']} = {100 * st0['identical'] / st0['n_aligned']:.2f} %",
        st0["identical"] == 124 and st0["n_aligned"] == 156)
    chk(f"79 % rounds correctly (124/156 = {100 * 124 / 156:.2f} %; per human length 124/157 = {100 * 124 / 157:.2f} %)", round(100 * 124 / 156) == 79 and round(100 * 124 / 157) == 79)
    chk("exactly one gap column; it lies in the mouse sequence opposite human residue 72 (human 157 vs mouse 156)", st0["gap_columns"] == 1 and st0["human_residue_opposite_mouse_gap"] == [72] and HUMAN[71] == "T",
        st0)
    # ---- 2. Biopython cross-check
    from Bio import Align
    al = Align.PairwiseAligner()
    al.substitution_matrix = B62
    al.open_gap_score, al.extend_gap_score = -10.0, -0.5
    al.mode = "global"
    bp = al.align(HUMAN, MOUSE)
    res["biopython_score"] = float(bp.score)
    res["biopython_n_optimal"] = len(bp)
    bpa = []
    for a in itertools.islice(bp, 10):
        # reconstruct aligned strings from coordinates
        h_al, m_al = [], []
        (hs, ms) = a.aligned
        pi = pj = 0
        for (h0, h1), (m0, m1) in zip(hs, ms):
            if h0 > pi:
                h_al += list(HUMAN[pi:h0]); m_al += ["-"] * (h0 - pi)
            if m0 > pj:
                m_al += list(MOUSE[pj:m0]); h_al += ["-"] * (m0 - pj)
            h_al += list(HUMAN[h0:h1]); m_al += list(MOUSE[m0:m1]); pi, pj = h1, m1
        bpa.append(("".join(h_al), "".join(m_al)))
    res["biopython_alignments_equal_own"] = sorted(set(bpa)) == alns
    chk(f"Biopython PairwiseAligner (global, same parameters): same optimal score ({bp.score}) and identical alignment set ({len(bp)} optimal)", abs(bp.score - best) < 1e-9 and sorted(set(bpa)) == alns)
    # ---- 3. sensitivity
    sens = []
    for mname in ("BLOSUM62", "BLOSUM45", "BLOSUM80", "PAM250"):
        from Bio.Align import substitution_matrices
        M = substitution_matrices.load(mname)
        for go in (-6, -8, -10, -12, -14, -16):
            for ge in (-0.5, -1.0, -2.0):
                b, al_ = gotoh_align_all(HUMAN, MOUSE, M, go, ge)
                for (h_, m_) in al_[:5]:
                    s_ = counts(h_, m_, B62)
                    sens.append(dict(matrix=mname, gap_open=go, gap_extend=ge, n_optimal=len(al_), identical=s_["identical"], n_aligned=s_["n_aligned"],
                                     gap_cols=s_["gap_columns"], human_residue_opposite_mouse_gap=",".join(map(str, s_["human_residue_opposite_mouse_gap"]))))
    write_tsv(OUT / "alignment_sensitivity.tsv", sens)
    n_ok = sum(1 for r in sens if r["identical"] == 124 and r["n_aligned"] == 156)
    gap_pos = Counter(r["human_residue_opposite_mouse_gap"] for r in sens)
    res["sensitivity"] = dict(n_cases=len(sens), n_124_of_156=n_ok, gap_position_counts=dict(gap_pos))
    print(f"sensitivity grid: {n_ok}/{len(sens)} (matrix, open, extend, optimal alignment) cases give 124/156; gap positions (human residue opposite the mouse gap): {dict(gap_pos)}")
    b62_rows = [r for r in sens if r["matrix"] == "BLOSUM62"]
    chk(f"BLOSUM62, 18 gap-penalty combinations: all give 124/156 identical ({sum(r['identical'] == 124 for r in b62_rows)}/{len(b62_rows)} alignments)", all(r["identical"] == 124 and r["n_aligned"] == 156 for r in b62_rows))
    # ---- 3b. scores for the three near-degenerate placements
    def build_with_gap(gap_h):
        """alignment with the single mouse gap opposite human residue gap_h and no other gaps (human 1..gap_h-1 <-> mouse same, human > gap_h <-> mouse-1)."""
        h = HUMAN
        m = MOUSE[:gap_h - 1] + "-" + MOUSE[gap_h - 1:]
        return h, m
    place = {}
    for g in range(66, 80):
        h_, m_ = build_with_gap(g)
        s_ = counts(h_, m_, B62)
        place[g] = dict(score=score_aln(h_, m_, B62), identical=s_["identical"])
    res["gap_placement_scores"] = {str(k): v for k, v in place.items()}
    top = sorted(place.items(), key=lambda kv: -kv[1]["score"])[:4]
    print("single-gap placements (human residue opposite the gap): best four", [(k, v["score"], v["identical"]) for k, v in top])
    chk("T72 is the unique best gap placement among positions 66-79", top[0][0] == 72 and top[0][1]["score"] > top[1][1]["score"], top)
    chk("neighbouring placements S71 / H73 differ in score by 1 / 4 points (near-degenerate)", abs(place[72]["score"] - place[71]["score"]) == 1 and abs(place[72]["score"] - place[73]["score"]) == 4,
        (place[71], place[72], place[73]))
    # ---- 5. compare with stored project alignment (untrusted)
    pfa = T / "human_mouse_alignment.fasta"
    recs, name = {}, None
    for line in open(pfa):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:]
            recs[name] = ""
        elif name:
            recs[name] += line
    ph = [v for k, v in recs.items() if "P01375" in k][0]
    pm = [v for k, v in recs.items() if "P06804" in k][0]
    res["project_alignment_headers"] = list(recs)
    chk("project's stored alignment == my optimal alignment (column by column)", (ph, pm) == (ha, ma))
    # project table
    tab = read_tsv(T / "human_mouse_alignment_table.tsv")
    res["project_table_columns"] = list(tab[0].keys())
    print("project alignment table columns:", list(tab[0].keys()))
    pairs_mine = aln_pairs(ha, ma)
    # ---- 6. structural support
    ent = {}
    for sp in OFF:
        atoms, _ = read_atom_site(RAW / f"{PDBID[sp]}.cif")
        ent[sp] = {c: {a["label_seq"]: np.array(a["xyz"]) for a in atoms if a["group"] == "ATOM" and a["asym"] == c and a["atom"] == "CA"} for c in CHAINS}
    def trimer_rmsd(pairs, perm, exclude=()):
        P, Q = [], []
        for hc, mc in zip(CHAINS, perm):
            for i, j in pairs:
                if i in exclude:
                    continue
                if i in ent["human"][hc] and j in ent["mouse"][mc]:
                    P.append(ent["human"][hc][i]); Q.append(ent["mouse"][mc][j])
        R, t, rm = kabsch(np.array(P), np.array(Q))
        return R, t, rm, len(P)
    perms = list(itertools.permutations(CHAINS))
    perm_rows = []
    for perm in perms:
        _, _, rm, n = trimer_rmsd(pairs_mine, perm)
        perm_rows.append(dict(human_to_mouse_chain_map="".join(f"{h}>{m} " for h, m in zip(CHAINS, perm)).strip(), trimer_ca_rmsd=round(rm, 3), n_ca=n))
    write_tsv(OUT / "alignment_structure_chain_permutations.tsv", perm_rows)
    print("1TNF vs 2TNF trimer CA RMSD for the 6 chain permutations:", [(r["human_to_mouse_chain_map"], r["trimer_ca_rmsd"]) for r in perm_rows])
    bestperm = perms[int(np.argmin([r["trimer_ca_rmsd"] for r in perm_rows]))]
    res["structure_best_chain_map_human_to_mouse"] = "".join(f"{h}>{m} " for h, m in zip(CHAINS, bestperm)).strip()
    good = [r for r in perm_rows if r["trimer_ca_rmsd"] < 3.0]
    chk(f"exactly three of the 6 chain permutations (the cyclic ones) superpose 1TNF on 2TNF (RMSD < 3 A): {[(r['human_to_mouse_chain_map'], r['trimer_ca_rmsd']) for r in good]}", len(good) == 3)
    # alternative gap placements (structure-based comparison)
    out_rows = []
    for g in (71, 72, 73):
        h_, m_ = build_with_gap(g)
        prs = aln_pairs(h_, m_)
        _, _, rm, n = trimer_rmsd(prs, bestperm)
        out_rows.append(dict(gap_opposite_human_residue=g, n_pairs=len(prs), trimer_ca_rmsd=round(rm, 3), n_ca=n))
    write_tsv(OUT / "alignment_gap_placement_structure_rmsd.tsv", out_rows)
    print("whole-trimer CA RMSD (1TNF vs 2TNF) with the gap at human S71/T72/H73:", out_rows)
    res["gap_placement_structure_rmsd"] = out_rows
    # structural support for each single-gap placement: core-only superposition (human residues 60-86 excluded), then CA-CA distances in the window
    EXC = set(range(60, 87))
    R, t, rm, n = trimer_rmsd(pairs_mine, bestperm, exclude=EXC)
    print(f"core-only superposition (human residues 60-86 excluded from the fit): CA rmsd {rm:.2f} A over {n} CA")
    win_rows = []
    for g in range(66, 80):
        h_, m_ = build_with_gap(g)
        prs = aln_pairs(h_, m_)
        d_all = []
        for hc, mc in zip(CHAINS, bestperm):
            for i, j in prs:
                if 60 <= i <= 86 and i in ent["human"][hc] and j in ent["mouse"][mc]:
                    d_all.append(float(np.linalg.norm(R @ ent["human"][hc][i] + t - ent["mouse"][mc][j])))
        win_rows.append(dict(gap_opposite_human_residue=g, window="human 60-86", n_pairs=len(d_all), mean_ca_dist_A=round(float(np.mean(d_all)), 3), max_ca_dist_A=round(float(np.max(d_all)), 3),
                             rms_ca_dist_A=round(float(np.sqrt(np.mean(np.square(d_all)))), 3), blosum62_score=place[g]["score"]))
    write_tsv(OUT / "alignment_window_gap_placement_ca_distances.tsv", win_rows)
    res["window_gap_placement_ca_distances"] = win_rows
    for r in win_rows:
        print("   ", r)
    best_struct = min(win_rows, key=lambda r: r["rms_ca_dist_A"])
    res["window_best_structural_gap"] = best_struct["gap_opposite_human_residue"]
    chk(f"structure-based placement of the single gap (lowest CA-CA rms in human 60-86 after a core-only superposition): human residue {best_struct['gap_opposite_human_residue']} (sequence optimum: 72)",
        best_struct["gap_opposite_human_residue"] in (71, 72, 73), best_struct)
    # distance matrix (human 66-79 vs mouse 65-79) after the core-only superposition, averaged over the 3 protomers
    window = list(range(66, 80))
    mw = list(range(65, 80))
    D = np.zeros((len(window), len(mw)))
    for ih, h in enumerate(window):
        for im_, m in enumerate(mw):
            ds = []
            for hc, mc in zip(CHAINS, bestperm):
                if h in ent["human"][hc] and m in ent["mouse"][mc]:
                    ds.append(np.linalg.norm(R @ ent["human"][hc][h] + t - ent["mouse"][mc][m]))
            D[ih, im_] = np.mean(ds)
    with open(OUT / "alignment_window_ca_distance_matrix.tsv", "w") as f:
        f.write("human\\mouse\t" + "\t".join(map(str, mw)) + "\n")
        for ih, h in enumerate(window):
            f.write(f"{h}{HUMAN[h - 1]}\t" + "\t".join(f"{D[ih, k]:.1f}" for k in range(len(mw))) + "\n")
    res["structure_core_rmsd_A"] = round(rm, 3)
    # ---- the mapping rule stated by the project (mouse mature = human mature for <=71, human-1 for >=73)
    h2m = {i: j for i, j in pairs_mine}
    rule_ok = all((h2m.get(h) == (h if h <= 71 else h - 1)) for h in range(1, 158) if h != 72) and 72 not in h2m
    chk("mapping rule human->mouse mature: identical for 1-71, human T72 unaligned, minus one for 73-157 (derived from my own alignment)", rule_ok)
    uni_off = {"human": res["human_uniprot_start"] - 1, "mouse": res["mouse_uniprot_start"] - 1}
    res["uniprot_offsets"] = uni_off
    chk(f"UniProt offsets: human mature + {uni_off['human']} (=76), mouse mature + {uni_off['mouse']} (=79); mouse UniProt = human UniProt + 3 for mature<=71 and + 2 for human >= 73",
        uni_off == {"human": 76, "mouse": 79})
    write_json(OUT / "alignment_summary.json", res)
    write_tsv(OUT / "alignment_checks.tsv", CHECKS)
    # own alignment as a table
    rows = []
    for h in range(1, 158):
        m = h2m.get(h)
        rows.append(dict(human_mature=h, human_aa=HUMAN[h - 1], mouse_mature=m or "", mouse_aa=(MOUSE[m - 1] if m else ""), identical=bool(m and MOUSE[m - 1] == HUMAN[h - 1]),
                         blosum62=(B62[HUMAN[h - 1]][MOUSE[m - 1]] if m else "")))
    write_tsv(OUT / "alignment_own_table.tsv", rows)
    nf = sum(c["result"] == "FAIL" for c in CHECKS)
    print(f"\nv03_alignment: {len(CHECKS) - nf} PASS, {nf} FAIL")
    return nf


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
