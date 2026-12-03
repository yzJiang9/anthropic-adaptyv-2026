#!/usr/bin/env python3
"""Peptide-conformer comparison across all peptide-bearing processed states (P1 conformer-ensemble groundwork).
HLA platform residues (construct 1-180 CA, present in both) are superposed with a Kabsch fit; then peptide CA / backbone RMSDs are reported
for the positions observed in BOTH states.  Positions without coordinates give NaN (never imputed).  Output: analysis/conformer_table.tsv"""
import itertools, json, sys
from pathlib import Path
import numpy as np, gemmi
ROOT = Path(__file__).resolve().parents[1]
man = json.loads((ROOT / "data/processed/target_manifest.json").read_text())
states = [s for s, v in man["states"].items() if v["variant"] == "pmhc"]

def coords(sid):
    st = gemmi.read_structure(str(ROOT / f"data/processed/structures/{sid}.cif"))
    hla = {r.seqid.num: np.array(r.find_atom("CA", "*").pos.tolist()) for r in st[0]["A"] if r.find_atom("CA", "*") and r.seqid.num <= 180}
    pep = {r.seqid.num: {a.name: np.array(a.pos.tolist()) for a in r} for r in st[0]["C"]}
    return hla, pep

def kabsch(P, Q):  # rotate/translate P onto Q
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc); U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)); D = np.diag([1, 1, d]); R = Vt.T @ D @ U.T
    return R, pc, qc

C = {s: coords(s) for s in states}
rows = []
for a, b in itertools.combinations(states, 2):
    ha, pa = C[a]; hb, pb = C[b]
    common = sorted(set(ha) & set(hb))
    P = np.array([ha[i] for i in common]); Q = np.array([hb[i] for i in common])
    R, pc, qc = kabsch(P, Q)
    fit = float(np.sqrt((((P - pc) @ R.T + qc - Q) ** 2).sum(1).mean()))
    def rmsd(pos, atoms):
        d = []
        for i in pos:
            if i in pa and i in pb:
                for n in atoms:
                    if n in pa[i] and n in pb[i]:
                        x = (pa[i][n] - pc) @ R.T + qc; d.append(((x - pb[i][n]) ** 2).sum())
        return float(np.sqrt(np.mean(d))) if d else float("nan"), len(d)
    ca38, n38 = rmsd(range(3, 9), ["CA"]); bb29, n29 = rmsd(range(2, 10), ["N", "CA", "C", "O"]); ca6, n6 = rmsd([6], ["CA"])
    rows.append((a, b, len(common), fit, ca38, n38, bb29, n29, ca6))
out = ROOT / "analysis/conformer_table.tsv"
with open(out, "w") as f:
    f.write("state_a\tstate_b\tn_hla_ca_fit\thla_fit_rmsd\tpep_ca_rmsd_pos3to8\tn_ca\tpep_bb_rmsd_pos2to9\tn_bb\tpos6_ca_dist\n")
    for r in rows:
        f.write("\t".join([r[0], r[1], str(r[2])] + [("nan" if np.isnan(x) else f"{x:.2f}") if isinstance(x, float) else str(x) for x in r[3:]]) + "\n")
print(f"{len(rows)} pairs -> {out}")
full = [s for s in states if all(i in C[s][1] for i in range(1, 11))]
print("states with all 10 peptide residues resolved:", full)
for r in rows:
    if r[0] in full and r[1] in full:
        print(f"  {r[0]:14s} vs {r[1]:14s} HLA fit {r[3]:.2f}  pep CA(3-8) {r[4]:.2f}  bb(2-9) {r[6]:.2f}  pos6 CA {r[8]:.2f}")
