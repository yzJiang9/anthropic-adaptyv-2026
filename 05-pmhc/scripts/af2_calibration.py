#!/usr/bin/env python3
"""Calibrate AF2 peptide placement on pMHC-only predictions (scripts/af2_pmhc.py predict --no-binder).
    af2_calibration.py --out runs/F3_af2_calib
Per prediction: HLA platform (construct 1-180 CA) superposed on the crystal state of the same peptide (G12D -> G12D_7OW6_c1, WT -> WT_7OW5_c1; both TCR-bound, peptide
10/10 resolved), then peptide CA RMSD (all 10, and centre 4-8), mean PAE HLA<->peptide and HLA<->beta2m, mean pLDDT of the peptide.  Reports per template mode."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, gemmi
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); out = Path(a.out)
ref = {"G12D": "G12D_7OW6_c1", "WT": "WT_7OW5_c1"}
def cryst(sid):
    st = gemmi.read_structure(str(ROOT / f"data/processed/structures/{sid}.cif")); m = st[0]
    hla = {r.seqid.num: np.array(r.find_atom("CA", "*").pos.tolist()) for r in m["A"] if r.seqid.num <= 180 and r.find_atom("CA", "*")}
    pep = {r.seqid.num: np.array(r.find_atom("CA", "*").pos.tolist()) for r in m["C"]}
    return hla, pep
REF = {k: cryst(v) for k, v in ref.items()}
def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0); U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc)); d = np.sign(np.linalg.det(Vt.T @ U.T)); R = Vt.T @ np.diag([1, 1, d]) @ U.T; return R, pc, qc
rows = []
for f in sorted((out / "raw").glob("pMHC__*.npz")):
    z = np.load(f, allow_pickle=False); state = str(z["state"]); tm = str(z["template_mode"]); order = [str(x) for x in z["order"]]; lens = [int(x) for x in z["lens"]]
    off = {}; o = 0
    for c, l in zip(order, lens): off[c] = (o, o + l); o += l
    if len(z["seg_names"]):
        segs = {}; k = off["target"][0]
        for nm, ln in zip([str(x) for x in z["seg_names"]], [int(x) for x in z["seg_lens"]]): segs[nm] = (k, k + ln); k += ln
        A, B, Cp = z["atoms_target"], None, None
        tgt = z["atoms_target"]; hla_ca = tgt[segs["A"][0]:segs["A"][1], 1]; pep_ca = tgt[segs["C"][0]:segs["C"][1], 1]; rng = lambda n: segs[n]
    else:
        hla_ca = z["atoms_target_A"][:, 1]; pep_ca = z["atoms_target_C"][:, 1]; segs = {"A": off["target_A"], "B": off["target_B"], "C": off["target_C"]}
    rh, rp = REF[state]; ids = [i for i in range(1, 181) if i in rh]
    P = np.array([hla_ca[i - 1] for i in ids]); Q = np.array([rh[i] for i in ids]); R, pc, qc = kabsch(P, Q)
    fit = float(np.sqrt((((P - pc) @ R.T + qc - Q) ** 2).sum(1).mean()))
    pp = (pep_ca - pc) @ R.T + qc; d = np.array([np.linalg.norm(pp[i - 1] - rp[i]) for i in range(1, 11)])
    pae = z["pae"].astype(np.float32); blk = lambda x, y: pae[segs[x][0]:segs[x][1], segs[y][0]:segs[y][1]]
    pl = z["plddt"][segs["C"][0]:segs["C"][1]]
    rows.append(dict(state=state, template_mode=tm, model=str(z["model"]), hla_fit_rmsd=round(fit, 2), pep_ca_rmsd_all=round(float(np.sqrt((d ** 2).mean())), 2), pep_ca_rmsd_centre4_8=round(float(np.sqrt((d[3:8] ** 2).mean())), 2),
                     pae_hla_pep=round(float((blk("A", "C").mean() + blk("C", "A").mean()) / 2), 1), pae_hla_b2m=round(float((blk("A", "B").mean() + blk("B", "A").mean()) / 2), 1), plddt_pep=round(float(pl.mean()) * (100 if pl.max() <= 1.0 else 1), 1)))
d = pd.DataFrame(rows); d.to_csv(out / "af2_calibration.tsv", sep="\t", index=False)
pd.set_option("display.width", 200); print(d.to_string(index=False))
print("\nmedian by template mode:"); print(d.groupby("template_mode")[["pep_ca_rmsd_all", "pep_ca_rmsd_centre4_8", "pae_hla_pep", "pae_hla_b2m", "plddt_pep"]].median().round(2).to_string())
