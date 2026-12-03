#!/usr/bin/env python
"""Monomer folding evidence of the binder ALONE (item 2 of the track definition) -> tables/shortlist_monomer.tsv.

Predictors (single sequence, no MSA, no target):
  ESMFold v1 (HF transformers EsmForProteinFolding, GPU or CPU)        scripts/shortlist/esmfold_monomer.py     -> work/shortlist/esmfold/
  Boltz-2 single-sequence monomer (msa: empty, 3 diffusion samples)    scripts/shortlist/boltz_monomer.sbatch   -> work/shortlist/boltz_monomer/out/
Reference: the binder chain Z of the AF2-multimer human complexes (fused_template, seed 0): the model with the higher ipSAE ('best') and the other model.
Metrics: pLDDT (mean / median / min / fraction < 70) and pTM of each predictor; CA RMSD (all residues, optimal rigid superposition, Kabsch) of every monomer to the
best and the other AF2 complex binder, of the Boltz-2 samples among themselves and ESMFold vs Boltz-2; RMSD over the 'core' (residues with pLDDT >= 70 in both
structures); US-align TM-score (residue-order alignment).  The pLDDT used for the Boltz-2 headline columns is that of the top-ranked sample (model_0).
Flags (thresholds fixed by the track definition, not tuned): monomer-vs-complex CA RMSD > 3 A, or median pLDDT < 70.

usage: monomer_metrics.py [--out tables/shortlist_monomer.tsv]
"""
import argparse
import json
import os
import subprocess
import sys

import gemmi
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/scripts/pilot")
from common import EGFR, PROJ, SHORT, research_ids, registry
import trimer_metrics as tm

USALIGN = f"{EGFR}/tools/USalign"
RMSD_FLAG, PLDDT_FLAG = 3.0, 70.0


def ca_and_b(path, chain=None):
    """-> (sequence, CA coordinates [L,3], B-factors of the CA atoms) of the requested (or first) chain"""
    st = gemmi.read_structure(path)
    m = st[0]
    ch = m[chain] if chain else m[0]
    seq, xyz, b = [], [], []
    for r in ch:
        a = r.find_atom("CA", "*")
        if a is None:
            continue
        seq.append(gemmi.find_tabulated_residue(r.name).one_letter_code.upper())
        xyz.append([a.pos.x, a.pos.y, a.pos.z])
        b.append(a.b_iso)
    return "".join(seq), np.array(xyz), np.array(b)


def rmsd(P, Q, mask=None):
    if mask is not None:
        P, Q = P[mask], Q[mask]
    if len(P) < 3:
        return float("nan")
    R, t = tm.kabsch(P, Q)
    return float(np.sqrt(np.mean(np.sum(((P @ R + t) - Q) ** 2, axis=1))))


def write_chain_pdb(path_in, chain, path_out):
    st = gemmi.read_structure(path_in)
    m = st[0]
    for c in [c.name for c in m]:
        if (chain and c != chain) or (not chain and c != m[0].name):
            m.remove_chain(c)
    st.write_pdb(path_out)


def tmscore(pdb1, pdb2):
    """US-align TM-score normalised by chain 2, residue-order alignment (-TMscore 1); both inputs single-chain PDB files"""
    out = subprocess.run([USALIGN, pdb1, pdb2, "-TMscore", "1", "-outfmt", "2"], capture_output=True, text=True).stdout.strip().splitlines()
    f = [l for l in out if not l.startswith("#")][0].split("\t")
    return float(f[3])


def boltz_files(d, k, work=SHORT):
    base = f"{work}/boltz_monomer/out/boltz_results_{d}__monomer/predictions/{d}__monomer"
    return dict(cif=f"{base}/{d}__monomer_model_{k}.cif", conf=f"{base}/confidence_{d}__monomer_model_{k}.json", plddt=f"{base}/plddt_{d}__monomer_model_{k}.npz")


def boltz_plddt(f, b_from_cif):
    """per-residue pLDDT on a 0-100 scale: from the npz if present, otherwise from the CIF B-factors"""
    if os.path.exists(f["plddt"]):
        z = np.load(f["plddt"])
        v = z[z.files[0]].astype(float).reshape(-1)
        return v * (100.0 if v.max() <= 1.0 + 1e-6 else 1.0), "npz"
    return b_from_cif * (100.0 if b_from_cif.max() <= 1.0 + 1e-6 else 1.0), "cif_bfactor"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=f"{PROJ}/work/research_set_v1.txt")
    ap.add_argument("--out", default=f"{PROJ}/tables/shortlist_monomer.tsv")
    ap.add_argument("--work", default=SHORT, help="work directory with inputs/af2_complexes.tsv, esmfold/ and boltz_monomer/out/")
    a = ap.parse_args()
    SHORTW = a.work
    ids = research_ids(a.ids)
    reg = registry()
    cx = pd.read_csv(f"{SHORTW}/inputs/af2_complexes.tsv", sep="\t").set_index("design_id")
    em = f"{SHORTW}/esmfold/esm_monomer_metrics.tsv"
    esm = pd.read_csv(em, sep="\t").set_index("name") if os.path.exists(em) else pd.DataFrame()
    tmpd = f"{SHORTW}/tmp/monomer_pdb"
    os.makedirs(tmpd, exist_ok=True)
    rows = []
    for d in ids:
        seq = reg.at[d, "sequence"]
        L = len(seq)
        bm, om = int(cx.at[d, "best_model"]), 3 - int(cx.at[d, "best_model"])
        r = dict(design_id=d, length=L, af2_best_model=bm)
        cplx = {}
        for tag, k in (("best", bm), ("other", om)):
            cif = cx.at[d, f"m{k}_cif"]
            s, xyz, b = ca_and_b(cif, "Z")
            assert s == seq, f"{d}: AF2 binder chain sequence differs"
            cplx[tag] = (xyz, b, cif)
        r["af2_best_binder_plddt_median"] = round(float(np.median(cplx["best"][1])), 1)
        r["af2_best_cif"] = os.path.relpath(cplx["best"][2], PROJ)
        # ---------------- ESMFold
        esm_xyz = esm_pl = None
        p = f"{SHORTW}/esmfold/{d}.pdb"
        if os.path.exists(p) and d in esm.index:
            s, xyz, b = ca_and_b(p)
            assert s == seq, f"{d}: ESMFold sequence mismatch"
            esm_xyz, esm_pl = xyz, b
            e = esm.loc[d]
            r.update(esm_monomer_plddt_mean=float(e.mean_plddt), esm_monomer_plddt_median=float(e.median_plddt), esm_monomer_plddt_min=float(e.min_plddt),
                     esm_monomer_frac_plddt_lt70=float(e.frac_plddt_lt70), esm_monomer_ptm=float(e.ptm), esm_monomer_seconds=float(e.seconds))
            r["esm_plddt_pdb_check_median"] = round(float(np.median(b)), 2)
            r["rmsd_esm_vs_af2_best_A"] = round(rmsd(xyz, cplx["best"][0]), 2)
            r["rmsd_esm_vs_af2_other_A"] = round(rmsd(xyz, cplx["other"][0]), 2)
            core = (b >= PLDDT_FLAG) & (cplx["best"][1] >= PLDDT_FLAG)
            r["core_rmsd_esm_vs_af2_best_A"] = round(rmsd(xyz, cplx["best"][0], core), 2)
            r["core_frac_esm"] = round(float(core.mean()), 3)
            write_chain_pdb(cplx["best"][2], "Z", f"{tmpd}/{d}_af2best.pdb")
            r["tm_esm_vs_af2_best"] = round(tmscore(p, f"{tmpd}/{d}_af2best.pdb"), 3)
        # ---------------- Boltz-2 monomer (3 samples, model_0 = top-ranked)
        bz = []
        for k in range(3):
            f = boltz_files(d, k, SHORTW)
            if os.path.exists(f["cif"]):
                s, xyz, b = ca_and_b(f["cif"])
                assert s == seq, f"{d}: Boltz monomer sequence mismatch"
                pl, src = boltz_plddt(f, b)
                conf = json.load(open(f["conf"])) if os.path.exists(f["conf"]) else {}
                bz.append(dict(k=k, xyz=xyz, pl=pl, src=src, conf=conf, cif=f["cif"]))
        r["boltz_monomer_n_samples"] = len(bz)
        if bz:
            b0 = bz[0]
            r.update(boltz_monomer_plddt_mean=round(float(b0["pl"].mean()), 2), boltz_monomer_plddt_median=round(float(np.median(b0["pl"])), 2), boltz_monomer_plddt_min=round(float(b0["pl"].min()), 2),
                     boltz_monomer_frac_plddt_lt70=round(float((b0["pl"] < PLDDT_FLAG).mean()), 3), boltz_monomer_ptm=b0["conf"].get("ptm", np.nan),
                     boltz_monomer_confidence_score=b0["conf"].get("confidence_score", np.nan), boltz_plddt_source=b0["src"])
            r["boltz_monomer_plddt_median_all_samples"] = ",".join(f"{np.median(x['pl']):.1f}" for x in bz)
            r["rmsd_boltz_vs_af2_best_A"] = round(rmsd(b0["xyz"], cplx["best"][0]), 2)
            r["rmsd_boltz_vs_af2_other_A"] = round(rmsd(b0["xyz"], cplx["other"][0]), 2)
            r["rmsd_boltz_samples_max_vs_af2_best_A"] = round(max(rmsd(x["xyz"], cplx["best"][0]) for x in bz), 2)
            r["rmsd_boltz_samples_max_pairwise_A"] = round(max([rmsd(x["xyz"], y["xyz"]) for i, x in enumerate(bz) for y in bz[i + 1:]] or [0.0]), 2)
            core = (b0["pl"] >= PLDDT_FLAG) & (cplx["best"][1] >= PLDDT_FLAG)
            r["core_rmsd_boltz_vs_af2_best_A"] = round(rmsd(b0["xyz"], cplx["best"][0], core), 2)
            write_chain_pdb(b0["cif"], None, f"{tmpd}/{d}_boltz0.pdb")
            if not os.path.exists(f"{tmpd}/{d}_af2best.pdb"):
                write_chain_pdb(cplx["best"][2], "Z", f"{tmpd}/{d}_af2best.pdb")
            r["tm_boltz_vs_af2_best"] = round(tmscore(f"{tmpd}/{d}_boltz0.pdb", f"{tmpd}/{d}_af2best.pdb"), 3)
            if esm_xyz is not None:
                r["rmsd_esm_vs_boltz_A"] = round(rmsd(esm_xyz, b0["xyz"]), 2)
        # ---------------- flags
        fl = []
        if "rmsd_esm_vs_af2_best_A" in r and r["rmsd_esm_vs_af2_best_A"] > RMSD_FLAG:
            fl.append("ESMFold_vs_AF2complex_RMSD>3A")
        if "esm_monomer_plddt_median" in r and r["esm_monomer_plddt_median"] < PLDDT_FLAG:
            fl.append("ESMFold_median_pLDDT<70")
        if "rmsd_boltz_vs_af2_best_A" in r and r["rmsd_boltz_vs_af2_best_A"] > RMSD_FLAG:
            fl.append("Boltz2_vs_AF2complex_RMSD>3A")
        if "boltz_monomer_plddt_median" in r and r["boltz_monomer_plddt_median"] < PLDDT_FLAG:
            fl.append("Boltz2_median_pLDDT<70")
        have = [("esm_monomer_plddt_median" in r), ("boltz_monomer_plddt_median" in r)]
        r["monomer_flags"] = ";".join(fl) if fl else ("none" if all(have) else "none_so_far_incomplete")
        r["monomer_evidence_complete"] = "yes" if all(have) else "no"
        rows.append(r)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = a.out + f".tmp{os.getpid()}"
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, a.out)
    pd.set_option("display.width", 250, "display.max_columns", 50)
    show = [c for c in ("design_id", "esm_monomer_plddt_median", "esm_monomer_ptm", "boltz_monomer_plddt_median", "boltz_monomer_ptm", "rmsd_esm_vs_af2_best_A", "rmsd_boltz_vs_af2_best_A", "rmsd_esm_vs_boltz_A", "monomer_flags") if c in df.columns]
    print(df[show].to_string(index=False))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
