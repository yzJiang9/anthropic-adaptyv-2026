"""Geometry helpers (SASA, neighbours, numbering, alignment) for the TASK-I analysis.

All structure files analysed here use MATURE numbering as residue number (see common_ph.py)."""
import os
import sys
import numpy as np
import pandas as pd
import biotite.structure as struc
import biotite.structure.io.pdb as pdbio
from Bio.PDB.DSSP import residue_max_acc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_ph import *   # noqa

MAXACC = residue_max_acc["Wilke"]      # Tien et al. 2013 theoretical maxima (as documented in Bio/PDB/DSSP.py)
SASA_POINTS = 1000
PROBE = 1.4

# model key -> (species, trimer pdb stem in targets/ph/input)
MODELS = {
    "human": ("human", "human_trimer"),                       # targets/prepared/human_trimer.pdb (1TNF, Asp143 grafted from human donors)
    "mouse": ("mouse", "mouse_trimer"),                       # targets/prepared/mouse_trimer.pdb (2TNF)
    "human_deposited": ("human", "human_trimer_deposited"),   # sensitivity: 1TNF as deposited (Leu143)
    "human_mouseD143": ("human", "human_trimer_mouseD143"),   # sensitivity: own Asp143 graft from mouse 2TNF
}
PRIMARY_MODELS = ("human", "mouse")

ANION_ATOMS = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}


def load_atoms(path):
    a = pdbio.PDBFile.read(path).get_structure(model=1)
    a = a[a.element != "H"]
    return a


def load_numbering():
    return pd.read_csv(os.path.join(INP, "residue_numbering_ph.tsv"), sep="\t")


def residue_sasa_table(model):
    """Per-residue SASA table (trimer, own-chain monomer, dimers) for a model key of MODELS. Rows indexed by mature position."""
    sp, stem = MODELS[model]
    atoms = load_atoms(os.path.join(INP, stem + ".pdb"))
    sasa_t = struc.sasa(atoms, probe_radius=PROBE, point_number=SASA_POINTS)
    starts = struc.get_residue_starts(atoms)
    res_t = struc.apply_residue_wise(atoms, sasa_t, np.sum)
    bb = ["N", "CA", "C", "O", "OXT"]
    res_sc_t = struc.apply_residue_wise(atoms, sasa_t * (~np.isin(atoms.atom_name, bb)), np.sum)
    mono, mono_sc = {}, {}
    for c in CHAINS:
        m = atoms[atoms.chain_id == c]
        s = struc.sasa(m, probe_radius=PROBE, point_number=SASA_POINTS)
        mono[c] = struc.apply_residue_wise(m, s, np.sum)
        mono_sc[c] = struc.apply_residue_wise(m, s * (~np.isin(m.atom_name, bb)), np.sum)
    dimer = {}
    for c in CHAINS:
        for o in CHAINS:
            if o == c:
                continue
            m = atoms[np.isin(atoms.chain_id, [c, o])]
            s = struc.sasa(m, probe_radius=PROBE, point_number=SASA_POINTS)
            r = struc.apply_residue_wise(m, s, np.sum)
            ch_m = m.chain_id[struc.get_residue_starts(m)]
            dimer[(c, o)] = r[ch_m == c]
    chains = atoms.chain_id[starts]
    resid = atoms.res_id[starts]
    resn = atoms.res_name[starts]
    rows = []
    nxt = {"A": "B", "B": "C", "C": "A"}
    prv = {"A": "C", "B": "A", "C": "B"}
    for c in CHAINS:
        idx = np.where(chains == c)[0]
        for k, i in enumerate(idx):
            rn = str(resn[i])
            mx = MAXACC.get(rn, np.nan)
            row = dict(model=model, species=sp, chain=c, mature_position=int(resid[i]), auth_resnum=pdb_auth_from_mature(sp, int(resid[i])),
                       residue=rn, aa1=THREE2ONE[rn],
                       sasa_trimer=float(res_t[i]), sasa_monomer=float(mono[c][k]),
                       sc_sasa_trimer=float(res_sc_t[i]), sc_sasa_monomer=float(mono_sc[c][k]),
                       rsasa_trimer_pct=100.0 * float(res_t[i]) / mx, rsasa_monomer_pct=100.0 * float(mono[c][k]) / mx,
                       dsasa_oligomer=float(mono[c][k] - res_t[i]))
            for o in CHAINS:
                if o != c:
                    row[f"dsasa_from_{o}"] = float(mono[c][k] - dimer[(c, o)][k])
            row["dsasa_from_next"] = row[f"dsasa_from_{nxt[c]}"]
            row["dsasa_from_prev"] = row[f"dsasa_from_{prv[c]}"]
            rows.append(row)
    return pd.DataFrame(rows), atoms


def kabsch(P, Q):
    """Return R,t,rmsd such that R @ q + t best superposes Q onto P (least squares)."""
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    pc, qc = P.mean(0), Q.mean(0)
    H = (Q - qc).T @ (P - pc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    t = pc - R @ qc
    rmsd = float(np.sqrt(((P - (Q @ R.T + t)) ** 2).sum(1).mean()))
    return R, t, rmsd


def load_alignment():
    """human_mature -> (mouse_mature or None, human_aa, mouse_aa or '-'); mouse_mature -> (human_mature or None, mouse_aa, human_aa)
    from targets/human_mouse_alignment_table.tsv (global alignment written by the structures agent)."""
    df = pd.read_csv(os.path.join(PROJ, "targets", "human_mouse_alignment_table.tsv"), sep="\t", dtype=str, keep_default_na=False)
    h2m, m2h = {}, {}
    for r in df.itertuples():
        hm = int(r.human_mature) if r.human_mature else None
        mm = int(r.mouse_mature) if r.mouse_mature else None
        if hm is not None:
            h2m[hm] = (mm, r.human_aa, r.mouse_aa if r.mouse_aa else "-")
        if mm is not None:
            m2h[mm] = (hm, r.mouse_aa, r.human_aa if r.human_aa else "-")
    return h2m, m2h
