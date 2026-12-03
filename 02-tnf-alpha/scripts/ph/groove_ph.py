"""Receptor-groove definition for the free TNF trimers (TASK I).

A groove lies between two ADJACENT protomers (labels A-B, B-C, C-A follow the cyclic chain order A->B->C->A of the prepared trimers).  Both TNF
receptors bind in this inter-protomer groove and contact residues of both protomers:  face_1 (= 'R' side of the complexes agent) residues
P20..Q149 of one protomer and face_2 (= 'L' side) residues S71..K128 of its neighbour.

PRIMARY definition (groove-lining residues) = footprint from the reference complex tables (references/epitope_sets/epitope_residues_by_complex.tsv):
  receptor complexes 3ALQ (TNFR2), 7KP7 / 7KPB / 8ZUI (TNFR1);  TNF residue = 'core' if epitope_class == 'both' (contact <= 4.5 A and dSASA >= 1 A^2);
  a position belongs to the footprint of a receptor class and side if it is core in >= 50 % of that class's receptor instances;
  groove-lining set = union of the TNFR1 and TNFR2 footprints (human mature numbering; mouse via the sequence alignment).
INDEPENDENT cross-check = own computation from references/complexes/raw/3ALQ.cif (4.5 A heavy-atom contacts, >= 4 of 6 receptor copies).
Orientation (which chain of a groove supplies face_1 / face_2) is taken from the superposition of each trimer onto the 3ALQ trimer D,E,F (best of the
six chain permutations; cyclic vs anti-cyclic RMSD differ by ~20 A) and agrees with the reference coordinate frame 'L->A, R->B' (groove A-B: face_2 on A, face_1 on B).
"""
import os
import sys
import itertools
import collections
import numpy as np
import pandas as pd
import gemmi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom_ph import *   # noqa

ALQ = os.path.join(PROJ, "references", "complexes", "raw", "3ALQ.cif")
EPI_FILE = os.path.join(EPI, "epitope_residues_by_complex.tsv")
CUT = 4.5
MIN_COPIES = 4
TNF_CH = list("ABCDEF")
REC_CH = list("RSTUVW")
FACE_MARKER = 143
SIDE_FRAC = 0.5
SIDE2FACE = {"R": "face_1", "L": "face_2"}


# ------------------------------------------------------------------------------------------------ epitope-set footprints
def epitope_set_footprints():
    """Return dict(rec_class -> dict(face -> {human_mature_position: fraction_of_instances}), n_instances) from the reference complex table."""
    if not os.path.exists(EPI_FILE):
        return None
    df = pd.read_csv(EPI_FILE, sep="\t", low_memory=False)
    r = df[df.binder_class == "receptor"].copy()
    r["rec"] = np.where(r.binder_name.str.contains("TNFR1"), "TNFR1", np.where(r.binder_name.str.contains("TNFR2"), "TNFR2", "other"))
    r["inst"] = r.pdb_id.astype(str) + ":" + r.assembly_id.astype(str) + ":" + r.binder_instance.astype(str)
    out = {"source": EPI_FILE, "sha256": sha256(EPI_FILE)}
    for rec in ("TNFR1", "TNFR2"):
        rr = r[r.rec == rec]
        n_inst = rr.inst.nunique()
        entry = {"n_instances": int(n_inst), "pdbs": sorted(rr.pdb_id.unique().tolist()), "face_1": {}, "face_2": {}}
        core = rr[rr.epitope_class == "both"]
        for side, face in SIDE2FACE.items():
            cnt = core[core.groove_side == side].groupby("tnf_mature_position").inst.nunique()
            for pos, c in cnt.items():
                entry[face][int(pos)] = float(c) / n_inst
        out[rec] = entry
    return out


def footprint_sets(fp, rec=None, thresh=SIDE_FRAC):
    """positions with fraction >= thresh per face; rec=None -> union of TNFR1 and TNFR2."""
    res = {"face_1": set(), "face_2": set()}
    for face in res:
        for rc in (("TNFR1", "TNFR2") if rec is None else (rec,)):
            res[face] |= {p for p, f in fp[rc][face].items() if f >= thresh - 1e-9}
    return res


# ------------------------------------------------------------------------------------------------ own 3ALQ computation
def footprint_3alq(cutoff=CUT):
    st = gemmi.read_structure(ALQ)
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_alternative_conformations()
    m = st[0]
    ns = gemmi.NeighborSearch(m, st.cell, 6).populate()
    per_receptor = {}
    for rec in REC_CH:
        d = collections.defaultdict(dict)
        for r in m[rec]:
            for a in r:
                for mk in ns.find_atoms(a.pos, '\0', radius=cutoff):
                    cra = mk.to_cra(m)
                    if cra.chain.name in TNF_CH:
                        dist = a.pos.dist(cra.atom.pos)
                        if dist <= cutoff:
                            cur = d[cra.chain.name].get(cra.residue.seqid.num)
                            if cur is None or dist < cur[0]:
                                d[cra.chain.name][cra.residue.seqid.num] = (dist, cra.residue.name)
        per_receptor[rec] = d
    rows = []
    groove_chains = {}
    for rec, d in per_receptor.items():
        main = sorted(d.items(), key=lambda kv: -len(kv[1]))[:2]
        (c1, s1), (c2, s2) = main
        assert len(s1) >= 8 and len(s2) >= 8, (rec, len(s1), len(s2))
        if FACE_MARKER in s1 and FACE_MARKER not in s2:
            f1, f2 = c1, c2
        elif FACE_MARKER in s2 and FACE_MARKER not in s1:
            f1, f2 = c2, c1
        else:
            raise RuntimeError(f"cannot assign faces for receptor {rec}")
        groove_chains[rec] = (f1, f2)
        for face, ch in (("face_1", f1), ("face_2", f2)):
            for n, (dist, rn) in d[ch].items():
                rows.append(dict(receptor=rec, tnf_chain=ch, face=face, resnum=n, residue_3alq=rn, min_dist=dist))
    return pd.DataFrame(rows), groove_chains


def own_footprint_table():
    df, groove_chains = footprint_3alq(CUT)
    df40, _ = footprint_3alq(4.0)
    out = []
    for (face, n), g in df.groupby(["face", "resnum"]):
        g40 = df40[(df40.face == face) & (df40.resnum == n)]
        out.append(dict(face=face, tnf_mature=n, residue_3alq=g.residue_3alq.iloc[0], residue_wt_human=ONE2THREE[HUMAN_SEQ[n - 1]],
                        n_copies_4p5A=len(g), n_copies_4p0A=len(g40), min_dist_A=round(g.min_dist.min(), 2), median_min_dist_A=round(g.min_dist.median(), 2)))
    ft = pd.DataFrame(out).sort_values(["face", "tnf_mature"]).reset_index(drop=True)
    ft["in_consensus_ge4of6"] = ft.n_copies_4p5A >= MIN_COPIES
    return ft, groove_chains


# ------------------------------------------------------------------------------------------------ chain mapping
def map_to_models():
    """Superpose each of my trimers onto the 3ALQ trimer D,E,F (mature numbering in my files; 3ALQ numbering = mature)."""
    st = gemmi.read_structure(ALQ)
    st.setup_entities()
    st.remove_ligands_and_waters()
    m = st[0]
    alq_ca = {c: {r.seqid.num: np.array(r["CA"][0].pos.tolist()) for r in m[c] if "CA" in [a.name for a in r]} for c in "DEF"}
    h2m, m2h = load_alignment()
    res = {}
    for model, (sp, stem) in MODELS.items():
        mst = gemmi.read_structure(os.path.join(INP, stem + ".pdb"))
        mca = {c: {r.seqid.num: np.array(r["CA"][0].pos.tolist()) for r in mst[0][c]} for c in CHAINS}
        best = None
        all_rmsd = {}
        for perm in itertools.permutations("DEF"):
            P, Q = [], []
            for myc, ac in zip(CHAINS, perm):
                for n_h, ca_a in alq_ca[ac].items():
                    if n_h < 9 or n_h in range(70, 76):
                        continue
                    n_my = n_h if sp == "human" else h2m[n_h][0]
                    if n_my is None or n_my not in mca[myc]:
                        continue
                    P.append(ca_a)
                    Q.append(mca[myc][n_my])
            R, t, rmsd = kabsch(P, Q)
            all_rmsd["".join(perm)] = (round(rmsd, 2), len(P))
            if best is None or rmsd < best[0]:
                best = (rmsd, perm)
        res[model] = dict(best_perm=dict(zip(CHAINS, best[1])), rmsd=round(best[0], 2), all_permutations=all_rmsd)
    return res


def groove_assignment(model, perm_info, groove_chains_alq):
    """groove label (A-B, B-C, C-A) -> dict(face_1=chain, face_2=chain, alq_receptor=...)."""
    inv = {v: k for k, v in perm_info[model]["best_perm"].items()}
    out = {}
    nxt = {"A": "B", "B": "C", "C": "A"}
    for rec, (f1, f2) in groove_chains_alq.items():
        if f1 not in "DEF":
            continue                          # clean trimer D,E,F of 3ALQ -> three grooves
        c1, c2 = inv[f1], inv[f2]
        label = f"{c1}-{c2}" if nxt[c1] == c2 else f"{c2}-{c1}"
        out[label] = dict(face_1=c1, face_2=c2, alq_receptor=rec)
    return out


# ------------------------------------------------------------------------------------------------ groove sets used by the analyses
_GS_CACHE = {}


def groove_sets(model, shell=6.0, subset="union"):
    """Per groove: lining residues {(chain, mature): face}, shell residues (any heavy atom within `shell` A of a lining heavy atom), lining atom mask.
    subset: 'union' (TNFR1 U TNFR2), 'TNFR1', 'TNFR2'."""
    k = (model, shell, subset)
    if k in _GS_CACHE:
        return _GS_CACHE[k]
    gr = pd.read_csv(os.path.join(PH, "groove_residues.tsv"), sep="\t")
    gr = gr[(gr.model == model) & (gr.modelled_in_structure)]
    if subset == "TNFR1":
        gr = gr[gr.in_TNFR1]
    elif subset == "TNFR2":
        gr = gr[gr.in_TNFR2]
    sp, stem = MODELS[model]
    atoms = load_atoms(os.path.join(INP, stem + ".pdb"))
    xyz = atoms.coord
    out = {}
    for groove, g in gr.groupby("groove"):
        lining = {(r.chain, int(r.mature_position)): r.face for r in g.itertuples()}
        msk = np.zeros(len(atoms), bool)
        for (c, a) in lining:
            msk |= (atoms.chain_id == c) & (atoms.res_id == a)
        lxyz = xyz[msk]
        dmin = np.full(len(atoms), 99.0)
        for i in range(0, len(atoms), 500):
            dmin[i:i + 500] = np.linalg.norm(xyz[i:i + 500, None, :] - lxyz[None, :, :], axis=2).min(axis=1)
        shell_res = {(str(c), int(a)) for c, a, d in zip(atoms.chain_id, atoms.res_id, dmin) if d <= shell}
        out[groove] = dict(lining=lining, shell=shell_res, lining_atom_mask=msk)
    _GS_CACHE[k] = out
    return out
