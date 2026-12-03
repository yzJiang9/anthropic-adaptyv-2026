"""(library part of r7_budget.py) Interface 'budget' analysis: buried SASA of the binder-target interface split into non-polar (C, S) and polar (N, O) heavy atoms, aromatic residues at the interface, and polar contacts to target Asp/Glu,
for the base relaxed structure of every registry candidate; then rank correlation with the predicted residual binding (Eapp74), S and structure confidence.
usage: python r7_budget.py -> round2/v4/budget.csv, round2/v4/BUDGET.txt"""
import sys, csv, copy, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r6_lib as L
from Bio import PDB
from Bio.PDB.SASA import ShrakeRupley
from scipy.stats import spearmanr
P = PDB.PDBParser(QUIET=True); SR = ShrakeRupley(probe_radius=1.4, n_points=200)
def strip(model):
    for ch in model:
        for r in ch:
            for a in [a for a in r if (a.element or a.get_id()[0]) == "H"]: r.detach_child(a.get_id())
def sasa_by_atom(entity):
    SR.compute(entity, level="A"); return {a.get_serial_number(): a.sasa for a in entity.get_atoms()}
def one(pdb):
    s = P.get_structure("x", pdb); m = s[0]; strip(m)
    cx = {a.get_full_id(): a for a in m.get_atoms()}; SR.compute(m, level="A"); inC = {k: a.sasa for k, a in cx.items()}
    alone = {}
    for cid in ("A", "B"):
        st = PDB.Structure.Structure("s"); md = PDB.Model.Model(0); md.add(copy.deepcopy(m[cid])); st.add(md); SR.compute(st, level="A")
        for a in st.get_atoms(): alone[a.get_full_id()[2:]] = a.sasa     # (chain, resid, atom)
    out = dict(np_bur=0.0, pol_bur=0.0, np_bur_binder=0.0)
    for k, a in cx.items():
        key = k[2:]; bur = alone[key] - inC[k]
        if bur <= 0.01: continue
        e = (a.element or a.get_id()[0]).upper()
        if e in ("C", "S"): out["np_bur"] += bur; out["np_bur_binder"] += bur if k[2] == "B" else 0
        elif e in ("N", "O"): out["pol_bur"] += bur
    tgt = [a for r in m["A"] if r.id[0] == " " for a in r]; ns = PDB.NeighborSearch(tgt)
    arom = 0; hyd = 0
    for r in m["B"]:
        if r.id[0] != " ": continue
        if any(ns.search(a.coord, 4.5) for a in r):
            if r.get_resname() in ("PHE", "TRP", "TYR"): arom += 1
            if r.get_resname() in ("PHE", "TRP", "TYR", "LEU", "ILE", "VAL", "MET", "ALA"): hyd += 1
    out.update(arom=arom, hydrophobic_res=hyd, total_bur=out["np_bur"] + out["pol_bur"], np_frac=out["np_bur"] / max(out["np_bur"] + out["pol_bur"], 1e-6)); return out

ACID = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}
def his_acid_pairs(pdb):
    """number of binder His whose ring N is within 4 A of a target Asp/Glu carboxylate O"""
    m = P.get_structure("x", pdb)[0]; n = 0
    tg = [(x, [a for a in x if a.get_id() in ACID[x.get_resname()]]) for x in m["A"] if x.id[0] == " " and x.get_resname() in ACID]
    for h in m["B"]:
        if h.id[0] != " " or h.get_resname() not in ("HIS", "HID", "HIE", "HIP"): continue
        ring = [a for a in h if a.get_id() in ("ND1", "NE2")]
        if ring and any(np.linalg.norm(u.coord - w.coord) < 4.0 for x, oo in tg for w in oo for u in ring): n += 1
    return n
