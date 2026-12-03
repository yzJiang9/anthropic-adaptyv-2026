"""Interface 'budget' analysis: buried SASA of the binder-target interface split into non-polar (C, S) and polar (N, O) heavy atoms, aromatic residues at the interface, and polar contacts to target Asp/Glu,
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
reg = L.rcsv(f"{L.V3}/registry.csv"); first = {}
for p in L.rcsv(f"{L.V3}/poses.tsv", "\t"): first.setdefault(p["key"], p["pdb"])
rows = []
for r in reg:
    try: b = one(first[r["key"]])
    except Exception as e: print("fail", r["key"][-30:], repr(e)[:80]); continue
    rows.append(dict(key=r["key"], eligible=r["eligible"], **{k: round(v, 1) if isinstance(v, float) else v for k, v in b.items()}, Eapp74_med=r["Eapp74_med"], S_med=r["S_med"], bz_h=r["bz_h"], s1_h=r["s1_h"], ecd_h=r["ecd_h"]))
with open(f"{L.V3.replace('v3','v4')}/budget.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
f = L.fl; out = [f"n={len(rows)} candidates (base relaxed structure)"]
for x, lab in (("np_bur", "non-polar buried area (A^2)"), ("pol_bur", "polar buried area"), ("np_frac", "non-polar fraction"), ("arom", "aromatic interface residues"), ("total_bur", "total buried area")):
    for y in ("Eapp74_med", "S_med", "bz_h", "s1_h"):
        xs = [(f(r[x]), f(r[y])) for r in rows if f(r[x]) is not None and f(r[y]) is not None]
        rho, p = spearmanr([a for a, _ in xs], [b for _, b in xs]); out.append(f"{lab:32s} vs {y:10s} rho={rho:+.2f} p={p:.2g} n={len(xs)}")
import statistics as st
out.append("median non-polar buried area %.0f, polar %.0f, non-polar fraction %.2f" % (st.median(f(r["np_bur"]) for r in rows), st.median(f(r["pol_bur"]) for r in rows), st.median(f(r["np_frac"]) for r in rows)))
open(f"{L.V3.replace('v3','v4')}/BUDGET.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
