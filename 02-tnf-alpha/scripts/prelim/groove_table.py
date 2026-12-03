#!/usr/bin/env python
"""Coordinator's first-pass per-residue table for the TNF receptor groove (human 1TNF trimer, mature numbering).

Columns: face (1 = donor protomer, 2 = neighbouring protomer, by receptor footprints of 3ALQ/7KPB/7KP7),
n_recpt_complexes (how many of the three receptor complexes contact the residue, mouse numbers converted to human numbering),
rSASA in the trimer (Tien et al. 2013 theoretical maxima), conservation in mouse (global alignment), side-chain class.
Everything is recomputed from raw coordinates; nothing here is an official definition of the epitope.
"""
import os, sys, collections, csv
import numpy as np
import gemmi
import biotite.structure as bs
import biotite.structure.io.pdbx as pdbx
sys.path.insert(0, os.path.dirname(__file__))
import footprints as fp

PROJ = fp.PROJ
MAXSASA = dict(A=129, R=274, N=195, D=193, C=167, Q=225, E=223, G=104, H=224, I=197, L=201, K=236, M=224, F=240, P=159, S=155, T=172, W=285, Y=263, V=174)
THREE2ONE = {k: v for k, v in zip("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(), "ARNDCQEGHILKMFPSTWYV")}
# human mature -> mouse mature (global alignment of the official sequences: single mouse gap opposite human 72)
def h2m(h):
    return None if h == 72 else (h if h < 72 else h - 1)
def m2h(m):
    return m if m <= 71 else m + 1


def per_partner(pid):
    st = gemmi.read_structure(f"{PROJ}/references/complexes/raw/{pid}.cif"); st.setup_entities(); st.remove_hydrogens()
    model = st[0]; ns = gemmi.NeighborSearch(model, st.cell, 6).populate()
    tnf, other = {}, []
    for ch in model:
        poly = [r for r in ch if r.het_flag != "H"]
        if len(poly) < 20:
            continue
        sp, _ = fp.tnf_species(gemmi.one_letter_code([r.name for r in poly]))
        (tnf.__setitem__(ch.name, sp) if sp else other.append(ch.name))
    out = collections.defaultdict(lambda: collections.defaultdict(set))
    for cname, sp in tnf.items():
        res, m = fp.residue_map(sp, model[cname])
        for i, r in enumerate(res):
            if i not in m:
                continue
            mature = m[i][0]
            for atom in r:
                for mark in ns.find_atoms(atom.pos, "\0", radius=4.5):
                    cra = mark.to_cra(model)
                    if cra.chain.name in other and atom.pos.dist(cra.atom.pos) <= 4.5:
                        out[cra.chain.name][cname].add(m2h(mature) if sp == "mouse" else mature)
    return out


def faces_for(pid, receptor_chains):
    """For each receptor chain: donor-protomer set (face 1) = the TNF chain with the larger contact count on 'face-1 anchor' residues
    (R32/Q67/E146 region 31-33,67,143-146), neighbour set (face 2) = the other main chain."""
    pp = per_partner(pid)
    f1, f2 = set(), set()
    anchors1 = {31, 32, 33, 67, 143, 144, 145, 146}
    for rc in receptor_chains:
        d = pp.get(rc, {})
        ranked = sorted(d.items(), key=lambda kv: -len(kv[1]))[:2]       # two main protomers (third is crystal contact)
        if len(ranked) < 2:
            continue
        (c1, s1), (c2, s2) = ranked
        if len(s2 & anchors1) > len(s1 & anchors1):
            s1, s2 = s2, s1
        f1 |= s1; f2 |= s2
    return f1, f2


def main():
    sets = {}
    for pid, rcs in (("3ALQ", "RST"), ("7KPB", "EF"), ("7KP7", "DEF")):
        sets[pid] = faces_for(pid, rcs)
    # SASA in the 1TNF trimer
    cif = pdbx.CIFFile.read(f"{PROJ}/targets/raw/1TNF-assembly1.cif")
    arr = pdbx.get_structure(cif, model=1, use_author_fields=False)
    arr = arr[(arr.element != "H") & (arr.hetero == False)]
    sasa = bs.sasa(arr, probe_radius=1.4, vdw_radii="ProtOr", point_number=400)
    rows = []
    for chain in ("A", "B", "C"):
        for rid in sorted(set(arr[arr.chain_id == chain].res_id)):
            m = (arr.chain_id == chain) & (arr.res_id == rid)
            three = arr.res_name[m][0]
            aa = THREE2ONE.get(three, "X")
            tot = float(np.nansum(sasa[m]))
            # side-chain SASA
            sc = m & ~np.isin(arr.atom_name, ["N", "CA", "C", "O"])
            rows.append(dict(chain=chain, mature=int(rid), aa=aa, rSASA=round(tot / MAXSASA[aa], 3), sc_SASA=round(float(np.nansum(sasa[sc])), 1)))
    import pandas as pd
    df = pd.DataFrame(rows)
    H = fp.HUMAN; M = fp.MOUSE
    cons = []
    for r in df.itertuples():
        mm = h2m(r.mature)
        cons.append("gap" if mm is None else ("identical" if M[mm - 1] == r.aa else f"{r.aa}->{M[mm - 1]}"))
    df["mouse"] = cons
    df["mouse_pos"] = [h2m(x) for x in df.mature]
    for pid in sets:
        df[f"f1_{pid}"] = df.mature.isin(sets[pid][0]); df[f"f2_{pid}"] = df.mature.isin(sets[pid][1])
    df["n_f1"] = df[[f"f1_{p}" for p in sets]].sum(axis=1); df["n_f2"] = df[[f"f2_{p}" for p in sets]].sum(axis=1)
    out = f"{PROJ}/targets/epitopes_prelim/groove_residue_table.tsv"
    df.to_csv(out, sep="\t", index=False)
    print("wrote", out, len(df))
    return df, sets


if __name__ == "__main__":
    df, sets = main()
    # compact view on chain A only (all chains are equivalent up to symmetry; check spread separately)
    a = df[df.chain == "A"]
    for face in ("f1", "f2"):
        col = "n_f1" if face == "f1" else "n_f2"
        sub = a[a[col] >= 1].sort_values("mature")
        print(f"\n=== face {face[1]} residues (contacted by >=1 of 3 receptor complexes), chain A of 1TNF ===")
        print(sub[["mature", "aa", "rSASA", "sc_SASA", "mouse", col]].to_string(index=False))
    print("\nspread of rSASA between the 3 chains for these residues (max-min):")
    both = df[(df.n_f1 >= 1) | (df.n_f2 >= 1)].pivot(index="mature", columns="chain", values="rSASA")
    print((both.max(axis=1) - both.min(axis=1)).describe().round(3).to_string())
