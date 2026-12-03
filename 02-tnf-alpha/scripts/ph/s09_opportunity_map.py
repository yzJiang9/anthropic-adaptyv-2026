#!/usr/bin/env python
"""TASK I step 5: pH-switch opportunity map of the three receptor grooves (A-B, B-C, C-A) at the level of TNF residues.

Only residues that line the groove (TNFR1 U TNFR2 footprint, see groove_ph.py) AND are identical in human and mouse (global alignment) are classified.
Categories (no binder is designed here):
  i_cation          conserved Arg/Lys: positive charge; a binder His that protonates near it would be destabilised (candidate region for a switch)
  ii_anion          conserved Asp/Glu: a protonated His next to it could be STABILISED -> flag 'acid_strengthening_risk' (opposite of the wanted effect)
  iii_polar_partner conserved Ser/Thr/Asn/Gln/Tyr side chains, and backbone carbonyl O / amide N-H (atom SASA >= BB_MIN) of any conserved lining residue:
                    atoms a neutral His Nd1/Ne2 could H-bond
For every conserved cation the distances to all groove-lining acceptor atoms within 10 A are listed (pairs table) and the window 4-7 A from the cation
centre (Lys NZ / Arg CZ) is flagged (candidate positions for a binder His: 4-7 A from the cation, neutral His H-bonded to an acceptor).
Distances are atom-atom distances in the CRYSTAL STRUCTURES (prepared human trimer with grafted Asp143 / prepared mouse trimer), not binder-specific geometry.
Outputs (targets/ph/): ph_opportunity_residues.tsv, ph_opportunity_cation_acceptor_pairs.tsv, ph_opportunity_summary.tsv
"""
import os
import sys
import numpy as np
import pandas as pd
import biotite.structure as struc
from biotite.structure.info import vdw_radius_protor
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom_ph import *      # noqa
from groove_ph import groove_sets

EXPOSED_MIN = 1.0       # A^2 per atom: flag 'exposed'
BB_MIN = 3.0            # A^2: backbone atoms counted as H-bond partners in category iii
WIN = (4.0, 7.0)        # window from cation centre
PAIR_MAX = 10.0
ACC = {"ASP": ["OD1", "OD2"], "GLU": ["OE1", "OE2"], "ASN": ["OD1"], "GLN": ["OE1"], "SER": ["OG"], "THR": ["OG1"], "TYR": ["OH"], "HIS": ["ND1", "NE2"]}
DON = {"ASN": ["ND2"], "GLN": ["NE2"], "SER": ["OG"], "THR": ["OG1"], "TYR": ["OH"], "HIS": ["ND1", "NE2"], "LYS": ["NZ"], "ARG": ["NE", "NH1", "NH2"], "TRP": ["NE1"]}
POLAR_SC = {"SER", "THR", "ASN", "GLN", "TYR"}


def sas_points_atoms(atoms, npts=240, probe=1.4):
    """SAS points with ProtOr radii (biotite) for all atoms: pts, atom index, area weight."""
    xyz = atoms.coord
    r = np.array([vdw_radius_protor(rn, an) or 1.8 for rn, an in zip(atoms.res_name, atoms.atom_name)]) + probe
    i = np.arange(npts) + 0.5
    phi = np.arccos(1 - 2 * i / npts)
    th = np.pi * (1 + 5 ** 0.5) * i
    unit = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    tree = cKDTree(xyz)
    P, A, W = [], [], []
    for a in range(len(atoms)):
        p = xyz[a] + unit * r[a]
        nb = [j for j in tree.query_ball_point(xyz[a], r[a] + r.max()) if j != a]
        keep = np.ones(len(p), bool)
        for j in nb:
            keep &= np.linalg.norm(p - xyz[j], axis=1) >= r[j] - 1e-6
        P.append(p[keep]); A.append(np.full(keep.sum(), a)); W.append(np.full(keep.sum(), 4 * np.pi * r[a] ** 2 / npts))
    return np.vstack(P), np.concatenate(A), np.concatenate(W)


def main():
    gr_all = pd.read_csv(os.path.join(PH, "groove_residues.tsv"), sep="\t")
    pk = pd.read_csv(os.path.join(PH, "propka_pkas_extended_all_variants.tsv"), sep="\t")
    res_rows, pair_rows, sum_rows = [], [], []
    for model in PRIMARY_MODELS:
        sp, stem = MODELS[model]
        atoms = load_atoms(os.path.join(INP, stem + ".pdb"))
        sasa = struc.sasa(atoms, probe_radius=PROBE, point_number=SASA_POINTS)
        rs = pd.read_csv(os.path.join(PH, f"residue_sasa_{model}.tsv"), sep="\t").set_index(["chain", "mature_position"])
        pts, pidx, pw = sas_points_atoms(atoms)
        gr = gr_all[(gr_all.model == model) & (gr_all.modelled_in_structure)]
        key = {(str(c), int(r), str(n)): i for i, (c, r, n) in enumerate(zip(atoms.chain_id, atoms.res_id, atoms.atom_name))}
        for groove in ("A-B", "B-C", "C-A"):
            g = gr[gr.groove == groove].copy()
            lining = {(r.chain, int(r.mature_position)): r for r in g.itertuples()}
            acc_atoms = []
            for (c, a), r in lining.items():
                for an in list(ACC.get(r.residue, [])) + ["O"]:
                    k = key.get((c, a, an))
                    if k is None:
                        continue
                    acc_atoms.append(dict(i=k, chain=c, mature=a, auth=int(r.auth_resnum), residue=r.residue, atom=an, face=r.face,
                                          conserved=bool(r.identical_human_mouse), sasa=float(sasa[k]),
                                          kind=("backbone O" if an == "O" else f"{r.residue} {an}")))
            cons = g[g.identical_human_mouse]

            def centre(cc, aa, resname):
                k = key.get((cc, aa, "NZ" if resname == "LYS" else "CZ"))
                return None if k is None else atoms.coord[k]
            for r in g.itertuples():
                c, a = r.chain, int(r.mature_position)
                rr = rs.loc[(c, a)]
                p = pk[(pk.variant == model) & (pk.chain == c) & (pk.mature_position == a) & (pk.residue.isin(["ASP", "GLU", "LYS", "ARG", "HIS", "TYR"]))]
                pka = float(p.pKa_trimer.iloc[0]) if len(p) else np.nan
                cat = []
                bo, bn = key.get((c, a, "O")), key.get((c, a, "N"))
                bb_exposed = []
                if bo is not None and sasa[bo] >= BB_MIN:
                    bb_exposed.append(f"O({sasa[bo]:.1f})")
                if bn is not None and r.residue != "PRO" and sasa[bn] >= BB_MIN:
                    bb_exposed.append(f"N-H({sasa[bn]:.1f})")
                sc_polar = []
                for an in sorted(set(ACC.get(r.residue, []) + DON.get(r.residue, []))):
                    k = key.get((c, a, an))
                    if k is not None and sasa[k] >= EXPOSED_MIN and r.residue in POLAR_SC:
                        role = "both" if (an in ACC.get(r.residue, []) and an in DON.get(r.residue, [])) else ("acceptor" if an in ACC.get(r.residue, []) else "donor")
                        sc_polar.append(f"{an}[{role}]({sasa[k]:.1f})")
                if r.identical_human_mouse:
                    if r.residue in ("ARG", "LYS"):
                        cat.append("i_cation")
                    if r.residue in ("ASP", "GLU"):
                        cat.append("ii_anion")
                    if r.residue in POLAR_SC:
                        cat.append("iii_polar_partner")
                    elif bb_exposed:
                        cat.append("iii_polar_partner(backbone)")
                near_cat = ""
                if cat and r.identical_human_mouse:
                    best = []
                    for (c2, a2), r2 in lining.items():
                        if r2.residue in ("ARG", "LYS") and r2.identical_human_mouse and not (c2 == c and a2 == a):
                            cen = centre(c2, a2, r2.residue)
                            sel = [key[(c, a, an)] for an in (list(ACC.get(r.residue, [])) + ["O"]) if (c, a, an) in key]
                            if cen is None or not sel:
                                continue
                            best.append((min(float(np.linalg.norm(atoms.coord[k] - cen)) for k in sel), f"{c2}:{r2.residue}{r2.mature_position}"))
                    best.sort()
                    near_cat = "; ".join(f"{n} {d:.1f} A" for d, n in best[:2])
                res_rows.append(dict(
                    species=sp, groove=groove, chain=c, face=r.face, mature_position=a, auth_resnum=int(r.auth_resnum), residue=r.residue,
                    other_species_residue=r.partner_aa1, identical_human_mouse=bool(r.identical_human_mouse),
                    in_TNFR1_footprint=bool(r.in_TNFR1), in_TNFR2_footprint=bool(r.in_TNFR2),
                    rSASA_trimer_pct=round(float(rr.rsasa_trimer_pct), 1), PROPKA_pKa_trimer=(round(pka, 2) if not np.isnan(pka) else "NA"),
                    category=";".join(cat) if cat else ("non_conserved" if not r.identical_human_mouse else "conserved_other"),
                    acid_strengthening_risk=("YES" if "ii_anion" in cat else ""),
                    exposed_backbone_atoms=" ".join(bb_exposed) if bb_exposed else "none",
                    exposed_polar_sidechain_atoms=" ".join(sc_polar) if sc_polar else "none",
                    nearest_other_conserved_cation_in_groove=near_cat))
            for r in cons.itertuples():
                if r.residue not in ("ARG", "LYS"):
                    continue
                c, a = r.chain, int(r.mature_position)
                cen = centre(c, a, r.residue)
                if cen is None:
                    continue
                cat_N = [key[(c, a, an)] for an in (["NZ"] if r.residue == "LYS" else ["NE", "NH1", "NH2"]) if (c, a, an) in key]
                lst = []
                for ac in acc_atoms:
                    if ac["chain"] == c and ac["mature"] == a:
                        continue
                    dcen = float(np.linalg.norm(atoms.coord[ac["i"]] - cen))
                    if dcen > PAIR_MAX:
                        continue
                    dN = min(float(np.linalg.norm(atoms.coord[ac["i"]] - atoms.coord[k])) for k in cat_N)
                    lst.append((dcen, dN, ac, ac["sasa"] >= EXPOSED_MIN, WIN[0] <= dcen <= WIN[1]))
                lst.sort(key=lambda x: x[0])
                for dcen, dN, ac, exposed, inwin in lst:
                    pair_rows.append(dict(
                        species=sp, groove=groove, cation_chain=c, cation_mature=a, cation_auth=int(r.auth_resnum), cation=r.residue, cation_face=r.face,
                        cation_rSASA_pct=round(float(rs.loc[(c, a)].rsasa_trimer_pct), 1),
                        acceptor_chain=ac["chain"], acceptor_mature=ac["mature"], acceptor_auth=ac["auth"], acceptor_residue=ac["residue"],
                        acceptor_atom=ac["atom"], acceptor_kind=ac["kind"], acceptor_face=ac["face"], acceptor_conserved_human_mouse=ac["conserved"],
                        acceptor_atom_SASA_A2=round(ac["sasa"], 1), acceptor_exposed=exposed,
                        dist_cation_centre_A=round(dcen, 2), dist_nearest_cationic_N_A=round(dN, 2), in_4_7A_window=inwin))
                lin_atom = np.zeros(len(atoms), bool)
                for (cc, aa) in lining:
                    lin_atom |= (atoms.chain_id == cc) & (atoms.res_id == aa)
                dd = np.linalg.norm(pts - cen, axis=1)
                msk = (dd >= WIN[0]) & (dd <= WIN[1]) & lin_atom[pidx]
                sum_rows.append(dict(
                    species=sp, groove=groove, cation_chain=c, cation_mature=a, cation_auth=int(r.auth_resnum), cation=r.residue, cation_face=r.face,
                    cation_rSASA_pct=round(float(rs.loc[(c, a)].rsasa_trimer_pct), 1),
                    n_exposed_acceptor_atoms_in_4_7A_window=sum(1 for x in lst if x[3] and x[4]),
                    n_exposed_acceptor_atoms_within_10A=sum(1 for x in lst if x[3]),
                    nearest_exposed_acceptor=("; ".join(f"{x[2]['chain']}:{x[2]['residue']}{x[2]['mature']}.{x[2]['atom']} {x[0]:.1f} A" for x in [y for y in lst if y[3]][:3]) or "none"),
                    groove_lining_SAS_area_4_7A_A2=round(float(pw[msk].sum()), 1)))
    pd.DataFrame(res_rows).to_csv(os.path.join(PH, "ph_opportunity_residues.tsv"), sep="\t", index=False)
    pd.DataFrame(pair_rows).to_csv(os.path.join(PH, "ph_opportunity_cation_acceptor_pairs.tsv"), sep="\t", index=False)
    sm = pd.DataFrame(sum_rows)
    sm.to_csv(os.path.join(PH, "ph_opportunity_summary.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 90)
    print(sm.to_string(index=False))
    rr = pd.DataFrame(res_rows)
    print(rr[(rr.species == "human") & (rr.groove == "A-B")][["chain", "face", "mature_position", "residue", "other_species_residue", "identical_human_mouse", "in_TNFR1_footprint", "in_TNFR2_footprint",
                                                           "rSASA_trimer_pct", "PROPKA_pKa_trimer", "category", "exposed_polar_sidechain_atoms", "exposed_backbone_atoms"]].to_string(index=False))


if __name__ == "__main__":
    main()
