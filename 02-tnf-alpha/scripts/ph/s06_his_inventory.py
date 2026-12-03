#!/usr/bin/env python
"""TASK I step 2: histidine inventory of the human and mouse TNF trimers -> targets/ph/his_inventory.tsv

Per His (3 chains x 3 His per species): numbering (mature = residue number in the structure files; PDB auth of the source entry), aligned residue in the
other species, rSASA (trimer / isolated protomer), imidazole-ring SASA, neighbours within 5 A of the imidazole ring, nearest cationic / anionic groups,
N/O atoms within 3.5 A of ND1/NE2, PROPKA pKa (trimer / monomer), and the relation to the three receptor grooves (footprint of TNFR1/TNFR2, see groove_ph.py).
"""
import os
import sys
import numpy as np
import pandas as pd
import biotite.structure as struc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom_ph import *   # noqa

RING = ["CG", "ND1", "CD2", "CE1", "NE2"]


def atom_sasa(atoms):
    return struc.sasa(atoms, probe_radius=PROBE, point_number=SASA_POINTS)


def main():
    pk = pd.read_csv(os.path.join(PH, "propka_pkas_extended_all_variants.tsv"), sep="\t")
    gr = pd.read_csv(os.path.join(PH, "groove_residues.tsv"), sep="\t")
    h2m, m2h = load_alignment()
    rows = []
    for model in PRIMARY_MODELS:
        sp, stem = MODELS[model]
        atoms = load_atoms(os.path.join(INP, stem + ".pdb"))
        sas_t = atom_sasa(atoms)
        sas_m = np.zeros_like(sas_t)
        for c in CHAINS:
            sel = atoms.chain_id == c
            sas_m[sel] = atom_sasa(atoms[sel])
        rs_idx = pd.read_csv(os.path.join(PH, f"residue_sasa_{model}.tsv"), sep="\t").set_index(["chain", "mature_position"])
        xyz, names = atoms.coord, atoms.atom_name

        def lab(i):         # label of atom i: chain:RESNAME<mature>.atom
            return f"{atoms.chain_id[i]}:{atoms.res_name[i]}{int(atoms.res_id[i])}.{names[i]}"
        for c in CHAINS:
            his_pos = sorted(set(int(r) for r, n, ch in zip(atoms.res_id, atoms.res_name, atoms.chain_id) if n == "HIS" and ch == c))
            for pos in his_pos:
                msk = (atoms.chain_id == c) & (atoms.res_id == pos)
                ring_msk = msk & np.isin(names, RING)
                ring_xyz = xyz[ring_msk]
                if sp == "human":
                    pm_, ph_aa, pm_aa = h2m[pos]
                    partner = f"mouse {pm_aa}{pm_}" if pm_ else "mouse gap"
                    identical = (pm_aa == "H")
                else:
                    pm_, pm_aa, ph_aa = m2h[pos]
                    partner = f"human {ph_aa}{pm_}" if pm_ else "human gap"
                    identical = (ph_aa == "H")
                other = ~msk
                d = np.linalg.norm(xyz[other][:, None, :] - ring_xyz[None, :, :], axis=2).min(axis=1)
                close = np.where(d <= 5.0)[0]
                nb = {}
                for ch_, r_, n_, dd in zip(atoms.chain_id[other][close], atoms.res_id[other][close], atoms.res_name[other][close], d[close]):
                    k = (str(ch_), int(r_), str(n_))
                    nb[k] = min(nb.get(k, 99.0), float(dd))
                nb_items = sorted(nb.items(), key=lambda kv: (kv[0][0], kv[0][1]))
                nb_mat = "; ".join(f"{k[0]}:{k[2]}{k[1]}({v:.1f})" for k, v in nb_items)
                nb_auth = "; ".join(f"{k[0]}:{k[2]}{pdb_auth_from_mature(sp, k[1])}({v:.1f})" for k, v in nb_items)

                def nearest(pairs):
                    best = None
                    for i in np.where(other)[0]:
                        if (str(atoms.res_name[i]), str(names[i])) in pairs:
                            dd = float(np.linalg.norm(ring_xyz - xyz[i], axis=1).min())
                            if best is None or dd < best[0]:
                                best = (dd, lab(i))
                    return best
                cat = nearest({("LYS", "NZ"), ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2")})
                ani = nearest(ANION_ATOMS)
                hb = []
                for an in ("ND1", "NE2"):
                    ai = np.where(msk & (names == an))[0][0]
                    for i in np.where(other & np.isin(atoms.element, ["N", "O"]))[0]:
                        dd = float(np.linalg.norm(xyz[i] - xyz[ai]))
                        if dd <= 3.5:
                            hb.append(f"{an}...{lab(i)}({dd:.2f})")
                r_ = rs_idx.loc[(c, pos)]
                p = pk[(pk.variant == model) & (pk.chain == c) & (pk.mature_position == pos) & (pk.residue == "HIS")].iloc[0]
                pdep = pmd = None
                if sp == "human":
                    pdep = pk[(pk.variant == "human_deposited") & (pk.chain == c) & (pk.mature_position == pos) & (pk.residue == "HIS")].iloc[0]
                    pmd = pk[(pk.variant == "human_mouseD143") & (pk.chain == c) & (pk.mature_position == pos) & (pk.residue == "HIS")].iloc[0]
                member, adj, dmin = [], [], {}
                gsub = gr[(gr.model == model) & gr.modelled_in_structure]
                for gname in ("A-B", "B-C", "C-A"):
                    gg = gsub[gsub.groove == gname]
                    in_set = gg[(gg.chain == c) & (gg.mature_position == pos)]
                    if len(in_set):
                        i0 = in_set.iloc[0]
                        member.append(f"{gname}({i0.face}; TNFR1={'Y' if i0.in_TNFR1 else 'N'}, TNFR2={'Y' if i0.in_TNFR2 else 'N'})")
                    best = 99.0
                    for r2 in gg.itertuples():
                        if r2.chain == c and int(r2.mature_position) == pos:
                            continue
                        mm2 = (atoms.chain_id == r2.chain) & (atoms.res_id == int(r2.mature_position))
                        best = min(best, float(np.linalg.norm(xyz[mm2][:, None, :] - ring_xyz[None, :, :], axis=2).min()))
                    dmin[gname] = best
                    if best <= 5.0 and len(in_set) == 0:
                        adj.append(f"{gname}({best:.1f})")
                rows.append(dict(
                    species=sp, chain=c, mature_position=pos, auth_resnum=pdb_auth_from_mature(sp, pos), aligned_partner=partner,
                    his_identical_in_other_species=identical,
                    rSASA_trimer_pct=round(float(r_.rsasa_trimer_pct), 1), rSASA_monomer_pct=round(float(r_.rsasa_monomer_pct), 1),
                    imidazole_SASA_trimer_A2=round(float(sas_t[ring_msk].sum()), 1), imidazole_SASA_monomer_A2=round(float(sas_m[ring_msk].sum()), 1),
                    pKa_trimer=p.pKa_trimer, pKa_monomer=p.pKa_monomer, delta_pKa=p.delta_pKa, propka_buried_pct=p.buried_pct,
                    pKa_trimer_sens_human_deposited_L143=(pdep.pKa_trimer if pdep is not None else np.nan),
                    pKa_trimer_sens_human_mouseD143graft=(pmd.pKa_trimer if pmd is not None else np.nan),
                    nearest_cation=(f"{cat[1]} {cat[0]:.2f} A" if cat else "NA"), nearest_anion=(f"{ani[1]} {ani[0]:.2f} A" if ani else "NA"),
                    nO_within_3p5A_of_ND1_NE2="; ".join(hb) if hb else "none",
                    groove_lining_member="; ".join(member) if member else "no",
                    groove_adjacent_within_5A_of_lining="; ".join(adj) if adj else "no",
                    min_dist_ring_to_lining_A_AB=round(dmin["A-B"], 1), min_dist_ring_to_lining_A_BC=round(dmin["B-C"], 1), min_dist_ring_to_lining_A_CA=round(dmin["C-A"], 1),
                    n_neighbour_residues_5A=len(nb_items), neighbours_5A_mature=nb_mat, neighbours_5A_auth=nb_auth))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(PH, "his_inventory.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(df[["species", "chain", "mature_position", "auth_resnum", "aligned_partner", "rSASA_trimer_pct", "rSASA_monomer_pct", "imidazole_SASA_trimer_A2",
              "pKa_trimer", "pKa_monomer", "groove_lining_member", "groove_adjacent_within_5A_of_lining", "nearest_cation", "nearest_anion"]].to_string(index=False))


if __name__ == "__main__":
    main()
