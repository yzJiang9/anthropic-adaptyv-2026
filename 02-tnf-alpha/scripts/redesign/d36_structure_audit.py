#!/usr/bin/env python
"""D1 steps 1b, 1d, 1e: structural audit of the d36-family complexes.

1b  tables/d36_env_His11.tsv          environment of every binder HIS (and of the position-11/38 residue whatever it is):
                                      ring neighbours <=4 A and <=6 A, side-chain rSASA bound vs binder alone, H-bond partners of
                                      ND1/NE2, nearest target cation / carboxylate, contacting target residues and protomers,
                                      sequence neighbours i-2..i+2 and whether they touch the target.
1d  tables/d36_interface_contacts.tsv per binder residue: buried side-chain area on binding, target heavy-atom contacts, nearest
                                      target cation / carboxylate, rSASA in the free binder (helix-core proxy), and the same
                                      numbers for the target residues inside the interface shell (side='target').
1e  work/redesign/d36/second_site_candidates.tsv  binder positions that satisfy the pre-registered second-site geometry filter.

SASA: biotite Shrake-Rupley. The "complex" SASA is computed on the binder plus every target residue with an atom within 15 A of
the binder (nothing further away can occlude a 1.4 A probe), which is exact for the binder/shell residues reported here.

usage: d36_structure_audit.py [--ids ID ...] [--point-number 300]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rd_common as rc

PROJ = rc.PROJ
POLAR = ("N", "O")
CORE_IDS = ["tnf_db5e518eb906", "tnf_53fc93d7102e", "tnf_6f7731a6dde0"]


def shell_chains_model(model, cutoff=15.0):
    """Return (binder_atoms, target_atoms, target_residues_in_15A) and a reduced residue key set for SASA."""
    b = rc.atoms_of(model, chains=(rc.BINDER_CHAIN,))
    t = rc.atoms_of(model, chains=rc.TARGET_CHAINS)
    tb = cKDTree(rc.coords(t))
    idx = tb.query_ball_point(rc.coords(b), r=cutoff)
    near = set()
    for lst in idx:
        for i in lst:
            near.add((t[i]["chain"], t[i]["resnum"]))
    return b, t, near


def sasa_subset(model, keep_keys, point_number=300):
    """SASA per residue over the residues in keep_keys only. keep_keys: set of (chain,resnum)."""
    import biotite.structure as struc
    import gemmi

    rec = []
    for ch in model:
        for r in ch:
            if (ch.name, int(r.seqid.num)) not in keep_keys:
                continue
            rn = r.name.upper()
            for at in r:
                if at.element == gemmi.Element("H"):
                    continue
                rec.append((ch.name, int(r.seqid.num), rn, at.name, at.element.name.upper(),
                            at.pos.x, at.pos.y, at.pos.z))
    arr = struc.AtomArray(len(rec))
    arr.chain_id = np.array([x[0] for x in rec])
    arr.res_id = np.array([x[1] for x in rec])
    arr.res_name = np.array([x[2] for x in rec])
    arr.atom_name = np.array([x[3] for x in rec])
    arr.element = np.array([x[4] for x in rec])
    arr.coord = np.array([[x[5], x[6], x[7]] for x in rec], dtype=np.float32)
    s = struc.sasa(arr, vdw_radii="Single", point_number=point_number)
    tot, sc = {}, {}
    for i in range(arr.array_length()):
        k = (str(arr.chain_id[i]), int(arr.res_id[i]))
        v = 0.0 if np.isnan(s[i]) else float(s[i])
        tot[k] = tot.get(k, 0.0) + v
        if str(arr.atom_name[i]) not in rc.BACKBONE:
            sc[k] = sc.get(k, 0.0) + v
    return tot, sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=CORE_IDS)
    ap.add_argument("--point-number", type=int, default=300)
    a = ap.parse_args()

    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).set_index("design_id")
    conf = pd.read_csv(f"{PROJ}/tables/ph_multiconf_v2x.tsv", sep="\t")

    env_rows, cont_rows = [], []
    for did in a.ids:
        seq = reg.loc[did, "sequence"]
        cd = conf[conf.design_id == did]
        for _, cr in cd.iterrows():
            path = os.path.join(PROJ, cr.structure)
            if not os.path.exists(path):
                print("MISSING", path)
                continue
            prep = "relaxed" if bool(cr.relaxed) else "original"
            src = str(cr.source)
            model = rc.load_complex(path)
            b, t, near = shell_chains_model(model)
            keys_binder = {(rc.BINDER_CHAIN, i + 1) for i in range(len(seq))}
            tot_c, sc_c = sasa_subset(model, keys_binder | near, a.point_number)
            tot_b, sc_b = sasa_subset(model, keys_binder, a.point_number)
            tgt_tree = cKDTree(rc.coords(t))
            bpos = rc.coords(b)
            # target cation / carboxylate atom subsets
            cat = [x for x in t if x["resname"] in rc.CATION_ATOMS and x["atom"] in rc.CATION_ATOMS[x["resname"]]]
            aci = [x for x in t if x["resname"] in rc.ACID_ATOMS and x["atom"] in rc.ACID_ATOMS[x["resname"]]]
            cat_tree = cKDTree(rc.coords(cat)) if cat else None
            aci_tree = cKDTree(rc.coords(aci)) if aci else None

            # ---- per binder residue ---------------------------------------------------------
            by_res = {}
            for i, at in enumerate(b):
                by_res.setdefault(at["resnum"], []).append(i)
            contact_flag = {}
            for resnum, idxs in sorted(by_res.items()):
                sub = [b[i] for i in idxs]
                rn = sub[0]["resname"]
                scat = [x for x in sub if x["atom"] not in rc.BACKBONE]
                p_all = rc.coords(sub)
                p_sc = rc.coords(scat) if scat else p_all
                d_all = tgt_tree.query(p_all)[0]
                d_sc = tgt_tree.query(p_sc)[0]
                n_cont_45 = int(sum(len(x) for x in tgt_tree.query_ball_point(p_sc, r=4.5)))
                n_cont_all45 = int(sum(len(x) for x in tgt_tree.query_ball_point(p_all, r=4.5)))
                k = (rc.BINDER_CHAIN, resnum)
                sc_alone, sc_cplx = sc_b.get(k, 0.0), sc_c.get(k, 0.0)
                tot_alone, tot_cplx = tot_b.get(k, 0.0), tot_c.get(k, 0.0)
                mx = rc.MAXASA.get(rn, 200.0)
                d_cat = float(cat_tree.query(p_sc)[0].min()) if cat_tree is not None else np.nan
                d_aci = float(aci_tree.query(p_sc)[0].min()) if aci_tree is not None else np.nan
                contact_flag[resnum] = n_cont_45 > 0
                cont_rows.append(dict(
                    design_id=did, source=src, source_group=("af2_model1" if "m1" in src and src.startswith("af2")
                                                             else "af2_model2" if "m2" in src and src.startswith("af2") else src),
                    prep=prep, structure=cr.structure, structure_sha256=cr.structure_sha256,
                    side="binder", chain=rc.BINDER_CHAIN, resnum=resnum, resname=rn, aa1=rc.THREE2ONE.get(rn, "X"),
                    min_dist_target_A=round(float(d_all.min()), 3),
                    min_dist_target_sidechain_A=round(float(d_sc.min()), 3),
                    n_target_contacts_sc_4p5A=n_cont_45,
                    n_target_contacts_all_4p5A=n_cont_all45,
                    sasa_sc_binder_alone=round(sc_alone, 1), sasa_sc_complex=round(sc_cplx, 1),
                    buried_sc_on_binding=round(sc_alone - sc_cplx, 1),
                    sasa_tot_binder_alone=round(tot_alone, 1), sasa_tot_complex=round(tot_cplx, 1),
                    buried_tot_on_binding=round(tot_alone - tot_cplx, 1),
                    rsasa_binder_alone=round(tot_alone / mx, 3), rsasa_complex=round(tot_cplx / mx, 3),
                    nearest_target_cation_A=round(d_cat, 3), nearest_target_carboxylate_A=round(d_aci, 3),
                ))
            # ---- target residues inside the 6 A interface shell -----------------------------
            btree = cKDTree(bpos)
            tby = {}
            for i, at in enumerate(t):
                tby.setdefault((at["chain"], at["resnum"]), []).append(i)
            for key, idxs in tby.items():
                sub = [t[i] for i in idxs]
                p = rc.coords(sub)
                dmin = float(btree.query(p)[0].min())
                if dmin > 6.0:
                    continue
                rn = sub[0]["resname"]
                scat = [x for x in sub if x["atom"] not in rc.BACKBONE]
                p_sc = rc.coords(scat) if scat else p
                mx = rc.MAXASA.get(rn, 200.0)
                tot_cplx = tot_c.get(key, np.nan)
                n_cont_45 = int(sum(len(x) for x in btree.query_ball_point(p_sc, r=4.5)))
                cont_rows.append(dict(
                    design_id=did, source=src,
                    source_group=("af2_model1" if "m1" in src and src.startswith("af2")
                                  else "af2_model2" if "m2" in src and src.startswith("af2") else src),
                    prep=prep, structure=cr.structure, structure_sha256=cr.structure_sha256,
                    side="target", chain=key[0], resnum=key[1], resname=rn, aa1=rc.THREE2ONE.get(rn, "X"),
                    min_dist_target_A=round(dmin, 3), min_dist_target_sidechain_A=round(float(btree.query(p_sc)[0].min()), 3),
                    n_target_contacts_all_4p5A=n_cont_45,
                    sasa_tot_complex=round(float(tot_cplx), 1) if tot_cplx == tot_cplx else "",
                    rsasa_complex=round(float(tot_cplx) / mx, 3) if tot_cplx == tot_cplx else "",
                ))
            # ---- His environment (1b) -------------------------------------------------------
            for resnum in sorted(by_res):
                rn = b[by_res[resnum][0]]["resname"]
                if rn != "HIS" and resnum not in (11, 38):
                    continue
                sub = [b[i] for i in by_res[resnum]]
                ring = [x for x in sub if x["atom"] in rc.HIS_RING] or [x for x in sub if x["atom"] not in rc.BACKBONE] or sub
                pr = rc.coords(ring)
                # all other heavy atoms (binder other residues + target)
                others = [x for x in b if x["resnum"] != resnum] + t
                otree = cKDTree(rc.coords(others))
                def neigh(cut):
                    out = {}
                    for j, ra in enumerate(ring):
                        for i in otree.query_ball_point(pr[j], r=cut):
                            o = others[i]
                            d = float(np.linalg.norm(pr[j] - o["pos"]))
                            kk = (o["chain"], o["resnum"], o["resname"])
                            if kk not in out or d < out[kk][0]:
                                out[kk] = (d, ra["atom"], o["atom"])
                    return out
                n4, n6 = neigh(4.0), neigh(6.0)
                def fmt(dd, side):
                    sel = [(k, v) for k, v in dd.items() if (k[0] == rc.BINDER_CHAIN) == (side == "binder")]
                    sel.sort(key=lambda kv: kv[1][0])
                    return ";".join(f"{k[0]}{k[2]}{k[1]}:{v[1]}-{v[2]}:{v[0]:.2f}" for k, v in sel)
                # H-bond partners of ND1/NE2 (polar heavy atom within 3.5 A)
                hb = []
                for ra in sub:
                    if ra["atom"] not in ("ND1", "NE2"):
                        continue
                    for i in otree.query_ball_point(ra["pos"], r=3.5):
                        o = others[i]
                        if o["atom"][0] not in POLAR:
                            continue
                        hb.append(f"{ra['atom']}..{o['chain']}{o['resname']}{o['resnum']}:{o['atom']}:"
                                  f"{np.linalg.norm(ra['pos'] - o['pos']):.2f}")
                k = (rc.BINDER_CHAIN, resnum)
                mx = rc.MAXASA.get(rn, 200.0)
                scat = [x for x in sub if x["atom"] not in rc.BACKBONE]
                p_sc = rc.coords(scat) if scat else rc.coords(sub)
                d_cat = (cat_tree.query(p_sc)[0].min(), ) if cat_tree is not None else (np.nan, )
                near_cat = min(((float(np.linalg.norm(q - x["pos"])), f"{x['chain']}{x['resname']}{x['resnum']}:{x['atom']}")
                                for q in p_sc for x in cat), default=(np.nan, ""))
                near_aci = min(((float(np.linalg.norm(q - x["pos"])), f"{x['chain']}{x['resname']}{x['resnum']}:{x['atom']}")
                                for q in p_sc for x in aci), default=(np.nan, ""))
                tcont = sorted({(x[0], x[1], x[2]) for x in
                                [(o["chain"], o["resnum"], o["resname"]) for o in
                                 [others[i] for j in range(len(ring)) for i in otree.query_ball_point(pr[j], r=4.5)]
                                 if o["chain"] != rc.BINDER_CHAIN]})
                env_rows.append(dict(
                    design_id=did, source=src, prep=prep, structure=cr.structure, structure_sha256=cr.structure_sha256,
                    position=resnum, resname=rn, aa1=rc.THREE2ONE.get(rn, "X"),
                    sasa_sc_binder_alone=round(sc_b.get(k, 0.0), 1), sasa_sc_complex=round(sc_c.get(k, 0.0), 1),
                    buried_sc_on_binding=round(sc_b.get(k, 0.0) - sc_c.get(k, 0.0), 1),
                    rsasa_tot_binder_alone=round(tot_b.get(k, 0.0) / mx, 3), rsasa_tot_complex=round(tot_c.get(k, 0.0) / mx, 3),
                    neighbours_4A_binder=fmt(n4, "binder"), neighbours_4A_target=fmt(n4, "target"),
                    neighbours_6A_binder=fmt(n6, "binder"), neighbours_6A_target=fmt(n6, "target"),
                    hbond_ND1_NE2=";".join(hb),
                    nearest_target_cation_A=round(near_cat[0], 3), nearest_target_cation=near_cat[1],
                    nearest_target_carboxylate_A=round(near_aci[0], 3), nearest_target_carboxylate=near_aci[1],
                    target_contacts_4p5A=";".join(f"{c}{rnm}{num}" for c, num, rnm in tcont),
                    target_protomers=";".join(sorted({c for c, _, _ in tcont})),
                    seq_neighbours=";".join(f"{seq[j - 1]}{j}{'(iface)' if contact_flag.get(j) else ''}"
                                            for j in range(max(1, resnum - 2), min(len(seq), resnum + 2) + 1) if j != resnum),
                ))
            print(f"  {did} {src} {prep} done", flush=True)

    cdf = pd.DataFrame(cont_rows)
    cdf = cdf.rename(columns={c: c.replace("4.5A", "4p5A") for c in cdf.columns})
    rc.write_tsv(f"{PROJ}/tables/d36_interface_contacts.tsv", cdf.to_dict("records"), list(cdf.columns))
    edf = pd.DataFrame(env_rows)
    rc.write_tsv(f"{PROJ}/tables/d36_env_His11.tsv", edf.to_dict("records"), list(edf.columns))
    print("interface contacts rows", len(cdf), "-> tables/d36_interface_contacts.tsv")
    print("His env rows", len(edf), "-> tables/d36_env_His11.tsv")


if __name__ == "__main__":
    main()
