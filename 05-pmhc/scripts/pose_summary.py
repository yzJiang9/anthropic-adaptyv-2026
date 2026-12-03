#!/usr/bin/env python3
"""Pose summary of binders in their Boltz-2 G12D models: which peptide positions / HLA residues / binder residues form the interface, and how consistent that is.
    pose_summary.py --binders name1 name2 ... --posneg analysis/pos_neg_D1_shard*_s??.tsv --out analysis/pose_summary_D1.tsv [--template none] [--freq 0.5]
For each binder: models = all G12D models of the chosen template mode; a residue / position counts as 'consistent' when it contacts the binder (heavy atoms <= 5 A)
in >= --freq of the models.  Chain roles from sequences; binder residue numbers are the binder's own 1-based indices."""
import argparse, sys, json
from pathlib import Path
import numpy as np, pandas as pd, gemmi
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import pmhc_checks as C
ap = argparse.ArgumentParser(); ap.add_argument("--binders", nargs="+", required=True); ap.add_argument("--posneg", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--template", default="none"); ap.add_argument("--freq", type=float, default=0.5); ap.add_argument("--state", default="G12D")
a = ap.parse_args()
d = pd.concat([pd.read_csv(p, sep="\t") for p in a.posneg], ignore_index=True)
d = d[(d.state == a.state) & (d.template_mode == a.template) & d.binder.isin(a.binders) & d.status.isin(["ok", "ok_partial"])]
rows = []
for b, g in d.groupby("binder"):
    cnt = dict(pep={}, hla={}, bind_pep={}, bind_hla={}); n = 0; d6 = []
    for _, r in g.iterrows():
        cif = Path(r["cif"]); cif = cif if cif.is_absolute() else ROOT / cif
        ident = C.structure_roles(cif); bch = [c for c, x in ident.items() if x == "BINDER"][0]
        role = {x: c for c, x in ident.items()}
        st = gemmi.read_structure(str(cif)); m = st[0]; ns = gemmi.NeighborSearch(m, st.cell, 5).populate(); n += 1
        seen = dict(pep=set(), hla=set(), bind_pep=set(), bind_hla=set())
        for res in m[bch]:
            for at in res:
                for mk in ns.find_atoms(at.pos, "\0", radius=5.0):
                    cra = mk.to_cra(m); cn = cra.chain.name
                    if cn == role.get("PEPTIDE"): seen["pep"].add(cra.residue.seqid.num); seen["bind_pep"].add(res.seqid.num)
                    elif cn == role.get("HLA"): seen["hla"].add(cra.residue.seqid.num); seen["bind_hla"].add(res.seqid.num)
        for k in seen:
            for x in seen[k]: cnt[k][x] = cnt[k].get(x, 0) + 1
    cons = lambda k: sorted(x for x, v in cnt[k].items() if v / n >= a.freq)
    rows.append(dict(binder=b, n_models=n, peptide_positions=",".join(map(str, cons("pep"))), hla_residues=",".join(map(str, cons("hla"))), binder_residues_on_peptide=",".join(map(str, cons("bind_pep"))),
                     binder_residues_on_hla=len(cons("bind_hla")), pos6_contact_freq=round(cnt["pep"].get(6, 0) / n, 2),
                     pos6_sidechain_dist_median=round(float(g.pos6_min_dist_sidechain.median()), 2) if g.pos6_min_dist_sidechain.notna().any() else np.nan,
                     pos6_sidechain_contact_freq=round(float(g.binder_contacts_pos6_sidechain.astype(float).mean()), 2), peptide_contact_share_median=round(float(g.contact_share_PEPTIDE.median()), 3),
                     dSASA_peptide_median=round(float(g.dSASA_binder_PEPTIDE.median()), 0), dSASA_HLA_median=round(float(g.dSASA_binder_HLA.median()), 0)))
out = pd.DataFrame(rows); out.to_csv(a.out, sep="\t", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 45); print(out.to_string(index=False))
