#!/usr/bin/env python3
"""Does the binder sit in the same place in the G12D, WT and peptide-free models?   (review 2026-11-01, D-025)

    state_pose_compare.py --binders b1 b2 ... --posneg analysis/pos_neg_D1_shard?_s??.tsv --out analysis/state_pose_D1.tsv [--template none]

A drop of the binder->target confidence in the peptide-free (or WT) state is not by itself "no binding": the model can also move the binder to another footprint on
HLA.  For every binder and state the script superposes each model on one common HLA frame (C-alpha of HLA residues 1-180, the alpha1/alpha2 platform; reference = first
G12D model) and reports, against the binder's G12D consensus,
  centroid_shift_med   median distance (A) between the binder C-alpha centroid in the state and in the G12D medoid pose (medoid = the G12D model with the smallest summed shift),
  frac_shift_lt6       fraction of the state's models whose centroid lies within 6 A of the G12D medoid centroid,
  hla_footprint_jaccard_med   Jaccard index of the HLA residues within 5 A of the binder (state model vs residues contacted in >= 50 % of the G12D models),
  hla_area_med         buried binder/HLA SASA (from the aggregation tables).
Reading: low shift + high Jaccard + lower confidence = same footprint, weaker; high shift or low Jaccard = the model relocates the binder (the confidence drop then says the G12D pose
is not recovered, not that binding vanishes).  Predicted poses only."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, gemmi
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import pmhc_checks as C

ap = argparse.ArgumentParser(); ap.add_argument("--binders", nargs="+", required=True); ap.add_argument("--posneg", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--template", default="none"); ap.add_argument("--max-models", type=int, default=20); a = ap.parse_args()
assert not any(str(p).endswith(".summary.tsv") for p in a.posneg)
d = pd.concat([pd.read_csv(p, sep="\t") for p in a.posneg], ignore_index=True)
d = d[d.status.isin(["ok", "ok_partial"]) & (d.template_mode == a.template) & d.binder.isin(a.binders) & d.state.isin(["G12D", "WT", "NOPEP"])]
PLATFORM = range(1, 181)
ref = {}


def pose(cif: Path):
    """-> (HLA platform CA array, binder CA centroid after superposition on the reference frame, set of HLA residues within 5 A of the binder)"""
    st = gemmi.read_structure(str(cif)); m = st[0]
    ident = C.structure_roles(cif); role = {r: c for c, r in ident.items()}; bch = role["BINDER"]; hch = role["HLA"]
    ca = {}
    for res in m[hch]:
        if res.seqid.num in PLATFORM:
            at = res.find_atom("CA", "*")
            if at: ca[res.seqid.num] = at.pos
    return st, m, bch, hch, ca


def frame(ca, key):
    if key not in ref: ref[key] = ca
    r = ref[key]; common = sorted(set(r) & set(ca))
    assert len(common) >= 150, f"only {len(common)} platform CA in common"
    return common, [r[i] for i in common], [ca[i] for i in common]


rows = []
for b, gb in d.groupby("binder"):
    P = {}
    for stt in ("G12D", "WT", "NOPEP"):
        g = gb[gb.state == stt].sort_values(["seed", "sample"]).head(a.max_models); P[stt] = []
        for _, r in g.iterrows():
            cif = Path(r["cif"]); cif = cif if cif.is_absolute() else ROOT / cif
            st, m, bch, hch, ca = pose(cif)
            common, rpos, mpos = frame(ca, b)
            sp = gemmi.superpose_positions(rpos, mpos)         # moves mobile (model) onto reference
            tr = sp.transform
            bca = [tr.apply(at.pos) for res in m[bch] for at in [res.find_atom("CA", "*")] if at]
            cen = np.mean([[p.x, p.y, p.z] for p in bca], axis=0)
            ns = gemmi.NeighborSearch(m, st.cell, 5).populate(); foot = set()
            for res in m[bch]:
                for at in res:
                    for mk in ns.find_atoms(at.pos, "\0", radius=5.0):
                        cra = mk.to_cra(m)
                        if cra.chain.name == hch: foot.add(cra.residue.seqid.num)
            P[stt].append(dict(cen=cen, foot=foot, area=r.get("dSASA_binder_HLA", np.nan), rmsd=sp.rmsd))
    if not P["G12D"]: continue
    cens = np.array([x["cen"] for x in P["G12D"]])
    dm = np.linalg.norm(cens[:, None] - cens[None], axis=-1); med_i = int(dm.sum(axis=1).argmin()); mcen = cens[med_i]
    cnt = {}
    for x in P["G12D"]:
        for r_ in x["foot"]: cnt[r_] = cnt.get(r_, 0) + 1
    cons = {r_ for r_, v in cnt.items() if v / len(P["G12D"]) >= 0.5}
    for stt in ("G12D", "WT", "NOPEP"):
        if not P[stt]: continue
        sh = np.array([np.linalg.norm(x["cen"] - mcen) for x in P[stt]])
        jac = np.array([len(x["foot"] & cons) / max(1, len(x["foot"] | cons)) for x in P[stt]])
        rows.append(dict(binder=b, state=stt, n=len(P[stt]), centroid_shift_med=float(np.median(sh)), frac_shift_lt6=float((sh < 6).mean()),
                         hla_footprint_jaccard_med=float(np.median(jac)), hla_area_med=float(np.nanmedian([x["area"] for x in P[stt]])),
                         max_superposition_rmsd=float(max(x["rmsd"] for x in P[stt])), n_consensus_hla_residues=len(cons)))
out = pd.DataFrame(rows); out.to_csv(a.out, sep="\t", index=False)
pd.set_option("display.width", 220); print(out.round(2).to_string(index=False))
