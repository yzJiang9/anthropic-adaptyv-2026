#!/usr/bin/env python
"""D4 STEP 3: internal His-network analysis for the binder histidines of the d36 family.

Pre-registered rules: reports/redesign_20261010/D4_preregistration.md section 6.

Design set = every member of the d36 family (root_id == tnf_d36de8bb58d8) in tables/unified_candidates.tsv that
contains at least one H and is AF2-human-joint-strong (af2_h_joint_strong, i.e. both AF2 human models ipSAE >= 0.65
and mean iPAE <= 7).  No further selection is applied.

Structures: the canonical AF2 human fused_template complexes model_1 and model_2 (two independent cluster sources per
rules v4 section 2); the seed-1 reruns (af2_s1_*) and file duplicates are NOT independent and are skipped.
Free state: (a) the binder chain cut out of the SAME complex coordinates, (b) the independent ESMFold monomer
prediction novelty/*/work/esm/<design_id>.pdb when present.

Per His:  SASA / rSASA (Shrake-Rupley, biotite, vdw_radii='Single'), buried fraction on binding,
distance of the side chain to the target, neighbours within 4 and 6 A classified by chemical type,
polar partners within 3.5 A (side-chain ring N to any N/O), polar-network flag (>= 2 polar partners),
interface_vs_internal classification, chi1/chi2.

usage: probe_his_network.py [--out tables/internal_his_network_v1.tsv] [--ids-out work/redesign/probe/his_network_designs.txt]
"""
import argparse
import csv
import hashlib
import math
import os
import sys

import numpy as np
import gemmi
import pandas as pd
import biotite.structure as bs
import biotite.structure.io.pdbx as pdbx
import biotite.structure.io.pdb as pdbio

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/quality")
import structure_index as si  # noqa: E402  (read-only API exposed by R1a)

TARGETS = ("A", "B", "C")
BINDER = "Z"
HIS_NAMES = {"HIS", "HNEU", "HCAT", "HID", "HIE", "HIP"}
RING = ("CG", "ND1", "CD2", "CE1", "NE2")
SIDECHAIN = ("CB",) + RING
# Tien et al. 2013 theoretical maximum ASA for His (A^2); only used to express SASA as a fraction.
MAXASA_HIS = 194.0
ACID_ATOMS = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}
BASE_ATOMS = {("LYS", "NZ"), ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2"),
              ("HIS", "ND1"), ("HIS", "NE2"), ("HNEU", "ND1"), ("HNEU", "NE2"), ("HCAT", "ND1"), ("HCAT", "NE2")}
HYDROXYL = {("SER", "OG"), ("THR", "OG1"), ("TYR", "OH")}
AMIDE = {("ASN", "OD1"), ("ASN", "ND2"), ("GLN", "OE1"), ("GLN", "NE2")}
AROMATIC_RES = {"PHE", "TYR", "TRP", "HIS", "HNEU", "HCAT"}
AROMATIC_ATOMS = {"CG", "CD1", "CD2", "CE1", "CE2", "CE3", "CZ", "CZ2", "CZ3", "CH2", "ND1", "NE1", "NE2"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bt(path):
    if path.endswith(".cif") or path.endswith(".mmcif"):
        f = pdbx.CIFFile.read(path)
        a = pdbx.get_structure(f, model=1)
    else:
        f = pdbio.PDBFile.read(path)
        a = pdbio.get_structure(f, model=1)
    return a[~np.isin(a.element, ["H", "D"])]


def sasa_of(arr):
    """Shrake-Rupley per-atom SASA (A^2) for one structure; computed ONCE per structure and reused per residue."""
    return bs.sasa(arr, vdw_radii="Single", point_number=200)


def residue_sasa(arr, sasa_arr, chain, resid):
    """SASA (A^2) summed over the heavy atoms of one residue, in the context the sasa_arr was computed in."""
    m = (arr.chain_id == chain) & (arr.res_id == resid)
    return float(np.nansum(sasa_arr[m]))


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    x, y = np.dot(v, w), np.dot(np.cross(b1n, v), w)
    return float(math.degrees(math.atan2(y, x)))


def classify(resname, atomname, chain):
    k = (resname, atomname)
    if k in ACID_ATOMS:
        return "acid"
    if k in BASE_ATOMS:
        return "base"
    if atomname in ("O", "OXT"):
        return "bb_carbonyl"
    if atomname == "N":
        return "bb_NH"
    if k in HYDROXYL:
        return "hydroxyl"
    if k in AMIDE:
        return "amide"
    if resname in AROMATIC_RES and atomname in AROMATIC_ATOMS:
        return "aromatic"
    return "other"


def analyse_his(model, chain_name, ordinal, label, path_for_sha, bt_complex, sasa_complex, bt_binder, sasa_binder):
    """ordinal = 1-based index of the residue inside chain_name (design numbering)."""
    ch = model[chain_name]
    res = [r for r in ch]
    if ordinal > len(res):
        return dict(note=f"chain {chain_name} has only {len(res)} residues")
    r = res[ordinal - 1]
    out = dict(resname_in_structure=r.name, resnum_in_structure=int(r.seqid.num))
    if r.name not in HIS_NAMES:
        out["note"] = f"residue {ordinal} of chain {chain_name} is {r.name}, not a His"
        return out
    sc = {a.name: np.array(a.pos.tolist()) for a in r if a.element.name != "H"}
    sc_atoms = [(n, p) for n, p in sc.items() if n in SIDECHAIN]
    if len(sc_atoms) < 5:
        out["note"] = f"only {len(sc_atoms)} side-chain heavy atoms present"
    # chi1 / chi2
    try:
        out["chi1_deg"] = round(dihedral(sc["N"], sc["CA"], sc["CB"], sc["CG"]), 1)
        out["chi2_deg"] = round(dihedral(sc["CA"], sc["CB"], sc["CG"], sc["ND1"]), 1)
    except KeyError:
        out["chi1_deg"] = out["chi2_deg"] = None
    # neighbours
    ns = gemmi.NeighborSearch(model, gemmi.UnitCell(), 7).populate()
    near4, near6, partners, tgt_dists = set(), set(), [], []
    counts = dict.fromkeys(["acid", "base", "bb_carbonyl", "bb_NH", "hydroxyl", "amide", "aromatic", "other"], 0)
    counts6_arom = 0
    seen4, seen6 = set(), set()
    for n, p in sc_atoms:
        pos = gemmi.Position(*p)
        for mk in ns.find_atoms(pos, "\0", radius=6.0):
            cra = mk.to_cra(model)
            if cra.atom.element.name == "H":
                continue
            if cra.chain.name == chain_name and int(cra.residue.seqid.num) == int(r.seqid.num):
                continue
            d = pos.dist(cra.atom.pos)
            key = (cra.chain.name, int(cra.residue.seqid.num), cra.atom.name)
            rkey = (cra.chain.name, int(cra.residue.seqid.num), cra.residue.name)
            if d <= 6.0:
                near6.add(rkey)
                if key not in seen6:
                    seen6.add(key)
                    if cra.residue.name in AROMATIC_RES and cra.atom.name in AROMATIC_ATOMS:
                        counts6_arom += 1
            if d <= 4.0:
                near4.add(rkey)
                seen4.add(key)
            if cra.chain.name in TARGETS:
                tgt_dists.append(d)
    # polar partners of the ring nitrogens (<= 3.5 A to any N/O)
    for n in ("ND1", "NE2"):
        if n not in sc:
            continue
        pos = gemmi.Position(*sc[n])
        for mk in ns.find_atoms(pos, "\0", radius=3.5):
            cra = mk.to_cra(model)
            if cra.atom.element.name not in ("N", "O"):
                continue
            if cra.chain.name == chain_name and int(cra.residue.seqid.num) == int(r.seqid.num):
                continue
            d = pos.dist(cra.atom.pos)
            if d > 3.5:
                continue
            cls = classify(cra.residue.name, cra.atom.name, cra.chain.name)
            partners.append(f"{cra.chain.name}:{cra.residue.name}{cra.residue.seqid.num}:{cra.atom.name}:{cls}:{d:.2f}")
            counts[cls] += 1
    out["n_heavy_res_within_4A"] = len(near4)
    out["n_heavy_res_within_6A"] = len(near6)
    out["n_atoms_within_4A"] = len(seen4)
    out["n_atoms_within_6A"] = len(seen6)
    out["n_aromatic_atoms_within_6A"] = counts6_arom
    out["min_dist_sidechain_to_target_A"] = round(min(tgt_dists), 2) if tgt_dists else None
    out["n_target_atoms_within_6A"] = sum(1 for d in tgt_dists if d <= 6.0)
    out["polar_partners_3.5A"] = ";".join(sorted(partners)) or "none"
    out["n_polar_partners"] = len(partners)
    for k, v in counts.items():
        out[f"n_partner_{k}"] = v
    out["is_polar_network"] = bool(len(partners) >= 2)
    # SASA
    rid = int(r.seqid.num)
    out["sasa_complex_A2"] = round(residue_sasa(bt_complex, sasa_complex, chain_name, rid), 1) if bt_complex is not None else None
    out["sasa_free_cut_A2"] = round(residue_sasa(bt_binder, sasa_binder, chain_name, rid), 1) if bt_binder is not None else None
    for k in ("complex", "free_cut"):
        v = out[f"sasa_{k}_A2"]
        out[f"rsasa_{k}"] = round(v / MAXASA_HIS, 3) if v is not None else None
    if out["sasa_complex_A2"] is not None and out["sasa_free_cut_A2"] not in (None, 0.0):
        out["buried_frac_on_binding"] = round(1.0 - out["sasa_complex_A2"] / out["sasa_free_cut_A2"], 3)
    else:
        out["buried_frac_on_binding"] = None
    # classification (pre-registered)
    md = out["min_dist_sidechain_to_target_A"]
    rs = out["rsasa_complex"]
    if md is not None and md <= 5.0:
        out["interface_vs_internal"] = "interface"
    elif rs is not None and rs <= 0.15:
        out["interface_vs_internal"] = "internal_buried"
    else:
        out["interface_vs_internal"] = "internal_exposed"
    out["structure_sha256"] = sha256_file(path_for_sha)
    out["structure"] = os.path.relpath(path_for_sha, PROJ)
    out["structure_source"] = label
    return out


def esm_path(design_id):
    import glob
    g = sorted(glob.glob(f"{PROJ}/novelty/*/work/esm/{design_id}.pdb"))
    return g[0] if g else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{PROJ}/tables/internal_his_network_v1.tsv")
    ap.add_argument("--ids-out", default=f"{PROJ}/work/redesign/probe/his_network_designs.txt")
    a = ap.parse_args()

    u = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", low_memory=False)
    fam = u[(u.root_id == "tnf_d36de8bb58d8") & (u.af2_h_joint_strong == True)].copy()  # noqa: E712
    fam["his"] = fam.sequence.map(lambda s: [i + 1 for i, c in enumerate(s) if c == "H"])
    fam = fam[fam.his.map(len) > 0].sort_values("af2_h_ipsae_min", ascending=False)
    ids = list(fam.design_id)
    with open(a.ids_out, "w") as fh:
        fh.write("\n".join(ids) + "\n")
    print(f"{len(ids)} d36-family AF2-joint-strong designs with >=1 His")

    af2 = si.af2_for(ids, species=("human",))
    by_design = {}
    for x in af2:
        if not x["canonical"] or not x["exists"] or x["seed"] != 0:
            continue                                     # skip file duplicates and the seed-1 reruns (not independent)
        by_design.setdefault(x["design_id"], {})[f"af2_m{x['model']}"] = x["path"]

    rows = []
    for _, d in fam.iterrows():
        did = d.design_id
        ep = esm_path(did)
        esm_sasa = {}
        if ep:
            try:
                bt_e = load_bt(ep); s_e = sasa_of(bt_e)
                st_e = gemmi.read_structure(ep)
                st_e.setup_entities()
                me = st_e[0]
                cn = me[0].name
                res_e = [r for r in me[cn]]
                for pos in d.his:
                    if pos <= len(res_e):
                        rid = int(res_e[pos - 1].seqid.num)
                        s = residue_sasa(bt_e, s_e, cn, rid)
                        esm_sasa[pos] = (round(s, 1), round(s / MAXASA_HIS, 3), res_e[pos - 1].name)
            except Exception as e:
                esm_sasa = {p: (None, None, f"ERR:{str(e)[:40]}") for p in d.his}
        for label, path in sorted(by_design.get(did, {}).items()):
            try:
                st = gemmi.read_structure(path)
                st.setup_entities()
                model = st[0]
                bt_c = load_bt(path)
                s_c = sasa_of(bt_c)
                bt_b = bt_c[bt_c.chain_id == BINDER]
                s_b = sasa_of(bt_b)
            except Exception as e:
                rows.append(dict(design_id=did, his_pos=None, structure_source=label, note=f"load error: {str(e)[:80]}"))
                continue
            for pos in d.his:
                rec = dict(design_id=did, n_his_in_design=len(d.his), his_pos=pos,
                           af2_h_ipsae_min=round(float(d.af2_h_ipsae_min), 4), af2_h_ipae_mean=round(float(d.af2_h_ipae_mean), 3),
                           sequence_len=len(d.sequence))
                rec.update(analyse_his(model, BINDER, pos, label, path, bt_c, s_c, bt_b, s_b))
                if pos in esm_sasa:
                    rec["sasa_free_esm_A2"], rec["rsasa_free_esm"], rec["resname_esm"] = esm_sasa[pos]
                    rec["esm_monomer"] = os.path.relpath(ep, PROJ)
                else:
                    rec["sasa_free_esm_A2"] = rec["rsasa_free_esm"] = rec["resname_esm"] = rec["esm_monomer"] = None
                rows.append(rec)
        if did not in by_design:
            rows.append(dict(design_id=did, his_pos=None, structure_source="none", note="no canonical AF2 human complex found"))

    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    order = ["design_id", "n_his_in_design", "his_pos", "structure_source", "interface_vs_internal",
             "min_dist_sidechain_to_target_A", "rsasa_complex", "rsasa_free_cut", "rsasa_free_esm",
             "buried_frac_on_binding", "n_polar_partners", "is_polar_network", "polar_partners_3.5A"]
    cols = [c for c in order if c in cols] + [c for c in cols if c not in order]
    tmp = a.out + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, a.out)
    df = pd.DataFrame(rows)
    print(f"wrote {len(rows)} rows -> {os.path.relpath(a.out, PROJ)}")
    if "interface_vs_internal" in df:
        print("\nclassification counts by His position:")
        print(df.groupby(["his_pos", "interface_vs_internal"], dropna=False).size().to_string())
        print("\npolar network (>=2 partners) by His position:")
        print(df.groupby(["his_pos", "is_polar_network"], dropna=False).size().to_string())
        pd.set_option("display.width", 250)
        print("\nmedian per His position:")
        print(df.groupby("his_pos")[["min_dist_sidechain_to_target_A", "rsasa_complex", "rsasa_free_cut", "rsasa_free_esm",
                                     "buried_frac_on_binding", "n_polar_partners"]].median().round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
