#!/usr/bin/env python
"""Propose interface histidine variants of OUR OWN de novo candidates (spec section 7: His next to conserved TNF cations).

Principle (Ahn et al. 2025, bioRxiv v1; applicability pH 5.4, effect at pH 6.0 not shown): in the interface a neutral His (pH 7.4) can pack/H-bond;
on protonation (pH 6.0) it is repelled by nearby Lys/Arg -> weaker complex. The opposite arrangement (His next to Asp/Glu) strengthens binding at
low pH and is excluded. Only cations that are IDENTICAL in human and mouse are used (R32, K65, K90, K112 by default), so the switch hypothesis
does not break cross-reactivity.

For each design complex (Boltz-2 refold, full-atom) the script lists binder positions i with
  * not Gly/Pro/Cys, current residue is not Asp/Glu (keeps designed salt bridges), position is an interface position (burial gain >= MIN_BURIAL A^2),
  * side-chain centroid (CB for Ala) within [D_MIN, D_MAX] A of a cation N atom of the selected TNF residues (a His ring could sit 4-6 A from it),
  * target residues within 5 A of the position contain NO Asp/Glu (acid-strengthening risk) - reported, not silently filtered,
and then builds variants with 1, 2 or 3 His (sites on different cations preferred, pairwise C-alpha distance >= 5 A).
Everything is a HYPOTHESIS to be re-predicted; no variant is claimed to switch.
usage: propose_his_variants.py DESIGN_ID SEQUENCE COMPLEX_CIF SIDE_JSON OUT.tsv [--max-variants N]
"""
import argparse, itertools, json, os, sys
import numpy as np
import gemmi
import biotite.structure as bs
import biotite.structure.io.pdbx as pdbx

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import boltzgen_io as bi
from trimer_metrics import is_placeholder

CATIONS = {"R32": ("ARG", 32, ("NE", "NH1", "NH2")), "K65": ("LYS", 65, ("NZ",)), "K90": ("LYS", 90, ("NZ",)), "K112": ("LYS", 112, ("NZ",))}
D_MIN, D_MAX = 3.5, 7.0
MIN_BURIAL = 15.0
SKIP_CUR = set("GPCDEH")
THREE2ONE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")


def sasa_per_residue(st_model, chains=None):
    """per-residue SASA (A^2) by Shrake-Rupley on all non-placeholder heavy atoms of the given chains (biotite, ProtOr radii)."""
    atoms = []
    for c in st_model:
        if chains is not None and c.name not in chains:
            continue
        for r in c:
            for a in r:
                if a.element.name == "H" or is_placeholder(a):
                    continue
                atoms.append((c.name, r.seqid.num, r.name, a.name, a.element.name, a.pos.x, a.pos.y, a.pos.z))
    arr = bs.AtomArray(len(atoms))
    arr.chain_id = np.array([x[0] for x in atoms]); arr.res_id = np.array([x[1] for x in atoms]); arr.res_name = np.array([x[2] for x in atoms])
    arr.atom_name = np.array([x[3] for x in atoms]); arr.element = np.array([x[4] for x in atoms]); arr.coord = np.array([[x[5], x[6], x[7]] for x in atoms], dtype=np.float32)
    s = bs.sasa(arr, probe_radius=1.4, vdw_radii="ProtOr", point_number=400)
    out = {}
    for (ch, rid) in sorted(set(zip(arr.chain_id, arr.res_id))):
        m = (arr.chain_id == ch) & (arr.res_id == rid)
        out[(ch, int(rid))] = float(np.nansum(s[m]))
    return out


def propose(design_id, seq, cif, side, binder="A", target_cif=None, max_variants=12):
    target_cif = target_cif or side["target"]
    inc = list(side["include"])
    sets = {c: (None if rng is None else {i for a, b in rng for i in range(a, b + 1)}) for c, rng in side["include"].items()}
    sets = {c: (v if v is not None else set(range(1, 158))) for c, v in sets.items()}
    mp = bi.map_target_chains(cif, target_cif, inc, resnum_sets=sets)
    inv = {v: k for k, v in mp["mapping"].items()}
    st = bi.read_structure(cif); m = st[0]
    complex_sasa = sasa_per_residue(m)
    binder_sasa = sasa_per_residue(m, chains={binder})
    # cation atoms present in the (possibly cropped) target
    cat_atoms = {}
    for name, (rn, num, atoms) in CATIONS.items():
        for oc, orig in mp["mapping"].items():
            for r in m[oc]:
                if r.label_seq == num and r.name == rn:
                    for an in atoms:
                        a = r.find_atom(an, "*")
                        if a is not None and not is_placeholder(a):
                            cat_atoms.setdefault((name, orig), []).append(np.array(a.pos.tolist()))
    acid_atoms = []
    for oc in mp["mapping"]:
        for r in m[oc]:
            if r.name in ("ASP", "GLU"):
                for a in r:
                    if a.name in ("OD1", "OD2", "OE1", "OE2"):
                        acid_atoms.append((f"{THREE2ONE[r.name]}{r.label_seq}", np.array(a.pos.tolist())))
    rows = []
    for r in m[binder]:
        cur = THREE2ONE.get(r.name, "X")
        i = r.seqid.num
        if cur in SKIP_CUR:
            continue
        burial = binder_sasa[(binder, i)] - complex_sasa[(binder, i)]
        if burial < MIN_BURIAL:
            continue
        sc = [a for a in r if a.name not in ("N", "C", "O", "CA") and not is_placeholder(a)]
        if not sc:
            sc = [a for a in r if a.name == "CB" and not is_placeholder(a)]
        if not sc:
            continue
        cen = np.mean([a.pos.tolist() for a in sc], axis=0)
        best = None
        for key, pts in cat_atoms.items():
            d = min(np.linalg.norm(cen - p) for p in pts)
            if D_MIN <= d <= D_MAX and (best is None or d < best[1]):
                best = (key, d)
        if best is None:
            continue
        near_acids = sorted({lab for lab, p in acid_atoms if np.linalg.norm(cen - p) <= 5.0})
        rows.append(dict(design_id=design_id, position=i, current=cur, cation=best[0][0], cation_chain=best[0][1], dist_centroid_to_cation_A=round(best[1], 2),
                         burial_A2=round(burial, 1), target_acids_within_5A=",".join(near_acids), acid_risk=bool(near_acids)))
    df = rows
    # variants: singles (no acid risk first), then pairs / triples on different cations with CA-CA >= 5 A
    ca = {r.seqid.num: np.array(r.find_atom("CA", "*").pos.tolist()) for r in m[binder] if r.find_atom("CA", "*") is not None}
    good = [x for x in df if not x["acid_risk"]]
    good.sort(key=lambda x: x["dist_centroid_to_cation_A"])
    variants = []
    def mutate(sites):
        s = list(seq)
        for p in sites:
            assert s[p - 1] == next(x["current"] for x in good if x["position"] == p)
            s[p - 1] = "H"
        return "".join(s)
    for x in good[:6]:
        variants.append(([x["position"]], f"H1_{x['current']}{x['position']}H"))
    for a, b in itertools.combinations(good[:8], 2):
        if np.linalg.norm(ca[a["position"]] - ca[b["position"]]) >= 5.0 and (a["cation"], a["cation_chain"]) != (b["cation"], b["cation_chain"]):
            variants.append(([a["position"], b["position"]], f"H2_{a['current']}{a['position']}H_{b['current']}{b['position']}H"))
    for a, b, c in itertools.combinations(good[:8], 3):
        pts = [a, b, c]
        if len({(p["cation"], p["cation_chain"]) for p in pts}) >= 2 and all(np.linalg.norm(ca[p["position"]] - ca[q["position"]]) >= 5.0 for p, q in itertools.combinations(pts, 2)):
            variants.append(([a["position"], b["position"], c["position"]], "H3_" + "_".join(f"{p['current']}{p['position']}H" for p in pts)))
    out = []
    seen = set()
    for sites, name in variants:
        vseq = mutate(sites)
        if vseq in seen or vseq == seq:
            continue
        seen.add(vseq)
        out.append(dict(parent_id=design_id, variant=name, n_his_added=len(sites), sites=",".join(map(str, sites)), sequence=vseq))
        if len(out) >= max_variants:
            break
    return df, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("design_id"); ap.add_argument("sequence"); ap.add_argument("complex_cif"); ap.add_argument("side_json"); ap.add_argument("out")
    ap.add_argument("--max-variants", type=int, default=12)
    a = ap.parse_args()
    side = json.load(open(a.side_json))
    pos, var = propose(a.design_id, a.sequence, a.complex_cif, side, max_variants=a.max_variants)
    import pandas as pd
    pd.DataFrame(pos).to_csv(a.out.replace(".tsv", "_positions.tsv"), sep="\t", index=False)
    pd.DataFrame(var).to_csv(a.out, sep="\t", index=False)
    print(f"{a.design_id}: {len(pos)} candidate interface positions near conserved cations, {len(var)} variants")
