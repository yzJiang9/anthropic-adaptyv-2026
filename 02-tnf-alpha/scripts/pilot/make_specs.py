#!/usr/bin/env python
"""Generate BoltzGen design specs (+ provenance JSON) for TNF-alpha epitope hypotheses.

Conventions (verified with `boltzgen check`, see memory/reference_boltzgen_input_conventions.md):
  * target is an RCSB-style mmCIF with chains A,B,C; yaml residue indices = label_seq_id = HUMAN MATURE numbering
  * in the 1TNF chain labelling a groove is (face-1 donor chain, face-2 neighbour chain) = (A,C), (C,B) or (B,A);
    the remaining chain is the third protomer
  * crop modes: full (3 chains), two (donor+neighbour full chains), frag<R> (residues within R A of any hotspot heavy atom,
    short gaps filled, tiny islands dropped).  For cropped modes, residues that become artificially exposed by the crop
    (rSASA increases by >= EXPOSE_DELTA and ends >= EXPOSE_MIN) are written as not_binding.
Epitope definitions are HYPOTHESES (see reports/epitope_strategy.md); edit EPITOPES, never hard-code elsewhere.
"""
import argparse, hashlib, json, os, sys
import numpy as np
import gemmi
import biotite.structure as bs
import biotite.structure.io.pdbx as pdbx

MAXSASA = dict(ALA=129, ARG=274, ASN=195, ASP=193, CYS=167, GLN=225, GLU=223, GLY=104, HIS=224, ILE=197, LEU=201, LYS=236,
               MET=224, PHE=240, PRO=159, SER=155, THR=172, TRP=285, TYR=263, VAL=174)   # Tien et al. 2013 (theoretical)
EXPOSE_DELTA, EXPOSE_MIN = 0.20, 0.30
GROOVES = {"AC": ("A", "C", "B"), "CB": ("C", "B", "A"), "BA": ("B", "A", "C")}      # (donor, neighbour, third) in 1TNF labelling
SS = {"A": "3..22,27..46", "B": "3..22", "none": None}

# human mature numbering; all hotspots are identical in mouse (global alignment, mouse = human for <=71, human-1 for >=73)
EPITOPES = {
    "E1_upper":  {"donor": [32, 147], "neighbor": [87, 90]},
    "E2_lower":  {"donor": [65, 115], "neighbor": [75, 77]},
    "E3_center": {"donor": [144, 146], "neighbor": [91, 92]},
    # E2_H73 (2026-10-08): E2_lower plus human His73 (face 2, PROPKA pKa 5.4-6.6, species-specific: mouse has Tyr72). Rationale: a binder cation (Arg/Lys) next to His73 would be repelled when
    # His73 is protonated at pH 6.0 (human only; mouse binding at 7.4 unaffected). NOT conserved, so mouse_hotspots() needs NONCONSERVED_OK.
    "E2_H73":    {"donor": [65, 115], "neighbor": [73, 75, 77]},
}
NONCONSERVED_OK = {73}      # human mature positions that may be used as hotspots although mouse has a different residue (73 -> mouse 72)


def mouse_hotspots(hot):
    """map hotspot residues given in HUMAN mature numbering to MOUSE mature numbering with targets/residue_mapping.tsv (alignment partner; only identical residues allowed)."""
    import csv
    here = os.path.dirname(os.path.abspath(__file__))
    rows = [r for r in csv.DictReader(open(os.path.join(here, "..", "..", "targets", "residue_mapping.tsv")), delimiter="\t") if r["species"] == "human" and r["chain_id"] == "A"]
    m = {int(r["mature_position"]): (int(r["aligned_partner_position"]), r["conserved"] == "true") for r in rows if r["aligned_partner_position"]}
    out = {}
    for k, ids in hot.items():
        out[k] = []
        for i in ids:
            j, cons = m[i]
            assert cons or i in NONCONSERVED_OK, f"hotspot {i} is not conserved in mouse"
            out[k].append(j)
    return out


def nonconserved_positions(species):
    """positions (in `species` mature numbering) that differ between human and mouse in the global alignment, plus the unresolved N-terminal tail 1-8
    (human VRSSSRTP... / mouse LRSSSQNS...: disordered in the crystals, different in mouse, and Boltz-2 places it arbitrarily)."""
    import csv
    here = os.path.dirname(os.path.abspath(__file__))
    rows = [r for r in csv.DictReader(open(os.path.join(here, "..", "..", "targets", "residue_mapping.tsv")), delimiter="\t") if r["species"] == "human" and r["chain_id"] == "A"]
    bad = set(range(1, 9))
    for r in rows:
        if r["conserved"] != "true":
            if species == "human":
                bad.add(int(r["mature_position"]))
            elif r["aligned_partner_position"]:
                bad.add(int(r["aligned_partner_position"]))
    return bad


def ranges(vals):
    vals = sorted(set(vals)); out = []
    s = p = None
    for v in vals:
        if s is None: s = p = v
        elif v == p + 1: p = v
        else: out.append((s, p)); s = p = v
    if s is not None: out.append((s, p))
    return ",".join(f"{a}..{b}" if a != b else f"{a}" for a, b in out)


def load(target):
    cif = pdbx.CIFFile.read(target)
    site = cif.block["atom_site"]
    if "group_PDB" not in site:            # minimal mmCIFs (e.g. the prepared targets) may omit the column; biotite requires it
        n = len(site["id"].as_array())
        site["group_PDB"] = pdbx.CIFColumn(np.array(["ATOM"] * n))
    arr = pdbx.get_structure(cif, model=1, use_author_fields=False)
    arr = arr[(arr.element != "H") & (~arr.hetero)]
    return arr


def rsasa(arr):
    s = bs.sasa(arr, probe_radius=1.4, vdw_radii="ProtOr", point_number=400)
    out = {}
    for ch in sorted(set(arr.chain_id)):
        for rid in sorted(set(arr[arr.chain_id == ch].res_id)):
            m = (arr.chain_id == ch) & (arr.res_id == rid)
            out[(ch, int(rid))] = float(np.nansum(s[m])) / MAXSASA[arr.res_name[m][0]]
    return out


def fragments(arr, hot, radius, chains, fill=3, min_seg=4):
    hs = np.array([arr.coord[(arr.chain_id == c) & (arr.res_id == r)] for c, ids in hot.items() for r in ids], dtype=object)
    hs = np.vstack([h for h in hs])
    sel = {}
    for c in chains:
        keep = []
        for rid in sorted(set(arr[arr.chain_id == c].res_id)):
            xyz = arr.coord[(arr.chain_id == c) & (arr.res_id == rid)]
            if np.min(np.linalg.norm(xyz[:, None] - hs[None], axis=2)) <= radius:
                keep.append(int(rid))
        segs = []
        for v in keep:
            if segs and v - segs[-1][1] - 1 <= fill: segs[-1][1] = v
            else: segs.append([v, v])
        sel[c] = [g for g in segs if g[1] - g[0] + 1 >= min_seg]
    return sel


def build(target, epitope, groove, crop, ss, length, out_dir, name=None, check=False, hot_override=None, species="human", conserved_only=False):
    donor, neigh, third = GROOVES[groove]
    e = hot_override or EPITOPES[epitope]
    if species == "mouse":
        e = mouse_hotspots(e)         # hotspots stay the SAME residues, written in mouse mature numbering
    hot = {donor: e["donor"], neigh: e["neighbor"]}
    arr = load(target)
    chains = sorted(set(arr.chain_id))
    assert chains == ["A", "B", "C"], chains
    full_r = rsasa(arr)
    include, crop_desc = {}, {}
    if crop == "full":
        include = {c: None for c in (donor, neigh, third)}
    elif crop == "two":
        include = {c: None for c in (donor, neigh)}
    elif crop.startswith("frag"):
        R = float(crop[4:])
        sel = fragments(arr, hot, R, (donor, neigh, third))
        include = {c: [tuple(g) for g in segs] for c, segs in sel.items() if segs}
    else:
        raise SystemExit(f"unknown crop {crop}")
    # per-chain residue sets kept
    kept = {}
    for c, spec in include.items():
        ids = sorted(set(arr[arr.chain_id == c].res_id))
        kept[c] = ids if spec is None else [i for i in ids if any(a <= i <= b for a, b in spec)]
    mask = np.zeros(len(arr), bool)
    for c, ids in kept.items():
        mask |= (arr.chain_id == c) & np.isin(arr.res_id, ids)
    crop_r = rsasa(arr[mask])
    notbind = {}
    if crop != "full":
        for (c, rid), v in crop_r.items():
            if rid in hot.get(c, []):
                continue
            if v >= EXPOSE_MIN and v - full_r[(c, rid)] >= EXPOSE_DELTA:
                notbind.setdefault(c, []).append(rid)
    if conserved_only:      # also forbid contacts with every human/mouse-different residue (and the N-terminal tail) that lies inside the included target region
        bad = nonconserved_positions(species)
        for c, ids in kept.items():
            for rid in ids:
                if int(rid) in bad and int(rid) not in hot.get(c, []) and int(rid) not in notbind.get(c, []):
                    notbind.setdefault(c, []).append(int(rid))
        for c in notbind: notbind[c] = sorted(notbind[c])
    name = name or f"{epitope}_{groove}_{crop}_ss{ss}_h"
    os.makedirs(out_dir, exist_ok=True)
    rel = os.path.relpath(target, out_dir)
    lines = ["entities:", "  - protein:", "      id: Z", f"      sequence: {length}"]
    if SS[ss]:
        lines += ["      secondary_structure:", f"        helix: {SS[ss]}"]
    lines += ["  - file:", f"      path: {rel}", "      include:"]
    for c, spec in include.items():
        lines += ["        - chain:", f"            id: {c}"]
        if spec is not None:
            lines.append(f"            res_index: {ranges([i for a, b in spec for i in range(a, b + 1)])}")
    lines.append("      binding_types:")
    for c in include:
        b, nb = hot.get(c, []), notbind.get(c, [])
        if not b and not nb:
            continue
        lines += ["        - chain:", f"            id: {c}"]
        if b: lines.append(f"            binding: {ranges(b)}")
        if nb: lines.append(f"            not_binding: {ranges(nb)}")
    header = [f"# TNF-alpha BoltzGen spec {name}", f"# epitope {epitope} (HYPOTHESIS), groove donor={donor} neighbour={neigh} third={third}, crop={crop}, SS={ss}",
              f"# hotspots ({species} mature numbering = label_seq_id): {json.dumps(hot)}",
              f"# not_binding = residues artificially exposed by the crop (rSASA gain >= {EXPOSE_DELTA}, final >= {EXPOSE_MIN}): {json.dumps(notbind)}"]
    spec_path = os.path.join(out_dir, name + ".yaml")
    text = "\n".join(header + lines) + "\n"
    open(spec_path, "w").write(text)
    n_res = sum(len(v) for v in kept.values())
    side = dict(name=name, spec=os.path.abspath(spec_path), target=os.path.abspath(target),
                target_sha256=hashlib.sha256(open(target, "rb").read()).hexdigest(), spec_sha256=hashlib.sha256(text.encode()).hexdigest(),
                species=species, conserved_only=conserved_only, epitope=epitope, groove=groove, donor=donor, neighbor=neigh, third=third, crop=crop, ss=ss, ss_helix=SS[ss], binder_length=length,
                hotspots=hot, not_binding=notbind, n_target_residues=n_res,
                include={c: (None if s is None else [list(g) for g in s]) for c, s in include.items()})
    json.dump(side, open(os.path.join(out_dir, name + ".json"), "w"), indent=1)
    print(f"{name}: target residues {n_res}, not_binding {sum(len(v) for v in notbind.values())}")
    return spec_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--epitope", required=True, choices=list(EPITOPES))
    ap.add_argument("--groove", default="BA", choices=list(GROOVES))  # BA = best-defined groove in 1TNF (lowest B, fewest crystal contacts)
    ap.add_argument("--crop", default="two")
    ap.add_argument("--ss", default="A", choices=list(SS))
    ap.add_argument("--length", default="70..100")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name")
    ap.add_argument("--species", default="human", choices=["human", "mouse"])
    ap.add_argument("--conserved-only", action="store_true", help="not_binding on every human/mouse-different residue and the N-terminal tail inside the crop")
    a = ap.parse_args()
    build(a.target, a.epitope, a.groove, a.crop, a.ss, a.length, a.out, a.name, species=a.species, conserved_only=a.conserved_only)
