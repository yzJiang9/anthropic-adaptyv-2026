#!/usr/bin/env python
"""Step 3: is the asymmetric unit of 1TNF / 2TNF a genuine C3 trimer?  (chain/residue inventory + 3-fold evidence)

All numbers are re-derived from the ORIGINAL RCSB files in targets/raw (mmCIF read with gemmi; .pdb/.pdb1/assembly files for
cross-checks).  Outputs go to targets/trimer_verification/ :

  chain_inventory.tsv            per chain: modelled/missing residues, atoms, hetero/water, altloc, insertion codes, B, occupancy ...
  residue_inventory_<sp>.tsv     per chain+residue: label_seq/auth_seq/icode/name, #atoms, missing atoms, B, altloc  (all modelled residues)
  missing_residues_atoms.tsv     unmodelled residues + partially modelled residues, with 4-way cross-check (gemmi / mmCIF / RCSB API / REMARK 465)
  sequence_checks.json           SEQRES vs official vs UniProt vs ATOM sequences, conflicts, SIFTS offsets
  entry_summary.json             method, resolution, space group, cell, R-values, release/revision dates, citation (from RCSB API)
  pairwise_superposition.tsv     ordered chain pairs: n CA, CA RMSD, backbone RMSD, rotation angle/axis/screw translation
  c3_symmetry.json               closure of the A->B->C->A cycle, fitted C3 axis, C3-constrained RMSD, comparison with the RCSB axis
  interface_areas.tsv            buried surface area per chain pair (probe 1.4 A, ProtOr radii) and for the whole trimer
  interface_contacts_<sp>.tsv    residue-residue contacts (heavy atoms < 4.5 A) per chain pair, mature numbering
  crystal_contacts.tsv           largest buried areas between ASU chains and their crystallographic symmetry mates
  assembly_vs_asu.json           RCSB assembly definition vs ASU (operators, chain lists, coordinate identity of .pdb1 / assembly cif)
  ncs_operators_check.tsv        the depositor's NCS operators (mmCIF _struct_ncs_oper) applied to the chains
  hetero_components.tsv          non-polymer/water inventory and polymer residues within 4 A of ligands (2TNF: TRS, IPA)
  terminus_analysis.tsv          flexibility (B-factor) of the first/last modelled residues and where the termini sit relative to the C3 axis
  identical_coordinates_check.json
  trimer_decision_table.tsv, trimer_decision.md
"""
import itertools
import json
import sys
from pathlib import Path

import gemmi
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from common import (META, OFFICIAL, RAW, SPECIES, T, THREE2ONE, TV, angle_between_axes, atom_sasa, biotite_atoms,  # noqa: E402
                    chain_atom_dicts, entity_sequence_1, expected_atoms, kabsch, line_distance, load_asu, per_residue_sum,
                    polymer_entity, ranges, resolve_altlocs, rodrigues, rot_axis_angle, screw_decompose, uniprot_offset,
                    utc_now, write_tsv)

CHAINS = ("A", "B", "C")
NEXT = {"A": "B", "B": "C", "C": "A"}


# ----------------------------------------------------------------------------------------------------------------------
def species_data(sp):
    st = load_asu(sp)
    ent = polymer_entity(st)
    full = list(ent.full_sequence)
    chains = {}
    for ch in st[0]:
        if ch.name not in CHAINS:
            continue
        pol = ch.get_polymer()
        residues = {int(r.label_seq): r for r in pol}
        chains[ch.name] = dict(ch=ch, residues=residues)
    return dict(sp=sp, pdb=SPECIES[sp]["pdb"], st=st, full=full, chains=chains)


def ca_of(d, chain):
    return {k: np.array(r["CA"][0].pos.tolist()) for k, r in d["chains"][chain]["residues"].items() if r.find_atom("CA", "*")}


def rcsb_json(name):
    return json.load(open(META / name))


def instance_features(pid, chain):
    j = rcsb_json(f"rcsb_instance_{pid}_{chain}.json")
    out = {"unobs_res": set(), "unobs_atom_res": set()}
    for f in j.get("rcsb_polymer_instance_feature", []):
        if f["type"] == "UNOBSERVED_RESIDUE_XYZ":
            for p in f["feature_positions"]:
                out["unobs_res"].update(range(p["beg_seq_id"], p.get("end_seq_id", p["beg_seq_id"]) + 1))
        if f["type"] == "UNOBSERVED_ATOM_XYZ":
            for p in f["feature_positions"]:
                out["unobs_atom_res"].update(range(p["beg_seq_id"], p.get("end_seq_id", p["beg_seq_id"]) + 1))
    return out


# ----------------------------------------------------------------------------------------------------------------------
def inventory(d):
    sp, pid, st = d["sp"], d["pdb"], d["st"]
    full = d["full"]
    rows, res_rows, miss_rows = [], [], []
    cif = gemmi.cif.read(str(RAW / f"{pid}.cif")).sole_block()
    unobs = cif.get_mmcif_category("_pdbx_unobs_or_zero_occ_residues", raw=False) or {}
    unobs_atoms = cif.get_mmcif_category("_pdbx_unobs_or_zero_occ_atoms", raw=False) or {}
    cif_unobs = {c: set() for c in CHAINS}
    for ch, seq in zip(unobs.get("auth_asym_id", []), unobs.get("label_seq_id", [])):
        cif_unobs[ch].add(int(seq))
    cif_unobs_atoms = {c: set() for c in CHAINS}
    for ch, seq in zip(unobs_atoms.get("auth_asym_id", []), unobs_atoms.get("label_seq_id", [])):
        cif_unobs_atoms[ch].add(int(seq))
    # REMARK 465 / 470 in the PDB-format file
    rem465 = {c: set() for c in CHAINS}
    rem470 = {c: set() for c in CHAINS}
    import re
    re465 = re.compile(r"^REMARK 465\s+(?:\d+\s+)?([A-Z]{3})\s+([A-Z])\s+(-?\d+)([A-Z]?)\s*$")
    re470 = re.compile(r"^REMARK 470\s+(?:\d+\s+)?([A-Z]{3})\s+([A-Z])\s*(-?\d+)([A-Z]?)\s+(\S.*)$")
    for line in open(RAW / f"{pid}.pdb"):
        m = re465.match(line.rstrip("\n"))
        if m and m.group(2) in CHAINS:
            rem465[m.group(2)].add(int(m.group(3)))
        m = re470.match(line.rstrip("\n"))
        if m and m.group(2) in CHAINS:
            rem470[m.group(2)].add(int(m.group(3)))
    for c in CHAINS:
        ch = d["chains"][c]["ch"]
        res = d["chains"][c]["residues"]
        pol_atoms = [a for r in res.values() for a in r]
        het = [r for r in ch if r.het_flag == "H" and not r.is_water()]
        wat = [r for r in ch if r.is_water()]
        altres = [r for r in res.values() if any(a.altloc != "\0" for a in r)]
        icode = [r for r in res.values() if r.seqid.icode != " "]
        nonstd = sorted({r.name for r in res.values() if r.name not in THREE2ONE})
        missing = sorted(set(range(1, len(full) + 1)) - set(res))
        # incomplete residues vs expected heavy atoms (+OXT allowed)
        incomplete = []
        for k, r in sorted(res.items()):
            if r.name not in THREE2ONE:
                continue
            have = {a.name for a in r}
            miss = [a for a in expected_atoms(r.name) if a not in have]
            extra = sorted(have - set(expected_atoms(r.name)) - {"OXT"})
            res_rows.append(dict(species=sp, pdb=pid, chain=c, label_seq_id=k, auth_seq_id=r.seqid.num, ins_code=r.seqid.icode.strip(),
                                 resname=r.name, n_atoms=len(r), missing_atoms=",".join(miss), extra_atoms=",".join(extra),
                                 b_mean=float(np.mean([a.b_iso for a in r])), occ_min=float(min(a.occ for a in r)),
                                 altloc_ids=",".join(sorted({a.altloc for a in r if a.altloc != "\0"}))))
            if miss:
                incomplete.append((k, r.name, miss))
        # chain breaks
        ca = ca_of(d, c)
        ks = sorted(ca)
        breaks = [(a, b, float(np.linalg.norm(ca[a] - ca[b]))) for a, b in zip(ks[:-1], ks[1:])
                  if b == a + 1 and np.linalg.norm(ca[a] - ca[b]) > 4.2]
        gaps_in_modelled = [(a, b) for a, b in zip(ks[:-1], ks[1:]) if b != a + 1]
        # disulfide(s): closest SG-SG pair among the chain's Cys residues (mature numbering = label_seq_id)
        ss = None
        cys = [(k, np.array(r["SG"][0].pos.tolist())) for k, r in sorted(res.items()) if r.name == "CYS" and r.find_atom("SG", "*")]
        pairs = [(float(np.linalg.norm(p1 - p2)), k1, k2) for (k1, p1), (k2, p2) in itertools.combinations(cys, 2)]
        if pairs:
            dmin, k1, k2 = min(pairs)
            ss = f"C{k1}-C{k2}:{dmin:.2f}A" + ("" if dmin < 2.5 else " (NOT bonded)")
        auth_off = sorted({r.seqid.num - k for k, r in res.items()})
        rows.append(dict(
            species=sp, pdb=pid, chain=c, auth_asym_id=c, label_asym_id=res[ks[0]].subchain,
            entity_length=len(full), n_modelled_residues=len(res), first_label_seq=ks[0], last_label_seq=ks[-1],
            first_auth_seq=res[ks[0]].seqid.num, last_auth_seq=res[ks[-1]].seqid.num,
            n_missing_residues=len(missing), missing_label_seq=ranges(missing), n_polymer_atoms=len(pol_atoms),
            n_hetero_nonwater=len(het), hetero_names=",".join(f"{r.name}{r.seqid.num}" for r in het), n_water=len(wat),
            n_altloc_atoms=sum(a.altloc != "\0" for a in pol_atoms), n_residues_with_altloc=len(altres),
            n_residues_with_insertion_code=len(icode), nonstandard_residues=",".join(nonstd),
            occ_min=min(a.occ for a in pol_atoms), occ_max=max(a.occ for a in pol_atoms),
            b_mean=float(np.mean([a.b_iso for a in pol_atoms])), b_min=min(a.b_iso for a in pol_atoms),
            b_max=max(a.b_iso for a in pol_atoms), b_mean_CA=float(np.mean([a.b_iso for r in res.values() for a in r if a.name == "CA"])),
            n_incomplete_residues=len(incomplete), incomplete_residues=";".join(f"{n}{k}:{'/'.join(m)}" for k, n, m in incomplete),
            n_chain_breaks_CA_gt_4p2=len(breaks), gaps_in_modelled_numbering=";".join(f"{a}-{b}" for a, b in gaps_in_modelled),
            disulfide_SG_SG=ss, auth_minus_label_offsets=",".join(map(str, auth_off))))
        # missing residue table (4-way cross-check)
        api = instance_features(pid, c)
        for k in missing:
            miss_rows.append(dict(species=sp, pdb=pid, chain=c, label_seq_id=k, mature_position=k, resname=full[k - 1],
                                  residue=THREE2ONE[full[k - 1]], category="unmodelled_residue",
                                  in_gemmi=True, in_mmcif_unobs=(k in cif_unobs[c]), in_rcsb_api=(k in api["unobs_res"]),
                                  in_remark465=(k in rem465[c])))
        for k, n, m in incomplete:
            miss_rows.append(dict(species=sp, pdb=pid, chain=c, label_seq_id=k, mature_position=k, resname=n, residue=THREE2ONE[n],
                                  category="partially_modelled:" + "/".join(m), in_gemmi=True,
                                  in_mmcif_unobs=(k in cif_unobs_atoms[c]), in_rcsb_api=(k in api["unobs_atom_res"]),
                                  in_remark465=(k in rem470[c])))
        d["chains"][c].update(missing=missing, incomplete=incomplete, api=api, cif_unobs=cif_unobs[c], rem465=rem465[c])
    return rows, res_rows, miss_rows


def check_missing_consistency(d):
    """assert the independent sources agree on the unmodelled residues (returns a dict of findings)"""
    out = {}
    for c in CHAINS:
        info = d["chains"][c]
        ok = (set(info["missing"]) == info["api"]["unobs_res"] == info["cif_unobs"] == info["rem465"])
        out[c] = dict(gemmi=sorted(info["missing"]), rcsb_api=sorted(info["api"]["unobs_res"]), mmcif=sorted(info["cif_unobs"]),
                      remark465=sorted(info["rem465"]), all_agree=ok,
                      partial_gemmi=[k for k, _, _ in info["incomplete"]], partial_rcsb_api=sorted(info["api"]["unobs_atom_res"]))
        assert ok, f"{d['sp']} chain {c}: unmodelled-residue sources disagree {out[c]}"
    return out


# ----------------------------------------------------------------------------------------------------------------------
def sequence_checks(d):
    sp, pid = d["sp"], d["pdb"]
    off = uniprot_offset(sp)
    seqres = entity_sequence_1(d["st"])
    off_seq = [(i + 1, seqres[i], OFFICIAL[sp][i]) for i in range(min(len(seqres), len(OFFICIAL[sp]))) if seqres[i] != OFFICIAL[sp][i]]
    ent_json = rcsb_json(f"rcsb_entity_{pid}_1.json")
    align = ent_json["rcsb_polymer_entity_align"][0]["aligned_regions"][0]
    # ATOM names vs SEQRES vs official
    per_chain = {}
    for c in CHAINS:
        mism_seqres, mism_official = [], []
        for k, r in d["chains"][c]["residues"].items():
            one = THREE2ONE.get(r.name, "X")
            if one != seqres[k - 1]:
                mism_seqres.append((k, r.name, seqres[k - 1]))
            if one != OFFICIAL[sp][k - 1]:
                mism_official.append((k, one, OFFICIAL[sp][k - 1]))
        per_chain[c] = dict(atom_vs_seqres_mismatches=mism_seqres, atom_vs_official_mismatches=mism_official,
                            n_modelled=len(d["chains"][c]["residues"]))
    cif = gemmi.cif.read(str(RAW / f"{pid}.cif")).sole_block()
    seq_dif = cif.get_mmcif_category("_struct_ref_seq_dif", raw=False) or {}
    sa = {
        "species": sp, "pdb": pid, "entity_length": len(seqres),
        "entity_sequence_equals_official": seqres == OFFICIAL[sp],
        "entity_vs_official_differences(mature_pos, entity_aa, official_aa)": off_seq,
        "entity_vs_official_differences_mature_numbering_note": "label_seq_id == mature_position (entity position 1 = official residue 1; checked by SIFTS offset below)",
        "uniprot_offset_derived_from_sequences": off,
        "sifts_aligned_region": align,
        "sifts_offset_consistent": (align["ref_beg_seq_id"] - align["entity_beg_seq_id"] == off and align["length"] == len(OFFICIAL[sp])),
        "rcsb_conflict_count": ent_json["entity_poly"].get("rcsb_conflict_count"),
        "rcsb_mutation_count": ent_json["entity_poly"].get("rcsb_mutation_count"),
        "rcsb_deletion_count": ent_json["entity_poly"].get("rcsb_deletion_count"),
        "rcsb_insertion_count": ent_json["entity_poly"].get("rcsb_insertion_count"),
        "rcsb_artifact_monomer_count": ent_json["entity_poly"].get("rcsb_artifact_monomer_count"),
        "rcsb_entity_pdbx_mutation": ent_json["rcsb_polymer_entity"].get("pdbx_mutation"),
        "rcsb_entity_fragment": ent_json["rcsb_polymer_entity"].get("pdbx_fragment"),
        "pdbx_seq_one_letter_code_can_equals_entity": ent_json["entity_poly"]["pdbx_seq_one_letter_code_can"] == seqres,
        "struct_ref_seq_dif_records_in_mmcif": {k: v for k, v in seq_dif.items()} if seq_dif else None,
        "per_chain": per_chain,
        "nonstandard_monomers_per_rcsb": ent_json["entity_poly"].get("rcsb_non_std_monomer_count"),
    }
    return sa


# ----------------------------------------------------------------------------------------------------------------------
def pair_superpositions(d):
    ca = {c: ca_of(d, c) for c in CHAINS}
    bb = {}
    for c in CHAINS:
        bb[c] = {(k, n): np.array(r[n][0].pos.tolist()) for k, r in d["chains"][c]["residues"].items() for n in ("N", "CA", "C", "O") if r.find_atom(n, "*")}
    rows, T_ = [], {}
    for x, y in itertools.permutations(CHAINS, 2):
        common = sorted(set(ca[x]) & set(ca[y]))
        P = np.array([ca[x][k] for k in common])
        Q = np.array([ca[y][k] for k in common])
        R, t, rmsd = kabsch(P, Q)
        kb = sorted(set(bb[x]) & set(bb[y]))
        Rb, tb, rmsd_bb = kabsch(np.array([bb[x][k] for k in kb]), np.array([bb[y][k] for k in kb]))
        u, ang, tpar, p = screw_decompose(R, t)
        T_[(x, y)] = (R, t, u, ang, tpar, p, rmsd, common)
        rows.append(dict(species=d["sp"], pdb=d["pdb"], from_chain=x, to_chain=y, cyclic_forward=(NEXT[x] == y), n_CA=len(common),
                         rmsd_CA=rmsd, n_backbone_atoms=len(kb), rmsd_backbone_NCACO=rmsd_bb, rotation_angle_deg=ang,
                         axis_x=u[0], axis_y=u[1], axis_z=u[2], translation_along_axis=tpar,
                         axis_point_x=p[0], axis_point_y=p[1], axis_point_z=p[2]))
    return rows, T_


def c3_analysis(d, T_):
    sp = d["sp"]
    fw = [(c, NEXT[c]) for c in CHAINS]
    angs = [T_[k][3] for k in fw]
    us = [T_[k][2] for k in fw]
    ps = [T_[k][5] for k in fw]
    # chirality / consistency of the forward axes (same sign => same sense of rotation)
    dots = {f"{fw[i][0]}{fw[i][1]}.{fw[j][0]}{fw[j][1]}": float(us[i] @ us[j]) for i, j in ((0, 1), (1, 2), (0, 2))}
    axis_dev = max(angle_between_axes(us[i], us[j]) for i, j in ((0, 1), (1, 2), (0, 2)))
    axis_sep = max(line_distance(ps[i], us[i], ps[j], us[j]) for i, j in ((0, 1), (1, 2), (0, 2)))
    screw = [T_[k][4] for k in fw]
    # closure of the cycle  A->B->C->A
    Rtot = np.eye(3)
    ttot = np.zeros(3)
    for k in fw:
        R, t = T_[k][0], T_[k][1]
        Rtot = R @ Rtot
        ttot = R @ ttot + t
    _, ang_tot = rot_axis_angle(Rtot)
    # C3-constrained fit on CA atoms common to all three chains
    common = sorted(set.intersection(*[set(ca_of(d, c)) for c in CHAINS]))
    X = {c: np.array([ca_of(d, c)[k] for k in common]) for c in CHAINS}
    u0, p0 = us[0], ps[0]

    def axis_from(x):
        th, ph = x[0], x[1]
        u = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        p = np.array(x[2:5])
        p = p - (p @ u) * u
        return u, p

    def resid(x):
        u, p = axis_from(x)
        R = rodrigues(u, 120.0)
        out = []
        for c in CHAINS:
            pred = (X[c] - p) @ R.T + p
            out.append((pred - X[NEXT[c]]).ravel())
        return np.concatenate(out)

    th0 = np.arccos(np.clip(u0[2], -1, 1))
    ph0 = np.arctan2(u0[1], u0[0])
    best = None
    for sign in (1.0, -1.0):  # +120 about u0 or +120 about -u0 (== -120 about u0): keep the better fit
        uu = sign * u0
        x0 = [np.arccos(np.clip(uu[2], -1, 1)), np.arctan2(uu[1], uu[0]), *p0]
        sol = least_squares(resid, x0, method="lm")
        if best is None or sol.cost < best.cost:
            best = sol
    u, p = axis_from(best.x)
    r = resid(best.x).reshape(3, -1, 3)
    per_pair = {f"{c}->{NEXT[c]}": float(np.sqrt((r[i] ** 2).sum(1).mean())) for i, c in enumerate(CHAINS)}
    rms_c3 = float(np.sqrt((r ** 2).sum(2).mean()))
    # centroid and extent of the trimer along the fitted axis
    allx = np.vstack([X[c] for c in CHAINS])
    cen = allx.mean(0)
    axial = (allx - cen) @ u
    # RCSB axis (assembly record)
    asm = rcsb_json(f"rcsb_assembly_{d['pdb']}_1.json")
    sym = asm["rcsb_struct_symmetry"][0]
    ax = sym["rotation_axes"][0]
    ru = np.array(ax["end"]) - np.array(ax["start"])
    ru /= np.linalg.norm(ru)
    rp = np.array(ax["start"])
    res = dict(
        species=sp, pdb=d["pdb"], n_CA_common_all_chains=len(common),
        forward_rotation_angles_deg={f"{a}->{b}": float(T_[(a, b)][3]) for a, b in fw},
        forward_axis_dot_products=dots, max_angle_between_forward_axes_deg=float(axis_dev),
        max_distance_between_forward_axes_A=float(axis_sep), screw_translation_along_axis_A={f"{a}->{b}": float(T_[(a, b)][4]) for a, b in fw},
        cycle_closure_rotation_deg=float(ang_tot), cycle_closure_translation_A=float(np.linalg.norm(ttot)),
        c3_fit=dict(axis_direction=u.tolist(), axis_point_closest_to_origin=p.tolist(), rmsd_CA_c3_constrained=rms_c3,
                    rmsd_per_pair=per_pair, trimer_centroid=cen.tolist(), CA_axial_range_A=[float(axial.min()), float(axial.max())]),
        unconstrained_pair_rmsd_CA={f"{a}->{b}": float(T_[(a, b)][6]) for a, b in itertools.permutations(CHAINS, 2)},
        rcsb_symmetry=dict(symbol=sym["symbol"], oligomeric_state=sym["oligomeric_state"], type=sym["type"], stoichiometry=sym["stoichiometry"],
                           avg_rmsd=sym["clusters"][0]["avg_rmsd"], axis_order=ax["order"], axis_start=ax["start"], axis_end=ax["end"],
                           provenance=asm.get("rcsb_struct_symmetry_provenance_code")),
        angle_my_c3_axis_vs_rcsb_axis_deg=angle_between_axes(u, ru),
        distance_my_c3_axis_to_rcsb_axis_A=line_distance(p, u, rp, ru),
    )
    return res


# ----------------------------------------------------------------------------------------------------------------------
def sasa_complex(atom_lists):
    arr = biotite_atoms([a for lst in atom_lists for a in lst])
    return arr, atom_sasa(arr)


def interface_areas(d):
    sp, pid, st = d["sp"], d["pdb"], d["st"]
    atoms = {c: chain_atom_dicts(st, c) for c in CHAINS}
    solo = {}
    for c in CHAINS:
        arr, s = sasa_complex([atoms[c]])
        solo[c] = float(s.sum())
    rows = []
    pair_bsa = {}
    for x, y in itertools.combinations(CHAINS, 2):
        arr, s = sasa_complex([atoms[x], atoms[y]])
        n_x = len(atoms[x])
        sx, sy = float(s[:n_x].sum()), float(s[n_x:].sum())
        bsa = solo[x] + solo[y] - (sx + sy)
        pair_bsa[(x, y)] = bsa
        rows.append(dict(species=sp, pdb=pid, entity=f"{x}-{y}", sasa_chain1_alone=solo[x], sasa_chain2_alone=solo[y],
                         sasa_pair_complex=sx + sy, buried_total_both_sides=bsa, buried_chain1=solo[x] - sx, buried_chain2=solo[y] - sy,
                         interface_area_per_side=bsa / 2.0))
    arr, s = sasa_complex([atoms[c] for c in CHAINS])
    per = {}
    o = 0
    for c in CHAINS:
        n = len(atoms[c])
        per[c] = float(s[o:o + n].sum())
        o += n
    tot_buried = sum(solo.values()) - sum(per.values())
    rows.append(dict(species=sp, pdb=pid, entity="A+B+C (trimer)", sasa_chain1_alone=sum(solo.values()), sasa_chain2_alone=None,
                     sasa_pair_complex=sum(per.values()), buried_total_both_sides=tot_buried,
                     buried_chain1=None, buried_chain2=None, interface_area_per_side=None))
    for c in CHAINS:
        rows.append(dict(species=sp, pdb=pid, entity=f"chain {c} in trimer", sasa_chain1_alone=solo[c], sasa_chain2_alone=None,
                         sasa_pair_complex=per[c], buried_total_both_sides=None, buried_chain1=solo[c] - per[c], buried_chain2=None,
                         interface_area_per_side=None))
    return rows, dict(solo=solo, trimer=per, total_buried=tot_buried, pair_bsa={f"{a}-{b}": v for (a, b), v in pair_bsa.items()})


def interface_contacts(d, cutoff=4.5):
    st = d["st"]
    rows = []
    for x, y in itertools.combinations(CHAINS, 2):
        ax, ay = chain_atom_dicts(st, x), chain_atom_dicts(st, y)
        px = np.array([a["xyz"] for a in ax])
        py = np.array([a["xyz"] for a in ay])
        tx, ty = cKDTree(px), cKDTree(py)
        pairs = tx.query_ball_tree(ty, cutoff)
        agg = {}
        for i, js in enumerate(pairs):
            for j in js:
                key = (ax[i]["res_id"], ay[j]["res_id"])
                dist = float(np.linalg.norm(px[i] - py[j]))
                e = agg.setdefault(key, [dist, 0])
                e[0] = min(e[0], dist)
                e[1] += 1
        name1 = {a["res_id"]: THREE2ONE.get(a["res_name"], "X") for a in ax}
        name2 = {a["res_id"]: THREE2ONE.get(a["res_name"], "X") for a in ay}
        for (k1, k2), (dist, n) in sorted(agg.items()):
            rows.append(dict(species=d["sp"], pdb=d["pdb"], chain1=x, mature1=k1, aa1=name1[k1], chain2=y, mature2=k2, aa2=name2[k2],
                             min_heavy_atom_dist=dist, n_atom_pairs_lt_4p5=n))
    return rows


def crystal_contacts(d, max_report=12):
    st = d["st"]
    cell = st.cell
    sg = st.find_spacegroup()
    orth = np.array(cell.orth.mat.tolist())
    frac = np.array(cell.frac.mat.tolist())
    atoms = {c: chain_atom_dicts(st, c) for c in CHAINS}
    X = {c: np.array([a["xyz"] for a in atoms[c]]) for c in CHAINS}
    allX = np.vstack([X[c] for c in CHAINS])
    tree = cKDTree(allX)
    cen = allX.mean(0)
    solo = {c: float(sasa_complex([atoms[c]])[1].sum()) for c in CHAINS}
    rows = []
    n_op = 0
    for op in sg.operations():
        n_op += 1
        R = np.array(op.rot, float) / 24.0
        t = np.array(op.tran, float) / 24.0
        F = {c: X[c] @ frac.T for c in CHAINS}
        Fm = np.vstack([F[c] for c in CHAINS]).mean(0)
        Fop_c = Fm @ R.T + t
        base = np.round(Fm - Fop_c)  # translate image next to the ASU
        for n in itertools.product(range(-2, 3), repeat=3):
            shift = base + np.array(n)
            ident = (np.allclose(R, np.eye(3)) and np.allclose(t, 0) and np.allclose(shift, 0))
            if ident:
                continue
            img = {c: ((F[c] @ R.T + t + shift) @ orth.T) for c in CHAINS}
            allI = np.vstack([img[c] for c in CHAINS])
            dmin = tree.query(allI)[0].min()
            if dmin > 4.5:
                continue
            for ci in CHAINS:
                ti = cKDTree(X[ci])
                for cj in CHAINS:
                    dd = ti.query(img[cj])[0]
                    npairs = int((dd < 4.5).sum())
                    if npairs == 0:
                        continue
                    a2 = [dict(a, chain="X") for a in atoms[ci]]
                    b2 = []
                    for a, xyz in zip(atoms[cj], img[cj]):
                        b2.append(dict(a, chain="Y", xyz=tuple(xyz)))
                    arr, s = sasa_complex([a2, b2])
                    n1 = len(a2)
                    sy_solo = float(sasa_complex([[dict(a, chain="Y", xyz=tuple(xyz)) for a, xyz in zip(atoms[cj], img[cj])]])[1].sum())
                    bsa = solo[ci] + solo[cj] - float(s.sum())
                    rows.append(dict(species=d["sp"], pdb=d["pdb"], asu_chain=ci, mate_chain=cj, symop=op.triplet(),
                                     lattice_shift=",".join(str(int(v)) for v in shift), n_atom_pairs_lt_4p5=npairs,
                                     min_dist=float(dd.min()), buried_total_both_sides=bsa))
    rows.sort(key=lambda r: -r["buried_total_both_sides"])
    # a crystal contact is listed twice (i-j' and j-i'): keep rows as they are, but report unique-ish top values
    return rows[:max_report * 4], dict(n_symops=n_op, n_contact_rows=len(rows),
                                       largest_bsa=(rows[0]["buried_total_both_sides"] if rows else None),
                                       bsa_values_top=[round(r["buried_total_both_sides"], 1) for r in rows[:10]])


def crystallographic_threefold(st):
    sg = st.find_spacegroup()
    found = []
    for op in sg.operations():
        R = np.array(op.rot, float) / 24.0
        if abs(np.linalg.det(R) - 1.0) < 1e-6 and abs(np.trace(R)) < 1e-6:  # trace 0 => 120 deg rotation
            found.append(op.triplet())
    return found


# ----------------------------------------------------------------------------------------------------------------------
def assembly_vs_asu(d):
    sp, pid = d["sp"], d["pdb"]
    asm = rcsb_json(f"rcsb_assembly_{pid}_1.json")
    gen = asm["pdbx_struct_assembly_gen"]
    ops = asm["pdbx_struct_oper_list"]

    def polymer_atoms(st, polymer_only=True):
        out = {}
        for ch in st[0]:
            for r in ch:
                if r.het_flag == "A":
                    for a in r:
                        out[(ch.name, r.seqid.num, r.seqid.icode, r.name, a.name, a.altloc)] = np.array(a.pos.tolist())
        return out

    asu = polymer_atoms(d["st"])
    res = dict(species=sp, pdb=pid, rcsb_assembly=asm["pdbx_struct_assembly"], rcsb_generators=gen,
               operators=[dict(id=o["id"], type=o["type"], symmetry_operation=o["symmetry_operation"]) for o in ops],
               operator_is_identity_only=(len(ops) == 1 and ops[0]["type"] == "identity operation" and gen[0]["oper_expression"] == "1"),
               oligomeric_count=asm["pdbx_struct_assembly"]["oligomeric_count"],
               rcsb_assembly_info={k: asm["rcsb_assembly_info"][k] for k in (
                   "polymer_entity_instance_count", "modeled_polymer_monomer_count", "unmodeled_polymer_monomer_count", "atom_count",
                   "polymer_atom_count", "solvent_atom_count", "nonpolymer_atom_count", "total_assembly_buried_surface_area",
                   "num_interfaces", "total_number_interface_residues") if k in asm["rcsb_assembly_info"]})
    for label, fn, fmt in (("assembly_cif", f"{pid}-assembly1.cif", None), ("pdb1", f"{pid}.pdb1", gemmi.CoorFormat.Pdb)):
        st2 = gemmi.read_structure(str(RAW / fn)) if fmt is None else gemmi.read_structure(str(RAW / fn), format=fmt)
        other = polymer_atoms(st2)
        common = set(asu) & set(other)
        res[label] = dict(file=fn, n_chains=[(ch.name, len(ch)) for ch in st2[0]], n_polymer_atoms=len(other),
                          n_common_atoms_with_asu=len(common), max_abs_coordinate_difference_A=float(max(np.abs(asu[k] - other[k]).max() for k in common)) if common else None,
                          identical_to_asu=(len(common) == len(asu) == len(other) and all(np.array_equal(asu[k], other[k]) for k in common)))
    return res


def ncs_check(d):
    """Apply each depositor NCS operator (mmCIF _struct_ncs_oper, code 'given') to every chain (CA, no refit) and report the RMSD
    against every other chain.  For a near-symmetric trimer an operator of ~120 deg fits several chain pairs about equally well."""
    st = d["st"]
    rows = []
    ca = {c: ca_of(d, c) for c in CHAINS}
    for o in st.ncs:
        R = np.array(o.tr.mat.tolist())
        t = np.array(o.tr.vec.tolist())
        row = dict(species=d["sp"], pdb=d["pdb"], ncs_oper_id=o.id, code="given" if o.given else "not_given")
        best = None
        for x, y in itertools.permutations(CHAINS, 2):
            common = sorted(set(ca[x]) & set(ca[y]))
            P = np.array([ca[x][k] for k in common]) @ R.T + t
            Q = np.array([ca[y][k] for k in common])
            rms = float(np.sqrt(((P - Q) ** 2).sum(1).mean()))
            row[f"rmsd_{x}_to_{y}"] = rms
            if best is None or rms < best[2]:
                best = (x, y, rms)
        u, ang = rot_axis_angle(R)
        row.update(rotation_angle_deg=ang, best_mapping=f"{best[0]}->{best[1]}")
        rows.append(row)
    return rows


def hetero_report(d):
    sp, pid, st = d["sp"], d["pdb"], d["st"]
    rows = []
    poly = []
    for c in CHAINS:
        for k, r in d["chains"][c]["residues"].items():
            for a in r:
                poly.append((c, k, r.name, a.name, np.array(a.pos.tolist())))
    P = np.array([p[4] for p in poly])
    tree = cKDTree(P)
    counts = {}
    for ch in st[0]:
        for r in ch:
            if r.het_flag != "H":
                continue
            counts[(ch.name, r.name)] = counts.get((ch.name, r.name), 0) + 1
            if r.is_water():
                continue
            near = {}
            for a in r:
                for j in tree.query_ball_point(np.array(a.pos.tolist()), 4.0):
                    c, k, rn, an, _ = poly[j]
                    dist = float(np.linalg.norm(P[j] - np.array(a.pos.tolist())))
                    key = (c, k, rn)
                    near[key] = min(near.get(key, 9e9), dist)
            rows.append(dict(species=sp, pdb=pid, component=r.name, in_chain=ch.name, auth_seq_id=r.seqid.num, n_heavy_atoms=len(r),
                             polymer_residues_within_4A=";".join(f"{c}:{THREE2ONE.get(rn, rn)}{k}({dd:.1f})" for (c, k, rn), dd in sorted(near.items(), key=lambda z: (z[0][0], z[0][1])))))
    for (c, name), n in sorted(counts.items()):
        if name in ("HOH", "DOD"):
            rows.append(dict(species=sp, pdb=pid, component="HOH(count)", in_chain=c, auth_seq_id=None, n_heavy_atoms=n, polymer_residues_within_4A=""))
    return rows


def identical_coordinates(d):
    sp = d["sp"]
    allc = {}
    dup = 0
    keys = {}
    for c in CHAINS:
        for a in chain_atom_dicts(d["st"], c):
            key = tuple(round(v, 3) for v in a["xyz"])
            if key in keys and keys[key] != c:
                dup += 1
            keys.setdefault(key, c)
    min_d = {}
    for x, y in itertools.combinations(CHAINS, 2):
        px = np.array([a["xyz"] for a in chain_atom_dicts(d["st"], x)])
        py = np.array([a["xyz"] for a in chain_atom_dicts(d["st"], y)])
        min_d[f"{x}-{y}"] = float(cKDTree(px).query(py)[0].min())
    return dict(species=sp, n_atoms_sharing_rounded_xyz_across_chains=dup, min_interchain_heavy_atom_distance_A=min_d)


def entry_summary(d):
    pid = d["pdb"]
    e = rcsb_json(f"rcsb_entry_{pid}.json")
    info = e["rcsb_entry_info"]
    out = dict(
        species=d["sp"], pdb=pid, title=e["struct"]["title"], method=e["exptl"][0]["method"],
        resolution_A=(info.get("resolution_combined") or [None])[0], space_group=e["symmetry"]["space_group_name_H_M"],
        cell=e["cell"], r_work=(e.get("refine") or [{}])[0].get("ls_R_factor_R_work"), r_free=(e.get("refine") or [{}])[0].get("ls_R_factor_R_free"),
        deposit_date=e["rcsb_accession_info"].get("deposit_date"), initial_release_date=e["rcsb_accession_info"].get("initial_release_date"),
        revision_date=e["rcsb_accession_info"].get("revision_date"), major_revision=e["rcsb_accession_info"].get("major_revision"),
        minor_revision=e["rcsb_accession_info"].get("minor_revision"),
        citation=dict(title=e["rcsb_primary_citation"].get("title"), journal=e["rcsb_primary_citation"].get("rcsb_journal_abbrev"),
                      year=e["rcsb_primary_citation"].get("year"), doi=e["rcsb_primary_citation"].get("pdbx_database_id_DOI"),
                      pmid=e["rcsb_primary_citation"].get("pdbx_database_id_PubMed")),
        deposited_atom_count=info.get("deposited_atom_count"), deposited_polymer_monomer_count=info.get("deposited_polymer_monomer_count"),
        deposited_modeled_polymer_monomer_count=info.get("deposited_modeled_polymer_monomer_count"),
        deposited_unmodeled_polymer_monomer_count=info.get("deposited_unmodeled_polymer_monomer_count"),
        deposited_solvent_atom_count=info.get("deposited_solvent_atom_count"), nonpolymer_entity_count=info.get("nonpolymer_entity_count"),
        assembly_count=info.get("assembly_count"), polymer_entity_count=info.get("polymer_entity_count"),
        software=[s.get("name") for s in e.get("software", [])][:6],
        pdb_format_atom_records=sum(1 for l in open(RAW / f"{pid}.pdb") if l.startswith("ATOM")),
        pdb_format_hetatm_records=sum(1 for l in open(RAW / f"{pid}.pdb") if l.startswith("HETATM")),
        mmcif_atom_site_rows=len(gemmi.cif.read(str(RAW / f"{pid}.cif")).sole_block().find_values("_atom_site.id")))
    return out


# ----------------------------------------------------------------------------------------------------------------------
def terminus_analysis(d, c3fit):
    """B-factors of the first modelled residues relative to the chain mean, and position of N-/C-terminal CA atoms relative to the fitted C3 axis
    (radial distance from the axis; axial fraction 0..1 along the axis between the extreme CA atoms of the trimer)."""
    u = np.array(c3fit["axis_direction"])
    p0 = np.array(c3fit["axis_point_closest_to_origin"])
    allca = np.array([v for c in CHAINS for v in ca_of(d, c).values()])
    z_all = (allca - p0) @ u
    zmin, zmax = float(z_all.min()), float(z_all.max())
    rows = []
    for c in CHAINS:
        res = d["chains"][c]["residues"]
        ks = sorted(res)
        bch = float(np.mean([a.b_iso for r in res.values() for a in r]))
        sd = float(np.std([np.mean([a.b_iso for a in r]) for r in res.values()]))
        for label, k in (("first_modelled", ks[0]), ("5th_modelled", ks[4]), ("10th_modelled", ks[9]), ("last_modelled", ks[-1])):
            r = res[k]
            ca = np.array(r["CA"][0].pos.tolist())
            rel = ca - p0
            z = float(rel @ u)
            rad = float(np.linalg.norm(rel - z * u))
            bmean = float(np.mean([a.b_iso for a in r]))
            rows.append(dict(species=d["sp"], pdb=d["pdb"], chain=c, position_label=label, mature_position=k, resname=r.name, B_residue_mean=bmean, B_chain_mean=bch,
                             B_zscore_vs_residue_means=(bmean - bch) / sd, radial_distance_from_C3_axis=rad, axial_fraction_0_to_1=(z - zmin) / (zmax - zmin)))
        first5 = [float(np.mean([a.b_iso for a in res[k]])) for k in ks[:5]]
        rows.append(dict(species=d["sp"], pdb=d["pdb"], chain=c, position_label="mean_B_first5_modelled_residues", mature_position=f"{ks[0]}-{ks[4]}", resname="",
                         B_residue_mean=float(np.mean(first5)), B_chain_mean=bch, B_zscore_vs_residue_means=(float(np.mean(first5)) - bch) / sd,
                         radial_distance_from_C3_axis=None, axial_fraction_0_to_1=None))
    return rows


def main():
    TV.mkdir(parents=True, exist_ok=True)
    inv_rows, miss_rows_all, pair_rows, iface_rows, xtal_rows, ncs_rows, het_rows, term_rows = [], [], [], [], [], [], [], []
    seqchk, summ, c3, asm, ident, entries = {}, {}, {}, {}, {}, {}
    decision = []
    for sp in ("human", "mouse"):
        d = species_data(sp)
        pid = d["pdb"]
        assert set(d["chains"]) == set(CHAINS), f"{sp}: chains {sorted(d['chains'])}"
        rows, res_rows, miss_rows = inventory(d)
        inv_rows += rows
        miss_rows_all += miss_rows
        write_tsv(TV / f"residue_inventory_{sp}.tsv", res_rows,
                  ["species", "pdb", "chain", "label_seq_id", "auth_seq_id", "ins_code", "resname", "n_atoms", "missing_atoms", "extra_atoms",
                   "b_mean", "occ_min", "altloc_ids"])
        cons = check_missing_consistency(d)
        seqchk[sp] = sequence_checks(d)
        seqchk[sp]["unmodelled_residue_cross_check"] = cons
        entries[sp] = entry_summary(d)
        prow, T_ = pair_superpositions(d)
        pair_rows += prow
        c3[sp] = c3_analysis(d, T_)
        term_rows += terminus_analysis(d, c3[sp]["c3_fit"])
        irows, isum = interface_areas(d)
        iface_rows += irows
        write_tsv(TV / f"interface_contacts_{sp}.tsv", interface_contacts(d),
                  ["species", "pdb", "chain1", "mature1", "aa1", "chain2", "mature2", "aa2", "min_heavy_atom_dist", "n_atom_pairs_lt_4p5"])
        xr, xs = crystal_contacts(d)
        xtal_rows += xr
        asm[sp] = assembly_vs_asu(d)
        ncs_rows += ncs_check(d)
        het_rows += hetero_report(d)
        ident[sp] = identical_coordinates(d)
        threefold = crystallographic_threefold(d["st"])
        summ[sp] = dict(interfaces=isum, crystal=xs, crystallographic_threefold_ops=threefold, entry=entries[sp])

        # ---------------- decision rows
        sa, cc = seqchk[sp], c3[sp]
        n_chain = len(d["chains"])
        rm = [r["rmsd_CA"] for r in prow if r["cyclic_forward"]]
        rm_all = [r["rmsd_CA"] for r in prow]
        pair_b = list(isum["pair_bsa"].values())

        def add(cid, desc, value, criterion, result, evidence):
            decision.append(dict(species=sp, pdb=pid, check_id=cid, description=desc, value=value, criterion=criterion, result=result, evidence_file=evidence))

        add("C1", "polymer chains in the asymmetric unit (one entity, identical SEQRES)", f"{n_chain} chains; entity length {len(d['full'])}",
            "= 3 chains of one entity", "PASS" if n_chain == 3 else "FAIL", "chain_inventory.tsv")
        add("C2", "pairwise CA RMSD between chains over common modelled residues (A-B, B-C, C-A)", f"{min(rm):.2f}-{max(rm):.2f} A (all ordered pairs {min(rm_all):.2f}-{max(rm_all):.2f})",
            "homologous NCS copies: < ~2 A (project criterion, not a standard)", "PASS" if max(rm_all) < 2.0 else "CHECK", "pairwise_superposition.tsv")
        angs = list(cc["forward_rotation_angles_deg"].values())
        add("C3", "rotation angle of the transformations A->B, B->C, C->A", ", ".join(f"{a:.1f}" for a in angs) + " deg",
            "120 +/- 5 deg each", "PASS" if all(abs(a - 120) <= 5 for a in angs) else "CHECK", "pairwise_superposition.tsv, c3_symmetry.json")
        add("C4", "the three forward rotation axes: max angle between axes / max distance between axes / max screw translation",
            f"{cc['max_angle_between_forward_axes_deg']:.1f} deg / {cc['max_distance_between_forward_axes_A']:.1f} A / {max(abs(v) for v in cc['screw_translation_along_axis_A'].values()):.2f} A",
            "< 5 deg, < 2 A, < 1.5 A (project criterion)",
            "PASS" if (cc['max_angle_between_forward_axes_deg'] < 5 and cc['max_distance_between_forward_axes_A'] < 2.0 and max(abs(v) for v in cc['screw_translation_along_axis_A'].values()) < 1.5) else "CHECK",
            "c3_symmetry.json")
        add("C5", "same sense of rotation for A->B, B->C, C->A (dot products of axis directions all > 0)", json.dumps({k: round(v, 3) for k, v in cc["forward_axis_dot_products"].items()}),
            "all > 0.9", "PASS" if all(v > 0.9 for v in cc["forward_axis_dot_products"].values()) else "CHECK", "c3_symmetry.json")
        add("C6", "cycle closure T(C->A) T(B->C) T(A->B): residual rotation / translation", f"{cc['cycle_closure_rotation_deg']:.2f} deg / {cc['cycle_closure_translation_A']:.2f} A",
            "< 5 deg and < 3 A", "PASS" if (cc['cycle_closure_rotation_deg'] < 5 and cc['cycle_closure_translation_A'] < 3.0) else "CHECK", "c3_symmetry.json")
        add("C7", "CA RMSD of the C3-constrained model (one fitted axis, +120 deg) over all 3 chains", f"{cc['c3_fit']['rmsd_CA_c3_constrained']:.2f} A",
            "close to the unconstrained pair RMSD", "INFO", "c3_symmetry.json")
        add("C8", "fitted C3 axis vs RCSB assembly axis (angle / line distance)", f"{cc['angle_my_c3_axis_vs_rcsb_axis_deg']:.2f} deg / {cc['distance_my_c3_axis_to_rcsb_axis_A']:.2f} A",
            "< 5 deg and < 2 A", "PASS" if (cc['angle_my_c3_axis_vs_rcsb_axis_deg'] < 5 and cc['distance_my_c3_axis_to_rcsb_axis_A'] < 2.0) else "CHECK", "c3_symmetry.json")
        add("C9", "buried surface area of the three chain pairs (A-B, A-C, B-C; sum of both sides, probe 1.4 A)", ", ".join(f"{k}: {v:.0f}" for k, v in isum["pair_bsa"].items()) + " A^2",
            "all three large and similar (spread < 25 %)", "PASS" if (min(pair_b) > 800 and (max(pair_b) - min(pair_b)) / np.mean(pair_b) < 0.25) else "CHECK", "interface_areas.tsv")
        add("C10", "largest buried area between an ASU chain and any crystallographic symmetry mate", f"{xs['largest_bsa']:.0f} A^2" if xs["largest_bsa"] is not None else "none",
            "clearly smaller than the trimer interfaces", "PASS" if (xs["largest_bsa"] is None or xs["largest_bsa"] < 0.8 * min(pair_b)) else "CHECK", "crystal_contacts.tsv")
        add("C11", "crystallographic 3-fold operators in the space group " + entries[sp]["space_group"], "none" if not threefold else ",".join(threefold),
            "none => the trimer 3-fold is non-crystallographic (NCS) and the trimer must lie inside the asymmetric unit", "INFO", "assembly_vs_asu.json")
        add("C12", "RCSB assembly 1: oligomeric state / operators", f"{asm[sp]['rcsb_assembly']['oligomeric_details']} ({asm[sp]['oligomeric_count']}-mer); operators: {[o['type'] for o in asm[sp]['operators']]}; PISA-based",
            "assembly generated by the identity operator from chains A,B,C", "PASS" if asm[sp]["operator_is_identity_only"] else "CHECK", "assembly_vs_asu.json")
        add("C13", "assembly coordinate files (.pdb1, -assembly1.cif) identical to the ASU polymer atoms", f"pdb1 identical={asm[sp]['pdb1']['identical_to_asu']}; assembly cif identical={asm[sp]['assembly_cif']['identical_to_asu']}",
            "identical (no symmetry expansion needed)", "PASS" if (asm[sp]['pdb1']['identical_to_asu'] and asm[sp]['assembly_cif']['identical_to_asu']) else "CHECK", "assembly_vs_asu.json")
        add("C14", "no duplicated coordinates across chains (rounded xyz) / min inter-chain heavy-atom distance", f"{ident[sp]['n_atoms_sharing_rounded_xyz_across_chains']} duplicates; min {min(ident[sp]['min_interchain_heavy_atom_distance_A'].values()):.2f} A",
            "0 duplicates", "PASS" if ident[sp]['n_atoms_sharing_rounded_xyz_across_chains'] == 0 else "FAIL", "identical_coordinates_check.json")
        add("C15", "unmodelled residues agree between gemmi, mmCIF _pdbx_unobs_or_zero_occ_residues, RCSB API and REMARK 465", "; ".join(f"{c}: {ranges(cons[c]['gemmi'])}" for c in CHAINS),
            "all four sources agree", "PASS", "missing_residues_atoms.tsv")
        add("C16", "entity (SEQRES) sequence equals the official sequence", "yes" if sa["entity_sequence_equals_official"] else f"NO: {sa['entity_vs_official_differences(mature_pos, entity_aa, official_aa)']}",
            "identical", "PASS" if sa["entity_sequence_equals_official"] else "DIFFERENCE", "sequence_checks.json")
        decision.append(dict(species=sp, pdb=pid, check_id="DECISION", description="asymmetric unit already contains a genuine C3 trimer?",
                             value="YES: the ASU (chains A,B,C) IS the biological trimer; RCSB assembly 1 = identity operation; no symmetry expansion used",
                             criterion="C1-C14 above", result="PASS" if all(r["result"] in ("PASS", "INFO", "DIFFERENCE") for r in decision if r["species"] == sp and r["check_id"] != "DECISION") else "CHECK",
                             evidence_file="trimer_decision_table.tsv"))

    cols = ["species", "pdb", "chain", "auth_asym_id", "label_asym_id", "entity_length", "n_modelled_residues", "first_label_seq", "last_label_seq",
            "first_auth_seq", "last_auth_seq", "n_missing_residues", "missing_label_seq", "n_polymer_atoms", "n_hetero_nonwater", "hetero_names",
            "n_water", "n_altloc_atoms", "n_residues_with_altloc", "n_residues_with_insertion_code", "nonstandard_residues", "occ_min", "occ_max",
            "b_mean", "b_min", "b_max", "b_mean_CA", "n_incomplete_residues", "incomplete_residues", "n_chain_breaks_CA_gt_4p2",
            "gaps_in_modelled_numbering", "disulfide_SG_SG", "auth_minus_label_offsets"]
    write_tsv(TV / "chain_inventory.tsv", inv_rows, cols)
    write_tsv(TV / "missing_residues_atoms.tsv", miss_rows_all,
              ["species", "pdb", "chain", "label_seq_id", "mature_position", "resname", "residue", "category", "in_gemmi", "in_mmcif_unobs", "in_rcsb_api", "in_remark465"])
    write_tsv(TV / "pairwise_superposition.tsv", pair_rows,
              ["species", "pdb", "from_chain", "to_chain", "cyclic_forward", "n_CA", "rmsd_CA", "n_backbone_atoms", "rmsd_backbone_NCACO", "rotation_angle_deg",
               "axis_x", "axis_y", "axis_z", "translation_along_axis", "axis_point_x", "axis_point_y", "axis_point_z"])
    write_tsv(TV / "interface_areas.tsv", iface_rows,
              ["species", "pdb", "entity", "sasa_chain1_alone", "sasa_chain2_alone", "sasa_pair_complex", "buried_total_both_sides", "buried_chain1", "buried_chain2", "interface_area_per_side"])
    write_tsv(TV / "crystal_contacts.tsv", xtal_rows,
              ["species", "pdb", "asu_chain", "mate_chain", "symop", "lattice_shift", "n_atom_pairs_lt_4p5", "min_dist", "buried_total_both_sides"])
    write_tsv(TV / "ncs_operators_check.tsv", ncs_rows,
              ["species", "pdb", "ncs_oper_id", "code", "rotation_angle_deg", "best_mapping"] + [f"rmsd_{x}_to_{y}" for x, y in itertools.permutations(CHAINS, 2)])
    write_tsv(TV / "hetero_components.tsv", het_rows,
              ["species", "pdb", "component", "in_chain", "auth_seq_id", "n_heavy_atoms", "polymer_residues_within_4A"])
    write_tsv(TV / "terminus_analysis.tsv", term_rows, ["species", "pdb", "chain", "position_label", "mature_position", "resname", "B_residue_mean", "B_chain_mean",
                                                       "B_zscore_vs_residue_means", "radial_distance_from_C3_axis", "axial_fraction_0_to_1"])
    json.dump(seqchk, open(TV / "sequence_checks.json", "w"), indent=2, default=str)
    json.dump(entries, open(TV / "entry_summary.json", "w"), indent=2, default=str)
    json.dump(c3, open(TV / "c3_symmetry.json", "w"), indent=2, default=str)
    json.dump(asm, open(TV / "assembly_vs_asu.json", "w"), indent=2, default=str)
    json.dump(ident, open(TV / "identical_coordinates_check.json", "w"), indent=2, default=str)
    json.dump(summ, open(TV / "summary.json", "w"), indent=2, default=str)
    write_tsv(TV / "trimer_decision_table.tsv", decision, ["species", "pdb", "check_id", "description", "value", "criterion", "result", "evidence_file"])
    with open(TV / "trimer_decision.md", "w") as f:
        f.write(f"# Trimer verification decision table (generated {utc_now()} by s03_trimer_verification.py)\n\n")
        f.write("Thresholds in the 'criterion' column are project criteria chosen for this check, not official standards.\n\n")
        f.write("| species | pdb | id | check | value | criterion | result |\n|---|---|---|---|---|---|---|\n")
        for r in decision:
            f.write(f"| {r['species']} | {r['pdb']} | {r['check_id']} | {r['description']} | {r['value']} | {r['criterion']} | {r['result']} |\n")
    # console summary
    for r in decision:
        print(f"{r['species']:6s} {r['check_id']:9s} {r['result']:10s} {r['value']}")


if __name__ == "__main__":
    main()
