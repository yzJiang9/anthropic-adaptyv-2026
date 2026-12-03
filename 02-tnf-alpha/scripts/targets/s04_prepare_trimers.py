#!/usr/bin/env python
"""Step 4: model-ready trimers (mmCIF + PDB), modification log, SASA tables.

Reads ONLY targets/raw (+ targets/raw/donors for the Asp143 graft) and the graft plan from s03b.  Outputs (targets/prepared/):

  human_trimer.cif / .pdb                  DESIGN TARGET = 1TNF chains A,B,C, protein only; entity sequence == official 157-aa human sequence:
                                           Leu143 of every chain converted to Asp143 by grafting CG/OD1/OD2 of a wild-type donor Asp143
  human_trimer_1TNF_asdeposited.cif / .pdb REFERENCE ONLY: faithful to 1TNF (Leu143 kept, flagged); never use as a design target
  mouse_trimer.cif / .pdb                  DESIGN TARGET = 2TNF chains A,B,C, protein only (waters/TRS/IPA removed); sequence == official mouse
  modifications.tsv                        the Asp143 graft log (one row per chain)
  removed_components.tsv                   waters / ligands / altloc atoms removed per model
  prepared_vs_official_differences.tsv     EVERY difference between each prepared file and the official sequence (unmodelled residues,
                                           residue identity, incomplete side chains, grafted atoms)
  per_residue_sasa_human.tsv / _mouse.tsv  SASA trimer vs isolated protomer, interface burial (design targets)
  prepared_manifest.json                   file list with sha256, counts, SASA settings, summary of modifications

Rules applied to every model
  * only polymer atoms of chains A, B, C are kept (waters, TRS, IPA, any HETATM removed); hydrogens removed (none present);
  * altloc rule (common.resolve_altlocs): highest mean occupancy, ties -> alphabetically first; neither entry contains altlocs;
  * residue numbering (auth_seq_id in CIF, resSeq in PDB) = mature_position = label_seq_id = position in _entity_poly_seq;
    insertion codes blank; chain IDs A,B,C = label_asym_id = auth_asym_id;
  * unmodelled residues stay unmodelled (no coordinates are invented; they remain listed in _entity_poly_seq / SEQRES);
  * crystal metadata (cell, space group, NCS, assembly records, refinement statistics) is NOT carried over: these are models of the
    isolated trimer, not crystal files.  Provenance is stored in _struct.title, a _tnf_prepared category (CIF) and REMARK 999 (PDB).
"""
import itertools
import json
import sys
from pathlib import Path

import gemmi
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import (OFFICIAL, PREP, PROJ, RAW, SPECIES, THREE2ONE, ONE2THREE, atom_sasa, best_pairing_rmsd, biotite_atoms, chain_atom_dicts,  # noqa: E402
                    dihedral, expected_atoms, graft_asp, GRAFT_ATOMS, LEU_REMOVED, load_asu, max_asa_table, per_residue_sum, polymer_entity,
                    resolve_altlocs, sha256_file, utc_now, write_tsv, TV, SASA_PROBE, SASA_POINTS, SASA_RADII)
from s03b_d143_audit import map_chain, res_atoms, tnf_chains, xyz  # noqa: E402

CHAINS = ("A", "B", "C")
GRAFT_RES = 143
CLASH_MIN = 2.8
INTERFACE_ANY, INTERFACE_STRONG = 1.0, 10.0   # A^2 thresholds on delta-SASA (trimer vs isolated protomer)
MODELS = {
    "human_trimer": dict(species="human", variant="design", entry_id="TNFH",
                         title="Human TNF-alpha soluble trimer, DESIGN TARGET prepared from PDB 1TNF chains A-C (protein only, mature numbering; "
                               "Leu143 of 1TNF restored to the official Asp143 by side-chain graft)"),
    "human_trimer_1TNF_asdeposited": dict(species="human", variant="asdeposited", entry_id="TNFD",
                                          title="REFERENCE ONLY - PDB 1TNF chains A-C as deposited (protein only, mature numbering); carries Leu143 "
                                                "where the official human sequence has Asp143; NOT a design target"),
    "mouse_trimer": dict(species="mouse", variant="design", entry_id="TNFM",
                         title="Mouse TNF-alpha soluble trimer, DESIGN TARGET prepared from PDB 2TNF chains A-C (protein only, waters/TRS/IPA removed, "
                               "mature numbering)"),
}


# ----------------------------------------------------------------------------------------------------------------------
def selftest_altloc():
    """The altloc rule is never triggered by 1TNF/2TNF; test it on a synthetic residue."""
    r = gemmi.Residue()
    r.name = "SER"
    for name, alt, occ in (("N", "\0", 1.0), ("CA", "\0", 1.0), ("OG", "A", 0.4), ("OG", "B", 0.6), ("CB", "A", 0.4), ("CB", "B", 0.6)):
        a = gemmi.Atom()
        a.name, a.altloc, a.occ = name, alt, occ
        a.element = gemmi.Element("O" if name == "OG" else "C")
        r.add_atom(a)
    kept, best, alts = resolve_altlocs(r)
    assert best == "B" and alts == ["A", "B"] and sorted(a.name for a in kept) == ["CA", "CB", "N", "OG"] and all(a.altloc in ("\0", "B") for a in kept)
    r2 = gemmi.Residue()
    r2.name = "SER"
    for name, alt, occ in (("OG", "A", 0.5), ("OG", "B", 0.5)):
        a = gemmi.Atom()
        a.name, a.altloc, a.occ, a.element = name, alt, occ, gemmi.Element("O")
        r2.add_atom(a)
    _, best2, _ = resolve_altlocs(r2)
    assert best2 == "A", "tie must go to the alphabetically first altloc"
    return True


def strip_altlocs(st):
    """apply the altloc rule in place; returns number of removed atoms and of altloc residues"""
    removed = n_res = 0
    for ch in st[0]:
        for res in ch:
            kept, best, alts = resolve_altlocs(res)
            if not alts:
                continue
            n_res += 1
            keep_ids = {id(a) for a in kept}
            for a in list(res):
                if id(a) not in keep_ids:
                    res.remove_atom(a.name, a.altloc)
                    removed += 1
            for a in res:
                a.altloc = "\0"
    return removed, n_res


def removed_components_report(st, name):
    rows = []
    for ch in st[0]:
        cnt = {}
        for r in ch:
            if r.het_flag == "H":
                cnt.setdefault(r.name, []).append(r)
        for rn, lst in sorted(cnt.items()):
            rows.append(dict(model=name, chain=ch.name, component=rn, n_residues=len(lst), n_atoms=sum(len(r) for r in lst),
                             auth_seq_ids=(",".join(str(r.seqid.num) for r in lst) if rn not in ("HOH", "DOD") else
                                           f"{min(r.seqid.num for r in lst)}-{max(r.seqid.num for r in lst)} ({len(lst)} waters)"),
                             action="removed"))
    return rows


def round3(p):
    return tuple(round(float(v), 3) for v in p)


def build_model(name, cfg, plan):
    sp, variant = cfg["species"], cfg["variant"]
    st = load_asu(sp)
    removed = removed_components_report(st, name)
    n_atoms_before = sum(len(r) for ch in st[0] for r in ch)
    st.remove_ligands_and_waters()
    st.remove_hydrogens()
    st.remove_empty_chains()
    for i in reversed(range(len(st.entities))):
        if st.entities[i].entity_type.name != "Polymer":
            st.entities.pop(i)
    alt_removed, alt_res = strip_altlocs(st)
    for ch in st[0]:
        assert ch.name in CHAINS
        assert all(r.het_flag == "A" for r in ch), f"non-polymer residue left in chain {ch.name}"
    n_atoms_after = sum(len(r) for ch in st[0] for r in ch)
    removed.append(dict(model=name, chain="A,B,C", component="altloc atoms", n_residues=alt_res, n_atoms=alt_removed,
                        auth_seq_ids="", action="removed by altloc rule (none present in 1TNF/2TNF)"))

    # --- Asp143 graft (human design target only)
    mods = []
    if sp == "human" and variant == "design":
        for cname in CHAINS:
            pl = plan["plan"][cname]
            donor_file = PROJ / pl["donor_file"]
            assert sha256_file(donor_file) == pl["donor_file_sha256"], "donor file changed since the graft plan was made"
            dst = gemmi.read_structure(str(donor_file))
            dst.remove_hydrogens()
            mp, nal, nid = tnf_chains(dst)[pl["donor_chain"]]
            dres = mp[GRAFT_RES]
            assert dres.name == "ASP"
            dxyz = {n: xyz(a) for n, a in res_atoms(dres).items() if n in ("N", "CA", "C", "CB", "CG", "OD1", "OD2")}
            res = {int(r.label_seq): r for r in st[0][cname].get_polymer()}[GRAFT_RES]
            assert res.name == "LEU", (cname, res.name)
            txyz = {n: xyz(a) for n, a in res_atoms(res).items()}
            g = graft_asp(txyz, dxyz)
            new = {n: np.array(round3(p)) for n, p in g["new"].items()}
            rms_leu, pairing = best_pairing_rmsd(new, txyz)
            bfac = {"CG": txyz and res["CG"][0].b_iso, "OD1": res[pairing["OD1"]][0].b_iso, "OD2": res[pairing["OD2"]][0].b_iso}
            removed_atoms = []
            for an in LEU_REMOVED:
                res.remove_atom(an, "\0")
                removed_atoms.append(an)
            res.name = "ASP"
            for an in GRAFT_ATOMS:
                a = gemmi.Atom()
                a.name = an
                a.element = gemmi.Element("C" if an == "CG" else "O")
                a.pos = gemmi.Position(*[float(v) for v in new[an]])
                a.occ = 1.0
                a.b_iso = float(bfac[an])
                a.altloc = "\0"
                res.add_atom(a)
            mods.append(dict(cname=cname, plan=pl, local_rmsd4=g["local_rmsd4"], anchored=g["anchored_rmsd_NCAC"], rms_leu=rms_leu, pairing=pairing,
                             donor_auth=dres.seqid.num, bfac=bfac, removed=removed_atoms))
        fs = list(polymer_entity(st).full_sequence)
        assert fs[GRAFT_RES - 1] == "LEU"
        fs[GRAFT_RES - 1] = "ASP"
        polymer_entity(st).full_sequence = fs

    # --- renumber (auth = label = mature), update disulfide connections, clean metadata
    old2new = {}
    for ch in st[0]:
        for r in ch.get_polymer():
            old2new[(ch.name, r.seqid.num, r.seqid.icode)] = int(r.label_seq)
    for conn in st.connections:
        for pn in ("partner1", "partner2"):
            p = getattr(conn, pn)
            p.res_id.seqid = gemmi.SeqId(old2new[(p.chain_name, p.res_id.seqid.num, p.res_id.seqid.icode)], " ")
    for ch in st[0]:
        for r in ch.get_polymer():
            r.seqid = gemmi.SeqId(int(r.label_seq), " ")
            r.subchain = ch.name   # label_asym_id == chain id (A, B, C)
    st.cell = gemmi.UnitCell()
    st.spacegroup_hm = ""
    st.assemblies.clear()
    st.ncs.clear()
    for lst in (st.meta.refinement, st.meta.crystals, st.meta.experiments, st.meta.software, st.meta.authors):
        lst.clear()
    st.meta.solved_by = ""
    st.meta.starting_model = ""
    for key in ("_pdbx_database_status.recvd_initial_deposition_date", "_cell.Z_PDB", "_exptl.method"):
        try:
            del st.info[key]
        except Exception:
            pass
    st.name = name
    st.info["_entry.id"] = cfg["entry_id"]
    st.info["_struct.title"] = cfg["title"]
    st.info["_struct_keywords.pdbx_keywords"] = "CYTOKINE"
    st.info["_struct_keywords.text"] = "TNF-alpha, soluble trimer, prepared target, mature numbering"
    st.assign_serial_numbers()
    return st, mods, removed, dict(n_atoms_before=n_atoms_before, n_atoms_after=n_atoms_after)


# ----------------------------------------------------------------------------------------------------------------------
def write_model(st, name, cfg, mods, plan_meta):
    sp = cfg["species"]
    src = SPECIES[sp]["pdb"]
    src_sha = sha256_file(RAW / f"{src}.cif")
    # ------- mmCIF
    g = gemmi.MmcifOutputGroups(False)
    for k in ("entry", "entity", "entity_poly", "entity_poly_seq", "struct_asym", "conn", "chem_comp", "atoms", "auth_all", "group_pdb", "atom_type",
              "title_keywords", "block_name"):
        setattr(g, k, True)
    doc = st.make_mmcif_document(g)
    block = doc.sole_block()
    q = gemmi.cif.quote
    prov = [("source_entry", src), ("source_file", f"targets/raw/{src}.cif"), ("source_file_sha256", src_sha), ("model_name", name),
            ("design_target", "yes" if cfg["variant"] == "design" else "NO - reference only"),
            ("numbering", "auth_seq_id == label_seq_id == mature_position (1 = first residue of the soluble construct)"),
            ("uniprot", f"{SPECIES[sp]['uniprot']} {SPECIES[sp]['u_start']}-{SPECIES[sp]['u_end']}"),
            ("script", "scripts/targets/s04_prepare_trimers.py (generation time is stored in prepared_manifest.json, not here, so that regeneration is byte-identical)"),
            ("removed", "waters, ligands (TRS, IPA), hydrogens, altloc atoms (none), crystal cell/NCS/assembly/refinement metadata"),
            ("unmodelled_residues", "kept unmodelled; listed in _entity_poly_seq; no coordinates invented")]
    if mods:
        prov.append(("modification", "Leu143 -> Asp143 on chains A,B,C by grafting CG/OD1/OD2 of a wild-type donor Asp143; see targets/prepared/modifications.tsv"))
    if cfg["variant"] == "asdeposited":
        prov.append(("warning", "contains Leu143 (1TNF as deposited) where the official sequence has Asp143; do NOT use as design target"))
    for k, v in prov:
        block.set_pair(f"_tnf_prepared.{k}", q(v))
    if mods:
        lp = block.init_loop("_tnf_prepared_graft.", ["chain", "label_seq_id", "old_comp_id", "new_comp_id", "donor_pdb", "donor_chain", "donor_auth_seq_id",
                                                       "local_rmsd_N_CA_C_CB", "min_dist_to_other_atoms", "closest_partner"])
        for m in mods:
            p = m["plan"]
            lp.add_row([m["cname"], str(GRAFT_RES), "LEU", "ASP", p["donor_pdb"], p["donor_chain"], str(m["donor_auth"]),
                        f"{m['local_rmsd4']:.3f}", f"{p['min_dist_to_other_atoms']:.2f}", q(p["closest_partner"])])
    cif_path = PREP / f"{name}.cif"
    doc.write_file(str(cif_path))
    # ------- PDB
    rem = [f"PREPARED TARGET MODEL {name} (TNF-ALPHA DESIGN PROJECT, TASK S)",
           f"SOURCE ENTRY {src} (RCSB); CHAINS A,B,C OF THE ASYMMETRIC UNIT = BIOLOGICAL TRIMER",
           "RESIDUE NUMBER = MATURE POSITION (1 = FIRST RESIDUE OF THE SOLUBLE CONSTRUCT)",
           "PROTEIN ONLY: WATERS AND LIGANDS REMOVED; UNMODELLED RESIDUES NOT BUILT (SEE SEQRES)",
           f"UNIPROT {SPECIES[sp]['uniprot']} RESIDUES {SPECIES[sp]['u_start']}-{SPECIES[sp]['u_end']} = MATURE 1-{SPECIES[sp]['n']} (DBREF)",
           "BOLTZGEN: USE THE .CIF FILE (BOLTZGEN PDB PARSER DROPS CHAINS B,C OF A HOMOTRIMER)"]
    if mods:
        rem += ["ASP143 RESTORED ON CHAINS A,B,C: CG,OD1,OD2 GRAFTED FROM WILD-TYPE DONOR ASP143 (SEE modifications.tsv)",
                "1TNF HAS LEU143; OFFICIAL/UNIPROT RESIDUE IS ASP143"]
    if cfg["variant"] == "asdeposited":
        rem += ["WARNING: LEU143 AS DEPOSITED IN 1TNF; OFFICIAL RESIDUE IS ASP143. REFERENCE ONLY, NOT A DESIGN TARGET"]
    import textwrap
    lines = []
    for t in rem:
        for k, chunk in enumerate(textwrap.wrap(t, width=66)):
            lines.append(f"REMARK 999 {'' if k == 0 else '  '}{chunk}")
    assert all(len(l) <= 80 for l in lines)
    st.raw_remarks = lines
    opt = gemmi.PdbWriteOptions()
    opt.cryst1_record = False
    pdb_path = PREP / f"{name}.pdb"
    # EXPDTA is dropped: the coordinates are derived from an X-ray entry but modified/cleaned, so the file must not look like a deposit
    pdb_text = "".join(l for l in st.make_pdb_string(opt).splitlines(keepends=True) if not l.startswith("EXPDTA"))
    pdb_path.write_text(pdb_text)
    return cif_path, pdb_path


# ----------------------------------------------------------------------------------------------------------------------
def read_back(cif_path, pdb_path, sp, name):
    """Re-read both written files and verify that they describe exactly the same coordinates / numbering / sequence."""
    s1 = gemmi.read_structure(str(cif_path))
    s1.setup_entities()
    s2 = gemmi.read_structure(str(pdb_path))
    s2.setup_entities()
    info = {}
    seq_ent = "".join(THREE2ONE[x] for x in polymer_entity(s1).full_sequence)
    info["entity_sequence_len"] = len(seq_ent)
    assert [c.name for c in s1[0]] == list(CHAINS) and [c.name for c in s2[0]] == list(CHAINS), "chains"
    for c in CHAINS:
        p1 = list(s1[0][c].get_polymer())
        p2 = list(s2[0][c].get_polymer())
        assert len(p1) == len(p2)
        for r1, r2 in zip(p1, p2):
            assert r1.label_seq == r1.seqid.num == r2.seqid.num, f"{name} {c}: numbering label {r1.label_seq} auth {r1.seqid.num} pdb {r2.seqid.num}"
            assert r1.name == r2.name and r1.seqid.icode == " " and r2.seqid.icode == " "
            assert [a.name for a in r1] == [a.name for a in r2]
            for a1, a2 in zip(r1, r2):
                assert abs(a1.pos.x - a2.pos.x) < 1e-3 and abs(a1.pos.y - a2.pos.y) < 1e-3 and abs(a1.pos.z - a2.pos.z) < 1e-3
                assert abs(a1.b_iso - a2.b_iso) < 6e-3 and a1.occ == a2.occ
        assert all(r.subchain == c for r in s1[0][c]), "label_asym_id must equal chain id"
    info["n_atoms"] = sum(len(r) for ch in s1[0] for r in ch)
    return s1, s2, info


def seq_from_chain(ch, n):
    d = {int(r.label_seq): r for r in ch.get_polymer()}
    return d


def differences_table(model, st, sp):
    off = OFFICIAL[sp]
    rows = []
    for c in CHAINS:
        res = seq_from_chain(st[0][c], len(off))
        for k in range(1, len(off) + 1):
            o = off[k - 1]
            if k not in res:
                rows.append(dict(model=model, species=sp, chain=c, mature_position=k, official_residue=o, prepared_residue="", difference="unmodelled_residue",
                                 detail="present in the official construct and in _entity_poly_seq/SEQRES, no coordinates in the prepared file"))
                continue
            r = res[k]
            one = THREE2ONE.get(r.name, "X")
            have = {a.name for a in r}
            miss = [a for a in expected_atoms(r.name) if a not in have]
            if one != o:
                rows.append(dict(model=model, species=sp, chain=c, mature_position=k, official_residue=o, prepared_residue=one, difference="residue_identity",
                                 detail=f"{r.name} in file vs {ONE2THREE[o]} official"))
            if miss:
                rows.append(dict(model=model, species=sp, chain=c, mature_position=k, official_residue=o, prepared_residue=one, difference="incomplete_side_chain",
                                 detail="missing heavy atoms: " + ",".join(miss) + " (as in the source entry; not rebuilt)"))
    return rows


def sasa_tables(st, sp, name, maxasa):
    atoms = {c: chain_atom_dicts(st, c) for c in CHAINS}
    # isolated protomers
    solo, solo_res = {}, {}
    for c in CHAINS:
        arr = biotite_atoms(atoms[c])
        s = atom_sasa(arr)
        solo[c] = float(s.sum())
        solo_res.update(per_residue_sum(arr, s))
    # trimer
    allat = [a for c in CHAINS for a in atoms[c]]
    arr = biotite_atoms(allat)
    s = atom_sasa(arr)
    tri_res = per_residue_sum(arr, s)
    tri_total = float(s.sum())
    # dimers: burial of chain X residues by chain Y
    dim = {}
    for x, y in itertools.permutations(CHAINS, 2):
        arr = biotite_atoms(atoms[x] + atoms[y])
        s = atom_sasa(arr)
        r = per_residue_sum(arr, s)
        dim[(x, y)] = r
    rows = []
    off = OFFICIAL[sp]
    for c in CHAINS:
        res = seq_from_chain(st[0][c], len(off))
        for k in sorted(res):
            r = res[k]
            key = (c, k)
            have = {a.name for a in r}
            complete = all(a in have for a in expected_atoms(r.name))
            sm, stri = solo_res[key], tri_res[key]
            mx = maxasa[r.name]
            row = dict(species=sp, chain=c, mature_position=k, residue_official=off[k - 1], resname_prepared=r.name, n_atoms=len(r),
                       sidechain_complete=complete, bfactor_mean=float(np.mean([a.b_iso for a in r])),
                       sasa_monomer=sm, sasa_trimer=stri, dsasa_total=sm - stri, rsasa_monomer=sm / mx, rsasa_trimer=stri / mx)
            for y in CHAINS:
                row[f"dsasa_by_{y}"] = 0.0 if y == c else sm - dim[(c, y)][key]
            row["interface_any"] = (sm - stri) >= INTERFACE_ANY
            row["interface_strong"] = (sm - stri) >= INTERFACE_STRONG
            rows.append(row)
    return rows, dict(solo=solo, trimer=tri_total, total_buried=sum(solo.values()) - tri_total)


def main():
    PREP.mkdir(parents=True, exist_ok=True)
    assert selftest_altloc()
    plan = json.load(open(TV / "d143_graft_plan.json"))
    maxasa = max_asa_table()
    manifest = dict(generated_utc=utc_now(), sasa=dict(method="Shrake-Rupley (biotite.structure.sasa)", probe_radius_A=SASA_PROBE, n_points=SASA_POINTS,
                                                       radii=f"{SASA_RADII} united-atom radii (Tsai et al. 1999, biotite.structure.info.vdw_radius_protor)",
                                                       max_asa="Tien et al. 2013 theoretical maxima as bundled in Biopython 1.88 Bio.PDB.DSSP.residue_max_acc['Wilke']",
                                                       interface_thresholds_A2=dict(any=INTERFACE_ANY, strong=INTERFACE_STRONG)),
                    files={}, models={})
    all_removed, all_mods, all_diffs = [], [], []
    states = {}
    for name, cfg in MODELS.items():
        st, mods, removed, counts = build_model(name, cfg, plan)
        cif_path, pdb_path = write_model(st, name, cfg, mods, plan)
        s1, s2, info = read_back(cif_path, pdb_path, cfg["species"], name)
        states[name] = (s1, cfg)
        all_removed += removed
        diffs = differences_table(name, s1, cfg["species"])
        all_diffs += diffs
        ent_seq = "".join(THREE2ONE[x] for x in polymer_entity(s1).full_sequence)
        ent_diff = [(i + 1, ent_seq[i], OFFICIAL[cfg["species"]][i]) for i in range(len(ent_seq)) if ent_seq[i] != OFFICIAL[cfg["species"]][i]]
        manifest["models"][name] = dict(species=cfg["species"], variant=cfg["variant"], source_entry=SPECIES[cfg["species"]]["pdb"], entry_id=cfg["entry_id"],
                                        n_atoms=info["n_atoms"], n_atoms_before_cleanup=counts["n_atoms_before"],
                                        entity_sequence_equals_official=(ent_seq == OFFICIAL[cfg["species"]]), entity_vs_official_differences=ent_diff,
                                        n_modelled_residues_per_chain={c: len(list(s1[0][c].get_polymer())) for c in CHAINS},
                                        files=dict(cif=f"{name}.cif", pdb=f"{name}.pdb"))
        for kind, pth in (("cif", cif_path), ("pdb", pdb_path)):
            manifest["files"][pth.name] = dict(sha256=sha256_file(pth), bytes=pth.stat().st_size)
        for m in mods:
            p = m["plan"]
            all_mods.append(m | dict(model=name))
        print(f"{name}: atoms {counts['n_atoms_before']} -> {info['n_atoms']}; entity==official: {ent_seq == OFFICIAL[cfg['species']]}; "
              f"entity differences {ent_diff}")

    # ---- re-verify the graft on the WRITTEN human design-target file
    s1, _ = states["human_trimer"]
    env = []
    for c in CHAINS:
        for r in s1[0][c].get_polymer():
            for a in r:
                env.append((c, int(r.label_seq), r.name, a.name, np.array([a.pos.x, a.pos.y, a.pos.z])))
    from scipy.spatial import cKDTree
    tree = cKDTree(np.array([e[4] for e in env]))
    mod_rows = []
    for m in all_mods:
        c = m["cname"]
        res = {int(r.label_seq): r for r in s1[0][c].get_polymer()}[GRAFT_RES]
        assert res.name == "ASP" and [a.name for a in res] == ["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"], [a.name for a in res]
        gp = {n: res[n][0] for n in GRAFT_ATOMS}
        dmin, partner, near = 9e9, None, []
        for an, a in gp.items():
            p = np.array([a.pos.x, a.pos.y, a.pos.z])
            for j in tree.query_ball_point(p, 6.0):
                cc, rid, rn, atn, q = env[j]
                if cc == c and rid == GRAFT_RES:
                    continue
                dist = float(np.linalg.norm(p - q))
                near.append(dist)
                if dist < dmin:
                    dmin, partner = dist, f"{an}..{cc}:{THREE2ONE.get(rn, rn)}{rid}:{atn}"
        cb = np.array([res["CB"][0].pos.x, res["CB"][0].pos.y, res["CB"][0].pos.z])
        cg, od1, od2 = (np.array([gp[n].pos.x, gp[n].pos.y, gp[n].pos.z]) for n in GRAFT_ATOMS)
        p = m["plan"]
        assert abs(dmin - p["min_dist_to_other_atoms"]) < 0.02, (c, dmin, p["min_dist_to_other_atoms"])
        chi1 = dihedral([res["N"][0].pos.x, res["N"][0].pos.y, res["N"][0].pos.z], [res["CA"][0].pos.x, res["CA"][0].pos.y, res["CA"][0].pos.z], cb, cg)
        mod_rows.append(dict(
            model=m["model"], chain=c, mature_position=GRAFT_RES, residue_old="LEU", residue_new="ASP", change="L143D (restores official/UniProt residue)",
            atoms_removed="CG,CD1,CD2 (Leu)", atoms_added="CG,OD1,OD2 (Asp, grafted)", donor_structure=p["donor_pdb"], donor_chain=p["donor_chain"],
            donor_auth_seq_id=m["donor_auth"], donor_resolution_A=p["donor_resolution"], donor_file=p["donor_file"], donor_file_sha256=p["donor_file_sha256"],
            rmsd_local_alignment_N_CA_C_CB=m["local_rmsd4"], rmsd_N_CA_C_after_CB_anchoring=m["anchored"],
            min_dist_after_graft_to_other_atoms=dmin, closest_partner_after_graft=partner, n_other_atoms_lt_3p2_after_graft=sum(d < 3.2 for d in near),
            clash_threshold_A=CLASH_MIN, clash_free=(dmin >= CLASH_MIN), selection_tier=p["selection_tier"],
            n_donor_candidates=p["n_candidates"], n_gate_and_clash_free_candidates=p["n_gate_and_clash_free"],
            chi1_graft=chi1, chi2_graft=p["chi2_graft"], chi1_leu_observed=p["chi1_leu_observed"],
            rmsd_graft_vs_observed_leu_CG_CD1_CD2=m["rms_leu"], CB_CG_bond=float(np.linalg.norm(cb - cg)), CG_OD1_bond=float(np.linalg.norm(cg - od1)),
            CG_OD2_bond=float(np.linalg.norm(cg - od2)), bfactor_rule="B of CG/OD1/OD2 = B of the replaced Leu CG/CD1/CD2 (position-matched)",
            note="carboxylate orientation (chi2) is borrowed from a wild-type structure, not observed in 1TNF; treat as uncertain"))
        all_diffs.append(dict(model="human_trimer", species="human", chain=c, mature_position=GRAFT_RES, official_residue="D", prepared_residue="D",
                              difference="grafted_side_chain_atoms", detail=f"CG,OD1,OD2 grafted from {p['donor_pdb']}:{p['donor_chain']} (1TNF has Leu here)"))
    mcols = ["model", "chain", "mature_position", "residue_old", "residue_new", "change", "atoms_removed", "atoms_added", "donor_structure", "donor_chain",
             "donor_auth_seq_id", "donor_resolution_A", "rmsd_local_alignment_N_CA_C_CB", "rmsd_N_CA_C_after_CB_anchoring", "min_dist_after_graft_to_other_atoms",
             "closest_partner_after_graft", "n_other_atoms_lt_3p2_after_graft", "clash_threshold_A", "clash_free", "selection_tier", "n_donor_candidates",
             "n_gate_and_clash_free_candidates", "chi1_graft", "chi2_graft", "chi1_leu_observed", "rmsd_graft_vs_observed_leu_CG_CD1_CD2", "CB_CG_bond",
             "CG_OD1_bond", "CG_OD2_bond", "bfactor_rule", "donor_file", "donor_file_sha256", "note"]
    write_tsv(PREP / "modifications.tsv", mod_rows, mcols)
    write_tsv(PREP / "removed_components.tsv", all_removed, ["model", "chain", "component", "n_residues", "n_atoms", "auth_seq_ids", "action"])
    # human as-deposited differs from official at 143 (identity) -> already in diffs via differences_table
    write_tsv(PREP / "prepared_vs_official_differences.tsv", all_diffs, ["model", "species", "chain", "mature_position", "official_residue", "prepared_residue", "difference", "detail"])

    # ---- SASA tables for the two design targets
    sasa_cols = ["species", "chain", "mature_position", "residue_official", "resname_prepared", "n_atoms", "sidechain_complete", "bfactor_mean", "sasa_monomer",
                 "sasa_trimer", "dsasa_total", "rsasa_monomer", "rsasa_trimer", "dsasa_by_A", "dsasa_by_B", "dsasa_by_C", "interface_any", "interface_strong"]
    for name, sp in (("human_trimer", "human"), ("mouse_trimer", "mouse")):
        rows, tot = sasa_tables(states[name][0], sp, name, maxasa)
        write_tsv(PREP / f"per_residue_sasa_{sp}.tsv", rows, sasa_cols)
        manifest["models"][name]["sasa_totals_A2"] = tot
        ifc = {c: sorted(r["mature_position"] for r in rows if r["chain"] == c and r["interface_any"]) for c in CHAINS}
        manifest["models"][name]["interface_residues_any_per_chain"] = ifc
        manifest["models"][name]["interface_residues_strong_per_chain"] = {c: sorted(r["mature_position"] for r in rows if r["chain"] == c and r["interface_strong"]) for c in CHAINS}
        print(f"{name}: SASA trimer {tot['trimer']:.0f}  sum(monomers) {sum(tot['solo'].values()):.0f}  buried {tot['total_buried']:.0f} A^2; "
              f"interface residues (dSASA>=1): " + ", ".join(f"{c}:{len(v)}" for c, v in ifc.items()))
    for fn in ("modifications.tsv", "removed_components.tsv", "prepared_vs_official_differences.tsv", "per_residue_sasa_human.tsv", "per_residue_sasa_mouse.tsv"):
        manifest["files"][fn] = dict(sha256=sha256_file(PREP / fn), bytes=(PREP / fn).stat().st_size)
    json.dump(manifest, open(PREP / "prepared_manifest.json", "w"), indent=2, default=str)
    print("graft rows:")
    for r in mod_rows:
        print(f"  chain {r['chain']}: donor {r['donor_structure']}:{r['donor_chain']} local rmsd {r['rmsd_local_alignment_N_CA_C_CB']:.3f} min_dist {r['min_dist_after_graft_to_other_atoms']:.2f} "
              f"({r['closest_partner_after_graft']}) clash_free={r['clash_free']}")


if __name__ == "__main__":
    main()
