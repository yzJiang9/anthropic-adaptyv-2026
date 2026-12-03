#!/usr/bin/env python
"""Track 'mouse': build ALTERNATIVE TNF trimer templates (new files; the campaign templates targets/prepared/*.cif|pdb are never touched).

  mouse_7KP7_trimer   mouse TNF-alpha (P06804) chains A,B,C of PDB 7KP7 (mTNF - hTNFR1 complex, 2.65 A; receptor chains D,E,F removed) = receptor-bound conformation
  human_9BN7_trimer   human TNF-alpha (P01375) chains A,B,C of PDB 9BN7 (TNF - VNAR C4 complex, 1.92 A; VNAR chains D,E,F removed) = control for the template factor
  human_5M2I_trimer   human TNF-alpha chains A,B,C of PDB 5M2I (TNF - VHH1 complex, 2.15 A; the second trimer D,E,F and the VHH chains removed) = second control template (complete, no gaps)

Preparation rules = those of scripts/targets/s04_prepare_trimers.py (protein only, waters/ligands/hydrogens removed, altloc rule 'highest mean occupancy,
ties alphabetical', auth_seq_id == label_seq_id == mature position, entity sequence = official sequence, no coordinates invented, crystal metadata dropped).
The binder never receives a template. Outputs (work/mouse_diag/templates/): <name>.cif (Boltz-2) and <name>.pdb (AF2 checker), provenance.tsv (sha256 of
inputs and outputs), compare.tsv (CA RMSD of every protomer / trimer against the campaign template of the same species).
"""
import hashlib
import os
import sys

import gemmi
import numpy as np

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/targets")
from common import resolve_altlocs  # noqa: E402  (read-only helper of the structures track)

OFFICIAL = {
    "human": open(f"{PROJ}/targets/human.fasta").read().split("\n", 1)[1].replace("\n", ""),
    "mouse": open(f"{PROJ}/targets/mouse.fasta").read().split("\n", 1)[1].replace("\n", ""),
}
ONE2THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR", W="TRP", Y="TYR", V="VAL")
THREE2ONE = {v: k for k, v in ONE2THREE.items()}
OUT = f"{PROJ}/work/mouse_diag/templates"
JOBS = {
    "mouse_7KP7_trimer": dict(species="mouse", pdb="7KP7", ref=f"{PROJ}/targets/prepared/mouse_trimer.cif",
                              title="Mouse TNF-alpha soluble trimer prepared from PDB 7KP7 chains A-C (mTNF-hTNFR1 complex; receptor removed; protein only, mature numbering) - ALTERNATIVE TEMPLATE for the mouse-protocol diagnosis"),
    "human_5M2I_trimer": dict(species="human", pdb="5M2I", ref=f"{PROJ}/targets/prepared/human_trimer.cif",
                              title="Human TNF-alpha soluble trimer prepared from PDB 5M2I chains A-C (TNF-VHH1 complex; VHH removed; protein only, mature numbering) - SECOND CONTROL TEMPLATE (no gaps in residues 10-157) for the mouse-protocol diagnosis"),
    "human_9BN7_trimer": dict(species="human", pdb="9BN7", ref=f"{PROJ}/targets/prepared/human_trimer.cif",
                              title="Human TNF-alpha soluble trimer prepared from PDB 9BN7 chains A-C (TNF-VNAR C4 complex; VNAR removed; protein only, mature numbering) - CONTROL TEMPLATE for the mouse-protocol diagnosis"),
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def prepare(name, cfg):
    sp, pid = cfg["species"], cfg["pdb"]
    off_ = OFFICIAL[sp]
    src = f"{PROJ}/references/complexes/raw/{pid}.cif"
    st = gemmi.read_structure(src)
    st.setup_entities()
    # keep only chains A,B,C (TNF protomers); the receptor / VNAR chains are D,E,F in both entries
    while True:                          # a chain id can occur as several Chain objects (polymer + hetero blocks): remove by name until none is left
        bad = [c.name for c in st[0] if c.name not in ("A", "B", "C")]
        if not bad:
            break
        st[0].remove_chain(bad[0])
    st.remove_ligands_and_waters()
    st.remove_hydrogens()
    st.remove_empty_chains()
    present = {r.subchain for ch in st[0] for r in ch}                         # label_asym ids that still carry residues (A,B,C)
    for i in reversed(range(len(st.entities))):                                # drop non-polymer entities and the polymer entities of the removed chains (receptor / VNAR)
        e = st.entities[i]
        if e.entity_type.name != "Polymer" or not (set(e.subchains) & present):
            st.entities.pop(i)
    n_alt = 0
    for ch in st[0]:
        for res in ch:
            kept, best, alts = resolve_altlocs(res)       # the documented rule: highest mean occupancy, ties -> alphabetically first id
            if not alts:
                continue
            # NB: pybind11 returns NEW wrapper objects on every iteration, so atoms must be matched by (name, altloc), not by id()
            drop = [(a.name, a.altloc) for a in res if a.altloc not in ("\0", best)]
            for nm, al in drop:
                res.remove_atom(nm, al)
                n_alt += 1
            for a in res:
                a.altloc = "\0"
    assert [c.name for c in st[0]] == ["A", "B", "C"] or sorted(c.name for c in st[0]) == ["A", "B", "C"], [c.name for c in st[0]]
    ent = [e for e in st.entities if e.entity_type.name == "Polymer"]
    assert len(ent) == 1, "expected ONE polymer entity for chains A,B,C"
    ent = ent[0]
    ent_seq = "".join(THREE2ONE.get(r, "X") for r in ent.full_sequence)
    k = off_.find(ent_seq)
    # offset of the entity sequence inside the official sequence (entity may be shorter than the official construct, e.g. 7KP7 starts at mature 9)
    if k < 0:
        raise SystemExit(f"{pid}: entity sequence is not a contiguous part of the official {sp} sequence")
    rows = []
    for ch in st[0]:
        for r in ch.get_polymer():
            mature = int(r.label_seq) + k
            assert THREE2ONE[r.name] == off_[mature - 1], (pid, ch.name, r.name, mature, off_[mature - 1])
            r.seqid = gemmi.SeqId(mature, " ")
            r.label_seq = mature
            r.subchain = ch.name
    ent.full_sequence = [ONE2THREE[a] for a in off_]
    st.cell = gemmi.UnitCell()
    st.spacegroup_hm = ""
    st.assemblies.clear()
    st.ncs.clear()
    for lst in (st.meta.refinement, st.meta.crystals, st.meta.experiments, st.meta.software, st.meta.authors):
        lst.clear()
    st.meta.solved_by = ""
    st.meta.starting_model = ""
    st.connections.clear() if hasattr(st.connections, "clear") else None
    st.name = name
    st.info["_entry.id"] = name.upper()[:8]
    st.info["_struct.title"] = cfg["title"]
    st.info["_struct_keywords.pdbx_keywords"] = "CYTOKINE"
    st.info["_struct_keywords.text"] = "TNF-alpha, soluble trimer, alternative template, mature numbering"
    st.assign_serial_numbers()
    g = gemmi.MmcifOutputGroups(False)
    for key in ("entry", "entity", "entity_poly", "entity_poly_seq", "struct_asym", "chem_comp", "atoms", "auth_all", "group_pdb", "atom_type", "title_keywords", "block_name"):
        setattr(g, key, True)
    doc = st.make_mmcif_document(g)
    block = doc.sole_block()
    q = gemmi.cif.quote
    for key, v in (("source_entry", pid), ("source_file", f"references/complexes/raw/{pid}.cif"), ("source_file_sha256", sha256(src)), ("model_name", name),
                   ("numbering", "auth_seq_id == label_seq_id == mature_position"), ("removed", "chains D,E,F (receptor / VNAR), waters, ligands, hydrogens, altloc atoms of lower occupancy"),
                   ("script", "scripts/mouse_diag/prep_templates.py")):
        block.set_pair(f"_tnf_prepared.{key}", q(v))
    os.makedirs(OUT, exist_ok=True)
    cif = f"{OUT}/{name}.cif"
    doc.write_file(cif)
    pdb = f"{OUT}/{name}.pdb"
    st2 = gemmi.read_structure(cif)
    st2.setup_entities()
    st2.write_pdb(pdb)
    n_res = {ch.name: len(ch.get_polymer()) for ch in st[0]}
    return dict(name=name, species=sp, source=pid, source_sha256=sha256(src), cif=cif, cif_sha256=sha256(cif), pdb=pdb, pdb_sha256=sha256(pdb),
                n_residues_per_chain=",".join(f"{c}:{n}" for c, n in n_res.items()), mature_range=f"{min(int(r.seqid.num) for r in st[0]['A'])}-{max(int(r.seqid.num) for r in st[0]['A'])}",
                n_lower_occupancy_atoms_removed=n_alt)


def ca_dict(ch):
    return {int(r.seqid.num): np.array(r.find_atom("CA", "*").pos.tolist()) for r in ch if r.find_atom("CA", "*") is not None}


def kabsch(P, Q):
    Pc, Qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return R, Qc - Pc @ R


def compare(new_cif, ref_cif):
    """CA RMSD of the new trimer against the campaign template of the same species: joint trimer fit under every chain pairing (3 cyclic + 3 reversed, all valid
    labelings because the chains are identical) and per-protomer fits."""
    import itertools
    a = gemmi.read_structure(new_cif)[0]
    b = gemmi.read_structure(ref_cif)[0]
    da, db = {c: ca_dict(a[c]) for c in "ABC"}, {c: ca_dict(b[c]) for c in "ABC"}
    res = {}
    best = None
    for perm in itertools.permutations("ABC"):
        P, Q = [], []
        for ca_, cb_ in zip("ABC", perm):
            common = sorted(set(da[ca_]) & set(db[cb_]))
            P += [da[ca_][i] for i in common]
            Q += [db[cb_][i] for i in common]
        R, t = kabsch(np.array(P), np.array(Q))
        rms = float(np.sqrt(np.mean(np.sum(((np.array(P) @ R + t) - np.array(Q)) ** 2, axis=1))))
        res[perm] = (rms, len(P))
        if best is None or rms < best[1]:
            best = (perm, rms, len(P))
    per = {}
    for ca_ in "ABC":
        row = []
        for cb_ in "ABC":
            common = sorted(set(da[ca_]) & set(db[cb_]))
            P = np.array([da[ca_][i] for i in common]); Q = np.array([db[cb_][i] for i in common])
            R, t = kabsch(P, Q)
            row.append(float(np.sqrt(np.mean(np.sum(((P @ R + t) - Q) ** 2, axis=1)))))
        per[ca_] = min(row)
    return best, per


def main():
    import csv
    prov, cmp_rows = [], []
    for name, cfg in JOBS.items():
        r = prepare(name, cfg)
        prov.append(r)
        best, per = compare(r["cif"], cfg["ref"])
        cmp_rows.append(dict(name=name, reference=os.path.relpath(cfg["ref"], PROJ), best_chain_pairing="".join(best[0]), trimer_ca_rmsd_A=round(best[1], 2), n_ca=best[2],
                             protomer_ca_rmsd_A="/".join(f"{per[c]:.2f}" for c in "ABC")))
        print(name, "->", r["cif"], "| trimer CA RMSD vs campaign template:", round(best[1], 2), "A (pairing", "".join(best[0]) + ")", "| per protomer", {c: round(v, 2) for c, v in per.items()})
    for fn, rows in (("provenance.tsv", prov), ("compare.tsv", cmp_rows)):
        with open(f"{OUT}/{fn}", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
            w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
