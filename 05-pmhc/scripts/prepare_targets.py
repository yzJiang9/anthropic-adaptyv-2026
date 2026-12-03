#!/usr/bin/env python3
"""P0 target preparation for the KRAS G12D / HLA-A*11:01 pMHC campaign.

Reads ONLY: the saved challenge-page snapshot (assay construct sequences), the saved UniProt FASTA files and the four
saved RCSB mmCIF files (7OW3, 7OW4, 7OW5, 7OW6).  Nothing is hard-coded about chain letters or residue offsets:
  * chain roles (HLA / B2M / PEPTIDE / TCR) come from sequence identity to the assay construct;
  * pMHC copies (7OW3 / 7OW4 have four per asymmetric unit) come from heavy-atom contacts;
  * auth <-> label <-> assay-construct numbering comes from _pdbx_poly_seq_scheme + an ungapped offset search that is then
    verified residue by residue.

Outputs (all under --out, never overwriting raw data):
  target_manifest.json      construct sequences + hashes + provenance + per-structure copy/role table + state table
  residue_map.tsv           one row per SEQRES residue of every pMHC copy (observed or not) with all three numberings
  missing_mask.tsv          per state/chain/construct position: experimental | absent | construct_only  (never 'modeled' here)
  structures/<state>.cif    HLA(A) + B2M(B) [+ peptide(C)] with TCR/water/ligands/altlocs removed, label_seq_id == construct position
  state_chain_map.json      processed chain/label_seq_id -> source (pdb, auth chain, auth seq id, icode)
"""
from __future__ import annotations
import argparse, hashlib, json, re, sys, datetime
from pathlib import Path
import gemmi

ROLE_HLA, ROLE_B2M, ROLE_PEP, ROLE_TCR = "HLA", "B2M", "PEPTIDE", "TCR"
PROC_CHAIN = {ROLE_HLA: "A", ROLE_B2M: "B", ROLE_PEP: "C"}
STRUCTS = ["7OW3", "7OW4", "7OW5", "7OW6"]
CONTACT_CUTOFF = 4.5


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def seq_hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def read_fasta(p: Path) -> tuple[str, str]:
    lines = p.read_text().splitlines()
    return lines[0], "".join(lines[1:])


def construct_from_snapshot(txt: Path) -> dict[str, str]:
    """Parse the three copy-able sequences from the text rendering of the saved challenge page."""
    L = [l.strip() for l in txt.read_text().splitlines()]
    want = {"HLA": "HLA-A*11:01 heavy chain sequence", "B2M": "β2-microglobulin sequence",
            "PEPTIDE_G12D": "KRAS G12D peptide sequence"}
    out = {}
    for k, label in want.items():
        idx = [i for i, l in enumerate(L) if l.startswith(label)]
        if len(idx) != 1:
            sys.exit(f"cannot locate unique '{label}' in snapshot ({len(idx)} hits)")
        s = L[idx[0] + 1]
        if not re.fullmatch(r"[A-Z]+", s):
            sys.exit(f"sequence line after '{label}' is not a protein string: {s[:40]!r}")
        out[k] = s
    return out


def best_offset(crystal: str, construct: str, rng=range(-8, 9)) -> int:
    """offset o such that crystal[i] <-> construct[i + o] (0-based) maximises identical positions."""
    best = None
    for o in rng:
        m = sum(1 for i, a in enumerate(crystal) if 0 <= i + o < len(construct) and construct[i + o] == a)
        if best is None or m > best[0]:
            best = (m, o)
    return best[1]


def poly_seq_scheme(block: gemmi.cif.Block) -> dict[str, list[dict]]:
    """label_asym_id -> list of dicts (one per SEQRES residue, including unobserved) from _pdbx_poly_seq_scheme."""
    t = block.find("_pdbx_poly_seq_scheme.", ["asym_id", "entity_id", "seq_id", "mon_id", "pdb_seq_num", "auth_seq_num",
                                              "pdb_mon_id", "pdb_strand_id", "pdb_ins_code"])
    out: dict[str, list[dict]] = {}
    for r in t:
        ins = r[8]
        out.setdefault(r[0], []).append(dict(entity_id=r[1], label_seq_id=int(r[2]), mon_id=r[3], pdb_seq_num=int(r[4]),
                                             auth_seq_num=r[5], pdb_mon_id=r[6], auth_asym_id=r[7],
                                             ins_code="" if ins in (".", "?") else ins))
    return out


def classify_entities(st: gemmi.Structure, cons: dict[str, str]) -> dict[int, dict]:
    """entity name -> {role, state}; by sequence identity to the assay construct, never by chain letter."""
    res = {}
    pep_wt = cons["PEPTIDE_G12D"][:5] + "G" + cons["PEPTIDE_G12D"][6:]
    for e in st.entities:
        if e.entity_type != gemmi.EntityType.Polymer:
            continue
        s = gemmi.one_letter_code(e.full_sequence)
        if s in (cons["PEPTIDE_G12D"], pep_wt):
            res[e.name] = dict(role=ROLE_PEP, peptide_state="G12D" if s == cons["PEPTIDE_G12D"] else "WT", seq=s)
        elif len(s) > 200 and best_ident(s, cons["HLA"]) > 0.95:
            res[e.name] = dict(role=ROLE_HLA, seq=s)
        elif len(s) < 120 and best_ident(s, cons["B2M"]) > 0.95:
            res[e.name] = dict(role=ROLE_B2M, seq=s)
        else:
            res[e.name] = dict(role=ROLE_TCR, seq=s)
    return res


def best_ident(a: str, b: str) -> float:
    o = best_offset(a, b)
    m = sum(1 for i, x in enumerate(a) if 0 <= i + o < len(b) and b[i + o] == x)
    return m / max(1, min(len(a), len(b)))


def contacts(model: gemmi.Model, ns: gemmi.NeighborSearch, ch_a: gemmi.Chain, ch_b_name: str) -> int:
    n = 0
    for res in ch_a:
        for at in res:
            for m in ns.find_atoms(at.pos, "\0", radius=CONTACT_CUTOFF):
                cra = m.to_cra(model)
                if cra.chain.name == ch_b_name:
                    n += 1
    return n


def assign_copies(st: gemmi.Structure, roles: dict[str, str]) -> list[dict]:
    """Group HLA / B2M / PEPTIDE chains (by auth chain name) into pMHC copies using heavy-atom contacts."""
    model = st[0]
    ns = gemmi.NeighborSearch(model, st.cell, 5).populate()
    by_role: dict[str, list[str]] = {}
    for ch in model:
        ent = None
        for r in ch:
            if r.entity_type == gemmi.EntityType.Polymer:
                ent = r.entity_id
                break
        if ent is None:
            continue
        by_role.setdefault(roles[ent], []).append(ch.name)
    copies = []
    for pep in by_role.get(ROLE_PEP, []):
        pch = model[pep]
        scores = {h: contacts(model, ns, pch, h) for h in by_role[ROLE_HLA]}
        hla = max(scores, key=scores.get)
        hch = model[hla]
        b_scores = {b: contacts(model, ns, hch, b) for b in by_role[ROLE_B2M]}
        b2m = max(b_scores, key=b_scores.get)
        copies.append(dict(peptide_chain=pep, hla_chain=hla, b2m_chain=b2m,
                           contacts_pep_hla=scores[hla], contacts_hla_b2m=b_scores[b2m]))
    # one-to-one sanity
    for k in ("hla_chain", "b2m_chain"):
        vals = [c[k] for c in copies]
        if len(vals) != len(set(vals)):
            sys.exit(f"ambiguous copy assignment on {k}: {copies}")
    return sorted(copies, key=lambda c: c["hla_chain"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    a = ap.parse_args()
    root = Path(a.root)
    raw, out = root / "data/raw", root / "data/processed"
    (out / "structures").mkdir(parents=True, exist_ok=True)

    snap_txt = root / "rules/raw/challenge_pmhc.txt"
    snap_html = root / "rules/raw/challenge_pmhc.html"
    cons = construct_from_snapshot(snap_txt)
    pep_g = cons["PEPTIDE_G12D"]
    cons["PEPTIDE_WT"] = pep_g[:5] + "G" + pep_g[6:]

    # --- cross-check against UniProt (independent source) ---
    uni = {k: read_fasta(raw / f"uniprot/{k}.fasta")[1] for k in ("Q5S3G3", "P61769", "P01116")}
    xchk = dict(
        hla_equals_Q5S3G3_25_305=(uni["Q5S3G3"][24:305] == cons["HLA"]),
        b2m_equals_P61769_21_119=(uni["P61769"][20:119] == cons["B2M"]),
        wt_peptide_equals_P01116_7_16=(uni["P01116"][6:16] == cons["PEPTIDE_WT"]),
        g12d_is_single_substitution_at_peptide_pos6=(
            [i + 1 for i, (x, y) in enumerate(zip(cons["PEPTIDE_G12D"], cons["PEPTIDE_WT"])) if x != y] == [6]
            and cons["PEPTIDE_G12D"][5] == "D" and cons["PEPTIDE_WT"][5] == "G"),
    )
    if not all(xchk.values()):
        sys.exit(f"construct cross-check failed: {xchk}")

    manifest = dict(
        schema_version=1,
        created_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        provenance=dict(
            challenge_page_snapshot=str(snap_html.relative_to(root)), challenge_page_sha256=sha256(snap_html),
            challenge_page_url="https://proteinbase.com/competitions/anthropic-adaptyv-2026/challenges/pmhc",
            snapshot_utc=(root / "rules/raw_fetched_utc.txt").read_text().strip(),
            uniprot_files={k: dict(path=f"data/raw/uniprot/{k}.fasta", sha256=sha256(raw / f"uniprot/{k}.fasta")) for k in uni},
            note="Assay-construct sequences are parsed from the saved page text; tags (His, Avi) are not shown on the page and are not modelled."),
        assay_construct={
            "HLA": dict(uniprot="Q5S3G3", uniprot_range="25-305", length=len(cons["HLA"]), sequence=cons["HLA"], sha256=seq_hash(cons["HLA"])),
            "B2M": dict(uniprot="P61769", uniprot_range="21-119", length=len(cons["B2M"]), sequence=cons["B2M"], sha256=seq_hash(cons["B2M"])),
            "PEPTIDE_G12D": dict(uniprot="P01116", uniprot_range="7-16 (G12D)", length=10, sequence=cons["PEPTIDE_G12D"], sha256=seq_hash(cons["PEPTIDE_G12D"])),
            "PEPTIDE_WT": dict(uniprot="P01116", uniprot_range="7-16", length=10, sequence=cons["PEPTIDE_WT"], sha256=seq_hash(cons["PEPTIDE_WT"])),
            "mutation_peptide_position": 6, "mutation_kras_residue": 12, "mutation": "G12D"},
        uniprot_crosscheck=xchk, structures={}, states={})

    rows, mrows, chain_map = [], [], {}
    states = {}  # state_id -> dict

    for pid in STRUCTS:
        p = raw / f"structures/{pid}.cif"
        doc = gemmi.cif.read_file(str(p))
        block = doc.sole_block()
        st = gemmi.make_structure_from_block(block)
        st.setup_entities()
        scheme = poly_seq_scheme(block)
        ent_info = classify_entities(st, cons)
        roles = {k: v["role"] for k, v in ent_info.items()}
        copies = assign_copies(st, roles)
        pep_state = {v["peptide_state"] for v in ent_info.values() if v["role"] == ROLE_PEP}
        assert len(pep_state) == 1, (pid, pep_state)
        pep_state = pep_state.pop()
        has_tcr = any(v["role"] == ROLE_TCR for v in ent_info.values())
        sinfo = dict(path=f"data/raw/structures/{pid}.cif", sha256=sha256(p), url=f"https://files.rcsb.org/download/{pid}.cif",
                     resolution=st.resolution, peptide_state=pep_state, has_tcr=has_tcr, n_copies=len(copies),
                     entity_roles={k: v["role"] for k, v in ent_info.items()}, copies=[])
        # label_asym_id of each auth chain's polymer
        label_of_auth = {}
        for ch in st[0]:
            for r in ch:
                if r.entity_type == gemmi.EntityType.Polymer:
                    label_of_auth[ch.name] = r.subchain
                    break
        for ci, cp in enumerate(copies, start=1):
            copy_id = f"{pid}_c{ci}"
            sinfo["copies"].append(dict(copy_id=copy_id, **cp, label_asym=dict(
                HLA=label_of_auth[cp["hla_chain"]], B2M=label_of_auth[cp["b2m_chain"]], PEPTIDE=label_of_auth[cp["peptide_chain"]])))
            role_chain = {ROLE_HLA: cp["hla_chain"], ROLE_B2M: cp["b2m_chain"], ROLE_PEP: cp["peptide_chain"]}
            for role, auth in role_chain.items():
                lab = label_of_auth[auth]
                chain = st[0][auth]
                polymer = {(r.seqid.num, r.seqid.icode.strip()): r for r in chain if r.entity_type == gemmi.EntityType.Polymer}
                cons_seq = {ROLE_HLA: cons["HLA"], ROLE_B2M: cons["B2M"], ROLE_PEP: cons["PEPTIDE_G12D" if pep_state == "G12D" else "PEPTIDE_WT"]}[role]
                recs = scheme[lab]
                cryst_seq = "".join(gemmi.find_tabulated_residue(r["mon_id"]).one_letter_code.upper() if gemmi.find_tabulated_residue(r["mon_id"]) else "X" for r in recs)
                off = best_offset(cryst_seq, cons_seq)
                for r in recs:
                    i0 = r["label_seq_id"] - 1
                    cpos = i0 + off + 1  # 1-based assay-construct position (may be <1 or >len)
                    in_cons = 1 <= cpos <= len(cons_seq)
                    aa = gemmi.find_tabulated_residue(r["mon_id"]).one_letter_code.upper()
                    cons_aa = cons_seq[cpos - 1] if in_cons else ""
                    key = (r["pdb_seq_num"], r["ins_code"])
                    res = polymer.get(key)
                    observed = res is not None and len(res) > 0
                    if observed and res.name != r["mon_id"]:
                        sys.exit(f"{pid} {auth} {key}: SEQRES {r['mon_id']} vs coordinates {res.name}")
                    natoms = len(res) if observed else 0
                    has_bb = bool(observed and all(res.find_atom(n, "*") for n in ("N", "CA", "C", "O")))
                    flag = []
                    if not in_cons:
                        flag.append("crystal_only")
                    elif aa != cons_aa:
                        flag.append(f"mismatch_vs_construct({aa}!={cons_aa})")
                    if not observed:
                        flag.append("no_coordinates")
                    rows.append(dict(copy_id=copy_id, pdb_id=pid, role=role, peptide_state=pep_state, auth_asym_id=auth, label_asym_id=lab,
                                     label_seq_id=r["label_seq_id"], auth_seq_id=r["pdb_seq_num"], ins_code=r["ins_code"], resname=r["mon_id"], aa1=aa,
                                     construct_pos=cpos if in_cons else "", construct_aa=cons_aa, observed=int(observed), n_atoms=natoms,
                                     backbone_complete=int(has_bb), flags=";".join(flag)))
                # construct positions with no crystal counterpart at all
                covered = {r["label_seq_id"] - 1 + off + 1 for r in recs}
                for cpos in range(1, len(cons_seq) + 1):
                    if cpos not in covered:
                        rows.append(dict(copy_id=copy_id, pdb_id=pid, role=role, peptide_state=pep_state, auth_asym_id=auth, label_asym_id=lab,
                                         label_seq_id="", auth_seq_id="", ins_code="", resname="", aa1="", construct_pos=cpos, construct_aa=cons_seq[cpos - 1],
                                         observed=0, n_atoms=0, backbone_complete=0, flags="construct_only;no_coordinates"))
        manifest["structures"][pid] = sinfo
        # ---- processed states from this structure ----
        for cp, cinfo in zip(copies, sinfo["copies"]):
            sid_base = f"{'G12D' if pep_state == 'G12D' else 'WT'}_{cinfo['copy_id']}"
            for variant in ("pmhc", "nopep") if pid == "7OW6" else ("pmhc",):
                if variant == "nopep" and not has_tcr:
                    continue
                state_id = sid_base if variant == "pmhc" else f"NOPEP_{cinfo['copy_id']}"
                states[state_id] = dict(source_pdb=pid, copy_id=cinfo["copy_id"], variant=variant, peptide_state=pep_state if variant == "pmhc" else "none",
                                        auth=dict(HLA=cp["hla_chain"], B2M=cp["b2m_chain"], PEPTIDE=cp["peptide_chain"]), tcr_in_source=has_tcr)
    # ---- write structures for each state ----
    import csv
    rowd = {}
    for r in rows:
        rowd.setdefault(r["copy_id"], {}).setdefault(r["role"], []).append(r)
    for state_id, s in states.items():
        pid = s["source_pdb"]
        st = gemmi.read_structure(str(raw / f"structures/{pid}.cif"))
        st.setup_entities()
        st.remove_alternative_conformations()
        new = gemmi.Structure()
        new.spacegroup_hm = ""
        new.name = state_id
        model = gemmi.Model("1")
        roles_used = [ROLE_HLA, ROLE_B2M] + ([ROLE_PEP] if s["variant"] == "pmhc" else [])
        cmap = {}
        for role in roles_used:
            pc = PROC_CHAIN[role]
            ch = gemmi.Chain(pc)
            src_chain = st[0][s["auth"][role]]
            seqkey = {(r.seqid.num, r.seqid.icode.strip()): r for r in src_chain if r.entity_type == gemmi.EntityType.Polymer}
            cons_seq = {ROLE_HLA: cons["HLA"], ROLE_B2M: cons["B2M"], ROLE_PEP: cons["PEPTIDE_G12D" if s["peptide_state"] == "G12D" else "PEPTIDE_WT"]}[role]
            for r in rowd[s["copy_id"]][role]:
                if r["construct_pos"] == "" or not r["observed"] or "crystal_only" in r["flags"]:
                    continue
                if "mismatch" in r["flags"]:
                    continue
                res = seqkey[(r["auth_seq_id"], r["ins_code"])]
                nr = gemmi.Residue()
                nr.name = res.name
                nr.seqid = gemmi.SeqId(int(r["construct_pos"]), " ")
                nr.entity_type = gemmi.EntityType.Polymer
                nr.het_flag = "A"
                for at in res:
                    nr.add_atom(at)
                ch.add_residue(nr)
                cmap[f"{pc}:{int(r['construct_pos'])}"] = dict(source_pdb=pid, auth_asym_id=s["auth"][role], auth_seq_id=r["auth_seq_id"], ins_code=r["ins_code"],
                                                            label_asym_id=r["label_asym_id"], label_seq_id=r["label_seq_id"], resname=res.name)
            model.add_chain(ch)
            ent = gemmi.Entity(f"{role}")
            ent.entity_type = gemmi.EntityType.Polymer
            ent.polymer_type = gemmi.PolymerType.PeptideL
            ent.full_sequence = list(gemmi.expand_one_letter_sequence(cons_seq, gemmi.ResidueKind.AA))
            ent.subchains = [pc]
            new.entities.append(ent)
        new.add_model(model)
        for ch in new[0]:
            for res in ch:
                res.subchain = ch.name
                res.label_seq = res.seqid.num
        new.setup_entities()
        new.assign_label_seq_id(force=True)
        doc = new.make_mmcif_document()
        fp = out / "structures" / f"{state_id}.cif"
        tmp = fp.with_suffix(".cif.tmp")
        doc.write_file(str(tmp))
        tmp.replace(fp)
        s["processed_path"] = f"data/processed/structures/{state_id}.cif"
        s["processed_sha256"] = sha256(fp)
        s["n_residues_written"] = {PROC_CHAIN[r]: sum(1 for k in cmap if k.startswith(PROC_CHAIN[r] + ":")) for r in roles_used}
        chain_map[state_id] = cmap
    manifest["states"] = states
    # ---- tables ----
    cols = ["copy_id", "pdb_id", "role", "peptide_state", "auth_asym_id", "label_asym_id", "label_seq_id", "auth_seq_id", "ins_code", "resname", "aa1",
            "construct_pos", "construct_aa", "observed", "n_atoms", "backbone_complete", "flags"]
    with open(out / "residue_map.tsv.tmp", "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    (out / "residue_map.tsv.tmp").replace(out / "residue_map.tsv")
    with open(out / "missing_mask.tsv.tmp", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["state_id", "chain", "construct_pos", "aa", "status", "source"])
        for state_id, s in states.items():
            for role in ([ROLE_HLA, ROLE_B2M] + ([ROLE_PEP] if s["variant"] == "pmhc" else [])):
                for r in rowd[s["copy_id"]][role]:
                    if r["construct_pos"] == "":
                        continue
                    ok = r["observed"] and "mismatch" not in r["flags"]
                    status = "experimental" if ok else ("construct_only" if "construct_only" in r["flags"] else "absent")
                    w.writerow([state_id, PROC_CHAIN[role], r["construct_pos"], r["construct_aa"], status, f"{s['source_pdb']}:{r['auth_asym_id']}:{r['auth_seq_id']}{r['ins_code']}" if r["auth_seq_id"] != "" else ""])
    (out / "missing_mask.tsv.tmp").replace(out / "missing_mask.tsv")
    (out / "state_chain_map.json").write_text(json.dumps(chain_map, indent=1, sort_keys=True))
    (out / "target_manifest.json.tmp").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    (out / "target_manifest.json.tmp").replace(out / "target_manifest.json")
    print(f"states={len(states)} residue_map_rows={len(rows)}")
    for k, v in states.items():
        print(f"  {k:18s} src={v['source_pdb']} auth={v['auth']} written={v['n_residues_written']}")


if __name__ == "__main__":
    main()
