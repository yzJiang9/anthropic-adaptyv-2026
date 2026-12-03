#!/usr/bin/env python
"""Step 6: targets/residue_mapping.tsv  (one row per residue of each of the 3 chains of each species, 939 rows).

Sources (nothing is assumed, every column is derived):
  official sequence + UniProt offset  : common.OFFICIAL / uniprot_offset() (string search in the UniProt sequence)
  original PDB numbering              : targets/raw/<1TNF|2TNF>.cif  (auth_seq_id, insertion code, label_seq_id, residue names, altlocs)
  unmodelled residues                 : residues of the construct with no coordinates in the original entry (= none in the prepared files)
  sequence alignment / conservation   : targets/human_mouse_alignment_table.tsv (BLOSUM62 global alignment, s02)
  structure-based partner             : targets/structure_alignment/structure_based_alignment.tsv (s05)
  SASA / burial / B-factor            : targets/prepared/per_residue_sasa_<species>.tsv (s04; computed on the prepared design targets)

Column definitions are listed in targets/prepared/README.md ("residue_mapping.tsv columns").
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import gemmi

sys.path.insert(0, str(Path(__file__).parent))
from common import (OFFICIAL, ONE2THREE, PREP, SA, SPECIES, T, THREE2ONE, load_asu, polymer_entity, read_tsv, uniprot_offset, write_tsv)  # noqa: E402

CHAINS = ("A", "B", "C")

COLUMNS = [
    # required
    "species", "chain_id", "uniprot_position", "mature_position", "pdb_residue_id", "residue", "aligned_partner_position", "conserved", "modeled_missing_residue",
    # numbering extras
    "auth_asym_id", "label_asym_id", "label_seq_id", "auth_seq_id", "ins_code", "unobserved_auth_seq_id", "model_input_index", "complex_index_ABC",
    # alignment extras
    "partner_residue", "conserved_class", "blosum62", "struct_partner_position", "struct_partner_agrees_with_sequence",
    # residue-level structure extras
    "pdb_resname", "resname_matches_official", "prepared_resname", "grafted_sidechain", "altloc_flag", "sidechain_complete", "bfactor_mean",
    "rsasa_trimer", "rsasa_monomer", "sasa_trimer", "sasa_monomer", "dsasa_total", "dsasa_by_A", "dsasa_by_B", "dsasa_by_C", "interface_any", "interface_strong",
]


def main():
    aln = read_tsv(T / "human_mouse_alignment_table.tsv")
    h2m, m2h, cls_h, cls_m, b62_h, b62_m = {}, {}, {}, {}, {}, {}
    for r in aln:
        h = int(r["human_mature"]) if r["human_mature"] else None
        m = int(r["mouse_mature"]) if r["mouse_mature"] else None
        if h:
            h2m[h] = m
            cls_h[h] = r["conserved_class"]
            b62_h[h] = r["blosum62"]
        if m:
            m2h[m] = h
            cls_m[m] = r["conserved_class"]
            b62_m[m] = r["blosum62"]
    sb = {int(r["human_mature"]): r for r in read_tsv(SA / "structure_based_alignment.tsv")}
    struct_h2m = {h: int(r["struct_partner_mouse_mature"]) for h, r in sb.items() if r["struct_partner_mouse_mature"]}
    struct_m2h = {m: h for h, m in struct_h2m.items()}
    rows = []
    for sp in ("human", "mouse"):
        info = SPECIES[sp]
        off = uniprot_offset(sp)
        official = OFFICIAL[sp]
        other = OFFICIAL["mouse" if sp == "human" else "human"]
        st = load_asu(sp)
        cif = gemmi.cif.read(str(Path(T / "raw" / f"{info['pdb']}.cif"))).sole_block()
        unobs = cif.get_mmcif_category("_pdbx_unobs_or_zero_occ_residues", raw=False) or {}
        unobs_auth = {(c, int(ls)): int(a) for c, ls, a in zip(unobs.get("auth_asym_id", []), unobs.get("label_seq_id", []), unobs.get("auth_seq_id", []))}
        sasa = {(r["chain"], int(r["mature_position"])): r for r in read_tsv(PREP / f"per_residue_sasa_{sp}.tsv")}
        full = list(polymer_entity(st).full_sequence)
        n = len(official)
        for ci, c in enumerate(CHAINS):
            res = {int(r.label_seq): r for r in st[0][c].get_polymer()}
            for k in range(1, n + 1):
                partner = h2m.get(k) if sp == "human" else m2h.get(k)
                pres = other[partner - 1] if partner else ""
                cls = (cls_h if sp == "human" else cls_m)[k]
                b62 = (b62_h if sp == "human" else b62_m)[k]
                spart = (struct_h2m.get(k) if sp == "human" else struct_m2h.get(k))
                agrees = "" if (spart is None or not partner) else ("true" if spart == partner else "false")
                row = dict(species=sp, chain_id=c, uniprot_position=k + off, mature_position=k, residue=official[k - 1],
                           aligned_partner_position=partner, conserved=bool(partner and pres == official[k - 1]),
                           auth_asym_id=c, label_asym_id=c, label_seq_id=k, model_input_index=k, complex_index_ABC=ci * n + k,
                           partner_residue=pres, conserved_class=cls, blosum62=b62, struct_partner_position=spart,
                           struct_partner_agrees_with_sequence=(None if agrees == "" else agrees == "true"))
                if k in res:
                    r = res[k]
                    sr = sasa[(c, k)]
                    one = THREE2ONE.get(r.name, "X")
                    row.update(modeled_missing_residue=False, pdb_residue_id=f"{r.seqid.num}{r.seqid.icode.strip()}", auth_seq_id=r.seqid.num,
                               ins_code=r.seqid.icode.strip(), pdb_resname=r.name, resname_matches_official=(one == official[k - 1]),
                               prepared_resname=sr["resname_prepared"], grafted_sidechain=(sp == "human" and k == 143),
                               altloc_flag=any(a.altloc != "\0" for a in r), sidechain_complete=sr["sidechain_complete"] == "true",
                               bfactor_mean=float(sr["bfactor_mean"]), rsasa_trimer=float(sr["rsasa_trimer"]), rsasa_monomer=float(sr["rsasa_monomer"]),
                               sasa_trimer=float(sr["sasa_trimer"]), sasa_monomer=float(sr["sasa_monomer"]), dsasa_total=float(sr["dsasa_total"]),
                               dsasa_by_A=float(sr["dsasa_by_A"]), dsasa_by_B=float(sr["dsasa_by_B"]), dsasa_by_C=float(sr["dsasa_by_C"]),
                               interface_any=sr["interface_any"] == "true", interface_strong=sr["interface_strong"] == "true")
                else:
                    row.update(modeled_missing_residue=True, pdb_residue_id="", auth_seq_id=None, ins_code="", unobserved_auth_seq_id=unobs_auth.get((c, k)),
                               pdb_resname="", resname_matches_official=None, prepared_resname="", grafted_sidechain=False, altloc_flag=None,
                               sidechain_complete=None)
                # sanity: the entity sequence of the ORIGINAL entry at this position
                assert THREE2ONE[full[k - 1]] == (THREE2ONE.get(res[k].name) if k in res else THREE2ONE[full[k - 1]]), (sp, c, k)
                rows.append(row)
    write_tsv(T / "residue_mapping.tsv", rows, COLUMNS)
    nm = sum(1 for r in rows if r["modeled_missing_residue"])
    print(f"wrote {len(rows)} rows ({sum(r['species']=='human' for r in rows)} human + {sum(r['species']=='mouse' for r in rows)} mouse); modeled_missing_residue=true: {nm}")

    # ---- interface residues: residue of chain X buried by neighbour chain Y (delta-SASA of X in the X+Y dimer vs X alone >= 1 A^2)
    irows = []
    summ = {}
    for sp in ("human", "mouse"):
        per_pair = defaultdict(list)
        union = defaultdict(set)
        for r in rows:
            if r["species"] != sp or r["modeled_missing_residue"]:
                continue
            for y in CHAINS:
                if y == r["chain_id"]:
                    continue
                d = r[f"dsasa_by_{y}"]
                if d is not None and d >= 1.0:
                    irows.append(dict(species=sp, chain=r["chain_id"], mature_position=r["mature_position"], residue=r["residue"], prepared_resname=r["prepared_resname"],
                                      partner_chain=y, dsasa_by_partner=d, dsasa_total=r["dsasa_total"], rsasa_monomer=r["rsasa_monomer"], rsasa_trimer=r["rsasa_trimer"],
                                      interface_strong_total=r["interface_strong"], conserved=r["conserved"], conserved_class=r["conserved_class"],
                                      aligned_partner_position=r["aligned_partner_position"], partner_residue=r["partner_residue"]))
                    per_pair[f"{r['chain_id']}<-{y}"].append(r["mature_position"])
                    union[r["chain_id"]].add(r["mature_position"])
        cons = {c: sum(1 for r in rows if r["species"] == sp and r["chain_id"] == c and r["mature_position"] in union[c] and r["conserved"]) for c in CHAINS}
        summ[sp] = dict(per_ordered_pair={k: sorted(v) for k, v in sorted(per_pair.items())},
                        n_interface_residues_per_chain={c: len(union[c]) for c in CHAINS},
                        n_identical_human_mouse_among_them={c: cons[c] for c in CHAINS},
                        union_over_chains_mature_positions=sorted(set().union(*union.values())))
    write_tsv(PREP / "interface_residues.tsv", irows, ["species", "chain", "mature_position", "residue", "prepared_resname", "partner_chain", "dsasa_by_partner", "dsasa_total",
                                                       "rsasa_monomer", "rsasa_trimer", "interface_strong_total", "conserved", "conserved_class", "aligned_partner_position", "partner_residue"])
    summ["definition"] = "residue of chain X buried by neighbour chain Y: SASA(X alone) - SASA(X in the X+Y dimer) >= 1 A^2 (ProtOr radii, probe 1.4 A, 1000 points); mature numbering"
    json.dump(summ, open(PREP / "interface_summary.json", "w"), indent=1)
    print("interface residues (any partner, delta-SASA>=1):", {sp: summ[sp]["n_interface_residues_per_chain"] for sp in ("human", "mouse")})


if __name__ == "__main__":
    main()
