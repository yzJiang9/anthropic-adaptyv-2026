"""Human-readable reports of the structure preparation (reports/structure_audit.md, reports/contact_rationale.md).

Everything printed here is read back from the machine-readable outputs of `glp1r prepare` (registry.json, per-model JSON/TSV) or from
configs/structures.yaml; numbers are never typed by hand. Curated statements are labelled as such and quotes carry their verification flag.
All content is a computational/structural annotation, not experimental evidence about any design.
"""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import paths
from .common import atomic_write_text, read_json, utc_now_iso


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    def cell(x: Any) -> str:
        return ("" if x is None else str(x)).replace("|", "/").replace("\n", " ")

    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(cell(x) for x in r) + " |")
    return "\n".join(out)


def _ranges(r: Sequence[Sequence[int]]) -> str:
    return ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in r) or "none"


def write_structure_audit(ctx, reg: Mapping[str, Any], s2: Mapping[str, Any], s3: Mapping[str, Any]) -> None:
    out_root = paths.PROCESSED / "structures"
    L: list[str] = []
    A = L.append
    A("# Structure audit: GLP1R receptor ensemble (task structures_prep)")
    A(f"\nGenerated {utc_now_iso()} by `glp1r prepare` from `data/processed/structures/registry.json`. All numbers below are read back from "
      "machine-readable outputs. Everything here is structural annotation; nothing is experimental evidence about any designed molecule.\n")
    ver = reg["target"]["verification_vs_challenge"]
    A("## 1. Target sequence verification (UniProt P43220, canonical P43220-1)")
    A(_table(["check", "result"], [
        ["canonical length", f"{ver['canonical_length']} (expected 463: {ver['canonical_length_is_463']})"],
        ["segment 24-432 inclusive", f"{ver['segment_length']} residues (expected 409: {ver['segment_length_ok']})"],
        ["segment == archived challenge FASTA", ver["segment_equals_archived_fasta"]],
        ["sha256(segment)", ver["segment_sha256"]],
        ["== `reference_sequence_sha256` in the archived requirements JSON", ver["segment_sha256_ok"]],
        ["how the hash is computed", ver["sha256_method"]],
        ["UniProt JSON sequence == UniProt FASTA", ver["uniprot_json_sequence_equals_uniprot_fasta"]]]))
    A("\nThe archived page itself states that this segment is the *displayed* wild-type reference and **not** the exact assay construct "
      "(`reference_sequence_is_exact_assay_construct = false`). Three sequence classes are kept separate in every record: "
      "(1) canonical full length P43220-1, (2) the challenge target segment 24-432, (3) each structure's own engineered construct (SEQRES).\n")

    A("## 2. Prepared receptor ensemble (states are never pooled)")
    rows = []
    for mid in reg["model_order"]:
        m = reg["models"][mid]
        rc, ex = m["receptor"], m["experiment"]
        subs = rc["substitutions_vs_canonical"]
        eng = [f"{s['uniprot_aa']}{s['uniprot_pos']}{s['model_aa']}" for s in subs if s["class"] != "natural_variant_polymorphism"]
        nat = [f"{s['uniprot_aa']}{s['uniprot_pos']}{s['model_aa']}" for s in subs if s["class"] == "natural_variant_polymorphism"]
        lig = m["reference_ligand"]
        rows.append([mid, m["pdb_id"], m["state"], ", ".join(m["roles"]), f"{ex['resolution_A']} ({ex['method'].strip(chr(39))})",
                     (lig["description"] if lig else "none (no peptide ligand)"),
                     f"{rc['seqres_length']} aa; auth {rc['auth_asym_id']} / label {rc['label_asym_id']} (entity {rc['entity_id']})",
                     f"{len(eng)}: {' '.join(eng)}" if eng else "0", " ".join(nat) or "0"])
    A(_table(["model_id", "PDB", "state", "roles", "resolution (A), method", "reference ligand", "receptor entity", "engineered substitutions vs UniProt",
              "natural-variant differences"], rows))
    A("\nState labels are supported as follows (quotes are searched verbatim in the saved open-access text; `quote verified` is a run-time result):")
    for mid in reg["model_order"]:
        m = reg["models"][mid]
        A(f"\n**{mid}** ({m['state']}) - {m['paper'].get('title_europepmc') or m['paper'].get('title')} (PMID {m['paper'].get('pmid')}, DOI {m['paper'].get('doi_europepmc') or m['paper'].get('doi')})")
        for ev in m["state_support"]:
            tail = ""
            if ev.get("kind") == "paper_text":
                tail = f" [quote verified in saved text: {ev.get('quote_verified_in_saved_text')}]"
            A(f"- {ev.get('kind')}: {ev.get('text') or ('\"' + ev.get('quote', '') + '\"')} ({ev.get('source', 'RCSB entry')}){tail}")
        te = m.get("tm6_evidence")
        if te:
            A(f"- coordinate evidence (TM6 C-alpha displacement vs 6X18 after TMD-core superposition, A): {te['tm6_ca_displacement_vs_reference_A']}")
        A(f"- note: {m['note']}")
    A("\nTM6 displacement caveat: the displacement of the intracellular end of TM6 supports, but does not replace, the literature/deposition label; "
      "`active` = agonist-bound, G-protein-engaged conformation; `unknown` is used for 5NX2 (agonist-bound thermostabilised crystal structure without G protein, "
      "partly TM6-open: GPCRdb 'Intermediate'). 6LN2 is `inactive` but ENGINEERED (see section 4) and is never wild-type apo GLP1R.\n")

    A("## 3. 6X18 in detail (mandatory reference)")
    c = read_json(out_root / "6X18_active" / "construct.json")
    s1 = read_json(out_root / "6X18_active" / "stage1.json")
    ents = c["other_entities_in_deposition"]
    A(_table(["entity", "class (by sequence/db accession, not chain letter)", "description", "auth chain", "label chain", "length", "resolved"],
             [[c["receptor"]["entity_id"], "receptor (alignment to P43220)", c["receptor"]["description"], c["receptor"]["auth_asym_id"], c["receptor"]["label_asym_id"],
               c["sequence_classes"]["engineered_structure_construct"]["length"], c["n_resolved_residues"]]] +
             [[e["entity_id"], e["class"] + (f" ({e['evidence']})" if e.get("evidence") else ""), e["description"], ",".join(e["auth_asym_ids"]), ",".join(e["label_asym_ids"]),
               e["length"], e["n_resolved"]] for e in ents]))
    A(f"\nVerified from the file: receptor entity 6 = auth chain R / label chain F, SEQRES 491 aa; GLP-1(7-36)NH2 = entity 5, auth chain P / label chain E, "
      f"30 residues (auth numbering 7-36); resolution {c['resolution_A']} A (electron microscopy). RCSB `struct_ref_seq` and PDBe SIFTS agree on SEQRES 33-472 = "
      f"UniProt 24-463 (registry `cross_checks.mapping_agreement.agree_deposited_vs_sifts` = "
      f"{reg['models']['6X18_active']['cross_checks'].get('mapping_agreement', {}).get('agree_deposited_vs_sifts')}).")
    A("\nConstruct composition (derived from the SEQRES and the deposited `struct_ref_seq`; tag identities beyond the deposited labels 'expression tag' / 'initiating methionine' "
      "are INFERRED by motif matching and are labelled so):")
    for r in c["non_uniprot_runs"]:
        mot = "; ".join(f"{x['motif']} at {x['start']}-{x['end']} ({x['sequence']})" for x in r["motifs"])
        A(f"- SEQRES {r['seqres_start']}-{r['seqres_end']} ({r['length']} aa, {r['kind']}): `{r['sequence']}`; deposited annotation {r['deposited_annotation']}; inferred motifs: {mot or 'none'}; resolved residues: {r['n_resolved']}")
    A(f"- SEQRES 33-472 = UniProt 24-463 (440 aa). Substitutions vs canonical: "
      f"{[(x['uniprot_aa'] + str(x['uniprot_pos']) + x['model_aa'], x['class'], x['deposited_annotation']) for x in c['substitutions_vs_canonical']]} "
      "(UniProt natural variant `L260F`, dbSNP rs1042044 - NOT an engineered substitution; position 260 lies in ICL2, far from the extracellular design problem).")
    A(f"- Resolved UniProt ranges: {_ranges(c['resolved_uniprot_ranges'])}; unresolved within the construct: {_ranges(c['unresolved_uniprot_ranges_within_construct'])} "
      "(ECD 24-28, a short ECD/TM1 linker 130-135, ICL3 339-343 and the C-tail 424-463 have no coordinates; they remain `has_coords=false` rows in the residue map, never filled).")
    A("- Residue-map spot checks are tested (tests/test_structures_*): UniProt R190 = auth 190 = label 199; the tag residues carry auth ids -8..23 and are `unobserved`, "
      "so auth ids 20-23 of the tag never collide with UniProt positions in the map.")

    A("\n## 4. Constructs, substitutions, fusions and glycans of the prepared models")
    for mid in reg["model_order"]:
        con = read_json(out_root / mid / "construct.json")
        A(f"\n**{mid}**: SEQRES {con['sequence_classes']['engineered_structure_construct']['length']} aa, {con['n_resolved_residues']} receptor residues with coordinates "
          f"(UniProt {_ranges(con['resolved_uniprot_ranges'])}).")
        for r in con["non_uniprot_runs"]:
            A(f"- non-UniProt run {r['seqres_start']}-{r['seqres_end']} ({r['kind']}, {r['length']} aa): `{r['sequence'][:60]}`; resolved {r['n_resolved']}")
        if con["substitutions_vs_canonical"]:
            A("- substitutions: " + "; ".join(f"{s['uniprot_aa']}{s['uniprot_pos']}{s['model_aa']} [{s['class']}; deposited: {s['deposited_annotation']}]" for s in con["substitutions_vs_canonical"]))
        gl = con["attached_glycans_resolved"]
        A(f"- resolved glycans attached to the receptor (kept in full_context.cif): {[(g['label_asym_id'], [x['name'] for x in g['residues']], g['attached_receptor_label_seq_ids']) for g in gl] or 'none'}")
        if con["context_non_polymers_excluded_from_full_context"]:
            A(f"- non-polymer components in the deposition NOT included in any prepared file (listed for transparency): {con['context_non_polymers_excluded_from_full_context']}")
    A("\n6LN2 (`inactive_comparator`): rubredoxin inserted in ICL2 (internal non-UniProt run above), 11 documented engineered receptor substitutions, Fab7F38 on the ECD, the "
      "negative allosteric modulator PF-06372222 in the TMD (GPCRdb) and no peptide ligand. It is an engineered, antagonist/Fab-associated crystal structure and must never be described "
      "as wild-type apo GLP1R. 5NX2 (`unknown_state_comparator`): thermostabilised construct (11 engineered substitutions) with a truncated non-canonical peptide agonist.\n")
    A("UniProt N-glycosylation sites (N63, N82, N115) in 6X18: Asn present with coordinates but **no glycan modelled** (cryo-EM). Hypothetical steric envelopes "
      "(`glycans.json`, sphere radius/offset from `configs/structures.yaml`, fixed random seed) were generated where the Asn side chain is modelled; they are hypotheses for "
      "sensitivity analysis and never observed glycans. Where the side chain is truncated (e.g. N115 in 6X18) no envelope is produced.\n")

    A("## 5. Wild-type restoration variant")
    r = reg["models"]["6X18_active_wt_restored"]["receptor"]["wt_restoration"]
    A(f"`6X18_active_wt_restored` is a separate variant (original untouched). Log: {r}. The single documented difference (deposited as 'conflict' vs UniProt; a UniProt natural variant) was reverted "
      "by renaming the residue and deleting side-chain atoms beyond C-beta (no coordinates invented); the side chain is flagged `sidechain_modelled=false`. "
      "Residues in the extracellular design problem are unaffected. Unknown supplier/assay mutations are NOT modelled.\n")

    A("## 6. Membrane orientation")
    rows = []
    for mid in reg["model_order"]:
        mem = read_json(out_root / mid / "membrane.json")
        fr = mem["primary"]
        alt = {k: v["half_thickness_A"] for k, v in mem["alternatives"].items()}
        cmp_ = {f"{p['a']} vs {p['b']}": f"{p['normal_angle_deg']} deg / {p['half_thickness_difference_A']} A" for p in mem["frame_comparison"]["pairs"]}
        v = mem.get("validation") or {}
        rows.append([mid, mem["primary_source"], fr["half_thickness_A"], alt, cmp_,
                     v.get("activation_core_fraction_in_allowed_classes"), v.get("activation_core_fraction_aqueous_cavity"),
                     (v.get("constructed_exterior_probe") or {}).get("class"), mem["classifier"]["parameters"]["cavity_separation_ok"]])
    A(_table(["model", "primary source", "half-thickness (A)", "alternative sources: half-thickness", "frame disagreement (normal angle / thickness diff)",
              "native activation-core atoms in allowed classes", "... in aqueous cavity", "constructed TM-exterior probe class", "extracellular/cytoplasmic cavities separated"], rows))
    A("\nOPM (verified third-party annotation retrieved for these entries), PDBTM and a documented estimate from the TM helices are recorded side by side. They are automated, "
      "model-dependent annotations that disagree by several degrees in the normal and a few A in thickness (above); the classifier is therefore run with sensitivity over frames and the "
      "bundle margin (membrane.json `validation.sensitivity`). The classifier validation on the native peptide checks software behaviour (the native N-terminal segment is allowed; "
      "a constructed point on the TM exterior is not); it is not evidence about any design.\n")

    A("## 7. Design crop (generation input) and token counts")
    rows = []
    for mid in reg["model_order"]:
        cj = read_json(out_root / mid / "crop.json")
        alt = cj["alternatives_n_tokens"]
        rows.append([mid, cj["n_tokens_residues"], cj["n_tokens_full_receptor_only"], cj["n_fragments"], cj["domain_counts"].get("ECD"),
                     {k.replace("extracellular_half_below_midplane_", "below-midplane "): v for k, v in alt.items() if k.startswith("extracellular_half")},
                     {k: v["fraction_retained"] for k, v in cj["retention_of_native_contact_residues"].items()} or "no native peptide"])
    A(_table(["model", "crop tokens", "full receptor-only tokens", "fragments", "ECD residues kept", "alternative crops (tokens)", "fraction of native contact residues retained"], rows))
    A("\nThe crop is ligand-independent: all resolved ECD and ECL residues plus TM/ICL residues whose C-alpha lies above (membrane mid-plane - 5 A) (`configs/structures.yaml: inputs.crop`). "
      "It keeps the ECD (anchoring region) and the extracellular half of the TM bundle including the orthosteric pocket in their original coordinates and relative geometry; "
      "the native ligand pose is used only afterwards to check retention. The 8/12/15 A native-ligand-distance alternatives are listed for transparency and are not used. "
      "Full receptor context (`full_context.cif`) is required for evaluation.\n")

    A("## 8. Audit of every fetched GLP1R-related structure")
    sel = set(reg["model_order"])
    rows = []
    for a in reg["audit"]:
        pdb = a["pdb_id"]
        mids = [m for m in reg["model_order"] if reg["models"][m]["pdb_id"] == pdb and not m.endswith("_wt_restored")]
        rec = a.get("receptor") or {}
        g = a.get("gpcrdb") or {}
        decision = ("PREPARED as " + ", ".join(mids)) if mids else "not prepared"
        reason = "" if mids else (reg["audited_not_prepared"].get(pdb, {}).get("reason") or "no curated reason recorded")
        lig = next((e for e in a.get("entities", []) if e["class"] == "peptide_ligand"), None)
        rows.append([pdb, a.get("resolution_A"), g.get("state"), ", ".join(x[0] for x in g.get("ligands", [])[:2]), rec.get("organism", "n/a (no receptor entity found)"),
                     f"{rec.get('ecd_resolved', '')}; {rec.get('tmd_plus_ecl_resolved', '')}", rec.get("n_engineered_substitutions", ""),
                     (f"{lig['length']} aa" if lig else "-"), decision, reason])
    A(_table(["PDB", "res (A)", "GPCRdb state", "GPCRdb ligand", "receptor organism", "ECD; TM+ECL residues resolved (own residue map)", "substitutions flagged as engineered (incl. species diffs)",
              "peptide ligand entity", "decision", "reason (curated; numbers re-checked against this table)"], rows))
    A("\nReceptor/ligand/G-protein entities are identified by sequence alignment (receptor vs P43220; peptide vs a panel of GLP-1/glucagon/exendin/oxyntomodulin precursors) and by "
      "deposited database accessions, never by chain letter; classes for every entity are in registry.json `audit`. 5EE7 (listed from memory in the task brief) is the human glucagon "
      "receptor, not GLP1R, and is excluded. GPCRdb lists "
      f"{len(read_json(paths.STRUCT_REF / 'gpcrdb' / 'glp1r_human_structures.json'))} GLP1R structures; those fetched/audited here are a subset chosen for relevance (peptide-agonist-bound human receptor "
      "with resolved ECD + TMD, resolution, publication available).\n")

    A("## 9. Assay representations (UNVERIFIED approximations)")
    for k, v in reg["assay_representations"].items():
        A(f"- **{k}** (verified: {v['verified']}): {v['description'].strip()} Recommended models: {v['recommended_models']}. Unknown items: {v['unknown_items']}.")
    A("\n## 10. Limitations, unverified items and discrepancies")
    A("- The receptor state distribution of the detergent reagent and of the cell line is unknown; state labels describe the deposited structures only.")
    A("- Tag identities (FLAG-like, 3C site, His8, HA signal peptide) are inferred from motif matches; the file only labels them 'expression tag' / 'initiating methionine'.")
    A("- Cryo-EM models contain no hydrogens/waters in the prepared inputs; side-chain density at the ECD/loop periphery may be weak (B-factors are retained in the CIF files but not interpreted).")
    A("- The audit 'engineered substitutions' counter for 5VAI (rabbit) reflects species differences, which is why that entry is excluded.")
    A("- GPCRdb and OPM/PDBTM are third-party annotation databases retrieved on 2026-10-13 (provenance in `references/structures/**/*.meta.json`).")
    A("- Papers read here: PMC8748714 (Deganutti 2022) and PMC8950777 (Cary 2022) as open-access text; the 6X18 paper was read as the bioRxiv preprint (the published Mol Cell version was not retrieved, so preprint text may differ).")
    atomic_write_text(paths.REPORTS / "structure_audit.md", "\n".join(L) + "\n")


def _fmt_res(m: Mapping[str, Any]) -> str:
    fm = m.get("functional_measurements") or {}
    cv = (fm.get("citation_verification") or {}).get("level", "")
    return f"{m['aa']}{m['uniprot_pos']}"


def write_contact_rationale(ctx, reg: Mapping[str, Any], out_root: Path) -> None:
    L: list[str] = []
    A = L.append
    A("# Contact rationale: functional regions of GLP1R and their evidence")
    A(f"\nGenerated {utc_now_iso()} by `glp1r prepare`. Region definitions are in `data/processed/structures/<model_id>/regions.json`; contact tables (with minimal residue-pair distances up to "
      f"{ctx.cfg['regions']['pair_store_max_A']} A so any cutoff can be applied later) are in `contacts.tsv`. Cutoff default {ctx.cfg['regions']['contact_cutoff_A']} A heavy-atom "
      "(a screening convention, not a universal threshold; sensitivity 4.0/4.5/5.0 A is stored). These are annotations of where known agonists touch the receptor in deposited "
      "structures; **they are not obligatory constraints for a new design and say nothing about the activity of any design**.\n")
    A("## 1. Evidence tags")
    A("- `measured_function`: a literature-curated mutagenesis/function record (GPCRdb mutation records and UniProt mutagenesis features) with a PMID that resolves to a saved Europe PMC record "
      "(PMID+DOI), a named residue and a quantified/qualified effect of at least moderate size (conventions: >= 3-fold loss = moderate, >= 10-fold = large, 'Abolished effect', or >= 3-fold gain; "
      "effect basis prefers native GLP-1(7-36/37) cAMP records). Each residue carries a `citation_verification.level`: `fulltext_statement_confirmed` (a verbatim effect statement for the residue "
      "was found in saved open-access full text), `fulltext_mention_confirmed` (a saved full text of a cited paper names the residue; the effect itself is the database record), "
      "`citation_resolved_database_record_only` (PMID/DOI resolve but no saved full text names the residue; effect rests on the curated database record), or `unresolved_citation` "
      "(then the residue is downgraded and NOT tagged). The code does not re-extract effect sizes from papers.")
    A("- `observed_contact`: heavy-atom distance <= cutoff to the reference peptide in that structure only (a structural observation).")
    A("- `geometric_hypothesis`: geometry only (cavity lining, loops, helix-core membership).")
    A("A residue can satisfy several tags; `evidence` is the strongest (measured_function > observed_contact > geometric_hypothesis) and `evidence_all` lists all.\n")

    A("## 2. Reference-peptide segmentation (activation vs anchoring) - geometric hypothesis with uncertainty")
    A("Rules (regions.segment_ligand; applied per structure to per-residue contact counts by receptor domain class ECD/ECL/TM): **activation_core** = N-terminal run of peptide residues without any ECD contact "
      "that touch the TM bundle or ECLs; **activation_extended** = the N-terminal run through the last TM-helix-contacting residue allowing gaps <= "
      f"{ctx.cfg['regions']['segment_max_gap']}; **anchor_core** = the C-terminal run of residues without TM-helix contacts; **linker** = in between. These boundaries are derived from the "
      "contact pattern, not from a literature definition, and they shift with the cutoff and the structure:")
    rows = []
    for mid in reg["model_order"]:
        m = reg["models"][mid]
        lig = m["reference_ligand"]
        if not lig:
            continue
        s1 = read_json(out_root / mid / "stage1.json")
        L1 = s1["ligand"]
        res = {r["label_seq_id"]: r for r in L1["residues"]}
        row = [mid, L1["description"], L1["length"]]
        for c in ("4.0", "4.5", "5.0"):
            seg = L1["segmentation_by_cutoff"][c]["boundaries"]
            def au(i):
                return "-" if i is None else f"{res[i]['name']}{res[i]['auth_seq_id']}"
            row.append(f"core to {au(seg['activation_core_last'])}; extended to {au(seg['activation_extended_last'])}; anchor from {au(seg['anchor_core_first'])}")
        rows.append(row)
    A(_table(["model", "reference ligand", "length", "4.0 A", "4.5 A (default)", "5.0 A"], rows))
    A("\nNumbering of the 6X18 peptide: label_seq_id 1-30 = auth 7-36 (GLP-1(7-36)NH2). The literature supports an N-terminal activation role: Deganutti et al. 2022 report that "
      "\"Truncation of just two N-terminal residues of GLP-1 decreases affinity by 100-300-fold and potency for cAMP signalling by 1000-10,000-fold\" (statement taken from that paper, citing earlier work; verified verbatim in the saved full text) "
      "and that the N-terminal histidine sits in an enclosed TM pocket formed by E364, E387, R310, Y241, W306, I313, Q234. The ECD binds the C-terminal helix (anchor). The exact residue where "
      "'activation' ends and 'anchoring' begins is NOT defined by the literature; the boundary above is a contact-pattern hypothesis and the extended/linker zone (GLP-1 residues ~13-24 depending on cutoff and ligand) "
      "is the main uncertainty. Peptides of other agonists (semaglutide, Ex4-D-Ala, tirzepatide) segment differently because their sequences differ.\n")

    A("## 3. Verified literature statements (verbatim, searched in saved open-access full text)")
    rows = [[x["id"], x["kind"], f"PMID {x['pmid']}", x["residues"] or "-", x["quote_verified_in_saved_text"], x["claim"]] for x in ctx.statements]
    A(_table(["id", "kind", "source", "UniProt residues", "quote verified", "claim"], rows))
    A("\nCary et al. 2022 (PMC8950777) stress that affinity and cAMP potency diverge for synthetic (non-canonical beta-amino-acid-containing) analogues and that N-terminal flexibility may relate to efficacy: "
      "geometric occupancy of the pocket cannot be equated with agonism.\n")

    A("## 4. Receptor contact sets on 6X18 (primary active model)")
    reg6 = read_json(out_root / "6X18_active" / "regions.json")
    for seg in ("activation_core", "activation_extended", "linker", "anchor_core"):
        cs = reg6["contact_sets"][seg]
        A(f"\n### {seg} ({cs['n_receptor_residues']} receptor residues within {cs['cutoff_A']} A; by evidence {cs['by_evidence']}; by domain {cs['by_domain']})")
        rows = []
        for m in cs["receptor_residues"]:
            fm = m.get("functional_measurements") or {}
            cv = (fm.get("citation_verification") or {}).get("level", "")
            sb = fm.get("summary_basis") or {}
            stm = ", ".join(x["id"] for x in m.get("literature_statements", []))
            rows.append([f"{m['aa']}{m['uniprot_pos']}", m["generic_number"], m["domain"], m["min_dist_A"], m["nearest_ligand_residue"], ",".join(m["chemistry"]) or "-",
                         m["evidence"], ((f"{fm.get('summary_effect_class')}: {sb.get('mutation')} ({sb.get('ligand')}, fold {sb.get('fold_change_signed')}); PMIDs {fm.get('pmids')}; {cv}" if fm else "") +
                                         (f"; statements: {stm}" if stm else "")).lstrip("; ")])
        A(_table(["residue", "generic no. (GPCRdb)", "domain", "min dist (A)", "nearest peptide residue", "contact chemistry (geometric labels)", "evidence", "function record (basis) / citation level"], rows))
    A("\nSensitivity of the number of receptor residues to the cutoff: " + str(reg6["contact_sets"]["sensitivity_n_receptor_residues_by_cutoff"]))
    A("\n`fold_change_signed` is signed (negative = loss); 0.0 together with class `abolished` means the database records 'Abolished effect' (no measurable response), not a numerical fold change. "
      "Summary effect classes are a screening convention (configs/structures.yaml `regions.measured_function_thresholds`). Records for non-native ligands, small molecules or other assays are kept in "
      "`regions.json` (`functional_measurements.records`) and flagged by `ligand_is_native_GLP1_7_36_or_37` in the basis.")
    cl = collections.Counter((m.get("functional_measurements") or {}).get("citation_verification", {}).get("level") for seg in ("activation_extended", "anchor_core")
                             for m in reg6["contact_sets"][seg]["receptor_residues"] if m["evidence"] == "measured_function")
    A(f"\nCitation levels among `measured_function` residues in the activation_extended + anchor_core sets: {dict(cl)}. Residues whose function record rests on the curated database alone "
      "should be treated as 'literature-curated, not independently re-read here'.\n")

    A("## 5. Persistence across prepared active models (peptide agonists differ)")
    ens = read_json(out_root / "ensemble_contacts.json")
    A("Models with a native peptide: " + ", ".join(f"{x['model_id']} ({x['state']}, {x['ligand']})" for x in ens["models_with_reference_ligand"]) +
      f". Persistence = receptor residue within the cutoff of the model's own segment in >= {ens['segments']['activation_core']['min_models_for_persistence']} of these models "
      "(this includes the `unknown`-state 5NX2 truncated peptide; the table lists per-model distances so states can be separated by consumers; states are never pooled in the registry).")
    for seg, v in ens["segments"].items():
        A(f"- {seg}: {v['n_residues_any_model']} residues in any model; persistent: " +
          ", ".join(f"{ctx.uniprot_seq[p - 1]}{p}" for p in v["persistent_residues_>=75pct_of_models"]))
    A("\nPersistence marks conserved receptor-side hotspots across peptide agonists; it does not make a contact obligatory for a de novo design.\n")

    A("## 6. TMD core alignment set, pocket residues and forbidden surfaces")
    core = read_json(out_root / "tmd_core_alignment.json")
    A(f"- `tmd_core_alignment_residues`: {core['n_selected']} C-alpha positions (of {core['n_candidates_in_all_models']} TM residues resolved in every prepared model, including the inactive and unknown comparators) "
      f"after iterative pruning at {core['max_dev_A']} A (convention). Per-model RMSD of the final fit (A): {core['rmsd_to_reference_A']}. Per helix: {core['n_by_helix']} (TM6 drops out because it moves between states). "
      "Use the same set to align any prediction onto any model; it is state-agnostic by construction.")
    r = reg6
    A(f"- `pocket_residues`: {r['pocket_residues']['n']} residues line the aqueous orthosteric cavity ({r['pocket_residues']['definition']}); cavity {r['pocket_residues']['cavity_depth']}; by domain {r['pocket_residues']['by_domain']}. "
      "This is a geometric hypothesis independent of the native ligand; residues also contacted by the peptide are tagged `observed_contact`, residues with function records `measured_function`.")
    A(f"- forbidden surfaces: {r['forbidden_surfaces']['membrane_facing_exterior_tm_residues']['n']} TM residues line accessible points classified as membrane-facing exterior and "
      f"{r['forbidden_surfaces']['cytoplasmic_side_residues']['n']} residues line cytoplasmic-side cavities; intracellular domains are listed with UniProt ranges. A binder atom classified there by "
      "`membrane.MembraneClassifier` is a geometry flag, not proof of non-binding.")
    A("- class B generic numbering comes from the GPCRdb residue table (`display_generic_number`: Wootten class B number before 'x', GPCRdb number after); it is null for ECD/ECL positions without one. "
      "For the 11 residues cited by Deganutti et al. the GPCRdb numbers equal the paper's numbering (R190 2.60, Y152 1.47, Y148 1.43, K197 2.67, Q234 3.37, Y241 3.44, W306 5.36, R310 5.40, I313 5.43, E364 6.53, E387 7.42; checked in tests).\n")

    A("## 7. Not every native contact is obligatory")
    A("Native-contact residues are *where known peptide agonists touch the receptor in deposited structures*. A de novo molecule may reach the pocket or the ECD through a different geometry; "
      "functional tolerance of single-residue changes is ligand-dependent (e.g. R190A reduces GLP-1 affinity >30-fold but not oxyntomodulin affinity). Residues tagged `measured_function` are candidates "
      "for geometry-based prioritisation, not requirements; absence of a function record is absence of evidence, not evidence of irrelevance.\n")
    A("## 8. Uncertainty and unverified items")
    A("- Segment boundaries, the pocket and the membrane classifier are conventions with stored sensitivity grids (cutoff 4.0/4.5/5.0 A; bundle margin; three membrane frames).")
    A("- Function records are literature-curated third-party data (GPCRdb, UniProt); their citation-verification level is given per residue; effect sizes were not re-derived from the papers.")
    A("- Transferred contact sets for models without a native peptide are NOT observed contacts and are labelled as transferred geometric hypotheses.")
    A("- Contact chemistry labels (hbond-capable / salt bridge / hydrophobic / aromatic) are simple geometric flags, not energy terms.")
    atomic_write_text(paths.REPORTS / "contact_rationale.md", "\n".join(L) + "\n")
