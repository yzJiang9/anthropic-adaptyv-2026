#!/usr/bin/env python
"""Rich RCSB metadata (GraphQL) for the TNF complex inventory: entry info, primary citation, polymer entities (with label/auth chain ids,
UniProt accession + coverage, organism, sequence), non-polymer entities, assemblies (with assembly_gen: asym_id_list/oper_expression).
Also fetches UniProt entry names/organisms for every UniProt accession encountered (REST) so that 'is this TNF-alpha' is decided
by accession, not by title.
Usage: python 02b_fetch_rich_metadata.py OUT_rcsb.json OUT_uniprot.json ID1 ID2 ...   (or --from-json file.json to read ids)
"""
import requests, json, sys, datetime, time
G = "https://data.rcsb.org/graphql"
QRY = """query($ids:[String!]!){entries(entry_ids:$ids){
 rcsb_id
 struct{title}
 exptl{method}
 rcsb_entry_info{resolution_combined polymer_entity_count deposited_polymer_entity_instance_count nonpolymer_entity_count assembly_count experimental_method}
 rcsb_accession_info{initial_release_date deposit_date revision_date major_revision minor_revision}
 rcsb_primary_citation{pdbx_database_id_PubMed pdbx_database_id_DOI title journal_abbrev year}
 polymer_entities{
   rcsb_id
   rcsb_polymer_entity{pdbx_description pdbx_number_of_molecules}
   entity_poly{pdbx_seq_one_letter_code_can rcsb_entity_polymer_type pdbx_strand_id}
   rcsb_entity_source_organism{ncbi_scientific_name}
   rcsb_polymer_entity_container_identifiers{entity_id auth_asym_ids asym_ids
      reference_sequence_identifiers{database_name database_accession entity_sequence_coverage reference_sequence_coverage}}
 }
 nonpolymer_entities{rcsb_id nonpolymer_comp{chem_comp{id name formula_weight}} rcsb_nonpolymer_entity_container_identifiers{auth_asym_ids asym_ids}}
 assemblies{
   rcsb_id
   rcsb_assembly_container_identifiers{assembly_id}
   pdbx_struct_assembly{details method_details oligomeric_details oligomeric_count}
   rcsb_assembly_info{polymer_entity_instance_count polymer_entity_count modeled_polymer_monomer_count polymer_composition}
   pdbx_struct_assembly_gen{assembly_id oper_expression asym_id_list}
   rcsb_struct_symmetry{symbol oligomeric_state stoichiometry kind type}
 }
}}"""

def main():
    out_rcsb, out_uni = sys.argv[1], sys.argv[2]
    ids = []
    args = sys.argv[3:]
    if args and args[0] == "--from-json":
        ids = json.load(open(args[1]))
    else:
        ids = args
    ids = sorted(set(ids))
    entries = []
    for i in range(0, len(ids), 10):
        batch = ids[i:i + 10]
        r = requests.post(G, json={"query": QRY, "variables": {"ids": batch}}, timeout=180)
        r.raise_for_status()
        js = r.json()
        if "errors" in js:
            print("GraphQL errors:", js["errors"][:3]); sys.exit(1)
        entries += js["data"]["entries"]
        time.sleep(0.3)
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    json.dump({"queried_utc": stamp, "n_entries": len(entries), "entries": entries}, open(out_rcsb, "w"), indent=1)
    # UniProt accession lookup
    accs = sorted({x["database_accession"] for e in entries for p in e["polymer_entities"]
                   for x in (p["rcsb_polymer_entity_container_identifiers"]["reference_sequence_identifiers"] or [])
                   if x["database_name"] == "UniProt"})
    uni = {}
    for a in accs:
        r = requests.get(f"https://rest.uniprot.org/uniprotkb/{a}.json?fields=accession,id,protein_name,organism_name,gene_names,length", timeout=60)
        if r.status_code == 200:
            j = r.json()
            pn = j.get("proteinDescription", {})
            nm = (pn.get("recommendedName") or pn.get("submissionNames", [{}])[0] or {}).get("fullName", {}).get("value")
            uni[a] = {"entry_name": j.get("uniProtkbId"), "protein_name": nm, "organism": j.get("organism", {}).get("scientificName"),
                      "gene": [g.get("geneName", {}).get("value") for g in j.get("genes", [])], "length": j.get("sequence", {}).get("length")}
        else:
            uni[a] = {"error": r.status_code}
        time.sleep(0.15)
    json.dump({"queried_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "uniprot": uni}, open(out_uni, "w"), indent=1)
    print(len(entries), "entries;", len(uni), "uniprot accessions")

main()
