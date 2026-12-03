"""Fetch entry/entity metadata for candidate PDB entries from RCSB GraphQL; save raw JSON."""
import requests, json, sys, datetime
G="https://data.rcsb.org/graphql"
QRY="""query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id struct{title} exptl{method}
 rcsb_entry_info{resolution_combined polymer_entity_count deposited_polymer_entity_instance_count nonpolymer_entity_count}
 rcsb_accession_info{initial_release_date}
 polymer_entities{rcsb_id rcsb_polymer_entity{pdbx_description} entity_poly{pdbx_seq_one_letter_code_can rcsb_entity_polymer_type pdbx_strand_id}
  rcsb_entity_source_organism{ncbi_scientific_name} rcsb_polymer_entity_container_identifiers{auth_asym_ids reference_sequence_identifiers{database_name database_accession}}}
 nonpolymer_entities{rcsb_id nonpolymer_comp{chem_comp{id name}} rcsb_nonpolymer_entity_container_identifiers{auth_asym_ids}}
 rcsb_primary_citation{pdbx_database_id_PubMed pdbx_database_id_DOI title}}}"""
ids=[]
for f in sys.argv[2:]:
    d=json.load(open(f))
    for k,v in d.items():
        if k.endswith("_results.json") : pass
        if isinstance(v,list): ids+= [x.split("_")[0] for x in v]
ids=sorted(set(ids)); print(len(ids))
out=[]
for i in range(0,len(ids),20):
    r=requests.post(G,json={"query":QRY,"variables":{"ids":ids[i:i+20]}},timeout=120); r.raise_for_status()
    out+=r.json()["data"]["entries"]
json.dump({"queried_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"entries":out},open(sys.argv[1],"w"),indent=1)
print(len(out))
