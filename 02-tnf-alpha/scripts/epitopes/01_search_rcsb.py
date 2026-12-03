#!/usr/bin/env python
"""Search RCSB for all PDB entries containing UniProt P01375 (human TNF) or P06804 (mouse TNF) polymer entities.
Also search by text to catch TNF-family references (LTA P01374 etc.) for labelled context. Output: JSON of entry ids."""
import requests, json, sys, datetime
URL="https://search.rcsb.org/rcsbsearch/v2/query"
def q(acc):
    query={"query":{"type":"group","logical_operator":"and","nodes":[
        {"type":"terminal","service":"text","parameters":{"attribute":"rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession","operator":"exact_match","value":acc}},
        {"type":"terminal","service":"text","parameters":{"attribute":"rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_name","operator":"exact_match","value":"UniProt"}}]},
        "return_type":"entry","request_options":{"paginate":{"start":0,"rows":1000},"results_content_type":["experimental"]}}
    r=requests.post(URL,json=query,timeout=60); r.raise_for_status()
    return [x["identifier"] for x in r.json()["result_set"]]
out={"queried_utc":datetime.datetime.utcnow().isoformat()+"Z"}
for name,acc in [("human_TNF_P01375","P01375"),("mouse_TNF_P06804","P06804"),("human_LTA_P01374","P01374"),("human_TNFR1_P19438","P19438"),("human_TNFR2_P20333","P20333")]:
    out[name]=sorted(q(acc)); print(name,len(out[name]))
json.dump(out,open(sys.argv[1],"w"),indent=1)
