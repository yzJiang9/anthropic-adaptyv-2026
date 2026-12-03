#!/usr/bin/env python
"""Completeness sweep for the TNF-alpha complex inventory (agent 'complexes').

The accession search (01) and the sequence-homology search (01b) are the primary inventories.  This script is a catch-all
for entries whose TNF-alpha polymer might carry no UniProt link: it runs attribute-restricted RCSB text queries
(entry title / polymer-entity description containing TNF phrases; experimental structures only) and lists the entries that
are not already in the accession/sequence results, together with their titles and entity descriptions so a human can judge
them.  (Unrestricted full-text queries were tried first and are useless: they return >1000 hits per phrase, mostly TNFR/TRAF.)
Usage: python 01c_textsearch.py OUT.json KNOWN1.json [KNOWN2.json ...]
"""
import requests, json, sys, datetime
URL = "https://search.rcsb.org/rcsbsearch/v2/query"
G = "https://data.rcsb.org/graphql"
ATTR_QUERIES = [
    ("struct.title", "contains_phrase", "tumor necrosis factor"),
    ("struct.title", "contains_phrase", "tumour necrosis factor"),
    ("struct.title", "contains_words", "TNF"),
    ("struct.title", "contains_words", "TNFa"),
    ("rcsb_polymer_entity.pdbx_description", "contains_phrase", "tumor necrosis factor"),
    ("rcsb_polymer_entity.pdbx_description", "contains_words", "TNF"),
    ("rcsb_polymer_entity.pdbx_description", "contains_words", "TNFa"),
]

def run(attr, op, val):
    q = {"query": {"type": "terminal", "service": "text", "parameters": {"attribute": attr, "operator": op, "value": val}},
         "return_type": "entry",
         "request_options": {"paginate": {"start": 0, "rows": 1000}, "results_content_type": ["experimental"]}}
    r = requests.post(URL, json=q, timeout=120)
    if r.status_code == 204:
        return []
    r.raise_for_status()
    return sorted(x["identifier"] for x in r.json()["result_set"])

out = {"queried_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "queries": {}}
for a, o, v in ATTR_QUERIES:
    key = f"{a} {o} '{v}'"
    out["queries"][key] = run(a, o, v)
    print(f"{key}: {len(out['queries'][key])} entries")
known = set()
for f in sys.argv[2:]:
    d = json.load(open(f))
    for k, v in d.items():
        if isinstance(v, list):
            known |= {x.split("_")[0] for x in v}
allhits = sorted(set().union(*[set(v) for v in out["queries"].values()]))
new = sorted(set(allhits) - known)
out["union_of_text_hits"] = allhits
out["new_vs_known"] = new
QRY = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id struct{title}
 polymer_entities{rcsb_polymer_entity{pdbx_description}
  rcsb_polymer_entity_container_identifiers{reference_sequence_identifiers{database_name database_accession}}}}}"""
info = {}
for i in range(0, len(new), 100):
    r = requests.post(G, json={"query": QRY, "variables": {"ids": new[i:i+100]}}, timeout=120)
    r.raise_for_status()
    for e in r.json()["data"]["entries"]:
        info[e["rcsb_id"]] = {"title": e["struct"]["title"],
            "entities": [(p["rcsb_polymer_entity"]["pdbx_description"],
                          [x["database_accession"] for x in (p["rcsb_polymer_entity_container_identifiers"]["reference_sequence_identifiers"] or [])])
                         for p in e["polymer_entities"]]}
out["new_entry_info"] = info
print("union", len(allhits), "new_vs_known", len(new))
json.dump(out, open(sys.argv[1], "w"), indent=1)
