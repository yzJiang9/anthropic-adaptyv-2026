"""For each TNF-containing entry fetch biological assembly info (REST) -> json."""
import requests, json, datetime, time
meta=json.load(open("references/complexes/rcsb_metadata.json"))["entries"]
TNF={"P01375","P06804","P51742"}
out={}
for e in meta:
    ents=e["polymer_entities"]
    has=any(any(r["database_name"]=="UniProt" and r["database_accession"] in TNF|{"P01374"} for r in (p["rcsb_polymer_entity_container_identifiers"]["reference_sequence_identifiers"] or [])) for p in ents)
    if not has: continue
    pid=e["rcsb_id"]
    ei=requests.get(f"https://data.rcsb.org/rest/v1/core/entry/{pid}",timeout=60).json()
    aids=ei["rcsb_entry_container_identifiers"].get("assembly_ids",[])
    out[pid]={}
    for a in aids:
        r=requests.get(f"https://data.rcsb.org/rest/v1/core/assembly/{pid}/{a}",timeout=60).json()
        out[pid][a]={"info":r.get("rcsb_assembly_info"),"sym":r.get("rcsb_struct_symmetry"),"details":r.get("pdbx_struct_assembly",{}).get("details"),"oligomeric_details":r.get("pdbx_struct_assembly",{}).get("oligomeric_details"),
          "gen":r.get("pdbx_struct_assembly_gen")}
    time.sleep(0.1)
json.dump({"queried_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"assemblies":out},open("references/complexes/rcsb_assemblies.json","w"),indent=1)
print(len(out))
