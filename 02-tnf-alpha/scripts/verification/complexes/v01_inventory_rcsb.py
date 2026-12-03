#!/usr/bin/env python
"""verify_complexes (a): independent re-check of tnf_complex_inventory.tsv against the live RCSB / UniProt APIs.

Own code (does not import scripts/epitopes/*).  For every inventory row:
  * entities + UniProt accessions are re-fetched (RCSB GraphQL), the TNF entity is identified by ACCESSION and by sequence identity
    to the official sequences (two independent routes) and compared with the inventory columns;
  * the binder is re-classified from entity descriptions / accessions / ligands with a simple rule set and compared with `binder_class`;
  * the TNF protomer count of assembly 1 is recomputed from pdbx_struct_assembly_gen;
  * completeness: RCSB search by accession (P01375, P06804, P01374) and by sequence (human + mouse official sequences) is repeated and
    compared with the inventory entry list.
Outputs (scripts/verification/complexes/results/): inventory_check.tsv, inventory_check_summary.json, rcsb_search_comparison.json,
    uniprot_names.json
"""
import json, re, sys, itertools, collections
import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices
import vcommon as v

INV = f"{v.PROJ}/references/complexes/tnf_complex_inventory.tsv"
inv = pd.read_csv(INV, sep="\t", keep_default_na=False)
ids = list(inv.pdb_id)
v.log_cmd(f"v01_inventory_rcsb.py start; {len(ids)} inventory rows")

# ------------------------------------------------------------------ 1. UniProt names for the accessions of interest
accs = ["P01375", "P06804", "P01374", "Q1L8A5", "P51742", "P19438", "P20333", "P05452", "P02768"]
uni = {}
for a in accs:
    st, txt, _ = v.fetch(f"https://rest.uniprot.org/uniprotkb/{a}.json", tag=f"uniprot_{a}", accept="application/json")
    j = json.loads(txt) if st == 200 else {}
    pn = j.get("proteinDescription", {})
    rec = (pn.get("recommendedName") or {}).get("fullName", {}).get("value")
    alts = [x.get("fullName", {}).get("value") for x in pn.get("alternativeNames", [])]
    uni[a] = dict(status=st, entry=j.get("uniProtkbId"), recommended=rec, alternative=alts[:6],
                  organism=(j.get("organism") or {}).get("scientificName"), length=(j.get("sequence") or {}).get("length"),
                  gene=[g.get("geneName", {}).get("value") for g in j.get("genes", [])])
json.dump(uni, open(f"{v.RES}/uniprot_names.json", "w"), indent=1)

# ------------------------------------------------------------------ 2. RCSB search completeness
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"


def search_acc(acc):
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_name", "operator": "exact_match", "value": "UniProt"}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession", "operator": "exact_match", "value": acc}}]},
        "return_type": "entry", "request_options": {"return_all_hits": True}}
    st, txt, _ = v.fetch(SEARCH, method="POST", json_body=q, tag=f"search_{acc}")
    return sorted(x["identifier"] for x in json.loads(txt).get("result_set", [])) if st == 200 else None


def search_seq(seq, ident, tag):
    q = {"query": {"type": "terminal", "service": "sequence", "parameters": {"evalue_cutoff": 1, "identity_cutoff": ident, "sequence_type": "protein", "value": seq}},
         "return_type": "polymer_entity", "request_options": {"return_all_hits": True}}
    st, txt, _ = v.fetch(SEARCH, method="POST", json_body=q, tag=tag)
    if st != 200:
        return None
    out = collections.defaultdict(list)
    for x in json.loads(txt).get("result_set", []):
        out[x["identifier"].split("_")[0]].append(x["identifier"])
    return dict(out)


s_h = search_acc("P01375"); s_m = search_acc("P06804"); s_l = search_acc("P01374")
seq_h = search_seq(v.HUMAN, 0.30, "seqsearch_human_0.30"); seq_m = search_seq(v.MOUSE, 0.30, "seqsearch_mouse_0.30")
inv_set = set(ids)
cmpd = dict(
    search_P01375_n=len(s_h), search_P06804_n=len(s_m), search_P01374_n=len(s_l),
    P01375_not_in_inventory=sorted(set(s_h) - inv_set), P06804_not_in_inventory=sorted(set(s_m) - inv_set),
    P01374_not_in_inventory=sorted(set(s_l) - inv_set),
    inventory_P01375_rows_not_found_by_search=sorted(set(inv.pdb_id[inv.inventory_scope.str.startswith("TNF-alpha human")]) - set(s_h)),
    inventory_P06804_rows_not_found_by_search=sorted(set(inv.pdb_id[inv.inventory_scope.str.startswith("TNF-alpha mouse")]) - set(s_m)),
    seqsearch_human_0p30_entries=len(seq_h), seqsearch_mouse_0p30_entries=len(seq_m),
    seqsearch_entries_not_in_inventory=sorted((set(seq_h) | set(seq_m)) - inv_set),
)
json.dump(cmpd, open(f"{v.RES}/rcsb_search_comparison.json", "w"), indent=1)
print(json.dumps(cmpd, indent=1))

# ------------------------------------------------------------------ 3. entry data (GraphQL, batches)
Q = """query($ids:[String!]!){ entries(entry_ids:$ids){ rcsb_id struct{title} exptl{method}
 rcsb_entry_info{resolution_combined polymer_entity_count nonpolymer_entity_count}
 rcsb_accession_info{initial_release_date}
 polymer_entities{ rcsb_id entity_poly{pdbx_seq_one_letter_code_can rcsb_entity_polymer_type rcsb_sample_sequence_length}
   rcsb_polymer_entity{pdbx_description pdbx_mutation}
   rcsb_entity_source_organism{ncbi_scientific_name}
   rcsb_polymer_entity_container_identifiers{entity_id auth_asym_ids asym_ids reference_sequence_identifiers{database_name database_accession}} }
 nonpolymer_entities{ rcsb_id nonpolymer_comp{chem_comp{id name type}} rcsb_nonpolymer_entity_container_identifiers{auth_asym_ids} }
 assemblies{ rcsb_id pdbx_struct_assembly{details oligomeric_details oligomeric_count} pdbx_struct_assembly_gen{asym_id_list oper_expression} }
 } }"""
entries = {}
for i in range(0, len(ids), 15):
    batch = ids[i:i + 15]
    st, txt, _ = v.fetch("https://data.rcsb.org/graphql", method="POST", json_body={"query": Q, "variables": {"ids": batch}}, tag=f"gql_batch{i}")
    assert st == 200, (st, txt[:300])
    for e in json.loads(txt)["data"]["entries"]:
        entries[e["rcsb_id"]] = e
assert set(entries) == set(ids), set(ids) - set(entries)

al = Align.PairwiseAligner()
al.substitution_matrix = substitution_matrices.load("BLOSUM62"); al.mode = "local"; al.open_gap_score = -10; al.extend_gap_score = -0.5


def ident_vs(seq, ref):
    """fraction of ref covered/identical in the best local alignment (identities / len(seq))."""
    a = al.align(ref, seq)[0]
    n = 0
    for (r0, r1), (q0, q1) in zip(*a.aligned):
        n += sum(1 for k in range(r1 - r0) if ref[r0 + k] == seq[q0 + k])
    return n / max(1, len(seq))


def count_ops(expr):
    """number of operators in an oper_expression such as '1', '1,2,3', '(1-60)', '(1-5)(6-10)' (cartesian product of the groups)."""
    groups = re.findall(r"\(([^)]*)\)", expr) or [expr]
    tot = 1
    for g in groups:
        n = 0
        for part in g.split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-"); n += int(b) - int(a) + 1
            elif part:
                n += 1
        tot *= n
    return tot


ADD = {"HOH", "GOL", "EDO", "SO4", "PO4", "CL", "NA", "K", "MG", "ZN", "CO", "CA", "NI", "ACT", "PEG", "PGE", "PG4", "DMS", "MPD", "MRD", "TRS", "IPA",
       "FMT", "BME", "CD", "MN", "TLA", "MES", "EPE", "IMD", "ACY", "CIT", "NO3", "NAG", "BMA", "MAN", "FUC", "FUL", "GAL", "SIA", "BGC", "NDG", "1PE", "P6G", "PGO", "OH", "PE4", "NH4", "FLC", "TAR", "SCN", "BR", "I", "ACE", "NH2"}
rules_ab = re.compile(r"\b(fab|antibod|immunoglobulin|heavy chain|light chain|igg|infliximab|adalimumab|golimumab|certolizumab|scfv|fv fragment|ig kappa|ig gamma|ig lambda)", re.I)
rules_nb = re.compile(r"(nanobod|vhh|vnar|single[- ]domain|ozoralizumab|llama)", re.I)

rows = []
for pid in ids:
    e = entries[pid]
    row = inv[inv.pdb_id == pid].iloc[0]
    ents = []
    for p in e["polymer_entities"]:
        ci = p["rcsb_polymer_entity_container_identifiers"]
        accs_ = [r["database_accession"] for r in (ci["reference_sequence_identifiers"] or []) if r["database_name"] == "UniProt"]
        seq = p["entity_poly"]["pdbx_seq_one_letter_code_can"].replace("\n", "")
        ih = ident_vs(seq, v.HUMAN) if len(seq) >= 60 else 0.0
        im = ident_vs(seq, v.MOUSE) if len(seq) >= 60 else 0.0
        ents.append(dict(eid=ci["entity_id"], desc=p["rcsb_polymer_entity"]["pdbx_description"], acc=accs_, auth=ci["auth_asym_ids"], asym=ci["asym_ids"],
                         length=p["entity_poly"]["rcsb_sample_sequence_length"], org=[o["ncbi_scientific_name"] for o in (p["rcsb_entity_source_organism"] or [])],
                         ident_h=ih, ident_m=im, ptype=p["entity_poly"]["rcsb_entity_polymer_type"], mut=p["rcsb_polymer_entity"]["pdbx_mutation"]))
    # --- TNF-alpha entities by ACCESSION
    tnf_acc = [x for x in ents if set(x["acc"]) & {"P01375", "P06804"}]
    lta_acc = [x for x in ents if "P01374" in x["acc"]]
    other_species_tnf = [x for x in ents if set(x["acc"]) & {"P51742", "Q1L8A5"}]
    # --- independent sequence route: >=60 % identity to the human or mouse official sequence over the entity (length >= 100)
    tnf_seq = [x for x in ents if x["length"] >= 100 and max(x["ident_h"], x["ident_m"]) >= 0.60]
    # --- classification of the binder (non-TNF entities)
    tnf_eids = {x["eid"] for x in tnf_acc + lta_acc + other_species_tnf}
    others = [x for x in ents if x["eid"] not in tnf_eids]
    ligs = []
    for n in e["nonpolymer_entities"] or []:
        c = n["nonpolymer_comp"]["chem_comp"]
        if c["id"] not in ADD:
            ligs.append((c["id"], c["name"]))
    cls = None
    if lta_acc and not tnf_acc:
        cls = "family_reference"
    elif other_species_tnf and not tnf_acc:
        # ortholog entries: classify the binder part
        cls = None
    why = []
    big = [x for x in others if x["length"] >= 30 or x["ptype"] != "Protein"]
    accset = {a for x in big for a in x["acc"]}
    if cls is None:
        if "P19438" in accset:
            cls = "receptor_TNFR1"; why.append("entity UniProt P19438 (TNFR1)")
        elif "P20333" in accset:
            cls = "receptor_TNFR2"; why.append("entity UniProt P20333 (TNFR2)")
        elif any(rules_nb.search(x["desc"] or "") for x in big):
            cls = "nanobody"; why.append("entity description matches nanobody/VHH/VNAR")
        elif any(rules_ab.search(x["desc"] or "") for x in big):
            cls = "antibody"; why.append("entity description matches antibody/Fab/Ig")
        elif big:
            cls = "other_binder"; why.append("non-TNF polymer(s): " + "; ".join(f"{x['desc']}[{','.join(x['acc'])}]" for x in big))
        elif ligs:
            cls = "small_molecule"; why.append("non-additive ligand(s): " + ",".join(a for a, _ in ligs))
        else:
            cls = "apo"
    # protomer count in assembly 1
    asm1 = e["assemblies"][0] if e["assemblies"] else None
    n_tnf_asm1 = None
    if asm1 and asm1["pdbx_struct_assembly_gen"]:
        tnf_asym = set()
        for x in tnf_acc + lta_acc + other_species_tnf:
            if x["length"] >= 100:       # fragments (7-33 aa) are not protomers
                tnf_asym |= set(x["asym"])
        n_tnf_asm1 = 0
        for g in asm1["pdbx_struct_assembly_gen"]:
            n_tnf_asm1 += len(tnf_asym & set(g["asym_id_list"])) * count_ops(g["oper_expression"])
    rows.append(dict(
        pdb_id=pid,
        inv_scope=row.inventory_scope, inv_accessions=row.tnf_uniprot_accessions, inv_is_alpha=row.tnf_is_alpha_by_UniProt,
        my_tnfalpha_accessions=",".join(sorted({a for x in tnf_acc for a in x["acc"]})),
        my_lta_accessions=",".join(sorted({a for x in lta_acc for a in x["acc"]})),
        my_other_species_accessions=",".join(sorted({a for x in other_species_tnf for a in x["acc"]})),
        my_tnf_chains_auth=",".join(sorted({c for x in tnf_acc + lta_acc + other_species_tnf if x["length"] >= 100 for c in x["auth"]})),
        inv_tnf_chains_auth=row.tnf_auth_chains,
        my_tnf_entity_lengths=",".join(str(x["length"]) for x in tnf_acc + lta_acc + other_species_tnf),
        seq_route_tnf_entities=",".join(f"{x['eid']}(h{x['ident_h']:.2f}/m{x['ident_m']:.2f})" for x in tnf_seq),
        my_n_tnf_protomers_asm1=n_tnf_asm1, inv_n_tnf_protomers_asm1=row.n_tnf_protomers_assembly1,
        my_binder_class=cls, inv_binder_class=row.binder_class, my_class_basis="; ".join(why),
        my_other_entities=" | ".join(f"E{x['eid']}:{x['desc']}[{','.join(x['acc']) or '-'};{','.join(x['org'])};len{x['length']};{','.join(x['auth'])}]" for x in others),
        my_ligands=",".join(a for a, _ in ligs),
        title_now=e["struct"]["title"], inv_title=row.title,
        release_now=(e["rcsb_accession_info"]["initial_release_date"] or "")[:10], inv_release=row.release_date,
        method_now=(e["exptl"][0]["method"] if e["exptl"] else ""), inv_method=row.method,
        res_now=(e["rcsb_entry_info"]["resolution_combined"] or [None])[0], inv_res=row.resolution_A,
    ))
df = pd.DataFrame(rows)

# ---- comparisons
def comp_acc(r):
    mine = set(filter(None, (r.my_tnfalpha_accessions + "," + r.my_lta_accessions + "," + r.my_other_species_accessions).split(",")))
    theirs = set(filter(None, r.inv_accessions.split(",")))
    return mine == theirs
df["accessions_agree"] = df.apply(comp_acc, axis=1)
def alpha_expected(r):
    if r.my_tnfalpha_accessions:
        return "yes" if r.inv_is_alpha.startswith("yes") else "MISMATCH"
    if r.my_lta_accessions:
        return "ok(NO)" if r.inv_is_alpha.startswith("NO") else "MISMATCH"
    return "ok(ortholog)" if "ortholog" in r.inv_is_alpha else "MISMATCH"
df["alpha_flag_check"] = df.apply(alpha_expected, axis=1)
df["chains_agree"] = df.apply(lambda r: set(filter(None, r.inv_tnf_chains_auth.split(","))) == set(filter(None, r.my_tnf_chains_auth.split(","))) or (r.inv_tnf_chains_auth == "" and r.my_tnf_chains_auth == ""), axis=1)
df["protomers_agree"] = df.apply(lambda r: str(r.my_n_tnf_protomers_asm1) == str(r.inv_n_tnf_protomers_asm1), axis=1)
df["class_agree"] = df.apply(lambda r: r.my_binder_class == r.inv_binder_class, axis=1)
df["title_agree"] = df.apply(lambda r: r.title_now.strip().lower() == r.inv_title.strip().lower(), axis=1)
df["meta_agree"] = df.apply(lambda r: (r.release_now == r.inv_release) and (str(r.res_now) == str(r.inv_res) or (r.res_now is None and r.inv_res in ("", "nan"))), axis=1)
df.to_csv(f"{v.RES}/inventory_check.tsv", sep="\t", index=False)

summ = dict(
    utc=v.now_utc(), n_rows=len(df),
    accessions_agree=int(df.accessions_agree.sum()), alpha_flag_ok=int((df.alpha_flag_check != "MISMATCH").sum()),
    chains_agree=int(df.chains_agree.sum()), protomers_agree=int(df.protomers_agree.sum()), class_agree=int(df.class_agree.sum()),
    title_agree=int(df.title_agree.sum()), meta_agree=int(df.meta_agree.sum()),
    accessions_disagree=list(df.pdb_id[~df.accessions_agree]), chains_disagree=list(df.pdb_id[~df.chains_agree]),
    protomers_disagree=list(df.pdb_id[~df.protomers_agree]), class_disagree=list(df.pdb_id[~df.class_agree]),
    title_disagree=list(df.pdb_id[~df.title_agree]), meta_disagree=list(df.pdb_id[~df.meta_agree]),
    seq_route_vs_accession_disagree=[],
)
# sequence route vs accession route (TNF-alpha-like entity by identity >= 0.6 must coincide with accession P01375/P06804 entity)
for r in df.itertuples():
    ent_seq = {s.split("(")[0] for s in r.seq_route_tnf_entities.split(",") if s}
    e = entries[r.pdb_id]
    ent_acc = set()
    for p in e["polymer_entities"]:
        ci = p["rcsb_polymer_entity_container_identifiers"]
        if {x["database_accession"] for x in (ci["reference_sequence_identifiers"] or [])} & {"P01375", "P06804"} and p["entity_poly"]["rcsb_sample_sequence_length"] >= 100:
            ent_acc.add(ci["entity_id"])
    if ent_seq != ent_acc:
        summ["seq_route_vs_accession_disagree"].append(dict(pdb=r.pdb_id, by_seq=sorted(ent_seq), by_accession=sorted(ent_acc)))
json.dump(summ, open(f"{v.RES}/inventory_check_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
v.log_cmd("v01_inventory_rcsb.py done")
