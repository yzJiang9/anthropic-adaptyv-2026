#!/usr/bin/env python
"""Step 05: TNF-alpha complex inventory.

Inputs (all fetched from RCSB / UniProt APIs by scripts 01, 01b, 01c, 02b -- see references/complexes/*.json):
  rcsb_search_results.json (UniProt accession search), rcsb_seqsearch_results.json (sequence-homology search),
  rcsb_textsearch_results.json (title/description sweep), rcsb_rich_metadata.json (entries, entities, assemblies), uniprot_accessions.json
Outputs:
  references/complexes/tnf_complex_inventory.tsv       one row per PDB entry (TNF-alpha human P01375 / mouse P06804 + labelled reference rows)
  references/complexes/tnf_complex_entities.tsv        one row per polymer / non-polymer entity of those entries
TNF-alpha identity is decided by UniProt accession of the RCSB entity mapping (never by title).
"""
import os, sys, re, json, csv, datetime, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tnf_lib as L
from complex_config import CONFIG

PROJ = L.PROJ
CX = f"{PROJ}/references/complexes"

ACC_INFO = {
    "P01375": ("TNFA_HUMAN", "human TNF-alpha", "yes (human TNF-alpha, P01375)"),
    "P06804": ("TNFA_MOUSE", "mouse TNF-alpha", "yes (mouse TNF-alpha, P06804)"),
    "P51742": ("TNFA_CANLF", "canine TNF-alpha", "ortholog only (canine TNF-alpha P51742; NOT human/mouse)"),
    "Q1L8A5": ("Q1L8A5_DANRE", "zebrafish tnfa", "ortholog only (zebrafish gene tnfa; UniProt names it 'Lymphotoxin-alpha'; NOT human/mouse)"),
    "P01374": ("TNFB_HUMAN", "human lymphotoxin-alpha (TNF-beta)", "NO (lymphotoxin-alpha = TNF-beta, P01374)"),
}
ADDITIVES = L.ADDITIVES | {"NAG", "NH2", "SO4", "GOL"}

# --- manual, evidence-based annotation (read from titles + RCSB entity tables + papers' titles; checked against coordinates for downloaded entries)
# binder_class vocabulary: apo | receptor_TNFR1 | receptor_TNFR2 | antibody | nanobody | small_molecule | other_binder | TNF-derived_fragment | family_reference
A = {
 # ---- apo / engineered TNF trimers (no binder)
 "1TNF": ("apo", "none", "apo human TNF-alpha trimer (wild-type construct; reference frame)", "SEQRES residue 143 is Leu (official P01375 has Asp143) - see mapping table"),
 "1A8M": ("apo", "none", "apo trimer, R31D mutant", ""),
 "2E7A": ("apo", "none", "apo trimer, TNFR1-selective antagonist mutant (R1antTNF)", ""),
 "2ZJC": ("apo", "none", "apo trimer, TNFR1-selective mutant R1-6", ""),
 "2ZPX": ("apo", "none", "apo trimer, R1antTNF-T8 mutant", ""),
 "2TUN": ("apo", "none", "apo, A84V mutant (hexamer in ASU)", ""),
 "4TSV": ("apo", "none", "apo trimer (mutant, 150 aa)", ""),
 "5TSW": ("apo", "none", "apo trimer (mutant, 150 aa)", ""),
 "5UUI": ("apo", "none", "apo trimer, spin-labelled T77C", ""),
 "6RMJ": ("apo", "none", "NGR-TNF (TNF-alpha fused to NGR peptide; apo trimer)", ""),
 "2TNF": ("apo", "none", "apo MOUSE TNF-alpha trimer (reference frame, mouse)", ""),
 # ---- TNF-derived fragments (no soluble TNF protomer)
 "4Y6O": ("TNF-derived_fragment", "SIRT2 (TNF K20-myristoyl 7-mer peptide substrate)", "SIRT2 with a 7-residue myristoylated TNF-alpha peptide; no TNF protomer", "peptide LPK(myr)TGG maps to P01375 only"),
 "7ASY": ("TNF-derived_fragment", "none (NMR, TNF transmembrane helix in TFE)", "33-aa TM segment, NMR", ""),
 "7AT7": ("TNF-derived_fragment", "none (NMR, S34P TM helix)", "33-aa TM segment, NMR", ""),
 "7ATB": ("TNF-derived_fragment", "none (NMR, AGALLL TM helix)", "33-aa TM segment, NMR", ""),
 "7QLF": ("TNF-derived_fragment", "none (NMR, solnatide / TIP peptide)", "17-aa lectin-like-domain peptide, NMR", ""),
 # ---- receptors
 "3ALQ": ("receptor_TNFR2", "TNFR2 (P20333) extracellular domain", "TNF trimer + 3 TNFR2 (per assembly); TNF is a Lys-reduced mutant", "TNF entity carries K11M,K65S,K90P,K98R,K112N,K128P (entity.pdbx_mutation)"),
 "7KP7": ("receptor_TNFR1", "human TNFR1 (P19438) ECD bound to MOUSE TNF (asymmetric trimer)", "mouse TNF trimer + 3 human TNFR1", "TNF chain is mouse P06804; receptor is human"),
 "7KP8": ("receptor_TNFR1", "human TNFR1 (P19438) ECD (2 copies) + small molecule A7G on MOUSE TNF", "mouse TNF trimer + 2 TNFR1 + ligand A7G", "TNF chain is mouse P06804; not downloaded"),
 "7KPB": ("receptor_TNFR1", "human TNFR1 ECD (2 copies) + Fab1974 + small molecule D84", "human TNF asymmetric trimer + 2 TNFR1 + conformation-selective mouse Fab + D84", "contains three binder classes in one entry"),
 "8ZUI": ("receptor_TNFR1", "human TNFR1 ECD (cryo-EM, 'binary cluster' of two TNF trimers)", "2 TNF trimers + 6 TNFR1", ""),
 # ---- antibodies
 "4G3Y": ("antibody", "infliximab Fab", "TNF trimer + 3 Fab (assembly 1)", ""),
 "3WD5": ("antibody", "adalimumab Fab", "ASU = 1 TNF + 1 Fab; trimer + 3 Fab by crystal symmetry", "RCSB assembly 1 does not contain the trimer"),
 "5WUX": ("antibody", "certolizumab Fab", "TNF trimer + 3 Fab (all in ASU)", "RCSB assemblies split into 1:1 pairs; trimer is the ASU"),
 "5YOY": ("antibody", "golimumab Fv (VH+VL)", "TNF trimer + 3 Fv per assembly", "construct length 173 aa incl. extension; 2 assemblies in ASU"),
 # ---- nanobodies / single domains
 "5M2I": ("nanobody", "llama VHH1", "TNF trimer + 3 VHH per assembly", ""),
 "5M2J": ("nanobody", "VHH2 (humanised VHH; PDB entity text 'Anti-(ED-B) scFV' is a mis-annotation)", "ASU = 1 TNF + 1 VHH; trimer by crystal symmetry", "entity 2 sequence has the TNF30-type CDR3 SPSGFNRG (as in 8Z8M); description 'Anti-(ED-B) scFV, Homo sapiens' does not match title 'Llama VHH2'"),
 "5M2M": ("nanobody", "llama VHH3", "TNF trimer + 3 VHH per assembly", ""),
 "8Z8M": ("nanobody", "TNF30 VHH domain of ozoralizumab (humanised)", "TNF trimer + 3 VHH per assembly", ""),
 "21TW": ("nanobody", "ozoralizumab-derived TNF30 construct (cryo-EM)", "TNF trimer + 1 chain carrying two TNF30 domains (per entity text)", "not downloaded"),
 "21TV": ("nanobody", "ozoralizumab + human serum albumin (cryo-EM)", "TNF trimer + ozoralizumab + HSA", "not downloaded"),
 "9BN7": ("nanobody", "shark VNAR C4", "TNF trimer + 3 VNAR", ""),
 "9DJW": ("nanobody", "shark VNAR D1 (60-mer cryo/X-ray assembly)", "10 TNF trimers + 30 VNAR in ASU", "not downloaded"),
 # ---- other engineered / viral binders
 "3L9J": ("other_binder", "tetranectin-derived CTLD TNF antagonist (P05452 scaffold)", "ASU = 1 TNF + 1 binder; trimer by crystal symmetry", "TNF chain T; binder chain C"),
 "3IT8": ("other_binder", "Yaba-like disease virus 2L protein (viral TNF decoy)", "2 TNF trimers + 6 2L per ASU", ""),
 "4TWT": ("other_binder", "bicyclic peptide M21 (TMB-cyclised)", "TNF DIMER + 1 bicyclic peptide per assembly", "binds a TNF dimer, not a trimer"),
 "7TA3": ("other_binder", "alpha-peptide-3 (foldamer)", "TNF MONOMER + 1 peptide per assembly (trimer-to-monomer disruption)", ""),
 "7TA6": ("other_binder", "alpha/beta-peptide-1 (foldamer)", "TNF MONOMER + peptide (8 assemblies)", "not downloaded"),
 # ---- small molecules
 "2AZ5": ("small_molecule", "SPD304 (CCD 307)", "TNF dimers bridged by ligand in ASU (4 chains, 2 ligands)", ""),
 "5MU8": ("small_molecule", "JNJ525 (CCD JNI)", "48 TNF chains in ASU; ligand-bound dimers (24 PISA dimers)", ""),
 "6OOY": ("small_molecule", "benzimidazole A7M (UCB series)", "asymmetric trimer + 1 ligand", "not downloaded"),
 "6OOZ": ("small_molecule", "benzimidazole A6Y (UCB series)", "asymmetric trimer + 1 ligand", ""),
 "6OP0": ("small_molecule", "A7A (UCB series)", "asymmetric trimer + 1 ligand", "not downloaded"),
 "6X81": ("small_molecule", "isoquinoline compound 2 (UTJ)", "trimer + ligand (2 trimers in ASU)", "not downloaded"),
 "6X82": ("small_molecule", "isoquinoline compound 4 (UTM)", "trimer + ligand (2 trimers in ASU)", ""),
 "6X83": ("small_molecule", "fragment compound 6 (UTS, 1-benzylbenzimidazole)", "trimer + ligand", "not downloaded"),
 "6X85": ("small_molecule", "indolinone compound 9 (UTV)", "trimer + ligand", "not downloaded"),
 "6X86": ("small_molecule", "indolinone compound 11 (UTY)", "trimer + ligand", "not downloaded"),
 "7JRA": ("small_molecule", "quinoline VGY", "asymmetric trimer + 1 ligand", ""),
 "7KP9": ("small_molecule", "A7G (UCB series) on human TNF", "asymmetric trimer + ligand", "not downloaded"),
 "7KPA": ("small_molecule", "D84 (UCB series) on human TNF", "asymmetric trimer + ligand", "not downloaded"),
 "9OJO": ("small_molecule", "compound 1 (A1CB1)", "asymmetric trimer + ligand", ""),
 "9OJS": ("small_molecule", "compound 4 (A1CB0)", "trimer + ligand", "not downloaded"),
 "9OJY": ("small_molecule", "compound 3 (A1CBZ)", "trimer + ligand", "not downloaded"),
 "9OK6": ("small_molecule", "compound 19 (A1CCE)", "trimer + ligand", "not downloaded"),
 # ---- reference rows (NOT TNF-alpha human/mouse)
 "1TNR": ("family_reference", "TNFR1 (P19438) + LYMPHOTOXIN-ALPHA (TNF-beta, P01374)", "TNF-family reference ONLY: receptor-ligand complex of lymphotoxin-alpha, NOT TNF-alpha", "keep as labelled TNF-family reference"),
 "4MXV": ("family_reference", "anti-lymphotoxin-alpha Fab + lymphotoxin-alpha", "TNF-family reference ONLY (lymphotoxin-alpha)", ""),
 "4MXW": ("family_reference", "LTa1b2 + LTbR + anti-LTa Fab", "TNF-family reference ONLY (lymphotoxin-alpha/beta)", ""),
 "8KB6": ("apo", "none", "canine TNF-alpha monomer (ortholog)", "UniProt P51742 (canine), not human/mouse"),
 "9JEC": ("nanobody", "nanobody TNF30K on CANINE TNF-alpha (cryo-EM)", "canine TNF trimer + 3 nanobody", "UniProt P51742 (canine), not human/mouse"),
 "7DOV": ("apo", "none", "zebrafish tnfa trimer (UniProt Q1L8A5)", "UniProt names it Lymphotoxin-alpha; not human/mouse"),
}

def parse_opers(expr):
    groups = re.findall(r"\(([^)]*)\)", expr) or [expr]
    n = 1
    for g in groups:
        c = 0
        for tok in g.split(","):
            tok = tok.strip()
            m = re.fullmatch(r"(\d+)-(\d+)", tok)
            c += (int(m.group(2)) - int(m.group(1)) + 1) if m else 1
        n *= c
    return n


def diff_vs_official(seq, species):
    ref = L.HUMAN_OFFICIAL if species == "human" else L.MOUSE_OFFICIAL
    mp, score = L.aligned_index_map(ref, seq)
    diffs = []
    for qi, ti in sorted(mp.items()):
        if seq[qi] != ref[ti]:
            diffs.append(f"{ref[ti]}{ti + 1}{seq[qi]}")
    covered = sorted(mp.values())
    nterm = (covered[0] if covered else 0)           # official residues 1..nterm missing at N-term
    cterm = len(ref) - 1 - (covered[-1] if covered else 0)
    ext_n = (min(mp) if mp else 0); ext_c = len(seq) - 1 - (max(mp) if mp else 0)
    return diffs, nterm, cterm, ext_n, ext_c


def main():
    rich = {e["rcsb_id"]: e for e in json.load(open(f"{CX}/rcsb_rich_metadata.json"))["entries"]}
    uni = json.load(open(f"{CX}/uniprot_accessions.json"))["uniprot"]
    srch = json.load(open(f"{CX}/rcsb_search_results.json"))
    seqs = json.load(open(f"{CX}/rcsb_seqsearch_results.json"))
    ana = {}
    ana_path = f"{PROJ}/references/epitope_sets/binder_instance_summary.tsv"
    if os.path.exists(ana_path):
        import pandas as pd
        d = pd.read_csv(ana_path, sep="\t", keep_default_na=False)
        for pid, g in d.groupby("pdb_id"):
            ana[pid] = sorted(set(g["tnf_group_size"].astype(int)))
    rows, ent_rows = [], []
    for pid in sorted(rich):
        e = rich[pid]
        ei = e["rcsb_entry_info"]; cit = e["rcsb_primary_citation"] or {}
        acc_hits = set()
        tnf_asym, tnf_auth, tnf_ent, tnf_len = set(), [], [], []
        frag_chains = []                       # TNF-mapped entities shorter than 100 aa are fragments, not soluble TNF protomers
        other_polys, ent_summ = [], []
        tnf_accs = set()
        for p in e["polymer_entities"]:
            ci = p["rcsb_polymer_entity_container_identifiers"]
            accs = [r["database_accession"] for r in (ci["reference_sequence_identifiers"] or []) if r["database_name"] == "UniProt"]
            org = ",".join(sorted({o["ncbi_scientific_name"] for o in (p["rcsb_entity_source_organism"] or []) if o["ncbi_scientific_name"]}))
            desc = p["rcsb_polymer_entity"]["pdbx_description"]
            seq = p["entity_poly"]["pdbx_seq_one_letter_code_can"]
            is_tnf = any(a in ACC_INFO for a in accs)
            ent_summ.append(f"E{ci['entity_id']}:{desc}[{'/'.join(accs) if accs else 'no UniProt'};{org};auth={','.join(ci['auth_asym_ids'])};len={len(seq)}]")
            tnf_class = "none"
            diffs = ""
            if is_tnf:
                a = next(a for a in accs if a in ACC_INFO)
                tnf_accs.add(a)
                if len(seq) >= 100:
                    tnf_asym |= set(ci["asym_ids"]); tnf_auth += ci["auth_asym_ids"]; tnf_ent.append(ci["entity_id"]); tnf_len.append(len(seq))
                else:
                    frag_chains += ci["auth_asym_ids"]
                tnf_class = ACC_INFO[a][2] + ("" if len(seq) >= 100 else f" -- FRAGMENT only ({len(seq)} aa), not a TNF protomer")
                if a in ("P01375", "P06804") and len(seq) > 50:
                    sp = "human" if a == "P01375" else "mouse"
                    df, nt, ct, en, ec = diff_vs_official(seq, sp)
                    diffs = f"diffs_vs_official[{','.join(df) if df else 'none'}];official_residues_missing_Nterm={nt};Cterm={ct};extra_Nterm={en};extra_Cterm={ec}"
            else:
                other_polys.append(f"{desc} ({'/'.join(accs) if accs else 'no UniProt'}; {org}; auth {','.join(ci['auth_asym_ids'])})")
            ent_rows.append(dict(pdb_id=pid, entity_id=ci["entity_id"], entity_type="polymer", description=desc, uniprot=";".join(accs),
                                 organism=org, auth_chains=",".join(ci["auth_asym_ids"]), label_asym_ids=",".join(ci["asym_ids"]),
                                 length=len(seq), is_TNF_alpha_by_accession=tnf_class, sequence_comparison_to_official=diffs))
        ligs = []
        for n in (e["nonpolymer_entities"] or []):
            cid = n["nonpolymer_comp"]["chem_comp"]["id"]; nm = n["nonpolymer_comp"]["chem_comp"]["name"]
            ci = n["rcsb_nonpolymer_entity_container_identifiers"]
            ent_rows.append(dict(pdb_id=pid, entity_id=n["rcsb_id"].split("_")[-1], entity_type="non-polymer", description=f"{cid} {nm}",
                                 uniprot="", organism="", auth_chains=",".join(ci["auth_asym_ids"] or []), label_asym_ids=",".join(ci["asym_ids"] or []),
                                 length="", is_TNF_alpha_by_accession="", sequence_comparison_to_official=""))
            if cid not in ADDITIVES:
                ligs.append(f"{cid} ({nm[:45]})")
        # assemblies
        a1 = next((a for a in e["assemblies"] if a["rcsb_assembly_container_identifiers"]["assembly_id"] == "1"), None)
        n_asm1 = ""
        osd = ""
        if a1:
            n = 0
            for g in a1["pdbx_struct_assembly_gen"]:
                k = len(set(g["asym_id_list"]) & tnf_asym)
                n += k * parse_opers(g["oper_expression"])
            n_asm1 = n
            sy = (a1["rcsb_struct_symmetry"] or [{}])[0]
            osd = f"{a1['pdbx_struct_assembly']['oligomeric_details']}; {sy.get('oligomeric_state','')} {sy.get('symbol','')}; details={a1['pdbx_struct_assembly']['details']}"
        # scope
        if "P01375" in tnf_accs:
            scope = "TNF-alpha human (P01375)"
        elif "P06804" in tnf_accs:
            scope = "TNF-alpha mouse (P06804)"
        elif tnf_accs & {"P51742", "Q1L8A5"}:
            scope = "TNF-alpha ortholog other species (reference only)"
        elif "P01374" in tnf_accs:
            scope = "TNF-family non-alpha: lymphotoxin-alpha (reference only)"
        else:
            scope = "??"
        tnf_is_alpha = "; ".join(sorted({ACC_INFO[a][2] for a in tnf_accs})) or "n/a"
        bcls, bname, state, note = A.get(pid, ("??", "??", "??", ""))
        # bound partners: non-TNF polymers + ligands
        partners = "; ".join(other_polys + ([f"ligand: {', '.join(ligs)}"] if ligs else [])) or "none"
        in_ana = pid in CONFIG
        dl = os.path.exists(f"{L.RAW}/{pid}.cif")
        rows.append(dict(
            pdb_id=pid, inventory_scope=scope, title=e["struct"]["title"], method=ei["experimental_method"],
            resolution_A=(round(ei["resolution_combined"][0], 3) if ei["resolution_combined"] else ""),
            release_date=e["rcsb_accession_info"]["initial_release_date"][:10],
            tnf_uniprot_accessions=";".join(sorted(tnf_accs)), tnf_is_alpha_by_UniProt=tnf_is_alpha,
            tnf_entity_ids=",".join(tnf_ent), tnf_auth_chains=",".join(tnf_auth), n_tnf_chains_asu=len(tnf_auth),
            tnf_fragment_chains_not_protomers=",".join(frag_chains),
            tnf_construct_length_aa=",".join(sorted({str(x) for x in tnf_len})),
            n_tnf_protomers_assembly1=n_asm1, assembly1_description=osd, n_assemblies=ei["assembly_count"],
            tnf_protomer_groups_in_my_analysis=(",".join(map(str, ana[pid])) if pid in ana else ""),
            bound_partners=partners, binder_class=bcls, binder_name=bname, complex_state=state,
            n_polymer_entities=ei["polymer_entity_count"],
            entities=" | ".join(ent_summ),
            primary_citation_pmid=cit.get("pdbx_database_id_PubMed") or "", primary_citation_doi=cit.get("pdbx_database_id_DOI") or "",
            primary_citation_title=(cit.get("title") or "")[:140],
            raw_file_downloaded=("yes" if dl else "no"), in_epitope_analysis=("yes" if in_ana else "no"), notes=note))
    cols = list(rows[0].keys())
    with open(f"{CX}/tnf_complex_inventory.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader(); w.writerows(rows)
    ecols = list(ent_rows[0].keys())
    with open(f"{CX}/tnf_complex_entities.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ecols, delimiter="\t")
        w.writeheader(); w.writerows(ent_rows)
    print(len(rows), "entries;", len(ent_rows), "entity rows")
    miss = [r["pdb_id"] for r in rows if r["binder_class"] == "??"]
    print("entries without manual annotation:", miss)
    # consistency checks against the search results
    expected = set(srch["human_TNF_P01375"]) | set(srch["mouse_TNF_P06804"])
    have = {r["pdb_id"] for r in rows if r["tnf_uniprot_accessions"] in ("P01375", "P06804") or "P01375" in r["tnf_uniprot_accessions"] or "P06804" in r["tnf_uniprot_accessions"]}
    print("search-hit entries not in inventory:", sorted(expected - have), "; inventory TNF-alpha entries not in search:", sorted(have - expected))
    print("sequence-search entries not in inventory:", sorted(set(seqs["entries"]) - {r['pdb_id'] for r in rows}))


if __name__ == "__main__":
    main()
