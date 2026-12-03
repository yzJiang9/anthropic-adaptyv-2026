#!/usr/bin/env python
"""Step 11: verbatim literature evidence for the complexes report.

Every record below was found by reading the article text (abstract from Europe PMC/PubMed, or full text from the free PMC archive that
10_fetch_literature.py cached); this script re-extracts the exact sentence that contains the `key` substring so the stored quote is
character-exact and the script fails if a quote cannot be found.  Nothing here is paraphrased from memory.
Usage: python 11_literature_evidence.py --cache DIR      (DIR = cache given to 10_fetch_literature.py)
Output: references/complexes/literature_evidence.json
"""
import re, json, os, argparse, datetime, html

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
a = ap.parse_args()
meta = json.load(open(f"{PROJ}/references/complexes/literature_metadata.json"))


def sentences(txt):
    txt = re.sub(r"\s+", " ", txt)
    return re.split(r"(?<=[\.\?\!])\s+(?=[A-Z\(\[])", txt)


def abstract_text(pmid):
    t = meta[pmid].get("abstract") or ""
    t = re.sub(r"<[^>]+>", " ", t)
    return html.unescape(t)


def fulltext(pmid):
    pmc = meta[pmid]["pmcid"]
    return open(os.path.join(a.cache, f"{pmc}.txt"), errors="ignore").read()


def quote(pmid, where, key):
    txt = abstract_text(pmid) if where == "abstract" else fulltext(pmid)
    hits = [s for s in sentences(txt) if key in s]
    if not hits:
        raise SystemExit(f"QUOTE NOT FOUND pmid={pmid} where={where} key={key!r}")
    return hits[0].strip()


# (id, topic, claim_in_my_words, pmid, where, key, evidence_type, numbering_system_used_by_source)
R = [
 # ---- receptor binding: structures
 ("E01", "TNFR1 groove", "TNFR1 ECD binds in the groove between two adjacent ligand subunits; 3 receptors per trimer (lymphotoxin-alpha, NOT TNF-alpha)", "8387891", "abstract", "binds in the groove between two adjacent TNF beta subunits", "crystal structure (TNF-beta/LT-alpha, 1TNR)", "n/a"),
 ("E02", "TNFR2 structure", "TNF-TNFR2 structure at 3.0 A; interfaces of TNFR1 and TNFR2 differ (abstract only; full text not opened)", "21081755", "abstract", "Comparison to the known TNFR1 structure highlighted several differences", "crystal structure (3ALQ), abstract only", "n/a"),
 ("E12", "TNFR2 contact residues (3ALQ)", "TNFR2 CRD2/CRD3 contact residues on TNF: Q21,E23,R31,R32,A33,D143 (one protomer) and S86,Y87,P90 (neighbouring protomer) - secondary citation of 3ALQ in the golimumab paper", "29575262", "full", "have contacts with residues in the AA", "crystal structure 3ALQ (as summarised by Protein Sci 2018)", "mature (TNF chain numbering of PDB 3ALQ)"),
 ("E29a", "TNFR1 groove", "TNF trimer binds three receptors, one at each monomer-monomer interface", "40593711", "full", "The TNFα trimer binds to three receptor molecules", "cryo-EM review statement (Nat Commun 2025)", "n/a"),
 ("E29b", "8ZUI binary cluster", "binary cluster = two TNF-TNFR1 trimers bridged by TNFR1 dimers", "40593711", "full", "In the binary cluster, dimerized TNFR1 receptors bridged", "cryo-EM structure", "n/a"),
 ("E30", "receptor site at trimer base", "1TNF paper: general receptor-interaction site at the base of the trimer (inferred from conservation with lymphotoxin)", "2551905", "abstract", "general site of interaction with the receptor is at the", "crystal structure + sequence conservation (inference)", "mature"),
 # ---- receptor binding: mutagenesis
 ("E03a", "TNFR1/TNFR2 selectivity", "mutations in loop 29-34 and at 86 and 146 preferentially impair TNFR2 (p75); 143-145 mainly affect TNFR1 (p55); Y87 mutation kills both", "8253759", "abstract", "preferentially impaired binding to the 75-kDa TNF receptor", "site-directed mutagenesis + binding competition", "mature"),
 ("E03b", "TNFR1-selective mutant", "R32W-S86T keeps TNFR1 binding, no measurable TNFR2 binding", "8253759", "abstract", "double mutant (R32W-S86T)", "mutagenesis + binding", "mature"),
 ("E03c", "TNFR2-selective mutant", "D143N-A145R abolishes TNFR1 binding, TNFR2 binding reduced only 5-10-fold", "8253759", "abstract", "D143N-A145R", "mutagenesis + binding", "mature"),
 ("E04a", "species specificity of receptor binding", "human TNF binds only mouse TNFR1 (p55) (stated in the introduction, citing ref. 15)", "8380906", "abstract", "human TNF binds only to murine TNF-R55", "binding observations quoted from earlier work (not new data)", "n/a"),
 ("E04b", "species specificity of receptor binding", "human TNF does not bind mouse TNFR2 (p75)", "8380906", "abstract", "As human TNF does not bind to murine TNF-R75", "binding observations quoted from earlier work (not new data)", "n/a"),
 ("E04c", "species specificity of receptor binding", "human and mouse TNF bind almost equally well to the two human receptors", "8380906", "abstract", "human and murine TNF bind almost equally well", "binding observations quoted from earlier work (not new data)", "n/a"),
 ("E05a", "critical regions", "four regions needed for activity: 30-32, 82-89, 115-117, 141-146", "2217144", "abstract", "region I, from position 30 to 32", "mutagenesis (cytotoxicity)", "mature"),
 ("E05b", "critical regions", "region IV (incl. Asp141) is part of the receptor binding site (competition binding)", "2217144", "abstract", "region IV, and at least aspartic acid", "mutagenesis + binding competition", "mature"),
 ("E06a", "receptor-binding surface residues", "Y87, S95, S133, S147 directly involved in receptor binding", "1331108", "abstract", "Mutants of surface residues Tyr87, Ser95, Ser133, and Ser147", "mutagenesis", "mature"),
 ("E06b", "receptor-binding surface residues", "R31, A35, Y87, S95, S147 cluster at intersubunit grooves", "1331108", "abstract", "are clustered at the intersubunit grooves", "mutagenesis + structural inspection", "mature"),
 ("E07", "TNFR1-selective antagonist", "R1antTNF (A84S,V85T,S86T,Y87H,Q88N,T89Q) from phage library of residues 84-89", "18003610", "abstract", "containing mutations A84S", "phage-display mutagenesis + X-ray (2E7A)", "mature"),
 ("E08", "mouse TNF structure", "mouse TNF 1.4 A: loops 30-34 and 144-147 better resolved and important for receptor specificity", "10089307", "abstract", "surface-exposed loops 30-34 and 144-147", "crystal structure (2TNF)", "human-equivalent numbering of the PDB file"),
 # ---- species specificity (receptor side)
 ("E09", "mouse receptors", "mTNFR1 binds mouse and human TNF with similar affinity; mTNFR2 strongly specific for mouse TNF", "1849278", "full", "mTNF-R2 showed strong specificity for recombinant murine TNF-alpha", "binding assay on transfected cells", "n/a"),
 ("E10", "mouse receptors", "weak interaction of human TNF with mouse TNFR2 detectable only with oligomerised ligand", "16547002", "abstract", "weak interactions, such as that of human TNF with mouse TNFR2", "flow-cytometry binding survey", "n/a"),
 ("E11", "species specificity 1986", "hTNF competes 30-fold less effectively than mTNF at mouse L-cell receptors; mTNF ~ hTNF at human HeLa receptors", "3021754", "abstract", "competed 30-fold less effectively than mTNF", "radioligand competition", "n/a"),
 # ---- therapeutic antibodies
 ("E13a", "adalimumab epitope", "adalimumab epitope: discontinuous segments on two adjacent protomers (numbers in the paper text are 1 lower than PDB for several residues)", "23943614", "full", "The Adalimumab epitope on TNFα is composed of a number of discontinuous segments", "crystal structure (3WD5) + mutagenesis", "paper text numbering (differs by -1 from PDB/mature for P19,Q20,T71,H72,K89-N91)"),
 ("E13b", "adalimumab vs receptor", "adalimumab epitope directly overlaps TNFR binding area; infliximab epitope distant from receptor sites", "23943614", "full", "directly overlaps the TNFR binding area", "structure comparison", "n/a"),
 ("E13c", "adalimumab vs TNFR2", "adalimumab epitope extensively overlaps TNFR2 interface; infliximab only partially", "23943614", "full", "extensively overlaps with the TNFα-TNFR2 interface", "structure comparison", "n/a"),
 ("E14a", "infliximab vs receptor residues", "R31, R32, Y87 (crucial for both receptors) are NOT in the infliximab interface", "23504311", "full", "are not involved in the TNFα-infliximab Fab interface", "crystal structure (4G3Y)", "mature"),
 ("E14b", "infliximab buried area", "buried surface 1,977 A^2 of which TNF contributes 1,035 A^2", "23504311", "full", "The total buried surface area between infliximab Fab and TNFα is 1,977", "crystal structure (4G3Y)", "n/a"),
 ("E14c", "infliximab epitope loops", "C-D loop and E-F loop residues dominate the infliximab epitope ('Glu 67' in the text is Gln67 in the structure)", "23504311", "full", "TNFα residues Glu 67", "crystal structure (4G3Y)", "mature"),
 ("E15a", "certolizumab single protomer", "certolizumab epitope is formed by a single protomer", "28124979", "full", "the epitope of certolizumab was composed of only residues from a single protomer", "crystal structure (5WUX) + mutagenesis", "mature"),
 ("E15b", "certolizumab epitope residues", "G24,D45,Q47,T77,I83,V85,S86,Q88,T89,K90,R131,E135,N137,R138,P139,D140", "28124979", "full", "The certolizumab epitope of TNFα consisted of", "crystal structure (5WUX)", "mature"),
 ("E15c", "certolizumab vs receptor", "several certolizumab epitope residues are also used by TNFR", "28124979", "full", "Several residues on the epitope of certolizumab were also involved", "structure comparison", "mature"),
 ("E16a", "golimumab single protomer", "golimumab epitope lies within a single protomer; Fv do not bridge protomers", "29575262", "full", "The epitope important for binding and specificity is located within a single TNFα protomer", "crystal structure (5YOY)", "mature"),
 ("E16b", "golimumab epitope residues", "AA' loop G24; C strand K65,Q67; CD loop S71; EF loop E104,T105,P106,E107,G108,A111; GH loop R138,D140,Y141", "29575262", "full", "The golimumab is bound to a discontinuous epitope", "crystal structure (5YOY)", "mature"),
 ("E16c", "golimumab vs receptor", "golimumab and TNFR2 footprints do not overlap at all; inhibition relies on steric clash", "29575262", "full", "do not overlap at all; however, steric clashes", "structure comparison (residue-level footprint of TNFR2 = polar-contact residues)", "n/a"),
 # ---- nanobodies / VNAR
 ("E17a", "VHH epitopes", "VHH#1 and VHH#2 share the same epitope at the centre of the receptor interaction area; VHH#3 binds a different, partially overlapping epitope", "28824615", "full", "VHH#1 and VHH#2 share the same epitope", "crystal structures (5M2I, 5M2J, 5M2M)", "mature"),
 ("E17b", "VHH3 location", "VHH#3 epitope does not overlap VHH#1/2, lies toward the thinner end of the trimer", "28824615", "full", "VHH#3 binds to a different epitope that does not overlap", "crystal structure (5M2M)", "n/a"),
 ("E17c", "VHH3 single protomer", "each VHH#3 contacts a single TNF monomer", "28824615", "full", "Each VHH#3 molecule contacts only a single TNF monomer", "crystal structure (5M2M)", "n/a"),
 ("E18a", "VNAR C4", "VNAR-C4 binds near the C-terminal end of the trimer, similar to adalimumab and infliximab", "41318641", "full", "VNAR-C4 binds an epitope located near the C-terminal end", "crystal structure (9BN7)", "UniProt numbering used in residue lists of that paper"),
 ("E18b", "VNAR D1", "VNAR-D1 epitope lies in the groove between two protomers and is enveloped by the N-terminal tail of soluble TNF", "41318641", "full", "This epitope is in the groove formed between two adjacent protomers", "crystal structure (9DJW)", "UniProt numbering used in residue lists of that paper"),
 ("E18c", "VNAR vs receptor", "VNAR-D1 overlaps the TNFR1/TNFR2 binding site", "41318641", "full", "VNAR-D1 also overlaps with the TNFR1 and TNFR2 binding site", "structure superposition", "n/a"),
 ("E18d", "VNAR species", "VNAR D1/C4 reported as specific for human TNF-alpha", "41318641", "full", "specific for human TNF-α and possess low or no immunogenicity", "statement citing earlier work", "n/a"),
 # ---- cross-reactivity with mouse TNF
 ("E19a", "VNAR species profile", "VNAR D1/C4 react only with human, dog, cynomolgus TNF-alpha", "30967865", "full", "showed positive reactivity to only human, dog and cynomolgus TNF-α", "ELISA/neutralisation (Ubah 2019 Table 1A)", "n/a"),
 ("E19b", "adalimumab species profile", "Humira binds and neutralises human, dog, cynomolgus and MOUSE TNF-alpha in the authors' assays", "30967865", "full", "Humira® binds and neutralizes human, dog, cynomolgus and mouse TNF-α", "ELISA/L929 neutralisation (Ubah 2019 Table 1A)", "n/a"),
 ("E19c", "other mAbs species profile", "infliximab: human + chimpanzee only; etanercept binds mouse; certolizumab human+cyno; golimumab human,dog,cyno,rabbit (tabulated from EMA reports)", "30967865", "full", "Infliximab binds and neutralizes only human TNF-α and chimpanzee", "secondary: summary of EMA assessment reports (Ubah 2019 Table 1B)", "n/a"),
 ("E20", "golimumab/infliximab species", "golimumab and infliximab have limited species cross-reactivity (human-TNF transgenic mouse used)", "20519961", "full", "Due to their limited species cross-reactivity", "statement in methods/results", "n/a"),
 ("E21", "infliximab mouse TNF", "infliximab did not bind soluble or membrane-bound mouse TNF", "27669117", "full", "did not bind directly to soluble or membrane", "ELISA, flow cytometry, Western", "n/a"),
 ("E22a", "Fab1974 epitope species differences", "5 epitope residues differ in mouse TNF: I83F,T89E,I97V,I136V,R138L", "33495445", "full", "mouse TNF trimer possessed five residues which differed", "crystal structure (7KPB) + sequence comparison", "mature"),
 ("E22b", "Fab1974 mouse affinity", ">10-fold lower affinity of CA1974 for mouse TNF-small-molecule complex than for human/cyno complexes", "33495445", "full", "Over 10-fold lower affinity was observed for antibody binding to mouse TNF", "Biacore (SPR)", "n/a"),
 ("E22c", "Fab1974 groove", "CA1974 Fab epitope spans monomers A and C of human TNF", "33495445", "full", "CA1974 Fab epitope spanning monomers A & C", "crystal structure (7KPB)", "mature"),
 # ---- small molecules / peptides / viral
 ("E23a", "mouse TNF + human TNFR1", "compound-bound mouse TNF with human TNFR1: distorted trimer, two receptors", "33495441", "full", "The crystal structure of compound-bound mouse TNF (mTNF) in complex with humanTNFR1", "crystal structures (7KP7/7KP8)", "n/a"),
 ("E23b", "small-molecule mode conserved", "UCB-4433 binding mode highly conserved between mouse (7KP8) and human (7KP9) TNF", "33495441", "full", "mode of compound binding was highly conserved", "structure comparison", "n/a"),
 ("E24a", "small molecule at centre", "ligand bound at the centre of the TNF trimer", "31857588", "full", "clear electron density for one molecule of UCB- 6876 bound at the centre of the TNF trimer", "crystal structure (6OOY)", "n/a"),
 ("E24b", "small-molecule pocket residues", "hydrophobic pocket formed by Y59(A), Y119(B), L57(B)", "31857588", "full", "hydrophobic pocket, assigned as Site 2", "crystal structure (6OOY)", "mature"),
 ("E25", "SPD304", "single SPD304 molecule displaces a subunit and forms a complex with a TNF dimer", "16284179", "abstract", "displaces a subunit of the trimer", "crystal structure (2AZ5)", "n/a"),
 ("E26", "bicyclic peptide M21", "M21 bound to a TNF dimer at a normally buried trimer-interface epitope overlapping the SPD304 site", "25614525", "abstract", "bound to a hTNFα dimer at a normally buried epitope", "crystal structure (4TWT)", "n/a"),
 ("E27", "alpha-peptide / alpha-beta peptide", "peptide inhibitors bind a monomeric TNF", "35613436", "abstract", "bind to a monomeric form of TNFα", "crystal structures (7TA3/7TA6)", "n/a"),
 ("E28", "poxvirus 2L", "2L binds the shallow groove between adjacent TNF subunits, burying loops D-E and A-A'", "19838188", "full", "Residues from all three 2L domains contribute", "crystal structure (3IT8)", "mature"),
]

recs = []
for (eid, topic, claim, pmid, where, key, etype, numsys) in R:
    q = quote(pmid, where, key)
    m = meta[pmid]
    recs.append(dict(id=eid, topic=topic, claim=claim, pmid=pmid, doi=m["doi"], title=m["title"], journal=m["journal"], year=m["year"],
                     location=("abstract (Europe PMC / PubMed record)" if where == "abstract" else "full text (free PMC archive page " + str(m["pmcid"]) + ")"),
                     verbatim_sentence=q, evidence_type=etype, numbering_used_by_source=numsys,
                     opened_utc=m["fetched_utc"], source_url=(m["europepmc_url"] if where == "abstract" else m.get("fulltext_source"))))

# cross-reactivity tables transcribed from the flattened PMC text of Ubah 2019 (PMID 30967865), checked against the text printed during analysis
tables = {
    "source": "Ubah et al. 2019, Front Immunol 10:526, PMID 30967865, Tables 1A and 1B (free PMC text)",
    "note": "+++ strong, ++ moderate, + very weak, - none; B/N = binding/neutralisation; Table 1A = authors' own data, Table 1B = EMA assessment-report data as tabulated by the authors",
    "Table_1A_B/N": {
        "columns": ["human", "dog", "cynomolgus", "rat", "mouse", "rabbit", "pig", "human TNF-beta"],
        "VNAR D1 & C4": ["+++/+++", "+++/+++", "+++/+++", "-/-", "-/-", "-/-", "-/-", "-/-"],
        "TNF30 (VHH)": ["+++/+++", "+++/+++", "+++/+++", "-/-", "-/-", "-/-", "+/+", "++/-"],
        "Adalimumab (Humira)": ["+++/+++", "+++/+++", "+++/+++", "-/-", "++/++", "-/-", "-/-", "-/-"]},
    "Table_1B_B/N": {
        "columns": ["human", "dog", "cynomolgus", "rat", "mouse", "rabbit", "pig", "human TNF-beta"],
        "Adalimumab": ["+/+", "+/+", "+/+", "-/-", "+/+", "-/-", "-/-", "-/-"],
        "Infliximab": ["+/+", "-/-", "-/-", "-/-", "-/-", "-/-", "-/-", "-/-"],
        "Etanercept": ["+/+", "-/-", "+/+", "n/a", "+/+", "n/a", "n/a", "+/+"],
        "Certolizumab": ["+/+", "-/-", "+/+", "n/a", "n/a", "n/a", "n/a", "n/a"],
        "Golimumab": ["+/+", "+/+", "+/+", "-/-", "-/-", "+/+", "n/a", "-/-"]}}
out = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
           note="quotes are character-exact sentences extracted from the cached article texts; 'where' says whether abstract or full text was read. "
                "Papers whose full text was not available (no PMC copy) are cited at abstract level only.",
           records=recs, cross_reactivity_tables=tables)
json.dump(out, open(f"{PROJ}/references/complexes/literature_evidence.json", "w"), indent=1, ensure_ascii=False)
print(len(recs), "evidence records written")
