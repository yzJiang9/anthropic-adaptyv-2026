#!/usr/bin/env python
"""Step 12: functional-epitope tables.

Keeps the two evidence streams strictly separate:
  structure-derived : receptor / antibody / nanobody / small-molecule footprints computed from PDB complexes (steps 06-07)
  literature-derived: residue statements from papers whose text/abstract was opened (literature_evidence.json, step 11)
No surface patch computed by this project is used here.  All positions are HUMAN MATURE numbering (1 = V77 of P01375; UniProt = mature + 76).

Outputs (references/epitope_sets/):
  functional_epitope_residues_human_mature.tsv   one row per position (all 157), receptor consensus + other binder counts + literature flags
  epitope_sets.json                              named residue sets with provenance (machine readable)
  binder_mouse_crossreactivity_evidence.tsv      per binder: mouse-TNF binding evidence that was actually found (else 'no data')
"""
import os, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import tnf_lib as L

PROJ = L.PROJ
EP = f"{PROJ}/references/epitope_sets"
ev = {r["id"]: r for r in json.load(open(f"{PROJ}/references/complexes/literature_evidence.json"))["records"]}

core = pd.read_csv(f"{EP}/epitope_matrix_by_binder_core.tsv", sep="\t", keep_default_na=False)
anyp = pd.read_csv(f"{EP}/epitope_matrix_by_binder_any.tsv", sep="\t", keep_default_na=False)
cls = pd.read_csv(f"{EP}/epitope_matrix_by_class.tsv", sep="\t", keep_default_na=False)
rows = pd.read_csv(f"{EP}/epitope_residues_by_complex.tsv", sep="\t", keep_default_na=False)
sites = pd.read_csv(f"{EP}/binder_sites.tsv", sep="\t", keep_default_na=False).drop_duplicates("group_key")
gcls = dict(zip(sites.group_key, sites.binder_class))
agg = dict(zip(sites.group_key, sites.counted_in_class_aggregates))
pos = core["human_mature_position"].astype(int).tolist()
res1 = dict(zip(core["human_mature_position"].astype(int), core["human_residue"]))
mouse_res = dict(zip(cls["human_mature_position"].astype(int), cls["mouse_residue_aligned"]))
ident = dict(zip(cls["human_mature_position"].astype(int), cls["human_mouse_identical"].astype(int)))
groups = [c for c in core.columns if c not in ("human_mature_position", "human_residue")]


def grp_by(prefixes=(), cl=None, only_agg=True):
    out = []
    for g in groups:
        if cl is not None and gcls[g] != cl:
            continue
        if only_agg and not agg[g]:
            continue
        if prefixes and not g.startswith(prefixes):
            continue
        out.append(g)
    return out


def present(g, p, thr=0.5):
    return float(core.loc[core.human_mature_position == p, g].iloc[0]) >= thr


R2 = grp_by(cl="receptor_TNFR2")
R1 = grp_by(cl="receptor_TNFR1")
AB = grp_by(cl="antibody"); NB = grp_by(cl="nanobody"); SM = grp_by(cl="small_molecule"); OT = grp_by(cl="other_binder")
SUPP = [g for g in groups if "(supplementary)" in g]

# receptor groove side: which protomer face (R/L in the canonical groove frame) carries the contact (core rows of receptor binders)
rec_rows = rows[(rows.binder_class == "receptor") & (rows.epitope_class == "both") & (rows.tnf_mature_position != "")]
side = collections.defaultdict(set)
for r in rec_rows.itertuples():
    if r.groove_side in ("R", "L"):
        side[int(r.tnf_mature_position)].add(r.groove_side)

# ---- literature flags (only statements verified in literature_evidence.json; ids point to the verbatim sentence)
LIT = collections.defaultdict(list)
def add(positions, eid, phrase):
    assert eid in ev, eid
    for p in positions:
        LIT[p].append(f"{eid}:{phrase}")
rng = lambda a, b: list(range(a, b + 1))
add(rng(29, 34), "E03a", "loop 29-34 mutations preferentially impair TNFR2 (mutagenesis, PMID 8253759)")
add(rng(30, 32), "E05a", "region I 30-32 needed for activity (mutagenesis, PMID 2217144)")
add(rng(30, 34), "E08", "loop 30-34 important for receptor specificity (mouse TNF structure paper, PMID 10089307)")
add([31, 35], "E06b", "R31/A35 at intersubunit groove (mutagenesis, PMID 1331108)")
add([21, 23, 31, 32, 33, 143], "E12", "TNFR2 contact residue, one protomer (3ALQ as summarised in PMID 29575262)")
add([86, 87, 90], "E12", "TNFR2 contact residue, neighbouring protomer (3ALQ as summarised in PMID 29575262)")
add([32], "E03b", "R32W (with S86T) = TNFR1-selective, no TNFR2 binding (mutagenesis, PMID 8253759)")
add([86], "E03b", "S86T (with R32W) = TNFR1-selective (mutagenesis, PMID 8253759)")
add([86], "E03a", "position 86 mutations preferentially impair TNFR2 (PMID 8253759)")
add([87], "E03a", "Y87 mutation: dramatic loss of binding to both receptors (PMID 8253759)")
add([87, 95, 133, 147], "E06a", "Y87/S95/S133/S147 directly involved in receptor binding (mutagenesis, PMID 1331108)")
add([87, 95, 147], "E06b", "clustered at intersubunit grooves (PMID 1331108)")
add(rng(82, 89), "E05a", "region II 82-89 needed for activity (PMID 2217144)")
add(rng(84, 89), "E07", "residues 84-89 replaced in TNFR1-selective antagonist R1antTNF (PMID 18003610)")
add(rng(115, 117), "E05a", "region III 115-117 needed for activity (PMID 2217144)")
add(rng(141, 146), "E05a", "region IV 141-146 needed for activity (PMID 2217144)")
add([141], "E05b", "Asp141 part of receptor binding site (binding competition, PMID 2217144)")
add(rng(143, 145), "E03a", "143-145 mutations mainly affect TNFR1 (PMID 8253759)")
add([143, 145], "E03c", "D143N-A145R = TNFR2-selective, no TNFR1 binding (PMID 8253759)")
add([146], "E03a", "146 mutations preferentially impair TNFR2 (PMID 8253759)")
add(rng(144, 147), "E08", "loop 144-147 important for receptor specificity (PMID 10089307)")

# engineered / non-human residues sitting at receptor-footprint positions of the structures used (caveat column)
cav = collections.defaultdict(set)
for r in rec_rows.itertuples():
    p = int(r.tnf_mature_position)
    if r.tnf_species == "mouse":
        if r.observed_residue_1letter != L.HUMAN_OFFICIAL[p - 1]:
            cav[p].add(f"{r.pdb_id}(mouse TNF):{L.HUMAN_OFFICIAL[p-1]}{p}{r.observed_residue_1letter}")
    elif int(r.differs_from_official) == 1:
        cav[p].add(f"{r.pdb_id}(human TNF, {'declared engineered' if int(r.declared_engineered) else 'sequence difference'}):{r.official_residue}{p}{r.observed_residue_1letter}")

rec_any = [p for p in pos if any(present(g, p) for g in R2 + R1)]
out = []
for p in pos:
    r2 = [present(g, p) for g in R2]
    r1 = [present(g, p) for g in R1]
    n_r1 = sum(r1)
    r2_any = any(r2)
    if r2_any and n_r1 >= 2:
        cat = "both_receptors_consensus"
    elif r2_any:
        cat = "TNFR2_structure_only"
    elif n_r1 >= 2:
        cat = "TNFR1_consensus_only"
    elif n_r1 == 1:
        cat = "TNFR1_single_structure"
    else:
        cat = ""
    lit = LIT.get(p, [])
    struct_rec = cat != ""
    tier = ("A: receptor footprint in TNFR2 and >=2/3 TNFR1 structures" if cat == "both_receptors_consensus" else
            "B: receptor footprint in one receptor type / single structure" if struct_rec else
            ("C: literature-only (no receptor core contact in the analysed structures)" if lit else ""))
    out.append(dict(
        human_mature_position=p, uniprot_position=p + 76, human_residue=res1[p],
        mouse_aligned_residue=mouse_res[p], human_mouse_identical=ident[p],
        receptor_category=cat, receptor_side_R_L=("/".join(sorted(side[p])) if p in side else ""),
        n_TNFR2_structures_core=f"{sum(r2)}/{len(R2)}", n_TNFR1_structures_core=f"{n_r1}/{len(R1)}",
        n_antibody_groups_core=f"{sum(present(g, p) for g in AB)}/{len(AB)}", n_nanobody_groups_core=f"{sum(present(g, p) for g in NB)}/{len(NB)}",
        n_small_molecule_groups_core=f"{sum(present(g, p) for g in SM)}/{len(SM)}", n_other_binder_groups_core=f"{sum(present(g, p) for g in OT)}/{len(OT)}",
        supplementary_groups_core=";".join(g.split(":")[0] for g in SUPP if present(g, p)),
        n_classes_core_of4=int(cls.loc[cls.human_mature_position == p, "n_classes_core_of4"].iloc[0]),
        engineered_or_nonhuman_residue_in_receptor_structures=" ; ".join(sorted(cav.get(p, []))),
        literature_evidence_ids_and_statements=" | ".join(lit), functional_tier=tier,
        evidence_streams=("structure+literature" if (struct_rec and lit) else "structure only" if struct_rec else "literature only" if lit else "")))
df = pd.DataFrame(out)
df.to_csv(f"{EP}/functional_epitope_residues_human_mature.tsv", sep="\t", index=False)

# ---- named sets (machine readable)
def setof(groups_, thr=0.5, min_groups=1):
    c = collections.Counter()
    for g in groups_:
        for p in pos:
            if present(g, p, thr):
                c[p] += 1
    return sorted(p for p, n in c.items() if n >= min_groups)

sets = {
    "_meta": dict(numbering="human mature (1 = V77 of UniProt P01375); UniProt = mature + 76", core_definition="heavy-atom contact <= 4.5 A AND dSASA >= 1 A^2 (probe 1.4 A) on any protomer, present in >= 50 % of the copies of the entry",
                  created="scripts/epitopes/12_functional_epitope_sets.py", streams="structure-derived footprints from PDB complexes; literature statements listed separately in literature_evidence.json"),
    "receptor_TNFR2_3ALQ": setof(R2),
    "receptor_TNFR1_union_of_3_structures": setof(R1),
    "receptor_TNFR1_consensus_ge2_of_3": setof(R1, min_groups=2),
    "receptor_both_consensus": sorted(set(setof(R2)) & set(setof(R1, min_groups=2))),
    "receptor_union_any": sorted(set(setof(R2)) | set(setof(R1))),
    "small_molecule_central_pocket_ge4_of_7": setof(SM, min_groups=4),
    "small_molecule_union": setof(SM),
}
for g in groups:
    sets[f"binder::{g}"] = setof([g])
sets["adalimumab_x_receptor_union_shared"] = sorted(set(sets[[k for k in sets if k.startswith("binder::3WD5")][0]]) & set(sets["receptor_union_any"]))
json.dump(sets, open(f"{EP}/epitope_sets.json", "w"), indent=1)

# ---- mouse cross-reactivity evidence (only what was actually found in opened sources)
X = [
 ("infliximab Fab (4G3Y)", "NO", "no binding to soluble or membrane mouse TNF (ELISA, flow cytometry, Western); EMA-summary: human (+chimpanzee) only", "E21;E19c;E20", "binding assays; secondary EMA summary", ""),
 ("adalimumab Fab (3WD5)", "YES (moderate; weaker than human)", "binds and neutralises mouse TNF in the authors' ELISA/L929 assays; EMA-summary table also lists mouse +/+", "E19b;E19c", "ELISA + L929 neutralisation (one lab); secondary EMA table", "single report + secondary table; no residue-level explanation; contrasts with the common assumption of human-only binding"),
 ("certolizumab Fab (5WUX)", "NO DATA for mouse", "EMA-summary: human and cynomolgus +/+, dog -/-, mouse n/a", "E19c", "secondary EMA table", "unverified for mouse"),
 ("golimumab Fv (5YOY)", "NO", "EMA-summary: mouse -/- (human, dog, cynomolgus, rabbit +/+); 'limited species cross-reactivity' stated in the golimumab characterisation paper", "E19c;E20", "secondary EMA table; statement", ""),
 ("Fab1974 / CA1974 (7KPB)", "WEAK, only for compound-stabilised TNF", ">10-fold lower affinity for mouse TNF-small-molecule complex than for human/cyno complexes; five epitope residues differ in mouse (I83F, T89E, I97V, I136V, R138L)", "E22a;E22b", "Biacore + structure/sequence comparison", "binds the small-molecule-distorted trimer, not apo TNF; reduced affinity attributed to the five differences by the authors (inference, not mutagenesis)"),
 ("VHH1/VHH2/VHH3 (5M2I/5M2J/5M2M)", "NO DATA", "assays used human TNF (mouse L929 cells with human cytokine; human-TNF transgenic mice); no mouse TNF binding reported in the opened text", "E17a", "-", "unverified"),
 ("TNF30 VHH (8Z8M)", "NO", "no binding/neutralisation of mouse TNF (human, dog, cynomolgus +++, pig +/+ very weak)", "E19b (Table 1A)", "ELISA + L929 neutralisation", ""),
 ("VNAR C4 (9BN7) and D1 (9DJW)", "NO", "no mouse reactivity (only human, dog, cynomolgus); described as specific for human TNF-alpha", "E19a;E18d", "ELISA + neutralisation", ""),
 ("tetranectin CTLD (3L9J), poxvirus 2L (3IT8), M21 (4TWT), alpha-peptides (7TA3/7TA6)", "NO DATA", "no mouse-TNF statement in the opened texts", "-", "-", "unverified"),
 ("SPD304 (2AZ5), JNJ525 (5MU8)", "NO DATA", "not examined in the opened sources", "-", "-", "unverified"),
 ("UCB small molecules (6OOZ/7KP9/7KPA/7KP8)", "STRUCTURAL ONLY", "UCB-4433 binding mode highly conserved between human (7KP9) and mouse (7KP8) TNF complexes", "E23b", "structure comparison", "no functional mouse-TNF inhibition data cited here"),
 ("human TNFR1 (7KPB/8ZUI/7KP7)", "YES (receptor binds mouse TNF)", "human and murine TNF bind almost equally well to the two human receptors; 7KP7 = mouse TNF with human TNFR1", "E04c;E23a", "binding statement + crystal structure", ""),
 ("human TNFR2 (3ALQ)", "YES (human receptor)", "human and murine TNF bind almost equally well to both human receptors; (mouse TNFR2 binds human TNF only weakly: E04b, E09, E10)", "E04c;E04b;E09;E10", "binding assays", ""),
]
cr = pd.DataFrame(X, columns=["binder", "mouse_TNF_binding", "evidence_found", "evidence_ids", "evidence_type", "caveat"])
cr["verbatim_sentences"] = [" || ".join(ev[i.strip()]["verbatim_sentence"][:260] for i in e.replace("(Table 1A)", "").split(";") if i.strip() in ev) for e in cr.evidence_ids.str.replace(" ", "")]
cr["pmids"] = [";".join(sorted({ev[i.strip()]["pmid"] for i in e.replace("(Table 1A)", "").split(";") if i.strip() in ev})) for e in cr.evidence_ids.str.replace(" ", "")]
cr.to_csv(f"{EP}/binder_mouse_crossreactivity_evidence.tsv", sep="\t", index=False)

print("receptor consensus counts:", df.receptor_category.value_counts().to_dict())
print("tier counts:", df.functional_tier.value_counts().to_dict())
print("both_receptors_consensus:", " ".join(f"{r.human_residue}{r.human_mature_position}" for r in df[df.receptor_category == 'both_receptors_consensus'].itertuples()))
print("TNFR1_consensus_only:", " ".join(f"{r.human_residue}{r.human_mature_position}" for r in df[df.receptor_category == 'TNFR1_consensus_only'].itertuples()))
print("TNFR2_only:", " ".join(f"{r.human_residue}{r.human_mature_position}" for r in df[df.receptor_category == 'TNFR2_structure_only'].itertuples()))
print("TNFR1_single:", " ".join(f"{r.human_residue}{r.human_mature_position}" for r in df[df.receptor_category == 'TNFR1_single_structure'].itertuples()))
print("literature-only:", " ".join(f"{r.human_residue}{r.human_mature_position}" for r in df[df.functional_tier.str.startswith('C')].itertuples()))
print("receptor union: n=", len(sets["receptor_union_any"]), " identical in mouse:", sum(ident[p] for p in sets["receptor_union_any"]))
print("receptor union non-identical:", " ".join(f"{res1[p]}{p}>{mouse_res[p]}" for p in sets["receptor_union_any"] if not ident[p]))
