"""Per-entry configuration for the TNF complex / epitope analysis (agent 'complexes').

Everything here is a *decision made by reading the RCSB entity table and the coordinate files* (see
references/complexes/rcsb_rich_metadata.json and scripts/epitopes/05_build_inventory.py); nothing is guessed from titles.
Chain ids are AUTHOR chain ids (auth_asym_id) as used by gemmi.

mode:
  'assembly'  - build every listed PDB biological assembly (_pdbx_struct_assembly_gen) as one complex instance each
  'asu'       - use the asymmetric unit as it is (the ASU already holds the complete TNF trimer + binders)
  'crystal'   - ASU holds ONE TNF protomer (+binder); the trimer is rebuilt from crystal-symmetry operators
                (validated against 4G3Y assembly 1: identical coordinates)
binders: list of specs
  poly   : chains = auth chain ids forming ONE binder unit (e.g. a Fab heavy+light pair)   (instances = one per symmetry copy)
  ligand : resname = CCD id of a small-molecule ligand (each residue instance = one binder unit)
cls (binder_class used in outputs): receptor | antibody | nanobody | small_molecule | other_binder
"""

CONFIG = {
    # ---------------------------------------------------------------- receptors / TNF-receptor complexes
    "3ALQ": dict(species="human", mode="assembly", assemblies=["1", "2"],
                 binders=[dict(kind="poly", chains=[c], cls="receptor", sub="TNFR2", name="TNFR2 (P20333) ECD")
                          for c in "RSTUVW"],
                 note="TNF here is a Lys-reduced engineered mutant (K11M,K65S,K90P,K98R,K112N,K128P per entity.pdbx_mutation)"),
    "7KP7": dict(species="mouse", mode="assembly", assemblies=["1"],
                 binders=[dict(kind="poly", chains=[c], cls="receptor", sub="TNFR1", name="TNFR1 (P19438) ECD (human receptor on MOUSE TNF)")
                          for c in "DEF"]),
    "7KPB": dict(species="human", mode="assembly", assemblies=["1"],
                 binders=[dict(kind="poly", chains=["E"], cls="receptor", sub="TNFR1", name="TNFR1 (P19438) ECD"),
                          dict(kind="poly", chains=["F"], cls="receptor", sub="TNFR1", name="TNFR1 (P19438) ECD"),
                          dict(kind="poly", chains=["H", "L"], cls="antibody", sub="Fab1974 (mouse mAb, conformation-selective)", name="Fab1974 (H,L)"),
                          dict(kind="ligand", resname="D84", cls="small_molecule", sub="UCB-type asymmetric-trimer stabiliser", name="D84")]),
    "8ZUI": dict(species="human", mode="assembly", assemblies=["1"],
                 binders=[dict(kind="poly", chains=[c], cls="receptor", sub="TNFR1", name="TNFR1 (P19438) ECD (cryo-EM binary cluster)")
                          for c in "DEFJKL"]),
    # ---------------------------------------------------------------- therapeutic antibodies
    "4G3Y": dict(species="human", mode="assembly", assemblies=["1"],
                 binders=[dict(kind="poly", chains=["H", "L"], cls="antibody", sub="mAb Fab", name="infliximab Fab")]),
    "3WD5": dict(species="human", mode="crystal", seed="A",
                 binders=[dict(kind="poly", chains=["H", "L"], cls="antibody", sub="mAb Fab", name="adalimumab Fab")]),
    "5WUX": dict(species="human", mode="asu",
                 binders=[dict(kind="poly", chains=["A", "B"], cls="antibody", sub="mAb Fab", name="certolizumab Fab"),
                          dict(kind="poly", chains=["C", "D"], cls="antibody", sub="mAb Fab", name="certolizumab Fab"),
                          dict(kind="poly", chains=["H", "L"], cls="antibody", sub="mAb Fab", name="certolizumab Fab")]),
    "5YOY": dict(species="human", mode="assembly", assemblies=["1", "2"],
                 binders=[dict(kind="poly", chains=list(p), cls="antibody", sub="mAb Fv", name="golimumab Fv")
                          for p in (("D", "G"), ("E", "H"), ("F", "I"), ("M", "P"), ("N", "Q"), ("O", "R"))]),
    # ---------------------------------------------------------------- nanobodies / single-domain
    "5M2I": dict(species="human", mode="assembly", assemblies=["1", "2"],
                 binders=[dict(kind="poly", chains=[c], cls="nanobody", sub="llama VHH", name="VHH1") for c in "GHIJKL"]),
    "5M2J": dict(species="human", mode="crystal", seed="A",
                 binders=[dict(kind="poly", chains=["D"], cls="nanobody", sub="humanised VHH (entity mis-annotated 'Anti-(ED-B) scFV' in PDB)", name="VHH2 (PDB entity 'Anti-(ED-B) scFV')")]),
    "5M2M": dict(species="human", mode="assembly", assemblies=["1", "2"],
                 binders=[dict(kind="poly", chains=[c], cls="nanobody", sub="llama VHH", name="VHH3") for c in "DEFHJN"]),
    "8Z8M": dict(species="human", mode="assembly", assemblies=["1", "2"],
                 binders=[dict(kind="poly", chains=[c], cls="nanobody", sub="humanised VHH (ozoralizumab TNF30 domain)", name="TNF30 VHH") for c in "BDFHJL"]),
    "9BN7": dict(species="human", mode="assembly", assemblies=["1"],
                 binders=[dict(kind="poly", chains=[c], cls="nanobody", sub="shark VNAR", name="VNAR C4") for c in "DEF"]),
    "9DJW": dict(species="human", mode="assembly", assemblies=["1"],
                 binders=[dict(kind="poly", chains=[c], cls="nanobody", sub="shark VNAR", name="VNAR D1")
                          for c in ["0", "1", "5", "6", "7", "D", "E", "F", "J", "K", "L", "P", "Q", "R", "V", "W", "X",
                                    "b", "c", "d", "h", "i", "j", "n", "o", "p", "t", "u", "v", "z"]],
                 note="ASU holds 10 TNF trimers + 30 VNAR D1; downloaded in a second step (2026-10-06T03:10Z) to add the groove/N-terminal-tail epitope"),
    # ---------------------------------------------------------------- other engineered / viral binders
    "3L9J": dict(species="human", mode="crystal", seed="T",
                 binders=[dict(kind="poly", chains=["C"], cls="other_binder", sub="tetranectin-based CTLD scaffold", name="tetranectin-derived TNF antagonist")]),
    "3IT8": dict(species="human", mode="assembly", assemblies=["1", "2"],
                 binders=[dict(kind="poly", chains=[c], cls="other_binder", sub="viral decoy protein", name="Yaba-like disease virus 2L protein") for c in "DEFJKL"]),
    "4TWT": dict(species="human", mode="assembly", assemblies=["1", "2"],
                 binders=[dict(kind="poly", chains=[c], cls="other_binder", sub="TMB-cyclised bicyclic peptide", name="bicyclic peptide M21") for c in "EF"]),
    "7TA3": dict(species="human", mode="assembly", assemblies=["1", "2"],
                 binders=[dict(kind="poly", chains=[c], cls="other_binder", sub="alpha-peptide foldamer", name="alpha-peptide-3") for c in "AC"]),
    # ---------------------------------------------------------------- small molecules
    "2AZ5": dict(species="human", mode="assembly", assemblies=["1"],
                 binders=[dict(kind="ligand", resname="307", cls="small_molecule", sub="SPD304-type (dimer-interface, subunit-displacing)", name="SPD304 (CCD 307)")]),
    "5MU8": dict(species="human", mode="assembly", assemblies=[str(i) for i in range(1, 25)],
                 binders=[dict(kind="ligand", resname="JNI", cls="small_molecule", sub="JNJ525-type (TNF dimer)", name="JNJ525 (CCD JNI)")]),
    "6OOZ": dict(species="human", mode="assembly", assemblies=["1"],
                 binders=[dict(kind="ligand", resname="A6Y", cls="small_molecule", sub="UCB-type asymmetric-trimer stabiliser", name="UCB benzimidazole A6Y")]),
    "6X82": dict(species="human", mode="assembly", assemblies=["1", "2"],
                 binders=[dict(kind="ligand", resname="UTM", cls="small_molecule", sub="isoquinoline series", name="isoquinoline cpd 4 (UTM)")]),
    "7JRA": dict(species="human", mode="assembly", assemblies=["1"],
                 binders=[dict(kind="ligand", resname="VGY", cls="small_molecule", sub="quinoline series", name="quinoline VGY")]),
    "9OJO": dict(species="human", mode="assembly", assemblies=["1"],
                 binders=[dict(kind="ligand", resname="A1CB1", cls="small_molecule", sub="tetrahydropyrido-series (2025)", name="compound 1 (A1CB1)")]),
    # ---------------------------------------------------------------- apo trimers (frame / mapping references only, no binder rows)
    "1TNF": dict(species="human", mode="assembly", assemblies=["1"], binders=[]),
    "2TNF": dict(species="mouse", mode="assembly", assemblies=["1"], binders=[]),
}


# Entries analysed and reported, but NOT counted in the class-level aggregates (figure / n_classes), because another entry already
# represents the same epitope family.  Reason strings are copied into the matrices.
SUPPLEMENTARY = {
    "5M2J": "VHH2 shares the epitope with VHH1 (5M2I) and TNF30 (8Z8M): CDR3 SPSGFNRG identical to TNF30; PDB entity text mis-annotated",
    "8Z8M": "TNF30 (ozoralizumab VHH) occupies the same groove-centre epitope family as VHH1/VHH2; kept for its clinical relevance",
}
