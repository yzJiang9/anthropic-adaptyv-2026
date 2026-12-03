#!/usr/bin/env python
"""Step 13: justification table for the entries whose coordinate files were downloaded (references/complexes/raw).

The first 26 files were downloaded by an interrupted earlier attempt (2026-10-06T02:23Z); they were re-verified here (sha256 against the log, gemmi parse,
entity/sequence/chain agreement with RCSB, fresh re-download of 4 files) and the selection was re-derived from the inventory.  9DJW was added
at 03:10Z to cover the VNAR-D1 groove / N-terminal-tail epitope (no other downloaded entry covers it).
Output: references/complexes/selected_entries_rationale.tsv
"""
import os, sys, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tnf_lib as L
from complex_config import CONFIG, SUPPLEMENTARY

CX = f"{L.PROJ}/references/complexes"
inv = pd.read_csv(f"{CX}/tnf_complex_inventory.tsv", sep="\t", keep_default_na=False).set_index("pdb_id")
log = pd.read_csv(f"{L.RAW}/download_log.tsv", sep="\t").drop_duplicates("pdb_id", keep="last").set_index("pdb_id")
ver = pd.read_csv(f"{CX}/download_verification.tsv", sep="\t", keep_default_na=False).set_index("pdb_id")

W = {
 "1TNF": ("reference frame", "wild-type human TNF-alpha trimer, the common frame required for superposition (targets/raw/1TNF.pdb used as the frame; this copy is identical, max Calpha deviation 0)", "reference"),
 "2TNF": ("reference frame", "mouse TNF-alpha trimer (P06804): checks the human/mouse numbering rule and gives the mouse trimer in the 1TNF frame", "reference"),
 "3ALQ": ("receptor", "the only crystal structure of TNF-alpha with TNFR2 (2 complexes in the ASU); TNF is a Lys-reduced engineered mutant (caveat)", "primary"),
 "7KP7": ("receptor", "TNFR1 on an apo (compound-free) TNF trimer, three receptors; TNF is MOUSE, receptor human - gives the mouse-TNF/TNFR1 footprint", "primary"),
 "7KPB": ("receptor + antibody + small molecule", "human TNF with two TNFR1 plus conformation-selective Fab1974 plus ligand D84: three binder classes in one entry; TNFR1 on human TNF", "primary"),
 "8ZUI": ("receptor", "cryo-EM human TNF-TNFR1 ECD (6+6, 'binary cluster'); independent TNFR1 footprint on human TNF without compound", "primary"),
 "1TNR": ("TNF-family reference (NOT TNF-alpha)", "TNFR1 with lymphotoxin-alpha (TNF-beta, P01374): kept only as a labelled reference; analysed separately (06b) and excluded from every TNF-alpha count", "reference"),
 "4G3Y": ("antibody", "infliximab Fab; single-protomer 'shoulder' epitope (C-D / E-F loops); assembly 1 has 3 Fab per trimer", "primary"),
 "3WD5": ("antibody", "adalimumab Fab; the groove-bridging, receptor-overlapping antibody; trimer rebuilt by crystal symmetry (validated on 4G3Y)", "primary"),
 "5WUX": ("antibody", "certolizumab Fab; single-protomer 'waist' epitope (DE/GH loops); trimer + 3 Fab in the ASU", "primary"),
 "5YOY": ("antibody", "golimumab Fv; single-protomer epitope near infliximab's; two trimers in the ASU", "primary"),
 "5M2I": ("nanobody", "llama VHH1; groove-centre epitope bridging two protomers (shared by VHH2/TNF30)", "primary"),
 "5M2M": ("nanobody", "llama VHH3; distinct single-protomer epitope toward the thin end of the trimer", "primary"),
 "9BN7": ("nanobody", "shark VNAR C4; single-protomer shoulder-type epitope near infliximab/golimumab", "primary"),
 "9DJW": ("nanobody", "shark VNAR D1; groove epitope enveloped by the N-terminal tail (soluble-TNF selective), unlike any other downloaded entry; downloaded at 03:10Z", "primary"),
 "5M2J": ("nanobody", "VHH2 (PDB entity text mis-annotated 'Anti-(ED-B) scFV'); same epitope as VHH1 and TNF30 (Jaccard 0.94 with TNF30) - supplementary", "supplementary"),
 "8Z8M": ("nanobody", "TNF30 VHH (ozoralizumab domain); same groove-centre epitope family as VHH1/VHH2 - supplementary, kept for clinical relevance", "supplementary"),
 "3L9J": ("other engineered binder", "tetranectin CTLD scaffold selected against TNF; single-protomer epitope overlapping the golimumab/infliximab region; trimer by crystal symmetry", "context"),
 "3IT8": ("other engineered binder", "poxvirus 2L decoy protein; occupies the receptor groove (protein mimic of receptor footprint)", "context"),
 "4TWT": ("other engineered binder", "bicyclic peptide M21 bound to a TNF DIMER at the trimer interface (overlaps SPD304 site)", "context"),
 "7TA3": ("other engineered binder", "alpha-peptide-3 bound to a TNF MONOMER (trimer-to-monomer disruption)", "context"),
 "2AZ5": ("small molecule", "SPD304: first TNF ligand structure; subunit-displacing dimer complex", "primary"),
 "5MU8": ("small molecule", "JNJ525: 48 TNF chains = 24 ligand-bound dimers (many copies, redundancy check)", "primary"),
 "6OOZ": ("small molecule", "UCB benzimidazole stabilising the asymmetric trimer (central pocket)", "primary"),
 "6X82": ("small molecule", "isoquinoline series (UCB/other), asymmetric trimer pocket, two trimers in ASU", "primary"),
 "7JRA": ("small molecule", "quinoline series ligand in the asymmetric-trimer pocket", "primary"),
 "9OJO": ("small molecule", "2025 compound 1 at 1.36 A: highest-resolution ligand complex", "primary"),
}
rows = []
for pid, (grp, why, status) in W.items():
    i = inv.loc[pid]; l = log.loc[pid]; v = ver.loc[pid]
    rows.append(dict(pdb_id=pid, group=grp, selection_status=status, why_selected=why, title=i.title, method=i.method, resolution_A=i.resolution_A,
                     release_date=i.release_date, file=f"references/complexes/raw/{pid}.cif", bytes=int(l.bytes), sha256=l.sha256, download_utc=l.utc_time,
                     http_status=int(l.http_status), source_url=l.url, sha256_matches_log=int(v.sha256_matches_log), gemmi_parse_ok=int(v.gemmi_parse_ok),
                     polymer_chains_match_RCSB=int(v.polymer_chains_match_RCSB), seqres_matches_RCSB=int(v.seqres_matches_RCSB_canonical),
                     fresh_redownload_sha256_equal=v.fresh_redownload_sha256_equal, in_epitope_analysis=("yes" if (pid in CONFIG and CONFIG[pid]["binders"]) else ("frame only" if pid in CONFIG else "separate TNF-family analysis")),
                     supplementary_reason=SUPPLEMENTARY.get(pid, "")))
df = pd.DataFrame(rows)
df.to_csv(f"{CX}/selected_entries_rationale.tsv", sep="\t", index=False)
raw = {f[:-4] for f in os.listdir(L.RAW) if f.endswith(".cif")}
print(len(df), "rows;", "files in raw/ not in table:", sorted(raw - set(df.pdb_id)), "; table entries without file:", sorted(set(df.pdb_id) - raw))
print(df.groupby("selection_status").size().to_dict())
