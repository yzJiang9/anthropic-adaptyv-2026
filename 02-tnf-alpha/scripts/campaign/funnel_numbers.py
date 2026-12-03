#!/usr/bin/env python
"""Funnel counts for methods / final report, recomputed from the registry and tables (no hand-typed numbers). Writes tables/funnel_numbers.tsv and prints it."""
import glob, os
import pandas as pd
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).fillna("")
u = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0)
rows = []
def add(k, v, note=""): rows.append(dict(item=k, value=v, note=note))
add("registered unique sequences", len(reg), "tables/designs_registry.tsv (design_id = tnf_ + sha256(sequence)[:12])")
for g, n in reg.generator.value_counts().items(): add(f"  generator {g}", int(n))
bg = reg[reg.generator == "boltzgen"]
add("BoltzGen designs, mouse-target specs", int(bg.spec_name.str.startswith("mouse_").sum())); add("BoltzGen designs, human-target specs", int(bg.spec_name.str.startswith("human_").sum()))
add("designs with any Boltz-2 result (full trimer)", int(u.boltz_h_n_runs.notna().sum() + 0) if False else int((u.boltz_h_n_runs.notna() | u.boltz_m_n_runs.notna()).sum()))
add("designs with Boltz-2 on both species", int((u.boltz_h_n_runs.notna() & u.boltz_m_n_runs.notna()).sum()))
add("designs with AF2-multimer human (2 models)", int((u.af2_h_n_models == 2).sum())); add("designs with AF2-multimer mouse (2 models)", int((u.af2_m_n_models == 2).sum()))
add("AF2 human joint strong (both models ipSAE>=0.65, mean iPAE<=7)", int(u.af2_h_joint_strong.sum()), f"from {u[u.af2_h_joint_strong].root_id.nunique()} root lineages")
add("AF2 mouse both models >= 0.65", int(u.af2_m_joint.sum()), "diagnostic only (AF2 mouse missed 3/3 public mouse binders)")
add("max-only-high flag (high only through the better AF2 model)", int(u.max_only_flag.sum()))
add("designs with pose-consistency check", int(u.pose_h_worst_pair_rmsd_A.notna().sum()) if "pose_h_worst_pair_rmsd_A" in u else 0)
if os.path.exists(f"{PROJ}/tables/research_set_v1.tsv"): add("frozen research set v1", len(pd.read_csv(f"{PROJ}/tables/research_set_v1.tsv", sep="\t")))
if os.path.exists(f"{PROJ}/tables/compute_usage.csv"):
    c = pd.read_csv(f"{PROJ}/tables/compute_usage.csv"); add("GPU-hours recorded (sacct basis)", round(float(c.gpu_hours.sum()), 1), f"{len(c)} jobs in the ledger")
df = pd.DataFrame(rows); df.to_csv(f"{PROJ}/tables/funnel_numbers.tsv", sep="\t", index=False); print(df.to_string(index=False))
