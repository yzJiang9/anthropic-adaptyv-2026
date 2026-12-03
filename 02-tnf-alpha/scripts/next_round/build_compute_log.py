#!/usr/bin/env python
"""Round next_round_20261010: compute_log.tsv from sacct (jobs submitted since 2026-10-10 18:30 local = 22:30Z) + curated purposes."""
import hashlib
import io
import subprocess

import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
META = {
 "12887121": ("B1: rerun coordinate_quality.py for all 142 research_set_v3 designs so G6 is bound to design/species/source/sha256 for the focus designs", "tables/research_set_v3.tsv + structures (hashes in tables/coordinate_quality_v3.tsv)", "none (old CQ table lacked panel rows; backup work/redesign/coordinator/coordinate_quality_v3.pre_panel.tsv)", "tables/coordinate_quality_v3.tsv"),
 "12887618": ("A: regenerate apo free-target sensitivity tables with the fixed classify_designs", "tables/ph_clusters_v3.tsv, tables/ph_mechanism_v3.tsv", "PROPKA cache reused (no new PROPKA)", "tables/ph_apo_target_sensitivity_v3*.tsv; tables/ph_apo_baseline_consistency_v3.tsv"),
 "12887120": ("B2: AF2-multimer v3 human-only seed-1 technical replicate for 37 panel designs (74 predictions) so G5 has a value; G5 definition unchanged", "work/redesign/coordinator/af2_rep_panel.tsv", "none; AF2 dropout off (result bit-identical to seed 0 for 74/74 on the same GPU type)", "validation/af2mm/af2_rd4panel_s1/; tables/af2mm_af2_rd4panel_s1.tsv"),
 "12888273": ("B5 (NR_chain): restrained relaxation of 60 rebuilt-Boltz structures for chain-assignment sensitivity (identity/min_clash) of 710/d966/ce93/ce86/7c24", "structures_rebuilt_sens2/ (60 cif)", "none", "structures_relaxed_sens2/ (60 cif); ledger rows 12888273_0..9"),
 "12888456": ("B5 (NR_mech): PROPKA on the 8 ESMFold monomers (free-binder source sensitivity)", "existing ESMFold PDBs (hashes in tables/nr_free_binder_sensitivity.tsv)", "D3 cache reused for db5/53fc/6f77", "work/next_round/mech/propka_cache; tables/nr_free_binder_sensitivity.tsv"),
 "12888458": ("B5 (NR_chain): PROPKA on 168 chain-relabelled copies (invariance unit test)", "work/next_round/chain/relabel/", "none", "tables/nr_chain_relabel_invariance.tsv"),
 "12888568": ("B5 (NR_chain): PROPKA on 60 unrelaxed + 60 relaxed assignment-sensitivity structures; rule_v2 per assignment", "structures_rebuilt_sens2/, structures_relaxed_sens2/", "none", "tables/nr_assignment_sensitivity*.tsv"),
 "12889206": ("B1/B2: rebuild tables/unified_candidates.tsv with the seed-1 AF2 replicate (backup work/next_round/unified_candidates.pre_nr_rebuild.tsv)", "tables/af2mm_*.tsv, boltz tables", "none", "tables/unified_candidates.tsv"),
 "12889298": ("atomic publication #1 (apo fix + G5/G6 completion) + verify_publication.py", "tables/*_v3.tsv, unified_candidates.tsv", "none", "tables/PUBLISHED.json build v4_20261010T230443Z_60f14467; verify 161 checks 0 errors"),
 "12890159": ("atomic publication #2 (adds 5-design chain-assignment sensitivity) + verify_publication.py", "tables/boltz_rebuild_assignment_sensitivity_v3_rulev2.tsv (merged; backup .pre_next_round)", "none", "tables/PUBLISHED.json build v4_20261010T231948Z_d72bffcf; verify 161 checks 0 errors"),
 "12890469": ("regression tests (apo baseline, final_select_v4, publish, ph_multiconf_v3, coordinate_quality) + verify_publication.py", "scripts/**/test_*.py (synthetic trees) + published build", "none", "logs/nr_regress_12890469.out (all PASS; verify 161 checks 0 errors)"),
}
out = subprocess.run(["sacct", "-u", "yj329", "-S", "2026-10-10T18:30:00", "-X", "-P", "-o", "JobID,JobName,Partition,State,ExitCode,Elapsed,Submit,Start,End,NodeList,ReqTRES,AllocTRES"], capture_output=True, text=True).stdout
d = pd.read_csv(io.StringIO(out), sep="|")
d = d[~d.JobName.str.contains("sqtl|interactive", na=False)]
rows = []
for r in d.itertuples():
    m = META.get(str(r.JobID).split("_")[0])
    gpu = "gres/gpu" in str(r.AllocTRES) or "gres/gpu" in str(r.ReqTRES)
    rows.append(dict(job_id=r.JobID, job_name=r.JobName, partition=r.Partition, gpu=gpu, state=r.State, exit_code=r.ExitCode, elapsed=r.Elapsed, submit_local_EDT=r.Submit, start_local_EDT=r.Start,
                     end_local_EDT=r.End, node=r.NodeList, purpose=(m[0] if m else "(not a round job)"), inputs=(m[1] if m else ""), input_cache_status=(m[2] if m else ""), results=(m[3] if m else ""),
                     outcome_or_reason=("success" if r.State == "COMPLETED" else str(r.State)), note=""))
t = pd.DataFrame(rows)
t.loc[t.job_id.astype(str).str.startswith("12887120"), "note"] = "3 requeues (BAD_GPU on faulty node r813u29n03) before landing on r109u32n01; GPU-h 0.306 in the GPU ledger"
t.loc[t.job_id.astype(str).str.startswith("12888273"), "note"] = "12 BAD_GPU requeues on r813u29n03 (automatic guard) across the array; GPU-h total 0.418 in the GPU ledger"
t.loc[t.job_id.astype(str).str.startswith("12888456"), "note"] = "CPU job; not in the GPU ledger"
t.to_csv(f"{PROJ}/reports/next_round_20261010/compute_log.tsv", sep="\t", index=False)
print(len(t), "jobs;", int(t.gpu.sum()), "GPU rows;", int((~t.gpu).sum()), "CPU rows")
