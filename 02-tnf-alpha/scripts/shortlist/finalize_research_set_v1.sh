#!/bin/bash
# finalize_research_set_v1.sh -- post-processing commands of the shortlist track for the frozen research set v1 (22 designs), run AFTER the Slurm jobs have finished.
# The jobs themselves (inputs -> ESMFold CPU job -> Boltz-2 monomer GPU job -> novelty chain) were submitted by
#   scripts/shortlist/make_inputs.py, make_boltz_monomer_yaml.py, esmfold_monomer.py (CPU job), boltz_monomer.sbatch, run_novelty_shortlist.sh (+ the small-DB search re-run and the exhaustive job);
# job ids and commands are listed in reports/shortlist_evidence_notes.md.  For another design list use scripts/shortlist/run_shortlist_evidence.sh.
set -euo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
cd "$TNF"; source environment/env.sh
RUN=novelty/research_set_v1/shortlist_run
S=scripts/shortlist
$TNF_PY $S/publish_novelty.py                                          # refuses an incomplete screen; copies the coordinator's earlier files to prev_coordinator_run_*/ first (once)
$TNF_PY $S/build_novelty_table.py --run $RUN --out tables/shortlist_novelty.tsv     # + tables/shortlist_novelty_compact.tsv, tables/shortlist_novelty_databases.tsv, $RUN/hits_seq_all.tsv
$TNF_PY -I $S/verify_foldseek_tm.py --run $RUN                         # internet (interactive node only): US-align check of the Foldseek TM-scores -> work/shortlist/verify_tm/
$TNF_PY -I $S/verify_fixed_alignment.py --run $RUN                     # re-scores Foldseek's own residue pairing for the pairs where US-align's default search is lower
$TNF_PY $S/monomer_metrics.py --out tables/shortlist_monomer.tsv
$TNF_PY $S/developability.py --extra-ids work/research_set_v2.txt --out tables/shortlist_developability.tsv --out2 tables/shortlist_developability_full.tsv
$TNF_PY $S/diversity.py --outdir tables
$TNF_PY $S/criteria_matrix.py --out tables/shortlist_criteria_matrix.tsv
$TNF_PY $S/compare_novelty_runs.py                                     # delta vs the coordinator's earlier run
$TNF_PY $S/compare_esm_gpu_cpu.py                                      # GPU-path check of esmfold_monomer.py (3 designs)
$TNF_PY $S/log_slurm_jobs.py --tsv work/shortlist/jobs_accounting.tsv --purpose "shortlist track (research_set_v1 evidence)" --outdir work/shortlist --retries 1 \
    12370577 12370578 12372077 12373041 12374439 12371050 12371051 12371052 12371053 12371054 12372027 12372633
$TNF_PY $S/make_report.py                                              # reports/shortlist_evidence_notes.md (tables and statistics generated from the files above)
