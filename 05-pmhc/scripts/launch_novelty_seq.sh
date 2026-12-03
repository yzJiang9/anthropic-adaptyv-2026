#!/bin/bash
# launch_novelty_seq.sh <run_dir>  -- sequence-level novelty (r3_novelty.py prep/seq/merge) on <run_dir>/in.csv (columns name,seq) as one CPU Slurm task; result <run_dir>/out.csv.
# The structure arm needs predicted structures (r3_novelty.py struct) and is run separately for the shortlist only.
set -euo pipefail
R=${1:?run dir (relative to campaign root or absolute)}
ROOT=/gpfs/gibbs/pi/gerstein/yj329/pmhc/campaign; cd "$ROOT"; source envs/pmhc_env.sh
case "$R" in /*) RD="$R";; *) RD="$ROOT/$R";; esac
[ -s "$RD/in.csv" ] || { echo "missing $RD/in.csv"; exit 64; }
mkdir -p "$RD/job1"
CMD="cd \$PMHC && \$PMHC_PY -I scripts/r3_novelty.py prep --in $RD/in.csv --work $RD/work && \$PMHC_PY -I scripts/r3_novelty.py seq --work $RD/work --threads 8 && \$PMHC_PY -I scripts/r3_novelty.py merge --in $RD/in.csv --work $RD/work --out $RD/out.csv"
TASK_DIR="$RD/job1" TASK_CMD="$CMD" EXPECT_FILES="$RD/out.csv" TOOL_ENV=use_analysis_env sbatch --parsable -J "pmhc_$(basename "$RD")_seq" -c 8 --mem=48G -t 01:30:00 --export=ALL slurm/cpu_task.sbatch | tee "$RD/job_id.txt"
