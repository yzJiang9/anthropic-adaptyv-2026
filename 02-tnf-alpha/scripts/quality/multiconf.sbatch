#!/bin/bash
# PROPKA stage of the multi-conformer pH mechanism check (scripts/quality/ph_multiconf.py run).  CPU only (partition day).  NOT submitted automatically.
# Usage:  sbatch -J q_multiconf --array=0-3%4 scripts/quality/multiconf.sbatch [LIST] [DESIGNS_PER_TASK]
#   LIST  default work/quality/multiconf_conformers.tsv (ph_multiconf.py collect);  DESIGNS_PER_TASK default 6.   Results are cached per structure sha256 + variant in
#   work/quality/propka_cache/, so a re-run only computes what is missing.  After all tasks: ph_multiconf.py summarize.
#SBATCH -A gerstein
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH --open-mode=append
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/work/quality/logs/%x_%A_%a.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/work/quality/logs/%x_%A_%a.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
cd "$TNF"
LIST=${1:-$TNF/work/quality/multiconf_conformers.tsv}; CHUNK=${2:-6}
source "$TNF/environment/env.sh"
echo "JOB_START host=$(hostname -s) job=${SLURM_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-0} utc=$(date -u +%FT%TZ) list=$LIST chunk=$CHUNK"
t0=$(date +%s)
"$TNF_PY" "$TNF/scripts/quality/ph_multiconf.py" run --list "$LIST" --task-id "${SLURM_ARRAY_TASK_ID:-0}" --chunk "$CHUNK" --nproc "${SLURM_CPUS_PER_TASK:-4}" --variants on,off
rc=$?
echo "JOB_END rc=$rc wall_s=$(( $(date +%s) - t0 )) utc=$(date -u +%FT%TZ)"
exit $rc
