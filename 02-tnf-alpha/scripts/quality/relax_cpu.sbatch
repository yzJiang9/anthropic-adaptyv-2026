#!/bin/bash
# CPU variant of relax.sbatch (OpenMM CPU platform, 4 threads; ~25-40 min per complex): used when the GPU queue is saturated.  NOT submitted automatically.
# Usage:  sbatch -J q_relax_cpu --array=0-3%4 [--export=ALL,RELAX_ARGS="--k-bb 50"] scripts/quality/relax_cpu.sbatch LIST [CHUNK] [OUT_ROOT]
#SBATCH -A gerstein
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH --open-mode=append
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/work/quality/logs/%x_%A_%a.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/work/quality/logs/%x_%A_%a.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
cd "$TNF"
LIST=${1:?LIST}; CHUNK=${2:-1}; OUT_ROOT=${3:-$TNF/structures_relaxed}
source "$TNF/environment/env.sh"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/z01_lmodinit.sh 2>/dev/null; fi
echo "JOB_START host=$(hostname -s) job=${SLURM_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-0} utc=$(date -u +%FT%TZ) list=$LIST chunk=$CHUNK platform=CPU threads=${SLURM_CPUS_PER_TASK:-4}"
t0=$(date +%s)
"$TNF_PY" "$TNF/scripts/quality/relax_restrained.py" run --list "$LIST" --task-id "${SLURM_ARRAY_TASK_ID:-0}" --chunk "$CHUNK" --out-root "$OUT_ROOT" --platform CPU --threads "${SLURM_CPUS_PER_TASK:-4}" ${RELAX_ARGS:-}
rc=$?
echo "JOB_END rc=$rc wall_s=$(( $(date +%s) - t0 )) utc=$(date -u +%FT%TZ)"
exit $rc
