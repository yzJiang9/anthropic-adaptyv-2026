#!/bin/bash
# PROPKA stage of ph_multiconf_v3 (scripts/quality/ph_multiconf_v3.py run).  CPU only, partition day.  Submitted by scripts/quality/run_ph_v3.sh.
# Usage:  sbatch -J phv3_propka --array=0-7%8 scripts/quality/ph_v3_propka.sbatch LIST [STRIDE] [EXTRA_ARGS...]
#   LIST    structure list written by `ph_multiconf_v3.py collect` (work/quality/v3/lists/<name>_list.tsv)
#   STRIDE  number of array tasks (round robin over designs; task i takes the designs with index % STRIDE == i).  Default = array size, else 8.
# Results are cached per structure sha256 + termini variant + PROTOCOL HASH in work/quality/v3/propka_cache/, so a re-run computes only what is missing.
#SBATCH -A gerstein
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH --open-mode=append
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/work/quality/v3/logs/%x_%A_%a.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/work/quality/v3/logs/%x_%A_%a.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
cd "$TNF"
LIST=${1:?LIST}
shift || true
STRIDE=${1:-}
if [ -n "${STRIDE}" ] && [ "${STRIDE}" -gt 0 ] 2>/dev/null; then shift; else STRIDE=${SLURM_ARRAY_TASK_COUNT:-8}; fi
source "$TNF/environment/env.sh"
mkdir -p "$TNF/work/quality/v3/logs"
echo "JOB_START host=$(hostname -s) job=${SLURM_JOB_ID:-none} array=${SLURM_ARRAY_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-0} stride=$STRIDE utc=$(date -u +%FT%TZ) list=$LIST"
t0=$(date +%s)
"$TNF_PY" "$TNF/scripts/quality/ph_multiconf_v3.py" run --list "$LIST" --task-id "${SLURM_ARRAY_TASK_ID:-0}" --stride "$STRIDE" \
    --nproc "${SLURM_CPUS_PER_TASK:-4}" --variants "${PHV3_VARIANTS:-on,off}" ${PHV3_RUN_ARGS:-} "$@"
rc=$?
echo "JOB_END rc=$rc wall_s=$(( $(date +%s) - t0 )) utc=$(date -u +%FT%TZ)"
exit $rc
