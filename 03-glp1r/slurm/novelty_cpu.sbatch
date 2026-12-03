#!/bin/bash
# CPU job for the novelty screen (MMseqs2 / DIAMOND sequence searches, Foldseek / US-align structure searches, decisions).
# Normally submitted by `glp1r novelty run --submit`, which overrides the default resources below and sets the environment:
#     NOV_OUT=<run dir>   NOV_STAGE=<seq_mmseqs|seq_diamond|struct|decide>   [NOV_NSHARDS=<n>]  [NOV_SKIP=label1:label2]
#     [NOV_CONFIG=<configs/novelty.yaml>]  [NOV_REVIEW=<review decisions tsv>]
# Manual example (one stage):
#     sbatch --export=ALL,NOV_OUT=runs/x/novelty,NOV_STAGE=seq_mmseqs slurm/novelty_cpu.sbatch
# Heavy searches must never run on the 2-CPU interactive host. No GPU is requested.
# Every database is on disk (see configs/novelty.yaml); the job performs no downloads.
#SBATCH -A gerstein
#SBATCH -p day
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -J glp1r_novelty
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/GLP1R/logs/%x_%A_%a.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/GLP1R/logs/%x_%A_%a.err
set -uo pipefail
source /gpfs/gibbs/pi/gerstein/yj329/GLP1R/envs/gpu_env.sh      # caches/offline env only (CPU job)
: "${NOV_OUT:?NOV_OUT (run directory) is required}"
: "${NOV_STAGE:?NOV_STAGE is required}"
CFG=()
[ -n "${NOV_CONFIG:-}" ] && CFG=(--config "$NOV_CONFIG")
SKIP=()
if [ -n "${NOV_SKIP:-}" ]; then IFS=':' read -ra _S <<< "$NOV_SKIP"; SKIP=(--skip-db "${_S[@]}"); fi
echo "NOV_START host=$(hostname -s) job=${SLURM_JOB_ID:-none} array=${SLURM_ARRAY_TASK_ID:-none} stage=$NOV_STAGE out=$NOV_OUT cpus=${SLURM_CPUS_PER_TASK:-?} utc=$(date -u +%FT%TZ)"
cd /gpfs/gibbs/pi/gerstein/yj329/GLP1R || exit 3
case "$NOV_STAGE" in
  decide)
    REV=()
    [ -n "${NOV_REVIEW:-}" ] && REV=(--review-decisions "$NOV_REVIEW")
    "$GLP1R_PY" -m glp1r_design.novelty exec --out "$NOV_OUT" --stage decide "${CFG[@]}" "${REV[@]}" ;;
  struct)
    N="${NOV_NSHARDS:-1}"; I="${SLURM_ARRAY_TASK_ID:-0}"
    "$GLP1R_PY" -m glp1r_design.novelty exec --out "$NOV_OUT" --stage struct --shard "$I/$N" "${CFG[@]}" "${SKIP[@]}" ;;
  seq_mmseqs|seq_diamond)
    "$GLP1R_PY" -m glp1r_design.novelty exec --out "$NOV_OUT" --stage "$NOV_STAGE" "${CFG[@]}" "${SKIP[@]}" ;;
  *)
    echo "unknown NOV_STAGE=$NOV_STAGE"; exit 4 ;;
esac
rc=$?
echo "NOV_END rc=$rc utc=$(date -u +%FT%TZ)"
exit $rc
