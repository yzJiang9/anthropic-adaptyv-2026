#!/bin/bash
# D1: ProteinMPNN position probabilities / point-mutation scores on the PARENT complex backbones (no new sequence is predicted).
# Pattern copied from jobs/mpnn_redesign.sbatch stage 2 (BindCraft cluster module python = jax + ColabDesign, offline).
# usage: sbatch -J d1_mpnn scripts/redesign/d36_mpnn_probs.sbatch
#SBATCH -A gerstein
#SBATCH -p pi_gerstein_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 3
#SBATCH --mem=16G
#SBATCH -t 00:40:00
#SBATCH --requeue
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
cd "$TNF"
source "$TNF/environment/gpu_env.sh"
OUT=${OUT:-$TNF/work/redesign/d36/mpnn}
echo "JOB_START host=$(hostname -s) job=${SLURM_JOB_ID:-none} utc=$(date -u +%FT%TZ) out=$OUT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
type module >/dev/null 2>&1 || source /etc/profile.d/z01_lmodinit.sh
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0 >/dev/null 2>&1 || { echo "MODULE_LOAD_FAILED"; exit 2; }
MPY=$(command -v python)
echo "module python: $MPY ($($MPY --version 2>&1))"
# faulty-GPU guard (coordinator note): this module has jax, not torch
if ! "$MPY" -c "import sys,jax; sys.exit(0 if jax.default_backend()=='gpu' else 1)" 2>/dev/null; then
  echo -e "${SLURM_JOB_ID:-0}\t$(hostname -s)\t${CUDA_VISIBLE_DEVICES:-}\t$(date -u +%FT%TZ)" >> "$TNF/logs/bad_gpu_events.tsv"
  echo "BAD_GPU on $(hostname -s) (restart ${SLURM_RESTART_COUNT:-0}); requeueing"
  if [ "${SLURM_RESTART_COUNT:-0}" -lt 10 ]; then sleep 60; scontrol requeue "${SLURM_JOB_ID}"; exit 0; else exit 4; fi
fi
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_command_buffer="
t0=$(date +%s)
"$MPY" "$TNF/scripts/redesign/d36_mpnn_probs.py" score --out-dir "$OUT"
rc=$?
echo "JOB_END utc=$(date -u +%FT%TZ) rc=$rc seconds=$(( $(date +%s) - t0 ))"
exit $rc
