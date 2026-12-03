#!/bin/bash
# Boltz-2 human/mouse validation of designed binders (1 GPU, lab partition). NOT submitted automatically.
# Usage: sbatch -J tnf_val1 -t 00:40:00 --export=ALL,TAG=val1,INDIR=boltz_inputs/val1 jobs/boltz_validate.sbatch
#   INDIR: directory (relative to project root or absolute) with the yaml files from make_boltz_inputs.py
#   TAG  : output name -> validation/<TAG>
# Optional: SEED (default 1), DIFFUSION_SAMPLES (default 1), RECYCLING (default 3), SAMPLING (default 200)
# --no_kernels: the EGFR boltz_venv has no cuequivariance (all EGFR runs used --no_kernels; tools audit section 3).
# Each yaml is predicted in a separate 'boltz predict' call so per-prediction wall-clock is logged (PRED_TIMING lines);
# existing predictions are skipped (restart-safe).
#SBATCH -A gerstein
#SBATCH -p pi_gerstein_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:40:00
#SBATCH --requeue
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
EGFR=/gpfs/gibbs/pi/gerstein/yj329/EGFR            # READ-ONLY toolchain
cd "$TNF"
: "${TAG:?set TAG}"; : "${INDIR:?set INDIR}"
case "$INDIR" in /*) ;; *) INDIR="$TNF/$INDIR";; esac
SEED=${SEED:-1}; DS=${DIFFUSION_SAMPLES:-1}; REC=${RECYCLING:-3}; SAMP=${SAMPLING:-200}
OUT=$TNF/validation/$TAG; mkdir -p "$OUT" "$TNF/logs"

if ! "$TNF/environment/venv_analysis/bin/python" "$TNF/scripts/ledger.py" check --limit "${GPU_HOURS_LIMIT:-1000000}"; then
  echo "BUDGET_GUARD: cumulative GPU-hours >= limit; refusing to run"; exit 3
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
CACHE=$TNF/environment/cache
export HF_HOME=$CACHE/hf XDG_CACHE_HOME=$CACHE/xdg TORCH_HOME=$CACHE/torch TRITON_CACHE_DIR=$CACHE/triton NUMBA_CACHE_DIR=$CACHE/numba TMPDIR=$CACHE/tmp
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$NUMBA_CACHE_DIR" "$TMPDIR"
BOLTZ=$EGFR/tools/boltz_venv/bin/boltz
BCACHE=$EGFR/tools/boltz_cache

echo "JOB_START host=$(hostname) job=${SLURM_JOB_ID:-none} utc=$(date -u +%FT%TZ) tag=$TAG indir=$INDIR seed=$SEED samples=$DS recycling=$REC sampling=$SAMP"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
BZPY=$EGFR/tools/boltz_venv/bin/python
if ! "$BZPY" -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo -e "${SLURM_JOB_ID:-0}\t$(hostname)\t${CUDA_VISIBLE_DEVICES:-}\t$(date -u +%FT%TZ)" >> "$TNF/logs/bad_gpu_events.tsv"
  echo "BAD_GPU: no usable CUDA device on $(hostname) (restart count ${SLURM_RESTART_COUNT:-0}); requeueing"
  if [ "${SLURM_RESTART_COUNT:-0}" -lt 30 ]; then sleep 60; scontrol requeue "${SLURM_JOB_ID}"; exit 0; else exit 4; fi
fi
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 5 > "$OUT/gpu_mem_${SLURM_JOB_ID:-0}.csv" &
SMI_PID=$!; trap 'kill $SMI_PID 2>/dev/null' EXIT

RC_ALL=0
for Y in "$INDIR"/*.yaml; do
  N=$(basename "$Y" .yaml)
  if ls "$OUT"/boltz_results_"$N"/predictions/"$N"/*_model_0.cif >/dev/null 2>&1; then echo "SKIP existing $N"; continue; fi
  t0=$(date +%s)
  "$BOLTZ" predict "$Y" --out_dir "$OUT" --cache "$BCACHE" --model boltz2 --accelerator gpu --devices 1 \
      --diffusion_samples "$DS" --recycling_steps "$REC" --sampling_steps "$SAMP" --seed "$SEED" \
      --output_format mmcif --write_full_pae --num_workers 1 --no_kernels
  rc=$?; t1=$(date +%s)
  echo "PRED_TIMING name=$N rc=$rc seconds=$((t1-t0)) utc=$(date -u +%FT%TZ)"
  echo -e "${SLURM_JOB_ID:-0}\t$N\t$rc\t$((t1-t0))" >> "$OUT/pred_timing.tsv"
  [ $rc -ne 0 ] && RC_ALL=$rc
done
PEAK=$(awk -F', ' 'NR>1{gsub(" MiB","",$2); if($2+0>m)m=$2+0} END{print m}' "$OUT/gpu_mem_${SLURM_JOB_ID:-0}.csv")
echo "PEAK_GPU_MEM_MiB=$PEAK"
echo "JOB_END utc=$(date -u +%FT%TZ) rc=$RC_ALL"
exit $RC_ALL
