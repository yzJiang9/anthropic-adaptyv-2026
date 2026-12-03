#!/bin/bash
# TNF-alpha BoltzGen driver (1 GPU, lab partition). NOT submitted automatically.
# Usage (override resources on the command line when needed):
#   sbatch -J tnf_bg_probe -t 00:25:00 \
#     --export=ALL,TAG=probe_E1,SPECS="configs/specs/E1_human.yaml",NDES=6,BUDGET=6,DBS=6 jobs/boltzgen_run.sbatch
# Required env: TAG (output dir name under designs_raw/), SPECS (space-separated yaml paths, relative to project root or absolute)
# Optional env: NDES (default 6) BUDGET (default 6) DBS (diffusion_batch_size, default 3) EXTRA (extra args for 'boltzgen run')
#               ALPHA (default 0.2), STEPS (default 'design inverse_folding design_folding folding analysis filtering')
# analysis num_processes=4: BoltzGen's analysis step defaults to min(32, node cores) spawn processes, which caused the EGFR OOM kills (tools audit E10/E41).
# Every step is run as its own 'boltzgen run --steps <step> --reuse' call so wall-clock per step is logged (STEP_TIMING lines).
#SBATCH -A gerstein
#SBATCH -p pi_gerstein_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH --requeue
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.err
set -uo pipefail

TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
EGFR=/gpfs/gibbs/pi/gerstein/yj329/EGFR            # READ-ONLY toolchain (venv + weights)
cd "$TNF"

: "${TAG:?set TAG}"; : "${SPECS:?set SPECS}"
NDES=${NDES:-6}; BUDGET=${BUDGET:-6}; DBS=${DBS:-3}; ALPHA=${ALPHA:-0.2}; EXTRA=${EXTRA:-}
STEPS=${STEPS:-design inverse_folding design_folding folding analysis filtering}
OUT=$TNF/designs_raw/$TAG
mkdir -p "$OUT" "$TNF/logs"

# --- budget guard: refuse to start when the recorded cumulative GPU-hours already reached the pilot limit ---
if ! "$TNF/environment/venv_analysis/bin/python" "$TNF/scripts/ledger.py" check --limit "${GPU_HOURS_LIMIT:-1000000}"; then
  echo "BUDGET_GUARD: cumulative GPU-hours >= limit; refusing to run"; exit 3
fi

# --- offline, no writes into the EGFR toolchain ---
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CACHE=$TNF/environment/cache
export HF_HOME=$CACHE/hf HUGGINGFACE_HUB_CACHE=$CACHE/hf/hub TORCH_HOME=$CACHE/torch XDG_CACHE_HOME=$CACHE/xdg
export TRITON_CACHE_DIR=$CACHE/triton NUMBA_CACHE_DIR=$CACHE/numba UV_CACHE_DIR=$CACHE/uv TMPDIR=$CACHE/tmp
mkdir -p "$HF_HOME" "$TORCH_HOME" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$NUMBA_CACHE_DIR" "$UV_CACHE_DIR" "$TMPDIR"
MODELS=$EGFR/tools/cache_boltzgen/models
source "$EGFR/tools/boltzgen_venv/bin/activate"

echo "JOB_START host=$(hostname) job=${SLURM_JOB_ID:-none} utc=$(date -u +%FT%TZ) tag=$TAG ndes=$NDES budget=$BUDGET dbs=$DBS alpha=$ALPHA"
echo "SPECS=$SPECS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python - <<'PY'
import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.version.cuda, "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
PY
# --- faulty-GPU guard: one A100 slot on r813u29n03 (PCI 0000:31:00.0) fails with 'Unable to determine the device handle'; requeue instead of burning the job ---
GPU_OK() { "$1" -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; }
if ! GPU_OK python; then
  echo -e "${SLURM_JOB_ID:-0}\t$(hostname)\t${CUDA_VISIBLE_DEVICES:-}\t$(date -u +%FT%TZ)" >> "$TNF/logs/bad_gpu_events.tsv"
  echo "BAD_GPU: no usable CUDA device on $(hostname) (restart count ${SLURM_RESTART_COUNT:-0}); requeueing"
  if [ "${SLURM_RESTART_COUNT:-0}" -lt 30 ]; then sleep 60; scontrol requeue "${SLURM_JOB_ID}"; exit 0; else exit 4; fi
fi
boltzgen --version
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 5 > "$OUT/gpu_mem_${SLURM_JOB_ID:-0}.csv" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null' EXIT

SPEC_ARGS=()
for s in $SPECS; do case "$s" in /*) SPEC_ARGS+=("$s");; *) SPEC_ARGS+=("$TNF/$s");; esac; done

RC_ALL=0
for STEP in $STEPS; do
  t0=$(date +%s)
  boltzgen run "${SPEC_ARGS[@]}" --output "$OUT" --protocol protein-anything \
    --num_designs "$NDES" --budget "$BUDGET" --alpha "$ALPHA" --diffusion_batch_size "$DBS" \
    --inverse_fold_avoid C --cache "$MODELS" --devices 1 --num_workers 2 --reuse \
    --config analysis num_processes=4 \
    --steps "$STEP" $EXTRA
  rc=$?; t1=$(date +%s)
  echo "STEP_TIMING step=$STEP rc=$rc seconds=$((t1-t0)) utc=$(date -u +%FT%TZ)"
  echo -e "${SLURM_JOB_ID:-0}\t$STEP\t$rc\t$((t1-t0))" >> "$OUT/step_timing.tsv"
  if [ $rc -ne 0 ]; then RC_ALL=$rc; echo "STEP_FAILED step=$STEP rc=$rc (continuing only for analysis-free steps is NOT done; stopping)"; break; fi
done
PEAK=$(awk -F', ' 'NR>1{gsub(" MiB","",$2); if($2+0>m)m=$2+0} END{print m}' "$OUT/gpu_mem_${SLURM_JOB_ID:-0}.csv")
echo "PEAK_GPU_MEM_MiB=$PEAK"
echo "JOB_END utc=$(date -u +%FT%TZ) rc=$RC_ALL"
exit $RC_ALL
