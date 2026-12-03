#!/bin/bash
# run_free_state.sbatch - Boltz-2 2.2.1 predictions of the FREE BINDER MONOMER
# (single chain Z, no template, msa: empty) for the free-state pKa sources of the pH analysis.
# Modelled on jobs/boltz_validate.sbatch (same venv, same cache, same flags) with two differences:
#   (1) one YAML per design, several SEEDS in one job (output stem gets a per-seed suffix so nothing is overwritten);
#   (2) output root validation/monomers/<design>__binder__monomer__s<seed>/ (owned by D3).
# Boltz-2 has NO pH input: a monomer prediction is a free-state CONFORMATION source, not a pH prediction.
# Usage: sbatch --export=ALL,INDIR=work/quality/v3/D3/monomer_yaml,SEEDS="1 2 3" scripts/quality/run_free_state.sbatch
#SBATCH -A gerstein
#SBATCH -p pi_gerstein_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
EGFR=/gpfs/gibbs/pi/gerstein/yj329/EGFR            # READ-ONLY toolchain
cd "$TNF"
INDIR=${INDIR:-work/quality/v3/D3/monomer_yaml}
case "$INDIR" in /*) ;; *) INDIR="$TNF/$INDIR";; esac
SEEDS=${SEEDS:-"1 2 3"}; DS=${DIFFUSION_SAMPLES:-1}; REC=${RECYCLING:-3}; SAMP=${SAMPLING:-200}
OUT=$TNF/validation/monomers; mkdir -p "$OUT" "$TNF/logs"

if ! "$TNF/environment/venv_analysis/bin/python" "$TNF/scripts/ledger.py" check --limit "${GPU_HOURS_LIMIT:-1000000}"; then
  echo "BUDGET_GUARD: cumulative GPU-hours >= limit; refusing to run"; exit 3
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
CACHE=$TNF/environment/cache
export HF_HOME=$CACHE/hf XDG_CACHE_HOME=$CACHE/xdg TORCH_HOME=$CACHE/torch TRITON_CACHE_DIR=$CACHE/triton NUMBA_CACHE_DIR=$CACHE/numba TMPDIR=$CACHE/tmp
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$NUMBA_CACHE_DIR" "$TMPDIR"
BOLTZ=$EGFR/tools/boltz_venv/bin/boltz
BCACHE=$EGFR/tools/boltz_cache
BZPY=$EGFR/tools/boltz_venv/bin/python

echo "JOB_START host=$(hostname) job=${SLURM_JOB_ID:-none} utc=$(date -u +%FT%TZ) indir=$INDIR seeds=$SEEDS samples=$DS recycling=$REC sampling=$SAMP"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ! "$BZPY" -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo -e "${SLURM_JOB_ID:-0}\t$(hostname)\t${CUDA_VISIBLE_DEVICES:-}\t$(date -u +%FT%TZ)" >> "$TNF/logs/bad_gpu_events.tsv"
  echo "BAD_GPU: no usable CUDA device on $(hostname) (restart count ${SLURM_RESTART_COUNT:-0}); requeueing"
  if [ "${SLURM_RESTART_COUNT:-0}" -lt 30 ]; then sleep 60; scontrol requeue "${SLURM_JOB_ID}"; exit 0; else exit 4; fi
fi
WD=$CACHE/tmp/d3_monomers_${SLURM_JOB_ID:-0}; mkdir -p "$WD"
RC_ALL=0
for Y in "$INDIR"/*.yaml; do
  B=$(basename "$Y" .yaml)
  for S in $SEEDS; do
    N="${B}__s${S}"
    if ls "$OUT"/boltz_results_"$N"/predictions/"$N"/*_model_0.cif >/dev/null 2>&1; then echo "SKIP existing $N"; continue; fi
    cp "$Y" "$WD/$N.yaml"           # the output directory is boltz_results_<stem>, so the stem must carry the seed
    t0=$(date +%s)
    "$BOLTZ" predict "$WD/$N.yaml" --out_dir "$OUT" --cache "$BCACHE" --model boltz2 --accelerator gpu --devices 1 \
        --diffusion_samples "$DS" --recycling_steps "$REC" --sampling_steps "$SAMP" --seed "$S" \
        --output_format mmcif --num_workers 1 --no_kernels
    rc=$?; t1=$(date +%s)
    # boltz exits 0 even when the input was skipped (reports/ph_boltz_hip_feasibility.md section 4.2) -> check the file
    if ls "$OUT"/boltz_results_"$N"/predictions/"$N"/*_model_0.cif >/dev/null 2>&1; then ok=1; else ok=0; RC_ALL=9; fi
    echo "PRED_TIMING name=$N rc=$rc seconds=$((t1-t0)) cif_present=$ok utc=$(date -u +%FT%TZ)"
    echo -e "${SLURM_JOB_ID:-0}\t$N\t$rc\t$((t1-t0))\t$ok" >> "$OUT/pred_timing.tsv"
    [ $rc -ne 0 ] && RC_ALL=$rc
  done
done
rm -rf "$WD"
echo "JOB_END utc=$(date -u +%FT%TZ) rc=$RC_ALL"
exit $RC_ALL
