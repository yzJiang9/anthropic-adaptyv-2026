#!/bin/bash
# Interface-aware ProteinMPNN redesign (pH-motivated biases, acid-OFF). Default: 1 GPU on the lab partition; CPU variant at the bottom of this header.
# NOT submitted automatically. Restart-safe: plan files and finished (complex, strategy, temperature) shards are kept; re-submitting the same RUN_TAG resumes.
#
# GPU (default; any GPU type, <= 4 h):
#   sbatch -J tnf_mpnn -t 00:30:00 \
#     --export=ALL,RUN_TAG=test1,COMPLEXES=work/mpnn/test1/complexes.tsv,STRATEGIES=S0+S1+S2+S3+S4,NSEQ=32 jobs/mpnn_redesign.sbatch
# CPU (no model is too heavy for it; much slower than a GPU, see reports/mpnn_notes.md for measured sequences/min):
#   sbatch -A gerstein -p day --gres=none -c 8 --mem=32G -J tnf_mpnn_cpu -t 02:00:00 \
#     --export=ALL,DEVICE=cpu,RUN_TAG=test1cpu,COMPLEXES=...,NSEQ=32 jobs/mpnn_redesign.sbatch
#
# Required env : RUN_TAG    name of the run -> work/mpnn/$RUN_TAG
#                COMPLEXES  TSV (path relative to the project root or absolute) with columns
#                           tag, complex_cif, binder_chain, target_chains (comma list), [parent_id], [target_species], [binder_sequence]
# NOTE: sbatch --export splits on commas, so list-valued variables (STRATEGIES, TEMPS) must be written with '+' (or ':' / ';'): STRATEGIES=S0+S1+S3, TEMPS=0.1+0.2.
#       Plain commas are accepted when the variable is set in the shell before 'sbatch --export=ALL' instead.
# Optional env : STRATEGIES (default S0+S1+S2+S3+S4; also S4c = S4 control, S5 = Arg/Lys facing target His)   NSEQ (default 32 accepted sequences per complex x strategy x temperature)
#                TEMPS (default 0.2; list with '+', MPNN sampling temperature 0.1-0.3 recommended)   OVERSAMPLE (default 1.5)   BATCH (default 16)   SEED (default 1)
#                MAX_HIS_FRAC (default 0.12)   OUT_PREFIX (default tables/mpnn_$RUN_TAG: writes _variants.tsv _comparison.tsv _qc.tsv _his_distribution.tsv)
#                REGISTRY (default tables/mpnn_registry.tsv; '' = do not register; the shared tables/designs_registry.tsv only if given explicitly)
#                HIS_BIAS / RK_BIAS / HPHOB_PENALTY (plan-stage bias strengths in MPNN logit units, defaults 2.0 / 3.0 / 1.0; odds factor exp(bias/T); dose-response in
#                tables/mpnn_sweep_hb*_comparison.tsv and reports/mpnn_notes.md), PLAN_ARGS (other plan-stage arguments, e.g. "--partner-filter all"),
#                FORCE_PLAN=1 (rebuild plans; plans are otherwise kept, so use a NEW RUN_TAG when you change bias parameters), DEVICE=gpu|cpu
# Stages: plan [$TNF_PY, seconds] -> sample [BindCraft module python: jax + ColabDesign, offline] -> collect [$TNF_PY: QC, registry, TSVs].
#SBATCH -A gerstein
#SBATCH -p pi_gerstein_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
cd "$TNF"
: "${RUN_TAG:?set RUN_TAG}"; : "${COMPLEXES:?set COMPLEXES}"
DEVICE=${DEVICE:-gpu}
STRATEGIES=${STRATEGIES:-S0,S1,S2,S3,S4}; STRATEGIES=${STRATEGIES//[+:;]/,}; TEMPS=${TEMPS:-0.2}; TEMPS=${TEMPS//[+:;]/,}; NSEQ=${NSEQ:-32}; OVERSAMPLE=${OVERSAMPLE:-1.5}; BATCH=${BATCH:-16}; SEED=${SEED:-1}
MAX_HIS_FRAC=${MAX_HIS_FRAC:-0.12}; OUT_PREFIX=${OUT_PREFIX:-tables/mpnn_$RUN_TAG}; REGISTRY=${REGISTRY-tables/mpnn_registry.tsv}; PLAN_ARGS=${PLAN_ARGS:-}
[ -n "${HIS_BIAS:-}" ] && PLAN_ARGS="$PLAN_ARGS --his-bias $HIS_BIAS"
[ -n "${RK_BIAS:-}" ] && PLAN_ARGS="$PLAN_ARGS --rk-bias $RK_BIAS"
[ -n "${HPHOB_PENALTY:-}" ] && PLAN_ARGS="$PLAN_ARGS --hphob-penalty $HPHOB_PENALTY"
RUN_DIR=$TNF/work/mpnn/$RUN_TAG
mkdir -p "$RUN_DIR" "$TNF/logs"
case "$COMPLEXES" in /*) ;; *) COMPLEXES="$TNF/$COMPLEXES";; esac

echo "JOB_START host=$(hostname) job=${SLURM_JOB_ID:-none} restart=${SLURM_RESTART_COUNT:-0} utc=$(date -u +%FT%TZ) device=$DEVICE run=$RUN_TAG strategies=$STRATEGIES nseq=$NSEQ temps=$TEMPS"

# --- offline environment, caches inside the project, nothing written to ~ or to the read-only toolchains ---
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CACHE=$TNF/environment/cache
export XDG_CACHE_HOME=$CACHE/xdg TMPDIR=$CACHE/tmp JAX_COMPILATION_CACHE_DIR=$CACHE/jax NUMBA_CACHE_DIR=$CACHE/numba MPLCONFIGDIR=$CACHE/mpl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR" "$JAX_COMPILATION_CACHE_DIR" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
TNF_PY=$TNF/environment/venv_analysis/bin/python
SCRIPT=$TNF/scripts/design/mpnn_redesign.py

if [ "$DEVICE" = "gpu" ]; then
  if ! "$TNF_PY" "$TNF/scripts/ledger.py" check --limit "${GPU_HOURS_LIMIT:-1000000}"; then
    echo "BUDGET_GUARD: cumulative GPU-hours >= limit; refusing to run"; exit 3
  fi
fi

# --- stage 1: plan (CPU, seconds) ---
PF=""; [ "${FORCE_PLAN:-0}" = "1" ] && PF="--force"
"$TNF_PY" -I "$SCRIPT" plan --complexes "$COMPLEXES" --run-dir "$RUN_DIR" --strategies "$STRATEGIES" $PF $PLAN_ARGS || { echo "PLAN_FAILED"; exit 2; }

# --- stage 2: sample (BindCraft module python) ---
type module >/dev/null 2>&1 || source /etc/profile.d/z01_lmodinit.sh
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0 >/dev/null 2>&1 || { echo "MODULE_LOAD_FAILED"; exit 2; }
MPY=$(command -v python)
echo "module python: $MPY ($($MPY --version 2>&1))"
if [ "$DEVICE" = "gpu" ]; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  # faulty-GPU guard (one A100 slot on r813u29n03, PCI 0000:31:00.0, fails with 'Unable to determine the device handle'): this module has jax, not torch,
  # so the check initialises jax on the GPU and runs one op; on failure log the event and requeue (same pattern as jobs/boltzgen_run.sbatch).
  if ! "$MPY" -c "import sys, jax, jax.numpy as jnp; g=[d for d in jax.devices() if d.platform=='gpu']; sys.exit(0 if g and float(jnp.ones(4).sum())==4.0 else 1)" 2>/dev/null; then
    echo -e "${SLURM_JOB_ID:-0}\t$(hostname)\t${CUDA_VISIBLE_DEVICES:-}\t$(date -u +%FT%TZ)" >> "$TNF/logs/bad_gpu_events.tsv"
    echo "BAD_GPU: no usable CUDA device for jax on $(hostname) (restart count ${SLURM_RESTART_COUNT:-0}); requeueing"
    if [ "${SLURM_RESTART_COUNT:-0}" -lt 30 ]; then sleep 60; scontrol requeue "${SLURM_JOB_ID}"; exit 0; else exit 4; fi
  fi
  nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 10 > "$RUN_DIR/gpu_mem_${SLURM_JOB_ID:-0}.csv" &
  SMI_PID=$!; trap 'kill $SMI_PID 2>/dev/null' EXIT
else
  export JAX_PLATFORMS=cpu
fi
"$MPY" "$SCRIPT" sample --run-dir "$RUN_DIR" --n "$NSEQ" --temps "$TEMPS" --oversample "$OVERSAMPLE" --batch "$BATCH" --seed "$SEED" --strategies "$STRATEGIES"
RC=$?
[ $RC -ne 0 ] && { echo "SAMPLE_FAILED rc=$RC"; exit $RC; }
[ "$DEVICE" = "gpu" ] && echo "PEAK_GPU_MEM_MiB=$(awk -F', ' 'NR>1{gsub(" MiB","",$2); if($2+0>m)m=$2+0} END{print m}' "$RUN_DIR/gpu_mem_${SLURM_JOB_ID:-0}.csv")"

# --- stage 3: collect (CPU) ---
"$TNF_PY" -I "$SCRIPT" collect --run-dir "$RUN_DIR" --out-prefix "$OUT_PREFIX" --n "$NSEQ" --temps "$TEMPS" --max-his-frac "$MAX_HIS_FRAC" --strategies "$STRATEGIES" --registry "$REGISTRY" --run-tag "$RUN_TAG"
RC=$?
echo "JOB_END utc=$(date -u +%FT%TZ) rc=$RC"
exit $RC
