#!/bin/bash
# TNF-alpha AF2-multimer v3 re-prediction of binder + TNF trimer (human + mouse), 1 GPU, offline, via scripts/validate/af2_multimer_check.py
# Usage:
#   sbatch -J af2mm_<tag> -t 01:00:00 --export=ALL,DESIGNS=tables/<in>.tsv,TAG=<tag> jobs/af2mm_check.sbatch
# NOTE list-valued variables (SPECIES, MODES, MODELS) must be given with ";" instead of "," because sbatch --export splits at commas.
# Env: DESIGNS (TSV with design_id, sequence [, epitope_id]; relative to the project root or absolute)   TAG (output name: tables/af2mm_<TAG>.tsv, validation/af2mm/<TAG>/)
#      SPECIES (default human,mouse)  MODES (default fused_template; also chains_template, chains_notemplate)  MODELS (default model_1_multimer_v3,model_2_multimer_v3)
#      RECYCLES (default 3)  SEED (default 0)  EXTRA (extra args for the predict stage, e.g. "--limit 3")
# Restart-safe: finished predictions (validation/af2mm/<TAG>/raw/*.npz) are skipped, the metrics stage is re-run from all npz files at the end.
# ~560-residue complexes: ~16 GB host memory is enough; GPU memory is logged (nvidia-smi 2 s samples + JAX peak_bytes_in_use per prediction).
#SBATCH -A gerstein
#SBATCH -p pi_gerstein_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 3
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
cd "$TNF"
: "${DESIGNS:?set DESIGNS}"; : "${TAG:?set TAG}"
case "$DESIGNS" in /*) IN=$DESIGNS;; *) IN=$TNF/$DESIGNS;; esac
[ -f "$IN" ] || { echo "NO_INPUT $IN"; exit 2; }
SPECIES=${SPECIES:-human,mouse}; MODES=${MODES:-fused_template}; MODELS=${MODELS:-model_1_multimer_v3,model_2_multimer_v3}
RECYCLES=${RECYCLES:-3}; SEED=${SEED:-0}; EXTRA=${EXTRA:-}
# sbatch --export splits values at commas: pass list-valued variables with ";" (e.g. MODELS="model_1_multimer_v3;model_2_multimer_v3"); converted here
SPECIES=${SPECIES//;/,}; MODES=${MODES//;/,}; MODELS=${MODELS//;/,}; EXTRA=${EXTRA//;/ }
OUTDIR=$TNF/validation/af2mm/$TAG; mkdir -p "$OUTDIR"

source "$TNF/environment/gpu_env.sh"
use_bc2_env
export JAX_COMPILATION_CACHE_DIR="$TNF_CACHE/jax"
HOST=$(hostname -s)
echo "JOB_START host=$HOST job=${SLURM_JOB_ID:-none} utc=$(date -u +%FT%TZ) tag=$TAG designs=$IN restart=${SLURM_RESTART_COUNT:-0} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# faulty-GPU guard (coordinator note): JAX must see a GPU (the BC2 venv has no torch)
GPU_OK() { "$BC2_VENV/bin/python" -c "import sys,jax; sys.exit(0 if jax.default_backend()=='gpu' and len(jax.devices())>=1 else 1)" 2>/dev/null; }
if ! GPU_OK; then
  echo -e "${SLURM_JOB_ID:-0}\t$HOST\t${CUDA_VISIBLE_DEVICES:-}\t$(date -u +%FT%TZ)" >> "$TNF/logs/bad_gpu_events.tsv"
  echo "BAD_GPU: no usable CUDA device for JAX on $HOST (restart count ${SLURM_RESTART_COUNT:-0}); requeueing"
  if [ "${SLURM_RESTART_COUNT:-0}" -lt 30 ]; then sleep 60; scontrol requeue "${SLURM_JOB_ID}"; exit 0; else exit 4; fi
fi
if ! "$TNF_PY" "$TNF/scripts/ledger.py" check --limit "${GPU_HOURS_LIMIT:-1000000}" >/dev/null 2>&1; then echo "BUDGET_GUARD: limit reached"; exit 3; fi

# per-TAG mutual exclusion (independent review 2026-10-08: two jobs with the same TAG wrote the same raw/ directory): mkdir is atomic; a lock whose owner job is gone is stale and taken over
LOCKDIR="$OUTDIR/.lock"
if ! mkdir "$LOCKDIR" 2>/dev/null; then
  OWNER=$(cat "$LOCKDIR/owner" 2>/dev/null || echo none)
  if [ "$OWNER" != "none" ] && squeue -h -j "$OWNER" -o %T 2>/dev/null | grep -qE "RUNNING|COMPLETING"; then
    echo "TAG_LOCKED: job $OWNER is running TAG $TAG; this job (${SLURM_JOB_ID:-0}) exits without doing anything"; exit 0
  fi
  echo "stale lock (owner $OWNER not running): taking over"; rm -f "$LOCKDIR/owner"
else
  :
fi
echo "${SLURM_JOB_ID:-0}" > "$LOCKDIR/owner"
trap 'rm -f "$LOCKDIR/owner"; rmdir "$LOCKDIR" 2>/dev/null; kill $SMI_PID 2>/dev/null' EXIT
MEMLOG="$OUTDIR/gpu_mem_${SLURM_JOB_ID:-0}.csv"
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu --format=csv -l 2 > "$MEMLOG" &
SMI_PID=$!
trap 'rm -f "$LOCKDIR/owner"; rmdir "$LOCKDIR" 2>/dev/null; kill $SMI_PID 2>/dev/null' EXIT

# JAX/XLA intermittently dies with 'Failed to launch CUDA graph: CUDA_ERROR_UNKNOWN' (seen on A100 and RTX3090 nodes, 20+ jobs, 2026-10-06/07): disable XLA command buffers (CUDA graphs)
# and re-run the predict stage up to 8 times; finished predictions (raw/*.npz) are skipped, so every retry only does the remaining work.
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_command_buffer="
t0=$(date +%s)
rc=1
for attempt in 1 2 3 4 5 6 7 8; do
  n0=$(ls "$OUTDIR"/raw/*.npz 2>/dev/null | wc -l)
  "$BC2_VENV/bin/python" "$TNF/scripts/validate/af2_multimer_check.py" predict --designs "$IN" --outdir "$OUTDIR" --species "$SPECIES" --modes "$MODES" \
      --models "$MODELS" --recycles "$RECYCLES" --seed "$SEED" $EXTRA
  rc=$?
  echo "PREDICT_ATTEMPT $attempt rc=$rc npz_before=$n0 npz_after=$(ls "$OUTDIR"/raw/*.npz 2>/dev/null | wc -l) utc=$(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && break
  sleep 5
done
t1=$(date +%s)
echo "PREDICT_EXIT rc=$rc seconds=$((t1-t0)) utc=$(date -u +%FT%TZ)"
kill $SMI_PID 2>/dev/null
PEAK=$(awk -F', ' 'NR>1{v=$3; gsub(" MiB","",v); if(v+0>m)m=v+0} END{print m+0}' "$MEMLOG")
echo "PEAK_GPU_MEM_MiB=$PEAK"
if [ $rc -eq 0 ] || ls "$OUTDIR"/raw/*.npz >/dev/null 2>&1; then
  "$TNF_PY" "$TNF/scripts/validate/af2_multimer_check.py" metrics --outdir "$OUTDIR" --designs "$IN" --out "$TNF/tables/af2mm_${TAG}.tsv"
  echo "METRICS_EXIT rc=$?"
fi
echo -e "${SLURM_JOB_ID:-0}\t$HOST\t$(date -u +%FT%TZ)\t$rc\t$((t1-t0))\t$PEAK\t$TAG" >> "$OUTDIR/job_history.tsv"
echo "JOB_END utc=$(date -u +%FT%TZ)"
exit $rc
