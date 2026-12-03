#!/bin/bash
# Track 'mouse' GPU worker: takes tasks (Boltz-2 or AF2 factor runs) one by one from work/mouse_diag/queue/tasks.tsv until the queue is empty.
# Submit up to THREE of these (track limit: <= 3 GPUs at a time):   sbatch scripts/mouse_diag/mdiag_worker.sbatch
# Claim protocol: scripts/mouse_diag/queue_pick.py. Every task is restart-safe (finished predictions are skipped), a task that fails twice is parked in queue/failed/.
# Boltz-2 tasks reproduce jobs/boltz_validate.sbatch (flags unchanged), AF2 tasks reproduce jobs/af2mm_check.sbatch (XLA workaround and retry loop kept) through the
# mouse-track copy of the checker; outputs go to validation/mouse_diag/<tag> (Boltz) and validation/mouse_diag/af2/<tag> + tables/mouse_diag_af2_<tag>.tsv (AF2).
#SBATCH -A gerstein
#SBATCH -p pi_gerstein_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -J mdiag_worker
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
cd "$TNF"
source "$TNF/environment/gpu_env.sh"
Q=$TNF/work/mouse_diag/queue
JOB=${SLURM_JOB_ID:-0}
mkdir -p "$Q/claim" "$Q/done" "$Q/failed" "$TNF/logs"
HOST=$(hostname -s)
echo "WORKER_START host=$HOST job=$JOB utc=$(date -u +%FT%TZ) restart=${SLURM_RESTART_COUNT:-0} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if ! "$TNF_PY" "$TNF/scripts/ledger.py" check --limit "${GPU_HOURS_LIMIT:-1000000}" >/dev/null 2>&1; then echo "BUDGET_GUARD: limit reached"; exit 3; fi

# faulty-GPU guard (one A100 slot on r813u29n03 is faulty): both frameworks must see the GPU, otherwise requeue (event log: logs/bad_gpu_events.tsv)
BAD=0
"$BOLTZ2_VENV/bin/python" -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || BAD=1
"$BC2_VENV/bin/python" -c "import sys,jax; sys.exit(0 if jax.default_backend()=='gpu' and len(jax.devices())>=1 else 1)" 2>/dev/null || BAD=1
if [ "$BAD" -ne 0 ]; then
  echo -e "${JOB}\t$HOST\t${CUDA_VISIBLE_DEVICES:-}\t$(date -u +%FT%TZ)" >> "$TNF/logs/bad_gpu_events.tsv"
  echo "BAD_GPU: torch or JAX cannot use the GPU on $HOST (restart count ${SLURM_RESTART_COUNT:-0}); requeueing"
  if [ "${SLURM_RESTART_COUNT:-0}" -lt 30 ]; then sleep 60; scontrol requeue "${JOB}"; exit 0; else exit 4; fi
fi
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 10 > "$TNF/logs/mdiag_worker_${JOB}_gpumem.csv" &
SMI_PID=$!; trap 'kill $SMI_PID 2>/dev/null' EXIT

run_boltz() {      # uses TAG SEED REC SAMP SAMPLES INPUTS
  local OUT=$TNF/validation/mouse_diag/$TAG IND=$TNF/$INPUTS rc_all=0 Y N t0 t1 rc
  mkdir -p "$OUT"
  for Y in "$IND"/*.yaml; do
    N=$(basename "$Y" .yaml)
    if ls "$OUT"/boltz_results_"$N"/predictions/"$N"/*_model_$((SAMPLES-1)).cif >/dev/null 2>&1; then continue; fi
    t0=$(date +%s)
    "$BOLTZ2_BIN" predict "$Y" --out_dir "$OUT" --cache "$BOLTZ2_CACHE" --model boltz2 --accelerator gpu --devices 1 \
        --diffusion_samples "$SAMPLES" --recycling_steps "$REC" --sampling_steps "$SAMP" --seed "$SEED" \
        --output_format mmcif --write_full_pae --num_workers 1 --no_kernels
    rc=$?; t1=$(date +%s)
    echo "PRED_TIMING tag=$TAG name=$N rc=$rc seconds=$((t1-t0)) utc=$(date -u +%FT%TZ)"
    echo -e "${JOB}\t$N\t$rc\t$((t1-t0))" >> "$OUT/pred_timing.tsv"
    [ $rc -ne 0 ] && rc_all=$rc
  done
  # every expected prediction must exist
  for Y in "$IND"/*.yaml; do
    N=$(basename "$Y" .yaml)
    ls "$OUT"/boltz_results_"$N"/predictions/"$N"/*_model_$((SAMPLES-1)).cif >/dev/null 2>&1 || { echo "MISSING $N"; rc_all=5; }
  done
  return $rc_all
}

run_af2() {        # uses TAG SEED REC INPUTS EXTRA
  local OUTDIR=$TNF/validation/mouse_diag/af2/$TAG IN=$TNF/$INPUTS rc=1 attempt
  mkdir -p "$OUTDIR"
  export JAX_COMPILATION_CACHE_DIR="$TNF_CACHE/jax"
  # JAX/XLA intermittently dies with 'Failed to launch CUDA graph: CUDA_ERROR_UNKNOWN': disable XLA command buffers and retry (finished raw/*.npz are skipped)
  export XLA_FLAGS="${XLA_FLAGS_ORIG:-} --xla_gpu_enable_command_buffer="
  for attempt in 1 2 3 4 5 6 7 8; do
    "$BC2_VENV/bin/python" "$TNF/scripts/mouse_diag/af2_multimer_check_diag.py" predict --designs "$IN" --outdir "$OUTDIR" --recycles "$REC" --seed "$SEED" $EXTRA
    rc=$?
    echo "PREDICT_ATTEMPT tag=$TAG attempt=$attempt rc=$rc npz=$(ls "$OUTDIR"/raw/*.npz 2>/dev/null | wc -l) utc=$(date -u +%FT%TZ)"
    [ $rc -eq 0 ] && break
    sleep 5
  done
  if [ $rc -eq 0 ]; then
    "$TNF_PY" "$TNF/scripts/mouse_diag/af2_multimer_check_diag.py" metrics --outdir "$OUTDIR" --designs "$IN" --out "$TNF/tables/mouse_diag_af2_${TAG}.tsv" || rc=6
  fi
  unset XLA_FLAGS
  return $rc
}

while true; do
  LINE=$("$TNF_PY" "$TNF/scripts/mouse_diag/queue_pick.py" --queue "$Q" --job "$JOB") || break
  [ -z "$LINE" ] && break
  IFS=$'\t' read -r KIND TAG FACTOR SEED REC SAMP SAMPLES INPUTS EXTRA HOURS <<< "$LINE"
  [ "$EXTRA" = "-" ] && EXTRA=""        # '-' is the placeholder of an empty field (tab is IFS whitespace: empty fields would collapse)
  echo "TASK_START kind=$KIND tag=$TAG factor=$FACTOR seed=$SEED recycling=$REC sampling=$SAMP samples=$SAMPLES inputs=$INPUTS extra='${EXTRA:-}' utc=$(date -u +%FT%TZ)"
  t0=$(date +%s)
  if [ "$KIND" = boltz ]; then run_boltz; rc=$?; elif [ "$KIND" = af2 ]; then run_af2; rc=$?; else echo "unknown kind $KIND"; rc=9; fi
  echo "TASK_END tag=$TAG rc=$rc seconds=$(( $(date +%s) - t0 )) utc=$(date -u +%FT%TZ)"
  if [ $rc -eq 0 ]; then
    touch "$Q/done/$TAG"
  else
    n=$(( $(cat "$Q/claim/$TAG/fails" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$Q/claim/$TAG/fails"
    if [ "$n" -ge 2 ]; then touch "$Q/failed/$TAG"; echo "TASK_FAILED_TWICE $TAG"; else rm -f "$Q/claim/$TAG/owner"; fi
  fi
done
echo "WORKER_END job=$JOB utc=$(date -u +%FT%TZ) (queue empty or nothing claimable)"
