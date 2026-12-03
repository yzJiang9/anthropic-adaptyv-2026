#!/bin/bash
# =====================================================================================================================
# gpu_task.sbatch -- generic, environment-driven wrapper that runs ONE campaign task (or one array element) on a GPU node.
#
# Normally submitted by `glp1r campaign` / glp1r_design.slurm.submit(), which passes every resource on the sbatch command
# line (account, partition, GPU type and count, CPUs, memory, wall, --requeue/--no-requeue, --signal, logs). The #SBATCH lines
# below are only defaults for a manual `sbatch slurm/gpu_task.sbatch` and are always overridden by the command line.
#
# Inputs (environment, set by submit() or by hand)
#   TASK_DIR          the isolated task directory (runs/<run_id>/tasks/<task_id>), OR
#   TASK_DIRS_FILE    batch file "<array index>\t<task dir>" per line; the element reads its line by $SLURM_ARRAY_TASK_ID
#   TASK_CMD          optional shell command run inside the task directory; if unset, $TASK_DIR/run_task.sh is run
#                     (rendered from the recipe, written by `glp1r campaign`); a manual run needs only TASK_DIR + TASK_CMD
#   VENV_PY           python WITH torch used by the GPU guard (default: BoltzGen venv python from envs/gpu_env.sh)
#   GLP1R_REQUEUE_ON_BAD_GPU=1 / GLP1R_REQUEUE_ON_TIMELIMIT=1   opt in to `scontrol requeue` (default: exit and let the controller retry)
#   GLP1R_KEEP_GPU_SAMPLES=1   keep the raw 1 s nvidia-smi samples (default: summarised into resource.json and removed)
#   GLP1R_HEALTHY_GPUS_NEEDED  minimum healthy GPUs after the guard (default 1)
#
# What it does (the wrapper owns manifest.json / DONE.json / FAILED.json / resource.json of the task; the command should write
# its science outputs and, optionally, result_summary.json {"n_candidates_completed": int, ...})
#   1. resolves the task directory, takes a per-task lock (a second live job for the same task exits 73 and touches nothing);
#   2. checks the task's declared inputs still hash to what the task was created on, archives the previous attempt's
#      DONE/FAILED records, moves zero-byte .cif/.npz/.pdb debris of a killed attempt aside (TNF lesson);
#   3. sources envs/gpu_env.sh, runs the GPU guard (scripts/gpu_guard.sh, or the stub below) and exports only healthy GPUs;
#   4. samples nvidia-smi every second (peak memory / utilisation), runs the command in its own process group;
#   5. USR1 (time-limit warning) / TERM (preemption, scancel): stop the command gracefully, then record and exit;
#   6. writes DONE.json (exit 0 and valid outputs) or FAILED.json (exit code + class + reason); never an empty success.
# Exit codes: 0 ok | 64 input error | 66 command exited 0 but outputs missing/empty | 73 task locked by another live job |
#             75 no healthy GPU | 124 stopped on the time-limit warning | 143 SIGTERM | other = the task command's own code
# =====================================================================================================================
#SBATCH -J g1r_task
#SBATCH -A gerstein
#SBATCH -p pi_gerstein_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:30:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@180
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/GLP1R/logs/%x_%j.out
GLP1R_TASK_KIND=gpu
# ---- BEGIN COMMON BODY (byte-identical in cpu_task.sbatch; tests/test_slurm_wrappers.py enforces it) ----------------------
set -uo pipefail
ROOT=${GLP1R_ROOT:-/gpfs/gibbs/pi/gerstein/yj329/GLP1R}
KIND=$GLP1R_TASK_KIND
export PATH="${GLP1R_PATH_PREFIX:+$GLP1R_PATH_PREFIX:}/opt/slurm/current/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
utc() { date -u +%FT%TZ; }
say() { echo "[g1r $(utc)] $*"; }
now() { date +%s.%N; }

JOB_ID=${SLURM_JOB_ID:-local$$}
if [ -n "${SLURM_ARRAY_JOB_ID:-}" ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then JOB_KEY="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; else JOB_KEY=$JOB_ID; fi
NODE=$(hostname -s)
RESTARTS=${SLURM_RESTART_COUNT:-0}
T0=$(now)

# --- 1. task directory -----------------------------------------------------------------------------------------------
if [ -z "${TASK_DIR:-}" ] && [ -n "${TASK_DIRS_FILE:-}" ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  TASK_DIR=$(awk -F'\t' -v i="$SLURM_ARRAY_TASK_ID" '$1==i {print $2; exit}' "$TASK_DIRS_FILE" 2>/dev/null)
fi
if [ -z "${TASK_DIR:-}" ] || [ ! -d "$TASK_DIR" ]; then
  say "TASK_INPUT_ERROR no usable TASK_DIR (TASK_DIR='${TASK_DIR:-}' TASK_DIRS_FILE='${TASK_DIRS_FILE:-}' index='${SLURM_ARRAY_TASK_ID:-}')"
  exit 64
fi
TASK_DIR=$(cd "$TASK_DIR" && pwd); export TASK_DIR
GLP1R_PY=${GLP1R_PY:-$ROOT/envs/analysis/bin/python}
LOG_FILE=""
if [ -n "${SLURM_JOB_ID:-}" ]; then   # the real (expanded) stdout path, from the scheduler; used only for out-of-memory pattern detection
  LOG_FILE=$(scontrol show job "$SLURM_JOB_ID" -o 2>/dev/null | tr ' ' '\n' | sed -n 's/^StdOut=//p' | head -1)
fi
say "TASK_START task_dir=$TASK_DIR job_key=$JOB_KEY job_id=$JOB_ID node=$NODE kind=$KIND restarts=$RESTARTS partition=${SLURM_JOB_PARTITION:-?} cpus=${SLURM_CPUS_ON_NODE:-?} mem_mb=${SLURM_MEM_PER_NODE:-?} gpus=${SLURM_GPUS_ON_NODE:-${SLURM_JOB_GPUS:-?}}"

# --- 2. per-task lock (TNF autopilot lesson: duplicate submissions must not run twice on one directory) ------------------
LOCK="$TASK_DIR/.task.lock"
LOCK_MINE=0
owner_alive() {   # $1 = job id: 0 if the job is in the queue (or the queue cannot be read: be conservative), 1 if it is gone
  local out rc
  out=$(squeue -h -j "$1" -o %T 2>&1); rc=$?
  if [ $rc -eq 0 ]; then [ -n "$out" ] && return 0; return 1; fi
  echo "$out" | grep -q -i 'invalid job id' && return 1
  return 0
}
acquire_lock() {
  local me="$JOB_KEY $JOB_ID $NODE $(date +%s)" owner_key owner_id
  if ( set -o noclobber; echo "$me" > "$LOCK" ) 2>/dev/null; then LOCK_MINE=1; return 0; fi
  read -r owner_key owner_id _ < "$LOCK" 2>/dev/null || true
  if [ "${owner_key:-}" = "$JOB_KEY" ] || [ "${owner_id:-}" = "$JOB_ID" ]; then echo "$me" > "$LOCK"; LOCK_MINE=1; return 0; fi   # same job after a requeue
  if [ -n "${owner_id:-}" ] && [[ "$owner_id" != local* ]] && owner_alive "$owner_id"; then return 1; fi
  if mv "$LOCK" "$LOCK.stale.$JOB_ID" 2>/dev/null && ( set -o noclobber; echo "$me" > "$LOCK" ) 2>/dev/null; then LOCK_MINE=1; return 0; fi
  return 1
}
release_lock() { if [ "$LOCK_MINE" = 1 ] && [ -f "$LOCK" ] && grep -q "^$JOB_KEY " "$LOCK" 2>/dev/null; then rm -f "$LOCK"; fi; }

finish_and_exit() {   # $1=exit code of the command, $2=stop reason ('' | time_limit | sigterm | bad_gpu | input_error | task_locked)
  local code=$1 reason=${2:-} t1 final
  t1=$(now)
  [ -n "${SMI_PID:-}" ] && kill "$SMI_PID" 2>/dev/null
  final=$("$GLP1R_PY" -m glp1r_design.slurm task-finish --task-dir "$TASK_DIR" --job-key "$JOB_KEY" --job-id "$JOB_ID" --kind "$KIND" \
            --node "$NODE" --partition "${SLURM_JOB_PARTITION:-}" --exit-code "$code" --started "$T_RUN0" --ended "$t1" \
            ${reason:+--stop-reason "$reason"} ${LOG_FILE:+--log "$LOG_FILE"} --gpu-info "${GPU_INFO:-}" --healthy-gpus "${CUDA_VISIBLE_DEVICES:-}" \
            --attempt "$((RESTARTS + 1))" | tail -1)
  case "$final" in ''|*[!0-9]*) final=$code;; esac
  say "TASK_END task_dir=$TASK_DIR job_key=$JOB_KEY exit=$final raw_exit=$code reason=${reason:-none} elapsed_s=$(awk -v a="$T_RUN0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}')"
  release_lock
  exit "$final"
}
T_RUN0=$T0
if ! acquire_lock; then
  say "TASK_LOCKED another live job owns $LOCK ($(cat "$LOCK" 2>/dev/null)); nothing was touched"
  exit 73
fi
trap release_lock EXIT

# --- 3. bookkeeping before the run: input hashes, archive old records, move empty debris aside ---------------------------
CMD_GIVEN=""; [ -n "${TASK_CMD:-}" ] && CMD_GIVEN="--cmd-given"
PREP=$("$GLP1R_PY" -m glp1r_design.slurm task-prepare --task-dir "$TASK_DIR" --job-key "$JOB_KEY" --job-id "$JOB_ID" --kind "$KIND" --node "$NODE" $CMD_GIVEN)
prc=$?
if [ $prc -eq 70 ]; then say "TASK_ALREADY_DONE a valid DONE.json matching the task signature exists; nothing was run"; exit 0; fi
if [ $prc -ne 0 ]; then say "TASK_INPUT_ERROR task-prepare rc=$prc"; exit 64; fi
eval "$PREP"
if [ -z "${TASK_CMD:-}" ] && [ ! -f "$TASK_DIR/run_task.sh" ]; then
  say "TASK_INPUT_ERROR neither TASK_CMD nor $TASK_DIR/run_task.sh"; T_RUN0=$(now); finish_and_exit 64 input_error
fi

# --- 4. environment + GPU guard ------------------------------------------------------------------------------------------
set +u
# shellcheck disable=SC1091
source "$ROOT/envs/gpu_env.sh"
set -u
for f in use_boltzgen_env use_boltz2_env use_bc2_env use_esm_env use_analysis_env use_bindcraft_module glp1r_env_check; do
  declare -F "$f" >/dev/null 2>&1 && export -f "$f"
done
GPU_INFO=""
if [ "$KIND" = gpu ]; then
  VENV_PY=${VENV_PY:-${BOLTZGEN_PY:-python3}}
  command -v nvidia-smi >/dev/null 2>&1 && GPU_INFO=$(nvidia-smi --query-gpu=index,name,memory.total,pci.bus_id,driver_version --format=csv,noheader 2>&1 | tr '\n' ';')
  say "GPU_INFO ${GPU_INFO:-none} cuda_visible_before=${CUDA_VISIBLE_DEVICES:-unset}"
  GUARD_SRC=stub
  if [ -f "$ROOT/scripts/gpu_guard.sh" ]; then
    set +u; # shellcheck disable=SC1091
    source "$ROOT/scripts/gpu_guard.sh"; set -u
    GUARD_SRC="$ROOT/scripts/gpu_guard.sh"
  fi
  if ! declare -F glp1r_gpu_guard >/dev/null 2>&1; then
    # Stub honouring the same contract as scripts/gpu_guard.sh: export CUDA_VISIBLE_DEVICES with healthy devices only, return 75 if none.
    glp1r_gpu_guard() {
      local py=$1 healthy
      healthy=$("$py" - <<'PY'
import os, sys
try:
    import torch
except Exception as e:
    print("GUARD_ERROR import torch: %s" % e, file=sys.stderr); sys.exit(3)
tokens = [t for t in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if t.strip()]
n = torch.cuda.device_count() if torch.cuda.is_available() else 0
if not tokens:
    tokens = [str(i) for i in range(n)]
good = []
for i in range(n):
    try:
        x = torch.ones(256, 256, device="cuda:%d" % i)
        y = (x @ x).sum()
        torch.cuda.synchronize(i)
        if float(y.item()) > 0:
            good.append(tokens[i] if i < len(tokens) else str(i))
    except Exception as e:
        print("GUARD_BAD_GPU index=%d: %s" % (i, str(e)[:200]), file=sys.stderr)
print(",".join(good))
sys.exit(0 if good else 75)
PY
      ) || return 75
      [ -n "$healthy" ] || return 75
      export CUDA_VISIBLE_DEVICES=$healthy
      return 0
    }
  fi
  set +u
  glp1r_gpu_guard "$VENV_PY"; grc=$?
  set -u
  say "GPU_GUARD source=$GUARD_SRC rc=$grc cuda_visible_after=${CUDA_VISIBLE_DEVICES:-unset}"
  if [ $grc -ne 0 ]; then
    say "BAD_GPU no healthy CUDA device on $NODE (restart $RESTARTS)"
    printf '%s\t%s\t%s\t%s\n' "$JOB_ID" "$NODE" "${CUDA_VISIBLE_DEVICES:-}" "$(utc)" >> "$ROOT/logs/bad_gpu_events.tsv" 2>/dev/null
    if [ "${GLP1R_REQUEUE_ON_BAD_GPU:-0}" = 1 ] && [ "$RESTARTS" -lt 30 ]; then
      sleep 60; T_RUN0=$(now)
      scontrol requeue "$JOB_ID" 2>/dev/null && { say "REQUEUED after bad GPU"; release_lock; exit 0; }
    fi
    T_RUN0=$(now); finish_and_exit 75 bad_gpu
  fi
  NEED=${GLP1R_HEALTHY_GPUS_NEEDED:-1}
  HEALTHY_N=$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c .)
  if [ "$HEALTHY_N" -lt "$NEED" ]; then
    say "BAD_GPU only $HEALTHY_N healthy GPU(s), need $NEED"; T_RUN0=$(now); finish_and_exit 75 bad_gpu
  fi
  export GLP1R_N_GPU_HEALTHY=$HEALTHY_N
fi

# --- 5. run the task command in its own process group ------------------------------------------------------------------------
STOP_REASON=""; CHILD=""; SMI_PID=""; STOP_DEADLINE=""
if [ "$KIND" = gpu ] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader,nounits -l "${GLP1R_SMI_INTERVAL:-1}" > "$TASK_DIR/.gpu_samples.csv" 2>/dev/null &
  SMI_PID=$!
fi
stop_child() {   # $1 = grace seconds before SIGKILL (polled in the wait loop below; no helper processes that could outlive the wrapper)
  [ -n "$CHILD" ] || return 0
  STOP_DEADLINE=$((SECONDS + $1))
  kill -TERM -- "-$CHILD" 2>/dev/null || pkill -TERM -P "$CHILD" 2>/dev/null
}
on_usr1() { STOP_REASON=time_limit; say "SIGNAL_USR1 time limit in ~180 s: stopping the task gracefully (resumable)"; stop_child 120; }
on_term() { STOP_REASON=sigterm;    say "SIGNAL_TERM preemption or scancel: stopping the task"; stop_child 20; }
trap on_usr1 USR1
trap on_term TERM
T_RUN0=$(now)
cd "$TASK_DIR" || finish_and_exit 64 input_error
if [ -n "${TASK_CMD:-}" ]; then
  say "CMD (TASK_CMD) ${TASK_CMD}"
  setsid bash -c "$TASK_CMD" &
else
  say "CMD bash $TASK_DIR/run_task.sh (sha256 $(sha256sum "$TASK_DIR/run_task.sh" | cut -c1-16))"
  setsid bash "$TASK_DIR/run_task.sh" &
fi
CHILD=$!
RC=0
while :; do
  if [ -z "$STOP_DEADLINE" ]; then
    wait "$CHILD"; rc=$?
    if kill -0 "$CHILD" 2>/dev/null; then continue; fi    # interrupted by a trapped signal while the command is still alive
    RC=$rc; break
  fi
  # a stop was requested: give the command its grace period, then kill the whole process group
  if ! kill -0 "$CHILD" 2>/dev/null; then wait "$CHILD"; RC=$?; break; fi
  if [ "$SECONDS" -ge "$STOP_DEADLINE" ]; then
    say "GRACE_EXPIRED killing the task process group"
    kill -KILL -- "-$CHILD" 2>/dev/null; pkill -KILL -P "$CHILD" 2>/dev/null; wait "$CHILD" 2>/dev/null; RC=$?; break
  fi
  sleep 1
done
if [ "$STOP_REASON" = time_limit ] && [ "${GLP1R_REQUEUE_ON_TIMELIMIT:-0}" = 1 ] && [ "$RC" -ne 0 ]; then
  scontrol requeue "$JOB_ID" 2>/dev/null && say "REQUEUED after the time-limit stop (resumable task)"
fi
finish_and_exit "$RC" "$STOP_REASON"
