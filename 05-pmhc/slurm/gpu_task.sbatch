#!/bin/bash
# gpu_task.sbatch -- run ONE command on a lab GPU node with a real CUDA health check, a status marker and timing.
#
#   TASK_DIR=runs/<run_id>  TASK_CMD='<shell command>'  sbatch [overrides] slurm/gpu_task.sbatch
#
# Environment (set with --export or inline):
#   TASK_DIR   run directory (created); stdout/stderr go to $TASK_DIR/logs; markers DONE.json / FAILED.json are written here
#   TASK_CMD   shell command executed inside $TASK_DIR after sourcing envs/pmhc_env.sh and the tool env named by TOOL_ENV
#   TOOL_ENV   use_boltzgen_env (default) | use_boltz2_env | use_analysis_env
# Exit codes: 0 ok | 64 bad input | 75 no healthy GPU (retry elsewhere) | else = the command's own code.
# A job is SUCCESSFUL only if the command exits 0 AND (when set) every file listed in EXPECT_FILES exists and is non-empty.
# Slurm facts used here were verified on 2026-11-01 (see reports/environment_audit.md); defaults below are overridden on the sbatch line.
#SBATCH -J pmhc_gpu
#SBATCH -A gerstein
#SBATCH -p pi_gerstein_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/pmhc/campaign/logs/%x_%j.out
set -uo pipefail
ROOT=/gpfs/gibbs/pi/gerstein/yj329/pmhc/campaign
source "$ROOT/envs/pmhc_env.sh"
export PATH="/opt/slurm/current/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
utc() { date -u +%FT%TZ; }
say() { echo "[task $(utc)] $*"; }
[ -n "${TASK_DIR:-}" ] && [ -n "${TASK_CMD:-}" ] || { say "TASK_DIR and TASK_CMD are required"; exit 64; }
case "$TASK_DIR" in /*) ;; *) TASK_DIR="$ROOT/$TASK_DIR";; esac
mkdir -p "$TASK_DIR/logs" && cd "$TASK_DIR" || exit 64
rm -f DONE.json FAILED.json
T0=$(date +%s)
say "host=$(hostname -s) job=${SLURM_JOB_ID:-none} partition=${SLURM_JOB_PARTITION:-?} gres=${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-?}} cvd=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version,pci.bus_id --format=csv 2>&1 | sed 's/^/[smi] /'

# --- 1. GPU guard: a real kernel on each allocated device, in its own process; keep only healthy ones ---
GUARD_PY=${BOLTZGEN_PY}
IFS=',' read -r -a TOKS <<< "${CUDA_VISIBLE_DEVICES:-0}"
HEALTHY=()
for tk in "${TOKS[@]}"; do
  if CUDA_VISIBLE_DEVICES="$tk" timeout 180 "$GUARD_PY" - <<'PY' 2>&1 | sed "s/^/[guard $tk] /"
import torch, sys
assert torch.cuda.is_available(), "cuda not available"
a = torch.arange(1, 65, dtype=torch.float32, device="cuda").reshape(8, 8)
b = (a @ a.T).sum().item(); torch.cuda.synchronize()
exp = (torch.arange(1, 65, dtype=torch.float64).reshape(8, 8) @ torch.arange(1, 65, dtype=torch.float64).reshape(8, 8).T).sum().item()
assert abs(b - exp) / exp < 1e-4, (b, exp)
print("ok", torch.cuda.get_device_name(0), torch.cuda.mem_get_info()[1] // 2**20, "MiB")
PY
  then HEALTHY+=("$tk"); else say "GPU token $tk FAILED the kernel check"; echo -e "${SLURM_JOB_ID:-nojob}\t$(hostname -s)\t$tk\t$(utc)" >> "$ROOT/logs/bad_gpu_events.tsv"; fi
done
if [ ${#HEALTHY[@]} -eq 0 ]; then
  say "no healthy GPU"; printf '{"exit_code":75,"class":"no_healthy_gpu","host":"%s","job":"%s","utc":"%s"}\n' "$(hostname -s)" "${SLURM_JOB_ID:-}" "$(utc)" > FAILED.json; exit 75
fi
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${HEALTHY[*]}")
say "healthy GPUs: $CUDA_VISIBLE_DEVICES"

# --- 2. tool env + command ---
${TOOL_ENV:-use_boltzgen_env}
say "CMD: $TASK_CMD"
# sample GPU memory/utilisation once per 10 s
( while true; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | sed "s/^/$(date +%s),/" >> logs/gpu_samples.csv; sleep 10; done ) & SAMPLER=$!
on_usr1() { say "USR1: wall time almost over"; kill -TERM "$CHILD" 2>/dev/null; }
trap on_usr1 USR1
bash -c "$TASK_CMD" > logs/cmd.stdout 2> logs/cmd.stderr & CHILD=$!
wait $CHILD; rc=$?
kill $SAMPLER 2>/dev/null
T1=$(date +%s)
miss=""
if [ $rc -eq 0 ] && [ -n "${EXPECT_FILES:-}" ]; then
  for f in $EXPECT_FILES; do [ -s "$f" ] || miss="$miss $f"; done
fi
if [ $rc -eq 0 ] && [ -z "$miss" ]; then
  printf '{"exit_code":0,"elapsed_s":%d,"host":"%s","job":"%s","gpus":"%s","utc":"%s"}\n' $((T1-T0)) "$(hostname -s)" "${SLURM_JOB_ID:-}" "$CUDA_VISIBLE_DEVICES" "$(utc)" > DONE.json
  say "DONE rc=0 elapsed=$((T1-T0))s"; exit 0
else
  cls=command_failed; [ $rc -eq 0 ] && cls=outputs_missing
  printf '{"exit_code":%d,"class":"%s","missing":"%s","elapsed_s":%d,"host":"%s","job":"%s","utc":"%s"}\n' $rc "$cls" "$miss" $((T1-T0)) "$(hostname -s)" "${SLURM_JOB_ID:-}" "$(utc)" > FAILED.json
  say "FAILED rc=$rc class=$cls missing=[$miss] elapsed=$((T1-T0))s"; [ $rc -eq 0 ] && rc=66; exit $rc
fi
