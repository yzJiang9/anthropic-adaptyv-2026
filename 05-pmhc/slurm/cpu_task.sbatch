#!/bin/bash
# cpu_task.sbatch -- same contract as gpu_task.sbatch (TASK_DIR, TASK_CMD, TOOL_ENV, EXPECT_FILES; DONE.json / FAILED.json) on the lab CPU partition, no GPU guard.
#SBATCH -J pmhc_cpu
#SBATCH -A gerstein
#SBATCH -p pi_gerstein
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/pmhc/campaign/logs/%x_%j.out
set -uo pipefail
ROOT=/gpfs/gibbs/pi/gerstein/yj329/pmhc/campaign
source "$ROOT/envs/pmhc_env.sh"; export PATH="/opt/slurm/current/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
utc() { date -u +%FT%TZ; }; say() { echo "[task $(utc)] $*"; }
[ -n "${TASK_DIR:-}" ] && [ -n "${TASK_CMD:-}" ] || { say "TASK_DIR and TASK_CMD are required"; exit 64; }
case "$TASK_DIR" in /*) ;; *) TASK_DIR="$ROOT/$TASK_DIR";; esac
mkdir -p "$TASK_DIR/logs" && cd "$TASK_DIR" || exit 64
mv -f FAILED.json "FAILED.prev.$(date +%s).json" 2>/dev/null; rm -f DONE.json
T0=$(date +%s); say "host=$(hostname -s) job=${SLURM_JOB_ID:-none} mem=${SLURM_MEM_PER_NODE:-?}MB cpus=${SLURM_CPUS_ON_NODE:-?}"
${TOOL_ENV:-use_boltzgen_env}; say "CMD: $TASK_CMD"
bash -c "$TASK_CMD" > logs/cmd2.stdout 2> logs/cmd2.stderr; rc=$?; T1=$(date +%s)
miss=""; if [ $rc -eq 0 ] && [ -n "${EXPECT_FILES:-}" ]; then for f in $EXPECT_FILES; do [ -s "$f" ] || miss="$miss $f"; done; fi
if [ $rc -eq 0 ] && [ -z "$miss" ]; then printf '{"exit_code":0,"elapsed_s":%d,"host":"%s","job":"%s","utc":"%s","note":"cpu task"}\n' $((T1-T0)) "$(hostname -s)" "${SLURM_JOB_ID:-}" "$(utc)" > DONE.json; say "DONE"; exit 0
else cls=command_failed; [ $rc -eq 0 ] && cls=outputs_missing; printf '{"exit_code":%d,"class":"%s","missing":"%s","elapsed_s":%d,"job":"%s","utc":"%s"}\n' $rc "$cls" "$miss" $((T1-T0)) "${SLURM_JOB_ID:-}" "$(utc)" > FAILED.json; say "FAILED rc=$rc"; [ $rc -eq 0 ] && rc=66; exit $rc; fi
