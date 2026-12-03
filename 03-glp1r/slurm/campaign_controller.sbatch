#!/bin/bash
# =====================================================================================================================
# campaign_controller.sbatch -- hosts `python -m glp1r_design.campaign loop`: the resumable controller of the GLP1R campaign.
#
#   sbatch slurm/campaign_controller.sbatch            # start (partition `agent`: QOS mcc_agent allows 1 CPU / 8 GB per job, 7-day wall)
#   touch ledger/controller.stop                       # ask it to stop after the current tick (it then exits 0, no requeue)
#   scancel <job id>                                   # hard stop; all state is on disk, a later start resumes
#
# One tick = sync jobs (squeue/sacct) -> derive task states -> collectors -> create tasks and submit/resubmit under the retry policy,
# stage gates, freeze and limit semantics (null limits never block) -> write reports/campaign_status.md. It is idempotent and
# lock-protected (ledger/campaign_tick.lock, cross-node lease lock): a second controller (or a manual `tick`) is skipped, not an error.
#
# Lifetime: the wall is 7 days. Slurm sends USR1 five minutes before it; the script lets the loop finish its tick, then
# `scontrol requeue`s itself (the job is submitted with --requeue) so the controller continues for the whole campaign.
# A crashing loop is restarted after a pause (the crash is logged); node failure requeues the job automatically.
# The loop is started as `python -m glp1r_design.campaign` (NOT through the shared `glp1r` CLI, which imports every command module and
# would fail if a sibling module is half-written).
# Environment: CONTROLLER_INTERVAL (s, default 60), CONTROLLER_MAX_TICKS (smoke tests), CONTROLLER_DRY_RUN=1, GLP1R_ROOT.
# =====================================================================================================================
#SBATCH -J glp1r_campaign_ctl
#SBATCH -A gerstein
#SBATCH -p agent
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 7-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/GLP1R/logs/%x_%j.out
set -uo pipefail
ROOT=${GLP1R_ROOT:-/gpfs/gibbs/pi/gerstein/yj329/GLP1R}
export PATH="${GLP1R_PATH_PREFIX:+$GLP1R_PATH_PREFIX:}/opt/slurm/current/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$ROOT/envs/cache/tmp"
mkdir -p "$TMPDIR" "$ROOT/logs" 2>/dev/null
PY=${GLP1R_PY:-$ROOT/envs/analysis/bin/python}
INTERVAL=${CONTROLLER_INTERVAL:-60}
utc() { date -u +%FT%TZ; }
say() { echo "[ctl $(utc)] $*"; }
STOP_FILE="$ROOT/ledger/controller.stop"
STOPPING=0; RENEW=0; CHILD=""
on_usr1() { say "USR1: wall time in ~5 min; finishing the current tick, then requeueing the controller"; STOPPING=1; RENEW=1; [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null; }
on_term() { say "TERM: stopping after the current tick (all state is on disk)"; STOPPING=1; [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null; }
trap on_usr1 USR1
trap on_term TERM INT
say "CONTROLLER_START job=${SLURM_JOB_ID:-local} node=$(hostname -s) restart=${SLURM_RESTART_COUNT:-0} interval=${INTERVAL}s root=$ROOT"
[ -f "$STOP_FILE" ] && { say "stop file $STOP_FILE exists: not starting (remove it to run)"; exit 0; }
crashes=0
while [ "$STOPPING" = 0 ]; do
  [ -f "$STOP_FILE" ] && { say "stop file found: exiting"; break; }
  "$PY" -m glp1r_design.campaign loop --interval "$INTERVAL" ${CONTROLLER_MAX_TICKS:+--max-ticks "$CONTROLLER_MAX_TICKS"} ${CONTROLLER_DRY_RUN:+--dry-run} &
  CHILD=$!
  while :; do wait "$CHILD"; rc=$?; kill -0 "$CHILD" 2>/dev/null || break; done
  CHILD=""
  say "loop exited rc=$rc"
  [ "$STOPPING" = 1 ] && break
  [ -n "${CONTROLLER_MAX_TICKS:-}" ] && break                      # bounded smoke run: done
  crashes=$((crashes + 1))
  [ "$rc" = 0 ] && break
  say "loop crashed (count $crashes); restarting in 30 s"
  sleep 30
  [ "$crashes" -gt 1000 ] && { say "too many crashes; giving up (state is on disk; restart manually)"; exit 1; }
done
if [ "$RENEW" = 1 ] && [ ! -f "$STOP_FILE" ]; then
  say "requeueing before the wall limit"
  scontrol requeue "${SLURM_JOB_ID:-0}" && exit 0
  say "requeue failed: a new controller must be started by hand (sbatch slurm/campaign_controller.sbatch)"
fi
say "CONTROLLER_END"
exit 0
