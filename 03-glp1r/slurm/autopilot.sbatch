#!/bin/bash
# =====================================================================================================================
# autopilot.sbatch -- hosts `python -m glp1r_design.autopilot loop`: the unattended campaign loop (stage-2 extension, prediction cascade,
# promotion, clustering, ranking tables, novelty batches, status). It makes NO unreviewed scientific decision: every rule is in
# configs/autopilot.yaml and logged in reports/campaign_decisions.jsonl (author `autopilot`); it never exports and never touches submission/.
#
#   sbatch slurm/autopilot.sbatch              # start (partition `agent`: QOS mcc_agent allows 1 CPU / 8 GB per job, 7-day wall)
#   touch ledger/autopilot.stop                # ask it to stop after the current cycle (exits 0, no requeue); rm the file to allow a restart
#   scancel <job id>                           # hard stop; all state is on disk (ledger/autopilot_state.json), a later start resumes
#   envs/analysis/bin/python -m glp1r_design.cli autopilot status|explain <cand_id>|cycle --dry-run     # inspect
#
# Lifetime: the wall is 7 days. Slurm sends USR1 five minutes before it; the loop finishes the current cycle, then the job `scontrol requeue`s itself
# (submitted with --requeue). A crashing loop is restarted after a pause. A second instance is harmless: cycles are protected by the lease lock
# ledger/autopilot.lock (a lock whose heartbeat stopped for 10 min is stale). Duplicate task submission is prevented by the slurm layer
# (fresh squeue, exact job-name equality, ledger intent, cool-down) -- this script never calls sbatch for campaign tasks.
# Environment: AUTOPILOT_INTERVAL (s, default configs/autopilot.yaml cycle.interval_s = 1200), AUTOPILOT_MAX_CYCLES (smoke tests), GLP1R_ROOT.
# =====================================================================================================================
#SBATCH -J glp1r_autopilot
#SBATCH -A gerstein
#SBATCH -p agent
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 7-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/GLP1R/logs/%x_%j.out
set -uo pipefail
ROOT=${GLP1R_ROOT:-/gpfs/gibbs/pi/gerstein/yj329/GLP1R}
export PATH="${GLP1R_PATH_PREFIX:+$GLP1R_PATH_PREFIX:}/opt/slurm/current/bin:/apps/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$ROOT/envs/cache/tmp" GLP1R_ROOT="$ROOT"
mkdir -p "$TMPDIR" "$ROOT/logs" 2>/dev/null
cd "$ROOT" || exit 1
PY=${GLP1R_PY:-$ROOT/envs/analysis/bin/python}
STOP_FILE="$ROOT/ledger/autopilot.stop"
utc() { date -u +%FT%TZ; }
say() { echo "[autopilot $(utc)] $*"; }
STOPPING=0; RENEW=0; CHILD=""
on_usr1() { say "USR1: wall time in ~5 min; finishing the current cycle, then requeueing"; STOPPING=1; RENEW=1; [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null; }
on_term() { say "TERM: stopping after the current cycle (all state is on disk)"; STOPPING=1; [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null; }
trap on_usr1 USR1
trap on_term TERM INT
say "AUTOPILOT_START job=${SLURM_JOB_ID:-local} node=$(hostname -s) restart=${SLURM_RESTART_COUNT:-0} root=$ROOT"
[ -f "$STOP_FILE" ] && { say "stop file $STOP_FILE exists: not starting (remove it to run)"; exit 0; }
ARGS=(loop)
[ -n "${AUTOPILOT_INTERVAL:-}" ] && ARGS+=(--interval-s "$AUTOPILOT_INTERVAL")
[ -n "${AUTOPILOT_MAX_CYCLES:-}" ] && ARGS+=(--max-cycles "$AUTOPILOT_MAX_CYCLES")
crashes=0
while [ "$STOPPING" = 0 ]; do
  [ -f "$STOP_FILE" ] && { say "stop file found: exiting"; break; }
  "$PY" -m glp1r_design.autopilot "${ARGS[@]}" &
  CHILD=$!
  while :; do wait "$CHILD"; rc=$?; kill -0 "$CHILD" 2>/dev/null || break; done
  CHILD=""
  say "loop exited rc=$rc"
  [ "$STOPPING" = 1 ] && break
  [ -n "${AUTOPILOT_MAX_CYCLES:-}" ] && break                       # bounded smoke run: done
  [ -f "$STOP_FILE" ] && break
  crashes=$((crashes + 1))
  [ "$rc" = 0 ] && break
  say "loop crashed (count $crashes); restarting in 60 s"
  sleep 60
  [ "$crashes" -gt 1000 ] && { say "too many crashes; giving up (state is on disk; restart manually)"; exit 1; }
done
if [ "$RENEW" = 1 ] && [ ! -f "$STOP_FILE" ]; then
  say "requeueing before the wall limit"
  scontrol requeue "${SLURM_JOB_ID:-0}" && exit 0
  say "requeue failed: a new autopilot must be started by hand (sbatch slurm/autopilot.sbatch)"
fi
say "AUTOPILOT_END"
exit 0
