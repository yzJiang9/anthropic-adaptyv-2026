#!/bin/bash
# TNF-alpha BindCraft2 (BC2) joint human+mouse design driver: ONE GPU, lab partition, restart-safe (BC2 resumes a campaign folder by default).
# Usage (normally through scripts/bc2/launch.py, which chains these jobs with --dependency=afterany):
#   sbatch -J bc2_E1_upper_frag14_his_r1 -t 04:00:00 --export=ALL,CONFIG=configs/bc2/E1_upper_frag14_his_r1.json jobs/bc2_run.sbatch
#   smoke test: add  --gres=gpu:rtx3090:1  or  --gres=gpu:a100:1  and  --export=ALL,CONFIG=...,SET="max_trajectories=2 number_of_final_designs=2"
# Env: CONFIG (required; path relative to the project root or absolute)
#      SET   (optional; space-separated 'name=value' overrides passed as bindcraft '--set', e.g. "max_trajectories=2 workers_per_gpu=1")
#      WORKERS (optional; BINDCRAFT_WORKERS_PER_GPU, default 'auto' = BC2 packs as many workers as ITS card-memory estimate allows: 1 on a 24 GB card)
#      PROCS (optional, default 1; number of concurrent bindcraft processes on the one GPU, see below)  STAGGER_S (default 150)
#      MARGIN_S (seconds kept free at the end of the job for a clean stop and the summary; default 240)
# Behaviour: the campaign is started with 'timeout' set to (remaining Slurm time - MARGIN_S) so that every job ends by itself, cleanly, instead
# of being killed by Slurm; a job ending by that planned stop exits 0.  Output folder = project_folder of the config (designs_raw/bc2_<epitope>_<crop>_<variant>_<rep>).
# Offline: compute nodes have no internet; AF2 parameters come from the cluster-shared directory ($BINDCRAFT_AF2_PARAMS), ProteinMPNN weights are shipped
# inside the BC2 package, all caches live under environment/cache (gpu_env.sh).  The EGFR clone of BC2 is only read.
#SBATCH -A gerstein
#SBATCH -p pi_gerstein_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 3
#SBATCH --mem=18G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.err
set -uo pipefail

TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
cd "$TNF"
: "${CONFIG:?set CONFIG}"
case "$CONFIG" in /*) CFG=$CONFIG;; *) CFG=$TNF/$CONFIG;; esac
[ -f "$CFG" ] || { echo "NO_CONFIG $CFG"; exit 2; }
MARGIN_S=${MARGIN_S:-240}
SET=${SET:-}; SET=${SET//;/ }        # overrides may be passed ';'-separated through sbatch --export

source "$TNF/environment/gpu_env.sh"
use_bc2_env
export JAX_COMPILATION_CACHE_DIR="$TNF_CACHE/jax"
[ -n "${WORKERS:-}" ] && export BINDCRAFT_WORKERS_PER_GPU="$WORKERS"
HOST=$(hostname -s)
echo "JOB_START host=$HOST job=${SLURM_JOB_ID:-none} utc=$(date -u +%FT%TZ) config=$CONFIG set='$SET' restart=${SLURM_RESTART_COUNT:-0} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# --- faulty-GPU guard (coordinator note 2026-10-06): one A100 slot on r813u29n03 (PCI 0000:31:00.0) fails with 'Unable to determine the device handle'.
# The BC2 venv has no torch, so the check is done with JAX (what BC2 actually uses): the default backend must be 'gpu'.
GPU_OK() { "$BC2_VENV/bin/python" -c "import sys,jax; sys.exit(0 if jax.default_backend()=='gpu' and len(jax.devices())>=1 else 1)" 2>/dev/null; }
if ! GPU_OK; then
  echo -e "${SLURM_JOB_ID:-0}\t$HOST\t${CUDA_VISIBLE_DEVICES:-}\t$(date -u +%FT%TZ)" >> "$TNF/logs/bad_gpu_events.tsv"
  echo "BAD_GPU: no usable CUDA device for JAX on $HOST (restart count ${SLURM_RESTART_COUNT:-0}); requeueing"
  if [ "${SLURM_RESTART_COUNT:-0}" -lt 30 ]; then sleep 60; scontrol requeue "${SLURM_JOB_ID}"; exit 0; else exit 4; fi
fi

# --- budget guard (same as boltzgen_run.sbatch; limit is effectively off in phase 2 unless GPU_HOURS_LIMIT is exported)
if ! "$TNF/environment/venv_analysis/bin/python" "$TNF/scripts/ledger.py" check --limit "${GPU_HOURS_LIMIT:-1000000}" >/dev/null 2>&1; then
  echo "BUDGET_GUARD: cumulative GPU-hours >= limit; refusing to run"; exit 3
fi

PROJECT=$("$TNF_PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['project_folder'])" "$CFG")
mkdir -p "$PROJECT"
echo "PROJECT=$PROJECT"
MEMLOG="$PROJECT/gpu_mem_${SLURM_JOB_ID:-0}.csv"
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu --format=csv -l 2 > "$MEMLOG" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null' EXIT

# --- remaining wall-clock -> planned stop
LEFT=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null | head -n 1)
to_s() { local s=$1 d=0 h=0 m=0 x=0; case "$s" in *-*) d=${s%%-*}; s=${s#*-};; esac
  IFS=: read -r a b c <<< "$s"; if [ -n "${c:-}" ]; then h=$a; m=$b; x=$c; elif [ -n "${b:-}" ]; then m=$a; x=$b; else x=$a; fi
  echo $(( 10#$d*86400 + 10#$h*3600 + 10#$m*60 + 10#$x )); }
if [ -n "${LEFT:-}" ] && [ "$LEFT" != "UNLIMITED" ] && [ "$LEFT" != "INVALID" ]; then LEFT_S=$(to_s "$LEFT"); else LEFT_S=14400; fi
RUN_S=$(( LEFT_S - MARGIN_S )); [ $RUN_S -lt 300 ] && RUN_S=300
echo "TIME_LEFT_S=$LEFT_S RUN_S=$RUN_S"

SETARGS=()
for kv in $SET; do SETARGS+=(--set "$kv"); done
# PROCS = number of concurrent 'bindcraft design' processes on this ONE GPU (default 1).  BC2's own fan-out refuses >1 worker on a 24 GB card (its memory
# estimate is 11.8 GB/worker for the frag14 crop although the measured peak of one trajectory is 8.6 GB), so the throughput of the 3090s is raised by
# starting a 2nd independent process on the same campaign folder: BC2 campaigns are resumable and claim trajectories through .campaign_state.json (docs:
# 'a second process added for a GPU relies on' this).  Processes are started STAGGER_S apart (compile-lock contention); each gets its own log in the project folder.
PROCS=${PROCS:-1}; STAGGER_S=${STAGGER_S:-150}
t0=$(date +%s)
if [ "$PROCS" -le 1 ]; then
  timeout -s TERM -k 120 "$RUN_S" "$BC2_BIN" design "$CFG" "${SETARGS[@]}"
  rc=$?
else
  pids=(); rcfiles=()
  for i in $(seq 1 "$PROCS"); do
    rf="$PROJECT/proc${i}_${SLURM_JOB_ID:-0}.rc"; rcfiles+=("$rf"); rm -f "$rf"
    ( timeout -s TERM -k 120 $(( RUN_S - (i-1)*STAGGER_S )) "$BC2_BIN" design "$CFG" --set auto_multi_gpu=false "${SETARGS[@]}" > "$PROJECT/proc${i}_${SLURM_JOB_ID:-0}.log" 2>&1; echo $? > "$rf" ) &
    pids+=($!)
    echo "PROC_START i=$i pid=${pids[-1]} utc=$(date -u +%FT%TZ) log=$PROJECT/proc${i}_${SLURM_JOB_ID:-0}.log"
    [ "$i" -lt "$PROCS" ] && sleep "$STAGGER_S"
  done
  wait "${pids[@]}"
  rc=0
  for rf in "${rcfiles[@]}"; do r=$(cat "$rf" 2>/dev/null || echo 99); if [ "$r" -ne 0 ] && [ "$r" -ne 124 ] && [ "$r" -ne 143 ]; then rc=$r; elif [ "$rc" -eq 0 ] && { [ "$r" -eq 124 ] || [ "$r" -eq 143 ]; }; then rc=124; fi; done
  for i in $(seq 1 "$PROCS"); do echo "---- tail of proc$i log"; tail -n 8 "$PROJECT/proc${i}_${SLURM_JOB_ID:-0}.log" | cut -c1-240; done
fi
t1=$(date +%s)
echo "BC2_EXIT rc=$rc seconds=$((t1-t0)) utc=$(date -u +%FT%TZ)"
kill $SMI_PID 2>/dev/null
PEAK=$(awk -F', ' 'NR>1{v=$3; gsub(" MiB","",v); if(v+0>m)m=v+0} END{print m+0}' "$MEMLOG")
echo "PEAK_GPU_MEM_MiB=$PEAK"
NT=$(( $(wc -l < "$PROJECT/1_Trajectories/!_Trajectories.csv" 2>/dev/null || echo 1) - 1 ))
NR=$(( $(wc -l < "$PROJECT/2_Refolded/!_Refolded.csv" 2>/dev/null || echo 1) - 1 ))
NA=$(( $(wc -l < "$PROJECT/3_Ranked/!_Ranked.csv" 2>/dev/null || echo 1) - 1 ))
echo "BC2_TOTALS trajectories_rows=$NT refolded_rows=$NR accepted_rows=$NA (counts are line counts of the CSVs minus header; multi-line cells would inflate them; collect.py counts properly)"
echo -e "${SLURM_JOB_ID:-0}\t$HOST\t$(date -u +%FT%TZ)\t$rc\t$((t1-t0))\t$PEAK\t$CONFIG\t$SET" >> "$PROJECT/job_history.tsv"
echo "JOB_END utc=$(date -u +%FT%TZ)"
# a planned stop by 'timeout' (124) is the normal way for a production job to end
if [ $rc -eq 124 ] || [ $rc -eq 143 ]; then exit 0; fi
exit $rc
