#!/bin/bash
# launch_boltz2_screen.sh <boltz2_run_dir (with manifest.json)> <gpu a100|rtx3090|scavenge>  -- one gpu_task job per seed of the manifest (24G on 3090, 48G on A100)
# scavenge = partition scavenge_gpu, A5000 (24 GB), --requeue, 1.5 h wall: preemptible but RESUMABLE (boltz2_predict_pmhc.py run skips predictions that are already complete); used when the lab GPU nodes are
# memory-blocked by other users' jobs (2026-11-01: 64G no-GPU array jobs on r109u32n01/r109u24n01 pushed start estimates of the lab queue to Nov 3-6).
set -euo pipefail
ROOT=/gpfs/gibbs/pi/gerstein/yj329/pmhc/campaign; cd $ROOT
B=$1; GPU=$2; RUN=$(dirname $B); NAME=$(basename $RUN)
[ -f $B/manifest.json ] || { echo "no manifest in $B"; exit 2; }
PART=""; WALL=04:00:00
case $GPU in a100) G="--gres=gpu:a100:1 -c 8 --mem=48G";; rtx3090) G="--gres=gpu:rtx3090:1 -c 4 --mem=24G";; scavenge) G="--gres=gpu:a5000:1 -c 4 --mem=24G"; PART="-p scavenge_gpu --requeue"; WALL=01:30:00;; *) echo "gpu a100|rtx3090|scavenge"; exit 2;; esac
for S in $(python3 -c "import json;print(' '.join(map(str,json.load(open('$B/manifest.json'))['seeds'])))"); do
  [ -e $RUN/seed$S/job_id.txt ] && { echo "seed $S already has a job"; continue; }
  mkdir -p $RUN/seed$S
  JID=$(sbatch --parsable -J pmhc_${NAME}_s$S $G $PART -t $WALL --export=ALL,TASK_DIR=$RUN/seed$S,TOOL_ENV=use_boltz2_env,TASK_CMD="python \$PMHC/scripts/boltz2_predict_pmhc.py run --out \$PMHC/$B --only-seeds $S" slurm/gpu_task.sbatch)
  echo $JID > $RUN/seed$S/job_id.txt; echo "$NAME seed $S -> job $JID ($GPU)"
done
