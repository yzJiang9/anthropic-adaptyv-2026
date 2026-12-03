#!/bin/bash
# launch_aggregate.sh <boltz2_run_dir> <out_tsv>  -- run aggregate_boltz2.py (incl. ipSAE) as a CPU job; refuses unless every seed job of the run has DONE.json
set -euo pipefail
ROOT=/gpfs/gibbs/pi/gerstein/yj329/pmhc/campaign; cd $ROOT
B=$1; OUT=$2; SEEDS=${3:-}; RUN=$(dirname $B)
for S in ${SEEDS:-$(python3 -c "import json;print(' '.join(map(str,json.load(open('$B/manifest.json'))['seeds'])))")}; do
  [ -e $RUN/seed$S/DONE.json ] || { echo "seed $S of $RUN has no DONE.json yet -- not aggregating"; exit 3; }
done
JID=$(sbatch --parsable -J pmhc_agg_$(basename $RUN) -c 4 --mem=16G -t 03:00:00 --export=ALL,TASK_DIR=$RUN/agg${SEEDS:+_s${SEEDS// /_}},TOOL_ENV=use_analysis_env,EXPECT_FILES="$ROOT/$OUT",TASK_CMD="python -I \$PMHC/scripts/aggregate_boltz2.py --run \$PMHC/$B --out \$PMHC/$OUT ${SEEDS:+--only-seeds $SEEDS}" slurm/cpu_task.sbatch)
echo "$JID" > $RUN/agg${SEEDS:+_s${SEEDS// /_}}_job_id.txt; echo "aggregate $RUN -> job $JID"
