#!/bin/bash
# aggregate_ready.sh <run-glob e.g. 'runs/S003_W2_shard*'> <analysis prefix e.g. analysis/pos_neg_S003>  -- for every run dir and seed whose seed job has DONE.json and that has no aggregate yet,
# submit launch_aggregate.sh (CPU job). Output names <prefix>_<shardname>_s<seed>.tsv. A seed whose DONE.json is missing is reported and skipped (a job id is not a result).
set -uo pipefail
ROOT=/gpfs/gibbs/pi/gerstein/yj329/pmhc/campaign; cd "$ROOT"
n=0; wait_n=0
for R in $1; do
  [ -f "$R/boltz2/manifest.json" ] || continue
  for S in $(python3 -c "import json;print(' '.join(map(str,json.load(open('$R/boltz2/manifest.json'))['seeds'])))"); do
    OUT="$2_$(basename "$R" | sed -E 's/^S[0-9]+_//')_s$S.tsv"
    if [ -s "$OUT" ] || [ -e "$R/agg_s${S}_job_id.txt" ]; then continue; fi
    if [ -e "$R/seed$S/DONE.json" ]; then bash scripts/launch_aggregate.sh "$R/boltz2" "$OUT" "$S" | tail -1; n=$((n+1)); else wait_n=$((wait_n+1)); fi
  done
done
echo "submitted $n aggregations; $wait_n seed jobs not DONE yet"
