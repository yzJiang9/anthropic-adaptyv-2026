#!/bin/bash
# One generation->validation cycle: collect every finished BoltzGen run of waves 2 and 3, tier them, queue the new eligible designs for Boltz-2 (human+mouse), submit.
# usage: scripts/campaign/gen_cycle.sh      (idempotent: designs already predicted or queued are skipped)
source /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/environment/env.sh
cd $TNF
for W in wave2 wave3; do
  timeout 1500 $TNF_PY scripts/campaign/collect_wave.py --wave $W 2>&1 | tail -1 | cut -c1-150
  PILOT_SKIP_FAMILIES=1 timeout 1500 $TNF_PY scripts/pilot/pilot_analysis.py --designs tables/${W}_designs.tsv --out-prefix tables/$W > logs/tier_$W.log 2>&1
  TAGQ=w2v1; [ $W = wave3 ] && TAGQ=w3v1
  Q=tables/${W}_boltz_queue_$(date -u +%H%M).tsv
  $TNF_PY scripts/campaign/select_for_boltz.py --tiers tables/${W}_tiers.tsv --out $Q --max 600 | tail -1
  if [ -s $Q ] && [ "$(wc -l < $Q)" -gt 1 ]; then $TNF_PY scripts/campaign/launch_boltz.py --designs $Q --tag $TAGQ --chunk 12 --time 02:30:00 --submit 2>&1 | grep -c submitted; fi
done
