#!/bin/bash
# Unattended evidence post-processor (CPU, partition day): while the replicate / calibration / extra-design jobs run it parses new Boltz-2 outputs, rebuilds the unified evidence table,
# the pose / developability / cluster tables, the G3 calibration summary and reports/snapshot_latest.md; stops when no evidence job is left in the queue (final pass) or after 11.5 h.
# Nothing is selected, packaged or submitted here; final_select.py is only run into work/ by morning_snapshot.py.
#SBATCH -A gerstein
#SBATCH -p day
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 12:00:00
#SBATCH -J post_evidence
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha; cd "$TNF"; source environment/env.sh
PATTERN=${PATTERN:-'^bz_cal2zseed|^bz_zseed[2-6]rs[0-9]|^bz_h73p1|^bz_panel2|^af2_rs[0-9]_s1|^af2_h73p1|^af2_panel2|novelty_rs|^q_relax|^q_multiconf'}
STATE=$TNF/work/post_evidence_state.txt; touch "$STATE"
END=$(( $(date +%s) + 41400 ))
log() { echo "[$(date -u +%FT%TZ)] $*"; }
one_pass() {
  TAGS_NOW=${TAGS:-$(cd $TNF/validation && ls -d zseed* cal2zseed* 2>/dev/null | tr '\n' ' ')}      # replicate / calibration seed directories are discovered at every pass
  for t in $TAGS_NOW; do
    f=$TNF/validation/$t/pred_timing.tsv; [ -f "$f" ] || continue
    n=$(wc -l < "$f"); old=$(grep "^$t " "$STATE" | awk '{print $2}')
    if [ "$n" != "${old:-0}" ]; then
      log "refresh $t ($n timing rows)"
      if timeout 1500 $TNF_PY scripts/campaign/refresh_predictions.py --tag $t > logs/post_evidence_refresh_$t.log 2>&1; then
        grep -v "^$t " "$STATE" > "$STATE.tmp"; echo "$t $n" >> "$STATE.tmp"; mv "$STATE.tmp" "$STATE"
      else log "refresh $t FAILED (see logs/post_evidence_refresh_$t.log)"; fi
    fi
  done
  timeout 1500 $TNF_PY scripts/campaign/evidence_table.py 2>&1 | tail -1
  timeout 1500 $TNF_PY scripts/campaign/pose_consistency.py --ids work/research_set_v2.txt 2>&1 | tail -1
  timeout 1500 $TNF_PY scripts/campaign/developability.py --ids work/research_set_v2.txt > /dev/null 2>&1
  timeout 1500 $TNF_PY scripts/campaign/cluster_shortlist.py --ids work/research_set_v2.txt > /dev/null 2>&1
  timeout 1500 $TNF_PY scripts/campaign/evidence_table.py 2>&1 | tail -1
  timeout 1500 $TNF_PY scripts/campaign/morning_snapshot.py 2>&1 | tail -1
  timeout 900 $TNF_PY scripts/campaign/funnel_numbers.py > /dev/null 2>&1
  timeout 1500 $TNF_PY scripts/campaign/make_final_lists.py 2>&1 | tail -3
  if [ -f scripts/campaign/write_final_report.py ]; then
    timeout 600 $TNF_PY scripts/campaign/write_final_report.py 2>&1 | tail -1
  fi
}
log "post_evidence start; tags are discovered from validation/zseed* and validation/cal2zseed* at every pass"
while [ "$(date +%s)" -lt "$END" ]; do
  one_pass
  left=$(squeue -u $USER -h -o '%j' | grep -c -E "$PATTERN" || true)
  log "evidence jobs left in queue: $left"
  if [ "$left" -eq 0 ]; then
    log "no evidence job left -> quality extension (relaxation + multi-conformer pH for the designs outside research set v1), then final pass"
    timeout 14400 $TNF_PY scripts/campaign/quality_extension.py > logs/post_evidence_quality_extension.log 2>&1 || log "quality extension FAILED or timed out (see logs/post_evidence_quality_extension.log)"
    one_pass; break
  fi
  sleep 1200
done
log "post_evidence end"
