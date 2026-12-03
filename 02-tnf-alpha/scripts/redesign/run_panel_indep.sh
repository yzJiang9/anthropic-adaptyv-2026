#!/bin/bash
# D2 panel post-processing pipeline (independent backbone families, run_tag rd4_ind).
# Submitted with sbatch dependencies on the panel prediction jobs and returns immediately; nothing is published here.
#
#   sbatch -A gerstein -p day -d afterany:<boltz/af2/esm job ids> \
#          --export=ALL,TAGS="rd4ind zseed2rd4ind zseed3rd4ind",IDS=work/redesign/indep/ids_panel1.txt,PHNAME=indp1 \
#          scripts/redesign/run_panel_indep.sh
#
# Steps
#   (i)   scripts/campaign/refresh_predictions.py --tag <each TAG>            parse the new Boltz-2 outputs into tables/<tag>_predictions.tsv
#   (ii)  scripts/quality/run_ph_v3.sh --ids $IDS --name $PHNAME              R1b's chained pH pipeline, as soon as that script exists (polled)
#   (iii) scripts/redesign/indep_paired.py                                    tables/paired_comparisons_indep.tsv (variant vs parent, matched source)
#   plus  scripts/redesign/indep_checks.py / indep_sites.py refresh for the panel ids, and developability of the panel.
# If scripts/quality/run_ph_v3.sh is still missing when the poll window ends, the exact pending command is written to
# work/redesign/indep/PENDING_run_ph_v3.txt and the run continues (no pH numbers are invented).
#SBATCH -A gerstein
#SBATCH -p day
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 08:00:00
#SBATCH -J rd4ind_panel
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
cd "$TNF"
source environment/env.sh
WORK=$TNF/work/redesign/indep
mkdir -p "$WORK"
TAGS=${TAGS:-"rd4ind zseed2rd4ind zseed3rd4ind"}
TAGS=${TAGS//,/ }
IDS=${IDS:-$WORK/ids_panel1.txt}
case "$IDS" in /*) ;; *) IDS=$TNF/$IDS;; esac
PHNAME=${PHNAME:-indp1}
PH_WAIT_MIN=${PH_WAIT_MIN:-180}          # minutes to poll for R1b's scripts/quality/run_ph_v3.sh
PANEL=${PANEL:-$TNF/tables/redesign_candidates_indep.tsv}
log() { echo "[$(date -u +%FT%TZ)] $*"; }

log "START job=${SLURM_JOB_ID:-none} host=$(hostname -s) tags='$TAGS' ids=$IDS phname=$PHNAME"

# ---------------------------------------------------------------- (i) parse the new Boltz-2 predictions
for t in $TAGS; do
  if [ -d "$TNF/validation/$t" ]; then
    log "refresh_predictions --tag $t"
    timeout 2400 "$TNF_PY" "$TNF/scripts/campaign/refresh_predictions.py" --tag "$t" \
        > "$TNF/logs/rd4ind_refresh_$t.log" 2>&1 || log "refresh $t FAILED (logs/rd4ind_refresh_$t.log)"
  else
    log "validation/$t does not exist - skipped"
  fi
done

# ---------------------------------------------------------------- panel-level checks (own paths only)
# panel checks go to work/redesign/indep/ (D2 scratch); the site audit is re-run on the UNION of the six
# screened candidates and the panel so that tables/indep_site_audit.tsv keeps every row it already had.
if [ -s "$IDS" ]; then
  SITE_IDS=$WORK/ids_site_audit.txt
  cat "$WORK/candidates_all.txt" "$IDS" 2>/dev/null | sort -u | grep . > "$SITE_IDS"
  log "indep_checks.py on the panel ids -> work/redesign/indep/indep_panel_*"
  timeout 3600 "$TNF_PY" "$TNF/scripts/redesign/indep_checks.py" --ids "$IDS" \
      --out-prefix "$WORK/indep_panel" > "$TNF/logs/rd4ind_checks.log" 2>&1 || log "indep_checks FAILED"
  log "indep_sites.py on $(wc -l < "$SITE_IDS") ids (candidates + panel)"
  timeout 10800 "$TNF_PY" "$TNF/scripts/redesign/indep_sites.py" --ids "$SITE_IDS" --species human \
      --out-prefix "$TNF/tables/indep" > "$TNF/logs/rd4ind_sites.log" 2>&1 || log "indep_sites FAILED"
  log "developability of the panel"
  timeout 600 "$TNF_PY" "$TNF/scripts/campaign/developability.py" --ids "$IDS" \
      --out "$WORK/developability_panel.tsv" > /dev/null 2>&1 || log "developability FAILED"
  log "re-run the pre-registered selection rule with the complete seed set (record only)"
  timeout 1200 "$TNF_PY" "$TNF/scripts/redesign/indep_select.py" --novelty "$TNF/novelty/rd4ind/novelty_summary.tsv" \
      --boltz-seed-max 6 --out "$WORK/selection_ranking_v4_seeds1to6.tsv" \
      > "$TNF/logs/rd4ind_select_seed6.log" 2>&1 || log "indep_select FAILED"
  log "NOTE: work/redesign/indep/selection_ranking_v4.tsv records the EXECUTED decision (seeds 1-4) and is never overwritten"
fi

# ---------------------------------------------------------------- (ii) R1b's pH pipeline (polled, never faked)
RUNPH=$TNF/scripts/quality/run_ph_v3.sh
PENDING=$WORK/PENDING_run_ph_v3.txt
deadline=$(( $(date +%s) + PH_WAIT_MIN * 60 ))
while [ ! -x "$RUNPH" ] && [ ! -f "$RUNPH" ] && [ "$(date +%s)" -lt "$deadline" ]; do sleep 120; done
if [ -f "$RUNPH" ]; then
  log "run_ph_v3.sh found -> bash $RUNPH --ids $IDS --name $PHNAME"
  rm -f "$PENDING"
  bash "$RUNPH" --ids "$IDS" --name "$PHNAME" > "$TNF/logs/rd4ind_run_ph_v3.log" 2>&1
  rc=$?
  log "run_ph_v3.sh exit rc=$rc (chained sbatch pipeline; its own job ids are in logs/rd4ind_run_ph_v3.log)"
  grep -Eo '[0-9]{7,9}' "$TNF/logs/rd4ind_run_ph_v3.log" | sort -u | tr '\n' ' ' > "$WORK/run_ph_v3_job_ids.txt" 2>/dev/null
else
  {
    echo "# PENDING as of $(date -u +%FT%TZ): scripts/quality/run_ph_v3.sh does not exist."
    echo "# Run this EXACT command once R1b has published it; nothing else in the D2 pipeline is blocked by it."
    echo "bash $RUNPH --ids $IDS --name $PHNAME"
    echo "# then:"
    echo "$TNF_PY $TNF/scripts/redesign/indep_paired.py --panel $PANEL --tags $(echo $TAGS | tr ' ' ',')"
  } > "$PENDING"
  log "run_ph_v3.sh STILL MISSING after ${PH_WAIT_MIN} min -> pending command written to $PENDING"
fi

# ---------------------------------------------------------------- (iii) paired comparisons
log "indep_paired.py"
timeout 3600 "$TNF_PY" "$TNF/scripts/redesign/indep_paired.py" --panel "$PANEL" \
    --tags "$(echo $TAGS | tr ' ' ',')" --out "$TNF/tables/paired_comparisons_indep.tsv" \
    > "$TNF/logs/rd4ind_paired.log" 2>&1 || log "indep_paired FAILED (logs/rd4ind_paired.log)"
tail -5 "$TNF/logs/rd4ind_paired.log" || true

log "END"
