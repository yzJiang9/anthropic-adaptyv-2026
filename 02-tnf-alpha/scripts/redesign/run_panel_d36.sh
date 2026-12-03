#!/bin/bash
# D1 panel rd4_d36p1 driver. Three stages so that never more than 4 GPUs are held at once (task D1 GPU share).
#
#   run_panel_d36.sh stage_a     submit wave 1 (AF2 1 GPU + ESMFold 1 GPU + Boltz seed 1 = 2 GPUs) and the dependent stage_b/stage_c drivers
#   run_panel_d36.sh stage_b     (run as a dependent CPU job) submit Boltz seeds 2 and 3 (4 GPU jobs)
#   run_panel_d36.sh stage_c     (run as a dependent CPU job) refresh prediction tables -> run_ph_v3.sh -> paired comparisons
#
# Every stage is restart-safe: the launchers skip finished predictions, refresh_predictions re-parses from scratch.
# Job ids are appended to work/redesign/d36/jobs.tsv and logs/campaign_jobs.tsv (by launch_boltz.py).
#SBATCH -A gerstein
#SBATCH -p day
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 02:00:00
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
cd "$TNF"
PY="$TNF/environment/venv_analysis/bin/python"
W="$TNF/work/redesign/d36"
IDS="$W/ids_panel1.txt"
DESIGNS="$W/panel1_designs.tsv"
JOBS="$W/jobs.tsv"
STAGE=${1:-${STAGE:-stage_a}}
mkdir -p "$W" "$TNF/work/shortlist/logs"
log() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$(date -u +%FT%TZ)" >> "$JOBS"; echo "SUBMITTED $1 $2 :: $3"; }
[ -f "$JOBS" ] || printf 'job_id\twhat\tdetail\tutc\n' > "$JOBS"

boltz_seed() {  # $1 = seed, $2 = tag, $3... = extra ; prints ONLY the submitted job ids (log goes to the file)
  local seed=$1 tag=$2; shift 2
  "$PY" "$TNF/scripts/campaign/launch_boltz.py" --designs "$DESIGNS" --tag "$tag" --species human mouse \
        --seed "$seed" --chunk 12 --time 01:30:00 --submit "$@" > "$W/launch_boltz_${tag}.log" 2>&1
  grep -oE '^submitted [0-9]+' "$W/launch_boltz_${tag}.log" | awk '{print $2}'
}

case "$STAGE" in

stage_a)
  echo "STAGE_A utc=$(date -u +%FT%TZ) designs=$(tail -n +2 "$DESIGNS" | wc -l)"
  # ---- AF2-multimer human+mouse, fused_template, model_1+model_2, SEED 0 only (dropout off => seed is inert)
  AF2=$(sbatch --parsable -J af2mm_rd4d36p1 -t 01:30:00 \
        --export=ALL,DESIGNS="$DESIGNS",TAG=af2_rd4d36p1,SEED=0,SPECIES="human;mouse",MODELS="model_1_multimer_v3;model_2_multimer_v3" \
        "$TNF/jobs/af2mm_check.sbatch")
  log "$AF2" af2 "AF2-multimer fused_template m1+m2 seed0 human+mouse, 24 panel designs, tag af2_rd4d36p1"
  # ---- ESMFold free-binder monomers (fold check for the paired comparison)
  "$PY" - <<'EOF'
import pandas as pd
W="/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/work/redesign/d36"
d=pd.read_csv(f"{W}/panel1_designs.tsv",sep="\t")
with open(f"{W}/panel1.fasta","w") as fh:
    for r in d.itertuples(): fh.write(f">{r.design_id}\n{r.sequence}\n")
print("fasta",len(d))
EOF
  ESM=$(sbatch --parsable -J esm_rd4d36p1 -t 00:30:00 \
        --export=ALL,FASTA="$W/panel1.fasta",OUT="$TNF/work/redesign/d36/esmfold" \
        "$TNF/scripts/shortlist/esmfold_monomer.sbatch")
  log "$ESM" esmfold "ESMFold monomers (pLDDT/pTM) of the 24 panel sequences -> work/redesign/d36/esmfold"
  # ---- Boltz-2 seed 1 (2 chunks of 12 designs x 2 species, ~35 min each on a 3090)
  B1=$(boltz_seed 1 rd4d36p1)
  for j in $B1; do log "$j" boltz_seed1 "Boltz-2 human+mouse trimer seed 1, tag rd4d36p1"; done
  B1C=$(echo $B1 | tr ' ' ':')
  # ---- dependent driver: seeds 2 and 3 once seed 1 has released its GPUs
  DEP="afterany:${B1C}"
  SB=$(sbatch --parsable -J d1_stage_b --dependency="$DEP" --kill-on-invalid-dep=yes \
        "$TNF/scripts/redesign/run_panel_d36.sh" stage_b)
  log "$SB" driver_stage_b "submits Boltz-2 seeds 2+3 (tags zseed2rd4d36p1, zseed3rd4d36p1) after seed 1 finishes; dependency $DEP"
  # ---- dependent driver: tables + pH + paired, after stage_b and AF2/ESMFold
  SC=$(sbatch --parsable -J d1_stage_c --dependency="afterany:${SB}:${AF2}:${ESM}" \
        "$TNF/scripts/redesign/run_panel_d36.sh" stage_c)
  log "$SC" driver_stage_c "refresh_predictions + run_ph_v3.sh --name d36p1 + d36_paired.py"
  echo "STAGE_A_DONE utc=$(date -u +%FT%TZ)"
  ;;

stage_b)
  echo "STAGE_B utc=$(date -u +%FT%TZ)"
  B2=$(boltz_seed 2 zseed2rd4d36p1)
  for j in $B2; do log "$j" boltz_seed2 "Boltz-2 human+mouse trimer seed 2, tag zseed2rd4d36p1"; done
  B3=$(boltz_seed 3 zseed3rd4d36p1)
  for j in $B3; do log "$j" boltz_seed3 "Boltz-2 human+mouse trimer seed 3, tag zseed3rd4d36p1"; done
  ALL=$(echo $B2 $B3 | tr ' ' ':')
  SC=$(sbatch --parsable -J d1_stage_c --dependency="afterany:${ALL}" \
        "$TNF/scripts/redesign/run_panel_d36.sh" stage_c)
  log "$SC" driver_stage_c "refresh_predictions + run_ph_v3.sh + d36_paired.py after seeds 2+3"
  echo "STAGE_B_DONE utc=$(date -u +%FT%TZ)"
  ;;

stage_c)
  echo "STAGE_C utc=$(date -u +%FT%TZ)"
  for t in rd4d36p1 zseed2rd4d36p1 zseed3rd4d36p1; do
    if [ -d "$TNF/validation/$t" ]; then
      "$PY" "$TNF/scripts/campaign/refresh_predictions.py" --tag "$t" 2>&1 | tail -5
    else
      echo "NO_VALIDATION_DIR $t (nothing parsed)"
    fi
  done
  "$PY" "$TNF/scripts/campaign/developability.py" --ids "$IDS" --out "$TNF/tables/d36p1_developability.tsv" 2>&1 | tail -3
  # refresh the paired table with whatever evidence exists now (never leave it stale); the dependent job below redoes it after the pH pipeline
  "$PY" "$TNF/scripts/redesign/d36_paired.py" --panel rd4_d36p1 2>&1 | tail -30
  # ---- R1b's independence-aware, quality-gated pH pipeline (poll: R1b may still be writing it)
  if [ -x "$TNF/scripts/quality/run_ph_v3.sh" ]; then
    "$TNF/scripts/quality/run_ph_v3.sh" --ids "$IDS" --name d36p1 2>&1 | tee "$W/run_ph_v3_d36p1.log"
    PHJ=$(grep -oE '[0-9]{7,}' "$W/run_ph_v3_d36p1.log" | tr '\n' ' ')
    echo "PH_V3_JOBS $PHJ"
    for j in $PHJ; do log "$j" ph_v3 "R1b run_ph_v3.sh --name d36p1 chain step"; done
    # paired comparisons must run AFTER the pH tables exist
    LAST=$(echo $PHJ | awk '{print $NF}')
    if [ -n "$LAST" ]; then
      PJ=$(sbatch --parsable -J d1_paired -A gerstein -p day -c 2 --mem=8G -t 01:00:00 \
            --dependency="afterany:${LAST}" -o "$TNF/logs/%x_%j.out" -e "$TNF/logs/%x_%j.err" \
            --wrap "$PY $TNF/scripts/redesign/d36_paired.py --panel rd4_d36p1")
      log "$PJ" paired "d36_paired.py after the pH v3 pipeline"
    fi
  else
    echo "PH_V3_MISSING: scripts/quality/run_ph_v3.sh not available; run manually:"
    echo "  scripts/quality/run_ph_v3.sh --ids $IDS --name d36p1"
    "$PY" "$TNF/scripts/redesign/d36_paired.py" --panel rd4_d36p1 2>&1 | tail -20
  fi
  echo "STAGE_C_DONE utc=$(date -u +%FT%TZ)"
  ;;

*) echo "unknown stage $STAGE"; exit 2;;
esac
