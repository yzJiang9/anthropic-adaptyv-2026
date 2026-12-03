#!/bin/bash
# Full pipeline for NEW backbones: ingest -> His-biased redesign + AF2 (human+mouse) -> relaxed 5-pack pH score -> novelty -> audit -> AF2 revalidation + Boltz-2 -> final selection.
# usage: sbatch -p priority -A prio_gerstein -c 8 --mem=24G -t 12:00:00 round2/wave.sh <tag> [min_acid]
TAG=$1; MINACID=${2:-2}; E=/gpfs/gibbs/pi/gerstein/yj329/EGFR; cd $E
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
GPU="-p pi_gerstein_gpu -A gerstein --gres=gpu:rtx3090:1"; CPU="-p priority -A prio_gerstein -c 1 --mem=4G"
log() { echo "[$(date +%H:%M:%S)] $*"; }
log "wave $TAG: convert BC2 designs, ingest backbones"
env -u PYTHONPATH tools/BindCraft2/.venv/bin/python scripts/bc2_convert.py | tail -n 1
python scripts/r3_ingest.py $TAG $MINACID | tee round2/logs/ingest_$TAG.txt | head -n 3
N=$(($(wc -l < round2/sel/backbones_new_$TAG.csv 2>/dev/null || echo 1)-1))
log "$N backbones to design"
if [ "$N" -eq 0 ]; then log "nothing new for wave $TAG, exiting"; exit 0; fi
if [ "$N" -gt 0 ]; then
  NT=$(( (N+1)/2 )); log "stage 1: $NT array tasks"
  SEL=$E/round2/sel/backbones_new_$TAG.csv sbatch --wait $GPU -c 2 --mem=12G -t 03:00:00 -J w${TAG}_s1 --array=0-$((NT-1)) -o round2/logs/w${TAG}_s1_%a.out round2/run_stage1_new.sh Fnew$TAG
  log "stage 1 done"
fi
python scripts/r2_make_phlist.py; NV=$(wc -l < round2/sel/ph_list_full.txt); cp round2/sel/ph_list_full.txt round2/sel/ph_list_$TAG.txt
if [ "$NV" -gt 0 ]; then
  NP=$(( (NV+5)/6 )); log "pH scoring $NV variants in $NP tasks"
  LIST=$E/round2/sel/ph_list_$TAG.txt sbatch --wait $CPU -t 03:00:00 -J w${TAG}_ph --array=0-$((NP-1)) -o round2/logs/w${TAG}_ph_%a.out round2/run_ph_new.sh $TAG
fi
log "audit"; NPROC=8 python scripts/r2_audit.py > round2/audit/AUDIT_SUMMARY_$TAG.txt 2>&1; tail -n 4 round2/audit/AUDIT_SUMMARY_$TAG.txt
python scripts/r3_wave_lists.py vallist $TAG | tee round2/logs/vallist_$TAG.txt; NVAL=$(grep -oE "^[0-9]+" round2/logs/vallist_$TAG.txt)
if [ "${NVAL:-0}" -gt 0 ]; then
  log "validation + Boltz-2 on $NVAL"
  VLIST=$E/round2/sel/val_list_$TAG.csv sbatch --wait $GPU -c 2 --mem=12G -t 03:00:00 -J w${TAG}_val --array=0-3 -o round2/logs/w${TAG}_val_%a.out round2/run_validate_w.sh $TAG &
  for k in 0 1; do tools/boltz_venv/bin/python scripts/r2_boltz_prep.py round2/boltz/$TAG/list_$k.csv round2/boltz/$TAG/in_$k; done
  BZD=round2/boltz/$TAG sbatch --wait $GPU -c 2 --mem=16G -t 03:00:00 -J w${TAG}_bz --array=0-1 -o round2/logs/w${TAG}_bz_%a.out round2/run_boltz_w.sh &
  wait; python scripts/r3_wave_lists.py merge $TAG
fi
log "multi-relaxation pH scoring (4 extra seeds) for shortlisted designs"
python scripts/r3_ph_list.py $TAG | tee round2/logs/phrobust_$TAG.txt; NR=$(grep -oE "^[0-9]+" round2/logs/phrobust_$TAG.txt)
if [ "${NR:-0}" -gt 0 ]; then LIST=$E/round2/sel/ph_robust_list_$TAG.txt TAG=$TAG sbatch --wait $CPU -t 04:00:00 -J w${TAG}_phs --array=0-39 -o round2/logs/w${TAG}_phs_%a.out round2/run_ph_seed.sh; fi
python scripts/r3_phrobust.py
log "re-audit + novelty screen + final selection"; NPROC=8 python scripts/r2_audit.py > round2/audit/AUDIT_SUMMARY_$TAG.txt 2>&1; tail -n 4 round2/audit/AUDIT_SUMMARY_$TAG.txt
python scripts/r3_novelty_append.py $TAG 2>&1 | tail -n 3
tools/boltz_venv/bin/python scripts/r3_propka.py | tail -n 1
python scripts/r2_final.py > round2/REPORT_final_$TAG.txt 2>&1; cat round2/REPORT_final_$TAG.txt | head -n 30
log "wave $TAG finished"
