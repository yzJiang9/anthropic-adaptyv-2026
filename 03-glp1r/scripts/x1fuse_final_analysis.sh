#!/bin/bash
# x1fuse: CPU analysis chain (idempotent; every step caches). Run with sbatch -A gerstein -p day -c 8 --mem=32G -t 03:00:00 scripts/x1fuse_final_analysis.sh [OUTDIR]
# Writes only below OUTDIR (default reports/genexp_x1fuse_data). Steps: arm tables + stats -> pool_inventory sequence + structure descriptors (DSSP, US-align vs 52 known-agonist chains and
# an ideal helix) of the accepted backbones/sequences -> pipeline-cluster diversity vs the native pool -> Boltz-2 triage evaluation (when predictions exist).
set -u
cd /gpfs/gibbs/pi/gerstein/yj329/GLP1R
export PYTHONNOUSERSITE=1
PY=envs/analysis/bin/python
O=${1:-reports/genexp_x1fuse_data}
mkdir -p "$O"
module load DSSP/4.4.7-GCC-12.2.0 >/dev/null 2>&1
source envs/gpu_env.sh >/dev/null 2>&1
echo "[x1fuse_final] $(date -u +%FT%TZ) tables"
$PY scripts/x1fuse_analyze.py tables --recipes 'smoke_x1fuse_*' --out "$O" && $PY scripts/x1fuse_analyze.py stats --out "$O" --ref smoke_x1fuse_ctl > "$O/stats_arms.log" 2>&1
echo "[x1fuse_final] $(date -u +%FT%TZ) struct"
$PY scripts/pool_inventory.py struct --candidates "$O/arm_candidates.tsv" --out "$O/inv" --workers 8 --local-max 100000
echo "[x1fuse_final] $(date -u +%FT%TZ) seq"
$PY scripts/pool_inventory.py seq --candidates "$O/arm_candidates.tsv" --out "$O/inv" --workers 8
echo "[x1fuse_final] $(date -u +%FT%TZ) diversity"
$PY scripts/x1fuse_diversity.py --candidates "$O/arm_candidates.tsv" --out "$O/diversity"
if ls runs/*/tasks/pred_b2_x1fuseTri*/predictions.tsv >/dev/null 2>&1; then
  echo "[x1fuse_final] $(date -u +%FT%TZ) triage"
  $PY scripts/x1fuse_triage_eval.py --task-glob 'pred_b2_x1fuseTri*' --sample-index tmp/x1fuse/triage/batch*/sample_index.tsv --out "$O/triage" > "$O/triage_by_arm.log" 2>&1
fi
echo "[x1fuse_final] $(date -u +%FT%TZ) done"
