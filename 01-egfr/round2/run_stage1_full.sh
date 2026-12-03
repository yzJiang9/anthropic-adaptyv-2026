#!/bin/bash
# usage: sbatch <flags> run_stage1_full.sh <first> <last> <tag> [n_per_bias] [max_pred]   (full Domain III backbones, human + mouse prediction)
E=/gpfs/gibbs/pi/gerstein/yj329/EGFR
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd $E; SEL=$E/round2/sel/backbones_full_sel.csv MOUSE=1 python -u scripts/r2_design.py "$@"
