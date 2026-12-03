#!/bin/bash
# usage: sbatch <slurm flags> run_stage1.sh <first> <last> <tag> [n_per_bias] [max_pred]
E=/gpfs/gibbs/pi/gerstein/yj329/EGFR
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd $E; python -u scripts/r2_design.py "$@"
