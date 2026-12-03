#!/bin/bash
# usage: SEL=<backbones csv> sbatch <flags> run_stage1_new.sh <tagprefix>     array task k handles backbones [2k, 2k+2)
E=/gpfs/gibbs/pi/gerstein/yj329/EGFR
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd $E; k=$SLURM_ARRAY_TASK_ID; MOUSE=1 python -u scripts/r2_design.py $((2*k)) $((2*k+2)) ${1}_${k}
