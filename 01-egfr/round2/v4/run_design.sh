#!/bin/bash
# usage: sbatch ... run_design.sh <parent index 0-3>
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
i=$1
OUT=round2/v4/design PARENTS=round2/v4/design/parents_V4.csv PROFSET="A,B,M1,K1,K2" VOFF=800 python -u scripts/r3b_design.py $i $((i+1)) v4p$i 40 200
