#!/bin/bash
E=/gpfs/gibbs/pi/gerstein/yj329/EGFR
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd $E; SEL=$E/round2/sel/backbones_r3.csv MOUSE=1 FIXHIS=1 MINHIS=1 python -u scripts/r2_design.py "$@"
