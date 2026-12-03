#!/bin/bash
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
{ date; python scripts/r2_rank_full.py; python scripts/r2_select_final.py; } > round2/REPORT.txt 2>&1
