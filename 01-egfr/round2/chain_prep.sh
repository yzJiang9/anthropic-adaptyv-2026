#!/bin/bash
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
python scripts/r2_make_phlist.py && python scripts/r2_make_fasta.py
