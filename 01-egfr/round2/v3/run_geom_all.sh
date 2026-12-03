#!/bin/bash
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0 >/dev/null 2>&1
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
python scripts/r6_post_reseed.py list
NPROC=16 python -u scripts/r6_geom.py round2/v3/poses.tsv round2/v3/pose_geom.csv
NPROC=16 python -u scripts/r6_geom.py round2/v3/poses_reseed.tsv round2/v3/pose_geom_reseed.csv
