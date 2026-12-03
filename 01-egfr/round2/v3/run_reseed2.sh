#!/bin/bash
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
NREP=3 python -u scripts/r6_reseed.py round2/v3/reseed_tasks2.tsv ${SLURM_ARRAY_TASK_ID}
