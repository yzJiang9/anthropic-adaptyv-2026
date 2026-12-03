#!/bin/bash
# AF2 (ColabDesign, scripts/r3c_af2.py) shard k of K over $VARS -> $OUTD/af2_<k>.csv ; GPU, lab partition
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
python -u scripts/r3c_af2.py ${VARS} ${OUTD} ${SLURM_ARRAY_TASK_ID:-0} ${SLURM_ARRAY_TASK_COUNT:-1}
