#!/bin/bash
# array shard k of K over $VARS -> ${OUT}_<k>.csv  (CPU)
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
NREP=${NREP:-2} SEED=$((51+SLURM_ARRAY_TASK_ID)) python -u scripts/r3c_thread.py ${VARS:-round2/tierC/variants_all.tsv} ${OUT:-round2/tierC/thread}_${SLURM_ARRAY_TASK_ID}.csv ${SLURM_ARRAY_TASK_ID} ${SLURM_ARRAY_TASK_COUNT}
