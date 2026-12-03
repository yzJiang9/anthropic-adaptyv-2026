#!/bin/bash
# array shard k of K over $LIST -> $OUT_<k>.csv    usage: LIST=<list.txt> OUT=<prefix> sbatch --array=0-N round2/tierB/run_metric.sh
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
NREP=${NREP:-3} python -u scripts/r3b_metric.py $LIST ${OUT}_${SLURM_ARRAY_TASK_ID}.csv ${SLURM_ARRAY_TASK_ID} ${SLURM_ARRAY_TASK_COUNT}
