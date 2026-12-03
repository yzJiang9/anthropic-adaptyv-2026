#!/bin/bash
# array shard k of K over $LIST (docked complexes) -> $OUTD/score_<k>.csv ; CPU. env NREP, FULL
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
export TMPDIR=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/tmp OMP_NUM_THREADS=1
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
NREP=${NREP:-3} FULL=${FULL:-0} python -u scripts/r3d_score.py ${LIST} ${OUTD:-round2/tierD/score}/score_${SLURM_ARRAY_TASK_ID}.csv ${SLURM_ARRAY_TASK_ID} ${SLURM_ARRAY_TASK_COUNT}
