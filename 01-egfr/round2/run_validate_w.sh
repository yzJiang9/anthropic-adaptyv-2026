#!/bin/bash
# usage: VLIST=<csv> sbatch <flags> run_validate_w.sh <tag>
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
python -u scripts/r2_validate.py $VLIST round2/designs/validate_AF2_${1}_${SLURM_ARRAY_TASK_ID}.csv ${SLURM_ARRAY_TASK_ID} ${SLURM_ARRAY_TASK_COUNT} 2
