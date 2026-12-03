#!/bin/bash
# usage: LIST=<list.txt> sbatch <flags> run_ph_new.sh <tag>   (array; NREP=5 packs per state)
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
NREP=5 python -u scripts/r2_phscore.py $LIST round2/designs/phG_${1}_${SLURM_ARRAY_TASK_ID}.csv ${SLURM_ARRAY_TASK_ID} ${SLURM_ARRAY_TASK_COUNT}
