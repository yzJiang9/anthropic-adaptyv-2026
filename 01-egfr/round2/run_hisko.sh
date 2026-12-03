#!/bin/bash
# array: shard k of K (=SLURM_ARRAY_TASK_COUNT) over round2/sel/hisko_list.txt -> round2/designs/hisko_<k>.csv
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
NREP=5 python -u scripts/r3_hisko.py ${LIST:-round2/sel/hisko_list.txt} round2/designs/hisko_${TAG:-all}_${SLURM_ARRAY_TASK_ID}.csv ${SLURM_ARRAY_TASK_ID} ${SLURM_ARRAY_TASK_COUNT}
