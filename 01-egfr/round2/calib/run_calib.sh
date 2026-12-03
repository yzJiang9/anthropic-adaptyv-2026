#!/bin/bash
# one complex per array task; REP selects the output csv (relaxed structure is cached, so REP>1 re-packs the same relaxed model)
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/calib
REP=${REP:-1}
NREP=5 python -u r2_phscore_calib.py list.txt csv/rep${REP}_${SLURM_ARRAY_TASK_ID}.csv ${SLURM_ARRAY_TASK_ID} ${SLURM_ARRAY_TASK_COUNT}
