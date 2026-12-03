#!/bin/bash
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
L=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" ${CANDS:-round2/tierF/cands.tsv}); N=$(echo "$L" | cut -f1); P=$(echo "$L" | cut -f2)
NREP=${NREP:-2} SEED=$((61+SLURM_ARRAY_TASK_ID)) python -u scripts/r4_mech.py $N $P ${OUTD:-round2/tierF/mech}
