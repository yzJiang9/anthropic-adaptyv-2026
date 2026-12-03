#!/bin/bash
# array shard k of K over parents in $VARS (tsv) -> $OUTD/af2_<k>.csv   (GPU, lab partition)
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
python -u scripts/r3c_af2.py ${VARS:-round2/tierC/variants_all.tsv} ${OUTD:-round2/tierC/af2} ${SLURM_ARRAY_TASK_ID} ${SLURM_ARRAY_TASK_COUNT}
