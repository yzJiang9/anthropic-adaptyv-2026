#!/bin/bash
# array shard k of K over $LIST (graft pdbs) -> $OUT_k.tsv ; CPU (ProteinMPNN via ColabDesign runs fine on CPU)
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
export TMPDIR=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/tmp
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
SEED=${SEED:-0} python -u scripts/r3d_mpnn.py ${LIST} ${OUT}_${SLURM_ARRAY_TASK_ID}.tsv ${NS:-16} ${TEMP:-0.2} ${SLURM_ARRAY_TASK_ID} ${SLURM_ARRAY_TASK_COUNT}
