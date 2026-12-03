#!/bin/bash
# array task k of K: helices k::K of helices.tsv docked onto cluster $CL (A: D364/E367/D369, B: E367/D369/E397); CPU only
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
export TMPDIR=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/tmp OMP_NUM_THREADS=1
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
SEED=${SEED:-31} python -u scripts/r3d_dock.py ${HEL:-round2/tierD/helices.tsv} ${CL:-A} ${OUTD:-round2/tierD/dock} ${SLURM_ARRAY_TASK_ID} ${SLURM_ARRAY_TASK_COUNT} ${NTRAJ:-60} ${KEEP:-6}
