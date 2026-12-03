#!/bin/bash
# array shard k of K over $VARS (name,vid,seq,parent_pdb): thread + repack + pH metric -> $OUTD/thread_<k>.csv (CPU)
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
export TMPDIR=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/tmp OMP_NUM_THREADS=1
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
NREP=${NREP:-3} PACKREP=${PACKREP:-3} python -u scripts/r3d_thread.py ${VARS} ${OUTD} ${SLURM_ARRAY_TASK_ID} ${SLURM_ARRAY_TASK_COUNT}
