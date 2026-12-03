#!/bin/bash
# usage: LIST=<parents.txt> OUTD=<outdir> [MAXA MAXB] sbatch --array=0-N round2/tierB/run_shave.sh   (task k handles line k+1)
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
P=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" $LIST)
NREP=${NREP:-2} SEED=$((41+SLURM_ARRAY_TASK_ID)) python -u scripts/r3b_shave.py $P ${OUTD:-round2/tierB/shave} ${MAXA:-6} ${MAXB:-8}
