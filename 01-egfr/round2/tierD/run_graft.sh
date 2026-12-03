#!/bin/bash
# array task k -> k-th pose of round2/tierD/docked/D*.pdb -> grafts onto helical-bundle backbones (CPU)
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
export TMPDIR=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/tmp OMP_NUM_THREADS=1
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
P=$(ls round2/tierD/docked/D*.pdb | sed -n "$((SLURM_ARRAY_TASK_ID+1))p"); N=$(basename $P .pdb | cut -d_ -f1)
python -u scripts/r3d_graft.py $P $N round2/tierD/graft ${TOPK:-10}
