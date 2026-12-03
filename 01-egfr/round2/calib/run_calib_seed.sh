#!/bin/bash
# independent re-relaxation (different Rosetta seed) + NREP=5 packs: idx -> (complex = idx%16, seed = 11 + idx//16)
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/calib
K=$((SLURM_ARRAY_TASK_ID % 16)); export SEED=$((11 + SLURM_ARRAY_TASK_ID / 16))
NREP=5 python -u r2_phscore_calib_seed.py list_seed.txt csv/seed${SEED}_${K}.csv $K 16
