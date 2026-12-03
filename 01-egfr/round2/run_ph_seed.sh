#!/bin/bash
# array: task t -> shard k = t % K, seed = 21 + t // K (K=10 shards); LIST=<list>, TAG=<tag> ; independent FastRelax (different Rosetta seed) + NREP=5 packs per state
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
K=10; k=$((SLURM_ARRAY_TASK_ID % K)); export SEED=$((21 + SLURM_ARRAY_TASK_ID / K))
NREP=5 python -u scripts/r3_phscore_seed.py $LIST round2/designs/phS_${TAG}_${SEED}_${k}.csv $k $K
