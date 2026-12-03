#!/bin/bash
# independent relaxations for shortlisted candidates: array t -> seed index t // K, shard t % K ; env ONLY=<csv name,vid>, K shards, seeds 21..24
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
K=${K:-10}; k=$((SLURM_ARRAY_TASK_ID % K)); sd=$((21 + SLURM_ARRAY_TASK_ID / K))
SEED=$sd SEEDTAG=s$sd NREP=3 python -u scripts/r3c_eval.py ${OUTD:-round2/tierC/af2} ${OUTD:-round2/tierC/af2}/evalseed_s${sd}_${k}.csv $k $K
