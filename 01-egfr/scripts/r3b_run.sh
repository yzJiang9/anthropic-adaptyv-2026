#!/bin/bash
#SBATCH -p pi_gerstein_gpu
#SBATCH -A gerstein
#SBATCH --gres=gpu:rtx3090:1
#SBATCH -c 2
#SBATCH --mem=12G
#SBATCH -t 03:00:00
#SBATCH -J tbT_s1
#SBATCH --exclude=r813u29n03
#SBATCH --array=0-8%4
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/tierB/design/logs/T_%A_%a.out
# Tier-B generative route, stage 1: weak-baseline / strong-His-cluster MPNN redesign + AF2 human/mouse.  One array task = 2 parents (rows 2k, 2k+1 of round2/tierB/design/parents_T.csv);
# 18 parents -> --array=0-8, %4 = at most 4 GPUs at once. Output stage1_T<k>.csv (+ _mouse, _ctrl), complexes <backbone>/v6NN_m1.pdb, all under $OUT (default round2/tierB/design).
# usage: sbatch scripts/r3b_run.sh            smoke test: sbatch --array=0-0 --export=ALL,SMOKE=1,OUT=<dir>,NB=12,MAXP=6 scripts/r3b_run.sh
E=/gpfs/gibbs/pi/gerstein/yj329/EGFR
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
export XDG_CACHE_HOME=$E/tools/xdg_cache TMPDIR=$E/tools/tmp PIP_CACHE_DIR=$E/tools/pip_cache      # home is at its file-count quota: never cache under ~
cd $E; k=${SLURM_ARRAY_TASK_ID:-0}
python -u scripts/r3b_design.py $((2*k)) $((2*k+2)) ${TAGPFX:-}${k} ${NB:-45} ${MAXP:-150}
