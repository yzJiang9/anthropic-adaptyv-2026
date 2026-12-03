#!/bin/bash
#SBATCH -p pi_gerstein_gpu
#SBATCH -A gerstein
#SBATCH --gres=gpu:rtx3090:1
#SBATCH -c 2
#SBATCH --mem=12G
#SBATCH -t 03:00:00
#SBATCH -J tbT_s2
#SBATCH --exclude=r813u29n03
#SBATCH --array=0-8%3
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/tierB/design/logs/T2_%A_%a.out
# Tier-B generative route, SECOND pass (after r3b_run.sh): intermediate / anchor-sparing penalty profiles M1,M2,K1,K2 x hbias 3.5,5.0, variants v800+ (first pass: v600+).
# Same parents, same thresholds, outputs stage1_Tm<k>.csv (+_mouse,_ctrl) and <backbone>/v8NN_m1.pdb; r3b_collect.py merges both passes.   usage: sbatch scripts/r3b_run2.sh
E=/gpfs/gibbs/pi/gerstein/yj329/EGFR
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
export XDG_CACHE_HOME=$E/tools/xdg_cache TMPDIR=$E/tools/tmp PIP_CACHE_DIR=$E/tools/pip_cache
export VOFF=800 PROFSET=M1,M2,K1,K2 HBIAS=3.5,5.0
cd $E; k=${SLURM_ARRAY_TASK_ID:-0}
python -u scripts/r3b_design.py $((2*k)) $((2*k+2)) m${k} ${NB:-40} ${MAXP:-100}
