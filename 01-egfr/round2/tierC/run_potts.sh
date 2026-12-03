#!/bin/bash
# array: task k -> k-th parent of $LIST (relaxed complex pdbs) -> $OUTD ; CPU only
E=/gpfs/gibbs/pi/gerstein/yj329/EGFR; cd $E
source tools/pottsmpnn_venv/bin/activate
export HBPLUS_PATH=${HBPLUS_PATH:-$E/tools/hbplus_real} PYTHONNOUSERSITE=1 TMPDIR=$E/tools/cache_potts/tmp XDG_CACHE_HOME=$E/tools/cache_potts/xdg OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
P=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" $LIST)
NJOBS=${NJOBS:-4} python -u scripts/r3c_potts.py $P ${OUTD:-round2/tierC/potts} ${SPS:-3}
