#!/bin/bash
E=/gpfs/gibbs/pi/gerstein/yj329/EGFR; cd $E; source tools/pottsmpnn_venv/bin/activate
export PYTHONNOUSERSITE=1 TMPDIR=$E/tools/cache_potts/tmp OMP_NUM_THREADS=2
python -u round2/tierC/validate_shim.py
