#!/bin/bash
# extra complexes (list_extra.txt), 3 replicates run sequentially in one job (relax is cached after rep 1)
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/calib
for REP in 1 2 3; do NREP=5 python -u r2_phscore_calib.py list_extra.txt csv/extra_rep${REP}.csv; done
