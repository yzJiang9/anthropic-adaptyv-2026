#!/bin/bash
#SBATCH -p priority -A prio_gerstein -c 8 --mem=48G -t 04:00:00 -J nov_buildpat -o /gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/novelty/logs/build_patents.%j.log
export TMPDIR=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/tmp PYTHONDONTWRITEBYTECODE=1
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
python3 scripts/r3_novelty_build_db.py patents
