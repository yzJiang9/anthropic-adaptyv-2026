#!/bin/bash
# BoltzGen motif scaffolding (tier D). env: SPEC=<yaml path under round2/tierD/bg/specs>, TAG, NDES, BUDGET, EXTRA.  GPU, lab partition, mem 72G (analysis step peaks ~50 GB), always --reuse.
set -uo pipefail
E=/gpfs/gibbs/pi/gerstein/yj329/EGFR
source $E/boltzgen/env.sh; export HF_HUB_OFFLINE=1 HF_HOME=$CB/hf
cd $E/round2/tierD/bg
source $E/tools/boltzgen_venv/bin/activate
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date) spec=$SPEC tag=$TAG ndes=$NDES budget=$BUDGET extra=${EXTRA:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv
boltzgen run $SPEC --output $E/round2/tierD/bg/out/$TAG --protocol protein-anything --num_designs $NDES --budget $BUDGET \
   --inverse_fold_avoid C --cache $CB/models --devices 1 --num_workers 2 --reuse ${EXTRA:-}
rc=$?; echo "boltzgen exit code $rc; end=$(date)"; exit $rc
