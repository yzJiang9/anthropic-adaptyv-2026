#!/bin/bash
# ESMFold monomer predictions (pLDDT/pTM) of the shortlist designs, 1 GPU, lab partition (pattern of jobs/boltz_validate.sbatch).
# Usage: sbatch -J sl_esmfold --export=ALL,FASTA=<queries.fasta>,OUT=<outdir> scripts/shortlist/esmfold_monomer.sbatch
#SBATCH -A gerstein
#SBATCH -p pi_gerstein_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH --requeue
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/work/shortlist/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/work/shortlist/logs/%x_%j.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
EGFR=/gpfs/gibbs/pi/gerstein/yj329/EGFR            # READ-ONLY toolchain
cd "$TNF"
: "${FASTA:?set FASTA}"; : "${OUT:?set OUT}"
mkdir -p "$OUT"
if ! "$TNF/environment/venv_analysis/bin/python" "$TNF/scripts/ledger.py" check --limit "${GPU_HOURS_LIMIT:-1000000}"; then
  echo "BUDGET_GUARD: cumulative GPU-hours >= limit; refusing to run"; exit 3
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "JOB_START host=$(hostname -s) job=${SLURM_JOB_ID:-none} utc=$(date -u +%FT%TZ) fasta=$FASTA out=$OUT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
PY=$EGFR/tools/esm_venv/bin/python
# faulty-GPU guard (one A100 slot on r813u29n03 fails with 'Unable to determine the device handle'): requeue instead of burning the job
if ! "$PY" -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo -e "${SLURM_JOB_ID:-0}\t$(hostname -s)\t${CUDA_VISIBLE_DEVICES:-}\t$(date -u +%FT%TZ)" >> "$TNF/logs/bad_gpu_events.tsv"
  echo "BAD_GPU: no usable CUDA device on $(hostname -s) (restart count ${SLURM_RESTART_COUNT:-0}); requeueing"
  if [ "${SLURM_RESTART_COUNT:-0}" -lt 30 ]; then sleep 60; scontrol requeue "${SLURM_JOB_ID}"; exit 0; else exit 4; fi
fi
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 5 > "$OUT/gpu_mem_${SLURM_JOB_ID:-0}.csv" &
SMI_PID=$!; trap 'kill $SMI_PID 2>/dev/null' EXIT
t0=$(date +%s)
"$PY" "$TNF/scripts/shortlist/esmfold_monomer.py" "$FASTA" "$OUT" cuda
rc=$?
PEAK=$(awk -F', ' 'NR>1{gsub(" MiB","",$2); if($2+0>m)m=$2+0} END{print m}' "$OUT/gpu_mem_${SLURM_JOB_ID:-0}.csv")
echo "PEAK_GPU_MEM_MiB=$PEAK"
echo "JOB_END utc=$(date -u +%FT%TZ) rc=$rc seconds=$(( $(date +%s) - t0 ))"
exit $rc
