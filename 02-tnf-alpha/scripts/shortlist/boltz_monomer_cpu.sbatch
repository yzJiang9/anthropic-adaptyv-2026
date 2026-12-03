#!/bin/bash
# CPU fallback of scripts/shortlist/boltz_monomer.sbatch for a congested GPU queue: the same Boltz-2 single-sequence monomer predictions on a CPU node of the day partition.
# Usage: sbatch -J sl_boltzmono_cpu --export=ALL,INDIR=<yaml dir>,OUT=<output dir>,SHARD=0/2[,SEED=1,DIFFUSION_SAMPLES=1] scripts/shortlist/boltz_monomer_cpu.sbatch
# SHARD=i/n : this job predicts every n-th yaml starting at i (parallel CPU jobs); existing predictions are skipped (a later GPU run of the same OUT skips them too).
#SBATCH -A gerstein
#SBATCH -p day
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/work/shortlist/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/work/shortlist/logs/%x_%j.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
EGFR=/gpfs/gibbs/pi/gerstein/yj329/EGFR            # READ-ONLY toolchain
cd "$TNF"
: "${INDIR:?set INDIR}"; : "${OUT:?set OUT}"
SHARD=${SHARD:-0/1}; SI=${SHARD%/*}; SN=${SHARD#*/}
SEED=${SEED:-1}; DS=${DIFFUSION_SAMPLES:-1}; REC=${RECYCLING:-3}; SAMP=${SAMPLING:-200}
mkdir -p "$OUT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
CACHE=$TNF/environment/cache
export HF_HOME=$CACHE/hf XDG_CACHE_HOME=$CACHE/xdg TORCH_HOME=$CACHE/torch TRITON_CACHE_DIR=$CACHE/triton NUMBA_CACHE_DIR=$CACHE/numba TMPDIR=$CACHE/tmp
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$NUMBA_CACHE_DIR" "$TMPDIR"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
BOLTZ=$EGFR/tools/boltz_venv/bin/boltz
BCACHE=$EGFR/tools/boltz_cache
echo "JOB_START host=$(hostname -s) job=${SLURM_JOB_ID:-none} utc=$(date -u +%FT%TZ) shard=$SHARD seed=$SEED samples=$DS recycling=$REC sampling=$SAMP device=cpu"
RC_ALL=0; K=0
for Y in "$INDIR"/*.yaml; do
  K=$((K+1)); [ $(( (K-1) % SN )) -eq "$SI" ] || continue
  N=$(basename "$Y" .yaml)
  if ls "$OUT"/boltz_results_"$N"/predictions/"$N"/*_model_0.cif >/dev/null 2>&1; then echo "SKIP existing $N"; continue; fi
  t0=$(date +%s)
  "$BOLTZ" predict "$Y" --out_dir "$OUT" --cache "$BCACHE" --model boltz2 --accelerator cpu --devices 1 \
      --diffusion_samples "$DS" --recycling_steps "$REC" --sampling_steps "$SAMP" --seed "$SEED" \
      --output_format mmcif --write_full_pae --num_workers 1 --no_kernels
  rc=$?; t1=$(date +%s)
  echo "PRED_TIMING name=$N rc=$rc seconds=$((t1-t0)) device=cpu utc=$(date -u +%FT%TZ)"
  echo -e "${SLURM_JOB_ID:-0}\t$N\t$rc\t$((t1-t0))\tcpu" >> "$OUT/pred_timing.tsv"
  [ $rc -ne 0 ] && RC_ALL=$rc
done
echo "JOB_END utc=$(date -u +%FT%TZ) rc=$RC_ALL"
exit $RC_ALL
