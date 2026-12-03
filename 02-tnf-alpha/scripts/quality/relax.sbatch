#!/bin/bash
# Restrained implicit-solvent relaxation (scripts/quality/relax_restrained.py), OpenMM CUDA, 1 GPU per array task.  NOT submitted automatically.
# Usage:  sbatch -J q_relax --array=0-9%3 scripts/quality/relax.sbatch LIST [CHUNK] [OUT_ROOT]
#   LIST     TSV: design_id<TAB>source<TAB>species<TAB>structure   (scripts/quality/make_relax_list.py)
#   CHUNK    structures per array task (default 16);  array throttle %3 = at most 3 GPUs of this track at any time
#   OUT_ROOT default structures_relaxed
# Restart-safe: a structure whose structures_relaxed/<design>/<source>_<species>_relaxed.json holds the same input sha256 is skipped.
#SBATCH -A gerstein
#SBATCH -p pi_gerstein_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/work/quality/logs/%x_%A_%a.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/work/quality/logs/%x_%A_%a.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
cd "$TNF"
LIST=${1:?LIST}; CHUNK=${2:-16}; OUT_ROOT=${3:-$TNF/structures_relaxed}
source "$TNF/environment/env.sh"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/z01_lmodinit.sh 2>/dev/null; fi
MODENV=AlphaFold/2.3.2-foss-2022b-CUDA-12.1.1
echo "JOB_START host=$(hostname -s) job=${SLURM_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-0} utc=$(date -u +%FT%TZ) list=$LIST chunk=$CHUNK restart=${SLURM_RESTART_COUNT:-0} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# faulty-GPU guard (one A100 slot on r813u29n03 fails with 'Unable to determine the device handle'): an OpenMM CUDA context must be creatable, else requeue
module load $MODENV >/dev/null 2>&1 || { echo "MODULE_LOAD_FAILED $MODENV"; exit 5; }
python - <<'PY'
import sys
try:
    import openmm as mm
    p = mm.Platform.getPlatformByName("CUDA")
    s = mm.System(); s.addParticle(1.0)
    c = mm.Context(s, mm.VerletIntegrator(0.001), p)
    print("OPENMM_CUDA_OK", mm.__version__, p.getPropertyValue(c, "DeviceName") if "DeviceName" in p.getPropertyNames() else "")
except Exception as e:
    print("OPENMM_CUDA_FAIL", repr(e)); sys.exit(1)
PY
if [ $? -ne 0 ]; then
  echo -e "${SLURM_JOB_ID:-0}\t$(hostname -s)\t${CUDA_VISIBLE_DEVICES:-}\t$(date -u +%FT%TZ)" >> "$TNF/work/quality/logs/bad_gpu_events.tsv"
  echo "BAD_GPU: no usable CUDA device for OpenMM on $(hostname -s) (restart count ${SLURM_RESTART_COUNT:-0}); requeueing"
  if [ "${SLURM_RESTART_COUNT:-0}" -lt 30 ]; then sleep 60; scontrol requeue "${SLURM_JOB_ID}"; exit 0; else exit 4; fi
fi
module purge >/dev/null 2>&1 || true      # the minimisation sub-step loads the module itself; the driver runs in the analysis venv (gemmi, scipy)
t0=$(date +%s)
# RELAX_ARGS (optional, via --export=ALL,RELAX_ARGS="--k-bb 1"): extra arguments of relax_restrained.py run (sensitivity runs)
"$TNF_PY" "$TNF/scripts/quality/relax_restrained.py" run --list "$LIST" --task-id "${SLURM_ARRAY_TASK_ID:-0}" --chunk "$CHUNK" --out-root "$OUT_ROOT" --platform CUDA ${RELAX_ARGS:-}
rc=$?
echo "JOB_END rc=$rc wall_s=$(( $(date +%s) - t0 )) utc=$(date -u +%FT%TZ)"
exit $rc
