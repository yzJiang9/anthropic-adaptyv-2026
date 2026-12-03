# pmhc_env.sh -- environment for the KRAS G12D pMHC Track 2 campaign. Source it; it only defines variables/functions.
#
# Rules enforced here
#   * the earlier EGFR/GLP1R toolchains (venvs, weights, databases) are REUSED READ-ONLY: nothing is written into them;
#   * every cache / temp file lives under $PMHC/envs/cache (nothing in ~, nothing in the reused projects);
#   * compute nodes are treated as offline for model weights (HF_HUB_OFFLINE=1); the interactive host does have internet;
#   * no tool environment is activated by sourcing; pick ONE per shell: use_boltzgen_env | use_boltz2_env | use_analysis_env.
# Tool versions below are what the reused venvs reported on 2026-11-01 (see reports/environment_audit.md); they are re-checked by
# `pmhc_env_check` and must not be assumed from this file.
export PMHC=/gpfs/gibbs/pi/gerstein/yj329/pmhc/campaign
export EGFR_RO=/gpfs/gibbs/pi/gerstein/yj329/EGFR          # READ-ONLY toolchain reference project
export GLP1R_RO=/gpfs/gibbs/pi/gerstein/yj329/GLP1R        # READ-ONLY (analysis venv, gpu guard)
export PMHC_CACHE=$PMHC/envs/cache

export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$PMHC_CACHE/xdg
export HF_HOME=$PMHC_CACHE/hf
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export TORCH_HOME=$PMHC_CACHE/torch
export TRITON_CACHE_DIR=$PMHC_CACHE/triton
export TORCHINDUCTOR_CACHE_DIR=$PMHC_CACHE/inductor
export NUMBA_CACHE_DIR=$PMHC_CACHE/numba
export MPLCONFIGDIR=$PMHC_CACHE/mpl
export PIP_CACHE_DIR=$PMHC_CACHE/pip
export UV_CACHE_DIR=$PMHC_CACHE/uv
export TMPDIR=${PMHC_TMPDIR:-$PMHC_CACHE/tmp}
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$NUMBA_CACHE_DIR" \
         "$MPLCONFIGDIR" "$TMPDIR" 2>/dev/null

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN 2>/dev/null || true

# Slurm facts (re-verified 2026-11-01: sinfo / scontrol / sacctmgr / sbatch --test-only; see reports/environment_audit.md)
export PMHC_SBATCH_ACCOUNT=gerstein
export PMHC_SBATCH_GPU_PARTITION=pi_gerstein_gpu     # r813u29n03 4xA100-80G, r109u24n01 4xRTX3090, r109u32n01 8xRTX3090
export PMHC_SBATCH_CPU_PARTITION=pi_gerstein         # r205u23n[01-03], 84 cores

# BoltzGen 0.3.2 (EGFR venv + weights, read-only)
export BOLTZGEN_VENV=$EGFR_RO/tools/boltzgen_venv
export BOLTZGEN_MODELS=$EGFR_RO/tools/cache_boltzgen/models
export BOLTZGEN_BIN=$BOLTZGEN_VENV/bin/boltzgen
export BOLTZGEN_PY=$BOLTZGEN_VENV/bin/python
# Boltz-2 2.2.1 (structure prediction; the small-molecule affinity head is NOT used here)
export BOLTZ2_VENV=$EGFR_RO/tools/boltz_venv
export BOLTZ2_BIN=$BOLTZ2_VENV/bin/boltz
export BOLTZ2_PY=$BOLTZ2_VENV/bin/python
export BOLTZ2_CACHE=$EGFR_RO/tools/boltz_cache
export BOLTZ_CACHE=$BOLTZ2_CACHE
# AlphaFold2 parameters (independent predictor family, cluster shared copy)
export AF2_DATA_DIR=/gpfs/gibbs/data/alphafold-2.3
# novelty / structure tools and databases
export MMSEQS=$EGFR_RO/tools/mmseqs_static/bin/mmseqs
export FOLDSEEK=$EGFR_RO/tools/foldseek_dist/bin/foldseek
export USALIGN=$EGFR_RO/tools/USalign
export NOVELTY_DB=$EGFR_RO/db/novelty
# BindCraft2 1.0.1 (EGFR clone + .venv, source-available licence; AF2 parameters from the cluster copy; ProteinMPNN weights ship inside the package)
export BC2_HOME=$EGFR_RO/tools/BindCraft2
export BC2_VENV=$BC2_HOME/.venv
export BC2_BIN=$BC2_VENV/bin/bindcraft
# analysis python (CPU): gemmi, biotite, biopython, pandas, scipy, sklearn, pytest, matplotlib
export PMHC_PY=$GLP1R_RO/envs/analysis/bin/python

use_boltzgen_env() { export PATH="$BOLTZGEN_VENV/bin:$PATH"; }
use_boltz2_env()   { export PATH="$BOLTZ2_VENV/bin:$PATH"; }
use_bc2_env()      { export PATH="$BC2_VENV/bin:$PATH"; export BINDCRAFT_AF2_PARAMS=$AF2_DATA_DIR/params; export BINDCRAFT_WEIGHTS=$PMHC_CACHE/bindcraft; mkdir -p "$BINDCRAFT_WEIGHTS" 2>/dev/null; }
use_analysis_env() { export PATH="$GLP1R_RO/envs/analysis/bin:$PATH"; }
pmhc_env_check() {
  local v ok
  for v in BOLTZGEN_BIN BOLTZGEN_MODELS BOLTZ2_BIN BOLTZ2_CACHE BC2_BIN AF2_DATA_DIR MMSEQS FOLDSEEK USALIGN NOVELTY_DB PMHC_PY; do
    if [ -e "${!v}" ]; then ok=ok; else ok=MISSING; fi
    printf '%-18s %-8s %s\n' "$v" "$ok" "${!v}"
  done
}
